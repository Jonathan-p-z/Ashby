//! Append-only, hash-chained audit journal stored as JSONL.
//!
//! Each line is one [`Entry`]. Entries are chained: the hash of entry `n` covers
//! the hash of entry `n - 1`, so editing, deleting, inserting or reordering any
//! line breaks verification at a well-defined position.
//!
//! # Canonical hash input
//!
//! `hash = hex(SHA-256(input))` where `input` is the concatenation of:
//!
//! 1. the domain tag `ashby-audit-v1` (raw bytes, no length prefix);
//! 2. `index` as 8 bytes, big endian;
//! 3. `timestamp` as 8 bytes, big endian;
//! 4. `actor`, `action`, canonical `details` and `prev_hash`, in that order,
//!    each encoded as an 8 byte big endian length followed by its UTF-8 bytes.
//!
//! Length prefixes remove any ambiguity between adjacent fields. Canonical
//! `details` is compact JSON with object keys sorted bytewise, no whitespace,
//! strings escaped as described below, and numbers as plain decimal
//! integers. String escaping, for keys and values alike: only `"` and `\` have
//! a short escape (`\"` and `\\`); every character strictly below U+0020 is
//! written as `\u00xx` with lowercase hexadecimal digits (this includes `\n`,
//! `\r`, `\t`, `\b` and `\f`, which never use their short forms); everything
//! else is written as raw UTF-8, including `/`, U+007F and non-ASCII text.
//! [`AuditLog::append`] refuses any `details` containing a floating
//! point number (at any depth) with [`AuditError::FloatInDetails`], because
//! float rendering is not something a hash should depend on. Encode fractional
//! values as strings or scaled integers.
//!
//! The hash is not derived from the raw line, so whitespace or key order in the
//! stored JSON is irrelevant to verification, but unknown fields are rejected.
//!
//! # Known limit
//!
//! A chain cannot detect truncation at the end: removing the last `k` lines
//! yields a shorter but fully valid journal. The head hash returned by
//! [`verify`] and [`AuditLog::head_hash`] must be anchored somewhere the
//! journal writer cannot rewrite (another host, a signed message, a ticket).
//!
//! # Concurrency
//!
//! One writer per file. [`AuditLog::open`] takes an exclusive lock with
//! `File::try_lock` (stable since Rust 1.89) and holds it until the log is
//! dropped. A second open of the same file, from this or another process,
//! fails with [`AuditError::Locked`]. The lock is advisory on Unix, so a
//! process that ignores it can still write and fork the chain, in which case
//! the next open refuses the journal. On Windows the lock is mandatory, so
//! [`verify`] on a path held by an open `AuditLog` can fail with an I/O error.

use std::fs::{File, OpenOptions, TryLockError};
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// `prev_hash` of the first entry.
pub const GENESIS_HASH: &str = "0000000000000000000000000000000000000000000000000000000000000000";

const HASH_DOMAIN: &[u8] = b"ashby-audit-v1";

#[derive(Debug, thiserror::Error)]
pub enum AuditError {
    #[error("audit log io error: {0}")]
    Io(#[from] io::Error),
    #[error("audit log corrupt at entry {index}: {reason}")]
    Corrupt { index: u64, reason: &'static str },
    #[error("failed to serialize audit entry: {0}")]
    Serialize(#[from] serde_json::Error),
    #[error("audit log is poisoned by an earlier write failure, reopen it")]
    Poisoned,
    #[error("audit log is locked by another handle or process")]
    Locked,
    #[error("audit details must not contain floating point numbers")]
    FloatInDetails,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub index: u64,
    /// Seconds since the Unix epoch, UTC, supplied by the caller.
    pub timestamp: u64,
    pub actor: String,
    pub action: String,
    pub details: Value,
    pub prev_hash: String,
    pub hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verified {
    pub entries: u64,
    /// Hash of the last entry, or [`GENESIS_HASH`] for an empty journal.
    pub head_hash: String,
}

fn put_field(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn write_json_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_json_string(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_json_string(key, out);
                out.push(':');
                if let Some(v) = map.get(key) {
                    write_canonical(v, out);
                }
            }
            out.push('}');
        }
    }
}

/// Canonical JSON used for the `details` field of the hash input.
pub fn canonical_json(value: &Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

pub fn compute_hash(
    index: u64,
    timestamp: u64,
    actor: &str,
    action: &str,
    details: &Value,
    prev_hash: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(HASH_DOMAIN);
    hasher.update(index.to_be_bytes());
    hasher.update(timestamp.to_be_bytes());
    put_field(&mut hasher, actor.as_bytes());
    put_field(&mut hasher, action.as_bytes());
    put_field(&mut hasher, canonical_json(details).as_bytes());
    put_field(&mut hasher, prev_hash.as_bytes());
    hex::encode(hasher.finalize())
}

fn contains_float(value: &Value) -> bool {
    match value {
        Value::Number(n) => n.is_f64(),
        Value::Array(items) => items.iter().any(contains_float),
        Value::Object(map) => map.values().any(contains_float),
        Value::Null | Value::Bool(_) | Value::String(_) => false,
    }
}

fn check_entry(entry: &Entry, expected_index: u64, prev_hash: &str) -> Result<(), AuditError> {
    let corrupt = |reason| AuditError::Corrupt {
        index: expected_index,
        reason,
    };
    if entry.index != expected_index {
        return Err(corrupt("unexpected index"));
    }
    if entry.prev_hash != prev_hash {
        return Err(corrupt("prev_hash does not match previous entry"));
    }
    let expected = compute_hash(
        entry.index,
        entry.timestamp,
        &entry.actor,
        &entry.action,
        &entry.details,
        &entry.prev_hash,
    );
    if entry.hash != expected {
        return Err(corrupt("hash does not match entry content"));
    }
    Ok(())
}

/// Checks the whole chain and reports the first invalid entry, if any.
///
/// A missing file is an I/O error, an empty file is a valid empty journal.
pub fn verify(path: impl AsRef<Path>) -> Result<Verified, AuditError> {
    verify_reader(BufReader::new(File::open(path)?))
}

fn verify_reader(mut reader: impl BufRead) -> Result<Verified, AuditError> {
    let mut head_hash = GENESIS_HASH.to_string();
    let mut entries: u64 = 0;
    let mut line = Vec::new();

    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        let corrupt = |reason| AuditError::Corrupt {
            index: entries,
            reason,
        };
        if line.pop() != Some(b'\n') {
            return Err(corrupt("line is not newline terminated"));
        }
        let entry: Entry =
            serde_json::from_slice(&line).map_err(|_| corrupt("line is not a valid entry"))?;
        check_entry(&entry, entries, &head_hash)?;
        head_hash = entry.hash;
        entries += 1;
    }

    Ok(Verified { entries, head_hash })
}

pub struct AuditLog {
    file: File,
    next_index: u64,
    head_hash: String,
    poisoned: bool,
}

impl AuditLog {
    /// Opens or creates the journal under an exclusive lock. An existing
    /// journal is fully verified first and a corrupt one is refused.
    ///
    /// The journal is verified through the locked handle itself, so the check
    /// and the later appends see the same file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, AuditError> {
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(path)?;
        file.try_lock().map_err(|e| match e {
            TryLockError::WouldBlock => AuditError::Locked,
            TryLockError::Error(e) => AuditError::Io(e),
        })?;
        let verified = verify_reader(BufReader::new(&file))?;
        Ok(Self {
            file,
            next_index: verified.entries,
            head_hash: verified.head_hash,
            poisoned: false,
        })
    }

    /// Appends one entry and fsyncs before returning.
    ///
    /// `details` must not contain floating point numbers at any depth: that is
    /// refused with [`AuditError::FloatInDetails`] before anything is written,
    /// and the log stays usable.
    ///
    /// After an I/O failure the file may hold a partial line, so the handle is
    /// poisoned and further appends are refused until the journal is reopened
    /// (and verified).
    pub fn append(
        &mut self,
        timestamp: u64,
        actor: &str,
        action: &str,
        details: Value,
    ) -> Result<Entry, AuditError> {
        if self.poisoned {
            return Err(AuditError::Poisoned);
        }
        if contains_float(&details) {
            return Err(AuditError::FloatInDetails);
        }
        let hash = compute_hash(
            self.next_index,
            timestamp,
            actor,
            action,
            &details,
            &self.head_hash,
        );
        let entry = Entry {
            index: self.next_index,
            timestamp,
            actor: actor.to_string(),
            action: action.to_string(),
            details,
            prev_hash: self.head_hash.clone(),
            hash,
        };
        let mut line = serde_json::to_vec(&entry)?;
        line.push(b'\n');

        let written = self
            .file
            .write_all(&line)
            .and_then(|()| self.file.sync_all());
        if let Err(e) = written {
            self.poisoned = true;
            return Err(e.into());
        }

        self.next_index += 1;
        self.head_hash = entry.hash.clone();
        Ok(entry)
    }

    pub fn head_hash(&self) -> &str {
        &self.head_hash
    }

    pub fn len(&self) -> u64 {
        self.next_index
    }

    pub fn is_empty(&self) -> bool {
        self.next_index == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct TempFile(PathBuf);

    impl TempFile {
        fn new() -> Self {
            static COUNTER: AtomicU32 = AtomicU32::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("ashby-audit-test-{}-{n}.jsonl", std::process::id()));
            let _ = fs::remove_file(&path);
            Self(path)
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    fn build(file: &TempFile, n: u64) -> Vec<Entry> {
        let mut log = AuditLog::open(&file.0).unwrap();
        (0..n)
            .map(|i| {
                log.append(
                    1_700_000_000 + i,
                    "alice",
                    "probe",
                    json!({"target": format!("host{i}"), "i": i}),
                )
                .unwrap()
            })
            .collect()
    }

    fn lines(file: &TempFile) -> Vec<String> {
        fs::read_to_string(&file.0)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect()
    }

    fn write_lines(file: &TempFile, lines: &[String]) {
        let mut s = lines.join("\n");
        s.push('\n');
        fs::write(&file.0, s).unwrap();
    }

    fn corrupt_index(result: Result<Verified, AuditError>) -> u64 {
        match result {
            Err(AuditError::Corrupt { index, .. }) => index,
            other => panic!("expected Corrupt, got {other:?}"),
        }
    }

    #[test]
    fn valid_chain_verifies() {
        let file = TempFile::new();
        let entries = build(&file, 5);
        let verified = verify(&file.0).unwrap();
        assert_eq!(verified.entries, 5);
        assert_eq!(verified.head_hash, entries[4].hash);
        assert_eq!(entries[0].prev_hash, GENESIS_HASH);
        assert_eq!(GENESIS_HASH.len(), 64);
        for pair in entries.windows(2) {
            assert_eq!(pair[1].prev_hash, pair[0].hash);
        }
    }

    #[test]
    fn modified_field_breaks_at_that_entry() {
        let file = TempFile::new();
        build(&file, 5);
        let mut all = lines(&file);
        all[2] = all[2].replace("alice", "mallory");
        write_lines(&file, &all);
        assert_eq!(corrupt_index(verify(&file.0)), 2);
    }

    #[test]
    fn modified_details_breaks_at_that_entry() {
        let file = TempFile::new();
        build(&file, 5);
        let mut all = lines(&file);
        all[3] = all[3].replace("host3", "host9");
        write_lines(&file, &all);
        assert_eq!(corrupt_index(verify(&file.0)), 3);
    }

    #[test]
    fn rehashed_modification_breaks_at_next_entry() {
        let file = TempFile::new();
        build(&file, 5);
        let mut all = lines(&file);
        let mut forged: Entry = serde_json::from_str(&all[1]).unwrap();
        forged.actor = "mallory".to_string();
        forged.hash = compute_hash(
            forged.index,
            forged.timestamp,
            &forged.actor,
            &forged.action,
            &forged.details,
            &forged.prev_hash,
        );
        all[1] = serde_json::to_string(&forged).unwrap();
        write_lines(&file, &all);
        assert_eq!(corrupt_index(verify(&file.0)), 2);
    }

    #[test]
    fn deleted_middle_line_is_detected() {
        let file = TempFile::new();
        build(&file, 5);
        let mut all = lines(&file);
        all.remove(2);
        write_lines(&file, &all);
        assert_eq!(corrupt_index(verify(&file.0)), 2);
    }

    #[test]
    fn reordered_lines_are_detected() {
        let file = TempFile::new();
        build(&file, 5);
        let mut all = lines(&file);
        all.swap(1, 2);
        write_lines(&file, &all);
        assert_eq!(corrupt_index(verify(&file.0)), 1);
    }

    #[test]
    fn invalid_json_line_is_detected() {
        let file = TempFile::new();
        build(&file, 4);
        let mut all = lines(&file);
        all[2] = "{not json".to_string();
        write_lines(&file, &all);
        assert_eq!(corrupt_index(verify(&file.0)), 2);
    }

    #[test]
    fn blank_line_is_detected() {
        let file = TempFile::new();
        build(&file, 3);
        let mut all = lines(&file);
        all.insert(1, String::new());
        write_lines(&file, &all);
        assert_eq!(corrupt_index(verify(&file.0)), 1);
    }

    #[test]
    fn unknown_field_is_rejected() {
        let file = TempFile::new();
        build(&file, 2);
        let mut all = lines(&file);
        all[1] = all[1].replacen('{', "{\"extra\":1,", 1);
        write_lines(&file, &all);
        assert_eq!(corrupt_index(verify(&file.0)), 1);
    }

    #[test]
    fn missing_trailing_newline_is_detected() {
        let file = TempFile::new();
        build(&file, 3);
        let mut content = fs::read_to_string(&file.0).unwrap();
        content.pop();
        fs::write(&file.0, content).unwrap();
        assert_eq!(corrupt_index(verify(&file.0)), 2);
    }

    #[test]
    fn empty_journal_is_valid() {
        let file = TempFile::new();
        fs::write(&file.0, "").unwrap();
        let verified = verify(&file.0).unwrap();
        assert_eq!(verified.entries, 0);
        assert_eq!(verified.head_hash, GENESIS_HASH);

        let log = AuditLog::open(&file.0).unwrap();
        assert!(log.is_empty());
        assert_eq!(log.head_hash(), GENESIS_HASH);
    }

    #[test]
    fn open_creates_missing_file() {
        let file = TempFile::new();
        assert!(!file.0.exists());
        let log = AuditLog::open(&file.0).unwrap();
        assert_eq!(log.len(), 0);
        assert!(file.0.exists());
    }

    #[test]
    fn reopen_then_append_continues_chain() {
        let file = TempFile::new();
        let first = build(&file, 3);
        let mut log = AuditLog::open(&file.0).unwrap();
        assert_eq!(log.len(), 3);
        assert_eq!(log.head_hash(), first[2].hash);

        let next = log.append(1_800_000_000, "bob", "scan", json!({})).unwrap();
        assert_eq!(next.index, 3);
        assert_eq!(next.prev_hash, first[2].hash);

        let verified = verify(&file.0).unwrap();
        assert_eq!(verified.entries, 4);
        assert_eq!(verified.head_hash, next.hash);
    }

    #[test]
    fn open_refuses_corrupt_journal() {
        let file = TempFile::new();
        build(&file, 3);
        let mut all = lines(&file);
        all[1] = all[1].replace("alice", "mallory");
        write_lines(&file, &all);
        match AuditLog::open(&file.0) {
            Err(AuditError::Corrupt { index: 1, .. }) => {}
            Ok(_) => panic!("corrupt journal was accepted"),
            Err(e) => panic!("unexpected error: {e}"),
        }
    }

    #[test]
    fn tail_truncation_is_not_detected_by_the_chain() {
        let file = TempFile::new();
        let entries = build(&file, 5);
        let mut all = lines(&file);
        all.truncate(3);
        write_lines(&file, &all);
        let verified = verify(&file.0).unwrap();
        assert_eq!(verified.entries, 3);
        assert_ne!(verified.head_hash, entries[4].hash);
        assert_eq!(verified.head_hash, entries[2].hash);
    }

    #[test]
    fn canonical_details_ignore_key_order() {
        let a = json!({"b": 2, "a": {"y": [1, 2], "x": null}});
        let b = json!({"a": {"x": null, "y": [1, 2]}, "b": 2});
        assert_eq!(canonical_json(&a), canonical_json(&b));
        assert_eq!(canonical_json(&a), r#"{"a":{"x":null,"y":[1,2]},"b":2}"#);
        assert_eq!(
            compute_hash(0, 1, "a", "b", &a, GENESIS_HASH),
            compute_hash(0, 1, "a", "b", &b, GENESIS_HASH)
        );
    }

    #[test]
    fn canonical_string_escaping_is_fixed() {
        let v = json!("a\"b\\c\n\u{1}é");
        assert_eq!(canonical_json(&v), "\"a\\\"b\\\\c\\u000a\\u0001é\"");
    }

    #[test]
    fn every_hash_input_field_matters() {
        let d = json!({"k": 1});
        let base = compute_hash(1, 2, "a", "b", &d, GENESIS_HASH);
        assert_ne!(base, compute_hash(2, 2, "a", "b", &d, GENESIS_HASH));
        assert_ne!(base, compute_hash(1, 3, "a", "b", &d, GENESIS_HASH));
        assert_ne!(base, compute_hash(1, 2, "x", "b", &d, GENESIS_HASH));
        assert_ne!(base, compute_hash(1, 2, "a", "x", &d, GENESIS_HASH));
        assert_ne!(
            base,
            compute_hash(1, 2, "a", "b", &json!({"k": 2}), GENESIS_HASH)
        );
        assert_ne!(base, compute_hash(1, 2, "a", "b", &d, &"1".repeat(64)));
        // Length prefixes keep adjacent fields from bleeding into each other.
        assert_ne!(
            compute_hash(1, 2, "ab", "c", &d, GENESIS_HASH),
            compute_hash(1, 2, "a", "bc", &d, GENESIS_HASH)
        );
    }

    #[test]
    fn append_after_poison_is_refused() {
        let file = TempFile::new();
        let mut log = AuditLog::open(&file.0).unwrap();
        log.poisoned = true;
        assert!(matches!(
            log.append(1, "a", "b", json!(null)),
            Err(AuditError::Poisoned)
        ));
    }

    #[test]
    fn float_details_are_refused_without_side_effects() {
        let file = TempFile::new();
        let mut log = AuditLog::open(&file.0).unwrap();
        let first = log.append(1, "a", "b", json!({"n": 1})).unwrap();
        let before = fs::read(&file.0).unwrap();

        for details in [
            json!(1.5),
            json!({"x": 0.1}),
            json!([1, 2, 3.0]),
            json!({"outer": {"inner": [1, {"deep": 2.5}]}}),
            json!([[[1.0]]]),
            json!({"big": 1e300}),
        ] {
            assert!(matches!(
                log.append(2, "a", "b", details.clone()),
                Err(AuditError::FloatInDetails)
            ));
        }

        assert_eq!(fs::read(&file.0).unwrap(), before);
        assert_eq!(log.len(), 1);
        assert_eq!(log.head_hash(), first.hash);

        let next = log
            .append(3, "a", "b", json!({"ok": [1, -2, u64::MAX]}))
            .unwrap();
        assert_eq!(next.index, 1);
        assert_eq!(next.prev_hash, first.hash);
        drop(log);
        assert_eq!(verify(&file.0).unwrap().entries, 2);
    }

    #[test]
    fn integers_strings_and_nesting_are_accepted() {
        let file = TempFile::new();
        let mut log = AuditLog::open(&file.0).unwrap();
        let details = json!({
            "i": -5,
            "u": u64::MAX,
            "s": "1.5",
            "b": true,
            "n": null,
            "a": [1, [2, {"k": 3}]],
        });
        log.append(1, "a", "b", details).unwrap();
    }

    #[test]
    fn second_open_of_the_same_file_fails_while_locked() {
        let file = TempFile::new();
        let first = AuditLog::open(&file.0).unwrap();
        match AuditLog::open(&file.0) {
            Err(AuditError::Locked) => {}
            Ok(_) => panic!("second open succeeded while the first handle is alive"),
            Err(e) => panic!("unexpected error: {e}"),
        }
        assert_eq!(
            AuditError::Locked.to_string(),
            "audit log is locked by another handle or process"
        );
        drop(first);
        AuditLog::open(&file.0).unwrap();
    }

    #[test]
    fn failed_second_open_does_not_disturb_the_first_writer() {
        let file = TempFile::new();
        let mut first = AuditLog::open(&file.0).unwrap();
        first.append(1, "a", "b", json!({})).unwrap();
        assert!(matches!(AuditLog::open(&file.0), Err(AuditError::Locked)));
        first.append(2, "a", "b", json!({})).unwrap();
        drop(first);
        assert_eq!(verify(&file.0).unwrap().entries, 2);
    }

    #[test]
    fn locked_reopen_still_verifies_existing_entries() {
        let file = TempFile::new();
        let entries = build(&file, 3);
        let log = AuditLog::open(&file.0).unwrap();
        assert_eq!(log.len(), 3);
        assert_eq!(log.head_hash(), entries[2].hash);
    }
}
