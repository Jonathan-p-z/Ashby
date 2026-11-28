//! Checks a journal produced earlier (and cross-checked with
//! `tools/verify_audit.py`) against the current implementation, so any change
//! to the canonical hash input shows up as a failure here.

use std::path::PathBuf;

use supervisor::audit::verify;

const VECTOR_HEAD_HASH: &str = "f16f4ac86734e8520a9b916a291c006cb22a1a144793616a541d446ae5c2a88a";

fn vector_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/audit_sample.jsonl")
}

#[test]
fn sample_journal_verifies_with_the_expected_head_hash() {
    // verify() only reads the file: it takes no lock and never writes.
    let verified = verify(vector_path()).unwrap();
    assert_eq!(verified.entries, 5);
    assert_eq!(verified.head_hash, VECTOR_HEAD_HASH);
}
