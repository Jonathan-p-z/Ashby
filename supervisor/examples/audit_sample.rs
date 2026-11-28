//! Writes a fixed 5 entry audit journal and prints its head hash.
//!
//! Usage: `cargo run -p supervisor --example audit_sample -- <path>`
//!
//! Timestamps and contents are fixed, so the printed head hash is the same on
//! every run and can be cross-checked against an independent implementation.

use std::error::Error;
use std::path::Path;
use std::process::ExitCode;

use serde_json::json;
use supervisor::audit::AuditLog;

const BASE_TIMESTAMP: u64 = 1_700_000_000;

fn run(path: &Path) -> Result<(), Box<dyn Error>> {
    if path.exists() {
        return Err(format!("{} already exists, refusing to append", path.display()).into());
    }

    let samples = [
        ("empty", json!({})),
        (
            "unordered_keys",
            json!({"zeta": 1, "alpha": {"y": [3, 2, 1], "x": null, "b": true}, "mid": "m"}),
        ),
        (
            "escapes",
            json!({"text": "quote \" backslash \\ newline \n tab \t control \u{1}"}),
        ),
        (
            "unicode",
            json!({"text": "\u{e9} \u{65e5}\u{672c} \u{1f600}"}),
        ),
        (
            "integers",
            json!({"min": i64::MIN, "max": u64::MAX, "negative": -42}),
        ),
    ];

    let mut log = AuditLog::open(path)?;
    for (offset, (action, details)) in (0u64..).zip(samples) {
        log.append(BASE_TIMESTAMP + offset, "sample", action, details)?;
    }

    println!("entries: {}", log.len());
    println!("head: {}", log.head_hash());
    Ok(())
}

fn main() -> ExitCode {
    let Some(path) = std::env::args_os().nth(1) else {
        eprintln!("usage: audit_sample <path>");
        return ExitCode::from(2);
    };
    match run(Path::new(&path)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
