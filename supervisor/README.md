# supervisor

Deterministic enforcement core for a supervised agent. No LLM, no network, no DNS.

## Trust boundary

The model proposes, this code decides. Nothing the model emits is trusted: every
proposed action is checked here against scope, budget and policy before anything
runs, and every decision is written to a tamper-evident journal.

## Modules

- `audit`: append-only JSONL journal, hash-chained with SHA-256. `AuditLog::open`
  refuses a corrupt journal, `verify` reports the first invalid entry and the head
  hash. Truncation at the end of the journal is not detectable by the chain alone,
  so anchor the head hash somewhere the writer cannot rewrite.
- `scope`: default-deny host and URL checks (exact domains, `*.` wildcards, IPv4 and
  IPv6 CIDR, `!` exclusions that always win). DNS is resolved by the caller and
  passed in, so decisions are pure. Internal and metadata address ranges are refused
  unless explicitly allowed. IDN and punycode hosts are refused. `authorize_url`
  returns an `Approved { host, port, ips }`: connect to exactly those addresses.

Budget enforcement is not implemented yet.

## Not covered here

- DNS rebinding and other check-then-connect races. This crate never resolves or
  connects. The caller must dial only `Approved::ips` on `Approved::port` and must
  not resolve the name again.
- Redirects. Every hop must go through `authorize_url` again with freshly resolved
  addresses.
- Anchoring the audit head hash. Tail truncation of the journal is invisible to the
  chain, so store the head hash somewhere the writer cannot rewrite.
- Budget enforcement (not implemented yet).
- Non-HTTP protocols, proxies, and TLS validation.

## Independent verifier

`tools/verify_audit.py` re-checks a journal with a separate Python implementation of
the documented hash format (standard library only), so a bug in the Rust code cannot
hide itself. Run `python3 -I tools/verify_audit.py journal.jsonl`; it prints one line
per entry and the head hash, and exits non-zero on any mismatch.

## Development

```
cargo test -p supervisor
cargo clippy -p supervisor --all-targets -- -D warnings
```
