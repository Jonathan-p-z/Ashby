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
  IPv6 CIDR). DNS is resolved by the caller and passed in, so decisions are pure.
  Internal and metadata address ranges are refused unless explicitly allowed. IDN
  and punycode hosts are refused.

Budget enforcement is not implemented yet.

## Development

```
cargo test -p supervisor
cargo clippy -p supervisor --all-targets -- -D warnings
```
