#!/usr/bin/env python3
"""Independent verifier for the ashby-audit-v1 hash chain.

Written from the documented format only, without reading the Rust code.
Usage: python3 -I verify_audit.py journal.jsonl
"""
import hashlib
import json
import struct
import sys

GENESIS = "0" * 64
TAG = b"ashby-audit-v1"


def esc_string(s):
    # Only '"' and '\' get a short escape. Every other character below U+0020
    # is written as \u00xx (lowercase hex). Everything else is raw UTF-8.
    out = ['"']
    for ch in s:
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ord(ch) < 0x20:
            out.append("\\u%04x" % ord(ch))
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def canon(v):
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        raise ValueError("float in details")
    if isinstance(v, str):
        return esc_string(v)
    if isinstance(v, list):
        return "[" + ",".join(canon(x) for x in v) + "]"
    if isinstance(v, dict):
        keys = sorted(v.keys(), key=lambda k: k.encode("utf-8"))
        return "{" + ",".join(esc_string(k) + ":" + canon(v[k]) for k in keys) + "}"
    raise TypeError(type(v))


def length_prefixed(s):
    b = s.encode("utf-8")
    return struct.pack(">Q", len(b)) + b


def entry_hash(e):
    data = (
        TAG
        + struct.pack(">Q", e["index"])
        + struct.pack(">Q", e["timestamp"])
        + length_prefixed(e["actor"])
        + length_prefixed(e["action"])
        + length_prefixed(canon(e["details"]))
        + length_prefixed(e["prev_hash"])
    )
    return hashlib.sha256(data).hexdigest()


def main(path):
    prev = GENESIS
    all_ok = True
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            e = json.loads(line)
            calc = entry_hash(e)
            chain_ok = e["index"] == i and e["prev_hash"] == prev
            hash_ok = calc == e["hash"]
            print(f"entry {i}: chain={'ok' if chain_ok else 'BAD'} hash={'ok' if hash_ok else 'MISMATCH'}")
            if not hash_ok:
                print(f"   file : {e['hash']}\n   mine : {calc}")
            all_ok = all_ok and chain_ok and hash_ok
            prev = e["hash"]
    print("head:", prev)
    return 0 if all_ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: verify_audit.py journal.jsonl")
    sys.exit(main(sys.argv[1]))
