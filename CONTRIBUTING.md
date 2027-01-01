# Contributing to MongrelKV™

Thank you for your interest in contributing to **MongrelKV™**.

## Development Setup

Run all checks from the repository root before opening a pull request:

```bash
# 1. Rust reference crate
(cd rust && cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test)

# 2. Single-header C11 / C++17 library (ASan + UBSan)
(cd c && make test)

# 3. Python reference package & 68-vector conformance suite
PYTHONPATH=python pytest -q python/tests
PYTHONPATH=python python3 -m mongrelkv.cli --conformance conformance/
```

## Normative Changes & Conformance

- Any change to binary framing, quantization math, RoPE rebasing, or security invariants in [`spec/`](spec/) **must** be accompanied by synchronized updates to all three reference implementations (`rust/`, `python/`, `c/mongrelkv.h`) and [`conformance/vectors.json`](conformance/vectors.json).
- Wire magic constants (`"MKKV"`, `"MHSP"`, `"CHSP"`), binary field offsets, and existing conformance vector digests are frozen within a major format version; breaking changes require a new format version.
- Every new validation rule must include at least one negative conformance fixture verifying fail-closed rejection across Rust, Python, and C11/C++17.

## Licensing & Trademarks

- Contributions are dual-licensed under the **MIT License** ([`LICENSE-MIT`](LICENSE-MIT)) and **Apache License, Version 2.0** ([`LICENSE-APACHE`](LICENSE-APACHE)), matching the repository license.
- See [`TRADEMARKS.md`](TRADEMARKS.md) for trademark guidelines.
