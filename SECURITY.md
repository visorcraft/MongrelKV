# Security Policy

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities in **MongrelKV™** specifications, reference libraries (`rust/`, `python/`, `c/mongrelkv.h`), or adapters.

Instead, report security issues privately to VisorCraft:

- **Email:** `security@visorcraft.com`
- **Include:** Affected component/version, reproduction steps or malformed input fixture, impact assessment (e.g., buffer over-read, integer overflow, decompression bomb, HMAC/provenance bypass, or tenant cache leak), and any suggested mitigation.

We aim to acknowledge reports within 48 hours and coordinate a fix and conformance regression vector prior to public disclosure.

## Normative Security Model

For the complete wire integrity, HMAC-SHA256 canonicalization, `256 MiB` resource ceiling, `O_NOFOLLOW` confined loading, NaN/Inf rejection, and multi-tenant prefix-cache isolation requirements enforced by all conformant implementations, see [`spec/SECURITY.md`](spec/SECURITY.md).
