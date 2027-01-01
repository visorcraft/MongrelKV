# MongrelKV™ Quick Start

All commands below assume you are running from the root of the `MongrelKV` repository.

---

## 1. Rust (`rust/`)

Add `mongrelkv` to your `Cargo.toml` (or run directly inside `rust/`):

```rust
use mongrelkv::{
    decode_mkkv, dequantize_mkkv_page_to_f32, rebase_rope_keys_f32,
    BOLT_GLOBAL_ROPE_BASE, BOLT_GLOBAL_ROPE_DIM, Result, RopeStyle,
};

fn main() -> Result<()> {
    let wire = std::fs::read("conformance/positive/mkkv_v2_mixed_l23q8_restq4.mkkv")?;
    let page = decode_mkkv(&wire)?;
    let (layers_k, _layers_v) = dequantize_mkkv_page_to_f32(&page)?;
    let _rebased_k0 = rebase_rope_keys_f32(
        &layers_k[0],
        page.layers[0].head_dim as usize,
        64,
        BOLT_GLOBAL_ROPE_DIM,
        BOLT_GLOBAL_ROPE_BASE,
        RopeStyle::Gemma4Proportional,
        1.0,
        None,
        false,
        0.0,
    )?;
    Ok(())
}
```

Run Rust formatting, lints, and unit + conformance tests:

```bash
cd rust
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

---

## 2. Python (`python/`) & CLI Conformance Verifier

Install the reference package in editable mode (requires Python 3.10+ and NumPy):

```bash
pip install -e "./python[dev]"
```

Verify a single page or run the complete 68-vector conformance suite from the CLI:

```bash
mongrelkv-verify conformance/positive/mkkv_v2_mixed_l23q8_restq4.mkkv
mongrelkv-verify --conformance conformance/
```

Parse a MongrelKV v2 page in Python:

```python
from pathlib import Path
from mongrelkv import parse_mkkv

wire = Path("conformance/positive/mkkv_v2_mixed_l23q8_restq4.mkkv").read_bytes()
page = parse_mkkv(wire)
k_f32, v_f32 = page.layers[0].k, page.layers[0].v  # finite FP32 [T, H_kv, D]
```

Run the Python test suite:

```bash
pytest -q python/tests
```

---

## 3. Single-Header C11 / C++17 (`c/mongrelkv.h`)

`c/mongrelkv.h` has zero external dependencies beyond libc and `<math.h>`. Define `MONGRELKV_IMPLEMENTATION` in **one** translation unit and include `mongrelkv.h` normally everywhere else.

When compiling strict `-std=c11` on POSIX systems with standard headers included before `mongrelkv.h`, define `-D_XOPEN_SOURCE=700` (or `-D_POSIX_C_SOURCE=200809L`) so confined `openat(O_NOFOLLOW | O_DIRECTORY)` loading is enabled (`mk_has_confined_posix_loader() == 1`):

```c
#define MONGRELKV_IMPLEMENTATION
#include "mongrelkv.h"
```

Build and run all six ASan + UBSan C11 and C++17 test binaries (including full 68-vector conformance verification):

```bash
cd c
make test
```

---

## Next Steps

- Read the [Engine Integration Guide](INTEGRATION_GUIDE.md) before wiring MongrelKV into a serving engine.
- Consult the normative specifications in [`spec/`](../spec/MKKV-v2.md).
