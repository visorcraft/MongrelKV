# mongrelkv-mlx (Apple Silicon `mlx-lm` Adapter)

Lean standalone adapter in [VisorCraft/MongrelKV](https://github.com/VisorCraft/MongrelKV) that consumes the canonical `mongrelkv` Python codec package (zero duplicated wire codec code) and hydrates `.mkkv` v1/v2, `MHSP` v1/v2 (Qwen4), and `CHSP` v1/v2 (Cascade 3 / Nemotron-H) binary pages directly into **stock unmodified `mlx-lm`** caches.

## Installation

```bash
pip install -e ../../python
pip install -e .
# On x86_64 Linux CPU for testing:
pip install -e ".[cpu,dev]"
```

## Quick Start

### Python API (stock `mlx-lm`)

```python
from mlx_lm import generate, load
from mlx_lm.models.cache import make_prompt_cache
from mongrelkv import load_mongrelkv_page
from mongrelkv_mlx import hydrate_prompt_cache

model, tokenizer = load("/path/to/model")
cache = make_prompt_cache(model)
page = load_mongrelkv_page(
    "/path/to/context.mhsp",
    expected_model_fingerprint="<64-hex-sha256>",
)
hydrate_prompt_cache(model, cache, page)
print(
    generate(
        model, tokenizer, prompt="Summarize the loaded context.", prompt_cache=cache
    )
)
```

### CLI & Server Wrappers

```bash
mongrelkv-mlx-generate \
  --model /path/to/model \
  --mongrel-kv-page /path/to/memory.mkkv \
  --mongrel-kv-pos-offset 0 \
  --prompt "What was the contract deadline?"

mongrelkv-mlx-server \
  --model /path/to/model \
  --mongrel-kv-dir /srv/mongrelkv-pages \
  --mongrel-kv-base-fingerprint "${MONGRELKV_BASE_FP}"
```

## License

Dual-licensed under MIT OR Apache-2.0.
