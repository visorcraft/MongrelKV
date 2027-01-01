# SPDX-License-Identifier: MIT OR Apache-2.0

"""Integration tests for the lean `adapters/mlx/` adapter on stock unmodified `mlx-lm`."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx_lm.layers.rope import ProportionalRoPE
from mlx_lm.models import gemma4_text, nemotron_h, qwen4_exp
from mlx_lm.models.cache import (
    ArraysCache,
    CacheList,
    KVCache,
    LRUPromptCache,
    RotatingKVCache,
)
from mlx_lm.server import (
    CompletionRequest,
    LogitsProcessorArguments,
    ModelDescription,
    SamplingArguments,
)
from mlx_lm.tokenizer_utils import TokenizerWrapper
from mongrelkv import (
    BASE_FINGERPRINT_FILENAME,
    BASE_FINGERPRINT_SCHEMA_V2,
    CHSP_MAGIC,
    HYBRID_ENVELOPE_BYTES,
    MHSP_INDEXER_RING_ENTRIES,
    MHSP_MAGIC,
    MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
    CascadeAttnLayer,
    CascadeHeader,
    CascadeKvType,
    CascadeMambaLayer,
    CascadeStatePage,
    HybridEnvelope,
    HybridRecurrentQuant,
    KvQuantKind,
    MongrelKVCompatibilityError,
    MongrelKVIntegrityError,
    MongrelKVSecurityError,
    MongrelKVValidationError,
    Qwen4GdnState,
    Qwen4Header,
    Qwen4IndexerState,
    Qwen4KvType,
    Qwen4LayerRow,
    Qwen4LayerState,
    Qwen4StatePage,
    compute_crc32,
    compute_sha256_hex,
    encode_chsp,
    encode_hybrid_kv_tensor,
    encode_mhsp,
    encode_mkkv_v1,
    encode_mkkv_v2,
    is_global_layer,
    parse_chsp,
    parse_mhsp,
    parse_mkkv,
    rebase_partial_rope_keys,
)

import mongrelkv_mlx
from mongrelkv_mlx import (
    MongrelKVAPIHandler,
    MongrelKVArguments,
    MongrelKVGenerationArguments,
    MongrelKVPageCache,
    MongrelKVResponseGenerator,
    generate_with_mongrelkv,
    hydrate_prompt_cache,
    prepare_and_hydrate_prompt_cache,
    warmup_mongrelkv_mlx,
)
import mongrelkv_mlx.hydrate as _hydrate_mod
from mongrelkv_mlx.cli import setup_arg_parser as setup_generate_arg_parser
from mongrelkv_mlx.server import setup_arg_parser as setup_server_arg_parser


def _fp(seed: int) -> bytes:
    return bytes([seed & 0xFF]) * 32


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


class _FakeDetokenizer:
    def __init__(self):
        self.last_segment = ""

    def reset(self):
        self.last_segment = ""

    def add_token(self, tok):
        self.last_segment = f"t{tok}"

    def finalize(self):
        self.last_segment = ""


class _FakeTokenizer(TokenizerWrapper):
    def __init__(self, tokens=None):
        self._detokenizer = _FakeDetokenizer()
        self._tokens = list(tokens) if tokens is not None else [1, 2, 3, 4, 5, 6]

    has_chat_template = False
    has_thinking = False
    has_tool_calling = False
    tool_parser = None
    eos_token_ids = {63}
    bos_token = None
    structural_markers = ()
    response_transitions = {}
    response_initial_state = None

    @property
    def detokenizer(self):
        return _FakeDetokenizer()

    def encode(self, text, add_special_tokens=True):
        return list(self._tokens)


class TestMongrelKVMlxAdapter(unittest.TestCase):
    """End-to-end verification of `adapters/mlx/` on stock unmodified `mlx-lm`."""

    def test_consumes_canonical_mongrelkv_on_stock_mlx_lm(self):
        if os.environ.get("MONGRELKV_EXPECT_STOCK_MLX_LM") == "1":
            self.assertIsNone(importlib.util.find_spec("mlx_lm.models.mongrelkv"))
        # Verify zero duplicated codec module inside adapters/mlx.
        self.assertIsNone(importlib.util.find_spec("mongrelkv_mlx.codec"))
        self.assertIs(mongrelkv_mlx.parse_mkkv, parse_mkkv)
        self.assertIs(mongrelkv_mlx.parse_mhsp, parse_mhsp)
        self.assertIs(mongrelkv_mlx.parse_chsp, parse_chsp)

    def test_proportional_rope_rebase_matches_mlx_fast_rope(self):
        rng = np.random.default_rng(19)
        head_dim = 64
        rope_dim = 16
        base = 1_000_000.0
        raw = rng.normal(0.0, 1.0, size=(1, 2, 5, head_dim)).astype(np.float32)
        rope = ProportionalRoPE(
            head_dim,
            rotated_dims=rope_dim,
            traditional=False,
            base=base,
        )
        k_pos0 = np.asarray(rope(mx.array(raw), offset=0), dtype=np.float32)
        k_pos17 = np.asarray(rope(mx.array(raw), offset=17), dtype=np.float32)
        rebased = rebase_partial_rope_keys(
            k_pos0,
            delta_pos=17,
            rope_dim=rope_dim,
            rope_base=base,
            rope_type="proportional",
        )
        self.assertLess(float(np.max(np.abs(rebased - k_pos17))), 1e-5)

    def test_bolt_sparse_4layer_hydration_pos_offset_and_server_isolation(self):
        mx.random.seed(61)
        layer_types = [
            "full_attention" if i in (5, 11, 17, 23) else "sliding_attention"
            for i in range(24)
        ]
        args_cfg = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=24,
            intermediate_size=64,
            num_attention_heads=2,
            head_dim=32,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            sliding_window=16,
            vocab_size=64,
            layer_types=layer_types,
            num_kv_shared_layers=0,
            attention_k_eq_v=False,
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "type": "default"},
                "full_attention": {
                    "rope_theta": 1_000_000.0,
                    "partial_rotary_factor": 0.25,
                    "type": "proportional",
                },
            },
        )
        model = gemma4_text.Model(args_cfg)
        page_tokens = [10, 11, 12]
        page_cache = model.make_cache()
        _ = model(mx.array([page_tokens], dtype=mx.int32), cache=page_cache)
        mx.eval([c.state for c in page_cache])
        layers_kv = {}
        for lid in (5, 11, 17, 23):
            k_mx, v_mx = page_cache[lid].keys_and_values()
            layers_kv[lid] = (
                np.transpose(np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2)),
                np.transpose(np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2)),
            )
        mkkv_blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=len(page_tokens),
            layers_kv=layers_kv,
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
        )

        # Direct hydration at pos_offset=0 leaves all 20 SWA RotatingKVCache entries untouched.
        fresh_cache = model.make_cache()
        res0 = hydrate_prompt_cache(model, fresh_cache, parse_mkkv(mkkv_blob))
        self.assertEqual(res0.populated_layers, (5, 11, 17, 23))
        self.assertEqual(len(res0.untouched_swa_layers), 20)
        for lid in res0.untouched_swa_layers:
            self.assertIsInstance(fresh_cache[lid], RotatingKVCache)
            self.assertTrue(fresh_cache[lid].empty())

        # End-to-end pos_offset=4 via generate_with_mongrelkv + MongrelKVResponseGenerator + auto local base fp.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = root / "local_model"
            page_dir = root / "pages"
            model_dir.mkdir()
            page_dir.mkdir()
            good_fp = hashlib.sha256(b"bolt-vo-good").hexdigest()
            bad_fp = hashlib.sha256(b"bolt-vo-bad").hexdigest()
            (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {"schema": BASE_FINGERPRINT_SCHEMA_V2, "vo_basis_sha256": good_fp}
                ),
                encoding="utf-8",
            )

            def _canon_manifest(**overrides):
                m = {
                    "memory_id": 1,
                    "revision_id": 1,
                    "parent_id": None,
                    "lineage_id": 1,
                    "principal_scope": [1, 1],
                    "policy_generation": 1,
                    "transaction_generation": 1,
                    "valid_from_ts": 0,
                    "valid_to_ts": 0,
                    "content_hash": "",
                    "source_byte_ranges": [],
                    "tokenizer_fingerprint": "",
                    "token_ids": [],
                    "byte_token_map": [],
                    "embedder_fingerprint": "",
                    "representation_kind": "mongrel_kv",
                    "model_fingerprint": "",
                    "adapter_fingerprint": None,
                    "layer_set": [5, 11, 17, 23],
                    "shape": [4, len(page_tokens), 2],
                    "dtype": "mixed_v2",
                    "quantization": "mixed_v2",
                    "position_contract": "rope_origin_0",
                    "payload_reference": "ok.mkkv",
                    "checksum": "",
                }
                m.update(overrides)
                return m

            (page_dir / "ok.mkkv").write_bytes(mkkv_blob)
            (page_dir / "ok.manifest.json").write_text(
                json.dumps(
                    _canon_manifest(
                        base_fingerprint={
                            "schema": BASE_FINGERPRINT_SCHEMA_V2,
                            "vo_basis_sha256": good_fp,
                        }
                    )
                ),
                encoding="utf-8",
            )
            (page_dir / "bad_fp.mkkv").write_bytes(mkkv_blob)
            (page_dir / "bad_fp.manifest.json").write_text(
                json.dumps(
                    _canon_manifest(
                        base_fingerprint={
                            "schema": BASE_FINGERPRINT_SCHEMA_V2,
                            "vo_basis_sha256": bad_fp,
                        }
                    )
                ),
                encoding="utf-8",
            )

            # Negative pos_offset fails closed in generate_with_mongrelkv!
            with self.assertRaises(MongrelKVValidationError):
                generate_with_mongrelkv(
                    model,
                    _FakeTokenizer([1, 2, 3, 4, 5, 6]),
                    "sys+user",
                    page_dir / "ok.mkkv",
                    pos_offset=-1,
                    max_tokens=2,
                )

            # Stale reused SWA cache fails closed during sparse MKKV hydration!
            stale_cache = model.make_cache()
            _ = model(mx.array([[1, 2]], dtype=mx.int32), cache=stale_cache)
            mx.eval([c.state for c in stale_cache])
            # Reset only global caches to 0, leaving SWA layers stale at offset=2!
            for lid in (5, 11, 17, 23):
                stale_cache[lid].keys = None
                stale_cache[lid].values = None
                stale_cache[lid].offset = 0
            with self.assertRaises(MongrelKVCompatibilityError):
                hydrate_prompt_cache(
                    model, stale_cache, parse_mkkv(mkkv_blob), pos_offset=0
                )

            # captured_token_origin > 0 with pos_offset=0 performs negative delta RoPE rebasing!
            (page_dir / "origin10.mkkv").write_bytes(mkkv_blob)
            (page_dir / "origin10.manifest.json").write_text(
                json.dumps(
                    _canon_manifest(
                        captured_token_origin=10,
                        base_fingerprint={
                            "schema": BASE_FINGERPRINT_SCHEMA_V2,
                            "vo_basis_sha256": good_fp,
                        },
                    )
                ),
                encoding="utf-8",
            )
            _, hyd_orig = generate_with_mongrelkv(
                model,
                _FakeTokenizer([1, 2, 3, 4, 5, 6]),
                "sys+user",
                page_dir / "origin10.mkkv",
                pos_offset=4,
                max_tokens=2,
                return_hydration=True,
            )
            self.assertEqual(hyd_orig.extra_metadata["captured_token_origin"], 10)
            self.assertEqual(hyd_orig.extra_metadata["delta_pos"], -6)

            out_text, hyd = generate_with_mongrelkv(
                model,
                _FakeTokenizer([1, 2, 3, 4, 5, 6]),
                "sys+user",
                page_dir / "ok.mkkv",
                pos_offset=4,
                max_tokens=2,
                return_hydration=True,
            )
            self.assertIsInstance(out_text, str)
            self.assertEqual(hyd.pos_offset, 4)

            with self.assertRaises(MongrelKVValidationError):
                prepare_and_hydrate_prompt_cache(
                    model, [1, 2, 3, 4], parse_mkkv(mkkv_blob), pos_offset=4
                )

            provider = SimpleNamespace(
                model=model,
                tokenizer=_FakeTokenizer([1, 2, 3, 4, 5, 6]),
                draft_model=None,
                processor=None,
                model_key=(str(model_dir), None, None),
                is_batchable=True,
                cli_args=SimpleNamespace(
                    model=str(model_dir),
                    prefill_step_size=64,
                    kv_bits=None,
                    kv_group_size=64,
                    quantized_kv_start=5000,
                    mongrel_kv_dir=str(page_dir),
                    mongrel_kv_page=None,
                ),
            )
            lru = LRUPromptCache(max_size=10)
            sentinel = model.make_cache()
            lru.insert_cache(provider.model_key, [1, 2, 3, 4, 5, 6], sentinel)

            rg = MongrelKVResponseGenerator.__new__(MongrelKVResponseGenerator)
            rg.model_provider = provider
            rg.prompt_cache = lru
            rg._is_distributed = False

            gen_ok = MongrelKVGenerationArguments(
                model=ModelDescription(str(model_dir), "default_model", None),
                sampling=SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.1),
                logits=LogitsProcessorArguments(None, 0.0, 20, 0.0, 20, 0.0, 20),
                stop_words=[],
                max_tokens=2,
                num_draft_tokens=0,
                logprobs=False,
                top_logprobs=-1,
                seed=None,
                chat_template_kwargs=None,
                mongrel_kv=MongrelKVArguments(
                    page="ok.mkkv", pos_offset=4, from_request=True
                ),
            )
            self.assertTrue(rg._is_batchable(type("a", (object,), {"seed": None})))
            self.assertFalse(rg._is_batchable(gen_ok))

            rq = Queue()
            rg._serve_single(
                (rq, CompletionRequest("text", "sys+user", [], None, None), gen_ok),
                mx.default_stream(mx.default_device()),
            )
            items = []
            while not rq.empty():
                items.append(rq.get())
            self.assertFalse(any(isinstance(x, Exception) for x in items), items)
            self.assertEqual(len(lru), 1)
            cached, rest = lru.fetch_nearest_cache(
                provider.model_key, [1, 2, 3, 4, 5, 6]
            )
            self.assertEqual(rest, [])
            self.assertTrue(cached[5].empty())

            # Auto-enforced local model fingerprint rejects mismatched page fail-closed.
            gen_bad = MongrelKVGenerationArguments(
                model=ModelDescription(str(model_dir), "default_model", None),
                sampling=SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.1),
                logits=LogitsProcessorArguments(None, 0.0, 20, 0.0, 20, 0.0, 20),
                stop_words=[],
                max_tokens=2,
                num_draft_tokens=0,
                logprobs=False,
                top_logprobs=-1,
                seed=None,
                chat_template_kwargs=None,
                mongrel_kv=MongrelKVArguments(
                    page="bad_fp.mkkv", pos_offset=4, from_request=True
                ),
            )
            rq_bad = Queue()
            rg._serve_single(
                (
                    rq_bad,
                    CompletionRequest("text", "sys+user", [], None, None),
                    gen_bad,
                ),
                mx.default_stream(mx.default_device()),
            )
            # Request supplying a matching forged mongrel_kv_base_fingerprint for bad_fp.mkkv
            # MUST NOT disable automatic local model base-fingerprint enforcement!
            gen_bypass = MongrelKVGenerationArguments(
                model=ModelDescription(str(model_dir), "default_model", None),
                sampling=SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.1),
                logits=LogitsProcessorArguments(None, 0.0, 20, 0.0, 20, 0.0, 20),
                stop_words=[],
                max_tokens=2,
                num_draft_tokens=0,
                logprobs=False,
                top_logprobs=-1,
                seed=None,
                chat_template_kwargs=None,
                mongrel_kv=MongrelKVArguments(
                    page="bad_fp.mkkv",
                    pos_offset=4,
                    base_fingerprint=bad_fp,
                    from_request=True,
                ),
            )
            rq_bypass = Queue()
            rg._serve_single(
                (
                    rq_bypass,
                    CompletionRequest("text", "sys+user", [], None, None),
                    gen_bypass,
                ),
                mx.default_stream(mx.default_device()),
            )
            self.assertIsInstance(rq_bypass.get(), MongrelKVSecurityError)

    def test_qwen4_mhsp_and_cascade3_chsp_exact_continuation_parity(self):
        # 1. Qwen4 MHSP v1/v2 with live sparse QSAIndexer (n_pos=12 > budget=8) + PLE.
        mx.random.seed(23)
        qwen_cfg = qwen4_exp.ModelArgs(
            model_type="qwen4_exp",
            text_config={
                "hidden_size": 32,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "vocab_size": 64,
                "rms_norm_eps": 1e-6,
                "rope_parameters": {
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.25,
                },
                "eos_token_id": 63,
                "num_experts": 2,
                "num_experts_per_tok": 1,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 2,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "linear_conv_kernel_dim": 4,
                "hc_count": 2,
                "hc_lowrank": 4,
                "indexer_n_heads": 2,
                "indexer_kv_heads": 1,
                "indexer_head_dim": 16,
                "indexer_budget": 8,
                "indexer_compress_ratio": 4,
                "ngram_size": 3,
                "heads_per_ngram": 2,
                "ngram_vocab_size_base": 16,
                "ple_embed_dim": 16,
                "ple_layer_ids": [2],
                "ple_conv_kernel_size": 3,
                "layer_types": ["full_attention", "linear_attention"],
            },
        )
        qmodel = qwen4_exp.Model(qwen_cfg)
        qprefix = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
        qcont = [13, 14]
        qref_cache = qmodel.make_cache()
        _ = qmodel(mx.array([qprefix], dtype=mx.int32), cache=qref_cache)
        mx.eval([c.state for c in qref_cache])

        k_mx, v_mx = qref_cache[0][0].keys_and_values()
        idx_k, idx_v = qref_cache[0][1].keys_and_values()
        k_t = np.transpose(np.asarray(k_mx, dtype=np.float32)[0], (1, 0, 2))
        v_t = np.transpose(np.asarray(v_mx, dtype=np.float32)[0], (1, 0, 2))
        n_pos = len(qprefix)
        ring = np.zeros((MHSP_INDEXER_RING_ENTRIES, 16), dtype=np.float32)
        raw_idx_np = np.asarray(idx_k, dtype=np.float32)[0, 0]
        for p in range(n_pos):
            ring[p & (MHSP_INDEXER_RING_ENTRIES - 1)] = raw_idx_np[p]
        blk_idx_np = np.asarray(idx_v, dtype=np.float32)[0, 0]
        pooled = np.stack(
            [blk_idx_np[(b + 1) * 4 - 1] for b in range(n_pos // 4)], axis=0
        )
        qh = Qwen4Header(
            hidden=32,
            n_layers=2,
            n_qsa=1,
            n_gdn=1,
            n_kv_heads=2,
            head_dim=32,
            idx_hd=16,
            idx_kpool=4,
            ple_index=1,
            hc=2,
            gdn_nk=2,
            gdn_nv=2,
            gdn_dk=8,
            gdn_dv=8,
            gdn_dconv=4,
            ple_conv_k=3,
            ple_ngram=3,
            vocab=64,
            kv_type=Qwen4KvType.F16,
            has_mtp=0,
        )
        qtok_hist = np.array(qprefix, dtype=np.int32)
        qprefix_sha = hashlib.sha256(
            np.ascontiguousarray(qtok_hist, dtype="<u4").tobytes()
        ).digest()
        qpage = Qwen4StatePage(
            envelope=HybridEnvelope(
                magic=MHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=HYBRID_ENVELOPE_BYTES + 76,
                payload_bytes=0,
                n_pos=n_pos,
                tmax=128,
                model_fingerprint=_fp(1),
                tokenizer_fingerprint=_fp(2),
                adapter_fingerprint=_fp(3),
                prefix_token_sha256=qprefix_sha,
            ),
            header=qh,
            layers=(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=0,
                        layer_type=2,
                        presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                        pool_stride=4,
                        n_pool=n_pos // 4,
                    ),
                    k_bytes=encode_hybrid_kv_tensor(k_t, Qwen4KvType.F16),
                    v_bytes=encode_hybrid_kv_tensor(v_t, Qwen4KvType.F16),
                    indexer=Qwen4IndexerState(ring=ring, pooled_keys=pooled),
                ),
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=1,
                        layer_type=1,
                        presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                        pool_stride=1,
                        n_pool=n_pos,
                    ),
                    gdn=Qwen4GdnState(
                        conv_state=np.asarray(qref_cache[1][0], dtype=np.float32)[0],
                        state=np.asarray(qref_cache[1][1], dtype=np.float32)[0],
                    ),
                ),
            ),
            ple_conv=np.asarray(qref_cache[1][2], dtype=np.float32)[0].reshape(
                2, 3, 2, 32
            ),
            tok_hist=np.array(qprefix, dtype=np.int32),
            last_h_nextn=np.zeros((2, 32), dtype=np.float32),
        )
        qref_logits = np.asarray(
            qmodel(mx.array([qcont], dtype=mx.int32), cache=qref_cache),
            dtype=np.float32,
        )
        for q in (HybridRecurrentQuant.FP32, HybridRecurrentQuant.INT8_G32):
            parsed = parse_mhsp(encode_mhsp(qpage, q))
            fresh = qmodel.make_cache()
            hydrate_prompt_cache(qmodel, fresh, parsed)
            self.assertEqual(fresh[1][1].dtype, mx.float32)
            got = np.asarray(
                qmodel(mx.array([qcont], dtype=mx.int32), cache=fresh),
                dtype=np.float32,
            )
            self.assertGreater(_cosine(qref_logits, got), 0.9999)
            self.assertEqual(
                np.argmax(qref_logits, axis=-1).tolist(),
                np.argmax(got, axis=-1).tolist(),
            )

        # Strict MHSP fail-closed check: mismatched ple_index rejected.
        with self.assertRaisesRegex(MongrelKVCompatibilityError, "ple_index"):
            hydrate_prompt_cache(
                None, [ArraysCache(4), ArraysCache(2)], parse_mhsp(encode_mhsp(qpage))
            )

        # 2. Cascade 3 CHSP v1/v2 exact continuation parity.
        mx.random.seed(29)
        ccfg = nemotron_h.ModelArgs(
            model_type="nemotron_h",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            max_position_embeddings=128,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=32,
            attention_bias=False,
            mamba_num_heads=2,
            mamba_head_dim=16,
            mamba_proj_bias=False,
            ssm_state_size=8,
            conv_kernel=4,
            n_groups=2,
            mlp_bias=False,
            layer_norm_epsilon=1e-5,
            use_bias=False,
            use_conv_bias=True,
            hybrid_override_pattern=["M", "-", "M", "*", "-"],
        )
        cmodel = nemotron_h.Model(ccfg)
        cprefix = [4, 5, 6, 7, 8, 9]
        ccont = [10, 11]
        cref = cmodel.make_cache()
        _ = cmodel(mx.array([cprefix], dtype=mx.int32), cache=cref)
        mx.eval([c.state for c in cref])
        ck, cv = cref[2].keys_and_values()
        chdr = CascadeHeader(
            hidden=32,
            n_mamba=2,
            n_attn=1,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            rope_dim=0,
            ssm_conv_kernel=4,
            ssm_inner_size=32,
            ssm_n_groups=2,
            ssm_state_size=8,
            ssm_n_heads=2,
            ssm_head_dim=16,
            kv_type=CascadeKvType.Q8_0,
            last_hidden_valid=1,
            position_contract=b"engine_post_rope",
            layer_pattern=b"M-M*-",
        )
        cpage = CascadeStatePage(
            envelope=HybridEnvelope(
                magic=CHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=HYBRID_ENVELOPE_BYTES
                + 58
                + len(chdr.position_contract)
                + len(chdr.layer_pattern),
                payload_bytes=0,
                n_pos=len(cprefix),
                tmax=128,
                model_fingerprint=_fp(5),
                tokenizer_fingerprint=_fp(6),
                adapter_fingerprint=_fp(7),
                prefix_token_sha256=_fp(8),
            ),
            header=chdr,
            mamba_layers=tuple(
                CascadeMambaLayer(
                    conv_state=np.asarray(cref[i][0], dtype=np.float32)[0],
                    ssm_state=np.asarray(cref[i][1], dtype=np.float32)[0],
                )
                for i in (0, 1)
            ),
            attn_layers=(
                CascadeAttnLayer(
                    k_bytes=encode_hybrid_kv_tensor(
                        np.transpose(np.asarray(ck, dtype=np.float32)[0], (1, 0, 2)),
                        CascadeKvType.Q8_0,
                    ),
                    v_bytes=encode_hybrid_kv_tensor(
                        np.transpose(np.asarray(cv, dtype=np.float32)[0], (1, 0, 2)),
                        CascadeKvType.Q8_0,
                    ),
                ),
            ),
            last_hidden=np.zeros((32,), dtype=np.float32),
        )
        cref_logits = np.asarray(
            cmodel(mx.array([ccont], dtype=mx.int32), cache=cref), dtype=np.float32
        )
        for q in (HybridRecurrentQuant.FP32, HybridRecurrentQuant.INT8_G32):
            parsed = parse_chsp(encode_chsp(cpage, q))
            fresh = cmodel.make_cache()
            hydrate_prompt_cache(cmodel, fresh, parsed)
            self.assertEqual(fresh[0][1].dtype, mx.float32)
            got = np.asarray(
                cmodel(mx.array([ccont], dtype=mx.int32), cache=fresh), dtype=np.float32
            )
            self.assertGreater(_cosine(cref_logits, got), 0.9999)
            self.assertEqual(
                np.argmax(cref_logits, axis=-1).tolist(),
                np.argmax(got, axis=-1).tolist(),
            )

    def test_cli_parsers_and_server_http_400_rewriting(self):
        gen_defaults = setup_generate_arg_parser().parse_args([])
        self.assertIsNone(gen_defaults.mongrel_kv_page)
        self.assertEqual(gen_defaults.mongrel_kv_pos_offset, 0)

        srv_defaults = setup_server_arg_parser().parse_args([])
        self.assertIsNone(srv_defaults.mongrel_kv_page)
        self.assertIsNone(srv_defaults.mongrel_kv_dir)

        for exc, expected_code in (
            (MongrelKVSecurityError("bad fp"), 400),
            (RuntimeError("missing model"), 404),
        ):
            h = MongrelKVAPIHandler.__new__(MongrelKVAPIHandler)
            h.headers = {}
            h.body = {}
            h.stream = False
            h.max_tokens = 16
            h.temperature = 0.0
            h.top_p = 1.0
            h.top_k = 0
            h.min_p = 0.0
            h.num_draft_tokens = 0
            h.repetition_penalty = 0.0
            h.repetition_context_size = 20
            h.presence_penalty = 0.0
            h.presence_context_size = 20
            h.frequency_penalty = 0.0
            h.frequency_context_size = 20
            h.logprobs = False
            h.top_logprobs = -1
            h.xtc_probability = 0.0
            h.xtc_threshold = 0.1
            h.requested_model = "default_model"
            h.requested_draft_model = "default_model"
            h.adapter = None
            h.seed = None
            h.logit_bias = None
            h.stop = None
            h.chat_template_kwargs = None
            h.stream_options = None
            h.request_id = "cmpl-adapter"
            h.object_type = "text_completion"
            h.mongrel_kv_args = MongrelKVArguments(page="ok.mkkv", from_request=True)
            h.wfile = io.BytesIO()
            codes = []
            h.send_response = lambda code: codes.append(code)
            h.send_header = lambda *_a: None
            h.end_headers = lambda: None

            def _raise_fn(*_a, _exc=exc, **_kw):
                raise _exc

            h.response_generator = SimpleNamespace(
                cli_args=SimpleNamespace(allowed_origins=["*"]),
                generate=_raise_fn,
            )
            h.handle_completion(CompletionRequest("text", "hi", [], None, None), [])
            self.assertEqual(codes, [expected_code])

    def test_round2_audit_thinking_flat_rope_and_expired_swa_regressions(self):
        from mongrelkv_mlx.cli import main as cli_main
        from mongrelkv_mlx.hydrate import _infer_layer_rope_params

        # 1. [P1-5a/b] _infer_layer_rope_params rejects YaRN / mscale / unsupported types on
        #    BOTH flat cfg.rope_scaling AND flat non-nested cfg.rope_parameters!
        class _DummyRoPE:
            dims = 64
            base = 10000.0
            scale = 1.0
            traditional = False

        _DummyRoPE.__name__ = "RoPE"
        for cfg in (
            SimpleNamespace(
                rope_scaling={"type": "yarn", "factor": 4.0, "mscale": 1.2}
            ),
            SimpleNamespace(
                rope_parameters={"rope_type": "yarn", "factor": 2.0, "ext_factor": 1.0}
            ),
            SimpleNamespace(rope_scaling={"rope_type": "default", "factor": 2.0}),
        ):
            attn = SimpleNamespace(rope=_DummyRoPE(), config=cfg, is_sliding=False)
            model = SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)], args=cfg)
            with self.assertRaises(MongrelKVCompatibilityError):
                _infer_layer_rope_params(model, 0, 64)

        # 2. [P1-5c] prepare_and_hydrate_prompt_cache clears expired pre-window SWA entries
        #    when pos_offset > 0 and page.n_tokens >= swa_cache.max_size.
        mx.random.seed(99)
        bolt_args = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=32,
            num_hidden_layers=24,
            intermediate_size=64,
            num_attention_heads=2,
            head_dim=32,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            vocab_size=64,
            sliding_window=16,
            sliding_window_pattern=6,
            rope_parameters={
                "full_attention": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1_000_000.0,
                    "rope_type": "proportional",
                },
                "sliding_attention": {
                    "rope_theta": 10_000.0,
                    "rope_type": "default",
                },
            },
            layer_types=[
                "full_attention" if lid in (5, 11, 17, 23) else "sliding_attention"
                for lid in range(24)
            ],
            num_kv_shared_layers=0,
            use_double_wide_mlp=False,
            attention_k_eq_v=False,
        )
        bolt_model = gemma4_text.Model(bolt_args)
        n_doc = 20  # >= sliding_window=16!
        layers_kv = {
            lid: (
                np.zeros((n_doc, 2, 64), dtype=np.float32),
                np.zeros((n_doc, 2, 64), dtype=np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        mkkv_page = parse_mkkv(
            encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.BF16,
                n_tokens=n_doc,
                n_kv_heads=2,
                layers_kv=layers_kv,
                strict_bolt_geometry=False,
            ),
            strict_bolt_geometry=False,
        )
        cache, cont, hyd = prepare_and_hydrate_prompt_cache(
            bolt_model,
            [1, 2, 3, 4, 5, 6],
            mkkv_page,
            pos_offset=4,
            dtype=mx.float32,
        )
        self.assertEqual(cont, [5, 6])
        self.assertEqual(hyd.pos_offset, 4)
        self.assertEqual(cache[5].offset, 24)
        # Every untouched SWA RotatingKVCache MUST be cleared (empty, offset == 0)!
        self.assertTrue(isinstance(cache[0], RotatingKVCache))
        self.assertTrue(cache[0].empty())
        self.assertEqual(cache[0].offset, 0)

        # 3. [P1-4] enable_thinking == true / reasoning mode rejected fail-closed in BOTH
        #    server APIHandler, ResponseGenerator._serve_single, and CLI main!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            page_path = root / "p.mkkv"
            page_path.write_bytes(
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.BF16,
                    n_tokens=2,
                    n_kv_heads=2,
                    layers_kv={
                        lid: (
                            np.zeros((2, 2, 64), dtype=np.float32),
                            np.zeros((2, 2, 64), dtype=np.float32),
                        )
                        for lid in (5, 11, 17, 23)
                    },
                    strict_bolt_geometry=False,
                )
            )
            for bad_body, bad_server_tpl in (
                (
                    {
                        "mongrel_kv_page": "p.mkkv",
                        "chat_template_kwargs": {"enable_thinking": True},
                    },
                    {},
                ),
                (
                    {"mongrel_kv_page": "p.mkkv", "enable_thinking": True},
                    {},
                ),
                (
                    {"mongrel_kv_page": "p.mkkv", "reasoning_effort": "high"},
                    {},
                ),
                (
                    {"mongrel_kv_page": "p.mkkv"},
                    {"enable_thinking": True},
                ),
            ):
                handler = MongrelKVAPIHandler.__new__(MongrelKVAPIHandler)
                handler.body = bad_body
                handler.response_generator = SimpleNamespace(
                    cli_args=SimpleNamespace(
                        mongrel_kv_dir=str(root),
                        mongrel_kv_page=None,
                        mongrel_kv_system_prompt_sha256=None,
                        mongrel_kv_base_fingerprint=None,
                        chat_template_args=bad_server_tpl,
                    )
                )
                with self.assertRaises(ValueError):
                    handler._validate_mongrel_kv_parameters()

            # ResponseGenerator._serve_single rejects initial_state="reasoning".
            fake_tok = SimpleNamespace(
                has_thinking=True,
                has_tool_calling=False,
                tool_parser=None,
                encode=lambda s, add_special_tokens=True: [1, 2],
            )
            gen = MongrelKVResponseGenerator.__new__(MongrelKVResponseGenerator)
            gen.model_provider = SimpleNamespace(
                model=bolt_model,
                tokenizer=fake_tok,
                draft_model=None,
                model_key=None,
                cli_args=SimpleNamespace(
                    mongrel_kv_dir=str(root),
                    mongrel_kv_hmac_key_file=None,
                    chat_template_args={},
                    prefill_step_size=64,
                    kv_bits=None,
                    kv_group_size=64,
                    quantized_kv_start=0,
                    model=None,
                ),
            )
            gen._tokenize = lambda _t, _r, _a: ([1, 2], None, None, "reasoning", None)
            rq: Queue = Queue()
            req_args = MongrelKVGenerationArguments(
                model=ModelDescription("m", "default_model", None),
                sampling=SamplingArguments(0.0, 1.0, 0, 0.0, 0.0, 0.1),
                logits=LogitsProcessorArguments(None, 0.0, 20, 0.0, 20, 0.0, 20),
                stop_words=[],
                max_tokens=4,
                num_draft_tokens=0,
                logprobs=False,
                top_logprobs=-1,
                seed=None,
                chat_template_kwargs={},
                mongrel_kv=MongrelKVArguments(page="p.mkkv", from_request=True),
            )
            gen._serve_single(
                (rq, CompletionRequest("text", "hi", [], None, None), req_args),
                mx.default_stream(mx.default_device()),
            )
            err = rq.get()
            self.assertIsInstance(err, MongrelKVCompatibilityError)

            # CLI rejects --chat-template-config '{"enable_thinking": true}' with --mongrel-kv-page.
            with self.assertRaises(ValueError):
                cli_main(
                    [
                        "--mongrel-kv-page",
                        str(page_path),
                        "--chat-template-config",
                        '{"enable_thinking": true}',
                    ]
                )

    def test_p1_5_transactional_rollback_idx_and_recurrent_caches(self):
        """P1.5: Failed commit rolls back RotatingKVCache._idx and MHSP/CHSP recurrent slots."""
        from mlx_lm.models.cache import KVCache
        from mongrelkv.mkkv import SCOPE_LAYERS, is_global_layer

        # 1. RotatingKVCache _idx rollback on MKKV failure during Phase-2 commit
        all_lids = SCOPE_LAYERS["full_0_23"]
        blob = encode_mkkv_v1(
            scope="full_0_23",
            quant=KvQuantKind.BF16,
            n_tokens=2,
            layers_kv={
                lid: (
                    np.zeros((2, 2, 32), dtype=np.float32),
                    np.zeros((2, 2, 32), dtype=np.float32),
                )
                for lid in all_lids
            },
        )
        page = parse_mkkv(blob)
        # Pre-fill all layers to offset=2 so rot0 has non-zero _idx=2 before failing on rot1
        cache = [
            KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=8)
            for lid in range(max(all_lids) + 1)
        ]
        seed_kv = mx.zeros((1, 2, 2, 32), dtype=mx.bfloat16)
        for c in cache:
            c.update_and_fetch(seed_kv, seed_kv)
        rot0 = cache[0]
        rot1 = cache[1]
        assert isinstance(rot0, RotatingKVCache) and isinstance(rot1, RotatingKVCache)
        self.assertEqual(rot0.offset, 2)
        self.assertEqual(rot0._idx, 2)
        orig_u = rot1.update_and_fetch

        def _boom(*_a, **_kw):
            raise RuntimeError("injected commit failure")

        rot1.update_and_fetch = _boom  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            hydrate_prompt_cache(
                None,
                cache,
                page,
                pos_offset=2,
                captured_token_origin=2,
            )
        self.assertEqual(rot0.offset, 2)
        self.assertEqual(rot0._idx, 2)
        rot1.update_and_fetch = orig_u  # type: ignore[method-assign]

        # 2. CHSP rollback restores Mamba ArraysCache slots when Attn update_and_fetch fails!
        chsp_blob = (
            Path(__file__).resolve().parents[3]
            / "conformance"
            / "positive"
            / "chsp_v1.chsp"
        ).read_bytes()
        chsp_page = parse_chsp(chsp_blob)
        chsp_caches = [
            ArraysCache(size=2) if ch == ord("M") else KVCache()
            for ch in chsp_page.header.layer_pattern
            if ch in (ord("M"), ord("*"), ord("A"))
        ]
        m_cache = next(c for c in chsp_caches if isinstance(c, ArraysCache))
        a_cache = next(c for c in chsp_caches if isinstance(c, KVCache))
        a_cache.update_and_fetch = _boom  # type: ignore[method-assign]
        with self.assertRaises(RuntimeError):
            hydrate_prompt_cache(None, chsp_caches, chsp_page)
        self.assertIsNone(m_cache[0])
        self.assertIsNone(m_cache[1])
        self.assertIsNone(a_cache.keys)
        self.assertEqual(a_cache.offset, 0)

    def test_direct_bf16_f16_lazy_hydration_batched_finiteness_and_vectorized_mhsp(self):
        from mlx_lm.models.cache import CacheList, KVCache
        from mongrelkv.mkkv import is_global_layer

        # 1. Direct BF16 hydration from decode_tensors=False matches eager FP32 hydration bit-for-bit
        #    for delta_pos == 0 (all target dtypes) and delta_pos != 0 (RoPE rebase on K, direct V).
        rng = np.random.default_rng(2026)
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.5, size=(6, 2, 64)).astype(np.float32),
                rng.normal(0.0, 0.5, size=(6, 2, 64)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        bf16_blob = encode_mkkv_v1(
            scope="fa_5_11_17_23",
            quant=KvQuantKind.BF16,
            n_tokens=6,
            n_kv_heads=2,
            layers_kv=layers_kv,
            strict_bolt_geometry=False,
        )
        v2_blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=6,
            n_kv_heads=2,
            layers_kv=layers_kv,
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.BF16,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
            strict_bolt_geometry=False,
        )

        for blob in (bf16_blob, v2_blob):
            eager_page = parse_mkkv(blob, strict_bolt_geometry=False, decode_tensors=True)
            lazy_page = parse_mkkv(blob, strict_bolt_geometry=False, decode_tensors=False)
            self.assertFalse(lazy_page.has_decoded_tensors)

            for target_dtype in (mx.bfloat16, mx.float16, mx.float32):
                c_eager = [
                    KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=16)
                    for lid in range(24)
                ]
                c_lazy = [
                    KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=16)
                    for lid in range(24)
                ]
                hydrate_prompt_cache(None, c_eager, eager_page, dtype=target_dtype)
                hydrate_prompt_cache(None, c_lazy, lazy_page, dtype=target_dtype)
                for lid in (5, 11, 17, 23):
                    ek, ev = c_eager[lid].keys_and_values()
                    lk, lv = c_lazy[lid].keys_and_values()
                    self.assertEqual(lk.dtype, target_dtype)
                    self.assertEqual(lv.dtype, target_dtype)
                    np.testing.assert_array_equal(
                        np.asarray(lk.astype(mx.float32)),
                        np.asarray(ek.astype(mx.float32)),
                    )
                    np.testing.assert_array_equal(
                        np.asarray(lv.astype(mx.float32)),
                        np.asarray(ev.astype(mx.float32)),
                    )

            # Non-zero delta_pos (RoPE rebasing) on lazy page matches eager page bit-for-bit.
            c_eager_r = [
                KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=16)
                for lid in range(24)
            ]
            c_lazy_r = [
                KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=16)
                for lid in range(24)
            ]
            hydrate_prompt_cache(
                None,
                c_eager_r,
                eager_page,
                pos_offset=0,
                captured_token_origin=5,
                dtype=mx.bfloat16,
                rope_dim=16,
                rope_base=1_000_000.0,
                rope_type="proportional",
            )
            hydrate_prompt_cache(
                None,
                c_lazy_r,
                lazy_page,
                pos_offset=0,
                captured_token_origin=5,
                dtype=mx.bfloat16,
                rope_dim=16,
                rope_base=1_000_000.0,
                rope_type="proportional",
            )
            for lid in (5, 11, 17, 23):
                ek, ev = c_eager_r[lid].keys_and_values()
                lk, lv = c_lazy_r[lid].keys_and_values()
                np.testing.assert_array_equal(
                    np.asarray(lk.astype(mx.float32)),
                    np.asarray(ek.astype(mx.float32)),
                )
                np.testing.assert_array_equal(
                    np.asarray(lv.astype(mx.float32)),
                    np.asarray(ev.astype(mx.float32)),
                )

        # 2. Batched finiteness check fails closed atomically with ZERO cache mutation on FP16 overflow!
        overflow_layers = {
            lid: (
                np.full((2, 2, 64), 100000.0 if lid == 23 else 0.5, dtype=np.float32),
                np.full((2, 2, 64), 0.5, dtype=np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        overflow_blob = encode_mkkv_v1(
            scope="fa_5_11_17_23",
            quant=KvQuantKind.BF16,
            n_tokens=2,
            n_kv_heads=2,
            layers_kv=overflow_layers,
            strict_bolt_geometry=False,
        )
        overflow_page = parse_mkkv(
            overflow_blob, strict_bolt_geometry=False, decode_tensors=False
        )
        ov_caches = [
            KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=16)
            for lid in range(24)
        ]
        with self.assertRaises(MongrelKVValidationError):
            hydrate_prompt_cache(None, ov_caches, overflow_page, dtype=mx.float16)
        # Earlier layers 5, 11, 17 MUST remain completely untouched!
        for lid in (5, 11, 17, 23):
            self.assertTrue(ov_caches[lid].empty())
            self.assertEqual(ov_caches[lid].offset, 0)

        # 3. Vectorized MHSP indexer hydration matches scalar loop exactly when n_pos > 64 (ring wrap!).
        n_pos = 76
        stride = 4
        n_pool = n_pos // stride
        idx_hd = 8
        ring = rng.normal(0.0, 1.0, size=(MHSP_INDEXER_RING_ENTRIES, idx_hd)).astype(
            np.float32
        )
        pooled = rng.normal(0.0, 1.0, size=(n_pool, idx_hd)).astype(np.float32)
        k_t = rng.normal(0.0, 0.5, size=(n_pos, 2, 32)).astype(np.float32)
        v_t = rng.normal(0.0, 0.5, size=(n_pos, 2, 32)).astype(np.float32)
        qh = Qwen4Header(
            hidden=16,
            n_layers=1,
            n_qsa=1,
            n_gdn=0,
            n_kv_heads=2,
            head_dim=32,
            idx_hd=idx_hd,
            idx_kpool=stride,
            ple_index=0,
            hc=1,
            gdn_nk=1,
            gdn_nv=1,
            gdn_dk=4,
            gdn_dv=4,
            gdn_dconv=2,
            ple_conv_k=2,
            ple_ngram=1,
            vocab=128,
            kv_type=Qwen4KvType.F16,
            has_mtp=0,
        )
        tok_hist = np.arange(n_pos, dtype=np.int32)
        qpage = Qwen4StatePage(
            envelope=HybridEnvelope(
                magic=MHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=HYBRID_ENVELOPE_BYTES + 76,
                payload_bytes=0,
                n_pos=n_pos,
                tmax=128,
                model_fingerprint=_fp(1),
                tokenizer_fingerprint=_fp(2),
                adapter_fingerprint=_fp(3),
                prefix_token_sha256=hashlib.sha256(
                    np.ascontiguousarray(tok_hist, dtype="<u4").tobytes()
                ).digest(),
            ),
            header=qh,
            layers=(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=0,
                        layer_type=2,
                        presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                        pool_stride=stride,
                        n_pool=n_pool,
                    ),
                    k_bytes=encode_hybrid_kv_tensor(k_t, Qwen4KvType.F16),
                    v_bytes=encode_hybrid_kv_tensor(v_t, Qwen4KvType.F16),
                    indexer=Qwen4IndexerState(ring=ring, pooled_keys=pooled),
                ),
            ),
            ple_conv=np.zeros((1, 1, 1, 16), dtype=np.float32),
            tok_hist=tok_hist,
            last_h_nextn=np.zeros((1, 16), dtype=np.float32),
        )
        mhsp_cache = [CacheList(KVCache(), KVCache())]
        hydrate_prompt_cache(None, mhsp_cache, parse_mhsp(encode_mhsp(qpage)), dtype=mx.float16)
        idx_k_mx, idx_v_mx = mhsp_cache[0][1].keys_and_values()
        idx_k_np = np.asarray(idx_k_mx.astype(mx.float32))
        idx_v_np = np.asarray(idx_v_mx.astype(mx.float32))
        # Reference scalar expectations for wrapped ring & pooled blocks
        ref_k = np.zeros((1, 1, n_pos, idx_hd), dtype=np.float32)
        for p in range(n_pos - MHSP_INDEXER_RING_ENTRIES, n_pos):
            ref_k[0, 0, p, :] = ring[p & (MHSP_INDEXER_RING_ENTRIES - 1)]
        ref_v = np.zeros((1, 1, n_pos, idx_hd), dtype=np.float32)
        for blk in range(n_pool):
            ref_v[0, 0, (blk + 1) * stride - 1, :] = pooled[blk]
        np.testing.assert_array_equal(
            idx_k_np, np.asarray(mx.array(ref_k).astype(mx.float16).astype(mx.float32))
        )
        np.testing.assert_array_equal(
            idx_v_np, np.asarray(mx.array(ref_v).astype(mx.float16).astype(mx.float32))
        )

    def test_generic_global_scope8_gemma4_30l_and_incomplete_global_rejected(self):
        # Gemma 4 30L (gemma-4-26B-A4B geometry): global [5,11,17,23,29], 2 KV heads, 512 dim
        lids30 = (5, 11, 17, 23, 29)
        args30 = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=32,
            num_hidden_layers=30,
            intermediate_size=64,
            num_attention_heads=4,
            head_dim=32,
            global_head_dim=64,
            num_key_value_heads=4,
            num_global_key_value_heads=2,
            attention_k_eq_v=True,
            sliding_window=8,
            vocab_size=64,
            layer_types=[
                "full_attention" if i in lids30 else "sliding_attention"
                for i in range(30)
            ],
            num_kv_shared_layers=0,
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "type": "default"},
                "full_attention": {
                    "rope_theta": 1_000_000.0,
                    "partial_rotary_factor": 0.25,
                    "type": "proportional",
                },
            },
        )
        model30 = gemma4_text.Model(args30)
        rng = np.random.default_rng(77)

        # 1. Bolt 24L fa_5_11_17_23 MUST be rejected on 30L Gemma 4 (L29 uncovered),
        # even when allow_partial_layer_type_mismatch=True!
        bolt_layers = {
            lid: (
                rng.normal(0.0, 0.2, size=(2, 2, 64)).astype(np.float32),
                rng.normal(0.0, 0.2, size=(2, 2, 64)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        bolt_page = parse_mkkv(
            encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.BF16,
                n_tokens=2,
                n_kv_heads=2,
                layers_kv=bolt_layers,
            )
        )
        c30 = model30.make_cache()
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(model30, c30, bolt_page)
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(
                model30, c30, bolt_page, allow_partial_layer_type_mismatch=True
            )

        # 2. generic_global (scope_id=8) covering all 5 global layers [5,11,17,23,29] succeeds & runs forward!
        g30_layers = {
            lid: (
                rng.normal(0.0, 0.2, size=(3, 2, 64)).astype(np.float32),
                rng.normal(0.0, 0.2, size=(3, 2, 64)).astype(np.float32),
            )
            for lid in lids30
        }
        g30_blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=3,
            n_kv_heads=2,
            layers_kv=g30_layers,
            layer_quants={
                lid: (KvQuantKind.INT8_G32 if lid == 29 else KvQuantKind.INT4_G32)
                for lid in lids30
            },
        )
        g30_page = parse_mkkv(g30_blob, decode_tensors=False)
        res = hydrate_prompt_cache(model30, c30, g30_page, pos_offset=0)
        self.assertEqual(res.populated_layers, lids30)
        self.assertEqual(len(res.untouched_swa_layers), 25)
        logits = model30(mx.array([[1, 2]], dtype=mx.int32), cache=c30)
        mx.eval(logits)
        self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))

    def test_wave1_pure_gqa_partial_overlap_and_rope_delta_invariant(self):
        rng = np.random.default_rng(404)
        n_layers = 4
        n_tokens = 6
        n_kv_heads = 2
        head_dim = 64
        rope_dim = 32
        rope_base = 10000.0

        # Minimal pure-GQA model with standard neox RoPE on all 4 layers.
        import mlx.nn as nn

        gqa_layers = [
            SimpleNamespace(
                layer_type="full_attention",
                self_attn=SimpleNamespace(
                    n_kv_heads=n_kv_heads,
                    head_dim=head_dim,
                    is_sliding=False,
                    rope=nn.RoPE(rope_dim, traditional=False, base=rope_base),
                ),
            )
            for _ in range(n_layers)
        ]
        gqa_model = SimpleNamespace(layers=gqa_layers, args=SimpleNamespace())
        layers_kv = {
            lid: (
                rng.normal(0.0, 0.3, size=(n_tokens, n_kv_heads, head_dim)).astype(
                    np.float32
                ),
                rng.normal(0.0, 0.3, size=(n_tokens, n_kv_heads, head_dim)).astype(
                    np.float32
                ),
            )
            for lid in range(n_layers)
        }
        blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=n_tokens,
            n_kv_heads=n_kv_heads,
            layers_kv=layers_kv,
            layer_quants={
                0: KvQuantKind.INT4_G32,
                1: KvQuantKind.INT8_G32,
                2: KvQuantKind.BF16,
                3: KvQuantKind.INT8_G32,
            },
        )
        eager = parse_mkkv(blob, decode_tensors=True)
        lazy = parse_mkkv(blob, decode_tensors=False)

        # A. Pure-GQA partial overlap with pos_offset=0, existing_offset=2 -> inject tokens [2:6].
        caches_a = [KVCache() for _ in range(n_layers)]
        prefix_k = mx.array(
            rng.normal(0.0, 0.1, size=(1, n_kv_heads, 2, head_dim)), dtype=mx.float32
        )
        prefix_v = mx.array(
            rng.normal(0.0, 0.1, size=(1, n_kv_heads, 2, head_dim)), dtype=mx.float32
        )
        for c in caches_a:
            c.update_and_fetch(prefix_k, prefix_v)
        res_a = hydrate_prompt_cache(
            gqa_model, caches_a, lazy, pos_offset=0, dtype=mx.float32
        )
        self.assertEqual(res_a.n_tokens, 4)
        self.assertTrue(res_a.extra_metadata["partial_overlap"])
        self.assertEqual(res_a.extra_metadata["source_token_start"], 2)
        self.assertEqual(res_a.extra_metadata["effective_start_offset"], 2)
        for lid in range(n_layers):
            self.assertEqual(caches_a[lid].offset, 6)
            got_k, got_v = caches_a[lid].keys_and_values()
            exp_k = np.transpose(eager.layers[lid].k[2:6], (1, 0, 2))[None, ...]
            exp_v = np.transpose(eager.layers[lid].v[2:6], (1, 0, 2))[None, ...]
            np.testing.assert_allclose(
                np.asarray(got_k[:, :, 2:6, :], dtype=np.float32), exp_k, atol=1e-6
            )
            np.testing.assert_allclose(
                np.asarray(got_v[:, :, 2:6, :], dtype=np.float32), exp_v, atol=1e-6
            )

        # B. Pure-GQA partial overlap with pos_offset=3, captured_token_origin=1 (delta_pos=2),
        # existing_offset=5 -> slice [2:6] MUST rotate by delta_pos=2 (NEVER double-shifted to 4!).
        caches_b = [KVCache() for _ in range(n_layers)]
        pref5_k = mx.array(
            rng.normal(0.0, 0.1, size=(1, n_kv_heads, 5, head_dim)), dtype=mx.float32
        )
        pref5_v = mx.array(
            rng.normal(0.0, 0.1, size=(1, n_kv_heads, 5, head_dim)), dtype=mx.float32
        )
        for c in caches_b:
            c.update_and_fetch(pref5_k, pref5_v)
        res_b = hydrate_prompt_cache(
            gqa_model,
            caches_b,
            lazy,
            pos_offset=3,
            captured_token_origin=1,
            dtype=mx.float32,
        )
        self.assertEqual(res_b.n_tokens, 4)
        self.assertEqual(res_b.extra_metadata["delta_pos"], 2)
        self.assertEqual(res_b.extra_metadata["source_token_start"], 2)
        for lid in range(n_layers):
            self.assertEqual(caches_b[lid].offset, 9)
            got_k, got_v = caches_b[lid].keys_and_values()
            exp_k_reb = rebase_partial_rope_keys(
                eager.layers[lid].k[2:6],
                delta_pos=2,
                rope_dim=rope_dim,
                rope_base=rope_base,
                rope_type="neox",
            )
            exp_k_b = np.transpose(exp_k_reb, (1, 0, 2))[None, ...]
            np.testing.assert_allclose(
                np.asarray(got_k[:, :, 5:9, :], dtype=np.float32), exp_k_b, atol=1e-5
            )
            # Confirm double-shifted delta_pos=4 would NOT match!
            wrong_k_reb = rebase_partial_rope_keys(
                eager.layers[lid].k[2:6],
                delta_pos=4,
                rope_dim=rope_dim,
                rope_base=rope_base,
                rope_type="neox",
            )
            self.assertGreater(
                float(
                    np.max(
                        np.abs(
                            np.asarray(got_k[:, :, 5:9, :], dtype=np.float32)
                            - np.transpose(wrong_k_reb, (1, 0, 2))[None, ...]
                        )
                    )
                ),
                1e-2,
            )

        # C. Full overlap (existing_offset >= pos_offset + page.n_tokens) -> no-op already_covered.
        res_c = hydrate_prompt_cache(
            gqa_model,
            caches_b,
            lazy,
            pos_offset=3,
            captured_token_origin=1,
            dtype=mx.float32,
        )
        self.assertEqual(res_c.n_tokens, 0)
        self.assertTrue(res_c.extra_metadata["already_covered"])
        self.assertEqual(caches_b[0].offset, 9)

        # D. Left gap (existing_offset < pos_offset) fails closed.
        caches_gap = [KVCache() for _ in range(n_layers)]
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(gqa_model, caches_gap, lazy, pos_offset=3)

        # E. Non-pure-GQA (hybrid SWA cache) rejects partial overlap fail closed.
        swa_caches = [
            KVCache() if lid in (5, 11, 17, 23) else RotatingKVCache(max_size=16)
            for lid in range(24)
        ]
        bolt_blob = encode_mkkv_v1(
            scope="fa_5_11_17_23",
            quant=KvQuantKind.BF16,
            n_tokens=4,
            n_kv_heads=2,
            layers_kv={
                lid: (
                    np.ones((4, 2, 64), dtype=np.float32),
                    np.ones((4, 2, 64), dtype=np.float32),
                )
                for lid in (5, 11, 17, 23)
            },
        )
        bolt_page = parse_mkkv(bolt_blob, decode_tensors=False)
        for lid in (5, 11, 17, 23):
            swa_caches[lid].update_and_fetch(
                mx.zeros((1, 2, 2, 64), dtype=mx.float32),
                mx.zeros((1, 2, 2, 64), dtype=mx.float32),
            )
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(None, swa_caches, bolt_page, pos_offset=0)

        # F. Corrupt skipped prefix wire bytes STILL rejected fail-closed under partial overlap!
        bad_bf16 = encode_mkkv_v1(
            scope="generic_global",
            quant=KvQuantKind.BF16,
            n_tokens=n_tokens,
            n_kv_heads=n_kv_heads,
            layers_kv=layers_kv,
        )
        corrupt = bytearray(bad_bf16)
        # Flip token 0's first BF16 element in layer 0 to NaN (0x7FC0).
        corrupt[20 + 22 : 20 + 24] = b"\xc0\x7f"
        unvalidated = parse_mkkv(
            bytes(corrupt), decode_tensors=False, validate_numeric=False
        )
        caches_f = [KVCache() for _ in range(n_layers)]
        for c in caches_f:
            c.update_and_fetch(prefix_k, prefix_v)
        with self.assertRaises(MongrelKVValidationError):
            hydrate_prompt_cache(
                gqa_model, caches_f, unvalidated, pos_offset=0, dtype=mx.float32
            )

    def test_wave1_mlx_compiled_dequant_parity_warmup_and_f7_dead_code(self):
        # F7: dead _cast_checked_mx must be removed.
        self.assertFalse(hasattr(_hydrate_mod, "_cast_checked_mx"))

        # Issue 11: warmup_mongrelkv_mlx works and is idempotent.
        w1 = warmup_mongrelkv_mlx(force=True)
        self.assertTrue(w1["mlx_available"])
        self.assertTrue(w1["warmed"])
        w2 = warmup_mongrelkv_mlx()
        self.assertTrue(w2["mlx_available"])
        self.assertTrue(w2["already_warmed"])

        rng = np.random.default_rng(707)
        # MHSP v2 INT8_G32 recurrent state WITH non-multiple-of-32 tail (1*5*7 = 35 elems = 32 + 3 tail)
        # and Q8_0 KV, hydrated directly from raw_state_bytes (decode_recurrent_states=False)!
        n_pos = 4
        qh = Qwen4Header(
            hidden=16,
            n_layers=2,
            n_qsa=1,
            n_gdn=1,
            n_kv_heads=2,
            head_dim=32,
            idx_hd=8,
            idx_kpool=2,
            ple_index=1,
            hc=1,
            gdn_nk=1,
            gdn_nv=1,
            gdn_dk=7,
            gdn_dv=5,
            gdn_dconv=3,
            ple_conv_k=2,
            ple_ngram=2,
            vocab=64,
            kv_type=Qwen4KvType.Q8_0,
            has_mtp=0,
        )
        tok_hist = np.array([3, 5, 7, 9], dtype=np.int32)
        k_t = rng.normal(0.0, 0.5, size=(n_pos, 2, 32)).astype(np.float32)
        v_t = rng.normal(0.0, 0.5, size=(n_pos, 2, 32)).astype(np.float32)
        gdn_conv = rng.normal(0.0, 0.3, size=(2, qh.gdn_c())).astype(np.float32)
        gdn_state = rng.normal(0.0, 0.5, size=(1, 5, 7)).astype(np.float32)
        qpage = Qwen4StatePage(
            envelope=HybridEnvelope(
                magic=MHSP_MAGIC,
                version=2,
                flags=0x0002,
                header_bytes=HYBRID_ENVELOPE_BYTES + 76,
                payload_bytes=0,
                n_pos=n_pos,
                tmax=32,
                model_fingerprint=_fp(1),
                tokenizer_fingerprint=_fp(2),
                adapter_fingerprint=_fp(3),
                prefix_token_sha256=hashlib.sha256(
                    np.ascontiguousarray(tok_hist, dtype="<i4").tobytes()
                ).digest(),
            ),
            header=qh,
            layers=(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=0,
                        layer_type=2,
                        presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                        pool_stride=2,
                        n_pool=2,
                    ),
                    k_bytes=encode_hybrid_kv_tensor(k_t, Qwen4KvType.Q8_0),
                    v_bytes=encode_hybrid_kv_tensor(v_t, Qwen4KvType.Q8_0),
                    indexer=Qwen4IndexerState(
                        ring=np.zeros((MHSP_INDEXER_RING_ENTRIES, 8), dtype=np.float32),
                        pooled_keys=np.zeros((2, 8), dtype=np.float32),
                    ),
                ),
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=1,
                        layer_type=1,
                        presence=MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV,
                        pool_stride=2,
                        n_pool=2,
                    ),
                    gdn=Qwen4GdnState(conv_state=gdn_conv, state=gdn_state),
                ),
            ),
            ple_conv=np.zeros((1, 2, 1, 16), dtype=np.float32),
            tok_hist=tok_hist,
            last_h_nextn=np.zeros((1, 16), dtype=np.float32),
        )
        for rquant in (HybridRecurrentQuant.INT8_G32, HybridRecurrentQuant.BF16):
            blob = encode_mhsp(qpage, rquant)
            p_cpu = parse_mhsp(blob, decode_recurrent_states=True)
            p_raw = parse_mhsp(blob, decode_recurrent_states=False)
            self.assertIsNone(p_raw.layers[1].gdn.state)
            self.assertIsNotNone(p_raw.layers[1].gdn.raw_state_bytes)

            c_cpu = [CacheList(KVCache(), KVCache()), ArraysCache(4)]
            c_raw = [CacheList(KVCache(), KVCache()), ArraysCache(4)]
            hydrate_prompt_cache(None, c_cpu, p_cpu, dtype=mx.float32)
            hydrate_prompt_cache(None, c_raw, p_raw, dtype=mx.float32)
            k_c, v_c = c_cpu[0][0].keys_and_values()
            k_r, v_r = c_raw[0][0].keys_and_values()
            np.testing.assert_array_equal(
                np.asarray(k_r, dtype=np.float32), np.asarray(k_c, dtype=np.float32)
            )
            np.testing.assert_array_equal(
                np.asarray(v_r, dtype=np.float32), np.asarray(v_c, dtype=np.float32)
            )
            np.testing.assert_array_equal(
                np.asarray(c_raw[1][1], dtype=np.float32),
                np.asarray(c_cpu[1][1], dtype=np.float32),
            )

        # CHSP v2 INT8_G32 tail recurrent state + Q8_0 KV raw_state_bytes MLX dequant parity!
        ch = CascadeHeader(
            hidden=16,
            n_mamba=1,
            n_attn=1,
            n_heads=2,
            n_kv_heads=2,
            head_dim=32,
            rope_dim=0,
            ssm_conv_kernel=3,
            ssm_inner_size=5,
            ssm_n_groups=1,
            ssm_state_size=7,
            ssm_n_heads=1,
            ssm_head_dim=5,
            kv_type=CascadeKvType.Q8_0,
            position_contract=b"cascade_nope_v1",
            layer_pattern=b"M*",
        )
        cpage = CascadeStatePage(
            envelope=HybridEnvelope(
                magic=CHSP_MAGIC,
                version=2,
                flags=0x0002,
                header_bytes=HYBRID_ENVELOPE_BYTES + 58 + len(b"cascade_nope_v1") + 2,
                payload_bytes=0,
                n_pos=n_pos,
                tmax=32,
                model_fingerprint=_fp(1),
                tokenizer_fingerprint=_fp(2),
                adapter_fingerprint=_fp(3),
                prefix_token_sha256=_fp(4),
            ),
            header=ch,
            mamba_layers=(
                CascadeMambaLayer(
                    conv_state=rng.normal(0.0, 0.3, size=(2, ch.conv_dim())).astype(
                        np.float32
                    ),
                    ssm_state=rng.normal(0.0, 0.5, size=(1, 5, 7)).astype(np.float32),
                ),
            ),
            attn_layers=(
                CascadeAttnLayer(
                    k_bytes=encode_hybrid_kv_tensor(k_t, CascadeKvType.Q8_0),
                    v_bytes=encode_hybrid_kv_tensor(v_t, CascadeKvType.Q8_0),
                ),
            ),
            last_hidden=np.zeros((16,), dtype=np.float32),
        )
        cblob = encode_chsp(cpage, HybridRecurrentQuant.INT8_G32)
        cp_cpu = parse_chsp(cblob, decode_recurrent_states=True)
        cp_raw = parse_chsp(cblob, decode_recurrent_states=False)
        self.assertIsNone(cp_raw.mamba_layers[0].ssm_state)
        self.assertIsNotNone(cp_raw.mamba_layers[0].raw_state_bytes)
        cc_cpu = [ArraysCache(2), KVCache()]
        cc_raw = [ArraysCache(2), KVCache()]
        hydrate_prompt_cache(None, cc_cpu, cp_cpu, dtype=mx.float32)
        hydrate_prompt_cache(None, cc_raw, cp_raw, dtype=mx.float32)
        np.testing.assert_array_equal(
            np.asarray(cc_raw[0][1], dtype=np.float32),
            np.asarray(cc_cpu[0][1], dtype=np.float32),
        )

        # Adversarial INT8_G32 wire bytes (-128) rejected directly by MLX compiled kernel!
        i8_blob = encode_mkkv_v1(
            scope="generic_global",
            quant=KvQuantKind.INT8_G32,
            n_tokens=2,
            n_kv_heads=2,
            layers_kv={
                0: (
                    rng.normal(0.0, 0.3, size=(2, 2, 32)).astype(np.float32),
                    rng.normal(0.0, 0.3, size=(2, 2, 32)).astype(np.float32),
                )
            },
        )
        bad_i8 = bytearray(i8_blob)
        bad_i8[20 + 22] = 0x80  # int8(-128)
        p_bad_i8 = parse_mkkv(bytes(bad_i8), decode_tensors=False, validate_numeric=False)
        c_bad = [KVCache()]
        with self.assertRaises(MongrelKVValidationError):
            hydrate_prompt_cache(None, c_bad, p_bad_i8, dtype=mx.float32)
        self.assertTrue(c_bad[0].empty())

    def test_wave1_page_cache_toctou_immutable_tenant_isolation_server_pins_and_f2_rollback(
        self,
    ):
        rng = np.random.default_rng(808)
        layers_a = {
            lid: (
                rng.normal(0.0, 0.2, size=(3, 2, 64)).astype(np.float32),
                rng.normal(0.0, 0.2, size=(3, 2, 64)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        layers_b = {
            lid: (
                rng.normal(0.5, 0.2, size=(3, 2, 64)).astype(np.float32),
                rng.normal(0.5, 0.2, size=(3, 2, 64)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        blob_a = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=3,
            n_kv_heads=2,
            layers_kv=layers_a,
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
        )
        blob_b = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=3,
            n_kv_heads=2,
            layers_kv=layers_b,
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
        )

        # 1. Default cache has immutable_page_cache=False (TOCTOU-safe).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_path = root / "doc.mkkv"
            p_path.write_bytes(blob_a)

            pc_def = MongrelKVPageCache()
            self.assertFalse(pc_def.immutable_page_cache)
            s1, r1, pd1 = pc_def.load_verified_summary("doc.mkkv", allowed_dir=root)
            self.assertIsNotNone(r1)
            self.assertEqual(pc_def.stats["digest_misses"], 1)
            s2, r2, _ = pc_def.load_verified_summary("doc.mkkv", allowed_dir=root)
            self.assertEqual(pc_def.stats["digest_hits"], 1)
            self.assertEqual(s1.sha256, s2.sha256)

            # Mutate file in-place: default TOCTOU-safe cache MUST detect the change immediately!
            p_path.write_bytes(blob_b)
            s3, _, _ = pc_def.load_verified_summary("doc.mkkv", allowed_dir=root)
            self.assertEqual(s3.sha256, compute_sha256_hex(blob_b))
            self.assertNotEqual(s3.sha256, s1.sha256)
            self.assertEqual(pc_def.stats["digest_misses"], 2)

            # 2. Opt-in immutable_page_cache=True + tenant-isolated hydrated MLX cache.
            pc_imm = MongrelKVPageCache(immutable_page_cache=True)
            sum1, raw1, pol1 = pc_imm.load_verified_summary(
                "doc.mkkv", allowed_dir=root, tenant_id="tenant-a"
            )
            self.assertIsNotNone(raw1)
            c1 = [
                KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=16)
                for lid in range(24)
            ]
            res1 = hydrate_prompt_cache(
                None,
                c1,
                sum1.to_loaded_page(),
                dtype=mx.bfloat16,
                page_cache=pc_imm,
                raw_blob=raw1,
                tenant_id="tenant-a",
                policy_digest=pol1,
            )
            self.assertFalse(res1.extra_metadata["hydrated_cache_hit"])
            self.assertEqual(pc_imm.stats["hydrated_misses"], 1)
            self.assertGreater(pc_imm.hydrated_cache.total_bytes, 0)

            # Second call for same tenant hits BOTH immutable path cache (raw_blob=None) and hydrated cache!
            sum2, raw2, pol2 = pc_imm.load_verified_summary(
                "doc.mkkv", allowed_dir=root, tenant_id="tenant-a"
            )
            self.assertIsNone(raw2)
            self.assertEqual(pc_imm.stats["immutable_hits"], 1)
            c2 = [
                KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=16)
                for lid in range(24)
            ]
            res2 = hydrate_prompt_cache(
                None,
                c2,
                sum2.to_loaded_page(),
                dtype=mx.bfloat16,
                page_cache=pc_imm,
                raw_blob=raw2,
                tenant_id="tenant-a",
                policy_digest=pol2,
            )
            self.assertTrue(res2.extra_metadata["hydrated_cache_hit"])
            self.assertEqual(pc_imm.stats["hydrated_hits"], 1)

            # Different tenant MUST NOT share hydrated MLX cache entry!
            c3 = [
                KVCache() if is_global_layer(lid) else RotatingKVCache(max_size=16)
                for lid in range(24)
            ]
            res3 = hydrate_prompt_cache(
                None,
                c3,
                sum2.to_loaded_page(),
                dtype=mx.bfloat16,
                page_cache=pc_imm,
                raw_blob=raw2,
                raw_blob_loader=lambda: pc_imm.load_pinned_blob(
                    "doc.mkkv", sum2, allowed_dir=root
                ),
                tenant_id="tenant-b",
                policy_digest=pol2,
            )
            self.assertFalse(res3.extra_metadata["hydrated_cache_hit"])
            self.assertEqual(pc_imm.stats["hydrated_misses"], 2)

            # Invalidating immutable path cache forces disk re-read.
            pc_imm.invalidate_immutable_page_cache()
            _, raw_after, _ = pc_imm.load_verified_summary(
                "doc.mkkv", allowed_dir=root, tenant_id="tenant-a"
            )
            self.assertIsNotNone(raw_after)

            # 3. Server CLI flags & request-level expected_crc32 / expected_sha256 pins (Issue 3).
            s_args = setup_server_arg_parser().parse_args([])
            self.assertFalse(s_args.mongrel_kv_immutable_page_cache)
            self.assertIsNone(s_args.mongrel_kv_crc32)
            self.assertIsNone(s_args.mongrel_kv_sha256)
            g_args = setup_generate_arg_parser().parse_args(
                [
                    "--mongrel-kv-page",
                    "doc.mkkv",
                    "--mongrel-kv-crc32",
                    f"{compute_crc32(blob_b):08x}",
                    "--mongrel-kv-sha256",
                    compute_sha256_hex(blob_b),
                ]
            )
            self.assertEqual(g_args.mongrel_kv_sha256, compute_sha256_hex(blob_b))

            handler = MongrelKVAPIHandler.__new__(MongrelKVAPIHandler)
            handler.response_generator = SimpleNamespace(
                cli_args=SimpleNamespace(
                    mongrel_kv_dir=str(root),
                    mongrel_kv_page=None,
                    mongrel_kv_system_prompt_sha256=None,
                    mongrel_kv_base_fingerprint=None,
                    mongrel_kv_crc32=f"{compute_crc32(blob_b):08x}",
                    mongrel_kv_sha256=compute_sha256_hex(blob_b),
                    chat_template_args={},
                )
            )
            handler.body = {
                "mongrel_kv_page": "doc.mkkv",
                "mongrel_kv_crc32": f"{compute_crc32(blob_b):08x}",
                "mongrel_kv_sha256": compute_sha256_hex(blob_b),
                "mongrel_kv_tenant_id": "t1",
            }
            handler._validate_mongrel_kv_parameters()
            self.assertEqual(handler.mongrel_kv_args.expected_crc32, compute_crc32(blob_b))
            self.assertEqual(
                handler.mongrel_kv_args.expected_sha256, compute_sha256_hex(blob_b)
            )
            self.assertEqual(handler.mongrel_kv_args.tenant_id, "t1")

            # Conflicting request pin vs server policy fails closed.
            handler.body["mongrel_kv_crc32"] = f"{compute_crc32(blob_b) ^ 1:08x}"
            with self.assertRaises(ValueError):
                handler._validate_mongrel_kv_parameters()
            handler.body["mongrel_kv_crc32"] = f"{compute_crc32(blob_b):08x}"
            handler.body["mongrel_kv_sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                handler._validate_mongrel_kv_parameters()

            # Wrong pin against actual bytes fails closed with MongrelKVIntegrityError.
            with self.assertRaises(MongrelKVIntegrityError):
                pc_def.load_verified_summary(
                    "doc.mkkv",
                    allowed_dir=root,
                    expected_crc32=compute_crc32(blob_b) ^ 0xFF,
                )
            with self.assertRaises(MongrelKVIntegrityError):
                pc_def.load_verified_summary(
                    "doc.mkkv",
                    allowed_dir=root,
                    expected_sha256="0" * 64,
                )

        # 4. F2: per-entry rollback survives a throwing slot and STILL restores later slots!
        class _ThrowingRollbackKV(KVCache):
            def __init__(self):
                super().__init__()
                self._arm = False

            @property
            def keys(self):
                return self._k if hasattr(self, "_k") else None

            @keys.setter
            def keys(self, val):
                if getattr(self, "_arm", False):
                    raise RuntimeError("simulated rollback failure on slot 0")
                self._k = val

        c_throw = _ThrowingRollbackKV()
        c_ok = KVCache()
        c_ok.update_and_fetch(
            mx.ones((1, 2, 2, 64), dtype=mx.float32),
            mx.ones((1, 2, 2, 64), dtype=mx.float32),
        )
        c_throw._arm = True
        _hydrate_mod._rollback_kv_entries(
            [
                (c_throw, None, None, 0, None),
                (c_ok, None, None, 0, None),
            ]
        )
        self.assertIsNone(c_ok.keys)
        self.assertEqual(c_ok.offset, 0)

        class _ThrowingArraysCache(ArraysCache):
            def __setitem__(self, idx, value):
                if idx == 0:
                    raise RuntimeError("simulated array rollback failure")
                super().__setitem__(idx, value)

        ac_bad = _ThrowingArraysCache(2)
        ac_bad.cache[1] = mx.ones((1, 4), dtype=mx.float32)
        _hydrate_mod._rollback_array_entries([(ac_bad, [None, None])])
        self.assertIsNone(ac_bad.cache[1])

    def test_hydrated_cache_2gib_default_and_lru_telemetry(self):
        from mongrelkv_mlx import (
            DEFAULT_HYDRATED_CACHE_MAX_BYTES,
            DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
            DEFAULT_PATH_META_CACHE_MAX_BYTES,
            DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
            MAX_DECODED_BYTES,
            MAX_HYBRID_PAGE_BYTES,
            MAX_MONGREL_KV_BLOB_BYTES,
        )

        two_gib = 2 * 1024 * 1024 * 1024
        one_gib = 1 * 1024 * 1024 * 1024
        four_gib = 4 * 1024 * 1024 * 1024
        self.assertEqual(DEFAULT_HYDRATED_CACHE_MAX_BYTES, two_gib)
        self.assertEqual(DEFAULT_HYDRATED_CACHE_MAX_ENTRIES, 16)
        self.assertEqual(DEFAULT_PATH_META_CACHE_MAX_ENTRIES, 1024)
        self.assertEqual(DEFAULT_PATH_META_CACHE_MAX_BYTES, 16 * 1024 * 1024)
        self.assertEqual(MAX_MONGREL_KV_BLOB_BYTES, one_gib)
        self.assertEqual(MAX_DECODED_BYTES, four_gib)
        self.assertEqual(MAX_HYBRID_PAGE_BYTES, one_gib)

        pc = MongrelKVPageCache()
        self.assertEqual(pc.hydrated_cache.max_bytes, two_gib)
        self.assertEqual(pc.hydrated_cache.max_entries, 16)
        all_stats = pc.get_cache_stats()
        self.assertEqual(all_stats["hydrated_cache"]["max_bytes"], two_gib)
        self.assertEqual(all_stats["hydrated_cache"]["max_entries"], 16)
        self.assertIn("path_meta_cache", all_stats)
        self.assertIn("stat_fast_path", all_stats)

        cache = _hydrate_mod._BoundedLruCache(max_entries=2, max_bytes=100)
        self.assertIsNone(cache.get("a"))
        self.assertTrue(cache.put("a", "va", 60))
        self.assertEqual(cache.get("a"), "va")
        self.assertTrue(cache.put("b", "vb", 60))
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("b"), "vb")
        self.assertEqual(
            cache.stats(),
            {
                "entries": 1,
                "resident_bytes": 60,
                "max_entries": 2,
                "max_bytes": 100,
                "hits": 2,
                "misses": 2,
                "evictions": 1,
            },
        )
        srv_args = setup_server_arg_parser().parse_args([])
        self.assertEqual(srv_args.mongrel_kv_hydrated_cache_bytes, two_gib)

    def test_stat_verified_hydrated_first_fast_path(self):
        import time
        from unittest.mock import patch

        rng = np.random.default_rng(73)
        lmap1 = {
            0: (
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.4,
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.4,
            )
        }
        lmap2 = {
            0: (
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.7,
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.7,
            )
        }
        blob1 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=lmap1,
            layer_quants={0: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        blob2 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=lmap2,
            layer_quants={0: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        self.assertEqual(len(blob1), len(blob2))
        sha1 = compute_sha256_hex(blob1)
        crc1 = compute_crc32(blob1)
        sha2 = compute_sha256_hex(blob2)
        self.assertNotEqual(sha1, sha2)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_path = root / "doc1.mkkv"
            p_path.write_bytes(blob1)

            pc = MongrelKVPageCache()
            self.assertFalse(pc.immutable_page_cache)
            self.assertFalse(pc.strict_disk_reverify)

            # Cold load reads disk, populates blob-free path_meta_cache, then hydrates.
            s1, raw1, pd1 = pc.load_verified_summary(
                "doc1.mkkv",
                allowed_dir=root,
                tenant_id="t1",
                expected_sha256=sha1,
                expected_crc32=crc1,
            )
            self.assertIsNotNone(raw1)
            self.assertEqual(pc.stats["stat_fast_path_hits"], 0)
            self.assertEqual(pc.stats["stat_fast_path_misses"], 1)
            self.assertEqual(len(pc.path_meta_cache), 1)
            meta_vals = [v[0] for v in pc.path_meta_cache._entries.values()]
            self.assertTrue(
                all(
                    lv.k is None and lv.k_data is None
                    for lv in meta_vals[0].summary.page_metadata.layers
                )
            )

            c_cold = [KVCache()]
            hr_cold = hydrate_prompt_cache(
                None,
                c_cold,
                s1.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc,
                raw_blob=raw1,
                tenant_id="t1",
                policy_digest=pd1,
            )
            self.assertFalse(hr_cold.extra_metadata["hydrated_cache_hit"])

            # 1. Warm hydrated hit under default immutable_page_cache=False performs
            #    ZERO blob read and ZERO SHA-256 re-hash, returning exact hydrated state.
            read_calls = 0
            hash_calls = 0
            orig_read = MongrelKVPageCache._read_page_bundle_with_id
            orig_sha = _hydrate_mod.compute_sha256_hex

            def _counting_read(*a, **kw):
                nonlocal read_calls
                read_calls += 1
                return orig_read(*a, **kw)

            def _counting_sha(data):
                nonlocal hash_calls
                hash_calls += 1
                return orig_sha(data)

            with patch.object(
                MongrelKVPageCache, "_read_page_bundle_with_id", side_effect=_counting_read
            ), patch.object(_hydrate_mod, "compute_sha256_hex", side_effect=_counting_sha):
                s_warm, raw_warm, pd_warm = pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_sha256=sha1,
                    expected_crc32=crc1,
                )
                self.assertIsNone(raw_warm)
                self.assertEqual(s_warm.sha256, sha1)
                self.assertEqual(s_warm.crc32, crc1)
                self.assertEqual(read_calls, 0)
                self.assertEqual(hash_calls, 0)
                self.assertEqual(pc.stats["stat_fast_path_hits"], 1)

                c_warm = [KVCache()]
                hr_warm = hydrate_prompt_cache(
                    None,
                    c_warm,
                    s_warm.to_loaded_page(),
                    dtype=mx.float32,
                    page_cache=pc,
                    raw_blob=raw_warm,
                    raw_blob_loader=lambda: pc.load_pinned_blob(
                        "doc1.mkkv", s_warm, allowed_dir=root
                    ),
                    tenant_id="t1",
                    policy_digest=pd_warm,
                )
                self.assertTrue(hr_warm.extra_metadata["hydrated_cache_hit"])
                self.assertEqual(read_calls, 0)
                self.assertEqual(hash_calls, 0)

            np.testing.assert_array_equal(
                np.asarray(c_warm[0].keys, dtype=np.float32),
                np.asarray(c_cold[0].keys, dtype=np.float32),
            )
            np.testing.assert_array_equal(
                np.asarray(c_warm[0].values, dtype=np.float32),
                np.asarray(c_cold[0].values, dtype=np.float32),
            )

            # 2. Fail-closed digest-pin mismatch and byte ceiling rejection on warm stat hit.
            with self.assertRaises(MongrelKVIntegrityError):
                pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_sha256="0" * 64,
                )
            with self.assertRaises(MongrelKVIntegrityError):
                pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_crc32=(crc1 ^ 0x1),
                )
            with self.assertRaises(MongrelKVValidationError) as ctx_blob_cap:
                pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    max_blob_bytes=len(blob1) - 1,
                )
            self.assertIn(f"at least {len(blob1)}", str(ctx_blob_cap.exception))
            with self.assertRaises(MongrelKVValidationError) as ctx_dec_cap:
                pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    max_decoded_bytes=128,
                )
            self.assertIn(f"at least {4 * 2 * 32 * 2 * 4}", str(ctx_dec_cap.exception))

            # 3. strict_disk_reverify=True (kwarg and env var) forces full re-read.
            read_calls = 0
            with patch.object(
                MongrelKVPageCache, "_read_page_bundle_with_id", side_effect=_counting_read
            ):
                s_strict, raw_strict, _ = pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_sha256=sha1,
                    strict_disk_reverify=True,
                )
                self.assertIsNotNone(raw_strict)
                self.assertEqual(s_strict.sha256, sha1)
                self.assertEqual(read_calls, 1)

            with patch.dict(os.environ, {"MONGRELKV_STRICT_DISK_REVERIFY": "1"}):
                pc_env = MongrelKVPageCache()
                self.assertTrue(pc_env.strict_disk_reverify)
                read_calls = 0
                with patch.object(
                    MongrelKVPageCache,
                    "_read_page_bundle_with_id",
                    side_effect=_counting_read,
                ):
                    _, raw_env, _ = pc_env.load_verified_summary(
                        "doc1.mkkv", allowed_dir=root, tenant_id="t1"
                    )
                    self.assertIsNotNone(raw_env)
                    self.assertEqual(read_calls, 1)
                    self.assertEqual(len(pc_env.path_meta_cache), 0)

            # Tenant isolation + invalidate_tenant leaves other tenants intact.
            s_t2, raw_t2, pd_t2 = pc.load_verified_summary(
                "doc1.mkkv", allowed_dir=root, tenant_id="t2"
            )
            self.assertIsNotNone(raw_t2)
            hydrate_prompt_cache(
                None,
                [KVCache()],
                s_t2.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc,
                raw_blob=raw_t2,
                tenant_id="t2",
                policy_digest=pd_t2,
            )
            pc.invalidate_tenant("t2")
            self.assertEqual(len(pc.path_meta_cache), 1)
            s_t1_still, raw_t1_still, _ = pc.load_verified_summary(
                "doc1.mkkv", allowed_dir=root, tenant_id="t1"
            )
            self.assertIsNone(raw_t1_still)
            self.assertEqual(s_t1_still.sha256, sha1)

            # 4. Symlink rejection in stat path (confined and local).
            sym_path = root / "sym_doc.mkkv"
            os.symlink(p_path, sym_path)
            with self.assertRaises(MongrelKVSecurityError):
                pc.load_verified_summary("sym_doc.mkkv", allowed_dir=root, tenant_id="t1")
            with self.assertRaises(MongrelKVSecurityError):
                pc.load_verified_summary(sym_path, tenant_id="t1")

            # 5. Same-size in-place overwrite + mtime restore (os.utime) changing ctime
            #    MUST detect mutated/corrupted bytes fail-closed.
            st_orig = os.stat(p_path)
            time.sleep(0.02)
            corrupt_blob = bytearray(blob2)
            corrupt_blob[0:4] = b"XXXX"
            self.assertEqual(len(corrupt_blob), len(blob1))
            wfd = os.open(str(p_path), os.O_WRONLY)
            try:
                os.write(wfd, bytes(corrupt_blob))
            finally:
                os.close(wfd)
            os.utime(p_path, ns=(st_orig.st_atime_ns, st_orig.st_mtime_ns))
            st_after = os.stat(p_path)
            self.assertEqual(st_after.st_ino, st_orig.st_ino)
            self.assertEqual(st_after.st_size, st_orig.st_size)
            self.assertEqual(st_after.st_mtime_ns, st_orig.st_mtime_ns)
            self.assertNotEqual(st_after.st_ctime_ns, st_orig.st_ctime_ns)

            evictions_before = pc.stats["stat_stale_evictions"]
            with self.assertRaises(MongrelKVIntegrityError):
                pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_sha256=sha1,
                )
            self.assertEqual(pc.stats["stat_stale_evictions"], evictions_before + 1)
            self.assertEqual(len(pc.path_meta_cache), 0)

            with self.assertRaises(MongrelKVValidationError):
                pc.load_verified_summary("doc1.mkkv", allowed_dir=root, tenant_id="t1")

            # Valid same-size overwrite + mtime restore serves NEW page (never stale).
            p_path.write_bytes(blob1)
            s_re, raw_re, pd_re = pc.load_verified_summary(
                "doc1.mkkv", allowed_dir=root, tenant_id="t1"
            )
            hydrate_prompt_cache(
                None,
                [KVCache()],
                s_re.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc,
                raw_blob=raw_re,
                tenant_id="t1",
                policy_digest=pd_re,
            )
            st_re = os.stat(p_path)
            time.sleep(0.02)
            wfd2 = os.open(str(p_path), os.O_WRONLY)
            try:
                os.write(wfd2, blob2)
            finally:
                os.close(wfd2)
            os.utime(p_path, ns=(st_re.st_atime_ns, st_re.st_mtime_ns))
            s_new, raw_new, _ = pc.load_verified_summary(
                "doc1.mkkv", allowed_dir=root, tenant_id="t1"
            )
            self.assertIsNotNone(raw_new)
            self.assertEqual(s_new.sha256, sha2)

            stats_all = pc.get_cache_stats()
            self.assertGreaterEqual(stats_all["stat_fast_path"]["hits"], 1)
            self.assertGreaterEqual(stats_all["stat_fast_path"]["stale_evictions"], 2)
            s_cli = setup_server_arg_parser().parse_args(
                ["--mongrel-kv-strict-disk-reverify"]
            )
            self.assertTrue(s_cli.mongrel_kv_strict_disk_reverify)

    def test_vlm_cache_classes_quantized_bf16_dtype_adapter_forwarding_and_diffusion_guard(
        self,
    ):
        import mlx.nn as nn

        # Build independent VLM cache classes mimicking mlx_vlm.models.cache without
        # inheriting from mlx_lm.models.cache to verify VLM cache recognition cleanly.
        class _VlmKVCache:
            __module__ = "mlx_vlm.models.cache"

            def __init__(self):
                self.keys = None
                self.values = None
                self.offset = 0

            def empty(self):
                return self.keys is None

            @property
            def state(self):
                return [self.keys, self.values]

            def update_and_fetch(self, keys, values):
                if self.keys is None:
                    self.keys = keys
                    self.values = values
                else:
                    self.keys = mx.concatenate([self.keys, keys], axis=2)
                    self.values = mx.concatenate([self.values, values], axis=2)
                self.offset = int(self.keys.shape[2])
                return self.keys, self.values

        class _VlmRotatingKVCache(_VlmKVCache):
            __module__ = "mlx_vlm.models.cache"

            def __init__(self, max_size: int):
                super().__init__()
                self.max_size = max_size
                self._idx = 0

            def update_and_fetch(self, keys, values):
                k, v = super().update_and_fetch(keys, values)
                self._idx = self.offset % self.max_size
                return k, v

        _VlmKVCache.__name__ = "KVCache"
        _VlmRotatingKVCache.__name__ = "RotatingKVCache"

        self.assertTrue(_hydrate_mod._is_plain_kv_cache(_VlmKVCache()))
        self.assertFalse(_hydrate_mod._is_rotating_kv_cache(_VlmKVCache()))
        self.assertTrue(_hydrate_mod._is_rotating_kv_cache(_VlmRotatingKVCache(16)))
        self.assertFalse(_hydrate_mod._is_plain_kv_cache(_VlmRotatingKVCache(16)))

        # Build a 4-bit quantized bfloat16 Gemma-4 text model wrapped as a VLM adapter.
        mx.random.seed(101)
        layer_types = [
            "full_attention" if i in (2, 5) else "sliding_attention" for i in range(6)
        ]
        targs = gemma4_text.ModelArgs(
            model_type="gemma4_text",
            hidden_size=64,
            num_hidden_layers=6,
            intermediate_size=64,
            num_attention_heads=4,
            head_dim=32,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            sliding_window=16,
            vocab_size=64,
            layer_types=layer_types,
            num_kv_shared_layers=0,
            attention_k_eq_v=False,
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "type": "default"},
                "full_attention": {
                    "rope_theta": 1_000_000.0,
                    "partial_rotary_factor": 0.25,
                    "type": "proportional",
                },
            },
        )
        lm = gemma4_text.Model(targs)
        nn.quantize(lm, group_size=32, bits=4)
        lm.set_dtype(mx.bfloat16)

        class _VlmAdapter:
            def __init__(self, inner_lm):
                self._language_model = inner_lm
                self.language_model = inner_lm

            def make_cache(self):
                return [
                    _VlmKVCache() if lt == "full_attention" else _VlmRotatingKVCache(16)
                    for lt in layer_types
                ]

            def __call__(self, inputs, cache=None):
                return self._language_model(inputs, cache=cache)

        adapter = _VlmAdapter(lm)

        # QuantizedEmbedding stores weights as uint32; scales carries bfloat16.
        self.assertEqual(_hydrate_mod._infer_model_dtype(adapter), mx.bfloat16)
        self.assertEqual(
            _hydrate_mod._infer_layer_rope_params(adapter, 2, 64),
            (16, 1_000_000.0, "proportional", 1.0),
        )

        # Hydrate a 20-token (> sliding_window=16) MKKV page into VLM caches at pos_offset=0 & 2.
        rng = np.random.default_rng(102)
        n_doc = 20
        blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=n_doc,
            layers_kv={
                2: (
                    rng.standard_normal((n_doc, 2, 64)).astype(np.float32) * 0.25,
                    rng.standard_normal((n_doc, 2, 64)).astype(np.float32) * 0.25,
                ),
                5: (
                    rng.standard_normal((n_doc, 2, 64)).astype(np.float32) * 0.25,
                    rng.standard_normal((n_doc, 2, 64)).astype(np.float32) * 0.25,
                ),
            },
            layer_quants={2: KvQuantKind.INT4_G32, 5: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        page = parse_mkkv(blob, decode_tensors=False)

        c0, rem0, res0 = prepare_and_hydrate_prompt_cache(
            adapter, [2, 10, 11, 12], page, pos_offset=0
        )
        self.assertEqual(rem0, [2, 10, 11, 12])
        self.assertEqual(res0.populated_layers, (2, 5))
        self.assertEqual(res0.untouched_swa_layers, (0, 1, 3, 4))
        self.assertEqual(c0[2].keys.dtype, mx.bfloat16)
        self.assertEqual(c0[5].keys.dtype, mx.bfloat16)
        self.assertEqual(c0[0].offset, 0)

        # Dirty VLM RotatingKVCache fails closed at pos_offset=0.
        dirty = adapter.make_cache()
        dirty[0].update_and_fetch(
            mx.zeros((1, 2, 1, 32), dtype=mx.bfloat16),
            mx.zeros((1, 2, 1, 32), dtype=mx.bfloat16),
        )
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(adapter, dirty, page, pos_offset=0)

        # pos_offset=2 prefills via VLM adapter and resets expired VLM SWA caches.
        c2, rem2, res2 = prepare_and_hydrate_prompt_cache(
            adapter, [2, 10, 11, 12], page, pos_offset=2
        )
        self.assertEqual(rem2, [11, 12])
        self.assertEqual(c2[2].offset, 2 + n_doc)
        self.assertEqual(c2[0].offset, 0)
        self.assertIsNone(c2[0].keys)
        self.assertEqual(res2.extra_metadata["delta_pos"], 2)

        # Diffusion model fails closed in both hydrate and prepare_and_hydrate.
        diff_model = SimpleNamespace(is_text_diffusion=True)
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(diff_model, [KVCache()], page)
        with self.assertRaises(MongrelKVCompatibilityError):
            prepare_and_hydrate_prompt_cache(diff_model, [1, 2, 3], page)

    def test_v120_fwht_and_mla_scope9_hydration_in_adapter(self):
        import mlx.nn as nn
        from mongrelkv_mlx import LoadedMongrelKVPage

        rng = np.random.default_rng(120)
        n_tok, n_kv, hd = 6, 2, 64
        gqa_layers = [
            SimpleNamespace(
                layer_type="full_attention",
                self_attn=SimpleNamespace(
                    n_kv_heads=n_kv,
                    head_dim=hd,
                    is_sliding=False,
                    rope=nn.RoPE(32, traditional=False, base=10000.0),
                ),
            )
        ]
        gqa_model = SimpleNamespace(layers=gqa_layers, args=SimpleNamespace())
        raw_kv = {
            0: (
                rng.standard_normal((n_tok, n_kv, hd)).astype(np.float32) * 0.3,
                rng.standard_normal((n_tok, n_kv, hd)).astype(np.float32) * 0.3,
            )
        }
        for lq in (
            KvQuantKind.K_INT8_V_INT4_G32_FWHT,
            KvQuantKind.K_INT4_V_INT4_G32_FWHT,
        ):
            blob = encode_mkkv_v2(
                scope="generic_global",
                n_tokens=n_tok,
                layers_kv=raw_kv,
                layer_quants={0: lq},
                n_kv_heads=n_kv,
            )
            eager_p = parse_mkkv(blob, decode_tensors=True)
            lazy_p = parse_mkkv(blob, decode_tensors=False, validate_numeric=True)
            for pos_off in (0, 3):
                ce = [KVCache()]
                cl = [KVCache()]
                if pos_off > 0:
                    pref = mx.zeros((1, n_kv, pos_off, hd), dtype=mx.float32)
                    ce[0].update_and_fetch(pref, pref)
                    cl[0].update_and_fetch(pref, pref)
                hydrate_prompt_cache(gqa_model, ce, eager_p, pos_offset=pos_off, dtype=mx.float32)
                hydrate_prompt_cache(gqa_model, cl, lazy_p, pos_offset=pos_off, dtype=mx.float32)
                self.assertEqual(ce[0].offset, pos_off + n_tok)
                self.assertEqual(cl[0].offset, pos_off + n_tok)
                np.testing.assert_array_equal(
                    np.asarray(ce[0].keys[:, :, : ce[0].offset, :], dtype=np.float32),
                    np.asarray(cl[0].keys[:, :, : cl[0].offset, :], dtype=np.float32),
                )
                np.testing.assert_array_equal(
                    np.asarray(ce[0].values[:, :, : ce[0].offset, :], dtype=np.float32),
                    np.asarray(cl[0].values[:, :, : cl[0].offset, :], dtype=np.float32),
                )

        # Compressed-latent MLA (scope_id=9) hydration with layer_quant_id=7 (b512: 512+64=576).
        mla_attn = SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            embed_q=object(),
            unembed_out=object(),
            rope=nn.RoPE(64, traditional=True, base=10000.0),
        )
        mla_model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=mla_attn)],
            args=SimpleNamespace(),
            make_cache=lambda: [KVCache()],
        )
        k_mla = rng.standard_normal((3, 1, 576)).astype(np.float32) * 0.25
        mla_blob = encode_mkkv_v2(
            scope="generic_mla",
            n_tokens=3,
            layers_kv={0: (k_mla, None)},
            layer_quants={0: KvQuantKind.MLA_INT4_G32_FWHT_B512},
            n_kv_heads=1,
        )
        mla_eager = parse_mkkv(mla_blob, decode_tensors=True)
        mla_lazy = parse_mkkv(mla_blob, decode_tensors=False, validate_numeric=True)
        cm_e = [KVCache()]
        cm_l = [KVCache()]
        hydrate_prompt_cache(mla_model, cm_e, mla_eager, dtype=mx.float32)
        hydrate_prompt_cache(mla_model, cm_l, mla_lazy, dtype=mx.float32)
        self.assertEqual(cm_l[0].offset, 3)
        c_kv_l = cm_l[0].keys[:, :, : cm_l[0].offset, :]
        k_pe_l = cm_l[0].values[:, :, : cm_l[0].offset, :]
        self.assertEqual(tuple(c_kv_l.shape), (1, 1, 3, 512))
        self.assertEqual(tuple(k_pe_l.shape), (1, 1, 3, 64))
        np.testing.assert_array_equal(
            np.asarray(cm_e[0].keys[:, :, : cm_e[0].offset, :], dtype=np.float32),
            np.asarray(c_kv_l, dtype=np.float32),
        )
        np.testing.assert_array_equal(
            np.asarray(cm_e[0].values[:, :, : cm_e[0].offset, :], dtype=np.float32),
            np.asarray(k_pe_l, dtype=np.float32),
        )
        # Non-zero pos_offset rebases ONLY k_pe and leaves c_kv invariant.
        cm_off = [KVCache()]
        cm_off[0].update_and_fetch(
            mx.zeros((1, 1, 4, 512), dtype=mx.float32),
            mx.zeros((1, 1, 4, 64), dtype=mx.float32),
        )
        hydrate_prompt_cache(mla_model, cm_off, mla_lazy, pos_offset=4, dtype=mx.float32)
        self.assertEqual(cm_off[0].offset, 7)
        np.testing.assert_array_equal(
            np.asarray(cm_off[0].keys[:, :, 4 : cm_off[0].offset, :], dtype=np.float32),
            np.asarray(c_kv_l, dtype=np.float32),
        )
        self.assertFalse(
            np.allclose(
                np.asarray(cm_off[0].values[:, :, 4 : cm_off[0].offset, :], dtype=np.float32),
                np.asarray(k_pe_l, dtype=np.float32),
            )
        )
        # Non-b512 MLA (layer_quant_id=6) requires explicit manifest mla_<R>_<P> split.
        mla_pow2_attn = SimpleNamespace(
            kv_lora_rank=192,
            qk_rope_head_dim=64,
            embed_q=object(),
            unembed_out=object(),
            rope=nn.RoPE(64, traditional=True, base=10000.0),
        )
        mla_pow2_model = SimpleNamespace(
            layers=[SimpleNamespace(self_attn=mla_pow2_attn)],
            args=SimpleNamespace(),
            make_cache=lambda: [KVCache()],
        )
        k_mla_256 = rng.standard_normal((2, 1, 256)).astype(np.float32) * 0.25
        mla_256_blob = encode_mkkv_v2(
            scope="generic_mla",
            n_tokens=2,
            layers_kv={0: (k_mla_256, None)},
            layer_quants={0: KvQuantKind.MLA_INT4_G32_FWHT},
            n_kv_heads=1,
        )
        mla_256_page = parse_mkkv(mla_256_blob, decode_tensors=False, validate_numeric=True)
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(mla_pow2_model, [KVCache()], mla_256_page, dtype=mx.float32)
        mla_256_loaded = LoadedMongrelKVPage(
            page=mla_256_page,
            sha256=compute_sha256_hex(mla_256_blob),
            crc32=compute_crc32(mla_256_blob),
            nbytes=len(mla_256_blob),
            manifest={"position_contract": "engine_post_rope:mla_192_64"},
            source_path=None,
        )
        cm_256 = [KVCache()]
        hydrate_prompt_cache(mla_pow2_model, cm_256, mla_256_loaded, dtype=mx.float32)
        self.assertEqual(cm_256[0].offset, 2)
        self.assertEqual(tuple(cm_256[0].keys[:, :, : cm_256[0].offset, :].shape), (1, 1, 2, 192))
        self.assertEqual(tuple(cm_256[0].values[:, :, : cm_256[0].offset, :].shape), (1, 1, 2, 64))

        # MLA unrotated quant IDs 1..3 (BF16, INT8_G32, INT4_G32) at delta_pos=0 and delta_pos>0.
        for unrot_q in (KvQuantKind.BF16, KvQuantKind.INT8_G32, KvQuantKind.INT4_G32):
            u_blob = encode_mkkv_v2(
                scope="generic_mla",
                n_tokens=2,
                layers_kv={0: (k_mla_256, None)},
                layer_quants={0: unrot_q},
                n_kv_heads=1,
            )
            u_eager = parse_mkkv(u_blob, decode_tensors=True)
            u_lazy = parse_mkkv(u_blob, decode_tensors=False, validate_numeric=True)
            u_loaded_e = LoadedMongrelKVPage(
                page=u_eager,
                sha256=compute_sha256_hex(u_blob),
                crc32=compute_crc32(u_blob),
                nbytes=len(u_blob),
                manifest={"position_contract": "engine_post_rope:mla_192_64"},
                source_path=None,
            )
            u_loaded_l = LoadedMongrelKVPage(
                page=u_lazy,
                sha256=compute_sha256_hex(u_blob),
                crc32=compute_crc32(u_blob),
                nbytes=len(u_blob),
                manifest={"position_contract": "engine_post_rope:mla_192_64"},
                source_path=None,
            )
            for off in (0, 3):
                cu_e = [KVCache()]
                cu_l = [KVCache()]
                if off > 0:
                    cu_e[0].update_and_fetch(
                        mx.zeros((1, 1, off, 192), dtype=mx.float32),
                        mx.zeros((1, 1, off, 64), dtype=mx.float32),
                    )
                    cu_l[0].update_and_fetch(
                        mx.zeros((1, 1, off, 192), dtype=mx.float32),
                        mx.zeros((1, 1, off, 64), dtype=mx.float32),
                    )
                hydrate_prompt_cache(
                    mla_pow2_model, cu_e, u_loaded_e, pos_offset=off, dtype=mx.float32
                )
                hydrate_prompt_cache(
                    mla_pow2_model, cu_l, u_loaded_l, pos_offset=off, dtype=mx.float32
                )
                self.assertEqual(cu_l[0].offset, off + 2)
                np.testing.assert_allclose(
                    np.asarray(cu_e[0].keys[:, :, : cu_e[0].offset, :], dtype=np.float32),
                    np.asarray(cu_l[0].keys[:, :, : cu_l[0].offset, :], dtype=np.float32),
                    atol=1e-5,
                )
                np.testing.assert_allclose(
                    np.asarray(cu_e[0].values[:, :, : cu_e[0].offset, :], dtype=np.float32),
                    np.asarray(cu_l[0].values[:, :, : cu_l[0].offset, :], dtype=np.float32),
                    atol=1e-5,
                )

        # Reject non-post-RoPE, bare, contradictory, or duplicate MLA position_contract declarations.
        for bad_pc in (
            "engine_pre_rope:mla_192_64",
            "mla_192_64",
            "engine_post_rope:mla_192_64:mla_192_64",
            "engine_post_rope:mla_128_128",
            "cascade_nope_v1",
        ):
            bad_loaded = LoadedMongrelKVPage(
                page=mla_256_page,
                sha256=compute_sha256_hex(mla_256_blob),
                crc32=compute_crc32(mla_256_blob),
                nbytes=len(mla_256_blob),
                manifest={"position_contract": bad_pc},
                source_path=None,
            )
            with self.assertRaises(MongrelKVCompatibilityError):
                hydrate_prompt_cache(mla_pow2_model, [KVCache()], bad_loaded, dtype=mx.float32)

        # Even b512 rejects contradictory non-post-RoPE position_contract.
        bad_b512_loaded = LoadedMongrelKVPage(
            page=mla_lazy,
            sha256=compute_sha256_hex(mla_blob),
            crc32=compute_crc32(mla_blob),
            nbytes=len(mla_blob),
            manifest={"position_contract": "engine_pre_rope"},
            source_path=None,
        )
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(mla_model, [KVCache()], bad_b512_loaded, dtype=mx.float32)

        # MLA layer with generic layer_type="full_attention" or block_type="*" still classifies as MLA.
        mla_labeled_layer = SimpleNamespace(
            layer_type="full_attention", block_type="*", self_attn=mla_attn
        )
        mla_labeled_model = SimpleNamespace(
            layers=[mla_labeled_layer],
            args=SimpleNamespace(),
            make_cache=lambda: [KVCache()],
        )
        cm_labeled = [KVCache()]
        hydrate_prompt_cache(mla_labeled_model, cm_labeled, mla_lazy, dtype=mx.float32)
        self.assertEqual(cm_labeled[0].offset, 3)
        # Non-MLA page into MLA-labeled layer fails closed!
        non_mla_blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=2,
            layers_kv={
                0: (
                    rng.standard_normal((2, 2, 64)).astype(np.float32) * 0.2,
                    rng.standard_normal((2, 2, 64)).astype(np.float32) * 0.2,
                )
            },
            layer_quants={0: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(
                mla_labeled_model, [KVCache()], parse_mkkv(non_mla_blob), dtype=mx.float32
            )

        # prepare_and_hydrate_prompt_cache MUST NOT mutate caller prompt_cache before rejecting!
        class _CountingMlaModel:
            def __init__(self, layers, looped=False):
                self.layers = layers
                self.args = SimpleNamespace(is_looped=looped)
                self.prefill_calls = 0

            def make_cache(self):
                return [KVCache()]

            def __call__(self, inputs, cache=None):
                self.prefill_calls += 1
                if cache is not None:
                    z1 = mx.zeros((1, 1, int(inputs.shape[1]), 192), dtype=mx.float32)
                    z2 = mx.zeros((1, 1, int(inputs.shape[1]), 64), dtype=mx.float32)
                    cache[0].update_and_fetch(z1, z2)
                return mx.zeros((1, int(inputs.shape[1]), 16), dtype=mx.float32)

        bad_mla_for_prefill = LoadedMongrelKVPage(
            page=mla_256_page,
            sha256=compute_sha256_hex(mla_256_blob),
            crc32=compute_crc32(mla_256_blob),
            nbytes=len(mla_256_blob),
            manifest={"position_contract": "engine_pre_rope:mla_192_64"},
            source_path=None,
        )
        m_pre = _CountingMlaModel([SimpleNamespace(self_attn=mla_pow2_attn)])
        live_pc = [KVCache()]
        with self.assertRaises(MongrelKVCompatibilityError):
            prepare_and_hydrate_prompt_cache(
                m_pre, [1, 2, 3, 4], bad_mla_for_prefill, pos_offset=2, prompt_cache=live_pc
            )
        self.assertEqual(m_pre.prefill_calls, 0)
        self.assertEqual(live_pc[0].offset, 0)
        self.assertIsNone(live_pc[0].keys)

        m_loop = _CountingMlaModel([SimpleNamespace(self_attn=mla_pow2_attn)], looped=True)
        live_pc2 = [KVCache()]
        with self.assertRaises(MongrelKVCompatibilityError):
            prepare_and_hydrate_prompt_cache(
                m_loop, [1, 2, 3, 4], mla_256_loaded, pos_offset=2, prompt_cache=live_pc2
            )
        self.assertEqual(m_loop.prefill_calls, 0)
        self.assertEqual(live_pc2[0].offset, 0)

        # Hydrating MLA into non-MLA model or cache=None fails closed.
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(None, [KVCache()], mla_lazy, dtype=mx.float32)
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_prompt_cache(gqa_model, [KVCache()], mla_lazy, dtype=mx.float32)

    def test_review_r1_stat_specificity_hybrid_caps_and_inflight_tenant_invalidation(self):
        from mongrelkv import (
            CHSP_MAGIC,
            HYBRID_ENVELOPE_BYTES,
            CascadeAttnLayer,
            CascadeHeader,
            CascadeKvType,
            CascadeMambaLayer,
            CascadeStatePage,
            HybridEnvelope,
            HybridRecurrentQuant,
            encode_chsp,
            encode_hybrid_kv_tensor,
        )
        from mongrelkv_mlx.hydrate import MongrelKVPageCache, _page_decoded_fp32_bytes

        rng = np.random.default_rng(999)
        lmap = {
            0: (
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.3,
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.3,
            )
        }
        blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=lmap,
            layer_quants={0: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        # Build a minimal CHSP page for warm-hit max_decoded_bytes enforcement check.
        chsp_k = rng.standard_normal((2, 2, 32)).astype(np.float32) * 0.2
        chsp_v = rng.standard_normal((2, 2, 32)).astype(np.float32) * 0.2
        chsp_page = CascadeStatePage(
            envelope=HybridEnvelope(
                magic=CHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=HYBRID_ENVELOPE_BYTES + 58 + 15 + 2,
                payload_bytes=0,
                n_pos=2,
                tmax=16,
                model_fingerprint=b"\x11" * 32,
                tokenizer_fingerprint=b"\x22" * 32,
                adapter_fingerprint=b"\x00" * 32,
                prefix_token_sha256=b"\x33" * 32,
            ),
            header=CascadeHeader(
                hidden=32,
                n_mamba=1,
                n_attn=1,
                n_heads=2,
                n_kv_heads=2,
                head_dim=32,
                rope_dim=0,
                ssm_conv_kernel=4,
                ssm_inner_size=32,
                ssm_n_groups=1,
                ssm_state_size=16,
                ssm_n_heads=2,
                ssm_head_dim=16,
                kv_type=CascadeKvType.F16,
                last_hidden_valid=1,
                position_contract=b"cascade_nope_v1",
                layer_pattern=b"M*",
            ),
            mamba_layers=(
                CascadeMambaLayer(
                    conv_state=np.zeros((3, 64), dtype=np.float32),
                    ssm_state=np.zeros((2, 16, 16), dtype=np.float32),
                ),
            ),
            attn_layers=(
                CascadeAttnLayer(
                    k_bytes=encode_hybrid_kv_tensor(chsp_k, CascadeKvType.F16),
                    v_bytes=encode_hybrid_kv_tensor(chsp_v, CascadeKvType.F16),
                ),
            ),
            last_hidden=np.zeros((32,), dtype=np.float32),
        )
        chsp_blob = encode_chsp(chsp_page, quant=HybridRecurrentQuant.FP32)
        chsp_dec_bytes = _page_decoded_fp32_bytes(chsp_page)
        self.assertGreater(chsp_dec_bytes, 0)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "doc.mkkv").write_bytes(blob)
            (root / "state.chsp").write_bytes(chsp_blob)

            # 1. Stat fast-path hydrate_target specificity + direct caller recovery without raw_blob_loader.
            pc = MongrelKVPageCache()
            s1, r1, pd1 = pc.load_verified_summary(
                "doc.mkkv",
                allowed_dir=root,
                tenant_id="t1",
                hydrate_target=("model-a", str(mx.float32), 0, None, None, None, None),
            )
            self.assertIsNotNone(r1)
            hydrate_prompt_cache(
                None,
                [KVCache()],
                s1.to_loaded_page(),
                dtype=mx.float32,
                page_cache=pc,
                raw_blob=r1,
                tenant_id="t1",
                policy_digest=pd1,
                model_key="model-a",
            )
            # Same model/dtype -> stat fast-path hit (raw_blob=None).
            s_hit, r_hit, _ = pc.load_verified_summary(
                "doc.mkkv",
                allowed_dir=root,
                tenant_id="t1",
                hydrate_target=("model-a", str(mx.float32), 0, None, None, None, None),
            )
            self.assertIsNone(r_hit)
            self.assertEqual(pc.stats["stat_fast_path_hits"], 1)
            # Different model_key -> stat fast-path MISS (returns raw_blob!).
            _, r_miss_m, _ = pc.load_verified_summary(
                "doc.mkkv",
                allowed_dir=root,
                tenant_id="t1",
                hydrate_target=("model-b", str(mx.float32), 0, None, None, None, None),
            )
            self.assertIsNotNone(r_miss_m)
            # Direct caller without hydrate_target AND without raw_blob_loader still succeeds on different dtype!
            s_direct, r_direct, pd_direct = pc.load_verified_summary(
                "doc.mkkv", allowed_dir=root, tenant_id="t1"
            )
            self.assertIsNone(r_direct)
            c_bf16 = [KVCache()]
            hr_bf16 = hydrate_prompt_cache(
                None,
                c_bf16,
                s_direct.to_loaded_page(),
                dtype=mx.bfloat16,
                page_cache=pc,
                raw_blob=r_direct,
                tenant_id="t1",
                policy_digest=pd_direct,
                model_key="model-a",
            )
            self.assertFalse(hr_bf16.extra_metadata["hydrated_cache_hit"])
            self.assertEqual(c_bf16[0].offset, 4)

            # 2. Warm-hit max_decoded_bytes enforcement on cached CHSP page (digest/stat/immutable).
            pc_h = MongrelKVPageCache(immutable_page_cache=True)
            sh, rh, _ = pc_h.load_verified_summary("state.chsp", allowed_dir=root, tenant_id="th")
            self.assertIsNotNone(rh)
            # Tightened ceiling on warm immutable hit MUST reject fail-closed!
            with self.assertRaises(MongrelKVValidationError) as ctx_chsp:
                pc_h.load_verified_summary(
                    "state.chsp",
                    allowed_dir=root,
                    tenant_id="th",
                    max_decoded_bytes=chsp_dec_bytes - 1,
                )
            self.assertIn(str(chsp_dec_bytes), str(ctx_chsp.exception))
            # Exact ceiling succeeds on warm hit!
            sh2, rh2, _ = pc_h.load_verified_summary(
                "state.chsp",
                allowed_dir=root,
                tenant_id="th",
                max_decoded_bytes=chsp_dec_bytes,
            )
            self.assertIsNone(rh2)
            self.assertEqual(sh2.sha256, sh.sha256)

            # 3. In-flight invalidate_tenant prevents stale repopulation of immutable and hydrated caches.
            pc_race = MongrelKVPageCache(immutable_page_cache=True)
            epoch_imm = pc_race._immutable_epoch("t-race")
            epoch_hyd = pc_race._hydrated_epoch("t-race")
            pc_race.invalidate_tenant("t-race")
            self.assertFalse(
                pc_race._put_immutable_if_current(
                    ("t-race", "stale"), s1, 128, tenant_id="t-race", expected_epoch=epoch_imm
                )
            )
            self.assertEqual(len(pc_race.immutable_path_cache), 0)
            from mongrelkv_mlx.hydrate import _HydratedMlxPage

            dummy_entry = _HydratedMlxPage(format="mkkv_v2", n_tokens=4, memory_bytes=128)
            self.assertFalse(
                pc_race.put_hydrated_if_current(
                    ("t-race", "stale-h"),
                    dummy_entry,
                    128,
                    tenant_id="t-race",
                    expected_epoch=epoch_hyd,
                )
            )
            self.assertEqual(len(pc_race.hydrated_cache), 0)

            # 4. R2-1: Caller manifest mutation MUST NOT poison cached summaries or other tenants!
            from mongrelkv import compute_combined_page_checksum

            raw_src = b"manifest-isolation-raw"
            (root / "iso.mkkv").write_bytes(blob)
            (root / "iso.raw").write_bytes(raw_src)
            (root / "iso.manifest.json").write_text(
                json.dumps(
                    {
                        "memory_id": 1,
                        "revision_id": 1,
                        "parent_id": None,
                        "lineage_id": 1,
                        "principal_scope": [1, 1],
                        "policy_generation": 0,
                        "transaction_generation": 1,
                        "valid_from_ts": 0,
                        "valid_to_ts": 0,
                        "content_hash": compute_sha256_hex(raw_src),
                        "source_byte_ranges": [[0, len(raw_src)]],
                        "tokenizer_fingerprint": "0" * 64,
                        "token_ids": [1, 2, 3, 4],
                        "byte_token_map": [[0, 0]],
                        "embedder_fingerprint": "0" * 64,
                        "representation_kind": "mongrel_kv",
                        "model_fingerprint": "0" * 64,
                        "adapter_fingerprint": None,
                        "layer_set": [0],
                        "shape": [1, 4, 2],
                        "dtype": "mixed_v2",
                        "quantization": "mixed_v2",
                        "position_contract": "engine_post_rope",
                        "payload_reference": "iso.mkkv",
                        "checksum": compute_combined_page_checksum(raw_src, blob),
                        "enable_thinking": False,
                    }
                ),
                encoding="utf-8",
            )
            pc_iso = MongrelKVPageCache(immutable_page_cache=False)
            sa, ra, _ = pc_iso.load_verified_summary("iso.mkkv", allowed_dir=root, tenant_id="ta")
            self.assertEqual(sa.manifest["policy_generation"], 0)
            # Tenant A mutates both summary.manifest AND loaded.manifest in place.
            sa.manifest["policy_generation"] = 99
            loaded_a = sa.to_loaded_page()
            loaded_a.manifest["policy_generation"] = 100
            # Tenant B re-reads (hits shared digest_cache) and MUST still fail min_policy_generation=1!
            with self.assertRaises(MongrelKVSecurityError):
                pc_iso.load_verified_summary(
                    "iso.mkkv", allowed_dir=root, tenant_id="tb", min_policy_generation=1
                )

            # 5. R2-2: Supplied prompt_cache with uncovered SWA layer MUST NOT be mutated on pos_offset>0!
            class _CountingSwaModel:
                def __init__(self):
                    self.layers = [
                        SimpleNamespace(
                            layer_type="full_attention",
                            self_attn=SimpleNamespace(
                                n_kv_heads=2, head_dim=32, is_sliding=False
                            ),
                        ),
                        SimpleNamespace(
                            layer_type="sliding_attention",
                            self_attn=SimpleNamespace(
                                n_kv_heads=2, head_dim=32, is_sliding=True
                            ),
                        ),
                    ]
                    self.args = SimpleNamespace()
                    self.calls = 0

                def make_cache(self):
                    return [KVCache(), RotatingKVCache(max_size=8)]

                def __call__(self, inputs, cache=None):
                    self.calls += 1
                    if cache is not None:
                        z = mx.zeros((1, 2, int(inputs.shape[1]), 32), dtype=mx.float32)
                        for c in cache:
                            c.update_and_fetch(z, z)
                    return mx.zeros((1, int(inputs.shape[1]), 16), dtype=mx.float32)

            swa_m = _CountingSwaModel()
            supplied_swa = [KVCache(), RotatingKVCache(max_size=8)]
            with self.assertRaises(MongrelKVCompatibilityError):
                prepare_and_hydrate_prompt_cache(
                    swa_m,
                    [1, 2, 3, 4],
                    parse_mkkv(blob),
                    pos_offset=2,
                    rope_dim=0,
                    prompt_cache=supplied_swa,
                )
            self.assertEqual(swa_m.calls, 0)
            self.assertEqual(supplied_swa[0].offset, 0)
            self.assertEqual(supplied_swa[1].offset, 0)

            # 5b. R2-2b: Actual prefill failure on a supplied prompt_cache rolls back cache state!
            class _FailingPrefillModel:
                def __init__(self):
                    self.layers = [
                        SimpleNamespace(
                            layer_type="full_attention",
                            self_attn=SimpleNamespace(
                                n_kv_heads=2, head_dim=32, is_sliding=False
                            ),
                        )
                    ]
                    self.args = SimpleNamespace()
                    self.calls = 0

                def make_cache(self):
                    return [KVCache()]

                def __call__(self, inputs, cache=None):
                    self.calls += 1
                    if cache is not None:
                        z = mx.ones((1, 2, int(inputs.shape[1]), 32), dtype=mx.float32)
                        cache[0].update_and_fetch(z, z)
                    if self.calls == 2:
                        raise RuntimeError("injected prefill chunk failure")
                    return mx.zeros((1, int(inputs.shape[1]), 16), dtype=mx.float32)

            fail_m = _FailingPrefillModel()
            supplied_rb = [KVCache()]
            with self.assertRaisesRegex(RuntimeError, "injected prefill chunk failure"):
                prepare_and_hydrate_prompt_cache(
                    fail_m,
                    [1, 2, 3, 4],
                    parse_mkkv(blob),
                    pos_offset=2,
                    rope_dim=0,
                    prompt_cache=supplied_rb,
                    prefill_step_size=1,
                )
            self.assertEqual(fail_m.calls, 2)
            self.assertEqual(supplied_rb[0].offset, 0)
            self.assertIsNone(supplied_rb[0].keys)
            self.assertIsNone(supplied_rb[0].values)

            # 6. R2-3 & R3-P2: invalidate_path advances immutable epoch, evicts matching
            #    entries, AND preserves unrelated pinned sources for the same tenant!
            blob_b = encode_mkkv_v2(
                scope="generic_global",
                n_tokens=4,
                layers_kv={
                    0: (
                        rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.3,
                        rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.3,
                    )
                },
                layer_quants={0: KvQuantKind.INT8_G32},
                n_kv_heads=2,
            )
            (root / "other.mkkv").write_bytes(blob_b)
            pc_invp = MongrelKVPageCache(immutable_page_cache=True)
            # Populate both immutable_path_cache and _pinned_sources for iso.mkkv and other.mkkv.
            s_iso, _, _ = pc_invp.load_verified_summary(
                "iso.mkkv", allowed_dir=root, tenant_id="t-p"
            )
            s_oth, _, _ = pc_invp.load_verified_summary(
                "other.mkkv", allowed_dir=root, tenant_id="t-p"
            )
            # Second loads hit immutable_path_cache and populate _pinned_sources.
            _, r_iso_hit, _ = pc_invp.load_verified_summary(
                "iso.mkkv", allowed_dir=root, tenant_id="t-p"
            )
            s_oth_hit, r_oth_hit, pd_oth = pc_invp.load_verified_summary(
                "other.mkkv", allowed_dir=root, tenant_id="t-p"
            )
            self.assertIsNone(r_iso_hit)
            self.assertIsNone(r_oth_hit)
            self.assertEqual(len(pc_invp.immutable_path_cache), 2)
            self.assertEqual(len(pc_invp._pinned_sources), 2)

            imm_ep = pc_invp._immutable_epoch("t-p")
            pc_invp.invalidate_path("iso.mkkv", tenant_id="t-p", allowed_dir=root)
            # In-flight old-epoch put is blocked.
            self.assertFalse(
                pc_invp._put_immutable_if_current(
                    ("t-p", "iso.mkkv"),
                    sa,
                    128,
                    tenant_id="t-p",
                    expected_epoch=imm_ep,
                )
            )
            # Matching iso.mkkv is evicted from immutable_path_cache and _pinned_sources,
            # while unrelated other.mkkv pinned source is preserved and still hydrates cleanly!
            self.assertEqual(len(pc_invp._pinned_sources), 1)
            self.assertEqual(
                len(
                    pc_invp._pinned_sources.get_matching_items(
                        lambda k, _v: k[:3] == ("t-p", s_iso.sha256, s_iso.crc32)
                    )
                ),
                0,
            )
            self.assertEqual(
                len(
                    pc_invp._pinned_sources.get_matching_items(
                        lambda k, _v: k[:3] == ("t-p", s_oth.sha256, s_oth.crc32)
                    )
                ),
                1,
            )
            c_oth = [KVCache()]
            hr_oth = hydrate_prompt_cache(
                None,
                c_oth,
                s_oth_hit.to_loaded_page(),
                dtype=mx.bfloat16,
                page_cache=pc_invp,
                raw_blob=None,
                tenant_id="t-p",
                policy_digest=pd_oth,
                model_key="other-model",
            )
            self.assertEqual(c_oth[0].offset, 4)
            self.assertEqual(hr_oth.n_tokens, 4)

            # 6b. R4-P2 path-identity edge cases:
            # (a) Shared-digest paths A and B do not overwrite each other; invalidating B preserves A.
            (root / "dup_a.mkkv").write_bytes(blob_b)
            (root / "dup_b.mkkv").write_bytes(blob_b)
            pc_dup = MongrelKVPageCache(immutable_page_cache=True)
            s_da, _, _ = pc_dup.load_verified_summary("dup_a.mkkv", allowed_dir=root, tenant_id="td")
            pc_dup.load_verified_summary("dup_a.mkkv", allowed_dir=root, tenant_id="td")
            pc_dup.load_verified_summary("dup_b.mkkv", allowed_dir=root, tenant_id="td")
            pc_dup.load_verified_summary("dup_b.mkkv", allowed_dir=root, tenant_id="td")
            self.assertEqual(len(pc_dup._pinned_sources), 2)
            pc_dup.invalidate_path("dup_b.mkkv", tenant_id="td", allowed_dir=root)
            self.assertEqual(len(pc_dup._pinned_sources), 1)
            fb_a = pc_dup._load_pinned_blob_fallback("td", s_da.sha256, s_da.crc32)
            self.assertEqual(fb_a, blob_b)

            # (b) Relative-name aliases across local vs confined allowed_dir do not cross-evict!
            sub_dir = root / "sub_rel"
            sub_dir.mkdir()
            (sub_dir / "same.mkkv").write_bytes(blob_b)
            other_dir = root / "other_rel"
            other_dir.mkdir()
            (other_dir / "same.mkkv").write_bytes(blob)
            old_cwd = os.getcwd()
            try:
                os.chdir(other_dir)
                pc_alias = MongrelKVPageCache(immutable_page_cache=True)
                s_loc, _, _ = pc_alias.load_verified_summary("same.mkkv", tenant_id="ta")
                pc_alias.load_verified_summary("same.mkkv", tenant_id="ta")
                s_conf, _, _ = pc_alias.load_verified_summary(
                    "same.mkkv", allowed_dir=sub_dir, tenant_id="ta"
                )
                pc_alias.load_verified_summary(
                    "same.mkkv", allowed_dir=sub_dir, tenant_id="ta"
                )
                self.assertEqual(len(pc_alias._pinned_sources), 2)
                # Invalidating confined sub_dir/same.mkkv MUST preserve local other_dir/same.mkkv!
                pc_alias.invalidate_path("same.mkkv", tenant_id="ta", allowed_dir=sub_dir)
                self.assertEqual(len(pc_alias._pinned_sources), 1)
                self.assertIsNotNone(
                    pc_alias._load_pinned_blob_fallback("ta", s_loc.sha256, s_loc.crc32)
                )
                # Re-populate confined, then invalidate local same.mkkv -> confined MUST survive!
                pc_alias.load_verified_summary(
                    "same.mkkv", allowed_dir=sub_dir, tenant_id="ta"
                )
                pc_alias.load_verified_summary(
                    "same.mkkv", allowed_dir=sub_dir, tenant_id="ta"
                )
                self.assertEqual(len(pc_alias._pinned_sources), 2)
                pc_alias.invalidate_path("same.mkkv", tenant_id="ta")
                self.assertEqual(len(pc_alias._pinned_sources), 1)
                self.assertIsNotNone(
                    pc_alias._load_pinned_blob_fallback("ta", s_conf.sha256, s_conf.crc32)
                )

                # (c) Local ".." alias canonicalizes consistently with resolved invalidation!
                alias_dotdot = str(other_dir / ".." / "other_rel" / "same.mkkv")
                pc_dd = MongrelKVPageCache(immutable_page_cache=False)
                s_dd, r_dd, pd_dd = pc_dd.load_verified_summary(alias_dotdot, tenant_id="tdd")
                c_dd = [KVCache()]
                hydrate_prompt_cache(
                    None,
                    c_dd,
                    s_dd.to_loaded_page(),
                    dtype=mx.float32,
                    page_cache=pc_dd,
                    raw_blob=r_dd,
                    tenant_id="tdd",
                    policy_digest=pd_dd,
                    model_key="dd-m",
                )
                # Second load takes stat fast path and records pinned source via stat_canon_key.
                _, r_dd2, _ = pc_dd.load_verified_summary(alias_dotdot, tenant_id="tdd")
                self.assertIsNone(r_dd2)
                self.assertEqual(len(pc_dd._pinned_sources), 1)
                pc_dd.invalidate_path(str((other_dir / "same.mkkv").resolve()), tenant_id="tdd")
                self.assertEqual(len(pc_dd._pinned_sources), 0)
                self.assertEqual(len(pc_dd.path_meta_cache), 0)

                # (d) Relative allowed_dir and relative local fallbacks survive process CWD changes!
                os.chdir(root)
                pc_cwd = MongrelKVPageCache(immutable_page_cache=True)
                s_rc, _, _ = pc_cwd.load_verified_summary(
                    "same.mkkv", allowed_dir="sub_rel", tenant_id="tcwd"
                )
                pc_cwd.load_verified_summary(
                    "same.mkkv", allowed_dir="sub_rel", tenant_id="tcwd"
                )
                s_rl, _, _ = pc_cwd.load_verified_summary(
                    "other_rel/same.mkkv", tenant_id="tcwd"
                )
                pc_cwd.load_verified_summary(
                    "other_rel/same.mkkv", tenant_id="tcwd"
                )
                os.chdir("/")
                self.assertEqual(
                    pc_cwd._load_pinned_blob_fallback("tcwd", s_rc.sha256, s_rc.crc32),
                    blob_b,
                )
                self.assertEqual(
                    pc_cwd._load_pinned_blob_fallback("tcwd", s_rl.sha256, s_rl.crc32),
                    blob,
                )

                # (e) R5-P2: Parent-symlink and confined allowed_dir symlink retargeting
                #     before invalidate_path still removes the old pinned source!
                real1 = root / "sym_real1"
                real2 = root / "sym_real2"
                real1.mkdir()
                real2.mkdir()
                (real1 / "page.mkkv").write_bytes(blob_b)
                (real2 / "page.mkkv").write_bytes(blob_b)
                alias_dir = root / "sym_alias"
                os.symlink(real1, alias_dir)
                # Local parent symlink retarget:
                pc_sym_loc = MongrelKVPageCache(immutable_page_cache=True)
                s_sl, _, _ = pc_sym_loc.load_verified_summary(
                    str(alias_dir / "page.mkkv"), tenant_id="tsym"
                )
                pc_sym_loc.load_verified_summary(
                    str(alias_dir / "page.mkkv"), tenant_id="tsym"
                )
                self.assertEqual(len(pc_sym_loc._pinned_sources), 1)
                os.unlink(alias_dir)
                os.symlink(real2, alias_dir)
                pc_sym_loc.invalidate_path(str(alias_dir / "page.mkkv"), tenant_id="tsym")
                self.assertEqual(len(pc_sym_loc._pinned_sources), 0)
                self.assertIsNone(
                    pc_sym_loc._load_pinned_blob_fallback("tsym", s_sl.sha256, s_sl.crc32)
                )
                # Confined allowed_dir symlink retarget:
                os.unlink(alias_dir)
                os.symlink(real1, alias_dir)
                pc_sym_conf = MongrelKVPageCache(immutable_page_cache=True)
                s_sc, _, _ = pc_sym_conf.load_verified_summary(
                    "page.mkkv", allowed_dir=alias_dir, tenant_id="tsym"
                )
                pc_sym_conf.load_verified_summary(
                    "page.mkkv", allowed_dir=alias_dir, tenant_id="tsym"
                )
                self.assertEqual(len(pc_sym_conf._pinned_sources), 1)
                os.unlink(alias_dir)
                os.symlink(real2, alias_dir)
                pc_sym_conf.invalidate_path(
                    "page.mkkv", allowed_dir=alias_dir, tenant_id="tsym"
                )
                self.assertEqual(len(pc_sym_conf._pinned_sources), 0)
                self.assertIsNone(
                    pc_sym_conf._load_pinned_blob_fallback("tsym", s_sc.sha256, s_sc.crc32)
                )
                # R7-P2: Non-immutable path_meta_cache entries are ALSO removed on retarget!
                os.unlink(alias_dir)
                os.symlink(real1, alias_dir)
                pc_pm_loc = MongrelKVPageCache(immutable_page_cache=False)
                pc_pm_loc.load_verified_summary(
                    str(alias_dir / "page.mkkv"), tenant_id="tpm"
                )
                self.assertEqual(len(pc_pm_loc.path_meta_cache), 1)
                os.unlink(alias_dir)
                os.symlink(real2, alias_dir)
                pc_pm_loc.invalidate_path(str(alias_dir / "page.mkkv"), tenant_id="tpm")
                self.assertEqual(len(pc_pm_loc.path_meta_cache), 0)

                os.unlink(alias_dir)
                os.symlink(real1, alias_dir)
                pc_pm_conf = MongrelKVPageCache(immutable_page_cache=False)
                pc_pm_conf.load_verified_summary(
                    "page.mkkv", allowed_dir=alias_dir, tenant_id="tpm"
                )
                self.assertEqual(len(pc_pm_conf.path_meta_cache), 1)
                os.unlink(alias_dir)
                os.symlink(real2, alias_dir)
                pc_pm_conf.invalidate_path(
                    "page.mkkv", allowed_dir=alias_dir, tenant_id="tpm"
                )
                self.assertEqual(len(pc_pm_conf.path_meta_cache), 0)

                # (f) R6-P2: Symlink + ".." invalidation MUST NOT over-evict unrelated lexical path!
                sym_base = root / "sym_dotdot_base"
                sym_target = sym_base / "target"
                sym_sub = sym_target / "sub"
                sym_sub.mkdir(parents=True)
                (sym_target / "p.mkkv").write_bytes(blob_b)
                (sym_base / "p.mkkv").write_bytes(blob)
                sym_link = sym_base / "alias"
                os.symlink(sym_sub, sym_link)
                # Local: alias/../p.mkkv resolves to sym_target/p.mkkv, NOT sym_base/p.mkkv!
                pc_sdd_loc = MongrelKVPageCache(immutable_page_cache=True)
                s_tgt, _, _ = pc_sdd_loc.load_verified_summary(
                    str(sym_target / "p.mkkv"), tenant_id="tsdd"
                )
                pc_sdd_loc.load_verified_summary(
                    str(sym_target / "p.mkkv"), tenant_id="tsdd"
                )
                s_unrel, _, _ = pc_sdd_loc.load_verified_summary(
                    str(sym_base / "p.mkkv"), tenant_id="tsdd"
                )
                pc_sdd_loc.load_verified_summary(
                    str(sym_base / "p.mkkv"), tenant_id="tsdd"
                )
                self.assertEqual(len(pc_sdd_loc._pinned_sources), 2)
                pc_sdd_loc.invalidate_path(
                    str(sym_link) + "/../p.mkkv", tenant_id="tsdd"
                )
                self.assertEqual(len(pc_sdd_loc._pinned_sources), 1)
                self.assertIsNone(
                    pc_sdd_loc._load_pinned_blob_fallback("tsdd", s_tgt.sha256, s_tgt.crc32)
                )
                self.assertEqual(
                    pc_sdd_loc._load_pinned_blob_fallback("tsdd", s_unrel.sha256, s_unrel.crc32),
                    blob,
                )
                # Confined: allowed_dir=alias/.. with leaf p.mkkv preserves sym_base/p.mkkv!
                pc_sdd_conf = MongrelKVPageCache(immutable_page_cache=True)
                pc_sdd_conf.load_verified_summary(
                    "p.mkkv", allowed_dir=sym_target, tenant_id="tsdd"
                )
                pc_sdd_conf.load_verified_summary(
                    "p.mkkv", allowed_dir=sym_target, tenant_id="tsdd"
                )
                pc_sdd_conf.load_verified_summary(
                    "p.mkkv", allowed_dir=sym_base, tenant_id="tsdd"
                )
                pc_sdd_conf.load_verified_summary(
                    "p.mkkv", allowed_dir=sym_base, tenant_id="tsdd"
                )
                self.assertEqual(len(pc_sdd_conf._pinned_sources), 2)
                pc_sdd_conf.invalidate_path(
                    "p.mkkv", allowed_dir=str(sym_link) + "/..", tenant_id="tsdd"
                )
                self.assertEqual(len(pc_sdd_conf._pinned_sources), 1)
                self.assertIsNone(
                    pc_sdd_conf._load_pinned_blob_fallback("tsdd", s_tgt.sha256, s_tgt.crc32)
                )
                self.assertEqual(
                    pc_sdd_conf._load_pinned_blob_fallback("tsdd", s_unrel.sha256, s_unrel.crc32),
                    blob,
                )
            finally:
                os.chdir(old_cwd)

            # 7. R2-4: _pinned_sources retains ONLY path strings with exact UTF-8 byte accounting.
            pc_pin = MongrelKVPageCache(immutable_page_cache=True)
            sp, _, _ = pc_pin.load_verified_summary("iso.mkkv", allowed_dir=root, tenant_id="tpin")
            pc_pin.load_verified_summary("iso.mkkv", allowed_dir=root, tenant_id="tpin")
            self.assertEqual(len(pc_pin._pinned_sources), 1)
            stored_rec = next(iter(pc_pin._pinned_sources._entries.values()))[0]
            self.assertTrue(all(v is None or isinstance(v, str) for v in stored_rec))
            expected_pin_bytes = (
                128
                + len("tpin".encode("utf-8"))
                + len(sp.sha256.encode("utf-8"))
                + len(stored_rec[0].encode("utf-8"))
                + len(stored_rec[2].encode("utf-8"))
                + len(stored_rec[3].encode("utf-8"))
                + (len(stored_rec[1].encode("utf-8")) if stored_rec[1] is not None else 0)
            )
            self.assertEqual(pc_pin._pinned_sources.total_bytes, expected_pin_bytes)

            # 8. Mixed [MLA, GQA] architecture rejects generic_mla fail-closed in both
            #    direct hydrate_prompt_cache and prepare_and_hydrate_prompt_cache (before prefill)!
            class _MixedMlaCountingModel:
                def __init__(self):
                    self.layers = [
                        SimpleNamespace(
                            self_attn=SimpleNamespace(
                                kv_lora_rank=512,
                                qk_rope_head_dim=64,
                                embed_q=object(),
                                unembed_out=object(),
                            )
                        ),
                        SimpleNamespace(
                            layer_type="full_attention",
                            self_attn=SimpleNamespace(
                                n_kv_heads=2, head_dim=64, is_sliding=False
                            ),
                        ),
                    ]
                    self.args = SimpleNamespace()
                    self.calls = 0

                def make_cache(self):
                    return [KVCache(), KVCache()]

                def __call__(self, inputs, cache=None):
                    self.calls += 1
                    return mx.zeros((1, int(inputs.shape[1]), 16), dtype=mx.float32)

            mixed_mla_model = _MixedMlaCountingModel()
            k_mla_1 = rng.standard_normal((2, 1, 576)).astype(np.float32) * 0.2
            mla_b1 = encode_mkkv_v2(
                scope="generic_mla",
                n_tokens=2,
                layers_kv={0: (k_mla_1, None)},
                layer_quants={0: KvQuantKind.MLA_INT4_G32_FWHT_B512},
                n_kv_heads=1,
            )
            with self.assertRaises(MongrelKVCompatibilityError):
                hydrate_prompt_cache(
                    mixed_mla_model, [KVCache(), KVCache()], parse_mkkv(mla_b1), dtype=mx.float32
                )
            with self.assertRaises(MongrelKVCompatibilityError):
                prepare_and_hydrate_prompt_cache(
                    mixed_mla_model,
                    [1, 2, 3, 4],
                    parse_mkkv(mla_b1),
                    pos_offset=2,
                    dtype=mx.float32,
                )
            self.assertEqual(mixed_mla_model.calls, 0)


if __name__ == "__main__":
    unittest.main()
