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
    MongrelKVSecurityError,
    MongrelKVValidationError,
    Qwen4GdnState,
    Qwen4Header,
    Qwen4IndexerState,
    Qwen4KvType,
    Qwen4LayerRow,
    Qwen4LayerState,
    Qwen4StatePage,
    encode_chsp,
    encode_hybrid_kv_tensor,
    encode_mhsp,
    encode_mkkv_v1,
    encode_mkkv_v2,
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
    MongrelKVResponseGenerator,
    generate_with_mongrelkv,
    hydrate_prompt_cache,
    prepare_and_hydrate_prompt_cache,
)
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
        from mongrelkv.mkkv import SCOPE_LAYERS, is_global_layer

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


if __name__ == "__main__":
    unittest.main()
