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
            (page_dir / "ok.mkkv").write_bytes(mkkv_blob)
            (page_dir / "ok.manifest.json").write_text(
                json.dumps({"vo_basis_sha256": good_fp}), encoding="utf-8"
            )
            (page_dir / "bad_fp.mkkv").write_bytes(mkkv_blob)
            (page_dir / "bad_fp.manifest.json").write_text(
                json.dumps({"vo_basis_sha256": bad_fp}), encoding="utf-8"
            )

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
            self.assertIsInstance(rq_bad.get(), MongrelKVSecurityError)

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
                prefix_token_sha256=_fp(4),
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


if __name__ == "__main__":
    unittest.main()
