# SPDX-License-Identifier: MIT OR Apache-2.0

"""Pure Python + NumPy reference test suite for the canonical `mongrelkv` package."""

from __future__ import annotations

import hashlib
import io
import json
import os
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

from mongrelkv import (
    BASE_FINGERPRINT_FILENAME,
    BASE_FINGERPRINT_SCHEMA_V2,
    CHSP_MAGIC,
    HYBRID_ENVELOPE_BYTES,
    HYBRID_FLAG_ENABLE_THINKING,
    MHSP_MAGIC,
    MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
    MKKV_HEADER_BYTES,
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
    canonical_manifest_signing_bytes,
    compute_combined_page_checksum,
    compute_crc32,
    compute_mongrelkv_cache_key,
    compute_sha256_hex,
    compute_system_prompt_sha256,
    dequantize_recurrent_state,
    encode_chsp,
    encode_mhsp,
    encode_mkkv_v1,
    encode_mkkv_v2,
    extract_chat_system_prompt,
    load_mongrelkv_page,
    parse_chsp,
    parse_mhsp,
    parse_mkkv,
    parse_mongrelkv_page,
    quantize_recurrent_state,
    read_base_fingerprint,
    rebase_partial_rope_keys,
    resolve_mongrelkv_page_path,
    run_conformance_suite,
    sign_manifest_hmac,
    verify_crc32,
    verify_effective_system_prompt,
    verify_local_model_base_fingerprint,
    verify_manifest_hmac,
    verify_page_security,
)
from mongrelkv.cli import main as cli_main
from mongrelkv.security import _read_bounded_regular_file


def _fp(seed: int) -> bytes:
    return bytes([seed & 0xFF]) * 32


def _dyadic(i: int, bias: int, scale_pow2: float) -> np.float32:
    return np.float32(((i % 17) - bias) * scale_pow2)


def _build_rust_parity_mkkv_layers() -> dict[int, tuple[np.ndarray, np.ndarray]]:
    def _dyadic_tensor(seed: int) -> np.ndarray:
        n = 2 * 2 * 512
        idx = np.arange(n, dtype=np.int64)
        vals = ((((idx * 13 + seed * 7) % 31) - 15).astype(np.float32)) * np.float32(
            0.0625
        )
        return vals.reshape(2, 2, 512)

    return {
        lid: (_dyadic_tensor(i * 2 + 1), _dyadic_tensor(i * 2 + 2))
        for i, lid in enumerate((5, 11, 17, 23))
    }


def _build_rust_parity_mhsp(n_pos: int = 8) -> Qwen4StatePage:
    qh = Qwen4Header(
        hidden=16,
        n_layers=2,
        n_qsa=1,
        n_gdn=1,
        n_kv_heads=2,
        head_dim=64,
        idx_hd=8,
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
        vocab=128,
        kv_type=Qwen4KvType.Q8_0,
        has_mtp=1,
        enable_thinking=0,
        reserved=0,
    )
    kv_b = qh.kv_tensor_bytes(n_pos)
    k_q8 = bytearray()
    v_q8 = bytearray()
    for blk in range(kv_b // 34):
        k_q8.extend(struct.pack("<H", 0x3C00))
        k_q8.extend(((blk + j) & 0xFF) % 10 for j in range(32))
        v_q8.extend(struct.pack("<H", 0x3800))
        v_q8.extend((-(j % 7)) & 0xFF for j in range(32))
    k_bytes = bytes(k_q8)
    v_bytes = bytes(v_q8)

    ring = np.array(
        [_dyadic(i, 8, 0.0625) for i in range(64 * 8)], dtype=np.float32
    ).reshape(64, 8)
    pooled = np.array(
        [_dyadic(i, 4, 0.125) for i in range(2 * 8)], dtype=np.float32
    ).reshape(2, 8)
    conv = np.array(
        [_dyadic(i, 8, 0.03125) for i in range(qh.gdn_conv_elements())],
        dtype=np.float32,
    ).reshape(qh.gdn_dconv - 1, qh.gdn_c())
    state = np.array(
        [
            np.float32(1.0e-6) if i < 32 else _dyadic(i, 8, 0.25)
            for i in range(qh.gdn_state_elements())
        ],
        dtype=np.float32,
    ).reshape(qh.gdn_nv, qh.gdn_dv, qh.gdn_dk)
    ple = np.array(
        [_dyadic(i, 6, 0.0625) for i in range(qh.ple_conv_elements())],
        dtype=np.float32,
    ).reshape(qh.ple_conv_k - 1, qh.ple_ngram, qh.hc, qh.hidden)
    tok_hist = np.arange(1, n_pos + 1, dtype=np.int32)
    nextn = np.array(
        [_dyadic(i, 8, 0.25) for i in range(qh.nextn_elements())], dtype=np.float32
    ).reshape(qh.hc, qh.hidden)
    env = HybridEnvelope(
        magic=MHSP_MAGIC,
        version=1,
        flags=0,
        header_bytes=HYBRID_ENVELOPE_BYTES + 76,
        payload_bytes=0,
        n_pos=n_pos,
        tmax=128,
        model_fingerprint=_fp(0x11),
        tokenizer_fingerprint=_fp(0x22),
        adapter_fingerprint=_fp(0x33),
        prefix_token_sha256=_fp(0x44),
    )
    return Qwen4StatePage(
        envelope=env,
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
                k_bytes=k_bytes,
                v_bytes=v_bytes,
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
                gdn=Qwen4GdnState(conv_state=conv, state=state),
            ),
            Qwen4LayerState(
                row=Qwen4LayerRow(
                    layer_id=2,
                    layer_type=3,
                    presence=MHSP_PRESENCE_KV,
                    pool_stride=1,
                    n_pool=n_pos,
                ),
                k_bytes=k_bytes,
                v_bytes=v_bytes,
            ),
        ),
        ple_conv=ple,
        tok_hist=tok_hist,
        last_h_nextn=nextn,
    )


def _build_rust_parity_chsp(n_pos: int = 8) -> CascadeStatePage:
    ch = CascadeHeader(
        hidden=16,
        n_mamba=2,
        n_attn=1,
        n_heads=4,
        n_kv_heads=2,
        head_dim=32,
        rope_dim=0,
        ssm_conv_kernel=4,
        ssm_inner_size=16,
        ssm_n_groups=2,
        ssm_state_size=8,
        ssm_n_heads=2,
        ssm_head_dim=8,
        kv_type=CascadeKvType.F16,
        last_hidden_valid=1,
        position_contract=b"engine_post_rope",
        layer_pattern=b"MM*",
    )
    kv_el = n_pos * ch.n_kv_heads * ch.head_dim
    c_k = np.array([_dyadic(i, 8, 0.125) for i in range(kv_el)], dtype="<f2").tobytes()
    c_v = np.array(
        [_dyadic(i + 3, 8, 0.0625) for i in range(kv_el)], dtype="<f2"
    ).tobytes()
    mamba_layers = []
    for m in range(2):
        conv = np.array(
            [_dyadic(i + m, 8, 0.0625) for i in range(ch.conv_elements())],
            dtype=np.float32,
        ).reshape(ch.ssm_conv_kernel - 1, ch.conv_dim())
        ssm = np.array(
            [
                (
                    np.float32(-7.5e-7)
                    if (m == 0 and i < 32)
                    else _dyadic(i + m * 5, 8, 0.25)
                )
                for i in range(ch.ssm_elements())
            ],
            dtype=np.float32,
        ).reshape(ch.ssm_n_heads, ch.ssm_head_dim, ch.ssm_state_size)
        mamba_layers.append(CascadeMambaLayer(conv_state=conv, ssm_state=ssm))
    last_h = np.array(
        [_dyadic(i, 8, 0.125) for i in range(ch.hidden)], dtype=np.float32
    )
    env = HybridEnvelope(
        magic=CHSP_MAGIC,
        version=1,
        flags=0,
        header_bytes=HYBRID_ENVELOPE_BYTES
        + 58
        + len(ch.position_contract)
        + len(ch.layer_pattern),
        payload_bytes=0,
        n_pos=n_pos,
        tmax=64,
        model_fingerprint=_fp(0xAA),
        tokenizer_fingerprint=_fp(0xBB),
        adapter_fingerprint=_fp(0xCC),
        prefix_token_sha256=_fp(0xDD),
    )
    return CascadeStatePage(
        envelope=env,
        header=ch,
        mamba_layers=tuple(mamba_layers),
        attn_layers=(CascadeAttnLayer(k_bytes=c_k, v_bytes=c_v),),
        last_hidden=last_h,
    )


class TestMongrelKVReferenceCodecs(unittest.TestCase):
    """Bit-exact codec tests against Mindfall Rust golden CRC32/SHA-256 vectors."""

    def test_mkkv_v1_and_v2_rust_golden_parity(self):
        layers_kv = _build_rust_parity_mkkv_layers()
        golden = {
            "mkkv_v1_bf16": (
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.BF16,
                    n_tokens=2,
                    layers_kv=layers_kv,
                    strict_bolt_geometry=True,
                ),
                32876,
                0x44C8264F,
                "34fcb904eca751da8cbad85d42e866c0ef79eb35148652fad1cabee325701c78",
            ),
            "mkkv_v1_int8_g32": (
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.INT8_G32,
                    n_tokens=2,
                    layers_kv=layers_kv,
                    strict_bolt_geometry=True,
                ),
                17516,
                0x7713B94D,
                "5c78d2e399eb0ecda09a1cffb9712b82a4cd2294c2df8667b84d8973ed4755d0",
            ),
            "mkkv_v1_int4_g32": (
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.INT4_G32,
                    n_tokens=2,
                    layers_kv=layers_kv,
                    strict_bolt_geometry=True,
                ),
                9324,
                0xC382CF52,
                "f39aca7e5a6e3b8825630eaa76394f4c3626af0006b366aae93d161c0a063d4b",
            ),
            "mkkv_v2_l23q8_restq4": (
                encode_mkkv_v2(
                    scope="fa_5_11_17_23",
                    n_tokens=2,
                    layers_kv=layers_kv,
                    layer_quants={
                        5: KvQuantKind.INT4_G32,
                        11: KvQuantKind.INT4_G32,
                        17: KvQuantKind.INT4_G32,
                        23: KvQuantKind.INT8_G32,
                    },
                    strict_bolt_geometry=True,
                ),
                11380,
                0x28D119FD,
                "4e6c818f4c344ef92cc52278973f6b0fd115e5c4d5d98120a5729c62eb539da2",
            ),
        }
        for name, (blob, exp_len, exp_crc, exp_sha) in golden.items():
            self.assertEqual(len(blob), exp_len, name)
            self.assertEqual(compute_crc32(blob), exp_crc, name)
            self.assertEqual(compute_sha256_hex(blob), exp_sha, name)
            parsed = parse_mkkv(blob, strict_bolt_geometry=True)
            self.assertEqual(parsed.layer_ids, (5, 11, 17, 23))

    def test_mhsp_and_chsp_v1_v2_rust_golden_parity(self):
        mhsp = _build_rust_parity_mhsp()
        mhsp_cases = [
            (
                HybridRecurrentQuant.FP32,
                0x84B2CAB6,
                "09b60b4a11699762a93d5d0b290741fdccbfcf5a93b40205f3f8762b35aa7645",
            ),
            (
                HybridRecurrentQuant.INT8_G32,
                0x9D4CEAA0,
                "543dda7c908aa0fe8679b772d83641de8deca377186093db312836e5f1c424d4",
            ),
            (
                HybridRecurrentQuant.BF16,
                0x1B4F4D1D,
                "93e59d86e109ceafd39ea2d785ca44b280e25af85c05fead9c57bcdd044db90a",
            ),
        ]
        for q, exp_crc, exp_sha in mhsp_cases:
            blob = encode_mhsp(mhsp, q)
            self.assertEqual(compute_crc32(blob), exp_crc, q.label)
            self.assertEqual(compute_sha256_hex(blob), exp_sha, q.label)
            parsed = parse_mhsp(blob)
            self.assertEqual(parsed.recurrent_quant, q)
            self.assertEqual(parsed.layers[1].gdn.state.dtype, np.float32)

        chsp = _build_rust_parity_chsp()
        chsp_cases = [
            (
                HybridRecurrentQuant.FP32,
                0x42A54654,
                "5445ba218ad42e886ca440b1746d1542b2cfdabd71932116175a1b2229f90807",
            ),
            (
                HybridRecurrentQuant.INT8_G32,
                0x13931A82,
                "a51a1e3b8ddcce57086d6e3014250ba628c1a8ee50e62811f07d816bcb55f763",
            ),
            (
                HybridRecurrentQuant.BF16,
                0xBCC388ED,
                "03f1fe5ff666da32fdfcb8b114b1c64321d1a5f4733d6745b9582f65e24d9558",
            ),
        ]
        for q, exp_crc, exp_sha in chsp_cases:
            blob = encode_chsp(chsp, q)
            self.assertEqual(compute_crc32(blob), exp_crc, q.label)
            self.assertEqual(compute_sha256_hex(blob), exp_sha, q.label)
            parsed = parse_chsp(blob)
            self.assertEqual(parsed.recurrent_quant, q)
            self.assertEqual(parsed.mamba_layers[0].ssm_state.dtype, np.float32)

    def test_recurrent_quant_tail_subnormal_and_canonical_zero(self):
        vals = np.array([1.0e-6] * 32 + [0.0, 0.25, -0.5, 0.125, 0.0], dtype=np.float32)
        enc = quantize_recurrent_state(vals, HybridRecurrentQuant.INT8_G32)
        self.assertEqual(struct.unpack_from("<H", enc, 0)[0], 0x0001)
        dec = dequantize_recurrent_state(enc, len(vals), HybridRecurrentQuant.INT8_G32)
        self.assertTrue(np.all(np.isfinite(dec)))
        self.assertLess(float(np.max(np.abs(dec[32:] - vals[32:]))), 5e-3)

        tiny = np.full(32, 1.0e-12, dtype=np.float32)
        self.assertEqual(
            quantize_recurrent_state(tiny, HybridRecurrentQuant.INT8_G32), b"\x00" * 34
        )


class TestMongrelKVRopeAndSecurity(unittest.TestCase):
    """FP64 RoPE rebasing, HMAC canonicalization, and fail-closed security tests."""

    def test_rope_rebasing_all_modes_additive_and_invertible(self):
        rng = np.random.default_rng(7)
        k = rng.normal(0.0, 1.0, size=(3, 2, 64)).astype(np.float32)
        for rtype in ("proportional", "neox", "norm", "traditional"):
            k_17 = rebase_partial_rope_keys(
                k, delta_pos=17, rope_dim=16, rope_base=1_000_000.0, rope_type=rtype
            )
            k_10_7 = rebase_partial_rope_keys(
                rebase_partial_rope_keys(
                    k, delta_pos=10, rope_dim=16, rope_base=1_000_000.0, rope_type=rtype
                ),
                delta_pos=7,
                rope_dim=16,
                rope_base=1_000_000.0,
                rope_type=rtype,
            )
            self.assertLess(float(np.max(np.abs(k_17 - k_10_7))), 1e-5, rtype)
            k_back = rebase_partial_rope_keys(
                k_17, delta_pos=-17, rope_dim=16, rope_base=1_000_000.0, rope_type=rtype
            )
            self.assertLess(float(np.max(np.abs(k_back - k))), 1e-5, rtype)

        # Pure NoPE (`rope_dim=0` or `rope_type='none'`) is an exact no-op.
        k_nope = rebase_partial_rope_keys(k, delta_pos=42, rope_dim=0, rope_type="none")
        np.testing.assert_array_equal(k_nope, k)

        with self.assertRaises(MongrelKVCompatibilityError):
            rebase_partial_rope_keys(k, delta_pos=5, rope_dim=16, rope_type="bogus")

    def test_manifest_hmac_canonicalization_and_fail_closed_verification(self):
        manifest = {
            "memory_id": 42,
            "revision_id": 42,
            "parent_id": None,
            "lineage_id": 1,
            "principal_scope": [10, 20],
            "policy_generation": 3,
            "transaction_generation": 4,
            "valid_from_ts": 1000,
            "valid_to_ts": 2000,
            "content_hash": "a" * 64,
            "source_byte_ranges": [[0, 12]],
            "tokenizer_fingerprint": "b" * 64,
            "token_ids": [1, 2, 3],
            "byte_token_map": [[0, 0]],
            "embedder_fingerprint": "",
            "representation_kind": "mongrel_kv",
            "model_fingerprint": "c" * 64,
            "adapter_fingerprint": None,
            "layer_set": [5, 11, 17, 23],
            "shape": [4, 2, 2],
            "dtype": "mixed_v2",
            "quantization": "mixed_v2",
            "position_contract": "engine_post_rope",
            "payload_reference": "doc1.mkkv",
            "checksum": "d" * 64,
            "enable_thinking": False,
            "system_prompt_sha256": compute_system_prompt_sha256("strict"),
            "chunk_layout_unknown": False,
            "chunk_spans": [],
        }
        canon = canonical_manifest_signing_bytes(manifest)
        # Rust skip_serializing_if omits empty chunk_spans & false chunk_layout_unknown!
        self.assertNotIn(b"chunk_spans", canon)
        self.assertNotIn(b"chunk_layout_unknown", canon)
        self.assertNotIn(b"manifest_hmac_hex", canon)
        self.assertTrue(
            canon.startswith(b'{"memory_id":42,"revision_id":42,"parent_id":null,')
        )

        key = b"test-hmac-secret-key"
        tag = sign_manifest_hmac(manifest, key)
        signed = {**manifest, "manifest_hmac_hex": tag}
        self.assertEqual(verify_manifest_hmac(signed, key), tag)

        # Permuting dict insertion order produces identical signing bytes & HMAC!
        shuffled = dict(reversed(list(signed.items())))
        self.assertEqual(verify_manifest_hmac(shuffled, key), tag)

        # Missing / wrong key / tampered field fail closed.
        with self.assertRaises(MongrelKVSecurityError):
            verify_manifest_hmac(manifest, key)
        with self.assertRaises(MongrelKVIntegrityError):
            verify_manifest_hmac(signed, b"wrong-key")
        with self.assertRaises(MongrelKVIntegrityError):
            verify_manifest_hmac({**signed, "policy_generation": 999}, key)

    def test_fail_closed_corruption_security_and_path_confinement(self):
        blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=_build_rust_parity_mkkv_layers(),
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
            strict_bolt_geometry=True,
        )
        good_crc = compute_crc32(blob)
        self.assertEqual(verify_crc32(blob, good_crc), good_crc)
        with self.assertRaises(MongrelKVIntegrityError):
            verify_crc32(blob, good_crc ^ 1)
        for cut in (0, 3, MKKV_HEADER_BYTES - 1, len(blob) - 1):
            with self.assertRaises(MongrelKVValidationError):
                parse_mongrelkv_page(blob[:cut])
        with self.assertRaises(MongrelKVValidationError):
            parse_mongrelkv_page(blob + b"\x00")

        # Adversarial Int8Group32 bytes & MHSP enable_thinking flag & NaN F16 KV all rejected.
        for bad_raw in (
            bytes([0x00, 0x80, 0x00, 0x00]),
            bytes([0x00, 0x7C, 0x01, 0x00]),
            bytes([0x00, 0x7E, 0x01, 0x00]),
            bytes([0x00, 0x00, 0x01, 0x00]),
            bytes([0x00, 0x3C, 0x80, 0x00]),
        ):
            with self.assertRaises(MongrelKVValidationError):
                dequantize_recurrent_state(bad_raw, 2, HybridRecurrentQuant.INT8_G32)

        mhsp_bad_flag = bytearray(encode_mhsp(_build_rust_parity_mhsp()))
        mhsp_bad_flag[6:8] = struct.pack("<H", HYBRID_FLAG_ENABLE_THINKING)
        with self.assertRaises(MongrelKVValidationError):
            parse_mhsp(bytes(mhsp_bad_flag))

        chsp_nan_kv = bytearray(encode_chsp(_build_rust_parity_chsp()))
        # Flip last_hidden first float to NaN.
        chsp_nan_kv[-4:] = struct.pack("<I", 0x7FC00000)
        with self.assertRaises(MongrelKVValidationError):
            parse_chsp(bytes(chsp_nan_kv))

        # Path traversal, symlink escape, intra-dir/intermediate symlinks, and POSIX FIFO DoS protection.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "allowed"
            outside = Path(td) / "secret.mkkv"
            root.mkdir()
            real_sub = root / "real_sub"
            real_sub.mkdir()
            outside.write_bytes(blob)
            (root / "ok.mkkv").write_bytes(blob)
            (real_sub / "nested.mkkv").write_bytes(blob)
            (root / "escape.mkkv").symlink_to(outside)
            (root / "intra_link.mkkv").symlink_to(root / "ok.mkkv")
            (root / "sub_link").symlink_to(real_sub)
            self.assertEqual(
                resolve_mongrelkv_page_path("ok.mkkv", root),
                (root / "ok.mkkv").resolve(),
            )
            self.assertEqual(
                resolve_mongrelkv_page_path("real_sub/nested.mkkv", root),
                (real_sub / "nested.mkkv").resolve(),
            )
            for bad in (
                "../secret.mkkv",
                "/etc/passwd",
                "escape.mkkv",
                "intra_link.mkkv",
                "sub_link/nested.mkkv",
                "./ok.mkkv",
                "a\\b.mkkv",
            ):
                with self.assertRaises(MongrelKVSecurityError):
                    resolve_mongrelkv_page_path(bad, root)

            # Direct load without allowed_dir also rejects symlinks & symlinked sidecar manifests.
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page(root / "intra_link.mkkv")
            (root / "sym_man.mkkv").write_bytes(blob)
            (root / "real_man.json").write_text("{}", encoding="utf-8")
            (root / "sym_man.manifest.json").symlink_to(root / "real_man.json")
            with self.assertRaises(MongrelKVSecurityError):
                load_mongrelkv_page(root / "sym_man.mkkv")

            # Symlinked mindfall_base_fingerprint.json fails closed.
            model_sym = Path(td) / "model_sym"
            model_sym.mkdir()
            good_bfp_file = Path(td) / "real_bfp.json"
            good_bfp_file.write_text(
                json.dumps(
                    {
                        "schema": BASE_FINGERPRINT_SCHEMA_V2,
                        "vo_basis_sha256": hashlib.sha256(b"vo").hexdigest(),
                        "is_oscar_rv_folded": False,
                    }
                ),
                encoding="utf-8",
            )
            (model_sym / BASE_FINGERPRINT_FILENAME).symlink_to(good_bfp_file)
            with self.assertRaises(MongrelKVSecurityError):
                read_base_fingerprint(model_sym)

            # POSIX FIFO must fail closed immediately (O_NONBLOCK) without hanging.
            if hasattr(os, "mkfifo"):
                fifo_page = root / "pipe.mkkv"
                os.mkfifo(fifo_page)
                with self.assertRaises(MongrelKVSecurityError):
                    _read_bounded_regular_file(fifo_page, 4096)
                with self.assertRaises(MongrelKVSecurityError):
                    resolve_mongrelkv_page_path("pipe.mkkv", root)
                with self.assertRaises(MongrelKVSecurityError):
                    load_mongrelkv_page(fifo_page)
                model_fifo = Path(td) / "model_fifo"
                model_fifo.mkdir()
                os.mkfifo(model_fifo / BASE_FINGERPRINT_FILENAME)
                with self.assertRaises(MongrelKVSecurityError):
                    read_base_fingerprint(model_fifo)

    def test_security_missing_raw_content_hash_strict_bfp_and_bf16_quant(self):
        layers_kv = _build_rust_parity_mkkv_layers()
        bf16_blob = encode_mkkv_v1(
            scope="fa_5_11_17_23",
            quant=KvQuantKind.BF16,
            n_tokens=2,
            layers_kv=layers_kv,
            strict_bolt_geometry=True,
        )
        bf16_page = parse_mkkv(bf16_blob, strict_bolt_geometry=True)
        int4_blob = encode_mkkv_v1(
            scope="fa_5_11_17_23",
            quant=KvQuantKind.INT4_G32,
            n_tokens=2,
            layers_kv=layers_kv,
            strict_bolt_geometry=True,
        )
        int4_page = parse_mkkv(int4_blob, strict_bolt_geometry=True)

        # P1-2: manifest.content_hash without .raw sidecar MUST fail closed even without checksum.
        raw_sha = compute_sha256_hex(b"evidence")
        with self.assertRaises(MongrelKVIntegrityError):
            verify_page_security(
                bf16_blob,
                bf16_page,
                manifest={"content_hash": raw_sha},
                raw_sidecar_bytes=None,
            )
        verify_page_security(
            bf16_blob,
            bf16_page,
            manifest={"content_hash": raw_sha},
            raw_sidecar_bytes=b"evidence",
        )

        # P1-3: read_base_fingerprint and unconditional manifest.base_fingerprint enforce strict bool & schema.
        vo_hex = hashlib.sha256(b"strict-vo").hexdigest()
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td)
            for bad_obj in (
                {
                    "schema": BASE_FINGERPRINT_SCHEMA_V2,
                    "vo_basis_sha256": vo_hex,
                    "is_oscar_rv_folded": "false",
                },
                {
                    "schema": BASE_FINGERPRINT_SCHEMA_V2,
                    "vo_basis_sha256": vo_hex,
                    "is_oscar_rv_folded": 0,
                },
                {
                    "schema": BASE_FINGERPRINT_SCHEMA_V2,
                    "vo_basis_sha256": "not-a-64-hex-digest",
                    "is_oscar_rv_folded": False,
                },
                {
                    "schema": "mindfall.base_vo_fingerprint.v999",
                    "vo_basis_sha256": vo_hex,
                    "is_oscar_rv_folded": False,
                },
            ):
                (mdir / BASE_FINGERPRINT_FILENAME).write_text(
                    json.dumps(bad_obj), encoding="utf-8"
                )
                with self.assertRaises(MongrelKVSecurityError):
                    read_base_fingerprint(mdir)
                # Unconditional check even when expected_base_fingerprint is None.
                with self.assertRaises(MongrelKVSecurityError):
                    verify_page_security(
                        bf16_blob,
                        bf16_page,
                        manifest={"base_fingerprint": bad_obj},
                    )
            good_obj = {
                "schema": BASE_FINGERPRINT_SCHEMA_V2,
                "vo_basis_sha256": vo_hex,
                "is_oscar_rv_folded": True,
            }
            (mdir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(good_obj), encoding="utf-8"
            )
            self.assertEqual(read_base_fingerprint(mdir)["is_oscar_rv_folded"], True)
            verify_page_security(
                bf16_blob, bf16_page, manifest={"base_fingerprint": good_obj}
            )

        # P2: BF16 pages accept both "none" and "bf16" manifest quantization; int4 rejects "none".
        verify_page_security(
            bf16_blob, bf16_page, manifest={"quantization": "none", "dtype": "bf16"}
        )
        verify_page_security(
            bf16_blob, bf16_page, manifest={"quantization": "bf16", "dtype": "bf16"}
        )
        with self.assertRaises(MongrelKVSecurityError):
            verify_page_security(
                int4_blob, int4_page, manifest={"quantization": "none", "dtype": "int4"}
            )

    def test_cli_verify_single_page_and_local_model_fingerprint(self):
        blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=_build_rust_parity_mkkv_layers(),
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.INT4_G32,
                23: KvQuantKind.INT8_G32,
            },
            strict_bolt_geometry=True,
        )
        raw_text = b"evidence"
        sys_prompt = "You are a concise assistant."
        sys_sha = compute_system_prompt_sha256(sys_prompt)
        base_fp = hashlib.sha256(b"bolt-vo-fp").hexdigest()
        hmac_key = b"cli-hmac-key"

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            page_path = root / "doc.mkkv"
            raw_path = root / "doc.raw"
            man_path = root / "doc.manifest.json"
            model_dir = root / "model"
            model_dir.mkdir()
            page_path.write_bytes(blob)
            raw_path.write_bytes(raw_text)
            (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {"schema": BASE_FINGERPRINT_SCHEMA_V2, "vo_basis_sha256": base_fp}
                ),
                encoding="utf-8",
            )
            manifest = {
                "content_hash": compute_sha256_hex(raw_text),
                "checksum": compute_combined_page_checksum(raw_text, blob),
                "payload_crc32": f"{compute_crc32(blob):08x}",
                "payload_sha256": compute_sha256_hex(blob),
                "representation_kind": "mongrel_kv",
                "scope": "fa_5_11_17_23",
                "layer_set": [5, 11, 17, 23],
                "quantization": "mixed_v2",
                "dtype": "mixed_v2",
                "shape": [4, 2, 2],
                "system_prompt_sha256": sys_sha,
                "vo_basis_sha256": base_fp,
                "enable_thinking": False,
            }
            manifest["manifest_hmac_hex"] = sign_manifest_hmac(manifest, hmac_key)
            man_path.write_text(json.dumps(manifest), encoding="utf-8")

            loaded = load_mongrelkv_page(
                page_path, hmac_key=hmac_key, strict_bolt_geometry=True
            )
            verify_effective_system_prompt(loaded, sys_prompt)
            verify_local_model_base_fingerprint(loaded, model_dir)
            self.assertEqual(
                extract_chat_system_prompt(
                    [
                        {
                            "role": "system",
                            "content": [{"type": "text", "text": sys_prompt}],
                        }
                    ]
                ),
                sys_prompt,
            )
            self.assertEqual(
                len(
                    compute_mongrelkv_cache_key(
                        model_key="m", page_sha256=loaded.sha256
                    )[1]
                ),
                len("mongrelkv:") + 64,
            )

            out = io.StringIO()
            with redirect_stdout(out):
                rc = cli_main(
                    [
                        str(page_path),
                        "--crc32",
                        f"{compute_crc32(blob):08x}",
                        "--system-prompt",
                        sys_prompt,
                        "--model-dir",
                        str(model_dir),
                        "--hmac-key",
                        hmac_key.decode(),
                        "--strict-bolt-geometry",
                        "--json",
                    ]
                )
            self.assertEqual(rc, 0)
            parsed_out = json.loads(out.getvalue())
            self.assertEqual(parsed_out["format"], "mkkv_v2")

            # Wrong HMAC key fails closed with non-zero exit code.
            err = io.StringIO()
            with redirect_stderr(err):
                rc_bad = cli_main([str(page_path), "--hmac-key", "wrong"])
            self.assertNotEqual(rc_bad, 0)

    def test_repo_conformance_suite_when_present(self):
        repo_root = Path(__file__).resolve().parents[2]
        conf_dir = repo_root / "conformance"
        if not (conf_dir / "vectors.json").is_file():
            self.skipTest("conformance/vectors.json not yet generated")
        report = run_conformance_suite(conf_dir)
        failures = [f"{r.name}: {r.detail}" for r in report.results if not r.passed]
        self.assertTrue(report.passed, f"Conformance failures: {failures}")
        self.assertGreater(len(report.results), 0)

        out = io.StringIO()
        with redirect_stdout(out):
            rc = cli_main(["--conformance", str(conf_dir), "--json"])
        self.assertEqual(rc, 0)
        summary = json.loads(out.getvalue())
        self.assertTrue(summary["passed"])


if __name__ == "__main__":
    unittest.main()
