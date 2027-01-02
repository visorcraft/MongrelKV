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
    MongrelKVPage,
    MongrelKVSecurityError,
    MongrelKVValidationError,
    Qwen4GdnState,
    Qwen4Header,
    Qwen4IndexerState,
    Qwen4KvType,
    Qwen4LayerRow,
    Qwen4LayerState,
    Qwen4StatePage,
    bf16_bytes_to_f32,
    canonical_manifest_signing_bytes,
    compute_base_vo_fingerprint,
    compute_combined_page_checksum,
    compute_crc32,
    compute_mongrelkv_cache_key,
    compute_prefix_cache_isolation_salt,
    compute_sha256_hex,
    compute_system_prompt_sha256,
    dequantize_mkkv_tensor,
    dequantize_recurrent_state,
    encode_chsp,
    encode_hybrid_kv_tensor,
    encode_mhsp,
    encode_mkkv_v1,
    encode_mkkv_v2,
    escape_standard_cache_salt,
    extract_chat_system_prompt,
    f32_to_bf16_bytes,
    resolve_local_model_base_fingerprint,
    load_mongrelkv_page,
    parse_chsp,
    parse_mhsp,
    parse_mkkv,
    parse_mongrelkv_page,
    parse_strict_json_object,
    quantize_mkkv_tensor,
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
    tok_prefix_sha = hashlib.sha256(
        np.ascontiguousarray(tok_hist, dtype="<u4").tobytes()
    ).digest()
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
        prefix_token_sha256=tok_prefix_sha,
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
        for q in (
            HybridRecurrentQuant.FP32,
            HybridRecurrentQuant.INT8_G32,
            HybridRecurrentQuant.BF16,
        ):
            blob = encode_mhsp(mhsp, q)
            parsed = parse_mhsp(blob)
            self.assertEqual(parsed.recurrent_quant, q)
            self.assertEqual(parsed.layers[1].gdn.state.dtype, np.float32)
            self.assertEqual(encode_mhsp(parsed, q), blob, q.label)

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

        # Helper building a full canonical MemoryPageManifest (all 25 required fields).
        def _canonical_manifest(**overrides):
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
                "shape": [4, 2, 2],
                "dtype": "bf16",
                "quantization": "bf16",
                "position_contract": "rope_origin_0",
                "payload_reference": "doc.mkkv",
                "checksum": "",
            }
            m.update(overrides)
            return m

        # P1-2: manifest.content_hash without .raw sidecar MUST fail closed even without checksum.
        raw_sha = compute_sha256_hex(b"evidence")
        with self.assertRaises(MongrelKVIntegrityError):
            verify_page_security(
                bf16_blob,
                bf16_page,
                manifest=_canonical_manifest(content_hash=raw_sha),
                raw_sidecar_bytes=None,
            )
        verify_page_security(
            bf16_blob,
            bf16_page,
            manifest=_canonical_manifest(content_hash=raw_sha),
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
                        manifest=_canonical_manifest(base_fingerprint=bad_obj),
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
                bf16_blob,
                bf16_page,
                manifest=_canonical_manifest(base_fingerprint=good_obj),
            )

        # P2: BF16 pages accept both "none" and "bf16" manifest quantization; int4 rejects "none".
        verify_page_security(
            bf16_blob,
            bf16_page,
            manifest=_canonical_manifest(quantization="none", dtype="bf16"),
        )
        verify_page_security(
            bf16_blob,
            bf16_page,
            manifest=_canonical_manifest(quantization="bf16", dtype="bf16"),
        )
        with self.assertRaises(MongrelKVSecurityError):
            verify_page_security(
                int4_blob,
                int4_page,
                manifest=_canonical_manifest(quantization="none", dtype="int4"),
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
                "memory_id": 1,
                "revision_id": 1,
                "parent_id": None,
                "lineage_id": 1,
                "principal_scope": [1, 1],
                "policy_generation": 1,
                "transaction_generation": 1,
                "valid_from_ts": 0,
                "valid_to_ts": 0,
                "content_hash": compute_sha256_hex(raw_text),
                "source_byte_ranges": [],
                "tokenizer_fingerprint": "",
                "token_ids": [],
                "byte_token_map": [],
                "embedder_fingerprint": "",
                "representation_kind": "mongrel_kv",
                "model_fingerprint": "",
                "adapter_fingerprint": None,
                "layer_set": [5, 11, 17, 23],
                "quantization": "mixed_v2",
                "dtype": "mixed_v2",
                "shape": [4, 2, 2],
                "position_contract": "rope_origin_0",
                "payload_reference": "doc.mkkv",
                "checksum": compute_combined_page_checksum(raw_text, blob),
                "system_prompt_sha256": sys_sha,
                "base_fingerprint": {
                    "schema": BASE_FINGERPRINT_SCHEMA_V2,
                    "vo_basis_sha256": base_fp,
                    "is_oscar_rv_folded": False,
                },
                "enable_thinking": False,
            }
            manifest["manifest_hmac_hex"] = sign_manifest_hmac(manifest, hmac_key)
            man_path.write_text(json.dumps(manifest), encoding="utf-8")

            loaded = load_mongrelkv_page(
                page_path, hmac_key=hmac_key, strict_bolt_geometry=True
            )
            verify_effective_system_prompt(loaded, sys_prompt)
            verify_local_model_base_fingerprint(loaded, model_dir)
            # Supplying a bogus expected_base_fingerprint MUST NOT disable local model verification!
            with self.assertRaises(MongrelKVSecurityError):
                verify_local_model_base_fingerprint(
                    loaded, model_dir, expected_base_fingerprint="f" * 64
                )
            # CLI digest-only --system-prompt-sha256 (without --system-prompt) + --hmac-key-file!
            key_file = root / "hmac.key"
            key_file.write_bytes(hmac_key + b"\n")
            out_dig = io.StringIO()
            with redirect_stdout(out_dig):
                rc_dig = cli_main(
                    [
                        str(page_path),
                        "--system-prompt-sha256",
                        sys_sha,
                        "--base-fingerprint",
                        base_fp,
                        "--model-dir",
                        str(model_dir),
                        "--hmac-key-file",
                        str(key_file),
                        "--strict-bolt-geometry",
                    ]
                )
            self.assertEqual(rc_dig, 0)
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

    def test_audit_p0_p1_regressions(self):
        # 1. Unsigned top-level vo_basis_sha256 / unknown manifest key rejected fail-closed.
        with self.assertRaises(MongrelKVSecurityError):
            sign_manifest_hmac({"vo_basis_sha256": "a" * 64}, b"secret")
        with self.assertRaises(MongrelKVSecurityError):
            parse_strict_json_object(b'{"memory_id":1,"memory_id":2}')

        # 2. Manifest-less hybrid page MUST fail under expected_base_fingerprint,
        #    while expected_model_fingerprint checks the envelope separately.
        mhsp = _build_rust_parity_mhsp()
        mhsp_blob = encode_mhsp(mhsp)
        mhsp_parsed = parse_mhsp(mhsp_blob)
        with self.assertRaises(MongrelKVSecurityError):
            verify_page_security(
                mhsp_blob,
                mhsp_parsed,
                manifest=None,
                expected_base_fingerprint=mhsp.envelope.model_fingerprint.hex(),
            )
        verify_page_security(
            mhsp_blob,
            mhsp_parsed,
            manifest=None,
            expected_model_fingerprint=mhsp.envelope.model_fingerprint.hex(),
            expected_tokenizer_fingerprint=mhsp.envelope.tokenizer_fingerprint.hex(),
            expected_adapter_fingerprint=mhsp.envelope.adapter_fingerprint.hex(),
            expected_prefix_token_sha256=mhsp.envelope.prefix_token_sha256.hex(),
            require_complete_hybrid_contract=True,
        )

        # 3. Generic odd BF16 head_dim=13 works; canonical MKKV Int8Group32 rejects bad blocks;
        #    invalid quantizer ints fail closed instead of silently falling back to INT4.
        odd_k = np.full((2, 1, 13), 0.25, dtype=np.float32)
        odd_blob = encode_mkkv_v1(
            scope="donor_23_only",
            quant=KvQuantKind.BF16,
            n_tokens=2,
            n_kv_heads=1,
            layers_kv={23: (odd_k, odd_k)},
        )
        self.assertEqual(parse_mkkv(odd_blob).layers[0].head_dim, 13)
        with self.assertRaises(MongrelKVValidationError):
            quantize_mkkv_tensor(np.zeros(32, dtype=np.float32), 99)  # type: ignore[arg-type]
        for bad_scale, bad_q in (
            (b"\x00\x80", b"\x00" * 32),  # negative-zero scale
            (b"\x00\xbc", b"\x01" + b"\x00" * 31),  # negative scale -1.0
            (b"\x00\x3c", b"\x80" + b"\x00" * 31),  # q == -128
            (b"\x00\x00", b"\x01" + b"\x00" * 31),  # zero scale with q != 0
        ):
            with self.assertRaises(MongrelKVValidationError):
                dequantize_mkkv_tensor(
                    bad_q, bad_scale, KvQuantKind.INT8_G32, (1, 1, 32)
                )

        # 4. Q8_0 direct FP32 division boundary & strict NumPy errstate on zero block.
        q8_arr = np.zeros((1, 1, 32), dtype=np.float32)
        q8_arr[0, 0, 0] = np.float32(173990.0 / 1024.0)
        q8_arr[0, 0, 1] = np.float32(2055.0 / 1024.0)
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            q8_enc = encode_hybrid_kv_tensor(q8_arr, 1)
            self.assertEqual(struct.unpack_from("<b", q8_enc, 3)[0], 2)
            self.assertEqual(
                encode_hybrid_kv_tensor(np.zeros((1, 1, 32), dtype=np.float32), 1),
                b"\x00" * 34,
            )

        # 5. MHSP rejects fractional tok_hist and orphan K/V buffer.
        bad_frac_mhsp = Qwen4StatePage(
            envelope=mhsp.envelope,
            header=mhsp.header,
            layers=mhsp.layers,
            ple_conv=mhsp.ple_conv,
            tok_hist=np.array([1.5] + list(range(2, 9)), dtype=np.float32),
            last_h_nextn=mhsp.last_h_nextn,
        )
        with self.assertRaises(MongrelKVValidationError):
            encode_mhsp(bad_frac_mhsp)
        orphan_layer = Qwen4LayerState(
            row=Qwen4LayerRow(
                layer_id=1,
                layer_type=1,
                presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                pool_stride=1,
                n_pool=8,
            ),
            k_bytes=b"\x00" * 16,
            v_bytes=None,
            gdn=mhsp.layers[1].gdn,
        )
        bad_orphan_mhsp = Qwen4StatePage(
            envelope=mhsp.envelope,
            header=mhsp.header,
            layers=(mhsp.layers[0], orphan_layer, mhsp.layers[2]),
            ple_conv=mhsp.ple_conv,
            tok_hist=mhsp.tok_hist,
            last_h_nextn=mhsp.last_h_nextn,
        )
        with self.assertRaises(MongrelKVValidationError):
            encode_mhsp(bad_orphan_mhsp)

        # 6. Prefix-cache isolation salt rejects NUL and matches escape rule.
        with self.assertRaises(MongrelKVSecurityError):
            compute_prefix_cache_isolation_salt("t\x001", ["a" * 64])
        self.assertEqual(
            escape_standard_cache_salt("mongrelkv:spoof"),
            "standard:mongrelkv:spoof",
        )

        # 7. RoPE guards (K-norm, ext_factor, >2^53-1 delta).
        k_small = np.ones((1, 1, 8), dtype=np.float32)
        with self.assertRaises(MongrelKVCompatibilityError):
            rebase_partial_rope_keys(
                k_small, delta_pos=4, rope_dim=4, has_k_norm_after_rope=True
            )
        with self.assertRaises(MongrelKVCompatibilityError):
            rebase_partial_rope_keys(k_small, delta_pos=4, rope_dim=4, ext_factor=0.25)
        with self.assertRaises(MongrelKVValidationError):
            rebase_partial_rope_keys(k_small, delta_pos=(1 << 53), rope_dim=4)

        # 8. Conformance runner MUST NOT report false positive on missing negative fixture!
        with tempfile.TemporaryDirectory() as td:
            croot = Path(td)
            (croot / "vectors.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "negative": [
                            {
                                "id": "missing_file",
                                "format": "MKKV",
                                "path": "negative/does_not_exist.mkkv",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            rep = run_conformance_suite(croot)
            self.assertFalse(rep.passed)
            self.assertEqual(rep.n_failed, 1)

        # 9. compute_base_vo_fingerprint fails CLOSED on escaping shards, malformed JSON/headers,
        #    and symlinked .safetensors (never swallowing into None!).
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_dir = root / "empty"
            empty_dir.mkdir()
            self.assertIsNone(compute_base_vo_fingerprint(empty_dir))

            # Build one valid minimal safetensors file outside model dirs.
            outside_st = root / "external_model.safetensors"
            hdr_bytes = json.dumps(
                {
                    "model.layers.0.self_attn.v_proj.weight": {
                        "dtype": "F32",
                        "shape": [2],
                        "data_offsets": [0, 8],
                    }
                }
            ).encode("utf-8")
            outside_st.write_bytes(
                struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"\x00" * 8
            )

            # (a) Valid regular single-shard directory succeeds.
            good_dir = root / "good"
            good_dir.mkdir()
            (good_dir / "model.safetensors").write_bytes(outside_st.read_bytes())
            fp_ok = compute_base_vo_fingerprint(good_dir)
            self.assertIsNotNone(fp_ok)
            self.assertEqual(len(fp_ok), 64)

            # (b) Symlinked single-shard .safetensors fails closed with MongrelKVSecurityError!
            sym_dir = root / "sym"
            sym_dir.mkdir()
            (sym_dir / "model.safetensors").symlink_to(outside_st)
            with self.assertRaises(MongrelKVSecurityError):
                compute_base_vo_fingerprint(sym_dir)
            with self.assertRaises(MongrelKVSecurityError):
                resolve_local_model_base_fingerprint(sym_dir)

            # (c) Escaping shard path in model.safetensors.index.json fails closed!
            esc_dir = root / "esc"
            esc_dir.mkdir()
            (esc_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.layers.0.self_attn.v_proj.weight": "../external_model.safetensors"
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(MongrelKVSecurityError):
                compute_base_vo_fingerprint(esc_dir)

            # (d) Malformed model.safetensors.index.json fails closed!
            bad_idx_dir = root / "bad_idx"
            bad_idx_dir.mkdir()
            (bad_idx_dir / "model.safetensors.index.json").write_text(
                "{not-json", encoding="utf-8"
            )
            with self.assertRaises(MongrelKVSecurityError):
                compute_base_vo_fingerprint(bad_idx_dir)

            # (e) Truncated / corrupt .safetensors header fails closed!
            corrupt_dir = root / "corrupt_st"
            corrupt_dir.mkdir()
            (corrupt_dir / "model.safetensors").write_bytes(b"\xff\xff\xff\xff")
            with self.assertRaises(MongrelKVSecurityError):
                compute_base_vo_fingerprint(corrupt_dir)

            # (f) P1.4: Indexed multi-shard .safetensors > 1 GiB (sparse 1025 MiB) succeeds
            # while resolve_mongrelkv_page_path still rejects > 1 GiB page blobs!
            big_dir = root / "big_sharded"
            big_dir.mkdir()
            big_shard = big_dir / "model-00001-of-00001.safetensors"
            big_shard.write_bytes(outside_st.read_bytes())
            os.truncate(big_shard, 1025 * 1024 * 1024)
            (big_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.layers.0.self_attn.v_proj.weight": "model-00001-of-00001.safetensors"
                        }
                    }
                ),
                encoding="utf-8",
            )
            big_fp = compute_base_vo_fingerprint(big_dir)
            self.assertIsNotNone(big_fp)
            self.assertEqual(len(big_fp), 64)
            with self.assertRaises(MongrelKVValidationError):
                resolve_mongrelkv_page_path("model-00001-of-00001.safetensors", big_dir)

    def test_p1_unsigned_schema_serving_contract_and_local_provenance(self):
        blob = encode_mkkv_v1(
            scope="fa_5_11_17_23",
            quant=KvQuantKind.BF16,
            n_tokens=2,
            layers_kv=_build_rust_parity_mkkv_layers(),
            strict_bolt_geometry=True,
        )
        page = parse_mkkv(blob, strict_bolt_geometry=True)

        # P1.1: Unsigned manifest (hmac_key=None) MUST enforce full closed schema!
        base_m = {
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
            "shape": [4, 2, 2],
            "dtype": "bf16",
            "quantization": "bf16",
            "position_contract": "rope_origin_0",
            "payload_reference": "doc.mkkv",
            "checksum": "",
        }
        for bad_m in (
            {},
            {**base_m, "memory_id": "1"},
            {**base_m, "memory_id": (1 << 63)},
            {**base_m, "chunk_spans": [{"id": "1", "start": 0, "end": 1, "extra": 9}]},
        ):
            with self.assertRaises(MongrelKVSecurityError):
                verify_page_security(blob, page, manifest=bad_m)

        # P1.2: HybridEnvelope.verify_serving_contract rejects None args fail-closed!
        mhsp = _build_rust_parity_mhsp()
        with self.assertRaises(MongrelKVSecurityError):
            mhsp.envelope.verify_serving_contract(
                expected_model=None,  # type: ignore[arg-type]
                expected_tokenizer=None,  # type: ignore[arg-type]
                expected_adapter=None,  # type: ignore[arg-type]
                expected_prefix_token_sha256=None,  # type: ignore[arg-type]
            )

        # P1.3: verify_local_model_base_fingerprint rejects manifest-less pages & fold mismatch!
        vo_hex = hashlib.sha256(b"local-folded-vo").hexdigest()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mdir = root / "model"
            mdir.mkdir()
            (mdir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {
                        "schema": BASE_FINGERPRINT_SCHEMA_V2,
                        "vo_basis_sha256": vo_hex,
                        "is_oscar_rv_folded": True,
                    }
                ),
                encoding="utf-8",
            )
            p_nom = root / "nom.mkkv"
            p_nom.write_bytes(blob)
            loaded_nom = load_mongrelkv_page(p_nom, strict_bolt_geometry=True)
            with self.assertRaises(MongrelKVSecurityError):
                verify_local_model_base_fingerprint(loaded_nom, mdir)

            p_badfold = root / "badfold.mkkv"
            p_badfold.write_bytes(blob)
            (root / "badfold.manifest.json").write_text(
                json.dumps(
                    {
                        **base_m,
                        "base_fingerprint": {
                            "schema": BASE_FINGERPRINT_SCHEMA_V2,
                            "vo_basis_sha256": vo_hex,
                            "is_oscar_rv_folded": False,
                        },
                    }
                ),
                encoding="utf-8",
            )
            loaded_bf = load_mongrelkv_page(p_badfold, strict_bolt_geometry=True)
            with self.assertRaises(MongrelKVSecurityError):
                verify_local_model_base_fingerprint(loaded_bf, mdir)

            p_ok = root / "ok.mkkv"
            p_ok.write_bytes(blob)
            (root / "ok.manifest.json").write_text(
                json.dumps(
                    {
                        **base_m,
                        "base_fingerprint": {
                            "schema": BASE_FINGERPRINT_SCHEMA_V2,
                            "vo_basis_sha256": vo_hex,
                            "is_oscar_rv_folded": True,
                        },
                    }
                ),
                encoding="utf-8",
            )
            loaded_ok = load_mongrelkv_page(p_ok, strict_bolt_geometry=True)
            self.assertEqual(
                verify_local_model_base_fingerprint(loaded_ok, mdir), vo_hex
            )

        # Cross-language parity: MHSP rejects PRESENCE_INDEXER with header idx_hd == 0.
        mhsp_ok = _build_rust_parity_mhsp()
        bad_hdr = Qwen4Header(
            hidden=mhsp_ok.header.hidden,
            n_layers=mhsp_ok.header.n_layers,
            n_qsa=mhsp_ok.header.n_qsa,
            n_gdn=mhsp_ok.header.n_gdn,
            n_kv_heads=mhsp_ok.header.n_kv_heads,
            head_dim=mhsp_ok.header.head_dim,
            idx_hd=0,
            idx_kpool=mhsp_ok.header.idx_kpool,
            ple_index=mhsp_ok.header.ple_index,
            hc=mhsp_ok.header.hc,
            gdn_nk=mhsp_ok.header.gdn_nk,
            gdn_nv=mhsp_ok.header.gdn_nv,
            gdn_dk=mhsp_ok.header.gdn_dk,
            gdn_dv=mhsp_ok.header.gdn_dv,
            gdn_dconv=mhsp_ok.header.gdn_dconv,
            ple_conv_k=mhsp_ok.header.ple_conv_k,
            ple_ngram=mhsp_ok.header.ple_ngram,
            vocab=mhsp_ok.header.vocab,
            kv_type=mhsp_ok.header.kv_type,
            has_mtp=mhsp_ok.header.has_mtp,
        )
        bad_layers = tuple(
            Qwen4LayerState(
                row=layer.row,
                k_bytes=layer.k_bytes,
                v_bytes=layer.v_bytes,
                indexer=(
                    Qwen4IndexerState(
                        ring=np.zeros((64, 0), dtype=np.float32),
                        pooled_keys=np.zeros((layer.row.n_pool, 0), dtype=np.float32),
                    )
                    if layer.indexer is not None
                    else None
                ),
                gdn=layer.gdn,
            )
            for layer in mhsp_ok.layers
        )
        bad_mhsp = Qwen4StatePage(
            envelope=mhsp_ok.envelope,
            header=bad_hdr,
            layers=bad_layers,
            ple_conv=mhsp_ok.ple_conv,
            tok_hist=mhsp_ok.tok_hist,
            last_h_nextn=mhsp_ok.last_h_nextn,
        )
        with self.assertRaisesRegex(MongrelKVValidationError, "idx_hd == 0"):
            bad_mhsp.validate()
        ok_wire = encode_mhsp(mhsp_ok)
        kv_sec = sum(
            2 * mhsp_ok.header.kv_tensor_bytes(mhsp_ok.envelope.n_pos)
            for l in mhsp_ok.layers
            if (l.row.presence & MHSP_PRESENCE_KV)
        )
        idx_sec = sum(
            (64 + l.row.n_pool) * mhsp_ok.header.idx_hd * 4
            for l in mhsp_ok.layers
            if (l.row.presence & MHSP_PRESENCE_INDEXER)
        )
        idx_start = 228 + len(mhsp_ok.layers) * 16 + kv_sec
        bad_wire = bytearray(ok_wire[:idx_start] + ok_wire[idx_start + idx_sec :])
        bad_wire[12:16] = (len(bad_wire) - 228).to_bytes(4, "little")
        bad_wire[152 + 24 : 152 + 28] = (0).to_bytes(4, "little")
        with self.assertRaisesRegex(MongrelKVValidationError, "idx_hd == 0"):
            parse_mhsp(bytes(bad_wire))

    def test_lazy_decode_zero_copy_and_dedup_optimizations(self):
        # 1. Zero-copy parse_mkkv(..., decode_tensors=False) across BF16, INT8_G32, INT4_G32, and v2 mixed.
        layers_kv = _build_rust_parity_mkkv_layers()
        blobs = [
            (
                "v1_bf16",
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.BF16,
                    n_tokens=2,
                    layers_kv=layers_kv,
                    strict_bolt_geometry=True,
                ),
            ),
            (
                "v1_int8",
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.INT8_G32,
                    n_tokens=2,
                    layers_kv=layers_kv,
                    strict_bolt_geometry=True,
                ),
            ),
            (
                "v1_int4",
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=KvQuantKind.INT4_G32,
                    n_tokens=2,
                    layers_kv=layers_kv,
                    strict_bolt_geometry=True,
                ),
            ),
            (
                "v2_mixed",
                encode_mkkv_v2(
                    scope="fa_5_11_17_23",
                    n_tokens=2,
                    layers_kv=layers_kv,
                    layer_quants={
                        5: KvQuantKind.INT4_G32,
                        11: KvQuantKind.INT4_G32,
                        17: KvQuantKind.BF16,
                        23: KvQuantKind.INT8_G32,
                    },
                    strict_bolt_geometry=True,
                ),
            ),
        ]
        for label, blob in blobs:
            eager = parse_mkkv(blob, strict_bolt_geometry=True, decode_tensors=True)
            lazy = parse_mkkv(blob, strict_bolt_geometry=True, decode_tensors=False)
            self.assertTrue(eager.has_decoded_tensors, label)
            self.assertFalse(lazy.has_decoded_tensors, label)
            self.assertEqual(lazy.version, eager.version, label)
            self.assertEqual(lazy.scope, eager.scope, label)
            self.assertEqual(lazy.n_tokens, eager.n_tokens, label)
            self.assertEqual(lazy.n_kv_heads, eager.n_kv_heads, label)
            self.assertEqual(len(lazy.layers), len(eager.layers), label)
            for l_eager, l_lazy in zip(eager.layers, lazy.layers):
                self.assertIsNone(l_lazy.k)
                self.assertIsNone(l_lazy.v)
                self.assertIsInstance(l_lazy.k_data, memoryview)
                self.assertIsInstance(l_lazy.v_data, memoryview)
                k_dq, v_dq = l_lazy.dequantize(lazy.n_tokens, lazy.n_kv_heads)
                np.testing.assert_array_equal(k_dq, l_eager.k)
                np.testing.assert_array_equal(v_dq, l_eager.v)

            # parse_mongrelkv_page forwards decode_tensors=False.
            lazy_disp = parse_mongrelkv_page(
                blob, strict_bolt_geometry=True, decode_tensors=False
            )
            self.assertIsInstance(lazy_disp, MongrelKVPage)
            self.assertFalse(lazy_disp.has_decoded_tensors)

        # 2. decode_tensors=False remains 100% fail-closed on non-finite BF16 and bad INT8/INT4 blocks.
        bf16_bad = bytearray(blobs[0][1])
        # Inject BF16 qNaN (0x7FC0) into first K element after 20B header + 22B v1 descriptor.
        bf16_bad[20 + 22 : 20 + 24] = b"\xc0\x7f"
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(bf16_bad), strict_bolt_geometry=True, decode_tensors=False)

        int8_bad_q = bytearray(blobs[1][1])
        # Inject non-canonical -128 (0x80) into first INT8 K element.
        int8_bad_q[20 + 22] = 0x80
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(
                bytes(int8_bad_q), strict_bolt_geometry=True, decode_tensors=False
            )

        # Verify ALL repo negative MKKV conformance fixtures fail closed with decode_tensors=False.
        conf_dir = Path(__file__).resolve().parents[2] / "conformance"
        if (conf_dir / "vectors.json").is_file():
            vectors = json.loads((conf_dir / "vectors.json").read_text(encoding="utf-8"))
            for item in vectors.get("negative", []):
                if item.get("format") == "MKKV":
                    raw = (conf_dir / item["path"]).read_bytes()
                    with self.assertRaises(MongrelKVValidationError, msg=item["id"]):
                        parse_mkkv(raw, strict_bolt_geometry=True, decode_tensors=False)

        # 3. load_mongrelkv_page(..., decode_tensors=False) + deduplicated CRC32/SHA-256 verification.
        v2_blob = blobs[3][1]
        raw_bytes = b"evidence-for-dedup-hash"
        hmac_key = b"dedup-hmac-key"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_path = root / "doc.mkkv"
            r_path = root / "doc.raw"
            m_path = root / "doc.manifest.json"
            p_path.write_bytes(v2_blob)
            r_path.write_bytes(raw_bytes)
            manifest = {
                "memory_id": 1,
                "revision_id": 1,
                "parent_id": None,
                "lineage_id": 1,
                "principal_scope": [1, 1],
                "policy_generation": 1,
                "transaction_generation": 1,
                "valid_from_ts": 0,
                "valid_to_ts": 0,
                "content_hash": compute_sha256_hex(raw_bytes),
                "source_byte_ranges": [],
                "tokenizer_fingerprint": "",
                "token_ids": [],
                "byte_token_map": [],
                "embedder_fingerprint": "",
                "representation_kind": "mongrel_kv",
                "model_fingerprint": "",
                "adapter_fingerprint": None,
                "layer_set": [5, 11, 17, 23],
                "shape": [4, 2, 2],
                "dtype": "mixed_v2",
                "quantization": "mixed_v2",
                "position_contract": "rope_origin_0",
                "payload_reference": "doc.mkkv",
                "checksum": compute_combined_page_checksum(raw_bytes, v2_blob),
            }
            manifest["manifest_hmac_hex"] = sign_manifest_hmac(manifest, hmac_key)
            m_path.write_text(json.dumps(manifest), encoding="utf-8")

            loaded_lazy = load_mongrelkv_page(
                p_path,
                expected_crc32=compute_crc32(v2_blob),
                expected_sha256=compute_sha256_hex(v2_blob),
                hmac_key=hmac_key,
                strict_bolt_geometry=True,
                decode_tensors=False,
            )
            self.assertIsInstance(loaded_lazy.page, MongrelKVPage)
            self.assertFalse(loaded_lazy.page.has_decoded_tensors)
            self.assertEqual(loaded_lazy.crc32, compute_crc32(v2_blob))
            self.assertEqual(loaded_lazy.sha256, compute_sha256_hex(v2_blob))

            # Tampered CRC32, SHA-256, or raw sidecar still fails closed.
            with self.assertRaises(MongrelKVIntegrityError):
                load_mongrelkv_page(
                    p_path,
                    expected_crc32=compute_crc32(v2_blob) ^ 1,
                    hmac_key=hmac_key,
                    decode_tensors=False,
                )
            with self.assertRaises(MongrelKVIntegrityError):
                load_mongrelkv_page(
                    p_path,
                    expected_sha256="0" * 64,
                    hmac_key=hmac_key,
                    decode_tensors=False,
                )
            r_path.write_bytes(b"tampered-raw")
            with self.assertRaises(MongrelKVIntegrityError):
                load_mongrelkv_page(p_path, hmac_key=hmac_key, decode_tensors=False)

        # 4. bf16_bytes_to_f32 returns writable C-contiguous float32 array directly from memoryview.
        vals = np.array([-3.5, -0.0, 0.0, 1.25, 65504.0, 1e20], dtype=np.float32)
        bf16_raw = f32_to_bf16_bytes(vals)
        arr = bf16_bytes_to_f32(memoryview(bf16_raw), (2, 3))
        self.assertEqual(arr.dtype, np.float32)
        self.assertEqual(arr.shape, (2, 3))
        self.assertTrue(arr.flags.c_contiguous)
        self.assertTrue(arr.flags.writeable)
        arr[0, 0] = 42.0
        self.assertEqual(arr[0, 0], 42.0)
        with self.assertRaises(MongrelKVValidationError):
            bf16_bytes_to_f32(memoryview(b"\x80\x7f"), (1,))

    def test_mkkv_generic_global_scope8_gemma4_30l_60l_and_negatives(self):
        from mongrelkv import (
            MKKV_MAX_GENERIC_LAYERS,
            MKKV_V1_LAYER_DESC_BYTES,
            MKKV_V2_LAYER_DESC_BYTES,
            SCOPE_TO_WIRE_ID,
            WIRE_ID_TO_SCOPE,
            scope_has_local_layers,
        )

        self.assertEqual(SCOPE_TO_WIRE_ID["generic_global"], 8)
        self.assertEqual(WIRE_ID_TO_SCOPE[8], "generic_global")
        self.assertEqual(MKKV_MAX_GENERIC_LAYERS, 64)
        self.assertFalse(scope_has_local_layers("generic_global"))

        rng = np.random.default_rng(2026)

        # 1. Gemma 4 30L (gemma-4-26B-A4B): global [5,11,17,23,29], 2 KV heads, 512 dim
        lids30 = (5, 11, 17, 23, 29)
        kv30 = {
            lid: (
                rng.normal(0.0, 0.5, size=(2, 2, 512)).astype(np.float32),
                rng.normal(0.0, 0.5, size=(2, 2, 512)).astype(np.float32),
            )
            for lid in lids30
        }
        q30 = {
            5: KvQuantKind.INT4_G32,
            11: KvQuantKind.INT4_G32,
            17: KvQuantKind.INT4_G32,
            23: KvQuantKind.INT4_G32,
            29: KvQuantKind.INT8_G32,
        }
        blob30_v1 = encode_mkkv_v1(
            scope="generic_global",
            quant=KvQuantKind.BF16,
            n_tokens=2,
            layers_kv=kv30,
            n_kv_heads=2,
        )
        self.assertEqual(blob30_v1[6], 8)
        p30_v1 = parse_mkkv(blob30_v1)
        self.assertEqual(p30_v1.scope, "generic_global")
        self.assertEqual(p30_v1.layer_ids, lids30)
        self.assertFalse(p30_v1.has_local_layers)
        self.assertTrue(all(lv.is_global and lv.head_dim == 512 for lv in p30_v1.layers))

        blob30_v2 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=2,
            layers_kv=kv30,
            layer_quants=q30,
            n_kv_heads=2,
        )
        self.assertEqual(blob30_v2[6], 8)
        p30_v2 = parse_mkkv(blob30_v2)
        self.assertTrue(p30_v2.is_mixed_v2)
        self.assertEqual(p30_v2.scope, "generic_global")
        self.assertEqual(p30_v2.layer_ids, lids30)
        self.assertFalse(p30_v2.has_local_layers)
        self.assertEqual({lv.layer_id: lv.quant for lv in p30_v2.layers}, q30)

        # 2. Gemma 4 60L (gemma-4-31B): global [5,11,17,23,29,35,41,47,53,59], 4 KV heads, 512 dim
        lids60 = (5, 11, 17, 23, 29, 35, 41, 47, 53, 59)
        kv60 = {
            lid: (
                rng.normal(0.0, 0.4, size=(2, 4, 512)).astype(np.float32),
                rng.normal(0.0, 0.4, size=(2, 4, 512)).astype(np.float32),
            )
            for lid in lids60
        }
        q60 = {
            lid: (KvQuantKind.INT8_G32 if lid == 59 else KvQuantKind.INT4_G32)
            for lid in lids60
        }
        blob60_v2 = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=2,
            layers_kv=kv60,
            layer_quants=q60,
            n_kv_heads=4,
        )
        p60_v2 = parse_mkkv(blob60_v2)
        self.assertEqual(p60_v2.scope, "generic_global")
        self.assertEqual(p60_v2.layer_ids, lids60)
        self.assertEqual(p60_v2.n_kv_heads, 4)
        self.assertFalse(p60_v2.has_local_layers)

        # 3. Gemma 4 E2B ([4,9,14]) & pure-GQA (64 layers [0..63]) positive boundary
        kv_e2b = {
            lid: (
                np.zeros((1, 1, 64), dtype=np.float32),
                np.zeros((1, 1, 64), dtype=np.float32),
            )
            for lid in (4, 9, 14)
        }
        p_e2b = parse_mkkv(
            encode_mkkv_v1(
                scope="generic_global",
                quant=KvQuantKind.INT8_G32,
                n_tokens=1,
                layers_kv=kv_e2b,
                n_kv_heads=1,
            )
        )
        self.assertEqual(p_e2b.layer_ids, (4, 9, 14))
        self.assertFalse(p_e2b.has_local_layers)

        kv64 = {
            lid: (
                np.zeros((1, 1, 32), dtype=np.float32),
                np.zeros((1, 1, 32), dtype=np.float32),
            )
            for lid in range(64)
        }
        p64 = parse_mkkv(
            encode_mkkv_v1(
                scope="generic_global",
                quant=KvQuantKind.INT4_G32,
                n_tokens=1,
                layers_kv=kv64,
                n_kv_heads=1,
            )
        )
        self.assertEqual(len(p64.layers), 64)

        # 4. strict_bolt_geometry=True MUST reject scope_id=8 on encode and parse
        with self.assertRaises(MongrelKVValidationError):
            encode_mkkv_v1(
                scope="generic_global",
                quant=KvQuantKind.BF16,
                n_tokens=2,
                layers_kv=kv30,
                n_kv_heads=2,
                strict_bolt_geometry=True,
            )
        with self.assertRaises(MongrelKVValidationError):
            encode_mkkv_v2(
                scope="generic_global",
                n_tokens=2,
                layers_kv=kv30,
                layer_quants=q30,
                n_kv_heads=2,
                strict_bolt_geometry=True,
            )
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(blob30_v1, strict_bolt_geometry=True)
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(blob30_v2, strict_bolt_geometry=True)

        # 5. Negatives: n_layers=0, n_layers=65, unsorted layers, duplicate layers, v1 is_global=0, unknown scope 99/255
        with self.assertRaises(MongrelKVValidationError):
            encode_mkkv_v1(
                scope="generic_global",
                quant=KvQuantKind.BF16,
                n_tokens=1,
                layers_kv={},
                n_kv_heads=1,
            )
        kv65 = dict(kv64)
        kv65[64] = (
            np.zeros((1, 1, 32), dtype=np.float32),
            np.zeros((1, 1, 32), dtype=np.float32),
        )
        with self.assertRaises(MongrelKVValidationError):
            encode_mkkv_v1(
                scope="generic_global",
                quant=KvQuantKind.INT4_G32,
                n_tokens=1,
                layers_kv=kv65,
                n_kv_heads=1,
            )

        # Wire mutation negatives on v1 (is_global=0, is_global=2, duplicate, unsorted)
        mut_v1 = bytearray(blob30_v1)
        mut_v1[MKKV_HEADER_BYTES + 4] = 0
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(mut_v1))
        mut_v1[MKKV_HEADER_BYTES + 4] = 2
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(mut_v1))

        # Layer[1] offset in v1 BF16: header(20) + desc(22) + 2*(2*2*512*2) = 20 + 22 + 8192 = 8234
        l1_v1_off = MKKV_HEADER_BYTES + MKKV_V1_LAYER_DESC_BYTES + 2 * (2 * 2 * 512 * 2)
        mut_dup_v1 = bytearray(blob30_v1)
        struct.pack_into("<H", mut_dup_v1, l1_v1_off, 5)
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(mut_dup_v1))
        mut_unsorted_v1 = bytearray(blob30_v1)
        struct.pack_into("<H", mut_unsorted_v1, l1_v1_off, 3)
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(mut_unsorted_v1))

        # Wire mutation negatives on v2 (duplicate, unsorted, n_layers=0, n_layers=65, unknown scope 99/255)
        l1_v2_off = (
            MKKV_HEADER_BYTES
            + MKKV_V2_LAYER_DESC_BYTES
            + 2 * (2 * 2 * 512 // 2)
            + 2 * ((2 * 2 * 512 // 32) * 2)
        )
        mut_dup_v2 = bytearray(blob30_v2)
        struct.pack_into("<H", mut_dup_v2, l1_v2_off, 5)
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(mut_dup_v2))
        mut_unsorted_v2 = bytearray(blob30_v2)
        struct.pack_into("<H", mut_unsorted_v2, l1_v2_off, 2)
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(mut_unsorted_v2))

        for bad_n in (0, 65):
            mut_n = bytearray(blob30_v2)
            struct.pack_into("<H", mut_n, 16, bad_n)
            with self.assertRaises(MongrelKVValidationError):
                parse_mkkv(bytes(mut_n))

        for bad_scope in (99, 255):
            mut_s = bytearray(blob30_v2)
            mut_s[6] = bad_scope
            with self.assertRaises(MongrelKVValidationError):
                parse_mkkv(bytes(mut_s))

    def test_wave1_zero_dequant_metadata_raw_states_digests_and_f5_helpers(self):
        from unittest import mock

        from mongrelkv import (
            estimate_parsed_page_expanded_bytes,
            match_tok_hist_prefix_le32,
            pack_tok_hist_le32,
            parse_mongrelkv_page_metadata,
            validate_recurrent_state_bytes,
            verify_blob_digests,
        )
        import mongrelkv.security as sec_mod

        # 1. MHSP & CHSP: decode_tensors=False, decode_recurrent_states=False, parse_mongrelkv_page_metadata
        mhsp = _build_rust_parity_mhsp(n_pos=8)
        chsp = _build_rust_parity_chsp(n_pos=8)
        for q in (
            HybridRecurrentQuant.FP32,
            HybridRecurrentQuant.INT8_G32,
            HybridRecurrentQuant.BF16,
        ):
            m_blob = encode_mhsp(mhsp, q)
            m_full = parse_mhsp(m_blob, decode_tensors=True, decode_recurrent_states=True)
            m_raw = parse_mhsp(m_blob, decode_tensors=True, decode_recurrent_states=False)
            m_meta = parse_mhsp(m_blob, decode_tensors=False)
            m_meta_fast = parse_mongrelkv_page_metadata(m_blob)
            m_meta_checked = parse_mongrelkv_page_metadata(m_blob, validate_numeric=True)

            self.assertTrue(m_full.tensors_decoded)
            self.assertTrue(m_full.has_decoded_recurrent_states)
            self.assertTrue(m_raw.tensors_decoded)
            self.assertFalse(m_raw.has_decoded_recurrent_states)
            self.assertFalse(m_meta.tensors_decoded)
            self.assertFalse(m_meta_fast.tensors_decoded)
            self.assertFalse(m_meta_checked.tensors_decoded)

            # Metadata parity across all parse modes.
            for mp in (m_raw, m_meta, m_meta_fast, m_meta_checked):
                self.assertEqual(mp.envelope, m_full.envelope)
                self.assertEqual(mp.header, m_full.header)
                self.assertEqual([l.row for l in mp.layers], [l.row for l in m_full.layers])
                np.testing.assert_array_equal(mp.tok_hist, m_full.tok_hist)

            # Zero-alloc metadata pages retain only tok_hist (4 B/tok).
            self.assertEqual(estimate_parsed_page_expanded_bytes(m_meta), 8 * 4)
            self.assertEqual(estimate_parsed_page_expanded_bytes(m_meta_fast), 8 * 4)
            self.assertGreater(
                estimate_parsed_page_expanded_bytes(m_full),
                estimate_parsed_page_expanded_bytes(m_raw),
            )
            self.assertGreater(
                estimate_parsed_page_expanded_bytes(m_raw),
                estimate_parsed_page_expanded_bytes(m_meta),
            )

            # raw_state_bytes parity with full FP32 decode + roundtrip re-encode.
            gdn_raw = m_raw.layers[1].gdn
            self.assertIsNotNone(gdn_raw)
            self.assertIsNone(gdn_raw.state)
            self.assertIsInstance(gdn_raw.raw_state_bytes, memoryview)
            validate_recurrent_state_bytes(
                gdn_raw.raw_state_bytes, m_full.header.gdn_state_elements(), q
            )
            restored = dequantize_recurrent_state(
                gdn_raw.raw_state_bytes, m_full.header.gdn_state_elements(), q
            ).reshape(m_full.layers[1].gdn.state.shape)
            np.testing.assert_array_equal(restored, m_full.layers[1].gdn.state)
            self.assertEqual(encode_mhsp(m_raw, q), m_blob)
            with self.assertRaises(MongrelKVValidationError):
                encode_mhsp(m_meta, q)

            # CHSP parity across full / raw_state_bytes / decode_tensors=False / metadata helper.
            c_blob = encode_chsp(chsp, q)
            c_full = parse_chsp(c_blob, decode_tensors=True, decode_recurrent_states=True)
            c_raw = parse_chsp(c_blob, decode_tensors=True, decode_recurrent_states=False)
            c_meta = parse_chsp(c_blob, decode_tensors=False)
            c_meta_fast = parse_mongrelkv_page_metadata(c_blob)

            self.assertTrue(c_full.has_decoded_recurrent_states)
            self.assertFalse(c_raw.has_decoded_recurrent_states)
            self.assertFalse(c_meta.tensors_decoded)
            self.assertEqual(c_meta.envelope, c_full.envelope)
            self.assertEqual(c_meta.header, c_full.header)
            self.assertEqual(c_meta_fast.header, c_full.header)
            self.assertEqual(estimate_parsed_page_expanded_bytes(c_meta), 0)
            self.assertEqual(estimate_parsed_page_expanded_bytes(c_meta_fast), 0)
            self.assertGreater(
                estimate_parsed_page_expanded_bytes(c_full),
                estimate_parsed_page_expanded_bytes(c_raw),
            )
            for ml_full, ml_raw in zip(c_full.mamba_layers, c_raw.mamba_layers):
                self.assertIsNone(ml_raw.ssm_state)
                self.assertIsInstance(ml_raw.raw_state_bytes, memoryview)
                dec = dequantize_recurrent_state(
                    ml_raw.raw_state_bytes, c_full.header.ssm_elements(), q
                ).reshape(ml_full.ssm_state.shape)
                np.testing.assert_array_equal(dec, ml_full.ssm_state)
            self.assertEqual(encode_chsp(c_raw, q), c_blob)
            with self.assertRaises(MongrelKVValidationError):
                encode_chsp(c_meta, q)

        # 2. MKKV validate_numeric=False + validate_numeric() + parse_mongrelkv_page_metadata.
        mkkv_blob = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=2,
            layers_kv=_build_rust_parity_mkkv_layers(),
            layer_quants={
                5: KvQuantKind.INT4_G32,
                11: KvQuantKind.INT4_G32,
                17: KvQuantKind.BF16,
                23: KvQuantKind.INT8_G32,
            },
            strict_bolt_geometry=True,
        )
        mkkv_eager = parse_mkkv(mkkv_blob, strict_bolt_geometry=True, decode_tensors=True)
        mkkv_meta = parse_mongrelkv_page_metadata(mkkv_blob, strict_bolt_geometry=True)
        self.assertEqual(mkkv_meta.layer_ids, (5, 11, 17, 23))
        self.assertFalse(mkkv_meta.has_decoded_tensors)
        self.assertEqual(estimate_parsed_page_expanded_bytes(mkkv_meta), 0)
        self.assertEqual(
            estimate_parsed_page_expanded_bytes(mkkv_eager),
            4 * 2 * 2 * 512 * 2 * 4,
        )
        mkkv_meta.validate_numeric()

        # Corrupt INT8 -128 in MKKV: validate_numeric=False defers numeric check, validate_numeric() catches it!
        i8_blob = bytearray(
            encode_mkkv_v1(
                scope="fa_5_11_17_23",
                quant=KvQuantKind.INT8_G32,
                n_tokens=2,
                layers_kv=_build_rust_parity_mkkv_layers(),
                strict_bolt_geometry=True,
            )
        )
        i8_blob[MKKV_HEADER_BYTES + 22] = 0x80
        i8_unchecked = parse_mkkv(
            bytes(i8_blob), decode_tensors=False, validate_numeric=False
        )
        with self.assertRaises(MongrelKVValidationError):
            i8_unchecked.validate_numeric()
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(i8_blob), decode_tensors=False, validate_numeric=True)
        # Framing corruption STILL fails even with validate_numeric=False!
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(i8_blob) + b"\x00", decode_tensors=False, validate_numeric=False)

        # 3. Full negative conformance parity: ALL negative fixtures fail closed under decode_tensors=False!
        conf_dir = Path(__file__).resolve().parents[2] / "conformance"
        if (conf_dir / "vectors.json").is_file():
            vectors = json.loads((conf_dir / "vectors.json").read_text(encoding="utf-8"))
            for item in vectors.get("negative", []):
                raw = (conf_dir / item["path"]).read_bytes()
                with self.assertRaises(MongrelKVValidationError, msg=f"meta:{item['id']}"):
                    parse_mongrelkv_page(raw, decode_tensors=False, validate_numeric=True)
                if item.get("format") in ("MHSP", "CHSP"):
                    with self.assertRaises(
                        MongrelKVValidationError, msg=f"raw_rec:{item['id']}"
                    ):
                        parse_mongrelkv_page(
                            raw,
                            decode_tensors=True,
                            decode_recurrent_states=False,
                            validate_numeric=True,
                        )
            for item in vectors.get("positive", []):
                raw = (conf_dir / item["path"]).read_bytes()
                p_meta = parse_mongrelkv_page(raw, decode_tensors=False, validate_numeric=True)
                p_fast = parse_mongrelkv_page_metadata(raw)
                self.assertEqual(p_meta.magic, p_fast.magic, item["id"])

        # 4. validate_recurrent_state_bytes covers FP32, BF16, INT8_G32 + tail groups & all adversarial cases.
        tail_vals = np.array(
            [((i - 18) * 0.25) for i in range(37)], dtype=np.float32
        )
        for q in (
            HybridRecurrentQuant.FP32,
            HybridRecurrentQuant.INT8_G32,
            HybridRecurrentQuant.BF16,
        ):
            enc = quantize_recurrent_state(tail_vals, q)
            validate_recurrent_state_bytes(enc, 37, q)
            with self.assertRaises(MongrelKVValidationError):
                validate_recurrent_state_bytes(enc[:-1], 37, q)
        with self.assertRaises(MongrelKVValidationError):
            validate_recurrent_state_bytes(struct.pack("<I", 0x7FC00000), 1, HybridRecurrentQuant.FP32)
        with self.assertRaises(MongrelKVValidationError):
            validate_recurrent_state_bytes(struct.pack("<H", 0x7F80), 1, HybridRecurrentQuant.BF16)
        for bad_i8 in (
            bytes([0x00, 0x80, 0x00, 0x00]),  # -0.0 scale
            bytes([0x01, 0x80, 0x01, 0x00]),  # negative scale
            bytes([0x00, 0x7C, 0x01, 0x00]),  # +Inf scale
            bytes([0x00, 0x7E, 0x01, 0x00]),  # NaN scale
            bytes([0x00, 0x00, 0x01, 0x00]),  # zero scale + nonzero q
            bytes([0x00, 0x3C, 0x80, 0x00]),  # q == -128
        ):
            with self.assertRaises(MongrelKVValidationError):
                validate_recurrent_state_bytes(bad_i8, 2, HybridRecurrentQuant.INT8_G32)
            # Also inside a full 32-elem group!
            full_bad = bytearray(34)
            full_bad[:4] = bad_i8
            with self.assertRaises(MongrelKVValidationError):
                validate_recurrent_state_bytes(bytes(full_bad), 32, HybridRecurrentQuant.INT8_G32)

        # 5. Single-pass digest reuse: verify_blob_digests + precomputed_sha256 / precomputed_crc32.
        sha = compute_sha256_hex(mkkv_blob)
        crc = compute_crc32(mkkv_blob)
        self.assertEqual(
            verify_blob_digests(mkkv_blob, expected_sha256=sha, expected_crc32=crc),
            (sha, crc),
        )
        with (
            mock.patch.object(sec_mod, "compute_sha256_hex", side_effect=AssertionError("rehashed sha256")),
            mock.patch.object(sec_mod, "compute_crc32", side_effect=AssertionError("rehashed crc32")),
        ):
            self.assertEqual(
                verify_blob_digests(
                    mkkv_blob,
                    expected_sha256=sha,
                    expected_crc32=f"{crc:08x}",
                    precomputed_sha256=sha,
                    precomputed_crc32=crc,
                ),
                (sha, crc),
            )
            self.assertEqual(
                verify_crc32(mkkv_blob, crc, precomputed_crc32=crc),
                crc,
            )
            self.assertEqual(
                verify_page_security(
                    mkkv_blob,
                    mkkv_meta,
                    expected_sha256=sha,
                    expected_crc32=crc,
                    precomputed_sha256=sha,
                    precomputed_crc32=crc,
                ),
                (sha, crc),
            )
        with self.assertRaises(MongrelKVIntegrityError):
            verify_blob_digests(
                mkkv_blob,
                expected_sha256="0" * 64,
                precomputed_sha256=sha,
                precomputed_crc32=crc,
            )
        with self.assertRaises(MongrelKVIntegrityError):
            verify_blob_digests(
                mkkv_blob,
                expected_crc32=crc ^ 1,
                precomputed_sha256=sha,
                precomputed_crc32=crc,
            )
        with self.assertRaises(MongrelKVSecurityError):
            verify_blob_digests(mkkv_blob, precomputed_sha256="not-hex")
        with self.assertRaises(MongrelKVIntegrityError):
            verify_blob_digests(mkkv_blob, precomputed_crc32=True)

        # 6. F5: pack_tok_hist_le32 & match_tok_hist_prefix_le32 (exact 4B/tok & overflow-safe).
        packed = pack_tok_hist_le32([10, 20, 30, 0, 2147483647])
        self.assertEqual(len(packed), 20)
        self.assertEqual(pack_tok_hist_le32(np.array([10, 20, 30, 0, 2147483647], dtype=np.int32)), packed)
        self.assertEqual(pack_tok_hist_le32([]), b"")
        self.assertTrue(match_tok_hist_prefix_le32(packed, [10, 20, 30, 0, 2147483647]))
        self.assertTrue(match_tok_hist_prefix_le32(packed, [10, 20, 30, 0, 2147483647, 999]))
        self.assertTrue(match_tok_hist_prefix_le32(packed, np.array([10, 20, 30, 0, 2147483647, 7], dtype=np.int64)))
        self.assertTrue(match_tok_hist_prefix_le32(b"", [1, 2]))
        self.assertFalse(match_tok_hist_prefix_le32(packed, [10, 20, 30]))
        self.assertFalse(match_tok_hist_prefix_le32(packed, [10, 20, 31, 0, 2147483647]))
        # Overflow & type-confusion fail-closed cases (must return False, never crash).
        self.assertFalse(match_tok_hist_prefix_le32(packed, [1 << 100, 20, 30, 0, 2147483647]))
        self.assertFalse(match_tok_hist_prefix_le32(pack_tok_hist_le32([1]), [True]))
        self.assertFalse(match_tok_hist_prefix_le32(pack_tok_hist_le32([1]), ["1"]))
        self.assertFalse(match_tok_hist_prefix_le32(pack_tok_hist_le32([1]), np.array([True])))
        self.assertFalse(match_tok_hist_prefix_le32(pack_tok_hist_le32([1]), np.array([1 << 63], dtype=np.uint64)))
        with self.assertRaises(MongrelKVValidationError):
            match_tok_hist_prefix_le32(b"\x01\x02\x03", [1])
        for bad_tok in ([-1], [0x80000000], [True], [1.5], "123", np.array([[1, 2]], dtype=np.int32)):
            with self.assertRaises(MongrelKVValidationError):
                pack_tok_hist_le32(bad_tok)  # type: ignore[arg-type]

    def test_generic_mla_scope9_roundtrip_security_and_negatives(self):
        from mongrelkv import (
            SCOPE_TO_WIRE_ID,
            WIRE_ID_TO_SCOPE,
            estimate_parsed_page_expanded_bytes,
            is_mla_scope,
            parse_mongrelkv_page_metadata,
            scope_has_local_layers,
        )

        self.assertEqual(SCOPE_TO_WIRE_ID["generic_mla"], 9)
        self.assertEqual(WIRE_ID_TO_SCOPE[9], "generic_mla")
        self.assertTrue(is_mla_scope("generic_mla"))
        self.assertFalse(is_mla_scope("generic_global"))
        self.assertFalse(scope_has_local_layers("generic_mla"))

        # DeepSeek-V2-Lite geometry: 27 layers, 1 compressed KV head, head_dim=576 (K-only 1-plane)
        n_tokens, n_kv_heads, head_dim = 2, 1, 576
        layers_k = {}
        for lid in range(27):
            idx = np.arange(n_tokens * n_kv_heads * head_dim, dtype=np.int64)
            arr = ((((idx * 7 + lid * 11) % 23) - 11).astype(np.float32)) * np.float32(0.0625)
            layers_k[lid] = (arr.reshape(n_tokens, n_kv_heads, head_dim), None)

        # 1. v2 canonical INT8_G32, BF16, and historical INT4_G32
        for q, tol in (
            (KvQuantKind.INT8_G32, 0.02),
            (KvQuantKind.BF16, 0.02),
            (KvQuantKind.INT4_G32, 0.25),
        ):
            blob = encode_mkkv_v2(
                scope="generic_mla",
                n_tokens=n_tokens,
                layers_kv=layers_k,
                layer_quants={lid: q for lid in range(27)},
                n_kv_heads=n_kv_heads,
            )
            self.assertEqual(blob[6], 9)
            with self.assertRaises(MongrelKVValidationError):
                parse_mkkv(blob, strict_bolt_geometry=True)
            parsed = parse_mkkv(blob, decode_tensors=True)
            self.assertTrue(parsed.is_mla)
            self.assertEqual(parsed.scope, "generic_mla")
            self.assertEqual(parsed.n_kv_heads, 1)
            self.assertEqual(parsed.layer_ids, tuple(range(27)))
            self.assertTrue(parsed.has_decoded_tensors)
            # 1-plane expanded byte accounting: 27 * 2 * 1 * 576 * 4
            self.assertEqual(
                estimate_parsed_page_expanded_bytes(parsed),
                27 * n_tokens * n_kv_heads * head_dim * 4,
            )
            for lv in parsed.layers:
                self.assertIsNotNone(lv.k)
                self.assertIsNone(lv.v)
                dk, dv = lv.dequantize(n_tokens, n_kv_heads)
                self.assertIsNone(dv)
                self.assertLess(
                    float(np.max(np.abs(dk - layers_k[lv.layer_id][0]))), tol
                )

            meta = parse_mongrelkv_page_metadata(blob, validate_numeric=True)
            self.assertTrue(meta.is_mla)
            self.assertFalse(meta.has_decoded_tensors)
            self.assertEqual(estimate_parsed_page_expanded_bytes(meta), 0)
            self.assertEqual(len(meta.layers[0].v_data), 0)
            self.assertEqual(len(meta.layers[0].v_scales_f16), 0)
            dk_lazy, dv_lazy = meta.layers[0].dequantize(n_tokens, n_kv_heads)
            self.assertIsNone(dv_lazy)
            np.testing.assert_array_equal(dk_lazy, parsed.layers[0].k)
            meta.validate_numeric()

            # Security policy check: production allow_mla_int4=False rejects INT4_G32, allows INT8/BF16!
            if q == KvQuantKind.INT4_G32:
                verify_page_security(blob, parsed, allow_mla_int4=True)
                with self.assertRaises(MongrelKVSecurityError):
                    verify_page_security(blob, parsed, allow_mla_int4=False)
            else:
                verify_page_security(blob, parsed, allow_mla_int4=False)

        # 2. v1 INT8_G32 roundtrip + exact 1-plane wire length + non-zero v_bytes rejection
        blob_v1 = encode_mkkv_v1(
            scope="generic_mla",
            quant=KvQuantKind.INT8_G32,
            n_tokens=n_tokens,
            layers_kv=layers_k,
            n_kv_heads=n_kv_heads,
        )
        n_el = n_tokens * n_kv_heads * head_dim
        self.assertEqual(len(blob_v1), MKKV_HEADER_BYTES + 27 * (22 + n_el + (n_el // 32) * 2))
        p_v1 = parse_mkkv(blob_v1, decode_tensors=True)
        self.assertTrue(p_v1.is_mla)
        self.assertIsNone(p_v1.layers[0].v)

        bad_vlen = bytearray(blob_v1)
        struct.pack_into("<I", bad_vlen, MKKV_HEADER_BYTES + 10, 4)
        with self.assertRaises(MongrelKVValidationError):
            parse_mkkv(bytes(bad_vlen))

        # 3. Encode negatives: non-None V tensor on generic_mla fails closed; strict_bolt_geometry fails closed
        bad_layers = dict(layers_k)
        bad_layers[0] = (layers_k[0][0], layers_k[0][0])
        with self.assertRaises(MongrelKVValidationError):
            encode_mkkv_v2(
                scope="generic_mla",
                n_tokens=n_tokens,
                layers_kv=bad_layers,
                layer_quants={lid: KvQuantKind.INT8_G32 for lid in range(27)},
                n_kv_heads=n_kv_heads,
            )
        with self.assertRaises(MongrelKVValidationError):
            encode_mkkv_v1(
                scope="generic_mla",
                quant=KvQuantKind.INT8_G32,
                n_tokens=n_tokens,
                layers_kv=layers_k,
                n_kv_heads=n_kv_heads,
                strict_bolt_geometry=True,
            )

    def test_mkkv_byte_caps_gemma4_31b_and_configurable_overrides(self):
        from unittest.mock import patch

        from mongrelkv import (
            MAX_DECODED_BYTES,
            MAX_MONGREL_KV_BLOB_BYTES,
            MKKV_MAGIC,
            MKKV_QUANT_MIXED_V2,
            MKKV_VERSION_V2,
            SCOPE_TO_WIRE_ID,
            resolve_max_blob_bytes,
            resolve_max_decoded_bytes,
        )
        from mongrelkv.mkkv import MKKV_HEADER_FMT, MKKV_V2_LAYER_DESC_FMT

        self.assertEqual(MAX_MONGREL_KV_BLOB_BYTES, 1 * 1024 * 1024 * 1024)
        self.assertEqual(MAX_DECODED_BYTES, 4 * 1024 * 1024 * 1024)
        self.assertEqual(resolve_max_blob_bytes(), 1 * 1024 * 1024 * 1024)
        self.assertEqual(resolve_max_decoded_bytes(), 4 * 1024 * 1024 * 1024)

        # Gemma-4-31B 4,004-token page (~95.8 MiB wire, 656,015,360 B FP32 decoded)
        lids = (5, 11, 17, 23, 29, 35, 41, 47, 53, 59)
        n_tokens, n_kv_heads, hd = 4004, 4, 512
        n_el = n_tokens * n_kv_heads * hd
        scales_len = (n_el // 32) * 2
        scales_one = b"\x00\x3c" * (scales_len // 2)
        q4_zeros = bytes(n_el // 2)
        q8_zeros = bytes(n_el)
        buf = bytearray()
        buf.extend(
            struct.pack(
                MKKV_HEADER_FMT,
                MKKV_MAGIC,
                MKKV_VERSION_V2,
                SCOPE_TO_WIRE_ID["generic_global"],
                MKKV_QUANT_MIXED_V2,
                0,
                n_kv_heads,
                n_tokens,
                len(lids),
                0,
            )
        )
        for lid in lids:
            is_last = lid == lids[-1]
            lq = KvQuantKind.INT8_G32 if is_last else KvQuantKind.INT4_G32
            d_bytes = q8_zeros if is_last else q4_zeros
            buf.extend(
                struct.pack(
                    MKKV_V2_LAYER_DESC_FMT,
                    lid,
                    hd,
                    lq.as_v2_u8(),
                    lq.group_size,
                    0,
                    0,
                    len(d_bytes),
                    len(d_bytes),
                    scales_len,
                    scales_len,
                )
            )
            buf.extend(d_bytes)
            buf.extend(d_bytes)
            buf.extend(scales_one)
            buf.extend(scales_one)
        blob = bytes(buf)

        parsed = parse_mkkv(blob, decode_tensors=False, validate_numeric=True)
        self.assertEqual(parsed.n_tokens, 4004)
        import re

        expected_4k_fp32 = 10 * 4004 * 4 * 512 * 2 * 4
        with self.assertRaises(MongrelKVValidationError) as ctx_dec:
            parse_mkkv(blob, decode_tensors=False, max_decoded_bytes=256 * 1024 * 1024)
        msg_dec = str(ctx_dec.exception)
        self.assertNotIn("328007680", msg_dec)
        m_dec = re.search(
            r"set MONGRELKV_MAX_DECODED_BYTES to at least (\d+) or pass max_decoded_bytes=(\d+)",
            msg_dec,
        )
        self.assertIsNotNone(m_dec, msg_dec)
        assert m_dec is not None
        self.assertEqual(int(m_dec.group(1)), expected_4k_fp32)
        self.assertEqual(int(m_dec.group(2)), expected_4k_fp32)
        with patch.dict(
            os.environ, {"MONGRELKV_MAX_DECODED_BYTES": m_dec.group(1)}
        ):
            retried = parse_mkkv(blob, decode_tensors=False, validate_numeric=False)
            self.assertEqual(retried.n_tokens, 4004)
        with patch.dict(
            os.environ, {"MONGRELKV_MAX_DECODED_BYTES": str(256 * 1024 * 1024)}
        ):
            with self.assertRaises(MongrelKVValidationError):
                parse_mkkv(blob, decode_tensors=False)
        with self.assertRaises(MongrelKVValidationError) as ctx_blob:
            parse_mkkv(blob, decode_tensors=False, max_blob_bytes=len(blob) - 1)
        m_blob = re.search(
            r"set MONGRELKV_MAX_BLOB_BYTES to at least (\d+) or pass max_blob_bytes=(\d+)",
            str(ctx_blob.exception),
        )
        self.assertIsNotNone(m_blob, str(ctx_blob.exception))
        assert m_blob is not None
        self.assertEqual(int(m_blob.group(1)), len(blob))
        self.assertEqual(int(m_blob.group(2)), len(blob))
        with patch.dict(os.environ, {"MONGRELKV_MAX_BLOB_BYTES": m_blob.group(1)}):
            self.assertEqual(
                parse_mkkv(blob, decode_tensors=False, validate_numeric=False).n_tokens,
                4004,
            )
        for bad in ("", "0", "-1", "+1024", " 1024 ", "100MB", "abc", str((1 << 40) + 1)):
            with patch.dict(os.environ, {"MONGRELKV_MAX_BLOB_BYTES": bad}):
                with self.assertRaises(MongrelKVValidationError):
                    resolve_max_blob_bytes()
            with patch.dict(os.environ, {"MONGRELKV_MAX_DECODED_BYTES": bad}):
                with self.assertRaises(MongrelKVValidationError):
                    resolve_max_decoded_bytes()

    def test_mhsp_chsp_join_buffers_parity_and_mutable_view_safety(self):
        from dataclasses import replace
        import hashlib
        from unittest.mock import patch
        import mongrelkv.chsp as chsp_mod
        import mongrelkv.mhsp as mhsp_mod

        # Independent golden SHA-256 baseline for CHSP FP32 fixture (verified by
        # test_chsp_rust_golden_parity) plus full 3x3 cross-quant lazy matrix.
        mhsp_seed = _build_rust_parity_mhsp()
        chsp_seed = _build_rust_parity_chsp()

        # 1. Offset-sliced memoryview(bytes), bytearray, writable memoryview(bytearray),
        #    read-only memoryview over mutable bytearray, post-encode mutation isolation,
        #    and all 9 (src_quant -> dst_quant) lazy re-encode conversions.
        for src_q in HybridRecurrentQuant:
            ref_m_src = encode_mhsp(mhsp_seed, src_q)
            ref_c_src = encode_chsp(chsp_seed, src_q)
            lazy_m = parse_mhsp(ref_m_src, decode_recurrent_states=False)
            lazy_c = parse_chsp(ref_c_src, decode_recurrent_states=False)

            backed_mutables = []
            mut_layers = []
            for layer in lazy_m.layers:
                k = None
                v = None
                if layer.k_bytes is not None:
                    k_buf = bytearray(layer.k_bytes)
                    backed_mutables.append(k_buf)
                    k = k_buf
                if layer.v_bytes is not None:
                    v_buf = bytearray(layer.v_bytes)
                    backed_mutables.append(v_buf)
                    # Read-only view over mutable storage (must still snapshot!)
                    v = memoryview(v_buf).toreadonly()
                gdn = layer.gdn
                if gdn is not None and gdn.raw_state_bytes is not None:
                    # Actual non-zero offset slice inside padded immutable `bytes`
                    raw_b = bytes(gdn.raw_state_bytes)
                    padded = b"\xaa\xbb\xcc" + raw_b + b"\xdd\xee"
                    raw_mv = memoryview(padded)[3 : 3 + len(raw_b)]
                    gdn = replace(gdn, raw_state_bytes=raw_mv)
                mut_layers.append(replace(layer, k_bytes=k, v_bytes=v, gdn=gdn))
            mut_m = replace(lazy_m, layers=tuple(mut_layers))

            mut_mamba = []
            for ml in lazy_c.mamba_layers:
                if ml.raw_state_bytes is not None:
                    raw_b = bytes(ml.raw_state_bytes)
                    padded = b"\x11\x22" + raw_b + b"\x33"
                    mv = memoryview(padded)[2 : 2 + len(raw_b)]
                    mut_mamba.append(replace(ml, raw_state_bytes=mv))
                else:
                    mut_mamba.append(ml)
            mut_attn = []
            for al in lazy_c.attn_layers:
                kb = bytearray(al.k_bytes)
                vb = bytearray(al.v_bytes)
                backed_mutables.extend([kb, vb])
                mut_attn.append(
                    replace(al, k_bytes=kb, v_bytes=memoryview(vb).toreadonly())
                )
            mut_c = replace(
                lazy_c, mamba_layers=tuple(mut_mamba), attn_layers=tuple(mut_attn)
            )

            encoded_outputs = []
            for dst_q in HybridRecurrentQuant:
                exp_m = encode_mhsp(mhsp_seed, dst_q) if dst_q == src_q else encode_mhsp(
                    parse_mhsp(ref_m_src, decode_recurrent_states=True), dst_q
                )
                got_m = encode_mhsp(mut_m, dst_q)
                self.assertEqual(got_m, exp_m)
                encoded_outputs.append((got_m, hashlib.sha256(got_m).hexdigest()))

                exp_c = encode_chsp(chsp_seed, dst_q) if dst_q == src_q else encode_chsp(
                    parse_chsp(ref_c_src, decode_recurrent_states=True), dst_q
                )
                got_c = encode_chsp(mut_c, dst_q)
                self.assertEqual(got_c, exp_c)
                encoded_outputs.append((got_c, hashlib.sha256(got_c).hexdigest()))

            # Post-encode mutation of caller-owned bytearrays must NOT alter returned bytes!
            for buf in backed_mutables:
                for i in range(len(buf)):
                    buf[i] ^= 0xFF
            for blob_bytes, before_sha in encoded_outputs:
                self.assertEqual(hashlib.sha256(blob_bytes).hexdigest(), before_sha)

        # 2. P1 regression: `bytes` subclass overriding `__len__` must NEVER bypass
        #    payload-length validation or page-size cap!
        class HalfLenBytes(bytes):
            def __len__(self) -> int:
                return super().__len__() // 2

        base_c = parse_chsp(encode_chsp(chsp_seed, HybridRecurrentQuant.FP32))
        orig_k = bytes(base_c.attn_layers[0].k_bytes)
        bad_double_k = HalfLenBytes(orig_k + orig_k)
        bad_c_double = replace(
            base_c,
            attn_layers=(
                replace(base_c.attn_layers[0], k_bytes=bad_double_k),
                *base_c.attn_layers[1:],
            ),
        )
        with self.assertRaises(MongrelKVValidationError):
            encode_chsp(bad_c_double, HybridRecurrentQuant.FP32)

        # Same-byte-length `bytes` subclass lying about `__len__` also preserves exact cap
        class LyingLenBytes(bytes):
            def __len__(self) -> int:
                return 1

        lying_k = LyingLenBytes(orig_k)
        lying_c = replace(
            base_c,
            attn_layers=(
                replace(base_c.attn_layers[0], k_bytes=lying_k),
                *base_c.attn_layers[1:],
            ),
        )
        expected_c_fp32 = encode_chsp(chsp_seed, HybridRecurrentQuant.FP32)
        self.assertEqual(encode_chsp(lying_c, HybridRecurrentQuant.FP32), expected_c_fp32)
        with patch.object(chsp_mod, "MAX_HYBRID_PAGE_BYTES", len(expected_c_fp32) - 1):
            with self.assertRaises(MongrelKVValidationError):
                encode_chsp(lying_c, HybridRecurrentQuant.FP32)

        # 3. P2-1 regression: `bytearray` subclass overriding `__bytes__` must emit the
        #    exact underlying C buffer bytes (matching NumPy validation), never `__bytes__`!
        class CustomBytesBytearray(bytearray):
            def __bytes__(self) -> bytes:
                return b"X" * len(self)

        custom_c = replace(
            base_c,
            attn_layers=(
                replace(base_c.attn_layers[0], k_bytes=CustomBytesBytearray(orig_k)),
                *base_c.attn_layers[1:],
            ),
        )
        self.assertEqual(
            encode_chsp(custom_c, HybridRecurrentQuant.FP32), expected_c_fp32
        )

        base_m = parse_mhsp(encode_mhsp(mhsp_seed, HybridRecurrentQuant.FP32))
        expected_m_fp32 = encode_mhsp(mhsp_seed, HybridRecurrentQuant.FP32)
        m_layers = list(base_m.layers)
        for idx, layer in enumerate(m_layers):
            if layer.k_bytes is not None:
                m_layers[idx] = replace(
                    layer, k_bytes=CustomBytesBytearray(bytes(layer.k_bytes))
                )
                break
        custom_m = replace(base_m, layers=tuple(m_layers))
        self.assertEqual(
            encode_mhsp(custom_m, HybridRecurrentQuant.FP32), expected_m_fp32
        )
        with patch.object(mhsp_mod, "MAX_HYBRID_PAGE_BYTES", len(expected_m_fp32) - 1):
            with self.assertRaises(MongrelKVValidationError):
                encode_mhsp(custom_m, HybridRecurrentQuant.FP32)

        # Also check FP32 lazy re-encode & BF16->FP32 conversion accept correctly-sized
        # `bytes` subclasses overriding `__len__` (via validate_raw_wire_buffer).
        lazy_c_fp32 = parse_chsp(expected_c_fp32, decode_recurrent_states=False)
        lying_c_fp32 = replace(
            lazy_c_fp32,
            mamba_layers=tuple(
                replace(ml, raw_state_bytes=LyingLenBytes(bytes(ml.raw_state_bytes)))
                for ml in lazy_c_fp32.mamba_layers
            ),
        )
        self.assertEqual(
            encode_chsp(lying_c_fp32, HybridRecurrentQuant.FP32), expected_c_fp32
        )
        expected_c_bf16 = encode_chsp(chsp_seed, HybridRecurrentQuant.BF16)
        lazy_c_bf16 = parse_chsp(expected_c_bf16, decode_recurrent_states=False)
        lying_c_bf16 = replace(
            lazy_c_bf16,
            mamba_layers=tuple(
                replace(ml, raw_state_bytes=LyingLenBytes(bytes(ml.raw_state_bytes)))
                for ml in lazy_c_bf16.mamba_layers
            ),
        )
        expected_bf16_to_fp32 = encode_chsp(
            parse_chsp(expected_c_bf16, decode_recurrent_states=True),
            HybridRecurrentQuant.FP32,
        )
        self.assertEqual(
            encode_chsp(lying_c_bf16, HybridRecurrentQuant.FP32), expected_bf16_to_fp32
        )

        # 4. P2-2 regression: wider-itemsize (`cast("H")`), 2D (`cast("B", (N, 2))`),
        #    strided (`[::2]`), and released memoryviews must fail closed with
        #    MongrelKVValidationError (never raw ValueError)!
        n_k = len(orig_k)
        released_mv = memoryview(bytes(n_k))
        released_mv.release()
        bad_views = [
            memoryview(bytes(n_k * 2)).cast("H"),
            memoryview(bytes(n_k * 2)).cast("B", (n_k, 2)),
            memoryview(bytes(n_k * 2))[::2],
            released_mv,
        ]
        for bad_mv in bad_views:
            bad_c = replace(
                base_c,
                attn_layers=(
                    replace(base_c.attn_layers[0], k_bytes=bad_mv),
                    *base_c.attn_layers[1:],
                ),
            )
            with self.assertRaises(MongrelKVValidationError):
                encode_chsp(bad_c, HybridRecurrentQuant.FP32)

        # Also check MHSP rejects exact-sized wider-itemsize / 2D / strided / released K buffers
        kv_idx = next(i for i, layer in enumerate(base_m.layers) if layer.k_bytes is not None)
        n_mk = len(base_m.layers[kv_idx].k_bytes)
        released_mk = memoryview(bytes(n_mk))
        released_mk.release()
        bad_mhsp_views = [
            memoryview(bytes(n_mk * 2)).cast("H"),
            memoryview(bytes(n_mk * 2)).cast("B", (n_mk, 2)),
            memoryview(bytes(n_mk * 2))[::2],
            released_mk,
        ]
        for mv_m in bad_mhsp_views:
            ml_bad = list(base_m.layers)
            ml_bad[kv_idx] = replace(ml_bad[kv_idx], k_bytes=mv_m)
            with self.assertRaises(MongrelKVValidationError):
                encode_mhsp(replace(base_m, layers=tuple(ml_bad)), HybridRecurrentQuant.FP32)

    def test_mkkv_v2_hadamard_fwht_v_mla_parity_negatives_and_heavy_tail_snr(self):
        from mongrelkv import (
            MongrelKVLayer,
            block_fwht_512_f32_last_dim,
            dequantize_mkkv_layer_kv,
            expected_mkkv_layer_kv_lengths,
            fwht_f32_last_dim,
            parse_mongrelkv_page_metadata,
            quantize_mkkv_layer_kv,
        )

        # 1. Exact self-involutivity, orthogonality (Parseval), and bit-exact MLA RoPE tail
        rng = np.random.default_rng(202701)
        for d in (32, 64, 128, 256, 512):
            x = rng.normal(0.0, 1.0, size=(3, 2, d)).astype(np.float32)
            hx = fwht_f32_last_dim(x)
            hhx = fwht_f32_last_dim(hx)
            self.assertLess(float(np.max(np.abs(hhx - x))), 1e-5, f"d={d}")
            # Parseval L2-norm preservation
            norm_in = float(np.sum(x.astype(np.float64) ** 2))
            norm_out = float(np.sum(hx.astype(np.float64) ** 2))
            self.assertAlmostEqual(norm_in, norm_out, delta=norm_in * 1e-5)

        x576 = rng.normal(0.0, 1.0, size=(2, 1, 576)).astype(np.float32)
        x576[0, 0, 512] = np.float32(-0.0)
        h576 = block_fwht_512_f32_last_dim(x576)
        hh576 = block_fwht_512_f32_last_dim(h576)
        self.assertLess(float(np.max(np.abs(hh576 - x576))), 1e-5)
        # Decoupled 64d RoPE tail [512..576) MUST be bit-for-bit identical (including -0.0!)
        np.testing.assert_array_equal(
            h576[..., 512:].view(np.uint32), x576[..., 512:].view(np.uint32)
        )

        # 2. All 4 new v2 FWHT modes: encode -> decode (eager + lazy) + RoPE-safe unrotated K
        n_tok = 4
        layers_bolt = {
            lid: (
                rng.normal(0.0, 1.0, size=(n_tok, 2, 512)).astype(np.float32),
                rng.normal(0.0, 1.0, size=(n_tok, 2, 512)).astype(np.float32),
            )
            for lid in (5, 11, 17, 23)
        }
        # 2a. K=int8_g32 + V=int4_g32_fwht (asymmetric k_data_len != v_data_len!)
        blob_k8v4 = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=n_tok,
            layers_kv=layers_bolt,
            layer_quants={
                5: KvQuantKind.K_INT8_V_INT4_G32_FWHT,
                11: KvQuantKind.K_INT8_V_INT4_G32_FWHT,
                17: KvQuantKind.K_INT8_V_INT4_G32_FWHT,
                23: KvQuantKind.INT8_G32,
            },
            strict_bolt_geometry=True,
        )
        kd_l, vd_l, ks_l, vs_l = expected_mkkv_layer_kv_lengths(
            "fa_5_11_17_23", KvQuantKind.K_INT8_V_INT4_G32_FWHT, n_tok, 2, 512
        )
        self.assertEqual((kd_l, vd_l, ks_l, vs_l), (4096, 2048, 256, 256))
        p_k8v4 = parse_mkkv(blob_k8v4, strict_bolt_geometry=True, decode_tensors=True)
        m_k8v4 = parse_mongrelkv_page_metadata(
            blob_k8v4, strict_bolt_geometry=True, validate_numeric=True
        )
        m_k8v4.validate_numeric()
        # K plane bytes on layer 5 MUST be bit-identical to unrotated int8_g32 (RoPE-rebase-safe!)
        ref_k8_d, ref_k8_s = quantize_mkkv_tensor(layers_bolt[5][0], KvQuantKind.INT8_G32)
        self.assertEqual(bytes(m_k8v4.layers[0].k_data), ref_k8_d)
        self.assertEqual(bytes(m_k8v4.layers[0].k_scales_f16), ref_k8_s)
        dk_lazy, dv_lazy = m_k8v4.layers[0].dequantize(n_tok, 2)
        np.testing.assert_array_equal(dk_lazy, p_k8v4.layers[0].k)
        np.testing.assert_array_equal(dv_lazy, p_k8v4.layers[0].v)
        # Rebase K safely after decode
        k_reb = rebase_partial_rope_keys(
            p_k8v4.layers[0].k, delta_pos=32, rope_dim=128, rope_base=1_000_000.0
        )
        k_back = rebase_partial_rope_keys(
            k_reb, delta_pos=-32, rope_dim=128, rope_base=1_000_000.0
        )
        self.assertLess(float(np.max(np.abs(k_back - p_k8v4.layers[0].k))), 1e-5)

        # 2b. K=int4_g32 + V=int4_g32_fwht
        blob_k4v4 = encode_mkkv_v2(
            scope="fa_5_11_17_23",
            n_tokens=n_tok,
            layers_kv=layers_bolt,
            layer_quants={lid: KvQuantKind.K_INT4_V_INT4_G32_FWHT for lid in (5, 11, 17, 23)},
            strict_bolt_geometry=True,
        )
        m_k4v4 = parse_mongrelkv_page_metadata(
            blob_k4v4, strict_bolt_geometry=True, validate_numeric=True
        )
        ref_k4_d, ref_k4_s = quantize_mkkv_tensor(layers_bolt[5][0], KvQuantKind.INT4_G32)
        self.assertEqual(bytes(m_k4v4.layers[0].k_data), ref_k4_d)
        self.assertEqual(bytes(m_k4v4.layers[0].k_scales_f16), ref_k4_s)

        # 2c. MLA scope_id=9 (d=512 full FWHT & d=576 block H_512 (+) I_64) + security policy
        mla512 = {0: (rng.normal(0.0, 1.0, size=(n_tok, 1, 512)).astype(np.float32), None)}
        blob_m512 = encode_mkkv_v2(
            scope="generic_mla",
            n_tokens=n_tok,
            layers_kv=mla512,
            layer_quants={0: KvQuantKind.MLA_INT4_G32_FWHT},
            n_kv_heads=1,
        )
        p_m512 = parse_mkkv(blob_m512, decode_tensors=True)
        self.assertTrue(p_m512.is_mla)
        self.assertIsNone(p_m512.layers[0].v)
        # Policy: allow_mla_int4=False rejects FWHT unless allow_mla_int4_fwht=True,
        # and allow_mla_int4_fwht=False rejects FWHT even when allow_mla_int4=True!
        verify_page_security(blob_m512, p_m512, allow_mla_int4=True)
        with self.assertRaises(MongrelKVSecurityError):
            verify_page_security(blob_m512, p_m512, allow_mla_int4=False)
        with self.assertRaises(MongrelKVSecurityError):
            verify_page_security(
                blob_m512, p_m512, allow_mla_int4=True, allow_mla_int4_fwht=False
            )
        verify_page_security(
            blob_m512, p_m512, allow_mla_int4=False, allow_mla_int4_fwht=True
        )
        # Policy: allow_kv_int4_fwht=False rejects non-MLA V-FWHT (ids 4 & 5) fail-closed!
        verify_page_security(blob_k8v4, p_k8v4, allow_kv_int4_fwht=True)
        with self.assertRaises(MongrelKVSecurityError):
            verify_page_security(blob_k8v4, p_k8v4, allow_kv_int4_fwht=False)
        p_k4v4 = parse_mkkv(blob_k4v4, strict_bolt_geometry=True, decode_tensors=True)
        with self.assertRaises(MongrelKVSecurityError):
            verify_page_security(blob_k4v4, p_k4v4, allow_kv_int4_fwht=False)
        # Scope-explicit MongrelKVLayer.dequantize rejects wrong-scope & mismatched eager V!
        m_m512 = parse_mongrelkv_page_metadata(blob_m512, validate_numeric=True)
        with self.assertRaises(MongrelKVValidationError):
            m_m512.layers[0].dequantize(n_tok, 1, scope="generic_global")
        dk_m_sc, dv_m_sc = m_m512.layers[0].dequantize(n_tok, 1, scope="generic_mla")
        self.assertIsNone(dv_m_sc)
        np.testing.assert_array_equal(dk_m_sc, p_m512.layers[0].k)
        with self.assertRaises(MongrelKVValidationError):
            MongrelKVLayer(
                layer_id=0,
                head_dim=32,
                is_global=True,
                quant=KvQuantKind.INT8_G32,
                k=np.zeros((1, 1, 32), dtype=np.float32),
                v=np.zeros((1, 1, 32), dtype=np.float32),
            ).dequantize(1, 1, scope="generic_mla")
        with self.assertRaises(MongrelKVValidationError):
            MongrelKVLayer(
                layer_id=0,
                head_dim=32,
                is_global=True,
                quant=KvQuantKind.INT8_G32,
                k=np.zeros((1, 1, 32), dtype=np.float32),
                v=None,
            ).dequantize(1, 1, scope="generic_global")

        # Zero-token & zero-head rejection in quantize_mkkv_layer_kv for standard & FWHT quants!
        for empty_shape in ((0, 1, 32), (1, 0, 32)):
            z_arr = np.zeros(empty_shape, dtype=np.float32)
            for q_std in (KvQuantKind.BF16, KvQuantKind.INT8_G32, KvQuantKind.INT4_G32):
                with self.assertRaises(MongrelKVValidationError):
                    quantize_mkkv_layer_kv(z_arr, z_arr, q_std, scope="generic_global")
            for q_kv in (
                KvQuantKind.K_INT8_V_INT4_G32_FWHT,
                KvQuantKind.K_INT4_V_INT4_G32_FWHT,
            ):
                with self.assertRaises(MongrelKVValidationError):
                    quantize_mkkv_layer_kv(z_arr, z_arr, q_kv, scope="generic_global")
            with self.assertRaises(MongrelKVValidationError):
                quantize_mkkv_layer_kv(
                    z_arr, None, KvQuantKind.MLA_INT4_G32_FWHT, scope="generic_mla"
                )
        for empty_576 in ((0, 1, 576), (1, 0, 576)):
            with self.assertRaises(MongrelKVValidationError):
                quantize_mkkv_layer_kv(
                    np.zeros(empty_576, dtype=np.float32),
                    None,
                    KvQuantKind.MLA_INT4_G32_FWHT_B512,
                    scope="generic_mla",
                )

        # Canonical 1/sqrt(d) IEEE-754 binary64 bit parity across all 11 power-of-2 dims (32..=32768)
        for d, bits in (
            (32, 0x3FC6A09E667F3BCC),
            (64, 0x3FC0000000000000),
            (128, 0x3FB6A09E667F3BCC),
            (256, 0x3FB0000000000000),
            (512, 0x3FA6A09E667F3BCC),
            (1024, 0x3FA0000000000000),
            (2048, 0x3F96A09E667F3BCC),
            (4096, 0x3F90000000000000),
            (8192, 0x3F86A09E667F3BCC),
            (16384, 0x3F80000000000000),
            (32768, 0x3F76A09E667F3BCC),
        ):
            basis = np.zeros((1, d), dtype=np.float32)
            basis[0, 0] = 1.0
            got = fwht_f32_last_dim(basis)
            want = np.float32(struct.unpack("<d", struct.pack("<Q", bits))[0])
            self.assertEqual(got[0, 0].tobytes(), want.tobytes())
            self.assertEqual(got[0, -1].tobytes(), want.tobytes())

        mla576 = {0: (rng.normal(0.0, 1.0, size=(n_tok, 1, 576)).astype(np.float32), None)}
        blob_m576 = encode_mkkv_v2(
            scope="generic_mla",
            n_tokens=n_tok,
            layers_kv=mla576,
            layer_quants={0: KvQuantKind.MLA_INT4_G32_FWHT_B512},
            n_kv_heads=1,
        )
        p_m576 = parse_mkkv(blob_m576, decode_tensors=True)
        # Check [512..576) RoPE tail matches direct unrotated int4_g32 quantization bit-for-bit!
        ref_tail_d, ref_tail_s = quantize_mkkv_tensor(
            mla576[0][0][..., 512:], KvQuantKind.INT4_G32
        )
        ref_tail_dec = dequantize_mkkv_tensor(
            ref_tail_d, ref_tail_s, KvQuantKind.INT4_G32, (n_tok, 1, 64)
        )
        np.testing.assert_array_equal(p_m576.layers[0].k[..., 512:], ref_tail_dec)

        # 3. Fail-closed negatives: v1 rejection, non-pow2 head_dim, wrong scope, unknown ID, overflow
        for fwht_q in (
            KvQuantKind.K_INT8_V_INT4_G32_FWHT,
            KvQuantKind.K_INT4_V_INT4_G32_FWHT,
            KvQuantKind.MLA_INT4_G32_FWHT,
            KvQuantKind.MLA_INT4_G32_FWHT_B512,
        ):
            with self.assertRaises(MongrelKVValidationError):
                fwht_q.as_v1_u8()
            with self.assertRaises(MongrelKVValidationError):
                encode_mkkv_v1(
                    scope="fa_5_11_17_23",
                    quant=fwht_q,
                    n_tokens=n_tok,
                    layers_kv=layers_bolt,
                )
            with self.assertRaises(MongrelKVValidationError):
                quantize_mkkv_tensor(layers_bolt[5][0], fwht_q)
            with self.assertRaises(MongrelKVValidationError):
                dequantize_mkkv_tensor(b"\x00" * 16, b"\x00\x3c", fwht_q, (1, 1, 32))

        for bad_id in (0, 8, 9, 255):
            with self.assertRaises(MongrelKVValidationError):
                KvQuantKind.from_v2_u8(bad_id)
        for bad_hd in (16, 48, 96, 160, 192, 384, 576):
            with self.assertRaises(MongrelKVValidationError):
                expected_mkkv_layer_kv_lengths(
                    "generic_global", KvQuantKind.K_INT8_V_INT4_G32_FWHT, 2, 2, bad_hd
                )
            with self.assertRaises(MongrelKVValidationError):
                expected_mkkv_layer_kv_lengths(
                    "generic_mla", KvQuantKind.MLA_INT4_G32_FWHT, 2, 1, bad_hd
                )
        for bad_b512_hd in (32, 256, 512, 640):
            with self.assertRaises(MongrelKVValidationError):
                expected_mkkv_layer_kv_lengths(
                    "generic_mla", KvQuantKind.MLA_INT4_G32_FWHT_B512, 2, 1, bad_b512_hd
                )
        # Wrong scopes
        with self.assertRaises(MongrelKVValidationError):
            expected_mkkv_layer_kv_lengths(
                "generic_mla", KvQuantKind.K_INT8_V_INT4_G32_FWHT, 2, 1, 512
            )
        with self.assertRaises(MongrelKVValidationError):
            expected_mkkv_layer_kv_lengths(
                "fa_5_11_17_23", KvQuantKind.MLA_INT4_G32_FWHT, 2, 2, 512
            )
        with self.assertRaises(MongrelKVValidationError):
            expected_mkkv_layer_kv_lengths(
                "generic_global", KvQuantKind.MLA_INT4_G32_FWHT_B512, 2, 1, 576
            )
        # Non-finite & FP32 overflow rejection in FWHT
        bad_nan = np.zeros((1, 1, 64), dtype=np.float32)
        bad_nan[0, 0, 5] = np.nan
        with self.assertRaises(MongrelKVValidationError):
            fwht_f32_last_dim(bad_nan)
        bad_ovf = np.full((1, 1, 64), np.float32(3.0e38), dtype=np.float32)
        with self.assertRaises(MongrelKVValidationError):
            fwht_f32_last_dim(bad_ovf)

        # 4. Synthetic heavy-tail outlier MSE/SNR improvement benchmark (V d=512 & MLA d=512/576)
        def _heavy_tail(shape, spike=12.0):
            arr = rng.normal(0.0, 0.35, size=shape).astype(np.float32)
            # 1 heavy-tailed outlier channel per 32-dim group in [0..512), random per-row sign/amplitude
            signs = rng.choice([-1.0, 1.0], size=(*shape[:-1], 16)).astype(np.float32)
            amps = (spike * (0.6 + 0.8 * rng.random(size=(*shape[:-1], 16)))).astype(
                np.float32
            )
            for g in range(16):
                ch = g * 32 + ((g * 7 + 3) % 32)
                arr[..., ch] += signs[..., g] * amps[..., g]
            return arr

        # 4a. RoPE-free V (d=512, 16 tokens x 2 heads)
        v_ht = _heavy_tail((16, 2, 512))
        k_ht = rng.normal(0.0, 0.5, size=(16, 2, 512)).astype(np.float32)
        std_vd, std_vs = quantize_mkkv_tensor(v_ht, KvQuantKind.INT4_G32)
        v_std = dequantize_mkkv_tensor(std_vd, std_vs, KvQuantKind.INT4_G32, v_ht.shape)
        kd_f, vd_f, ks_f, vs_f = quantize_mkkv_layer_kv(
            k_ht, v_ht, KvQuantKind.K_INT8_V_INT4_G32_FWHT, scope="generic_global"
        )
        _, v_fwht = dequantize_mkkv_layer_kv(
            kd_f, vd_f, ks_f, vs_f, KvQuantKind.K_INT8_V_INT4_G32_FWHT, "generic_global", v_ht.shape
        )
        assert v_fwht is not None
        mse_v_std = float(np.mean((v_std - v_ht) ** 2))
        mse_v_fwht = float(np.mean((v_fwht - v_ht) ** 2))
        sig_v = float(np.mean(v_ht ** 2))
        snr_v_gain_db = 10.0 * np.log10(mse_v_std / mse_v_fwht)
        self.assertGreater(sig_v, 0.0)
        self.assertLess(mse_v_fwht, mse_v_std * 0.50, f"V MSE {mse_v_fwht} vs {mse_v_std}")
        self.assertGreater(snr_v_gain_db, 3.0, f"V SNR gain {snr_v_gain_db:.2f} dB")

        # 4b. MLA d=576 (512 heavy-tail c_KV + 64 RoPE k_pe)
        mla_ht = _heavy_tail((16, 1, 576))
        std_md, std_ms = quantize_mkkv_tensor(mla_ht, KvQuantKind.INT4_G32)
        m_std = dequantize_mkkv_tensor(std_md, std_ms, KvQuantKind.INT4_G32, mla_ht.shape)
        mkd, mvd, mks, mvs = quantize_mkkv_layer_kv(
            mla_ht, None, KvQuantKind.MLA_INT4_G32_FWHT_B512, scope="generic_mla"
        )
        m_fwht, m_v_none = dequantize_mkkv_layer_kv(
            mkd, mvd, mks, mvs, KvQuantKind.MLA_INT4_G32_FWHT_B512, "generic_mla", mla_ht.shape
        )
        self.assertIsNone(m_v_none)
        mse_m_std = float(np.mean((m_std - mla_ht) ** 2))
        mse_m_fwht = float(np.mean((m_fwht - mla_ht) ** 2))
        snr_m_gain_db = 10.0 * np.log10(mse_m_std / mse_m_fwht)
        self.assertLess(mse_m_fwht, mse_m_std * 0.50, f"MLA576 MSE {mse_m_fwht} vs {mse_m_std}")
        self.assertGreater(snr_m_gain_db, 3.0, f"MLA576 SNR gain {snr_m_gain_db:.2f} dB")

    def test_mhsp_v3_multimodal_roundtrip_modes_cli_and_negatives(self):
        from dataclasses import replace

        from mongrelkv import (
            HYBRID_STATE_PAGE_VERSION_V3,
            MAX_HYBRID_DECODED_BYTES,
            MAX_HYBRID_PAGE_BYTES,
            MHSP_MAX_IMAGES,
            MHSP_MM_FLAG_HAS_CANVAS_MROPE,
            MHSP_MM_FLAG_HAS_MEDIA,
            MHSP_V3_HEADER_BYTES,
            MhspMultimodalExt,
            MongrelKVSecurityError,
        )

        import sys

        self.assertEqual(MAX_HYBRID_PAGE_BYTES, 1 * 1024 * 1024 * 1024)
        expected_decoded = (
            4 * 1024 * 1024 * 1024
            if sys.maxsize > 0xFFFFFFFF
            else 1 * 1024 * 1024 * 1024
        )
        self.assertEqual(MAX_HYBRID_DECODED_BYTES, expected_decoded)

        base_v1 = _build_rust_parity_mhsp(n_pos=8)
        media_digest = hashlib.sha256(b"TRIPI-MM-MHSP-V3|python_fixture").digest()
        ext = MhspMultimodalExt(
            mrope_delta=-5,
            mrope_sec=(11, 11, 10),
            mm_flags=MHSP_MM_FLAG_HAS_MEDIA | MHSP_MM_FLAG_HAS_CANVAS_MROPE,
            next_image_idx=1,
            media_digest=media_digest,
        )
        v3_src = replace(base_v1, multimodal=ext)

        # Verify all 3 recurrent quant modes + all 3 parse_mhsp modes (full, lazy GPU, metadata-only)
        for quant, exp_flags in (
            (HybridRecurrentQuant.FP32, 0x0000),
            (HybridRecurrentQuant.INT8_G32, 0x0002),
            (HybridRecurrentQuant.BF16, 0x0004),
        ):
            wire = encode_mhsp(v3_src, quant)
            self.assertEqual(struct.unpack_from("<H", wire, 4)[0], HYBRID_STATE_PAGE_VERSION_V3)
            self.assertEqual(struct.unpack_from("<H", wire, 6)[0], exp_flags)
            self.assertEqual(struct.unpack_from("<I", wire, 8)[0], MHSP_V3_HEADER_BYTES)

            full = parse_mhsp(wire)
            self.assertEqual(full.envelope.version, HYBRID_STATE_PAGE_VERSION_V3)
            self.assertEqual(full.envelope.header_bytes, MHSP_V3_HEADER_BYTES)
            self.assertEqual(full.recurrent_quant, quant)
            self.assertEqual(full.multimodal, ext)
            assert full.multimodal is not None
            full.multimodal.verify_media_digest(media_digest)
            full.multimodal.verify_media_digest(media_digest.hex())
            with self.assertRaises(MongrelKVSecurityError):
                full.multimodal.verify_media_digest("00" * 32)
            # Bit-exact roundtrip re-encode
            self.assertEqual(encode_mhsp(full, quant), wire)

            lazy = parse_mhsp(wire, decode_recurrent_states=False)
            self.assertEqual(lazy.multimodal, ext)
            self.assertEqual(encode_mhsp(lazy, quant), wire)

            meta = parse_mhsp(wire, decode_tensors=False, validate_numeric=True)
            self.assertEqual(meta.multimodal, ext)
            self.assertFalse(meta.tensors_decoded)

            meta_fast = parse_mhsp(wire, decode_tensors=False, validate_numeric=False)
            self.assertEqual(meta_fast.multimodal, ext)

        # Verify all 4 valid mm_flags combinations and exact boundary values
        for candidate in (
            MhspMultimodalExt(),
            MhspMultimodalExt(
                mrope_delta=0,
                mrope_sec=(0, 0, 0),
                mm_flags=MHSP_MM_FLAG_HAS_MEDIA,
                next_image_idx=MHSP_MAX_IMAGES,
                media_digest=media_digest,
            ),
            MhspMultimodalExt(
                mrope_delta=-8,
                mrope_sec=(1, 1, 1),
                mm_flags=MHSP_MM_FLAG_HAS_CANVAS_MROPE,
                next_image_idx=0,
                media_digest=b"\x00" * 32,
            ),
            MhspMultimodalExt(
                mrope_delta=base_v1.envelope.tmax,
                mrope_sec=(11, 11, 10),
                mm_flags=MHSP_MM_FLAG_HAS_MEDIA | MHSP_MM_FLAG_HAS_CANVAS_MROPE,
                next_image_idx=2,
                media_digest=media_digest,
            ),
        ):
            blob = encode_mhsp(replace(base_v1, multimodal=candidate))
            self.assertEqual(parse_mhsp(blob).multimodal, candidate)

        # Reject bool masquerading as int and verify_media_digest when HAS_MEDIA is clear
        with self.assertRaises(MongrelKVValidationError):
            MhspMultimodalExt(mm_flags=True).validate(8, 64, 64)  # type: ignore[arg-type]
        with self.assertRaises(MongrelKVSecurityError):
            MhspMultimodalExt().verify_media_digest(media_digest)

        # CHSP v3 with enable_thinking=1 MUST fail closed with unsupported-version (not bad flags)
        chsp_v3_thinking = HybridEnvelope(
            magic=CHSP_MAGIC,
            version=HYBRID_STATE_PAGE_VERSION_V3,
            flags=HYBRID_FLAG_ENABLE_THINKING,
            header_bytes=MHSP_V3_HEADER_BYTES,
            payload_bytes=0,
            n_pos=1,
            tmax=64,
            model_fingerprint=b"\x11" * 32,
            tokenizer_fingerprint=b"\x22" * 32,
            adapter_fingerprint=b"\x00" * 32,
            prefix_token_sha256=b"\x33" * 32,
        )
        with self.assertRaisesRegex(
            MongrelKVValidationError, r"(?i)unsupported.*version"
        ):
            _ = chsp_v3_thinking.recurrent_quant

        # Verify CLI --json emits multimodal metadata for MHSP v3 conformance fixture
        v3_fixture = (
            Path(__file__).resolve().parents[2]
            / "conformance"
            / "positive"
            / "mhsp_v3_mm_int8_g32.mhsp"
        )
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main([str(v3_fixture), "--json"])
        self.assertEqual(rc, 0)
        summary = json.loads(buf.getvalue())
        self.assertEqual(summary["format"], "mhsp_v3")
        self.assertEqual(summary["header_bytes"], MHSP_V3_HEADER_BYTES)
        self.assertEqual(summary["mm_flags"], 3)
        self.assertEqual(summary["mrope_delta"], -2)
        self.assertEqual(summary["mrope_sec"], [11, 11, 10])
        self.assertEqual(summary["next_image_idx"], 2)
        self.assertEqual(len(summary["media_digest"]), 64)


if __name__ == "__main__":
    unittest.main()
