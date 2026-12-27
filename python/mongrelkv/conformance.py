# SPDX-License-Identifier: MIT OR Apache-2.0

"""Conformance runner for the official MongrelKV golden and adversarial test suite."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np

from .chsp import CascadeStatePage, encode_chsp
from .mhsp import Qwen4StatePage, encode_mhsp
from .mkkv import MongrelKVPage, encode_mkkv_v1, encode_mkkv_v2
from .rope import rebase_partial_rope_keys
from .security import (
    MAX_MONGREL_KV_BLOB_BYTES,
    MongrelKVError,
    _read_bounded_regular_file,
    compute_combined_page_checksum,
    compute_crc32,
    compute_sha256_hex,
    decode_hybrid_kv_tensor,
    parse_mongrelkv_page,
    resolve_mongrelkv_page_path,
    sign_manifest_hmac,
    verify_crc32,
    verify_manifest_hmac,
    verify_page_security,
)


@dataclass(frozen=True)
class ConformanceCaseResult:
    name: str
    category: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class ConformanceReport:
    conformance_dir: Path
    results: Tuple[ConformanceCaseResult, ...]

    @property
    def passed(self) -> bool:
        return bool(self.results) and all(r.passed for r in self.results)

    @property
    def n_passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def n_failed(self) -> int:
        return sum(1 for r in self.results if not r.passed)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conformance_dir": str(self.conformance_dir),
            "passed": self.passed,
            "n_passed": self.n_passed,
            "n_failed": self.n_failed,
            "results": [
                {
                    "name": r.name,
                    "category": r.category,
                    "passed": r.passed,
                    "detail": r.detail,
                }
                for r in self.results
            ],
        }


def _reencode_page(page: Any) -> bytes:
    if isinstance(page, MongrelKVPage):
        layers_kv = {lv.layer_id: (lv.k, lv.v) for lv in page.layers}
        if page.is_mixed_v2:
            layer_quants = {lv.layer_id: lv.quant for lv in page.layers}
            return encode_mkkv_v2(
                scope=page.scope,
                n_tokens=page.n_tokens,
                layers_kv=layers_kv,
                layer_quants=layer_quants,
                n_kv_heads=page.n_kv_heads,
            )
        return encode_mkkv_v1(
            scope=page.scope,
            quant=page.page_quant,
            n_tokens=page.n_tokens,
            layers_kv=layers_kv,
            n_kv_heads=page.n_kv_heads,
        )
    if isinstance(page, Qwen4StatePage):
        return encode_mhsp(page, page.recurrent_quant)
    if isinstance(page, CascadeStatePage):
        return encode_chsp(page, page.recurrent_quant)
    raise MongrelKVError(f"Unsupported page type {type(page).__name__}")


def _sha256_f32_arrays(arrays: List[np.ndarray]) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        h.update(np.ascontiguousarray(arr, dtype="<f4").tobytes())
    return h.hexdigest()


def _check_positive_vector(
    root: Path, entry: Mapping[str, Any]
) -> ConformanceCaseResult:
    name = str(entry.get("id") or entry.get("name") or entry.get("path") or "unnamed")
    rel_path = entry.get("path") or entry.get("file") or entry.get("fixture")
    if not isinstance(rel_path, str) or not rel_path.strip():
        return ConformanceCaseResult(name, "positive", False, "missing fixture path")
    try:
        resolved = resolve_mongrelkv_page_path(rel_path, root)
        raw = _read_bounded_regular_file(resolved, MAX_MONGREL_KV_BLOB_BYTES)
        exp_len = entry.get("byte_len", entry.get("size_bytes", entry.get("len")))
        if exp_len is not None and len(raw) != int(exp_len):
            return ConformanceCaseResult(
                name, "positive", False, f"size {len(raw)} != expected {exp_len}"
            )
        if entry.get("crc32") is not None:
            verify_crc32(raw, entry["crc32"])
        if entry.get("crc32_hex") is not None:
            verify_crc32(raw, entry["crc32_hex"])
        exp_sha = entry.get("sha256", entry.get("sha256_hex"))
        got_sha = compute_sha256_hex(raw)
        if exp_sha is not None and got_sha != str(exp_sha).strip().lower():
            return ConformanceCaseResult(
                name, "positive", False, f"sha256 {got_sha} != expected {exp_sha}"
            )

        strict_bolt = bool(entry.get("strict_bolt_geometry", False))
        page = parse_mongrelkv_page(raw, strict_bolt_geometry=strict_bolt)

        # Verify decoded FP32 tensor SHA-256 digests when specified in vectors.json.
        if isinstance(page, MongrelKVPage):
            if entry.get("scope") is not None and page.scope != entry["scope"]:
                return ConformanceCaseResult(
                    name, "positive", False, f"scope {page.scope} != {entry['scope']}"
                )
            if (
                entry.get("layer_ids") is not None
                and list(page.layer_ids) != entry["layer_ids"]
            ):
                return ConformanceCaseResult(
                    name,
                    "positive",
                    False,
                    f"layer_ids {list(page.layer_ids)} != {entry['layer_ids']}",
                )
            if entry.get("dequant_f32_first8") is not None:
                got_first8 = page.layers[0].k.reshape(-1)[:8].tolist()
                exp_first8 = [float(x) for x in entry["dequant_f32_first8"]]
                if got_first8 != exp_first8:
                    return ConformanceCaseResult(
                        name,
                        "positive",
                        False,
                        f"dequant_f32_first8 {got_first8} != {exp_first8}",
                    )
            if entry.get("dequant_f32_le_sha256") is not None:
                arrays: List[np.ndarray] = []
                for lv in page.layers:
                    arrays.append(lv.k)
                    arrays.append(lv.v)
                got_dq = _sha256_f32_arrays(arrays)
                if got_dq != str(entry["dequant_f32_le_sha256"]).lower():
                    return ConformanceCaseResult(
                        name,
                        "positive",
                        False,
                        f"dequant_f32_le_sha256 {got_dq} != {entry['dequant_f32_le_sha256']}",
                    )
        elif isinstance(page, Qwen4StatePage):
            if entry.get("decoded_kv_f32_le_sha256") is not None:
                kv_arrays: List[np.ndarray] = []
                shape = (
                    page.envelope.n_pos,
                    page.header.n_kv_heads,
                    page.header.head_dim,
                )
                for layer in page.layers:
                    if layer.k_bytes is not None and layer.v_bytes is not None:
                        kv_arrays.append(
                            decode_hybrid_kv_tensor(
                                layer.k_bytes, page.header.kv_type, shape
                            )
                        )
                        kv_arrays.append(
                            decode_hybrid_kv_tensor(
                                layer.v_bytes, page.header.kv_type, shape
                            )
                        )
                got_kv_sha = _sha256_f32_arrays(kv_arrays)
                if got_kv_sha != str(entry["decoded_kv_f32_le_sha256"]).lower():
                    return ConformanceCaseResult(
                        name,
                        "positive",
                        False,
                        f"decoded_kv_f32_le_sha256 {got_kv_sha} != {entry['decoded_kv_f32_le_sha256']}",
                    )
            if entry.get("decoded_state_f32_le_sha256") is not None:
                st_arrays = [
                    layer.gdn.state
                    for layer in page.layers
                    if layer.gdn is not None and layer.gdn.state is not None
                ]
                got_st_sha = _sha256_f32_arrays(st_arrays)
                if got_st_sha != str(entry["decoded_state_f32_le_sha256"]).lower():
                    return ConformanceCaseResult(
                        name,
                        "positive",
                        False,
                        f"decoded_state_f32_le_sha256 {got_st_sha} != {entry['decoded_state_f32_le_sha256']}",
                    )
            if entry.get("ple_conv_f32_le_sha256") is not None:
                got_ple_sha = _sha256_f32_arrays([page.ple_conv])
                if got_ple_sha != str(entry["ple_conv_f32_le_sha256"]).lower():
                    return ConformanceCaseResult(
                        name,
                        "positive",
                        False,
                        f"ple_conv_f32_le_sha256 {got_ple_sha} != {entry['ple_conv_f32_le_sha256']}",
                    )
        elif isinstance(page, CascadeStatePage):
            if entry.get("decoded_kv_f32_le_sha256") is not None:
                kv_arrays = []
                shape = (
                    page.envelope.n_pos,
                    page.header.n_kv_heads,
                    page.header.head_dim,
                )
                for alayer in page.attn_layers:
                    kv_arrays.append(
                        decode_hybrid_kv_tensor(
                            alayer.k_bytes, page.header.kv_type, shape
                        )
                    )
                    kv_arrays.append(
                        decode_hybrid_kv_tensor(
                            alayer.v_bytes, page.header.kv_type, shape
                        )
                    )
                got_kv_sha = _sha256_f32_arrays(kv_arrays)
                if got_kv_sha != str(entry["decoded_kv_f32_le_sha256"]).lower():
                    return ConformanceCaseResult(
                        name,
                        "positive",
                        False,
                        f"decoded_kv_f32_le_sha256 {got_kv_sha} != {entry['decoded_kv_f32_le_sha256']}",
                    )
            if entry.get("decoded_ssm_f32_le_sha256") is not None:
                ssm_arrays = [ml.ssm_state for ml in page.mamba_layers]
                got_ssm_sha = _sha256_f32_arrays(ssm_arrays)
                if got_ssm_sha != str(entry["decoded_ssm_f32_le_sha256"]).lower():
                    return ConformanceCaseResult(
                        name,
                        "positive",
                        False,
                        f"decoded_ssm_f32_le_sha256 {got_ssm_sha} != {entry['decoded_ssm_f32_le_sha256']}",
                    )
            if entry.get("last_hidden_f32_le_sha256") is not None:
                got_lh_sha = _sha256_f32_arrays([page.last_hidden])
                if got_lh_sha != str(entry["last_hidden_f32_le_sha256"]).lower():
                    return ConformanceCaseResult(
                        name,
                        "positive",
                        False,
                        f"last_hidden_f32_le_sha256 {got_lh_sha} != {entry['last_hidden_f32_le_sha256']}",
                    )

        # Roundtrip re-encode idempotence check.
        reencoded = _reencode_page(page)
        if reencoded != raw:
            if not (
                isinstance(page, (Qwen4StatePage, CascadeStatePage))
                and page.envelope.version == 2
            ):
                return ConformanceCaseResult(
                    name,
                    "positive",
                    False,
                    f"re-encode mismatch: got {len(reencoded)}B vs {len(raw)}B",
                )
            _ = parse_mongrelkv_page(reencoded, strict_bolt_geometry=strict_bolt)
        return ConformanceCaseResult(
            name,
            "positive",
            True,
            f"ok ({len(raw)}B, crc32=0x{compute_crc32(raw):08x})",
        )
    except Exception as exc:
        return ConformanceCaseResult(
            name, "positive", False, f"{type(exc).__name__}: {exc}"
        )


def _check_negative_parse_vector(
    root: Path, entry: Mapping[str, Any]
) -> ConformanceCaseResult:
    name = str(entry.get("id") or entry.get("name") or entry.get("path") or "unnamed")
    rel_path = entry.get("path") or entry.get("file") or entry.get("fixture")
    if not isinstance(rel_path, str) or not rel_path.strip():
        return ConformanceCaseResult(name, "negative", False, "missing fixture path")
    try:
        resolved = resolve_mongrelkv_page_path(rel_path, root)
        raw = _read_bounded_regular_file(resolved, MAX_MONGREL_KV_BLOB_BYTES)
    except MongrelKVError as exc:
        return ConformanceCaseResult(
            name, "negative", True, f"rejected on load ({type(exc).__name__})"
        )

    try:
        parse_mongrelkv_page(raw)
    except MongrelKVError as exc:
        return ConformanceCaseResult(
            name, "negative", True, f"rejected fail-closed ({type(exc).__name__})"
        )
    return ConformanceCaseResult(
        name, "negative", False, "adversarial fixture unexpectedly parsed"
    )


def _check_negative_security_vector(
    root: Path, entry: Mapping[str, Any]
) -> ConformanceCaseResult:
    name = str(entry.get("id") or entry.get("name") or "neg_security")
    try:
        manifest_obj: Optional[Dict[str, Any]] = None
        if isinstance(entry.get("manifest_path"), str):
            m_res = resolve_mongrelkv_page_path(entry["manifest_path"], root)
            manifest_obj = json.loads(
                _read_bounded_regular_file(m_res, 4 * 1024 * 1024).decode("utf-8")
            )
        raw_bytes: Optional[bytes] = None
        if isinstance(entry.get("raw_path"), str):
            r_res = resolve_mongrelkv_page_path(entry["raw_path"], root)
            raw_bytes = _read_bounded_regular_file(r_res, MAX_MONGREL_KV_BLOB_BYTES)

        if "wrong_hmac_key_utf8" in entry:
            if manifest_obj is None:
                return ConformanceCaseResult(
                    name, "negative_security", False, "missing manifest_path"
                )
            verify_manifest_hmac(manifest_obj, entry["wrong_hmac_key_utf8"])
        else:
            p_res = resolve_mongrelkv_page_path(entry["page_path"], root)
            blob = _read_bounded_regular_file(p_res, MAX_MONGREL_KV_BLOB_BYTES)
            page = parse_mongrelkv_page(blob)
            verify_page_security(
                blob,
                page,
                manifest=manifest_obj,
                raw_sidecar_bytes=raw_bytes,
                expected_crc32=entry.get("expected_crc32"),
                expected_system_prompt_sha256=(
                    entry.get("wrong_system_prompt_sha256")
                    or entry.get("expected_system_prompt_sha256")
                ),
                expected_base_fingerprint=(
                    entry.get("wrong_vo_basis_sha256")
                    or entry.get("expected_vo_basis_sha256")
                ),
            )
    except MongrelKVError as exc:
        return ConformanceCaseResult(
            name,
            "negative_security",
            True,
            f"rejected fail-closed ({type(exc).__name__})",
        )
    return ConformanceCaseResult(
        name,
        "negative_security",
        False,
        "negative security vector unexpectedly succeeded",
    )


def _check_hmac_golden(root: Path, entry: Mapping[str, Any]) -> ConformanceCaseResult:
    name = str(entry.get("id") or entry.get("name") or "security.hmac_golden")
    try:
        m_res = resolve_mongrelkv_page_path(entry["manifest_path"], root)
        manifest_obj = json.loads(
            _read_bounded_regular_file(m_res, 4 * 1024 * 1024).decode("utf-8")
        )
        key = (
            bytes.fromhex(entry["hmac_key_hex"])
            if isinstance(entry.get("hmac_key_hex"), str)
            else str(entry["hmac_key_utf8"]).encode("utf-8")
        )
        got = sign_manifest_hmac(manifest_obj, key)
        exp = str(entry["expected_hmac_hex"]).strip().lower()
        if got != exp:
            return ConformanceCaseResult(
                name, "security", False, f"hmac {got} != expected {exp}"
            )
        verify_manifest_hmac(manifest_obj, key)
        return ConformanceCaseResult(name, "security", True, f"ok (hmac={got[:16]}...)")
    except Exception as exc:
        return ConformanceCaseResult(
            name, "security", False, f"{type(exc).__name__}: {exc}"
        )


def _check_bound_bundle(root: Path, entry: Mapping[str, Any]) -> ConformanceCaseResult:
    name = "security.bound_bundle"
    try:
        page_res = resolve_mongrelkv_page_path(entry["page_path"], root)
        raw_res = resolve_mongrelkv_page_path(entry["raw_path"], root)
        man_res = resolve_mongrelkv_page_path(entry["manifest_path"], root)
        bfp_res = resolve_mongrelkv_page_path(entry["base_fingerprint_path"], root)

        blob = _read_bounded_regular_file(page_res, MAX_MONGREL_KV_BLOB_BYTES)
        raw_sidecar = _read_bounded_regular_file(raw_res, MAX_MONGREL_KV_BLOB_BYTES)
        manifest = json.loads(
            _read_bounded_regular_file(man_res, 4 * 1024 * 1024).decode("utf-8")
        )
        bfp = json.loads(
            _read_bounded_regular_file(bfp_res, 4 * 1024 * 1024).decode("utf-8")
        )

        if compute_sha256_hex(raw_sidecar) != entry["expected_raw_sha256"]:
            return ConformanceCaseResult(
                name, "security", False, "bound_bundle raw sha256 mismatch"
            )
        if (
            compute_combined_page_checksum(raw_sidecar, blob)
            != entry["expected_combined_checksum"]
        ):
            return ConformanceCaseResult(
                name, "security", False, "bound_bundle combined checksum mismatch"
            )
        if bfp.get("vo_basis_sha256") != entry["expected_vo_basis_sha256"]:
            return ConformanceCaseResult(
                name,
                "security",
                False,
                "bound_bundle base_fingerprint vo_basis mismatch",
            )
        if bfp.get("is_oscar_rv_folded") is not entry["expected_is_oscar_rv_folded"]:
            return ConformanceCaseResult(
                name, "security", False, "bound_bundle is_oscar_rv_folded mismatch"
            )

        page = parse_mongrelkv_page(blob, strict_bolt_geometry=True)
        key = str(entry["hmac_key_utf8"]).encode("utf-8")
        got_hmac = sign_manifest_hmac(manifest, key)
        if got_hmac != entry["expected_manifest_hmac_hex"]:
            return ConformanceCaseResult(
                name,
                "security",
                False,
                f"bound_bundle hmac {got_hmac} != {entry['expected_manifest_hmac_hex']}",
            )
        verify_page_security(
            blob,
            page,
            manifest=manifest,
            raw_sidecar_bytes=raw_sidecar,
            expected_crc32=entry["expected_crc32"],
            expected_sha256=entry["expected_page_sha256"],
            expected_system_prompt_sha256=entry["expected_system_prompt_sha256"],
            expected_base_fingerprint=entry["expected_vo_basis_sha256"],
            hmac_key=key,
        )
        return ConformanceCaseResult(
            name,
            "security",
            True,
            f"ok (hmac={got_hmac[:16]}..., combined={entry['expected_combined_checksum'][:16]}...)",
        )
    except Exception as exc:
        return ConformanceCaseResult(
            name, "security", False, f"{type(exc).__name__}: {exc}"
        )


def _check_rope_vector(root: Path, entry: Mapping[str, Any]) -> ConformanceCaseResult:
    name = str(entry.get("id") or entry.get("name") or "rope_rebase")
    try:
        if "input_f32_path" in entry and "expected_f32_path" in entry:
            in_res = resolve_mongrelkv_page_path(entry["input_f32_path"], root)
            exp_res = resolve_mongrelkv_page_path(entry["expected_f32_path"], root)
            in_raw = _read_bounded_regular_file(in_res, MAX_MONGREL_KV_BLOB_BYTES)
            exp_raw = _read_bounded_regular_file(exp_res, MAX_MONGREL_KV_BLOB_BYTES)
            if (
                entry.get("input_sha256") is not None
                and compute_sha256_hex(in_raw) != str(entry["input_sha256"]).lower()
            ):
                return ConformanceCaseResult(
                    name, "rope", False, "input_f32 sha256 mismatch"
                )
            if (
                entry.get("expected_sha256") is not None
                and compute_sha256_hex(exp_raw) != str(entry["expected_sha256"]).lower()
            ):
                return ConformanceCaseResult(
                    name, "rope", False, "expected_f32 sha256 mismatch"
                )
            n_vecs = int(entry["n_vectors"])
            hd = int(entry["head_dim"])
            keys_in = np.frombuffer(in_raw, dtype="<f4").reshape(n_vecs, hd).copy()
            expected = np.frombuffer(exp_raw, dtype="<f4").reshape(n_vecs, hd).copy()
            freq_scale = float(entry.get("freq_scale", 1.0))
            factor = 1.0 / freq_scale if freq_scale > 0.0 else 1.0
            rope_type = str(
                entry.get("style") or entry.get("rope_type", "proportional")
            )
            atol = float(entry.get("max_abs_tol", entry.get("atol", 1e-6)))
        else:
            keys_in = np.asarray(entry["input_keys"], dtype=np.float32)
            expected = np.asarray(entry["expected_keys"], dtype=np.float32)
            factor = float(entry.get("factor", 1.0))
            rope_type = str(entry.get("rope_type", "proportional"))
            atol = float(entry.get("atol", 1e-5))

        got = rebase_partial_rope_keys(
            keys_in,
            delta_pos=int(entry["delta_pos"]),
            rope_dim=int(entry["rope_dim"]),
            rope_base=float(entry.get("rope_base", 1_000_000.0)),
            rope_type=rope_type,
            factor=factor,
        )
        if got.shape != expected.shape:
            return ConformanceCaseResult(
                name, "rope", False, f"shape {got.shape} != {expected.shape}"
            )
        max_err = float(np.max(np.abs(got - expected))) if got.size else 0.0
        if max_err > atol:
            return ConformanceCaseResult(
                name, "rope", False, f"max_abs_err={max_err:.3e} > tol={atol:.3e}"
            )
        for lo, hi in entry.get("unrotated_exact_ranges", ()):
            if not np.array_equal(
                got[..., int(lo) : int(hi)].view(np.uint32),
                keys_in[..., int(lo) : int(hi)].view(np.uint32),
            ):
                return ConformanceCaseResult(
                    name,
                    "rope",
                    False,
                    f"unrotated range [{lo}, {hi}) was modified",
                )
        return ConformanceCaseResult(name, "rope", True, f"ok (max_err={max_err:.3e})")
    except Exception as exc:
        return ConformanceCaseResult(
            name, "rope", False, f"{type(exc).__name__}: {exc}"
        )


def run_conformance_suite(conformance_dir: Union[str, Path]) -> ConformanceReport:
    """Execute every positive, security/HMAC, RoPE, and negative vector in `conformance/vectors.json`."""
    root = Path(conformance_dir).resolve(strict=True)
    vectors_path = root / "vectors.json"
    if not vectors_path.is_file():
        raise MongrelKVError(f"Missing conformance index: {vectors_path}")
    doc = json.loads(
        _read_bounded_regular_file(vectors_path, 16 * 1024 * 1024).decode("utf-8")
    )
    if not isinstance(doc, Mapping):
        raise MongrelKVError("conformance/vectors.json must be a JSON object")

    results: List[ConformanceCaseResult] = []

    for entry in doc.get("positive", ()):
        if isinstance(entry, Mapping):
            results.append(_check_positive_vector(root, entry))

    sec = doc.get("security")
    if isinstance(sec, Mapping):
        if isinstance(sec.get("hmac_golden"), Mapping):
            results.append(_check_hmac_golden(root, sec["hmac_golden"]))
        if isinstance(sec.get("bound_bundle"), Mapping):
            results.append(_check_bound_bundle(root, sec["bound_bundle"]))

    for entry in doc.get("rope", ()):
        if isinstance(entry, Mapping):
            results.append(_check_rope_vector(root, entry))

    for entry in doc.get("negative", ()):
        if isinstance(entry, Mapping):
            results.append(_check_negative_parse_vector(root, entry))

    for entry in doc.get("negative_security", ()):
        if isinstance(entry, Mapping):
            results.append(_check_negative_security_vector(root, entry))

    return ConformanceReport(conformance_dir=root, results=tuple(results))
