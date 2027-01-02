# SPDX-License-Identifier: MIT OR Apache-2.0

"""Command-line verifier (`mongrelkv-verify`) for pages and the conformance suite."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .chsp import CascadeStatePage
from .conformance import run_conformance_suite
from .mhsp import Qwen4StatePage
from .mkkv import MongrelKVPage
from .security import (
    MongrelKVError,
    _read_bounded_regular_file,
    load_mongrelkv_page,
    verify_effective_system_prompt,
    verify_local_model_base_fingerprint,
)


def setup_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mongrelkv-verify",
        description="Verify MongrelKV (.mkkv, MHSP, CHSP) binary pages or run the conformance suite.",
    )
    parser.add_argument(
        "page",
        nargs="?",
        default=None,
        help="Path to a .mkkv / .mhsp / .chsp binary page to parse and verify.",
    )
    parser.add_argument(
        "--conformance",
        type=str,
        default=None,
        help="Path to a conformance/ directory containing vectors.json to self-certify.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional explicit manifest JSON path (otherwise auto-discovered).",
    )
    parser.add_argument(
        "--crc32",
        type=str,
        default=None,
        help="Expected unsigned 32-bit CRC32 hex digest.",
    )
    parser.add_argument(
        "--sha256",
        type=str,
        default=None,
        help="Expected 64-char hex SHA-256 of the binary page.",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="Effective system prompt string to verify against manifest system_prompt_sha256.",
    )
    parser.add_argument(
        "--system-prompt-sha256",
        type=str,
        default=None,
        help="Expected 64-char hex system_prompt_sha256 policy digest.",
    )
    parser.add_argument(
        "--base-fingerprint",
        type=str,
        default=None,
        help="Expected base/model fingerprint hex digest.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Optional local model directory for automatic mindfall_base_fingerprint.json / safetensors check.",
    )
    parser.add_argument(
        "--hmac-key",
        type=str,
        default=None,
        help="UTF-8 HMAC-SHA256 key (prefer --hmac-key-file or MONGRELKV_HMAC_KEY to avoid argv exposure).",
    )
    parser.add_argument(
        "--hmac-key-hex",
        type=str,
        default=None,
        help="Hex-encoded HMAC-SHA256 key (prefer --hmac-key-file or MONGRELKV_HMAC_KEY_HEX).",
    )
    parser.add_argument(
        "--hmac-key-file",
        type=str,
        default=None,
        help="Path to a regular file containing the raw UTF-8 HMAC-SHA256 key (stripped of trailing newline).",
    )
    parser.add_argument(
        "--strict-bolt-geometry",
        action="store_true",
        help="Enforce Bolt E4B n_kv_heads and per-layer head_dim geometry on MKKV pages.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    return parser


def _summarize_page(loaded: Any) -> Dict[str, Any]:
    page = loaded.page
    summary: Dict[str, Any] = {
        "path": str(loaded.source_path) if loaded.source_path is not None else None,
        "nbytes": loaded.nbytes,
        "crc32": f"0x{loaded.crc32:08x}",
        "sha256": loaded.sha256,
        "manifest_present": loaded.manifest is not None,
    }
    if isinstance(page, MongrelKVPage):
        summary.update(
            {
                "format": f"mkkv_v{page.version}",
                "scope": page.scope,
                "n_tokens": page.n_tokens,
                "n_kv_heads": page.n_kv_heads,
                "layers": list(page.layer_ids),
                "layer_quants": {lv.layer_id: lv.quant.label for lv in page.layers},
            }
        )
    elif isinstance(page, Qwen4StatePage):
        summary.update(
            {
                "format": f"mhsp_v{page.envelope.version}",
                "header_bytes": page.envelope.header_bytes,
                "n_pos": page.envelope.n_pos,
                "tmax": page.envelope.tmax,
                "n_layers": page.header.n_layers,
                "n_qsa": page.header.n_qsa,
                "n_gdn": page.header.n_gdn,
                "recurrent_quant": page.recurrent_quant.label,
            }
        )
        if page.multimodal is not None:
            summary.update(
                {
                    "mm_flags": page.multimodal.mm_flags,
                    "mrope_delta": page.multimodal.mrope_delta,
                    "mrope_sec": list(page.multimodal.mrope_sec),
                    "next_image_idx": page.multimodal.next_image_idx,
                    "media_digest": page.multimodal.media_digest.hex(),
                }
            )
    elif isinstance(page, CascadeStatePage):
        summary.update(
            {
                "format": f"chsp_v{page.envelope.version}",
                "n_pos": page.envelope.n_pos,
                "tmax": page.envelope.tmax,
                "n_mamba": page.header.n_mamba,
                "n_attn": page.header.n_attn,
                "recurrent_quant": page.recurrent_quant.label,
            }
        )
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = setup_arg_parser()
    args = parser.parse_args(argv)

    if bool(args.page) == bool(args.conformance):
        parser.error("Provide exactly one of <page> or --conformance <dir>.")
    n_key_sources = sum(
        x is not None for x in (args.hmac_key, args.hmac_key_hex, args.hmac_key_file)
    )
    if n_key_sources > 1:
        parser.error(
            "Specify at most one of --hmac-key, --hmac-key-hex, or --hmac-key-file."
        )

    if args.conformance is not None:
        try:
            report = run_conformance_suite(args.conformance)
        except Exception as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            for r in report.results:
                status = "PASS" if r.passed else "FAIL"
                print(f"[{status}] ({r.category}) {r.name}: {r.detail}")
            print(
                f"Conformance summary: {report.n_passed}/{len(report.results)} passed"
            )
        return 0 if report.passed else 1

    hmac_key: Optional[bytes] = None
    if args.hmac_key_file is not None:
        try:
            hmac_key = _read_bounded_regular_file(
                Path(args.hmac_key_file), 64 * 1024
            ).rstrip(b"\r\n")
        except MongrelKVError as exc:
            print(f"FAIL: cannot read --hmac-key-file: {exc}", file=sys.stderr)
            return 1
    elif args.hmac_key_hex is not None:
        try:
            hmac_key = bytes.fromhex(args.hmac_key_hex)
        except ValueError as exc:
            print(f"FAIL: invalid --hmac-key-hex: {exc}", file=sys.stderr)
            return 1
    elif args.hmac_key is not None:
        hmac_key = args.hmac_key.encode("utf-8")
    elif os.environ.get("MONGRELKV_HMAC_KEY_HEX"):
        try:
            hmac_key = bytes.fromhex(os.environ["MONGRELKV_HMAC_KEY_HEX"])
        except ValueError as exc:
            print(f"FAIL: invalid MONGRELKV_HMAC_KEY_HEX: {exc}", file=sys.stderr)
            return 1
    elif os.environ.get("MONGRELKV_HMAC_KEY"):
        hmac_key = os.environ["MONGRELKV_HMAC_KEY"].encode("utf-8")

    try:
        loaded = load_mongrelkv_page(
            args.page,
            manifest_path=args.manifest,
            expected_crc32=args.crc32,
            expected_sha256=args.sha256,
            expected_system_prompt_sha256=args.system_prompt_sha256,
            expected_base_fingerprint=args.base_fingerprint,
            hmac_key=hmac_key,
            strict_bolt_geometry=args.strict_bolt_geometry,
            decode_tensors=False,
        )
        # Only verify plaintext effective system prompt when explicitly provided;
        # digest-only verification (`--system-prompt-sha256` without `--system-prompt`)
        # is already verified against the manifest by `load_mongrelkv_page`.
        if args.system_prompt is not None:
            verify_effective_system_prompt(
                loaded,
                args.system_prompt,
                expected_system_prompt_sha256=args.system_prompt_sha256,
            )
        if args.model_dir is not None:
            verify_local_model_base_fingerprint(
                loaded,
                args.model_dir,
                expected_base_fingerprint=args.base_fingerprint,
            )
    except MongrelKVError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    summary = _summarize_page(loaded)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"PASS {summary['format']} ({summary['nbytes']}B, crc32={summary['crc32']}, sha256={summary['sha256']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
