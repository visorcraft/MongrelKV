# SPDX-License-Identifier: MIT OR Apache-2.0

"""Standalone CLI wrapper (`mongrelkv-mlx-generate`) over stock mlx-lm and canonical `mongrelkv`."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence, Union

import mlx.core as mx
import numpy as np
from mlx_lm.generate import DEFAULT_MODEL, generate
from mlx_lm.generate import setup_arg_parser as _stock_setup_arg_parser
from mlx_lm.models.cache import (
    QuantizedKVCache,
    load_prompt_cache,
    make_prompt_cache,
)
from mlx_lm.processors import load_processor
from mlx_lm.sample_utils import make_sampler
from mlx_lm.utils import load
from mongrelkv import (
    MongrelKVValidationError,
    verify_effective_system_prompt,
    verify_local_model_base_fingerprint,
)

from .hydrate import (
    MongrelKVHydrationResult,
    MongrelKVPageCache,
    _infer_model_dtype,
    _make_model_prompt_cache,
    hydrate_prompt_cache,
    prepare_and_hydrate_prompt_cache,
)


def setup_arg_parser():
    """Extend stock `mlx_lm.generate.setup_arg_parser()` with opt-in MongrelKV flags."""
    parser = _stock_setup_arg_parser()
    existing = {opt for action in parser._actions for opt in action.option_strings}
    if "--mongrel-kv-page" not in existing:
        parser.add_argument(
            "--mongrel-kv-page",
            type=str,
            default=None,
            help="Optional Mindfall MongrelKV (.mkkv/.mhsp/.chsp) binary page to hydrate into the cache.",
        )
    if "--mongrel-kv-pos-offset" not in existing:
        parser.add_argument(
            "--mongrel-kv-pos-offset",
            type=int,
            default=0,
            help="Non-negative RoPE position offset for sparse .mkkv injection (default: 0).",
        )
    if "--mongrel-kv-system-prompt-sha256" not in existing:
        parser.add_argument(
            "--mongrel-kv-system-prompt-sha256",
            type=str,
            default=None,
            help="Expected system_prompt_sha256 hex digest for --mongrel-kv-page (fail closed).",
        )
    if "--mongrel-kv-base-fingerprint" not in existing:
        parser.add_argument(
            "--mongrel-kv-base-fingerprint",
            type=str,
            default=None,
            help="Expected base/model fingerprint hex digest for --mongrel-kv-page (fail closed).",
        )
    if "--mongrel-kv-crc32" not in existing:
        parser.add_argument(
            "--mongrel-kv-crc32",
            type=str,
            default=None,
            help="Expected unsigned 32-bit CRC32 hex/int digest for --mongrel-kv-page (fail closed).",
        )
    if "--mongrel-kv-sha256" not in existing:
        parser.add_argument(
            "--mongrel-kv-sha256",
            type=str,
            default=None,
            help="Expected 64-char hex SHA-256 digest for --mongrel-kv-page (fail closed).",
        )
    return parser


def generate_with_mongrelkv(
    model: Any,
    tokenizer: Any,
    prompt: Union[str, Sequence[int]],
    page_path: Union[str, Path],
    *,
    pos_offset: int = 0,
    captured_token_origin: Optional[int] = None,
    prompt_cache: Optional[List[Any]] = None,
    max_kv_size: Optional[int] = None,
    prefill_step_size: int = 2048,
    allowed_dir: Optional[Union[str, Path]] = None,
    model_path: Optional[Union[str, Path]] = None,
    system_prompt: Optional[str] = None,
    expected_crc32: Optional[Union[int, str]] = None,
    expected_sha256: Optional[str] = None,
    expected_system_prompt_sha256: Optional[str] = None,
    expected_base_fingerprint: Optional[Union[str, bytes]] = None,
    hmac_key: Optional[Union[bytes, str]] = None,
    strict_bolt_geometry: bool = False,
    return_hydration: bool = False,
    page_cache: Optional[MongrelKVPageCache] = None,
    tenant_id: str = "",
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
    strict_disk_reverify: Optional[bool] = None,
    **generate_kwargs: Any,
) -> Union[str, tuple[str, MongrelKVHydrationResult]]:
    """Hydrate a MongrelKV/MHSP/CHSP page into a stock mlx-lm cache and run `generate()`."""
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
    ):
        raise MongrelKVValidationError(
            f"pos_offset must be an integer >= 0, got {pos_offset!r}"
        )
    active_cache = page_cache if page_cache is not None else MongrelKVPageCache()
    hydrate_target = (
        id(model) if model is not None else None,
        str(_infer_model_dtype(model)),
        pos_offset,
        None,
        None,
        None,
        None,
    )
    summary, raw_blob, policy_digest = active_cache.load_verified_summary(
        page_path,
        tenant_id=tenant_id,
        allowed_dir=allowed_dir,
        expected_crc32=expected_crc32,
        expected_sha256=expected_sha256,
        expected_system_prompt_sha256=expected_system_prompt_sha256,
        expected_base_fingerprint=expected_base_fingerprint,
        hmac_key=hmac_key,
        strict_bolt_geometry=strict_bolt_geometry,
        strict_disk_reverify=strict_disk_reverify,
        hydrate_target=hydrate_target,
        max_blob_bytes=max_blob_bytes,
        max_decoded_bytes=max_decoded_bytes,
    )
    loaded = summary.to_loaded_page()
    raw_blob_loader = (
        (
            lambda: active_cache.load_pinned_blob(
                page_path,
                summary,
                allowed_dir=allowed_dir,
                max_blob_bytes=max_blob_bytes,
            )
        )
        if raw_blob is None
        else None
    )
    if system_prompt is not None or loaded.system_prompt_sha256 is not None:
        verify_effective_system_prompt(
            loaded,
            system_prompt,
            expected_system_prompt_sha256=expected_system_prompt_sha256,
        )
    if model_path is not None:
        verify_local_model_base_fingerprint(
            loaded,
            model_path,
            expected_base_fingerprint=expected_base_fingerprint,
        )
    if prompt_cache is None:
        if pos_offset > 0:
            prompt_tokens = (
                tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
            )
            cache, effective_prompt, hydration = prepare_and_hydrate_prompt_cache(
                model,
                prompt_tokens,
                loaded,
                pos_offset=pos_offset,
                captured_token_origin=captured_token_origin,
                max_kv_size=max_kv_size,
                prefill_step_size=prefill_step_size,
                page_cache=page_cache,
                raw_blob=raw_blob,
                raw_blob_loader=raw_blob_loader,
                tenant_id=tenant_id,
                policy_digest=policy_digest,
                strict_bolt_geometry=strict_bolt_geometry,
                max_blob_bytes=max_blob_bytes,
                max_decoded_bytes=max_decoded_bytes,
            )
        else:
            cache = _make_model_prompt_cache(model, max_kv_size=max_kv_size)
            hydration = hydrate_prompt_cache(
                model,
                cache,
                loaded,
                pos_offset=0,
                captured_token_origin=captured_token_origin,
                page_cache=page_cache,
                raw_blob=raw_blob,
                raw_blob_loader=raw_blob_loader,
                tenant_id=tenant_id,
                policy_digest=policy_digest,
                strict_bolt_geometry=strict_bolt_geometry,
                max_blob_bytes=max_blob_bytes,
                max_decoded_bytes=max_decoded_bytes,
            )
            effective_prompt = prompt
    else:
        cache = prompt_cache
        hydration = hydrate_prompt_cache(
            model,
            cache,
            loaded,
            pos_offset=pos_offset,
            captured_token_origin=captured_token_origin,
            page_cache=page_cache,
            raw_blob=raw_blob,
            raw_blob_loader=raw_blob_loader,
            tenant_id=tenant_id,
            policy_digest=policy_digest,
            strict_bolt_geometry=strict_bolt_geometry,
            max_blob_bytes=max_blob_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
        effective_prompt = prompt
    output = generate(
        model,
        tokenizer,
        effective_prompt,
        prompt_cache=cache,
        max_kv_size=max_kv_size,
        prefill_step_size=prefill_step_size,
        **generate_kwargs,
    )
    if return_hydration:
        return output, hydration
    return output


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = setup_arg_parser()
    args = parser.parse_args(argv)

    if args.seed is not None:
        mx.random.seed(args.seed)

    using_cache = args.prompt_cache_file is not None
    using_mongrel_kv = args.mongrel_kv_page is not None
    if using_cache and using_mongrel_kv:
        raise ValueError(
            "Cannot specify both --prompt-cache-file and --mongrel-kv-page."
        )
    if using_mongrel_kv and args.draft_model is not None:
        raise ValueError("Cannot specify both --draft-model and --mongrel-kv-page.")
    if not using_mongrel_kv and (
        args.mongrel_kv_pos_offset != 0
        or args.mongrel_kv_system_prompt_sha256 is not None
        or args.mongrel_kv_base_fingerprint is not None
        or args.mongrel_kv_crc32 is not None
        or args.mongrel_kv_sha256 is not None
    ):
        raise ValueError(
            "--mongrel-kv-pos-offset, --mongrel-kv-system-prompt-sha256, "
            "--mongrel-kv-base-fingerprint, --mongrel-kv-crc32, and "
            "--mongrel-kv-sha256 require --mongrel-kv-page."
        )

    template_kwargs = {}
    if args.chat_template_config is not None:
        template_kwargs = json.loads(args.chat_template_config)
        if not isinstance(template_kwargs, dict):
            raise ValueError("--chat-template-config must decode to a JSON object.")

    loaded_mongrel_kv = None
    loaded_mongrel_kv_raw_blob: Optional[bytes] = None
    if using_mongrel_kv:
        if args.mongrel_kv_pos_offset < 0:
            raise ValueError("--mongrel-kv-pos-offset must be >= 0.")
        et_val = template_kwargs.get("enable_thinking")
        if et_val is not None and et_val is not False:
            raise ValueError(
                "--chat-template-config enable_thinking=true is forbidden with --mongrel-kv-page (spec/SECURITY.md §2.3)."
            )
        re_val = template_kwargs.get("reasoning_effort")
        if re_val is not None and str(re_val).strip().lower() not in (
            "",
            "none",
            "off",
        ):
            raise ValueError(
                "--chat-template-config reasoning_effort is forbidden with --mongrel-kv-page (spec/SECURITY.md §2.3)."
            )
        template_kwargs = {**template_kwargs, "enable_thinking": False}
        summary, loaded_mongrel_kv_raw_blob, _ = MongrelKVPageCache().load_verified_summary(
            args.mongrel_kv_page,
            expected_crc32=args.mongrel_kv_crc32,
            expected_sha256=args.mongrel_kv_sha256,
            expected_system_prompt_sha256=args.mongrel_kv_system_prompt_sha256,
            expected_base_fingerprint=args.mongrel_kv_base_fingerprint,
        )
        loaded_mongrel_kv = summary.to_loaded_page()
        verify_local_model_base_fingerprint(
            loaded_mongrel_kv,
            args.model,
            expected_base_fingerprint=args.mongrel_kv_base_fingerprint,
        )

    prompt_cache = None
    metadata = {}
    if using_cache:
        prompt_cache, metadata = load_prompt_cache(
            args.prompt_cache_file,
            return_metadata=True,
        )
        if isinstance(prompt_cache[0], QuantizedKVCache):
            if args.kv_bits is not None and args.kv_bits != prompt_cache[0].bits:
                raise ValueError(
                    "--kv-bits does not match the kv cache loaded from --prompt-cache-file."
                )
            if args.kv_group_size != prompt_cache[0].group_size:
                raise ValueError(
                    "--kv-group-size does not match the kv cache loaded from --prompt-cache-file."
                )
            args.kv_bits = prompt_cache[0].bits
            args.kv_group_size = prompt_cache[0].group_size

    tokenizer_config = {"trust_remote_code": True if args.trust_remote_code else None}
    if args.eos_token is not None:
        tokenizer_config["eos_token"] = args.eos_token

    model_path = args.model
    if using_cache:
        if model_path is None:
            model_path = metadata["model"]
        elif model_path != metadata["model"]:
            raise ValueError(
                f"Providing a different model ({model_path}) than that "
                f"used to create the prompt cache ({metadata['model']}) "
                "is an error."
            )
    model_path = model_path or DEFAULT_MODEL

    model, tokenizer, config = load(
        model_path,
        adapter_path=args.adapter_path,
        tokenizer_config=tokenizer_config,
        model_config={"quantize_activations": args.quantize_activations},
        return_config=True,
        trust_remote_code=args.trust_remote_code,
    )
    for eos_token in args.extra_eos_token:
        tokenizer.add_eos_token(eos_token)

    prompt = args.prompt.replace("\\n", "\n").replace("\\t", "\t")
    prompt = sys.stdin.read() if prompt == "-" else prompt
    use_chat_template = not args.ignore_chat_template and tokenizer.has_chat_template
    if using_mongrel_kv and loaded_mongrel_kv is not None:
        effective_sys = args.system_prompt if use_chat_template else ""
        verify_effective_system_prompt(
            loaded_mongrel_kv,
            effective_sys,
            expected_system_prompt_sha256=args.mongrel_kv_system_prompt_sha256,
        )
    if use_chat_template:
        messages = (
            [{"role": "system", "content": args.system_prompt}]
            if args.system_prompt is not None
            else []
        )
        messages.append({"role": "user", "content": prompt})
        has_prefill = args.prefill_response is not None
        if has_prefill:
            messages.append({"role": "assistant", "content": args.prefill_response})
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            continue_final_message=has_prefill,
            add_generation_prompt=not has_prefill,
            **template_kwargs,
        )
        if using_cache:
            messages[-1]["content"] = "<query>"
            test_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                continue_final_message=has_prefill,
                add_generation_prompt=not has_prefill,
            )
            prompt = prompt[test_prompt.index("<query>") :]

    if args.image:
        processor = load_processor(config)
        if processor is None:
            raise ValueError(f"The model {model_path} does not take images.")
        from PIL import Image

        images = [np.asarray(Image.open(f).convert("RGB")) for f in args.image]
        prompt, media_inputs = processor(prompt, images=images)
    else:
        media_inputs = {}

    prompt_tokens = tokenizer.encode(prompt, add_special_tokens=not use_chat_template)
    if media_inputs:
        input_embeddings = model.embed_inputs(mx.array(prompt_tokens), **media_inputs)
        mx.eval(input_embeddings)
    else:
        input_embeddings = None

    draft_model = None
    if args.draft_model is not None:
        draft_model, draft_tokenizer = load(args.draft_model)
        if draft_tokenizer.vocab_size != tokenizer.vocab_size:
            raise ValueError("Draft model tokenizer does not match model tokenizer.")

    sampler = make_sampler(
        args.temp,
        args.top_p,
        args.min_p,
        args.min_tokens_to_keep,
        top_k=args.top_k,
        xtc_probability=args.xtc_probability,
        xtc_threshold=args.xtc_threshold,
        xtc_special_tokens=tokenizer.encode("\n") + list(tokenizer.eos_token_ids),
    )

    if using_mongrel_kv:
        prompt_cache, prompt_tokens, _ = prepare_and_hydrate_prompt_cache(
            model,
            prompt_tokens,
            loaded_mongrel_kv,
            pos_offset=args.mongrel_kv_pos_offset,
            max_kv_size=args.max_kv_size,
            input_embeddings=input_embeddings,
            prefill_step_size=args.prefill_step_size,
            raw_blob=loaded_mongrel_kv_raw_blob,
        )

    response = generate(
        model,
        tokenizer,
        prompt_tokens,
        max_tokens=args.max_tokens,
        verbose=args.verbose,
        sampler=sampler,
        max_kv_size=args.max_kv_size,
        prefill_step_size=args.prefill_step_size,
        prompt_cache=prompt_cache if (using_cache or using_mongrel_kv) else None,
        kv_bits=args.kv_bits,
        kv_group_size=args.kv_group_size,
        quantized_kv_start=args.quantized_kv_start,
        draft_model=draft_model,
        num_draft_tokens=args.num_draft_tokens,
        input_embeddings=input_embeddings,
    )
    if not args.verbose:
        print(response)


if __name__ == "__main__":
    main()
