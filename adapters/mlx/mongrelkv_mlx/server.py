# SPDX-License-Identifier: MIT OR Apache-2.0

"""Standalone OpenAI-compatible server wrapper (`mongrelkv-mlx-server`) over stock mlx-lm."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from http.server import ThreadingHTTPServer
from typing import Any, Optional, Sequence

import mlx.core as mx
from mlx_lm.generate import (
    DEFAULT_QUANTIZED_KV_START,
    TextStateMachine,
    stream_generate,
)
from mlx_lm.models.cache import LRUPromptCache
from mlx_lm.server import (
    APIHandler,
    GenerationArguments,
    GenerationContext,
    ModelProvider,
    Response,
    ResponseGenerator,
    _apply_stop_words,
    _format_top_logprobs,
    _make_logits_processors,
    _make_sampler,
    _run_http_server,
)
from mlx_lm.utils import _parse_size, maybe_set_recommended_wired_limit
from mongrelkv import (
    MongrelKVCompatibilityError,
    MongrelKVError,
    extract_chat_system_prompt,
    load_mongrelkv_page,
    resolve_mongrelkv_page_path,
    verify_effective_system_prompt,
    verify_local_model_base_fingerprint,
)

from .hydrate import prepare_and_hydrate_prompt_cache


@dataclass
class MongrelKVArguments:
    page: str
    pos_offset: int = 0
    system_prompt_sha256: Optional[str] = None
    base_fingerprint: Optional[str] = None
    from_request: bool = False


@dataclass
class MongrelKVGenerationArguments(GenerationArguments):
    mongrel_kv: Optional[MongrelKVArguments] = None


class MongrelKVResponseGenerator(ResponseGenerator):
    """Stock `ResponseGenerator` subclass adding isolated MongrelKV page hydration."""

    def _is_batchable(self, args: Any) -> bool:
        return super()._is_batchable(args) and getattr(args, "mongrel_kv", None) is None

    def _serve_single(self, request: Any, stream: Any) -> None:
        rqueue, req, args = request
        mongrel_kv = getattr(args, "mongrel_kv", None)
        if mongrel_kv is None:
            return super()._serve_single(request, stream)

        def progress(tokens_processed: int, tokens_total: int) -> None:
            rqueue.put((tokens_processed, tokens_total))

        try:
            model = self.model_provider.model
            tokenizer = self.model_provider.tokenizer
            draft_model = self.model_provider.draft_model

            if draft_model is not None:
                raise MongrelKVError(
                    "MongrelKV page hydration is not supported with speculative draft models."
                )

            effective_sys_prompt = (
                extract_chat_system_prompt(req.messages)
                if req.request_type == "chat"
                else ""
            )

            prompt, _, _, initial_state, vision = self._tokenize(tokenizer, req, args)
            stop_sm = TextStateMachine.from_stop_words(args.stop_words)
            text_sm = TextStateMachine.from_tokenizer(tokenizer)

            if vision is not None and mongrel_kv.pos_offset > 0:
                raise MongrelKVCompatibilityError(
                    "Non-zero mongrel_kv_pos_offset is not supported with image inputs."
                )

            allowed_dir = getattr(self.cli_args, "mongrel_kv_dir", None)
            if mongrel_kv.from_request and allowed_dir is None:
                raise MongrelKVError(
                    "Per-request mongrel_kv_page requires starting the server with --mongrel-kv-dir."
                )
            loaded_page = load_mongrelkv_page(
                mongrel_kv.page,
                allowed_dir=allowed_dir if mongrel_kv.from_request else None,
                expected_system_prompt_sha256=mongrel_kv.system_prompt_sha256,
                expected_base_fingerprint=mongrel_kv.base_fingerprint,
            )
            verify_effective_system_prompt(
                loaded_page,
                effective_sys_prompt,
                expected_system_prompt_sha256=mongrel_kv.system_prompt_sha256,
            )
            model_key = getattr(self.model_provider, "model_key", None)
            model_key_path = (
                model_key[0] if isinstance(model_key, tuple) and model_key else None
            )
            verify_local_model_base_fingerprint(
                loaded_page,
                model_key_path,
                expected_base_fingerprint=mongrel_kv.base_fingerprint,
                fallback_model_path=getattr(self.cli_args, "model", None),
            )

            with mx.stream(stream):
                cache, continuation_prompt, _ = prepare_and_hydrate_prompt_cache(
                    model,
                    prompt,
                    loaded_page,
                    pos_offset=mongrel_kv.pos_offset,
                    prefill_step_size=self.cli_args.prefill_step_size,
                )

            ctx = GenerationContext(
                has_thinking=tokenizer.has_thinking,
                has_tool_calling=tokenizer.has_tool_calling,
                tool_parser=tokenizer.tool_parser,
                text_sm=text_sm,
                initial_state=initial_state,
                prompt=prompt,
                prompt_cache_count=0,
            )
            rqueue.put(ctx)

            if args.seed is not None:
                mx.random.seed(args.seed)

            sampler = _make_sampler(args, tokenizer)
            logits_processors = _make_logits_processors(args)

            input_embeddings = None
            if vision is not None:
                if pixel_values := vision.pixel_values:
                    input_embeddings = model.embed_inputs(
                        mx.array(continuation_prompt), pixel_values=pixel_values
                    )
                    mx.eval(input_embeddings)

            # Never read from or insert into shared `self.prompt_cache`.
            stop_reader = stop_sm.reader()
            for gen in stream_generate(
                model=model,
                stream=stream,
                tokenizer=tokenizer,
                prompt=continuation_prompt,
                max_tokens=args.max_tokens,
                sampler=sampler,
                logits_processors=logits_processors,
                prompt_cache=cache,
                draft_model=None,
                num_draft_tokens=0,
                input_embeddings=input_embeddings,
                prompt_progress_callback=progress,
                prefill_step_size=self.cli_args.prefill_step_size,
                kv_bits=self.cli_args.kv_bits,
                kv_group_size=self.cli_args.kv_group_size,
                quantized_kv_start=self.cli_args.quantized_kv_start,
            ):
                text, finish_reason = _apply_stop_words(
                    stop_reader, gen.text, finish_reason=gen.finish_reason
                )
                rqueue.put(
                    Response(
                        text,
                        gen.token,
                        gen.logprobs[gen.token].item() if args.logprobs else None,
                        finish_reason,
                        _format_top_logprobs(
                            gen.logprobs, args.top_logprobs, tokenizer
                        ),
                    )
                )
                if ctx._should_stop:
                    if self._is_distributed:
                        raise NotImplementedError()
                    break
                if finish_reason is not None:
                    break

            rqueue.put(None)
        except Exception as e:
            rqueue.put(e)


class _BoundMongrelKVGenerator:
    """Per-request proxy attaching `MongrelKVArguments` and flagging HTTP 400 on error."""

    def __init__(
        self,
        inner: Any,
        mongrel_kv: MongrelKVArguments,
        handler: "MongrelKVAPIHandler",
    ):
        self._inner = inner
        self._mongrel_kv = mongrel_kv
        self._handler = handler

    @property
    def cli_args(self):
        return self._inner.cli_args

    def generate(self, request, args, progress_callback=None):
        upgraded = MongrelKVGenerationArguments(
            model=args.model,
            sampling=args.sampling,
            logits=args.logits,
            stop_words=args.stop_words,
            max_tokens=args.max_tokens,
            num_draft_tokens=args.num_draft_tokens,
            logprobs=args.logprobs,
            top_logprobs=args.top_logprobs,
            seed=args.seed,
            chat_template_kwargs=args.chat_template_kwargs,
            mongrel_kv=self._mongrel_kv,
        )
        try:
            return self._inner.generate(
                request, upgraded, progress_callback=progress_callback
            )
        except MongrelKVError:
            self._handler._mongrel_kv_http_status = 400
            raise


class MongrelKVAPIHandler(APIHandler):
    """Stock `APIHandler` subclass validating and enforcing fail-closed MongrelKV fields."""

    def validate_model_parameters(self):
        super().validate_model_parameters()
        self._validate_mongrel_kv_parameters()

    def _validate_mongrel_kv_parameters(self):
        cli_args = self.response_generator.cli_args
        allowed_dir = getattr(cli_args, "mongrel_kv_dir", None)
        default_page = getattr(cli_args, "mongrel_kv_page", None)
        server_sys_sha = getattr(cli_args, "mongrel_kv_system_prompt_sha256", None)
        server_base_fp = getattr(cli_args, "mongrel_kv_base_fingerprint", None)

        req_page = self.body.get("mongrel_kv_page")
        req_offset = self.body.get("mongrel_kv_pos_offset")
        req_sys_sha = self.body.get("mongrel_kv_system_prompt_sha256")
        req_base_fp = self.body.get("mongrel_kv_base_fingerprint")

        if req_page is not None:
            if not isinstance(req_page, str) or not req_page.strip():
                raise ValueError("mongrel_kv_page must be a non-empty string")
            if allowed_dir is None:
                raise ValueError(
                    "Per-request mongrel_kv_page is disabled; start server with --mongrel-kv-dir"
                )
            try:
                resolve_mongrelkv_page_path(req_page, allowed_dir)
            except MongrelKVError as e:
                raise ValueError(str(e)) from e
            effective_page = req_page
            from_request = True
        elif default_page is not None:
            effective_page = default_page
            from_request = False
        else:
            if (
                req_offset is not None
                or req_sys_sha is not None
                or req_base_fp is not None
            ):
                raise ValueError(
                    "mongrel_kv_pos_offset, mongrel_kv_system_prompt_sha256, and "
                    "mongrel_kv_base_fingerprint require mongrel_kv_page"
                )
            self.mongrel_kv_args = None
            return

        if req_offset is None:
            pos_offset = 0
        else:
            if (
                isinstance(req_offset, bool)
                or not isinstance(req_offset, int)
                or req_offset < 0
            ):
                raise ValueError("mongrel_kv_pos_offset must be a non-negative integer")
            pos_offset = req_offset

        if req_sys_sha is not None:
            if not isinstance(req_sys_sha, str) or not req_sys_sha.strip():
                raise ValueError(
                    "mongrel_kv_system_prompt_sha256 must be a non-empty string"
                )
            if (
                server_sys_sha is not None
                and req_sys_sha.strip().lower() != server_sys_sha.strip().lower()
            ):
                raise ValueError(
                    "mongrel_kv_system_prompt_sha256 conflicts with server policy"
                )
            effective_sys_sha = req_sys_sha
        else:
            effective_sys_sha = server_sys_sha

        if req_base_fp is not None:
            if not isinstance(req_base_fp, str) or not req_base_fp.strip():
                raise ValueError(
                    "mongrel_kv_base_fingerprint must be a non-empty string"
                )
            if (
                server_base_fp is not None
                and req_base_fp.strip().lower() != server_base_fp.strip().lower()
            ):
                raise ValueError(
                    "mongrel_kv_base_fingerprint conflicts with server policy"
                )
            effective_base_fp = req_base_fp
        else:
            effective_base_fp = server_base_fp

        self.mongrel_kv_args = MongrelKVArguments(
            page=effective_page,
            pos_offset=pos_offset,
            system_prompt_sha256=effective_sys_sha,
            base_fingerprint=effective_base_fp,
            from_request=from_request,
        )

    def _set_completion_headers(self, status_code: int = 200):
        override = getattr(self, "_mongrel_kv_http_status", None)
        if status_code == 404 and override is not None:
            status_code = override
            self._mongrel_kv_http_status = None
        super()._set_completion_headers(status_code)

    def handle_completion(self, request, stop_words):
        mk_args = getattr(self, "mongrel_kv_args", None)
        if mk_args is None:
            return super().handle_completion(request, stop_words)
        orig_gen = self.response_generator
        self._mongrel_kv_http_status = None
        self.response_generator = _BoundMongrelKVGenerator(orig_gen, mk_args, self)
        try:
            return super().handle_completion(request, stop_words)
        finally:
            self.response_generator = orig_gen
            self._mongrel_kv_http_status = None


def setup_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MLX Http Server with MongrelKV.")
    parser.add_argument(
        "--model",
        type=str,
        help="The path to the MLX model weights, tokenizer, and config",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        help="Optional path for the trained adapter weights and config.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host for the HTTP server (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for the HTTP server (default: 8080)",
    )
    parser.add_argument(
        "--allowed-origins",
        type=lambda x: x.split(","),
        default="*",
        help="Allowed origins (default: *)",
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        help="A model to be used for speculative decoding.",
        default=None,
    )
    parser.add_argument(
        "--num-draft-tokens",
        type=int,
        help="Number of tokens to draft when using speculative decoding.",
        default=3,
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Enable trusting remote code for tokenizer",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Set the logging level (default: INFO)",
    )
    parser.add_argument(
        "--chat-template",
        type=str,
        default="",
        help="Specify a chat template for the tokenizer",
        required=False,
    )
    parser.add_argument(
        "--use-default-chat-template",
        action="store_true",
        help="Use the default chat template",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=0.0,
        help="Default sampling temperature (default: 0.0)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Default nucleus sampling top-p (default: 1.0)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Default top-k sampling (default: 0, disables top-k)",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=0.0,
        help="Default min-p sampling (default: 0.0, disables min-p)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=512,
        help="Default maximum number of tokens to generate (default: 512)",
    )
    parser.add_argument(
        "--chat-template-args",
        type=json.loads,
        help="JSON arguments for apply_chat_template",
        default="{}",
    )
    parser.add_argument(
        "--decode-concurrency",
        type=int,
        default=32,
        help="When a request is batchable then decode that many requests in parallel",
    )
    parser.add_argument(
        "--prompt-concurrency",
        type=int,
        default=8,
        help="When a request is batchable then process that many prompts in parallel",
    )
    parser.add_argument(
        "--prefill-step-size",
        type=int,
        default=2048,
        help="Step size for prefill processing (default: 2048)",
    )
    parser.add_argument(
        "--prompt-cache-size",
        type=int,
        default=10,
        help="Maximum number of distinct KV caches to hold in the prompt cache",
    )
    parser.add_argument(
        "--prompt-cache-bytes",
        type=_parse_size,
        help="Maximum size in bytes of the KV caches",
    )
    parser.add_argument(
        "--kv-bits",
        type=int,
        default=None,
        help="Number of bits for KV cache quantization (default: None)",
    )
    parser.add_argument(
        "--kv-group-size",
        type=int,
        default=64,
        help="Group size for KV cache quantization (default: 64)",
    )
    parser.add_argument(
        "--quantized-kv-start",
        type=int,
        default=DEFAULT_QUANTIZED_KV_START,
        help=f"Token position to start KV cache quantization (default: {DEFAULT_QUANTIZED_KV_START})",
    )
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="Use pipelining instead of tensor parallelism",
    )
    parser.add_argument(
        "--mongrel-kv-page",
        type=str,
        default=None,
        help="Optional default Mindfall MongrelKV (.mkkv/.mhsp/.chsp) page to hydrate per request.",
    )
    parser.add_argument(
        "--mongrel-kv-dir",
        type=str,
        default=None,
        help="Allowlisted root directory for per-request mongrel_kv_page paths (fail closed when unset).",
    )
    parser.add_argument(
        "--mongrel-kv-system-prompt-sha256",
        type=str,
        default=None,
        help="Expected system_prompt_sha256 hex digest enforced on MongrelKV pages.",
    )
    parser.add_argument(
        "--mongrel-kv-base-fingerprint",
        type=str,
        default=None,
        help="Expected base/model fingerprint hex digest enforced on MongrelKV pages.",
    )
    return parser


def run(
    host: str,
    port: int,
    model_provider: ModelProvider,
    server_class=ThreadingHTTPServer,
    handler_class=MongrelKVAPIHandler,
) -> None:
    group = mx.distributed.init()
    prompt_cache = LRUPromptCache(model_provider.cli_args.prompt_cache_size)
    response_generator = MongrelKVResponseGenerator(model_provider, prompt_cache)
    if group.rank() == 0:
        _run_http_server(
            host,
            port,
            response_generator,
            server_class=server_class,
            handler_class=handler_class,
        )
    else:
        response_generator.join()


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = setup_arg_parser()
    args = parser.parse_args(argv)
    _ = maybe_set_recommended_wired_limit()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), None),
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    run(args.host, args.port, ModelProvider(args))


if __name__ == "__main__":
    main()
