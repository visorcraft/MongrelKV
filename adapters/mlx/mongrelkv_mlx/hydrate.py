# SPDX-License-Identifier: MIT OR Apache-2.0

"""MLX native cache hydration consuming the canonical `mongrelkv` reference package."""

from __future__ import annotations

import copy
import errno
import hashlib
import logging
import os
import stat
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import mlx.core as mx

    _HAS_MLX = True
except ImportError:  # pragma: no cover - non-Apple CPU fallback
    mx = None  # type: ignore[assignment]
    _HAS_MLX = False

try:
    from mlx_lm.models.cache import (
        ArraysCache,
        CacheList,
        KVCache,
        RotatingKVCache,
        make_prompt_cache,
    )

    _HAS_MLX_LM = True
except ImportError:  # pragma: no cover - non-Apple CPU fallback
    ArraysCache = None  # type: ignore[assignment,misc]
    CacheList = None  # type: ignore[assignment,misc]
    KVCache = None  # type: ignore[assignment,misc]
    RotatingKVCache = None  # type: ignore[assignment,misc]
    make_prompt_cache = None  # type: ignore[assignment]
    _HAS_MLX_LM = False

try:
    from mlx_vlm.models import cache as _vlm_cache
except ImportError:
    _vlm_cache = None

_KV_CACHE_TYPES: Tuple[type, ...] = tuple(
    t
    for t in (
        KVCache,
        getattr(_vlm_cache, "KVCache", None) if _vlm_cache is not None else None,
    )
    if t is not None
)
_ROTATING_KV_CACHE_TYPES: Tuple[type, ...] = tuple(
    t
    for t in (
        RotatingKVCache,
        getattr(_vlm_cache, "RotatingKVCache", None)
        if _vlm_cache is not None
        else None,
    )
    if t is not None
)
_ARRAYS_CACHE_TYPES: Tuple[type, ...] = tuple(
    t
    for t in (
        ArraysCache,
        getattr(_vlm_cache, "ArraysCache", None) if _vlm_cache is not None else None,
    )
    if t is not None
)
_CACHE_LIST_TYPES: Tuple[type, ...] = tuple(
    t
    for t in (
        CacheList,
        getattr(_vlm_cache, "CacheList", None) if _vlm_cache is not None else None,
    )
    if t is not None
)


def _mro_matches_vlm_cache(entry: Any, cls_name: str) -> bool:
    for cls in type(entry).__mro__:
        if cls.__name__ == cls_name:
            mod = cls.__module__
            if mod == "mlx_vlm.models.cache" or mod.endswith(".mlx_vlm_vendored.cache"):
                return True
    return False


def _is_rotating_kv_cache(entry: Any) -> bool:
    return isinstance(entry, _ROTATING_KV_CACHE_TYPES) or _mro_matches_vlm_cache(
        entry, "RotatingKVCache"
    )


def _is_plain_kv_cache(entry: Any) -> bool:
    if _is_rotating_kv_cache(entry):
        return False
    return isinstance(entry, _KV_CACHE_TYPES) or _mro_matches_vlm_cache(
        entry, "KVCache"
    )


def _is_any_kv_cache(entry: Any) -> bool:
    return _is_plain_kv_cache(entry) or _is_rotating_kv_cache(entry)


def _is_arrays_cache(entry: Any) -> bool:
    return isinstance(entry, _ARRAYS_CACHE_TYPES) or _mro_matches_vlm_cache(
        entry, "ArraysCache"
    )


def _is_cache_list(entry: Any) -> bool:
    return isinstance(entry, _CACHE_LIST_TYPES) or _mro_matches_vlm_cache(
        entry, "CacheList"
    )


from mongrelkv import (
    HYBRID_RECURRENT_GROUP_SIZE,
    MAX_HYBRID_PAGE_BYTES,
    MAX_MANIFEST_BYTES,
    MAX_MONGREL_KV_BLOB_BYTES,
    MHSP_INDEXER_RING_ENTRIES,
    MHSP_LAYER_TYPE_GDN,
    MHSP_LAYER_TYPE_MTP,
    MHSP_LAYER_TYPE_QSA,
    MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
    MLA_B512_HEAD_DIM,
    MLA_B512_ROT_DIM,
    SCOPE_TO_WIRE_ID,
    CascadeKvType,
    CascadeStatePage,
    HybridRecurrentQuant,
    KvQuantKind,
    LoadedMongrelKVPage,
    MongrelKVCompatibilityError,
    MongrelKVLayer,
    MongrelKVPage,
    MongrelKVSecurityError,
    MongrelKVValidationError,
    Qwen4KvType,
    Qwen4StatePage,
    compute_sha256_hex,
    decode_hybrid_kv_tensor,
    dequantize_mkkv_tensor,
    dequantize_recurrent_state,
    estimate_parsed_page_expanded_bytes,
    expected_mkkv_layer_kv_lengths,
    fwht_f32_last_dim,
    match_tok_hist_prefix_le32,
    pack_tok_hist_le32,
    parse_mongrelkv_page,
    parse_mongrelkv_page_metadata,
    parse_strict_json_object,
    rebase_partial_rope_keys,
    resolve_max_blob_bytes,
    resolve_max_decoded_bytes,
    verify_blob_digests,
    verify_page_security,
)
from mongrelkv.security import (
    _BLOB_LIMIT_OVERRIDE_HINT,
    _blob_limit_override_hint,
    _decoded_limit_override_hint,
    _discover_sidecar_manifest,
    _format_ceiling_error,
    _open_confined_parent_dirfd,
    _path_exists_no_follow,
    _require_posix_confinement_flags,
)

logger = logging.getLogger(__name__)

ParsedPage = Union[MongrelKVPage, Qwen4StatePage, CascadeStatePage]

_SUPPORTS_MLA_HYDRATION = True

DEFAULT_DIGEST_CACHE_MAX_ENTRIES = 256
DEFAULT_DIGEST_CACHE_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_PATH_META_CACHE_MAX_ENTRIES = 1024
DEFAULT_PATH_META_CACHE_MAX_BYTES = 16 * 1024 * 1024
DEFAULT_IMMUTABLE_CACHE_MAX_ENTRIES = 256
DEFAULT_IMMUTABLE_CACHE_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_HYDRATED_CACHE_MAX_ENTRIES = 16
DEFAULT_HYDRATED_CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024


def _parse_bool_env(names: Sequence[str], default: bool = False) -> bool:
    for name in names:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return default


def _mkkv_page_decoded_fp32_bytes(page: MongrelKVPage) -> int:
    planes = 1 if getattr(page, "is_mla", False) else 2
    return sum(
        page.n_tokens * page.n_kv_heads * lv.head_dim * planes * 4 for lv in page.layers
    )


def _page_decoded_fp32_bytes(page: Any) -> int:
    """Exact worst-case materialized FP32/i32 byte size for MKKV, MHSP, or CHSP pages."""
    if isinstance(page, MongrelKVPage):
        return _mkkv_page_decoded_fp32_bytes(page)
    if isinstance(page, Qwen4StatePage):
        hdr = page.header
        n_pos = int(page.envelope.n_pos)
        total = (hdr.ple_conv_elements() + hdr.nextn_elements()) * 4 + n_pos * 4
        for layer in page.layers:
            row = layer.row
            if row.presence & MHSP_PRESENCE_KV:
                total += 2 * hdr.kv_f32_bytes(n_pos)
            if (row.presence & MHSP_PRESENCE_INDEXER) and hdr.idx_hd > 0:
                total += (MHSP_INDEXER_RING_ENTRIES + int(row.n_pool)) * hdr.idx_hd * 4
            if row.presence & MHSP_PRESENCE_CONV:
                total += hdr.gdn_conv_elements() * 4
            if row.presence & MHSP_PRESENCE_GDN:
                total += hdr.gdn_state_elements() * 4
        return total
    if isinstance(page, CascadeStatePage):
        hdr = page.header
        n_pos = int(page.envelope.n_pos)
        total = (
            hdr.n_attn * 2 * hdr.attn_f32_tensor_bytes(n_pos)
            + hdr.n_mamba * (hdr.conv_elements() + hdr.ssm_elements()) * 4
        )
        if hdr.last_hidden_valid:
            total += hdr.hidden * 4
        return total
    return 0


@dataclass(frozen=True)
class _FileStatIdentity:
    """POSIX stat identity capturing dev, ino, size, mtime_ns, and ctime_ns."""

    dev: int
    ino: int
    size: int
    mtime_ns: int
    ctime_ns: int


@dataclass(frozen=True)
class _BundleStatIdentity:
    """Stat identity across the page blob and optional manifest / .raw sidecars."""

    page: _FileStatIdentity
    manifest: Optional[_FileStatIdentity] = None
    raw_sidecar: Optional[_FileStatIdentity] = None


def _stat_identity_from_stat_result(st: os.stat_result) -> _FileStatIdentity:
    return _FileStatIdentity(
        dev=int(st.st_dev),
        ino=int(st.st_ino),
        size=int(st.st_size),
        mtime_ns=int(st.st_mtime_ns),
        ctime_ns=int(st.st_ctime_ns),
    )


def _stat_confined_leaf_fd(
    parent_fd: int,
    leaf: str,
    max_bytes: int,
    label: str,
    *,
    optional: bool = False,
    override_hint: Optional[str] = None,
) -> Optional[_FileStatIdentity]:
    """Stat a regular file inside pinned `parent_fd` with `follow_symlinks=False` (fail closed)."""
    if not leaf or "/" in leaf or "\\" in leaf or "\x00" in leaf or leaf in (".", ".."):
        raise MongrelKVSecurityError(f"Invalid leaf filename: {leaf!r}")
    try:
        st = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        if optional:
            return None
        raise MongrelKVSecurityError(f"MongrelKV file not found: {label}") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file: {label}"
            ) from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR, errno.EACCES):
            raise MongrelKVSecurityError(
                f"Path is not a readable regular file: {label}"
            ) from exc
        raise MongrelKVValidationError(f"Cannot stat {label}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise MongrelKVSecurityError(f"Refusing to open symlinked file: {label}")
    if not stat.S_ISREG(st.st_mode):
        raise MongrelKVSecurityError(f"Path is not a regular file: {label}")
    if st.st_size > max_bytes:
        hint = (
            _blob_limit_override_hint(st.st_size)
            if override_hint == _BLOB_LIMIT_OVERRIDE_HINT
            else override_hint
        )
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"File {label} size {st.st_size} exceeds {max_bytes}-byte ceiling",
                hint,
                required_bytes=st.st_size,
            )
        )
    return _stat_identity_from_stat_result(st)


def _stat_local_regular_file(
    path: Path,
    max_bytes: int,
    *,
    optional: bool = False,
    label: str = "file",
    override_hint: Optional[str] = None,
) -> Optional[_FileStatIdentity]:
    """Stat a local file with `follow_symlinks=False`, rejecting symlinks/non-regular/oversized."""
    try:
        st = os.stat(path, follow_symlinks=False)
    except FileNotFoundError:
        if optional:
            return None
        if label == "page":
            raise MongrelKVValidationError(
                f"MongrelKV page not found: {path}"
            ) from None
        raise MongrelKVSecurityError(f"{label} not found: {path}") from None
    except OSError as exc:
        raise MongrelKVValidationError(f"Cannot stat {path}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise MongrelKVSecurityError(f"Refusing to open symlinked {label}: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise MongrelKVSecurityError(f"Path is not a regular file: {path}")
    if st.st_size > max_bytes:
        hint = (
            _blob_limit_override_hint(st.st_size)
            if override_hint == _BLOB_LIMIT_OVERRIDE_HINT
            else override_hint
        )
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"File {path} size {st.st_size} exceeds {max_bytes}-byte ceiling",
                hint,
                required_bytes=st.st_size,
            )
        )
    return _stat_identity_from_stat_result(st)


def _read_fd_bounded_regular_with_id(
    fd: int,
    max_bytes: int,
    label: str,
    *,
    override_hint: Optional[str] = None,
) -> Tuple[bytes, Optional[_FileStatIdentity]]:
    file_id: Optional[_FileStatIdentity] = None
    try:
        st_pre = os.fstat(fd)
        if not stat.S_ISREG(st_pre.st_mode):
            raise MongrelKVSecurityError(f"Path is not a regular file: {label}")
        if st_pre.st_size > max_bytes:
            hint = (
                _blob_limit_override_hint(st_pre.st_size)
                if override_hint == _BLOB_LIMIT_OVERRIDE_HINT
                else override_hint
            )
            raise MongrelKVValidationError(
                _format_ceiling_error(
                    f"File {label} size {st_pre.st_size} exceeds {max_bytes}-byte ceiling",
                    hint,
                    required_bytes=st_pre.st_size,
                )
            )
        id_pre = _stat_identity_from_stat_result(st_pre)
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(max_bytes + 1)
            st_post = os.fstat(f.fileno())
            if stat.S_ISREG(st_post.st_mode):
                id_post = _stat_identity_from_stat_result(st_post)
                if id_pre == id_post and len(data) == id_post.size:
                    file_id = id_post
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise MongrelKVValidationError(
            _format_ceiling_error(
                f"File {label} exceeded {max_bytes}-byte ceiling during read",
                override_hint,
            )
        )
    return data, file_id


def _read_confined_leaf_fd_with_id(
    parent_fd: int,
    leaf: str,
    max_bytes: int,
    label: str,
    *,
    optional: bool = False,
    override_hint: Optional[str] = None,
) -> Tuple[Optional[bytes], Optional[_FileStatIdentity]]:
    """Read a regular file inside pinned `parent_fd` with `O_NOFOLLOW` and pre/post `fstat`."""
    if not leaf or "/" in leaf or "\\" in leaf or "\x00" in leaf or leaf in (".", ".."):
        raise MongrelKVSecurityError(f"Invalid leaf filename: {leaf!r}")
    _, _, leaf_flags = _require_posix_confinement_flags()
    try:
        fd = os.open(leaf, leaf_flags, dir_fd=parent_fd)
    except FileNotFoundError:
        if optional:
            return None, None
        raise MongrelKVSecurityError(f"MongrelKV file not found: {label}") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file: {label}"
            ) from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR, errno.EACCES):
            raise MongrelKVSecurityError(
                f"Path is not a readable regular file: {label}"
            ) from exc
        raise MongrelKVValidationError(f"Cannot open {label}: {exc}") from exc
    return _read_fd_bounded_regular_with_id(
        fd, max_bytes, label, override_hint=override_hint
    )


def _read_bounded_regular_file_with_id(
    path: Path,
    max_bytes: int,
    *,
    override_hint: Optional[str] = None,
) -> Tuple[bytes, Optional[_FileStatIdentity]]:
    """Atomically open with O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC, pre/post fstat, and bound read."""
    _, _, leaf_flags = _require_posix_confinement_flags()
    try:
        fd = os.open(str(path), leaf_flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file: {path}"
            ) from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR):
            raise MongrelKVSecurityError(f"Path is not a regular file: {path}") from exc
        raise MongrelKVValidationError(f"Cannot open {path}: {exc}") from exc
    return _read_fd_bounded_regular_with_id(
        fd, max_bytes, str(path), override_hint=override_hint
    )


def _require_mlx() -> None:
    if not _HAS_MLX or not _HAS_MLX_LM:
        raise MongrelKVCompatibilityError(
            "mlx and mlx-lm are required for native MLX prompt-cache hydration"
        )


@dataclass(frozen=True)
class MongrelKVHydrationResult:
    """Summary returned after hydrating a MongrelKV / MHSP / CHSP page into mlx_lm caches."""

    format: str
    n_tokens: int
    pos_offset: int
    populated_layers: Tuple[int, ...]
    untouched_swa_layers: Tuple[int, ...] = ()
    recurrent_layers: Tuple[int, ...] = ()
    mtp_kv_present: bool = False
    last_hidden: Optional[Any] = None
    last_h_nextn: Optional[Any] = None
    extra_metadata: Dict[str, Any] = field(default_factory=dict)


def _iter_dtype_candidate_modules(model: Any) -> List[Any]:
    """Return candidate submodules supporting raw mlx-lm models, VLMs, and model adapters."""
    candidates: List[Any] = []
    seen: set = set()

    def _add(obj: Any) -> None:
        if obj is not None and id(obj) not in seen:
            seen.add(id(obj))
            candidates.append(obj)

    for root in (
        getattr(model, "_language_model", None),
        getattr(model, "language_model", None),
        getattr(model, "_model", None),
        model,
        getattr(model, "_vlm_model", None),
    ):
        if root is None:
            continue
        for attr in ("model", "backbone"):
            sub = getattr(root, attr, None)
            if sub is not None:
                _add(sub)
                lm = getattr(sub, "language_model", None)
                _add(lm)
                _add(getattr(lm, "model", None))
        _add(root)
    return candidates


def _resolve_model_layers(model: Optional[Any]) -> Optional[Sequence[Any]]:
    """Resolve addressable transformer layers across mlx-lm LLMs, VLMs, and wrappers."""
    if model is None:
        return None
    direct = getattr(model, "layers", None)
    if direct is not None:
        return direct
    for obj in _iter_dtype_candidate_modules(model):
        layers = getattr(obj, "layers", None)
        if layers is not None:
            return layers
    return None


def _is_looped_model(model: Optional[Any]) -> bool:
    """Return True if the model or its config declares looped/recurrent-depth execution."""
    if model is None:
        return False
    candidates: List[Any] = [model]
    lm = (
        getattr(model, "_language_model", None)
        or getattr(model, "language_model", None)
        or getattr(model, "_model", None)
    )
    if lm is not None:
        candidates.append(lm)
    for root in (model, lm):
        if root is None:
            continue
        for attr in ("args", "config"):
            cfg = getattr(root, attr, None)
            if cfg is not None:
                candidates.append(cfg)
                for sub in ("text", "text_config"):
                    nested = (
                        cfg.get(sub)
                        if isinstance(cfg, Mapping)
                        else getattr(cfg, sub, None)
                    )
                    if nested is not None:
                        candidates.append(nested)
    for obj in candidates:
        for attr in ("is_looped", "looped"):
            val = obj.get(attr, False) if isinstance(obj, Mapping) else getattr(obj, attr, False)
            if val is True:
                return True
        for attr in ("loop_count", "num_loops", "recurrent_depth", "num_recurrent_steps"):
            val = obj.get(attr, None) if isinstance(obj, Mapping) else getattr(obj, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return True
        loop_obj = obj.get("loop", None) if isinstance(obj, Mapping) else getattr(obj, "loop", None)
        if loop_obj is not None and getattr(loop_obj, "active", False) is True:
            return True
    return False


def _is_diffusion_model(model: Optional[Any]) -> bool:
    """Return True if the model is a diffusion model (unsupported with MongrelKV)."""
    if model is None:
        return False
    for obj in (
        model,
        getattr(model, "_vlm_model", None),
        getattr(model, "_model", None),
    ):
        if obj is None:
            continue
        if getattr(obj, "is_text_diffusion", False) is True:
            return True
        if getattr(obj, "_diffusion_family", None) is not None:
            return True
        if getattr(obj, "diffusion_family", None) is not None:
            return True
    return False


def _concrete_layer_count(model: Any, model_layers: Sequence[Any]) -> int:
    total = len(model_layers)
    lm = (
        getattr(model, "_language_model", None)
        or getattr(model, "language_model", None)
        or getattr(model, "_model", None)
    )
    for holder in (
        model,
        getattr(model, "model", None),
        lm,
        getattr(lm, "model", None) if lm is not None else None,
    ):
        if holder is None:
            continue
        first_shared = getattr(holder, "first_kv_shared_layer_idx", None)
        if isinstance(first_shared, int) and not isinstance(first_shared, bool) and 0 < first_shared < total:
            return first_shared
    args = (
        getattr(lm, "args", None)
        or getattr(lm, "config", None)
        or getattr(model, "args", None)
        or getattr(model, "config", None)
    )
    text_args = (
        (args.get("text") or args.get("text_config") or args)
        if isinstance(args, Mapping)
        else (getattr(args, "text", None) or getattr(args, "text_config", None) or args)
    )
    shared = (
        text_args.get("num_kv_shared_layers", 0)
        if isinstance(text_args, Mapping)
        else (getattr(text_args, "num_kv_shared_layers", 0) if text_args is not None else 0)
    )
    if isinstance(shared, int) and not isinstance(shared, bool) and 0 < shared < total:
        return total - shared
    return total


def _is_mla_latent_attention(attn: Any) -> bool:
    """Return True for compressed-latent MLA attention modules caching `(c_kv, k_pe)` in KVCache."""
    if attn is None:
        return False
    kv_lora_rank = getattr(attn, "kv_lora_rank", None)
    qk_rope_head_dim = getattr(attn, "qk_rope_head_dim", None)
    if (
        isinstance(kv_lora_rank, bool)
        or not isinstance(kv_lora_rank, int)
        or kv_lora_rank <= 0
    ):
        return False
    if (
        isinstance(qk_rope_head_dim, bool)
        or not isinstance(qk_rope_head_dim, int)
        or qk_rope_head_dim < 0
    ):
        return False
    if getattr(attn, "indexer", None) is not None:
        return False
    has_latent_proj = (
        getattr(attn, "embed_q", None) is not None
        and getattr(attn, "unembed_out", None) is not None
    )
    return has_latent_proj or getattr(attn, "is_mla_latent_cache", False) is True


def _get_mla_layer_dims(attn: Any) -> Tuple[int, int]:
    """Return `(kv_lora_rank, qk_rope_head_dim)` for a validated MLA attention module."""
    if not _is_mla_latent_attention(attn):
        raise MongrelKVCompatibilityError(
            f"Attention module {type(attn).__name__} is not a supported compressed-latent MLA layer"
        )
    return int(attn.kv_lora_rank), int(attn.qk_rope_head_dim)


def _parse_manifest_mla_split(
    manifest: Optional[Mapping[str, Any]],
) -> Optional[Tuple[int, int]]:
    """Parse strict `engine_post_rope<delim>mla_<R>_<P>` from manifest position_contract (fail closed)."""
    if not isinstance(manifest, Mapping):
        return None
    pc = manifest.get("position_contract")
    if pc is None or pc == "":
        return None
    if not isinstance(pc, str):
        raise MongrelKVCompatibilityError(
            f"Malformed MLA position_contract (expected string): {pc!r}"
        )
    stripped = pc.strip()
    if not stripped:
        return None
    lower = stripped.lower()
    prefix = "engine_post_rope"
    if lower == prefix:
        return None
    if not lower.startswith(prefix):
        raise MongrelKVCompatibilityError(
            f"MLA position_contract must declare 'engine_post_rope' post-RoPE basis, got {pc!r}"
        )
    rest = stripped[len(prefix) :]
    if not rest or rest[0] not in (":", "/", ";", " "):
        raise MongrelKVCompatibilityError(
            f"Malformed MLA position_contract split declaration: {pc!r}"
        )
    suffix = rest[1:].strip()
    suffix_low = suffix.lower()
    marker = "mla_"
    if not suffix_low.startswith(marker):
        raise MongrelKVCompatibilityError(
            f"Malformed MLA position_contract split declaration: {pc!r}"
        )
    if suffix_low.find(marker, len(marker)) >= 0:
        raise MongrelKVCompatibilityError(
            f"Conflicting multiple MLA split declarations in position_contract: {pc!r}"
        )
    parts = suffix[len(marker) :].split("_")
    if (
        len(parts) != 2
        or not (1 <= len(parts[0]) <= 6)
        or not (1 <= len(parts[1]) <= 6)
        or not parts[0].isascii()
        or not parts[1].isascii()
        or not parts[0].isdigit()
        or not parts[1].isdigit()
    ):
        raise MongrelKVCompatibilityError(
            f"Malformed MLA position_contract split declaration: {pc!r}"
        )
    r_val, p_val = int(parts[0]), int(parts[1])
    if r_val <= 0:
        raise MongrelKVCompatibilityError(
            f"Invalid MLA kv_lora_rank in position_contract: {pc!r}"
        )
    return r_val, p_val


def _validate_mla_layer_split(
    lid: int,
    *,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    layer_head_dim: int,
    layer_quant: Any,
    manifest: Optional[Mapping[str, Any]] = None,
) -> None:
    """Enforce fail-closed MLA `(kv_lora_rank, qk_rope_head_dim)` split compatibility."""
    exp_mla_hd = kv_lora_rank + qk_rope_head_dim
    if int(layer_head_dim) != exp_mla_hd:
        raise MongrelKVCompatibilityError(
            f"MKKV generic_mla layer {lid} head_dim={layer_head_dim} != "
            f"model kv_lora_rank+qk_rope_head_dim ({kv_lora_rank}+{qk_rope_head_dim}={exp_mla_hd})"
        )
    declared_split = _parse_manifest_mla_split(manifest)
    if layer_quant == KvQuantKind.MLA_INT4_G32_FWHT_B512:
        if (
            kv_lora_rank != MLA_B512_ROT_DIM
            or qk_rope_head_dim != (MLA_B512_HEAD_DIM - MLA_B512_ROT_DIM)
        ):
            raise MongrelKVCompatibilityError(
                f"MKKV generic_mla layer {lid} quant mla_int4_g32_fwht_b512 requires exact "
                f"(kv_lora_rank=512, qk_rope_head_dim=64), got ({kv_lora_rank}, {qk_rope_head_dim})"
            )
        if declared_split is not None and declared_split != (
            kv_lora_rank,
            qk_rope_head_dim,
        ):
            raise MongrelKVCompatibilityError(
                f"MKKV generic_mla layer {lid} manifest split {declared_split} != "
                f"model (kv_lora_rank={kv_lora_rank}, qk_rope_head_dim={qk_rope_head_dim})"
            )
        return
    if declared_split is None:
        raise MongrelKVCompatibilityError(
            f"MKKV generic_mla layer {lid} requires explicit manifest "
            f"position_contract='engine_post_rope:mla_{kv_lora_rank}_{qk_rope_head_dim}' "
            "to prevent cross-split (c_kv/k_pe) corruption"
        )
    if declared_split != (kv_lora_rank, qk_rope_head_dim):
        raise MongrelKVCompatibilityError(
            f"MKKV generic_mla layer {lid} manifest split {declared_split} != "
            f"model (kv_lora_rank={kv_lora_rank}, qk_rope_head_dim={qk_rope_head_dim})"
        )


def _classify_model_layer(ml: Any) -> str:
    bt = getattr(ml, "block_type", None)
    if isinstance(bt, str):
        bt = bt.lower()
    if bt == "m" or getattr(ml, "mamba", None) is not None:
        return "mamba2"
    if bt in ("e", "-"):
        return "other"
    ltype = getattr(ml, "layer_type", None)
    if ltype == "linear_attention" or getattr(ml, "linear_attn", None) is not None:
        return "gdn"
    attn = getattr(ml, "self_attn", None) or getattr(ml, "mixer", None)
    if attn is not None and getattr(attn, "kv_lora_rank", None) is not None:
        return "mla_attention" if _is_mla_latent_attention(attn) else "other"
    if attn is not None and getattr(attn, "compressor", None) is not None:
        return "other"
    if bt in ("*", "a"):
        return "full_attention"
    if ltype == "sliding_attention":
        return "sliding_attention"
    if ltype == "full_attention":
        return "full_attention"
    if attn is None:
        return "other"
    if not hasattr(attn, "n_kv_heads") and not hasattr(attn, "num_key_value_heads"):
        if any(
            hasattr(attn, attr)
            for attr in ("conv1d", "ssm_state_size", "A_log", "dt_bias")
        ):
            return "mamba2"
        return "other"
    if getattr(attn, "is_sliding", False):
        return "sliding_attention"
    return "full_attention"


def _make_model_prompt_cache(
    model: Any, max_kv_size: Optional[int] = None
) -> List[Any]:
    """Allocate a prompt cache for an mlx-lm LLM, VLM, or model adapter."""
    if max_kv_size is None:
        if hasattr(model, "make_cache") and callable(model.make_cache):
            return list(model.make_cache())
        lm = (
            getattr(model, "_language_model", None)
            or getattr(model, "language_model", None)
            or getattr(model, "_model", None)
        )
        if lm is not None and hasattr(lm, "make_cache") and callable(lm.make_cache):
            return list(lm.make_cache())
    if hasattr(model, "make_cache") or hasattr(model, "layers"):
        return list(make_prompt_cache(model, max_kv_size=max_kv_size))
    lm = (
        getattr(model, "_language_model", None)
        or getattr(model, "language_model", None)
        or getattr(model, "_model", None)
    )
    if lm is not None:
        return list(make_prompt_cache(lm, max_kv_size=max_kv_size))
    return list(make_prompt_cache(model, max_kv_size=max_kv_size))


def _eval_cache_states(cache: Sequence[Any]) -> None:
    arrays: List[Any] = []

    def _collect(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, mx.array):
            arrays.append(item)
            return
        if _is_cache_list(item):
            for child in getattr(item, "caches", ()):
                _collect(child)
            return
        state = getattr(item, "state", None)
        if state is not None:
            _collect(state)
            return
        if isinstance(item, (list, tuple)):
            for child in item:
                _collect(child)

    for entry in cache:
        _collect(entry)
    if arrays:
        mx.eval(*arrays)


def _infer_model_dtype(model: Optional[Any]) -> Any:
    """Infer activation/KV floating dtype from model embeddings (incl. quantized scales) or norm weights."""
    if not _HAS_MLX:
        return np.float32
    if model is None:
        return mx.float32
    float_dtypes = (mx.float32, mx.float16, mx.bfloat16)
    for obj in _iter_dtype_candidate_modules(model):
        for emb_name in ("embed_tokens", "embeddings"):
            emb = getattr(obj, emb_name, None)
            if emb is None:
                continue
            # QuantizedEmbedding packs weights as uint32; scales carries compute dtype.
            for param_name in ("scales", "weight"):
                w = getattr(emb, param_name, None)
                if isinstance(w, mx.array) and w.dtype in float_dtypes:
                    return w.dtype
        norm = getattr(obj, "norm", None) or getattr(obj, "norm_f", None)
        w = getattr(norm, "weight", None)
        if isinstance(w, mx.array) and w.dtype in float_dtypes:
            return w.dtype
    layers = _resolve_model_layers(model)
    if layers:
        for norm_attr in ("input_layernorm", "post_attention_layernorm"):
            w = getattr(getattr(layers[0], norm_attr, None), "weight", None)
            if isinstance(w, mx.array) and w.dtype in float_dtypes:
                return w.dtype
    return mx.float32


def _infer_layer_rope_params(
    model: Any, layer_idx: int, head_dim: int
) -> Tuple[int, float, str, float]:
    """Extract `(rope_dim, rope_base, rope_type, freq_scale)` for a model attention layer (fail closed)."""
    layers = _resolve_model_layers(model)
    if layers is None or layer_idx >= len(layers):
        raise MongrelKVCompatibilityError(
            f"Cannot resolve RoPE parameters for layer {layer_idx}"
        )
    layer = layers[layer_idx]
    attn = getattr(layer, "self_attn", None) or getattr(layer, "mixer", None)
    if attn is None:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} has no attention module for RoPE rebasing"
        )
    if getattr(attn, "k_norm_after_rope", False) or getattr(
        attn, "has_k_norm_after_rope", False
    ):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} applies K-norm after RoPE; non-zero delta_pos is unsupported"
        )
    rope = getattr(attn, "rope", None)
    lm = (
        getattr(model, "_language_model", None)
        or getattr(model, "language_model", None)
        or getattr(model, "_model", None)
    )
    cfg = (
        getattr(attn, "config", None)
        or getattr(attn, "args", None)
        or getattr(lm, "config", None)
        or getattr(lm, "args", None)
        or getattr(getattr(model, "args", None), "text_config", None)
        or getattr(model, "args", None)
        or getattr(model, "config", None)
    )
    is_sliding = getattr(attn, "is_sliding", False)

    def _extract_layer_rope_cfg() -> Optional[Dict[str, Any]]:
        if cfg is None:
            return None
        rp_map = (
            cfg.get("rope_parameters")
            if isinstance(cfg, Mapping)
            else getattr(cfg, "rope_parameters", None)
        )
        if isinstance(rp_map, dict):
            key = "sliding_attention" if is_sliding else "full_attention"
            if key in rp_map and isinstance(rp_map[key], dict):
                return rp_map[key]
            if "full_attention" not in rp_map and "sliding_attention" not in rp_map:
                return rp_map
        rs = (
            cfg.get("rope_scaling")
            if isinstance(cfg, Mapping)
            else getattr(cfg, "rope_scaling", None)
        )
        if isinstance(rs, dict):
            return rs
        return None

    rp = _extract_layer_rope_cfg()
    if rope is None:
        # Only treat missing rope module as NoPE when config explicitly declares rotary width 0.
        if rp is not None and float(rp.get("partial_rotary_factor", 1.0)) == 0.0:
            return 0, 10000.0, "none", 1.0
        if (
            cfg is not None
            and getattr(cfg, "partial_rotary_factor", None) is not None
            and float(getattr(cfg, "partial_rotary_factor")) == 0.0
        ):
            return 0, 10000.0, "none", 1.0
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} has no RoPE module and does not explicitly declare NoPE"
        )

    if rp is not None:
        rtype = str(rp.get("type") or rp.get("rope_type") or "default").lower()
        if (
            float(rp.get("ext_factor", 0.0)) != 0.0
            or float(rp.get("mscale", 1.0)) != 1.0
            or float(rp.get("mscale_all_dim", 1.0)) != 1.0
            or rp.get("beta_fast") is not None
            or rp.get("beta_slow") is not None
        ):
            raise MongrelKVCompatibilityError(
                f"Non-zero delta_pos is unsupported for extended YaRN/mscale RoPE config on layer {layer_idx}"
            )
        default_theta = (
            float(getattr(cfg, "rope_theta", 10000.0)) if cfg is not None else 10000.0
        )
        default_prf = (
            float(getattr(cfg, "partial_rotary_factor", 1.0))
            if cfg is not None
            else 1.0
        )
        base = float(rp.get("rope_theta", default_theta))
        prf = float(rp.get("partial_rotary_factor", default_prf))
        raw_rdim = head_dim * prf
        rdim = int(round(raw_rdim))
        if abs(raw_rdim - rdim) > 1e-9 or rdim < 0 or rdim > head_dim or rdim % 2 != 0:
            raise MongrelKVCompatibilityError(
                f"Layer {layer_idx} partial_rotary_factor={prf} yields invalid rope_dim={raw_rdim} for head_dim={head_dim}"
            )
        factor = float(rp.get("factor", 1.0))
        if not np.isfinite(factor) or factor <= 0.0:
            raise MongrelKVCompatibilityError(
                f"Layer {layer_idx} has invalid non-positive RoPE factor {factor}"
            )
        if rtype == "proportional":
            return rdim, base, "proportional", 1.0 / factor
        if rtype in ("default", "linear"):
            if rtype == "default" and factor != 1.0:
                raise MongrelKVCompatibilityError(
                    f"Layer {layer_idx} has unsupported default RoPE factor {factor} != 1.0"
                )
            traditional = bool(
                getattr(rope, "traditional", getattr(cfg, "rope_traditional", False))
            )
            freq_scale = (1.0 / factor) if rtype == "linear" else 1.0
            return (
                rdim,
                base,
                "traditional" if traditional else "neox",
                freq_scale,
            )
        raise MongrelKVCompatibilityError(
            f"Non-zero delta_pos is unsupported for RoPE type {rtype!r}"
        )

    rope_cls = type(rope).__name__
    if rope_cls == "ProportionalRoPE":
        freqs = np.asarray(rope._freqs, dtype=np.float64)
        finite_count = int(np.sum(np.isfinite(freqs)))
        if finite_count == 0:
            return 0, 10000.0, "none", 1.0
        factor = float(freqs[0])
        if not np.isfinite(factor) or factor <= 0.0:
            raise MongrelKVCompatibilityError(
                f"Layer {layer_idx} ProportionalRoPE has invalid frequency factor {factor}"
            )
        if finite_count > 1:
            ratio = float(freqs[1]) / factor
            base = ratio ** (float(rope.dims) / 2.0)
        else:
            base = 1_000_000.0
        return finite_count * 2, base, "proportional", 1.0 / factor
    if rope_cls == "RoPE":
        traditional = bool(getattr(rope, "traditional", False))
        base = float(getattr(rope, "base", 10000.0))
        scale = float(getattr(rope, "scale", 1.0))
        if not np.isfinite(scale) or scale <= 0.0:
            raise MongrelKVCompatibilityError(
                f"Layer {layer_idx} RoPE has invalid non-positive scale {scale}"
            )
        return (
            int(rope.dims),
            base,
            "traditional" if traditional else "neox",
            scale,
        )
    raise MongrelKVCompatibilityError(
        f"Non-zero delta_pos is unsupported for RoPE class {rope_cls!r}"
    )


def _cast_mx_lazy(arr_f32: np.ndarray, dtype: Any) -> Any:
    mx_arr = mx.array(arr_f32, dtype=mx.float32)
    if dtype != mx.float32:
        mx_arr = mx_arr.astype(dtype)
    return mx_arr


# ---------------------------------------------------------------------------
# Compiled shapeless MLX dequantization kernels (with NumPy fallback) & warmup
# ---------------------------------------------------------------------------


if _HAS_MLX:

    def _mx_dequant_int8_g32_impl(q: Any, s_u16: Any, s_f16: Any) -> Tuple[Any, Any]:
        m_sign = mx.array(0x8000, dtype=mx.uint16)
        m_exp = mx.array(0x7C00, dtype=mx.uint16)
        zero_u16 = mx.array(0, dtype=mx.uint16)
        zero_i8 = mx.array(0, dtype=mx.int8)
        min_i8 = mx.array(-128, dtype=mx.int8)
        bad_scale = mx.any(
            ((s_u16 & m_sign) != zero_u16) | ((s_u16 & m_exp) == m_exp)
        )
        bad_q = mx.any(q == min_i8)
        bad_z = mx.any((s_u16 == zero_u16) & (q != zero_i8))
        ok = ~(bad_scale | bad_q | bad_z)
        out = q.astype(mx.float32) * s_f16.astype(mx.float32)
        return out, ok

    def _mx_dequant_int4_g32_impl(
        packed: Any, s_u16: Any, s_f16: Any
    ) -> Tuple[Any, Any]:
        m_sign = mx.array(0x8000, dtype=mx.uint16)
        m_exp = mx.array(0x7C00, dtype=mx.uint16)
        zero_u16 = mx.array(0, dtype=mx.uint16)
        zero_u8 = mx.array(0, dtype=mx.uint8)
        xor_mask = mx.array(0x88, dtype=mx.uint8)
        m_lo = mx.array(0x0F, dtype=mx.uint8)
        s_hi = mx.array(4, dtype=mx.uint8)
        eight_i8 = mx.array(8, dtype=mx.int8)
        bad_scale = mx.any(
            ((s_u16 & m_sign) != zero_u16) | ((s_u16 & m_exp) == m_exp)
        )
        bad_z = mx.any((s_u16 == zero_u16) & (packed != zero_u8))
        u = mx.bitwise_xor(packed, xor_mask)
        lo = (u & m_lo).astype(mx.int8) - eight_i8
        hi = (u >> s_hi).astype(mx.int8) - eight_i8
        q = mx.stack([lo, hi], axis=-1).reshape(-1, 32)
        out = q.astype(mx.float32) * s_f16.astype(mx.float32)
        return out, ~(bad_scale | bad_z)

    def _mx_dequant_q8_0_impl(q: Any, s_u16: Any, s_f16: Any) -> Tuple[Any, Any]:
        m_exp = mx.array(0x7C00, dtype=mx.uint16)
        bad_scale = mx.any((s_u16 & m_exp) == m_exp)
        out = q.astype(mx.float32) * s_f16.astype(mx.float32)
        return out, ~bad_scale

    def _mx_dequant_bf16_impl(u16: Any, bf16: Any) -> Tuple[Any, Any]:
        m_exp = mx.array(0x7F80, dtype=mx.uint16)
        bad = mx.any((u16 & m_exp) == m_exp)
        return bf16.astype(mx.float32), ~bad

    _mx_dequant_int8_g32 = mx.compile(_mx_dequant_int8_g32_impl, shapeless=True)
    _mx_dequant_int4_g32 = mx.compile(_mx_dequant_int4_g32_impl, shapeless=True)
    _mx_dequant_q8_0 = mx.compile(_mx_dequant_q8_0_impl, shapeless=True)
    _mx_dequant_bf16 = mx.compile(_mx_dequant_bf16_impl, shapeless=True)
else:  # pragma: no cover
    _mx_dequant_int8_g32 = None
    _mx_dequant_int4_g32 = None
    _mx_dequant_q8_0 = None
    _mx_dequant_bf16 = None

_WARMUP_LOCK = threading.Lock()
_WARMED_DTYPES: set = set()


def warmup_mongrelkv_mlx(
    *,
    dtypes: Optional[Sequence[Any]] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Warm up compiled MLX dequantization kernels on tiny synthetic shapes at startup (Issue 11).

    Prevents first-request Metal/MLX JIT compilation latency spikes on Req 0.
    Cleanly returns a no-op status dict when `mlx` is unavailable on non-Apple CPU hosts.
    """
    if not _HAS_MLX:
        return {
            "mlx_available": False,
            "warmed": False,
            "dtypes": [],
            "kernels": [],
        }
    target_dtypes = (
        tuple(dtypes)
        if dtypes is not None
        else (mx.bfloat16, mx.float16, mx.float32)
    )
    dtype_labels = [str(dt) for dt in target_dtypes]
    with _WARMUP_LOCK:
        if not force and all(lbl in _WARMED_DTYPES for lbl in dtype_labels):
            return {
                "mlx_available": True,
                "warmed": False,
                "already_warmed": True,
                "dtypes": dtype_labels,
                "kernels": [
                    "int8_g32",
                    "int4_g32",
                    "q8_0",
                    "bf16",
                    "recurrent_int8_g32_tail",
                ],
            }
        q_full = mx.zeros((1, 32), dtype=mx.int8)
        q_tail = mx.zeros((1, 5), dtype=mx.int8)
        p_full = mx.zeros((1, 16), dtype=mx.uint8)
        s_u16 = mx.full((1, 1), 0x3C00, dtype=mx.uint16)
        s_f16 = s_u16.view(mx.float16)
        bf_u16 = mx.full((1, 32), 0x3F80, dtype=mx.uint16)
        bf_arr = bf_u16.view(mx.bfloat16)
        o_i8, ok_i8 = _mx_dequant_int8_g32(q_full, s_u16, s_f16)
        o_i8t, ok_i8t = _mx_dequant_int8_g32(q_tail, s_u16, s_f16)
        o_i4, ok_i4 = _mx_dequant_int4_g32(p_full, s_u16, s_f16)
        o_q8, ok_q8 = _mx_dequant_q8_0(q_full, s_u16, s_f16)
        o_bf, ok_bf = _mx_dequant_bf16(bf_u16, bf_arr)
        evals: List[Any] = [
            o_i8,
            ok_i8,
            o_i8t,
            ok_i8t,
            o_i4,
            ok_i4,
            o_q8,
            ok_q8,
            o_bf,
            ok_bf,
        ]
        for dt in target_dtypes:
            if dt != mx.float32:
                evals.append(o_i8.astype(dt))
                evals.append(o_i4.astype(dt))
                evals.append(o_q8.astype(dt))
            if dt != mx.bfloat16:
                evals.append(bf_arr.astype(dt))
        mx.eval(*evals)
        _WARMED_DTYPES.update(dtype_labels)
    return {
        "mlx_available": True,
        "warmed": True,
        "already_warmed": False,
        "dtypes": dtype_labels,
        "kernels": [
            "int8_g32",
            "int4_g32",
            "q8_0",
            "bf16",
            "recurrent_int8_g32_tail",
        ],
    }


def _stage_bf16_wire_mx(
    raw_bytes: Union[bytes, memoryview],
    shape_thd: Tuple[int, int, int],
    dtype: Any,
    *,
    token_start: int = 0,
    token_count: Optional[int] = None,
) -> Tuple[Any, bool]:
    n_tok, n_h, hd = shape_thd
    expected_bytes = n_tok * n_h * hd * 2
    if len(raw_bytes) != expected_bytes:
        raise MongrelKVValidationError(
            f"MKKV BF16 buffer length ({len(raw_bytes)}) != expected {expected_bytes}"
        )
    load_tok = (n_tok - token_start) if token_count is None else token_count
    u16_full = np.frombuffer(raw_bytes, dtype="<u2").reshape(shape_thd)
    u16 = u16_full[token_start : token_start + load_tok]
    if np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise MongrelKVValidationError(
            f"Casting MongrelKV tensor to {dtype} produced non-finite value"
        )
    u16_bhtd = np.ascontiguousarray(u16.transpose(1, 0, 2))[None, ...]
    mx_arr = mx.array(u16_bhtd).view(mx.bfloat16)
    if dtype != mx.bfloat16:
        mx_arr = mx_arr.astype(dtype)
    # Only narrowing BF16 -> FP16 can overflow to Inf; BF16 -> BF16/FP32 is guaranteed finite.
    return mx_arr, (dtype == mx.float16)


def _stage_mkkv_quant_wire_mx(
    raw_data: Union[bytes, memoryview],
    raw_scales: Union[bytes, memoryview],
    quant: KvQuantKind,
    shape_thd: Tuple[int, int, int],
    dtype: Any,
    *,
    token_start: int = 0,
    token_count: Optional[int] = None,
    bool_checks: Optional[List[Any]] = None,
) -> Tuple[Any, bool]:
    """Dequantize MKKV BF16 / INT8_G32 / INT4_G32 wire bytes directly via MLX ops (zero CPU FP32)."""
    if quant == KvQuantKind.BF16:
        return _stage_bf16_wire_mx(
            raw_data,
            shape_thd,
            dtype,
            token_start=token_start,
            token_count=token_count,
        )
    n_tok, n_h, hd = shape_thd
    load_tok = (n_tok - token_start) if token_count is None else token_count
    row_el = n_h * hd
    g_per_row = row_el // 32
    s_start = token_start * g_per_row * 2
    s_end = (token_start + load_tok) * g_per_row * 2
    n_groups = load_tok * g_per_row
    s_u16_np = np.frombuffer(
        raw_scales[s_start:s_end], dtype="<u2"
    ).reshape(n_groups, 1)
    s_u16_mx = mx.array(s_u16_np)
    s_f16_mx = s_u16_mx.view(mx.float16)

    if quant == KvQuantKind.INT8_G32:
        d_start = token_start * row_el
        d_end = (token_start + load_tok) * row_el
        q_mx = mx.array(
            np.frombuffer(raw_data[d_start:d_end], dtype=np.int8).reshape(n_groups, 32)
        )
        out_f32, ok_canon = _mx_dequant_int8_g32(q_mx, s_u16_mx, s_f16_mx)
    elif quant == KvQuantKind.INT4_G32:
        d_start = (token_start * row_el) // 2
        d_end = ((token_start + load_tok) * row_el) // 2
        p_mx = mx.array(
            np.frombuffer(raw_data[d_start:d_end], dtype=np.uint8).reshape(
                n_groups, 16
            )
        )
        out_f32, ok_canon = _mx_dequant_int4_g32(p_mx, s_u16_mx, s_f16_mx)
    else:
        raise MongrelKVValidationError(f"Unsupported MKKV quant kind {quant!r}")

    if bool_checks is not None:
        bool_checks.append(ok_canon)
    out_bhtd = mx.transpose(out_f32.reshape(load_tok, n_h, hd), (1, 0, 2))[None, ...]
    if dtype != mx.float32:
        out_bhtd = out_bhtd.astype(dtype)
    return out_bhtd, True


def _stage_hybrid_kv_mx(
    raw_bytes: Union[bytes, memoryview],
    kv_type: int,
    shape_thd: Tuple[int, int, int],
    dtype: Any,
    *,
    bool_checks: Optional[List[Any]] = None,
) -> Tuple[Any, bool]:
    n_pos, n_h, hd = shape_thd
    if int(kv_type) == 0:
        expected_bytes = n_pos * n_h * hd * 2
        if len(raw_bytes) != expected_bytes:
            raise MongrelKVValidationError(
                f"Hybrid F16 KV buffer length ({len(raw_bytes)}) != expected {expected_bytes}"
            )
        u16 = np.frombuffer(raw_bytes, dtype="<u2").reshape(shape_thd)
        if np.any((u16 & np.uint16(0x7C00)) == np.uint16(0x7C00)):
            raise MongrelKVValidationError(
                f"Casting MongrelKV tensor to {dtype} produced non-finite value"
            )
        u16_bhtd = np.ascontiguousarray(u16.transpose(1, 0, 2))[None, ...]
        mx_arr = mx.array(u16_bhtd).view(mx.float16)
        if dtype != mx.float16:
            mx_arr = mx_arr.astype(dtype)
        # Finite F16 widened to F16/BF16/FP32 can never overflow.
        return mx_arr, False
    if int(kv_type) != 1:
        raise MongrelKVValidationError(f"Unsupported hybrid kv_type {kv_type}")
    if hd % 32 != 0:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV head_dim ({hd}) must be a multiple of 32"
        )
    n_blocks = n_pos * n_h * (hd // 32)
    exp_bytes = n_blocks * 34
    if len(raw_bytes) != exp_bytes:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV length {len(raw_bytes)} != expected {exp_bytes}"
        )
    if _HAS_MLX:
        buf = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 34)
        s_u16_mx = mx.array(
            np.ascontiguousarray(buf[:, :2]).view("<u2").reshape(n_blocks, 1)
        )
        s_f16_mx = s_u16_mx.view(mx.float16)
        q_mx = mx.array(np.ascontiguousarray(buf[:, 2:]).view(np.int8))
        out_f32, ok_scale = _mx_dequant_q8_0(q_mx, s_u16_mx, s_f16_mx)
        if bool_checks is not None:
            bool_checks.append(ok_scale)
        out_bhtd = mx.transpose(out_f32.reshape(n_pos, n_h, hd), (1, 0, 2))[None, ...]
        if dtype != mx.float32:
            out_bhtd = out_bhtd.astype(dtype)
        return out_bhtd, True
    arr_f32 = decode_hybrid_kv_tensor(raw_bytes, kv_type, shape_thd)
    return _cast_mx_lazy(np.transpose(arr_f32, (1, 0, 2))[None, ...], dtype), True


def _stage_recurrent_state_mx(
    raw_bytes: Union[bytes, bytearray, memoryview],
    shape: Tuple[int, ...],
    quant: HybridRecurrentQuant,
    *,
    bool_checks: Optional[List[Any]] = None,
) -> Any:
    """Dequantize MHSP/CHSP recurrent state wire bytes directly into FP32 `[1, *shape]` via MLX ops."""
    n_el = 1
    for dim in shape:
        n_el *= int(dim)
    exp_len = quant.encoded_byte_len(n_el, "recurrent state")
    if len(raw_bytes) != exp_len:
        raise MongrelKVValidationError(
            f"recurrent state length {len(raw_bytes)} != expected {exp_len} for {quant.label}"
        )
    if not _HAS_MLX:
        arr = dequantize_recurrent_state(raw_bytes, n_el, quant).reshape(1, *shape)
        return arr
    if n_el == 0:
        return mx.zeros((1, *shape), dtype=mx.float32)
    if quant == HybridRecurrentQuant.FP32:
        u32_mx = mx.array(np.frombuffer(raw_bytes, dtype="<u4"))
        f32_mx = u32_mx.view(mx.float32).reshape(1, *shape)
        if bool_checks is not None:
            bool_checks.append(mx.all(mx.isfinite(f32_mx)))
        return f32_mx
    if quant == HybridRecurrentQuant.BF16:
        u16_mx = mx.array(np.frombuffer(raw_bytes, dtype="<u2"))
        bf16_mx = u16_mx.view(mx.bfloat16)
        out_f32, ok_bf = _mx_dequant_bf16(u16_mx, bf16_mx)
        if bool_checks is not None:
            bool_checks.append(ok_bf)
        return out_f32.reshape(1, *shape)
    if quant != HybridRecurrentQuant.INT8_G32:
        raise MongrelKVValidationError(f"Unsupported recurrent quant {quant!r}")

    n_full = n_el // HYBRID_RECURRENT_GROUP_SIZE
    tail = n_el % HYBRID_RECURRENT_GROUP_SIZE
    parts: List[Any] = []
    cursor = 0
    if n_full > 0:
        full_bytes = n_full * (2 + HYBRID_RECURRENT_GROUP_SIZE)
        buf = np.frombuffer(raw_bytes, dtype=np.uint8, count=full_bytes, offset=0).reshape(
            n_full, 2 + HYBRID_RECURRENT_GROUP_SIZE
        )
        s_u16_mx = mx.array(
            np.ascontiguousarray(buf[:, :2]).view("<u2").reshape(n_full, 1)
        )
        s_f16_mx = s_u16_mx.view(mx.float16)
        q_mx = mx.array(np.ascontiguousarray(buf[:, 2:]).view(np.int8))
        dec_full, ok_full = _mx_dequant_int8_g32(q_mx, s_u16_mx, s_f16_mx)
        if bool_checks is not None:
            bool_checks.append(ok_full)
        parts.append(dec_full.reshape(-1))
        cursor = full_bytes
    if tail > 0:
        s_u16_t = mx.array(
            np.frombuffer(raw_bytes, dtype="<u2", count=1, offset=cursor).reshape(1, 1)
        )
        s_f16_t = s_u16_t.view(mx.float16)
        q_t = mx.array(
            np.frombuffer(
                raw_bytes, dtype=np.int8, count=tail, offset=cursor + 2
            ).reshape(1, tail)
        )
        dec_tail, ok_tail = _mx_dequant_int8_g32(q_t, s_u16_t, s_f16_t)
        if bool_checks is not None:
            bool_checks.append(ok_tail)
        parts.append(dec_tail.reshape(-1))
    flat = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
    return flat.reshape(1, *shape)


def _eval_and_verify_finite_mx(
    eval_arrays: Sequence[Any],
    check_arrays: Sequence[Any],
    dtype: Any,
    *,
    bool_checks: Sequence[Any] = (),
) -> None:
    if not eval_arrays and not check_arrays and not bool_checks:
        return
    preds: List[Any] = [mx.all(mx.isfinite(a)) for a in check_arrays]
    preds.extend(bool_checks)
    if preds:
        all_ok = mx.all(mx.stack(preds))
        mx.eval(*eval_arrays, all_ok)
        if not bool(all_ok.item()):
            raise MongrelKVValidationError(
                f"Staging/casting MongrelKV tensor to {dtype} failed finiteness or canonical validation"
            )
    else:
        mx.eval(*eval_arrays)


# ---------------------------------------------------------------------------
# Bounded LRU caches: TOCTOU-safe digest cache, opt-in immutable cache,
# and tenant-isolated hydrated MLX array cache (Issues 6, 7 & F5)
# ---------------------------------------------------------------------------


class _BoundedLruCache:
    """Thread-safe bounded LRU cache enforcing both entry-count and byte caps."""

    def __init__(self, max_entries: int, max_bytes: int) -> None:
        if isinstance(max_entries, bool) or max_entries < 0:
            raise MongrelKVValidationError("max_entries must be an int >= 0")
        if isinstance(max_bytes, bool) or max_bytes < 0:
            raise MongrelKVValidationError("max_bytes must be an int >= 0")
        self._max_entries = int(max_entries)
        self._max_bytes = int(max_bytes)
        self._lock = threading.RLock()
        self._entries: "OrderedDict[Any, Tuple[Any, int]]" = OrderedDict()
        self._total_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "resident_bytes": self._total_bytes,
                "max_entries": self._max_entries,
                "max_bytes": self._max_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
            }

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(self, key: Any) -> Optional[Any]:
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self._misses += 1
                return None
            self._hits += 1
            self._entries.move_to_end(key)
            return item[0]

    def put(self, key: Any, value: Any, nbytes: int) -> bool:
        size = max(0, int(nbytes))
        with self._lock:
            if self._max_entries <= 0 or self._max_bytes <= 0 or size > self._max_bytes:
                return False
            existing = self._entries.pop(key, None)
            if existing is not None:
                self._total_bytes -= existing[1]
            while self._entries and (
                len(self._entries) >= self._max_entries
                or self._total_bytes + size > self._max_bytes
            ):
                _, (_, old_sz) = self._entries.popitem(last=False)
                self._total_bytes -= old_sz
                self._evictions += 1
            self._entries[key] = (value, size)
            self._total_bytes += size
            return True

    def contains(self, key: Any) -> bool:
        with self._lock:
            return key in self._entries

    def has_matching(self, predicate: Callable[[Any], bool]) -> bool:
        with self._lock:
            return any(predicate(k) for k in self._entries.keys())

    def get_matching_items(
        self, predicate: Callable[[Any, Any], bool]
    ) -> List[Tuple[Any, Any]]:
        with self._lock:
            # Return matches in MRU-first order so the most recently recorded source is tried first.
            return [
                (k, v)
                for k, (v, _) in reversed(self._entries.items())
                if predicate(k, v)
            ]

    def delete(self, key: Any) -> bool:
        with self._lock:
            existing = self._entries.pop(key, None)
            if existing is None:
                return False
            self._total_bytes -= existing[1]
            return True

    def delete_matching(self, predicate: Callable[[Any], bool]) -> int:
        with self._lock:
            keys = [k for k in self._entries.keys() if predicate(k)]
            for k in keys:
                existing = self._entries.pop(k, None)
                if existing is not None:
                    self._total_bytes -= existing[1]
            return len(keys)

    def delete_matching_items(self, predicate: Callable[[Any, Any], bool]) -> int:
        with self._lock:
            keys = [k for k, (v, _) in self._entries.items() if predicate(k, v)]
            for k in keys:
                existing = self._entries.pop(k, None)
                if existing is not None:
                    self._total_bytes -= existing[1]
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0


def _estimate_mlx_arrays_bytes(arrays: Sequence[Any]) -> int:
    """Accurate unique-object byte accounting across staged MLX / NumPy arrays (F5)."""
    seen: set = set()
    total = 0
    for arr in arrays:
        if arr is None:
            continue
        oid = id(arr)
        if oid in seen:
            continue
        seen.add(oid)
        nb = getattr(arr, "nbytes", None)
        if isinstance(nb, int):
            total += nb
    return total


@dataclass(frozen=True)
class _VerifiedPageSummary:
    """Compact metadata-only verification summary (zero FP32 tensors, packed 4B/tok tok_hist)."""

    page_metadata: ParsedPage
    sha256: str
    crc32: int
    nbytes: int
    manifest: Optional[Dict[str, Any]]
    manifest_sha256: str
    raw_sha256: str
    source_path: Optional[Path]
    mhsp_tok_hist_le32: Optional[bytes]
    memory_bytes: int

    def to_loaded_page(self, page: Optional[ParsedPage] = None) -> LoadedMongrelKVPage:
        return LoadedMongrelKVPage(
            page=self.page_metadata if page is None else page,
            sha256=self.sha256,
            crc32=self.crc32,
            nbytes=self.nbytes,
            manifest=copy.deepcopy(self.manifest),
            source_path=self.source_path,
        )

    def matches_prompt_tokens(self, prompt_token_ids: Sequence[int]) -> bool:
        if self.mhsp_tok_hist_le32 is None:
            return True
        return match_tok_hist_prefix_le32(self.mhsp_tok_hist_le32, prompt_token_ids)


@dataclass(frozen=True)
class _HydratedMlxPage:
    """Immutable, pre-evaluated MLX arrays cached per-tenant for zero-dequant repeated hydration."""

    format: str
    n_tokens: int
    memory_bytes: int
    mkkv_layers: Optional[Tuple[Tuple[int, Any, Any], ...]] = None
    mkkv_meta: Optional[Dict[str, Any]] = None
    mkkv_has_local_layers: bool = False
    mkkv_scope: Optional[str] = None
    mhsp_qsa: Optional[
        Tuple[Tuple[int, Any, Any, Optional[Tuple[Any, Any]]], ...]
    ] = None
    mhsp_gdn: Optional[
        Tuple[Tuple[int, Any, Any, Optional[Any], Optional[Any]], ...]
    ] = None
    mhsp_mtp_kv_present: bool = False
    mhsp_last_h_nextn: Optional[Any] = None
    mhsp_meta: Optional[Dict[str, Any]] = None
    chsp_mamba: Optional[Tuple[Tuple[int, Any, Any], ...]] = None
    chsp_attn: Optional[Tuple[Tuple[int, Any, Any], ...]] = None
    chsp_last_hidden: Optional[Any] = None
    chsp_meta: Optional[Dict[str, Any]] = None


def _compute_policy_digest(
    *,
    hmac_key: Optional[Union[bytes, str]],
    require_manifest: bool,
    require_checksum: bool,
    require_system_prompt_sha256: bool,
    require_base_fingerprint: bool,
    require_complete_hybrid_contract: bool,
    strict_bolt_geometry: bool,
) -> str:
    h = hashlib.sha256()
    h.update(b"mongrelkv_mlx:policy_v1:")
    if hmac_key is not None:
        kb = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else bytes(hmac_key)
        h.update(b"1:")
        h.update(hashlib.sha256(kb).digest())
    else:
        h.update(b"0:")
    flags = (
        (1 if require_manifest else 0)
        | (2 if require_checksum else 0)
        | (4 if require_system_prompt_sha256 else 0)
        | (8 if require_base_fingerprint else 0)
        | (16 if require_complete_hybrid_contract else 0)
        | (32 if strict_bolt_geometry else 0)
    )
    h.update(bytes([flags]))
    return h.hexdigest()


def _strip_page_blob_views(page: ParsedPage) -> ParsedPage:
    """Return lightweight metadata-only page retaining zero raw blob buffers or memoryviews."""
    if isinstance(page, MongrelKVPage):
        stripped_layers = tuple(
            MongrelKVLayer(
                layer_id=lv.layer_id,
                head_dim=lv.head_dim,
                is_global=lv.is_global,
                quant=lv.quant,
                k=None,
                v=None,
                k_data=None,
                v_data=None,
                k_scales_f16=None,
                v_scales_f16=None,
            )
            for lv in page.layers
        )
        return MongrelKVPage(
            version=page.version,
            is_mixed_v2=page.is_mixed_v2,
            scope=page.scope,
            page_quant=page.page_quant,
            group_size=page.group_size,
            n_kv_heads=page.n_kv_heads,
            n_tokens=page.n_tokens,
            layers=stripped_layers,
        )
    return page


def _clone_summary_for_caller(summary: _VerifiedPageSummary) -> _VerifiedPageSummary:
    """Return a caller-isolated summary with an independent deep-copied manifest dict."""
    if summary.manifest is None:
        return summary
    return _VerifiedPageSummary(
        page_metadata=summary.page_metadata,
        sha256=summary.sha256,
        crc32=summary.crc32,
        nbytes=summary.nbytes,
        manifest=copy.deepcopy(summary.manifest),
        manifest_sha256=summary.manifest_sha256,
        raw_sha256=summary.raw_sha256,
        source_path=summary.source_path,
        mhsp_tok_hist_le32=summary.mhsp_tok_hist_le32,
        memory_bytes=summary.memory_bytes,
    )


def _strip_summary_blob_views(summary: _VerifiedPageSummary) -> _VerifiedPageSummary:
    """Clone `_VerifiedPageSummary` with all raw blob/tensor references stripped and manifest isolated."""
    stripped_meta = _strip_page_blob_views(summary.page_metadata)
    return _VerifiedPageSummary(
        page_metadata=stripped_meta,
        sha256=summary.sha256,
        crc32=summary.crc32,
        nbytes=summary.nbytes,
        manifest=copy.deepcopy(summary.manifest),
        manifest_sha256=summary.manifest_sha256,
        raw_sha256=summary.raw_sha256,
        source_path=summary.source_path,
        mhsp_tok_hist_le32=summary.mhsp_tok_hist_le32,
        memory_bytes=summary.memory_bytes,
    )


def _normalize_canonical_path(
    path: Union[str, Path],
    allowed_dir: Optional[Union[str, Path]] = None,
) -> Tuple[str, Optional[str]]:
    """Return `(canon_path, resolved_allowed_dir_or_none)` with `..` collapsed and parent symlinks resolved."""
    path_str = str(path)
    if allowed_dir is not None:
        resolved_root: Optional[Path] = None
        for strict_flag in (True, False):
            try:
                resolved_root = Path(allowed_dir).resolve(strict=strict_flag)
                break
            except OSError:
                continue
        if resolved_root is None:
            try:
                resolved_root = Path(
                    os.path.normpath(str(Path(allowed_dir).absolute()))
                )
            except OSError:
                resolved_root = Path(os.path.normpath(str(allowed_dir)))
        root_str = os.path.normpath(str(resolved_root))
        # Confined leaves are never symlinks; keep leaf lexical so a later leaf symlink
        # replacement cannot redirect invalidation away from the original path.
        canon_str = os.path.normpath(str(resolved_root / Path(path_str)))
        return canon_str, root_str
    p = Path(path_str)
    try:
        if p.name and p.name not in (".", ".."):
            resolved_parent = p.parent.resolve(strict=False)
            canon_str = os.path.normpath(str(resolved_parent / p.name))
        else:
            canon_str = os.path.normpath(str(p.resolve(strict=False)))
    except OSError:
        try:
            canon_str = os.path.normpath(str(p.absolute()))
        except OSError:
            canon_str = os.path.normpath(path_str)
    return canon_str, None


def _lexical_absolute_path(
    path: Union[str, Path],
    allowed_dir: Optional[Union[str, Path]] = None,
) -> Optional[str]:
    """Return un-collapsed absolute path preserving symlink-sensitive `..` segments."""
    path_str = str(path)
    try:
        if allowed_dir is not None:
            return str(Path(allowed_dir).absolute() / Path(path_str))
        return str(Path(path_str).absolute())
    except OSError:
        return None


@dataclass(frozen=True)
class _PathMetaEntry:
    """Lightweight stat-verified metadata cache entry (never retains raw page blobs)."""

    bundle_id: _BundleStatIdentity
    summary: _VerifiedPageSummary
    canonical_path: str


class MongrelKVPageCache:
    """Bounded TOCTOU-safe digest cache, stat-verified path-meta cache, opt-in immutable path cache, and tenant-isolated MLX cache.

    Security invariants:
    - `immutable_page_cache` defaults to `False` (disabled by default!). On mutable
      directories, warm hydrated hits verify POSIX `(dev, ino, size, mtime_ns, ctime_ns)`
      stat identity across page and sidecars via `follow_symlinks=False` before skipping
      disk blob re-reads; any stat change evicts and falls back to confined `dirfd` read +
      SHA-256/CRC32 verification.
    - All per-request constraints (CRC32/SHA-256 pins, byte ceilings, system prompt, base
      fingerprint, principal scope, generation/validity windows) are ALWAYS re-checked on
      every hit.
    - Hydrated MLX arrays are strictly partitioned by `tenant_id`, page `(sha256, crc32)`,
      policy digest, model key, dtype, RoPE delta key, and generation counters.
    """

    def __init__(
        self,
        *,
        immutable_page_cache: bool = False,
        strict_disk_reverify: Optional[bool] = None,
        digest_cache_max_entries: int = DEFAULT_DIGEST_CACHE_MAX_ENTRIES,
        digest_cache_max_bytes: int = DEFAULT_DIGEST_CACHE_MAX_BYTES,
        path_meta_cache_max_entries: int = DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
        path_meta_cache_max_bytes: int = DEFAULT_PATH_META_CACHE_MAX_BYTES,
        immutable_cache_max_entries: int = DEFAULT_IMMUTABLE_CACHE_MAX_ENTRIES,
        immutable_cache_max_bytes: int = DEFAULT_IMMUTABLE_CACHE_MAX_BYTES,
        hydrated_cache_max_entries: int = DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
        hydrated_cache_max_bytes: int = DEFAULT_HYDRATED_CACHE_MAX_BYTES,
    ) -> None:
        if not isinstance(immutable_page_cache, bool):
            raise MongrelKVValidationError("immutable_page_cache must be a bool")
        if strict_disk_reverify is None:
            resolved_strict = _parse_bool_env(
                ("MONGRELKV_STRICT_DISK_REVERIFY", "MLX_MONGRELKV_STRICT_DISK_REVERIFY"),
                False,
            )
        elif isinstance(strict_disk_reverify, bool):
            resolved_strict = strict_disk_reverify
        else:
            raise MongrelKVValidationError("strict_disk_reverify must be a bool")
        self.immutable_page_cache = immutable_page_cache
        self.strict_disk_reverify = resolved_strict
        self.digest_cache = _BoundedLruCache(
            digest_cache_max_entries, digest_cache_max_bytes
        )
        self.path_meta_cache = _BoundedLruCache(
            path_meta_cache_max_entries, path_meta_cache_max_bytes
        )
        self.immutable_path_cache = _BoundedLruCache(
            immutable_cache_max_entries, immutable_cache_max_bytes
        )
        self.hydrated_cache = _BoundedLruCache(
            hydrated_cache_max_entries, hydrated_cache_max_bytes
        )
        self._gen_lock = threading.Lock()
        self._path_meta_generation = 0
        self._tenant_path_meta_generations: Dict[str, int] = {}
        self._immutable_generation = 0
        self._tenant_immutable_generations: Dict[str, int] = {}
        self._hydrated_generation = 0
        self._tenant_hydrated_generations: Dict[str, int] = {}
        self._pinned_sources = _BoundedLruCache(
            max(path_meta_cache_max_entries, immutable_cache_max_entries, 256),
            4 * 1024 * 1024,
        )
        self.stats: Dict[str, int] = {
            "digest_hits": 0,
            "digest_misses": 0,
            "immutable_hits": 0,
            "immutable_misses": 0,
            "hydrated_hits": 0,
            "hydrated_misses": 0,
            "stat_fast_path_hits": 0,
            "stat_fast_path_misses": 0,
            "stat_stale_evictions": 0,
        }

    @property
    def path_meta_generation(self) -> int:
        with self._gen_lock:
            return self._path_meta_generation

    @property
    def immutable_generation(self) -> int:
        with self._gen_lock:
            return self._immutable_generation

    @property
    def hydrated_generation(self) -> int:
        with self._gen_lock:
            return self._hydrated_generation

    def invalidate_path_meta_cache(self) -> int:
        with self._gen_lock:
            self._path_meta_generation += 1
            gen = self._path_meta_generation
            self.path_meta_cache.clear()
        return gen

    def invalidate_immutable_page_cache(self) -> int:
        with self._gen_lock:
            self._immutable_generation += 1
            gen = self._immutable_generation
            self.immutable_path_cache.clear()
        return gen

    def invalidate_hydrated_cache(self) -> int:
        with self._gen_lock:
            self._hydrated_generation += 1
            gen = self._hydrated_generation
            self.hydrated_cache.clear()
        return gen

    def _path_meta_epoch(self, tenant_id: str) -> Tuple[int, int]:
        with self._gen_lock:
            return (
                self._path_meta_generation,
                self._tenant_path_meta_generations.get(tenant_id, 0),
            )

    def _immutable_epoch(self, tenant_id: str) -> Tuple[int, int]:
        with self._gen_lock:
            return (
                self._immutable_generation,
                self._tenant_immutable_generations.get(tenant_id, 0),
            )

    def _hydrated_epoch(self, tenant_id: str) -> Tuple[int, int]:
        with self._gen_lock:
            return (
                self._hydrated_generation,
                self._tenant_hydrated_generations.get(tenant_id, 0),
            )

    def put_hydrated_if_current(
        self,
        key: Any,
        entry: _HydratedMlxPage,
        nbytes: int,
        *,
        tenant_id: str,
        expected_epoch: Tuple[int, int],
    ) -> bool:
        """Atomically insert into hydrated_cache only if tenant/global hydrated epoch is unchanged."""
        with self._gen_lock:
            cur = (
                self._hydrated_generation,
                self._tenant_hydrated_generations.get(tenant_id, 0),
            )
            if cur != expected_epoch:
                return False
            return self.hydrated_cache.put(key, entry, nbytes)

    def _put_immutable_if_current(
        self,
        key: Any,
        summary: _VerifiedPageSummary,
        nbytes: int,
        *,
        tenant_id: str,
        expected_epoch: Tuple[int, int],
    ) -> bool:
        with self._gen_lock:
            cur = (
                self._immutable_generation,
                self._tenant_immutable_generations.get(tenant_id, 0),
            )
            if cur != expected_epoch:
                return False
            return self.immutable_path_cache.put(key, summary, nbytes)

    def _put_path_meta_if_current(
        self,
        key: Any,
        entry: _PathMetaEntry,
        nbytes: int,
        *,
        tenant_id: str,
        expected_epoch: Tuple[int, int],
    ) -> bool:
        with self._gen_lock:
            cur = (
                self._path_meta_generation,
                self._tenant_path_meta_generations.get(tenant_id, 0),
            )
            if cur != expected_epoch:
                return False
            return self.path_meta_cache.put(key, entry, nbytes)

    def _record_pinned_source(
        self,
        tenant_id: str,
        summary: _VerifiedPageSummary,
        path: Union[str, Path],
        allowed_dir: Optional[Union[str, Path]],
        *,
        canonical_path: Optional[str] = None,
    ) -> None:
        derived_canon, resolved_allowed_str = _normalize_canonical_path(
            path, allowed_dir
        )
        if canonical_path is not None:
            canon_str, _ = _normalize_canonical_path(canonical_path, None)
        else:
            canon_str = derived_canon
        path_str = str(path)
        lexical_abs_str = _lexical_absolute_path(path, allowed_dir) or canon_str
        if resolved_allowed_str is not None:
            # Keep relative leaf path + absolute resolved allowed_dir so fallback is CWD-independent
            # while preserving dirfd confinement.
            stored_path = path_str
            stored_allowed: Optional[str] = resolved_allowed_str
        else:
            # Store canonical absolute path so local fallback is CWD-independent.
            stored_path = canon_str
            stored_allowed = None
        # Retain ONLY path strings (never summary or manifest) with accurate byte accounting.
        # Key includes both canon_str and lexical_abs_str so shared-digest paths never overwrite
        # each other and parent/allowed_dir symlink retargeting still invalidates cleanly.
        entry_bytes = (
            128
            + len(tenant_id.encode("utf-8"))
            + len(summary.sha256.encode("utf-8"))
            + len(stored_path.encode("utf-8"))
            + len(canon_str.encode("utf-8"))
            + len(lexical_abs_str.encode("utf-8"))
            + (len(stored_allowed.encode("utf-8")) if stored_allowed is not None else 0)
        )
        self._pinned_sources.put(
            (tenant_id, summary.sha256, summary.crc32, canon_str, lexical_abs_str),
            (stored_path, stored_allowed, canon_str, lexical_abs_str),
            entry_bytes,
        )

    def _load_pinned_blob_fallback(
        self,
        tenant_id: str,
        sha256: str,
        crc32: int,
        *,
        max_blob_bytes: Optional[int] = None,
    ) -> Optional[bytes]:
        recs = self._pinned_sources.get_matching_items(
            lambda k, _v: (
                isinstance(k, tuple)
                and len(k) == 5
                and k[0] == tenant_id
                and k[1] == sha256
                and k[2] == crc32
            )
        )
        if not recs:
            return None
        last_exc: Optional[Exception] = None
        for _, rec in recs:
            src_path, src_allowed_dir = rec[0], rec[1]
            try:
                raw_blob, _, _, _ = self._read_page_bundle(
                    src_path,
                    allowed_dir=src_allowed_dir,
                    max_blob_bytes=max_blob_bytes,
                )
                verify_blob_digests(
                    raw_blob,
                    expected_sha256=sha256,
                    expected_crc32=crc32,
                )
                return raw_blob
            except Exception as exc:
                last_exc = exc
        assert last_exc is not None
        raise last_exc

    def invalidate_tenant(self, tenant_id: str) -> None:
        """Invalidate path-meta, immutable-path, and hydrated caches for `tenant_id` without evicting other tenants."""
        with self._gen_lock:
            self._tenant_path_meta_generations[tenant_id] = (
                self._tenant_path_meta_generations.get(tenant_id, 0) + 1
            )
            self._tenant_immutable_generations[tenant_id] = (
                self._tenant_immutable_generations.get(tenant_id, 0) + 1
            )
            self._tenant_hydrated_generations[tenant_id] = (
                self._tenant_hydrated_generations.get(tenant_id, 0) + 1
            )
            self.path_meta_cache.delete_matching(
                lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
            )
            self.immutable_path_cache.delete_matching(
                lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
            )
            self.hydrated_cache.delete_matching(
                lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
            )
            self._pinned_sources.delete_matching(
                lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
            )

    def invalidate_path(
        self,
        path: Union[str, Path],
        *,
        tenant_id: Optional[str] = None,
        allowed_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        """Invalidate cached path-meta, immutable-path, and pinned-source entries matching `path`."""
        path_str = str(path)
        canon_primary, resolved_allowed = _normalize_canonical_path(path, allowed_dir)
        # Keep POSIX-resolved canonical identity separate from the un-collapsed lexical
        # absolute alias so symlink-sensitive ".." segments cannot over-invalidate unrelated paths.
        canon_candidates = {canon_primary}
        lex_abs = _lexical_absolute_path(path, allowed_dir)
        lexical_candidates = {lex_abs} if lex_abs is not None else set()
        imm_path_candidates = canon_candidates | lexical_candidates | {path_str}
        allowed_candidates: Optional[set] = None
        if allowed_dir is not None:
            allowed_candidates = {str(allowed_dir)}
            if resolved_allowed is not None:
                allowed_candidates.add(resolved_allowed)
        with self._gen_lock:
            if tenant_id is None:
                self._path_meta_generation += 1
                self._immutable_generation += 1
            else:
                self._tenant_path_meta_generations[tenant_id] = (
                    self._tenant_path_meta_generations.get(tenant_id, 0) + 1
                )
                self._tenant_immutable_generations[tenant_id] = (
                    self._tenant_immutable_generations.get(tenant_id, 0) + 1
                )
            self.path_meta_cache.delete_matching(
                lambda k: (
                    isinstance(k, tuple)
                    and len(k) >= 3
                    and (tenant_id is None or k[0] == tenant_id)
                    and (k[1] in canon_candidates or k[2] in lexical_candidates)
                )
            )
            self.immutable_path_cache.delete_matching(
                lambda k: (
                    isinstance(k, tuple)
                    and len(k) >= 3
                    and (tenant_id is None or k[0] == tenant_id)
                    and k[1] in imm_path_candidates
                    and (
                        (allowed_candidates is None and k[2] is None)
                        or (allowed_candidates is not None and k[2] in allowed_candidates)
                        or k[1] in canon_candidates
                    )
                )
            )
            self._pinned_sources.delete_matching_items(
                lambda k, _v: (
                    isinstance(k, tuple)
                    and len(k) >= 5
                    and (tenant_id is None or k[0] == tenant_id)
                    and (k[3] in canon_candidates or k[4] in lexical_candidates)
                )
            )

    def clear(self) -> None:
        self.digest_cache.clear()
        self._pinned_sources.clear()
        self.invalidate_path_meta_cache()
        self.invalidate_immutable_page_cache()
        self.invalidate_hydrated_cache()

    def get_cache_stats(self) -> Dict[str, Dict[str, int]]:
        """Return bounded LRU hit/miss/eviction/byte telemetry for all caches."""
        return {
            "digest_cache": self.digest_cache.stats(),
            "path_meta_cache": self.path_meta_cache.stats(),
            "immutable_path_cache": self.immutable_path_cache.stats(),
            "hydrated_cache": self.hydrated_cache.stats(),
            "stat_fast_path": {
                "hits": self.stats["stat_fast_path_hits"],
                "misses": self.stats["stat_fast_path_misses"],
                "stale_evictions": self.stats["stat_stale_evictions"],
            },
        }

    def _build_hydrated_key(
        self,
        *,
        tenant_id: str,
        sha256: str,
        crc32: int,
        magic: bytes,
        policy_digest: str,
        hydrated_epoch: Tuple[int, int],
        model_key: Any,
        dtype_str: str,
        rope_key: Any,
        ple_eos_token_id: Optional[int],
    ) -> Tuple[Any, ...]:
        return (
            tenant_id,
            sha256,
            crc32,
            magic,
            policy_digest,
            hydrated_epoch,
            model_key,
            dtype_str,
            rope_key,
            ple_eos_token_id,
        )

    def _has_hydrated_for_summary(
        self,
        summary: _VerifiedPageSummary,
        *,
        tenant_id: str,
        policy_digest: str,
        hydrated_key: Optional[Any] = None,
        hydrate_target: Optional[Tuple[Any, ...]] = None,
    ) -> bool:
        if self.hydrated_cache.max_entries <= 0 or self.hydrated_cache.max_bytes <= 0:
            return False
        if hydrated_key is not None:
            return self.hydrated_cache.contains(hydrated_key)
        hyd_epoch = self._hydrated_epoch(tenant_id)
        if hydrate_target is not None:
            (
                target_model_key,
                target_dtype_str,
                target_pos_offset,
                target_rope_dim,
                target_rope_base,
                target_rope_type,
                target_ple_eos,
            ) = hydrate_target
            meta = summary.page_metadata
            if isinstance(meta, MongrelKVPage):
                raw_orig = (
                    summary.manifest.get("captured_token_origin")
                    if isinstance(summary.manifest, Mapping)
                    else None
                )
                origin = (
                    int(raw_orig)
                    if isinstance(raw_orig, int)
                    and not isinstance(raw_orig, bool)
                    and raw_orig >= 0
                    else 0
                )
                delta_pos = int(target_pos_offset) - origin
                rope_key = (
                    delta_pos,
                    target_rope_dim,
                    target_rope_base,
                    target_rope_type,
                )
            else:
                rope_key = None
            exact_key = self._build_hydrated_key(
                tenant_id=tenant_id,
                sha256=summary.sha256,
                crc32=summary.crc32,
                magic=meta.magic,
                policy_digest=policy_digest,
                hydrated_epoch=hyd_epoch,
                model_key=target_model_key,
                dtype_str=str(target_dtype_str),
                rope_key=rope_key,
                ple_eos_token_id=(
                    target_ple_eos if isinstance(meta, Qwen4StatePage) else None
                ),
            )
            return self.hydrated_cache.contains(exact_key)
        want_prefix = (
            tenant_id,
            summary.sha256,
            summary.crc32,
            summary.page_metadata.magic,
            policy_digest,
            hyd_epoch,
        )
        return self.hydrated_cache.has_matching(
            lambda k: isinstance(k, tuple) and len(k) >= 6 and k[:6] == want_prefix
        )

    @staticmethod
    def _stat_page_bundle(
        path: Union[str, Path],
        *,
        allowed_dir: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        max_blob_bytes: Optional[int] = None,
    ) -> Tuple[_BundleStatIdentity, str, Path]:
        eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
        manifest_id: Optional[_FileStatIdentity] = None
        raw_sidecar_id: Optional[_FileStatIdentity] = None
        if allowed_dir is not None:
            parent_fd, leaf, resolved = _open_confined_parent_dirfd(
                allowed_dir, str(path)
            )
            try:
                page_id = _stat_confined_leaf_fd(
                    parent_fd,
                    leaf,
                    eff_max_blob,
                    str(path),
                    optional=False,
                    override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
                )
                assert page_id is not None
                stem = Path(leaf).stem
                raw_sidecar_id = _stat_confined_leaf_fd(
                    parent_fd,
                    f"{stem}.raw",
                    eff_max_blob,
                    f"{stem}.raw",
                    optional=True,
                    override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
                )
                if manifest_path is None:
                    manifest_id = _stat_confined_leaf_fd(
                        parent_fd,
                        f"{stem}.manifest.json",
                        MAX_MANIFEST_BYTES,
                        f"{stem}.manifest.json",
                        optional=True,
                    )
                    if (
                        manifest_id is None
                        and f"{leaf}.manifest.json" != f"{stem}.manifest.json"
                    ):
                        manifest_id = _stat_confined_leaf_fd(
                            parent_fd,
                            f"{leaf}.manifest.json",
                            MAX_MANIFEST_BYTES,
                            f"{leaf}.manifest.json",
                            optional=True,
                        )
            finally:
                os.close(parent_fd)
            if manifest_path is not None:
                m_dir_fd, m_leaf, _ = _open_confined_parent_dirfd(
                    allowed_dir, str(manifest_path)
                )
                try:
                    manifest_id = _stat_confined_leaf_fd(
                        m_dir_fd,
                        m_leaf,
                        MAX_MANIFEST_BYTES,
                        str(manifest_path),
                        optional=False,
                    )
                    assert manifest_id is not None
                finally:
                    os.close(m_dir_fd)
            canon_key, _ = _normalize_canonical_path(resolved, None)
        else:
            resolved = Path(path)
            page_id = _stat_local_regular_file(
                resolved,
                eff_max_blob,
                optional=False,
                label="page",
                override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
            )
            assert page_id is not None
            mpath: Optional[Path] = (
                Path(manifest_path) if manifest_path is not None else None
            )
            rpath: Optional[Path] = None
            if mpath is None:
                mpath, rpath = _discover_sidecar_manifest(resolved)
            else:
                rpath = resolved.with_suffix(".raw")
                if not _path_exists_no_follow(rpath):
                    rpath = None
            if mpath is not None:
                manifest_id = _stat_local_regular_file(
                    mpath,
                    MAX_MANIFEST_BYTES,
                    optional=False,
                    label="sidecar manifest",
                )
            if rpath is not None:
                raw_sidecar_id = _stat_local_regular_file(
                    rpath,
                    eff_max_blob,
                    optional=False,
                    label="sidecar .raw file",
                    override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
                )
            canon_key, _ = _normalize_canonical_path(resolved, None)
        return (
            _BundleStatIdentity(
                page=page_id,
                manifest=manifest_id,
                raw_sidecar=raw_sidecar_id,
            ),
            canon_key,
            resolved,
        )

    @staticmethod
    def _read_page_bundle_with_id(
        path: Union[str, Path],
        *,
        allowed_dir: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        max_blob_bytes: Optional[int] = None,
    ) -> Tuple[
        bytes,
        Optional[bytes],
        Optional[bytes],
        Path,
        Optional[_BundleStatIdentity],
        str,
    ]:
        eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
        raw_manifest: Optional[bytes] = None
        raw_sidecar_bytes: Optional[bytes] = None
        page_id: Optional[_FileStatIdentity] = None
        manifest_id: Optional[_FileStatIdentity] = None
        raw_sidecar_id: Optional[_FileStatIdentity] = None
        bundle_id_ok = True
        if allowed_dir is not None:
            parent_fd, leaf, resolved = _open_confined_parent_dirfd(
                allowed_dir, str(path)
            )
            try:
                raw_blob, page_id = _read_confined_leaf_fd_with_id(
                    parent_fd,
                    leaf,
                    eff_max_blob,
                    str(path),
                    optional=False,
                    override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
                )
                assert raw_blob is not None
                if page_id is None:
                    bundle_id_ok = False
                stem = Path(leaf).stem
                raw_sidecar_bytes, raw_sidecar_id = _read_confined_leaf_fd_with_id(
                    parent_fd,
                    f"{stem}.raw",
                    eff_max_blob,
                    f"{stem}.raw",
                    optional=True,
                    override_hint=_BLOB_LIMIT_OVERRIDE_HINT,
                )
                if raw_sidecar_bytes is not None and raw_sidecar_id is None:
                    bundle_id_ok = False
                if manifest_path is None:
                    raw_manifest, manifest_id = _read_confined_leaf_fd_with_id(
                        parent_fd,
                        f"{stem}.manifest.json",
                        MAX_MANIFEST_BYTES,
                        f"{stem}.manifest.json",
                        optional=True,
                    )
                    if (
                        raw_manifest is None
                        and f"{leaf}.manifest.json" != f"{stem}.manifest.json"
                    ):
                        raw_manifest, manifest_id = _read_confined_leaf_fd_with_id(
                            parent_fd,
                            f"{leaf}.manifest.json",
                            MAX_MANIFEST_BYTES,
                            f"{leaf}.manifest.json",
                            optional=True,
                        )
                    if raw_manifest is not None and manifest_id is None:
                        bundle_id_ok = False
            finally:
                os.close(parent_fd)
            if manifest_path is not None:
                m_dir_fd, m_leaf, _ = _open_confined_parent_dirfd(
                    allowed_dir, str(manifest_path)
                )
                try:
                    raw_manifest, manifest_id = _read_confined_leaf_fd_with_id(
                        m_dir_fd,
                        m_leaf,
                        MAX_MANIFEST_BYTES,
                        str(manifest_path),
                        optional=False,
                    )
                    assert raw_manifest is not None
                    if manifest_id is None:
                        bundle_id_ok = False
                finally:
                    os.close(m_dir_fd)
            canon_key, _ = _normalize_canonical_path(resolved, None)
        else:
            resolved = Path(path)
            try:
                st = os.lstat(resolved)
            except OSError as exc:
                raise MongrelKVValidationError(
                    f"MongrelKV page not found: {path}"
                ) from exc
            if stat.S_ISLNK(st.st_mode):
                raise MongrelKVSecurityError(
                    f"Refusing to open symlinked file: {path}"
                )
            raw_blob, page_id = _read_bounded_regular_file_with_id(
                resolved, eff_max_blob, override_hint=_BLOB_LIMIT_OVERRIDE_HINT
            )
            if page_id is None:
                bundle_id_ok = False
            mpath: Optional[Path] = (
                Path(manifest_path) if manifest_path is not None else None
            )
            rpath: Optional[Path] = None
            if mpath is None:
                mpath, rpath = _discover_sidecar_manifest(resolved)
            else:
                rpath = resolved.with_suffix(".raw")
                if not _path_exists_no_follow(rpath):
                    rpath = None
            if mpath is not None:
                try:
                    mst = os.lstat(mpath)
                except OSError as exc:
                    raise MongrelKVSecurityError(
                        f"Sidecar manifest not found: {mpath}"
                    ) from exc
                if stat.S_ISLNK(mst.st_mode):
                    raise MongrelKVSecurityError(
                        f"Refusing to open symlinked sidecar manifest: {mpath}"
                    )
                raw_manifest, manifest_id = _read_bounded_regular_file_with_id(
                    mpath, MAX_MANIFEST_BYTES
                )
                if manifest_id is None:
                    bundle_id_ok = False
            if rpath is not None:
                try:
                    rst = os.lstat(rpath)
                except OSError as exc:
                    raise MongrelKVSecurityError(
                        f"Sidecar .raw file not found: {rpath}"
                    ) from exc
                if stat.S_ISLNK(rst.st_mode):
                    raise MongrelKVSecurityError(
                        f"Refusing to open symlinked sidecar .raw file: {rpath}"
                    )
                raw_sidecar_bytes, raw_sidecar_id = _read_bounded_regular_file_with_id(
                    rpath, eff_max_blob, override_hint=_BLOB_LIMIT_OVERRIDE_HINT
                )
                if raw_sidecar_id is None:
                    bundle_id_ok = False
            canon_key, _ = _normalize_canonical_path(resolved, None)
        bundle_id = (
            _BundleStatIdentity(
                page=page_id,
                manifest=manifest_id,
                raw_sidecar=raw_sidecar_id,
            )
            if (bundle_id_ok and page_id is not None)
            else None
        )
        return (
            raw_blob,
            raw_manifest,
            raw_sidecar_bytes,
            resolved,
            bundle_id,
            canon_key,
        )

    @staticmethod
    def _read_page_bundle(
        path: Union[str, Path],
        *,
        allowed_dir: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        max_blob_bytes: Optional[int] = None,
    ) -> Tuple[bytes, Optional[bytes], Optional[bytes], Path]:
        raw_blob, raw_manifest, raw_sidecar_bytes, resolved, _, _ = (
            MongrelKVPageCache._read_page_bundle_with_id(
                path,
                allowed_dir=allowed_dir,
                manifest_path=manifest_path,
                max_blob_bytes=max_blob_bytes,
            )
        )
        return raw_blob, raw_manifest, raw_sidecar_bytes, resolved

    def _recheck_summary_constraints(
        self,
        summary: _VerifiedPageSummary,
        *,
        expected_crc32: Optional[Union[int, str]] = None,
        expected_sha256: Optional[str] = None,
        expected_system_prompt_sha256: Optional[str] = None,
        expected_base_fingerprint: Optional[Union[str, bytes]] = None,
        expected_is_oscar_rv_folded: Optional[bool] = None,
        expected_model_fingerprint: Optional[Union[str, bytes]] = None,
        expected_tokenizer_fingerprint: Optional[Union[str, bytes]] = None,
        expected_adapter_fingerprint: Optional[Union[str, bytes]] = None,
        expected_prefix_token_sha256: Optional[Union[str, bytes]] = None,
        require_manifest: bool = False,
        require_checksum: bool = False,
        require_system_prompt_sha256: bool = False,
        require_base_fingerprint: bool = False,
        require_complete_hybrid_contract: bool = False,
        expected_principal_scope: Optional[Tuple[int, int]] = None,
        min_policy_generation: Optional[int] = None,
        min_transaction_generation: Optional[int] = None,
        current_unix_ts: Optional[int] = None,
        max_blob_bytes: Optional[int] = None,
        max_decoded_bytes: Optional[int] = None,
    ) -> None:
        eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
        eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
        if summary.nbytes > eff_max_blob:
            raise MongrelKVValidationError(
                _format_ceiling_error(
                    f"MongrelKV blob length {summary.nbytes} exceeds {eff_max_blob} bytes",
                    _blob_limit_override_hint(summary.nbytes),
                )
            )
        dec_bytes = _page_decoded_fp32_bytes(summary.page_metadata)
        if dec_bytes > eff_max_decoded:
            raise MongrelKVValidationError(
                _format_ceiling_error(
                    f"MongrelKV decoded FP32 size {dec_bytes} exceeds {eff_max_decoded} bytes",
                    _decoded_limit_override_hint(dec_bytes),
                )
            )
        # Always verify caller pins against cached summary digests in constant time.
        verify_blob_digests(
            b"",
            expected_sha256=expected_sha256,
            expected_crc32=expected_crc32,
            precomputed_sha256=summary.sha256,
            precomputed_crc32=summary.crc32,
        )
        # Re-verify all non-cryptographic per-request policy/provenance/temporal constraints.
        # Note: HMAC & .raw combined checksum were already cryptographically bound into policy_digest + raw_sha256.
        manifest_for_recheck = summary.manifest
        if manifest_for_recheck is not None:
            # Strip content_hash/checksum only for the cached metadata-only recheck because
            # raw_sidecar_bytes was already authenticated when the summary entered the cache.
            recheck_manifest = dict(manifest_for_recheck)
            recheck_manifest["content_hash"] = ""
            recheck_manifest["checksum"] = ""
        else:
            recheck_manifest = None
        verify_page_security(
            b"",
            summary.page_metadata,
            manifest=recheck_manifest,
            raw_sidecar_bytes=None,
            expected_crc32=expected_crc32,
            expected_sha256=expected_sha256,
            precomputed_sha256=summary.sha256,
            precomputed_crc32=summary.crc32,
            expected_system_prompt_sha256=expected_system_prompt_sha256,
            expected_base_fingerprint=expected_base_fingerprint,
            expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
            expected_model_fingerprint=expected_model_fingerprint,
            expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=expected_adapter_fingerprint,
            expected_prefix_token_sha256=expected_prefix_token_sha256,
            hmac_key=None,
            require_manifest=require_manifest,
            require_checksum=False,
            require_system_prompt_sha256=require_system_prompt_sha256,
            require_base_fingerprint=require_base_fingerprint,
            require_complete_hybrid_contract=require_complete_hybrid_contract,
            expected_principal_scope=expected_principal_scope,
            min_policy_generation=min_policy_generation,
            min_transaction_generation=min_transaction_generation,
            current_unix_ts=current_unix_ts,
        )
        if require_checksum:
            if not isinstance(summary.manifest, Mapping) or not (
                isinstance(summary.manifest.get("content_hash"), str)
                and summary.manifest["content_hash"].strip()
                and isinstance(summary.manifest.get("checksum"), str)
                and summary.manifest["checksum"].strip()
            ):
                raise MongrelKVSecurityError(
                    "Checksum-required policy rejects manifest without bound content_hash and checksum"
                )

    def load_verified_summary(
        self,
        path: Union[str, Path],
        *,
        tenant_id: str = "",
        allowed_dir: Optional[Union[str, Path]] = None,
        manifest_path: Optional[Union[str, Path]] = None,
        expected_crc32: Optional[Union[int, str]] = None,
        expected_sha256: Optional[str] = None,
        expected_system_prompt_sha256: Optional[str] = None,
        expected_base_fingerprint: Optional[Union[str, bytes]] = None,
        expected_is_oscar_rv_folded: Optional[bool] = None,
        expected_model_fingerprint: Optional[Union[str, bytes]] = None,
        expected_tokenizer_fingerprint: Optional[Union[str, bytes]] = None,
        expected_adapter_fingerprint: Optional[Union[str, bytes]] = None,
        expected_prefix_token_sha256: Optional[Union[str, bytes]] = None,
        hmac_key: Optional[Union[bytes, str]] = None,
        require_manifest: bool = False,
        require_checksum: bool = False,
        require_system_prompt_sha256: bool = False,
        require_base_fingerprint: bool = False,
        require_complete_hybrid_contract: bool = False,
        expected_principal_scope: Optional[Tuple[int, int]] = None,
        min_policy_generation: Optional[int] = None,
        min_transaction_generation: Optional[int] = None,
        current_unix_ts: Optional[int] = None,
        enforce_manifest_validity_ts: Optional[int] = None,
        strict_bolt_geometry: bool = False,
        strict_disk_reverify: Optional[bool] = None,
        hydrated_key: Optional[Any] = None,
        hydrate_target: Optional[Tuple[Any, ...]] = None,
        max_blob_bytes: Optional[int] = None,
        max_decoded_bytes: Optional[int] = None,
    ) -> Tuple[_VerifiedPageSummary, Optional[bytes], str]:
        """Verify page metadata using TOCTOU-safe stat-verified hydrated-first fast path, digest cache, or opt-in immutable cache.

        Returns `(summary, raw_blob_or_none, policy_digest)`. `raw_blob_or_none` is `None`
        on a stat-verified hydrated-first fast-path hit or an `immutable_page_cache=True` hit
        (where hydrated cache hits avoid all disk blob reads and SHA-256 re-hashing).
        """
        eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
        eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
        if strict_disk_reverify is None:
            strict = self.strict_disk_reverify
        elif isinstance(strict_disk_reverify, bool):
            strict = strict_disk_reverify
        else:
            raise MongrelKVValidationError("strict_disk_reverify must be a bool")

        policy_digest = _compute_policy_digest(
            hmac_key=hmac_key,
            require_manifest=require_manifest,
            require_checksum=require_checksum,
            require_system_prompt_sha256=require_system_prompt_sha256,
            require_base_fingerprint=require_base_fingerprint,
            require_complete_hybrid_contract=require_complete_hybrid_contract,
            strict_bolt_geometry=strict_bolt_geometry,
        )

        def _eff_ts(has_manifest: bool) -> Optional[int]:
            if current_unix_ts is not None:
                return current_unix_ts
            if enforce_manifest_validity_ts is not None and has_manifest:
                return enforce_manifest_validity_ts
            return None

        imm_key = None
        imm_gen_before = self._immutable_epoch(tenant_id)
        if self.immutable_page_cache and not strict:
            imm_key = (
                tenant_id,
                str(path),
                str(allowed_dir) if allowed_dir is not None else None,
                str(manifest_path) if manifest_path is not None else None,
                policy_digest,
                imm_gen_before,
                strict_bolt_geometry,
            )
            cached_imm = self.immutable_path_cache.get(imm_key)
            if cached_imm is not None:
                self._recheck_summary_constraints(
                    cached_imm,
                    expected_crc32=expected_crc32,
                    expected_sha256=expected_sha256,
                    expected_system_prompt_sha256=expected_system_prompt_sha256,
                    expected_base_fingerprint=expected_base_fingerprint,
                    expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
                    expected_model_fingerprint=expected_model_fingerprint,
                    expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
                    expected_adapter_fingerprint=expected_adapter_fingerprint,
                    expected_prefix_token_sha256=expected_prefix_token_sha256,
                    require_manifest=require_manifest,
                    require_checksum=require_checksum,
                    require_system_prompt_sha256=require_system_prompt_sha256,
                    require_base_fingerprint=require_base_fingerprint,
                    require_complete_hybrid_contract=require_complete_hybrid_contract,
                    expected_principal_scope=expected_principal_scope,
                    min_policy_generation=min_policy_generation,
                    min_transaction_generation=min_transaction_generation,
                    current_unix_ts=_eff_ts(cached_imm.manifest is not None),
                    max_blob_bytes=eff_max_blob,
                    max_decoded_bytes=eff_max_decoded,
                )
                self._record_pinned_source(tenant_id, cached_imm, path, allowed_dir)
                self.stats["immutable_hits"] += 1
                return _clone_summary_for_caller(cached_imm), None, policy_digest
            self.stats["immutable_misses"] += 1

        allowed_dir_key = (
            str(Path(allowed_dir).resolve(strict=False))
            if allowed_dir is not None
            else None
        )
        manifest_key = str(manifest_path) if manifest_path is not None else None
        lexical_key = _lexical_absolute_path(path, allowed_dir) or str(path)
        if (
            not self.immutable_page_cache
            and not strict
            and self.path_meta_cache.max_entries > 0
            and self.path_meta_cache.max_bytes > 0
        ):
            cur_bundle_id, stat_canon_key, _ = self._stat_page_bundle(
                path,
                allowed_dir=allowed_dir,
                manifest_path=manifest_path,
                max_blob_bytes=eff_max_blob,
            )
            meta_key = (
                tenant_id,
                stat_canon_key,
                lexical_key,
                allowed_dir_key,
                manifest_key,
                policy_digest,
                strict_bolt_geometry,
            )
            cached_meta = self.path_meta_cache.get(meta_key)
            if cached_meta is not None:
                if cached_meta.bundle_id != cur_bundle_id:
                    # Fail-closed eviction on any stat identity mismatch (incl. ctime change).
                    self.path_meta_cache.delete(meta_key)
                    self.stats["stat_stale_evictions"] += 1
                    self.stats["stat_fast_path_misses"] += 1
                else:
                    self._recheck_summary_constraints(
                        cached_meta.summary,
                        expected_crc32=expected_crc32,
                        expected_sha256=expected_sha256,
                        expected_system_prompt_sha256=expected_system_prompt_sha256,
                        expected_base_fingerprint=expected_base_fingerprint,
                        expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
                        expected_model_fingerprint=expected_model_fingerprint,
                        expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
                        expected_adapter_fingerprint=expected_adapter_fingerprint,
                        expected_prefix_token_sha256=expected_prefix_token_sha256,
                        require_manifest=require_manifest,
                        require_checksum=require_checksum,
                        require_system_prompt_sha256=require_system_prompt_sha256,
                        require_base_fingerprint=require_base_fingerprint,
                        require_complete_hybrid_contract=require_complete_hybrid_contract,
                        expected_principal_scope=expected_principal_scope,
                        min_policy_generation=min_policy_generation,
                        min_transaction_generation=min_transaction_generation,
                        current_unix_ts=_eff_ts(cached_meta.summary.manifest is not None),
                        max_blob_bytes=eff_max_blob,
                        max_decoded_bytes=eff_max_decoded,
                    )
                    if self._has_hydrated_for_summary(
                        cached_meta.summary,
                        tenant_id=tenant_id,
                        policy_digest=policy_digest,
                        hydrated_key=hydrated_key,
                        hydrate_target=hydrate_target,
                    ):
                        self._record_pinned_source(
                            tenant_id,
                            cached_meta.summary,
                            path,
                            allowed_dir,
                            canonical_path=stat_canon_key,
                        )
                        self.stats["stat_fast_path_hits"] += 1
                        return (
                            _clone_summary_for_caller(cached_meta.summary),
                            None,
                            policy_digest,
                        )
                    self.stats["stat_fast_path_misses"] += 1
            else:
                self.stats["stat_fast_path_misses"] += 1

        meta_gen_before = self._path_meta_epoch(tenant_id)
        (
            raw_blob,
            raw_manifest,
            raw_sidecar_bytes,
            resolved,
            read_bundle_id,
            read_canon_key,
        ) = self._read_page_bundle_with_id(
            path,
            allowed_dir=allowed_dir,
            manifest_path=manifest_path,
            max_blob_bytes=eff_max_blob,
        )
        blob_sha256, blob_crc32 = verify_blob_digests(
            raw_blob,
            expected_sha256=expected_sha256,
            expected_crc32=expected_crc32,
        )
        manifest_sha = (
            compute_sha256_hex(raw_manifest) if raw_manifest is not None else ""
        )
        raw_sha = (
            compute_sha256_hex(raw_sidecar_bytes)
            if raw_sidecar_bytes is not None
            else ""
        )
        digest_key = (
            blob_sha256,
            blob_crc32,
            manifest_sha,
            raw_sha,
            policy_digest,
            strict_bolt_geometry,
        )
        cached_dig = self.digest_cache.get(digest_key)
        if cached_dig is not None:
            self._recheck_summary_constraints(
                cached_dig,
                expected_crc32=expected_crc32,
                expected_sha256=expected_sha256,
                expected_system_prompt_sha256=expected_system_prompt_sha256,
                expected_base_fingerprint=expected_base_fingerprint,
                expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
                expected_model_fingerprint=expected_model_fingerprint,
                expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
                expected_adapter_fingerprint=expected_adapter_fingerprint,
                expected_prefix_token_sha256=expected_prefix_token_sha256,
                require_manifest=require_manifest,
                require_checksum=require_checksum,
                require_system_prompt_sha256=require_system_prompt_sha256,
                require_base_fingerprint=require_base_fingerprint,
                require_complete_hybrid_contract=require_complete_hybrid_contract,
                expected_principal_scope=expected_principal_scope,
                min_policy_generation=min_policy_generation,
                min_transaction_generation=min_transaction_generation,
                current_unix_ts=_eff_ts(cached_dig.manifest is not None),
                max_blob_bytes=eff_max_blob,
                max_decoded_bytes=eff_max_decoded,
            )
            self.stats["digest_hits"] += 1
            light_dig = _strip_summary_blob_views(cached_dig)
            if imm_key is not None:
                self._put_immutable_if_current(
                    imm_key,
                    light_dig,
                    light_dig.memory_bytes,
                    tenant_id=tenant_id,
                    expected_epoch=imm_gen_before,
                )
            if not strict and read_bundle_id is not None:
                self._put_path_meta_if_current(
                    (
                        tenant_id,
                        read_canon_key,
                        lexical_key,
                        allowed_dir_key,
                        manifest_key,
                        policy_digest,
                        strict_bolt_geometry,
                    ),
                    _PathMetaEntry(
                        bundle_id=read_bundle_id,
                        summary=light_dig,
                        canonical_path=read_canon_key,
                    ),
                    light_dig.memory_bytes + len(lexical_key.encode("utf-8")),
                    tenant_id=tenant_id,
                    expected_epoch=meta_gen_before,
                )
            return _clone_summary_for_caller(cached_dig), raw_blob, policy_digest

        self.stats["digest_misses"] += 1
        manifest_obj = (
            parse_strict_json_object(raw_manifest, str(manifest_path or resolved))
            if raw_manifest is not None
            else None
        )
        # Zero-dequant metadata parse (O(1) framing + MHSP tok_hist SHA-256 + zero-alloc wire validation).
        page_meta = parse_mongrelkv_page_metadata(
            raw_blob,
            strict_bolt_geometry=strict_bolt_geometry,
            validate_numeric=True,
            max_blob_bytes=eff_max_blob,
            max_decoded_bytes=eff_max_decoded,
        )
        dec_bytes = _page_decoded_fp32_bytes(page_meta)
        if dec_bytes > eff_max_decoded:
            raise MongrelKVValidationError(
                _format_ceiling_error(
                    f"MongrelKV decoded FP32 size {dec_bytes} exceeds {eff_max_decoded} bytes",
                    _decoded_limit_override_hint(dec_bytes),
                )
            )
        verify_page_security(
            raw_blob,
            page_meta,
            manifest=manifest_obj,
            raw_sidecar_bytes=raw_sidecar_bytes,
            expected_crc32=expected_crc32,
            expected_sha256=expected_sha256,
            precomputed_sha256=blob_sha256,
            precomputed_crc32=blob_crc32,
            expected_system_prompt_sha256=expected_system_prompt_sha256,
            expected_base_fingerprint=expected_base_fingerprint,
            expected_is_oscar_rv_folded=expected_is_oscar_rv_folded,
            expected_model_fingerprint=expected_model_fingerprint,
            expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=expected_adapter_fingerprint,
            expected_prefix_token_sha256=expected_prefix_token_sha256,
            hmac_key=hmac_key,
            require_manifest=require_manifest,
            require_checksum=require_checksum,
            require_system_prompt_sha256=require_system_prompt_sha256,
            require_base_fingerprint=require_base_fingerprint,
            require_complete_hybrid_contract=require_complete_hybrid_contract,
            expected_principal_scope=expected_principal_scope,
            min_policy_generation=min_policy_generation,
            min_transaction_generation=min_transaction_generation,
            current_unix_ts=_eff_ts(manifest_obj is not None),
        )
        tok_le32 = (
            pack_tok_hist_le32(page_meta.tok_hist)
            if isinstance(page_meta, Qwen4StatePage)
            else None
        )
        # Accurate F5 host byte accounting: fixed metadata overhead + packed 4B/tok + manifest bytes.
        mem_bytes = (
            512
            + (len(tok_le32) if tok_le32 is not None else 0)
            + (len(raw_manifest) if raw_manifest is not None else 0)
            + estimate_parsed_page_expanded_bytes(page_meta)
        )
        summary = _VerifiedPageSummary(
            page_metadata=page_meta,
            sha256=blob_sha256,
            crc32=blob_crc32,
            nbytes=len(raw_blob),
            manifest=manifest_obj,
            manifest_sha256=manifest_sha,
            raw_sha256=raw_sha,
            source_path=resolved,
            mhsp_tok_hist_le32=tok_le32,
            memory_bytes=mem_bytes,
        )
        light_summary = _strip_summary_blob_views(summary)
        self.digest_cache.put(digest_key, light_summary, mem_bytes)
        if imm_key is not None:
            self._put_immutable_if_current(
                imm_key,
                light_summary,
                mem_bytes,
                tenant_id=tenant_id,
                expected_epoch=imm_gen_before,
            )
        if not strict and read_bundle_id is not None:
            self._put_path_meta_if_current(
                (
                    tenant_id,
                    read_canon_key,
                    lexical_key,
                    allowed_dir_key,
                    manifest_key,
                    policy_digest,
                    strict_bolt_geometry,
                ),
                _PathMetaEntry(
                    bundle_id=read_bundle_id,
                    summary=light_summary,
                    canonical_path=read_canon_key,
                ),
                mem_bytes + len(lexical_key.encode("utf-8")),
                tenant_id=tenant_id,
                expected_epoch=meta_gen_before,
            )
        return _clone_summary_for_caller(summary), raw_blob, policy_digest

    def load_pinned_blob(
        self,
        path: Union[str, Path],
        summary: _VerifiedPageSummary,
        *,
        allowed_dir: Optional[Union[str, Path]] = None,
        max_blob_bytes: Optional[int] = None,
    ) -> bytes:
        """Re-read a page blob after an immutable or stat metadata hit, pinning `(sha256, crc32)` fail closed."""
        raw_blob, _, _, _ = self._read_page_bundle(
            path, allowed_dir=allowed_dir, max_blob_bytes=max_blob_bytes
        )
        verify_blob_digests(
            raw_blob,
            expected_sha256=summary.sha256,
            expected_crc32=summary.crc32,
        )
        return raw_blob


def _rollback_kv_entries(
    saved: Sequence[Tuple[Any, Any, Any, int, Optional[int]]],
) -> None:
    """Restore saved KVCache/RotatingKVCache states defensively per entry (F2)."""
    for c_obj, old_k, old_v, old_off, old_idx in saved:
        try:
            c_obj.keys = old_k
            c_obj.values = old_v
            c_obj.offset = old_off
            if old_idx is not None and hasattr(c_obj, "_idx"):
                c_obj._idx = old_idx
        except Exception:
            logger.exception("Failed rolling back KV cache entry %r", c_obj)


def _rollback_array_entries(saved: Sequence[Tuple[Any, List[Any]]]) -> None:
    """Restore saved ArraysCache slot states defensively per entry (F2)."""
    for target, old_slots in saved:
        for slot_i, slot_v in enumerate(old_slots):
            try:
                target[slot_i] = slot_v
            except Exception:
                logger.exception(
                    "Failed rolling back ArraysCache %r slot %d", target, slot_i
                )


def _is_pure_gqa_mkkv_cache(
    model: Optional[Any],
    cache: Sequence[Any],
    page_has_local_layers: bool,
) -> bool:
    """Return True iff the target model/cache is pure-GQA (no SWA, no recurrent, no local layers)."""
    if page_has_local_layers or not cache:
        return False
    for c in cache:
        if not _is_plain_kv_cache(c):
            return False
    if model is not None:
        model_layers = _resolve_model_layers(model)
        if model_layers is not None:
            concrete = _concrete_layer_count(model, model_layers)
            for idx in range(concrete):
                if _classify_model_layer(model_layers[idx]) != "full_attention":
                    return False
    return True


def _hydrate_mkkv(
    model: Optional[Any],
    cache: List[Any],
    page: MongrelKVPage,
    *,
    pos_offset: int,
    captured_token_origin: int,
    dtype: Any,
    rope_dim: Optional[int],
    rope_base: Optional[float],
    rope_type: Optional[str],
    allow_partial_layer_type_mismatch: bool,
    allow_verified_prefilled_swa: bool,
    manifest: Optional[Mapping[str, Any]] = None,
    hydrated_entry: Optional[_HydratedMlxPage] = None,
    hydrated_cache_store: Optional[Tuple[MongrelKVPageCache, Any]] = None,
) -> MongrelKVHydrationResult:
    _require_mlx()
    if _is_diffusion_model(model):
        raise MongrelKVCompatibilityError(
            "MongrelKV injection is not supported with diffusion models."
        )
    if _is_looped_model(model):
        raise MongrelKVCompatibilityError(
            "MKKV hydration is unsupported for looped/recurrent-depth models"
        )
    if page.scope not in SCOPE_TO_WIRE_ID:
        raise MongrelKVValidationError(f"Unknown MKKV scope {page.scope!r}")
    if not page.layers:
        raise MongrelKVValidationError("MKKV page contains zero layers")
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
    ):
        raise MongrelKVValidationError(
            f"pos_offset must be an integer >= 0, got {pos_offset!r}"
        )
    if (
        isinstance(captured_token_origin, bool)
        or not isinstance(captured_token_origin, int)
        or captured_token_origin < 0
    ):
        raise MongrelKVValidationError(
            f"captured_token_origin must be an integer >= 0, got {captured_token_origin!r}"
        )
    delta_pos = pos_offset - captured_token_origin
    if delta_pos != 0 and page.has_local_layers:
        raise MongrelKVCompatibilityError(
            "Non-zero RoPE delta (pos_offset - captured_token_origin) is unsupported "
            "for MKKV scopes containing local SWA layers"
        )

    is_mla = bool(getattr(page, "is_mla", False))
    for lv in page.layers:
        expected_mkkv_layer_kv_lengths(
            page.scope, lv.quant, page.n_tokens, page.n_kv_heads, lv.head_dim
        )

    model_layers = _resolve_model_layers(model) if model is not None else None
    if model_layers is not None:
        concrete_n = _concrete_layer_count(model, model_layers)
        recurrent_lids = [
            i
            for i in range(concrete_n)
            if _classify_model_layer(model_layers[i]) in ("gdn", "mamba2")
        ]
        if recurrent_lids:
            raise MongrelKVCompatibilityError(
                f"Stateless MKKV pages cannot hydrate hybrid recurrent model with "
                f"GDN/Mamba2 layers {recurrent_lids[:4]}; use MHSP or CHSP hybrid state pages"
            )

    n_cache = len(cache)
    populated_set = set()
    layer_offsets: set = set()
    mla_dims_by_layer: Dict[int, Tuple[int, int]] = {}
    if is_mla:
        if model_layers is None:
            raise MongrelKVCompatibilityError(
                "Hydrating MKKV generic_mla (scope_id=9) pages requires a target compressed-latent MLA model"
            )
        if page.n_kv_heads != 1:
            raise MongrelKVCompatibilityError(
                f"MKKV generic_mla requires n_kv_heads=1 for compressed latent cache, got {page.n_kv_heads}"
            )

    # Pass 1: validate layer bounds, types, model geometry, and cache offsets before staging.
    for lv in page.layers:
        lid = lv.layer_id
        if lid < 0 or lid >= n_cache:
            raise MongrelKVCompatibilityError(
                f"MKKV layer_id {lid} out of range for cache length {n_cache}"
            )
        target = cache[lid]
        if _is_arrays_cache(target):
            raise MongrelKVCompatibilityError(
                f"MKKV layer {lid} cannot hydrate into recurrent ArraysCache"
            )
        if is_mla or lv.is_global:
            if not _is_plain_kv_cache(target):
                raise MongrelKVCompatibilityError(
                    f"MKKV global layer {lid} requires KVCache, got {type(target).__name__}"
                )
        else:
            if not _is_any_kv_cache(target):
                raise MongrelKVCompatibilityError(
                    f"MKKV local layer {lid} requires RotatingKVCache/KVCache, got {type(target).__name__}"
                )

        if model_layers is not None:
            if lid >= len(model_layers):
                raise MongrelKVCompatibilityError(
                    f"MKKV layer_id {lid} out of range for model with {len(model_layers)} layers"
                )
            ml = model_layers[lid]
            ml_kind = _classify_model_layer(ml)
            attn = getattr(ml, "self_attn", None)
            if is_mla:
                if ml_kind != "mla_attention":
                    raise MongrelKVCompatibilityError(
                        f"MKKV generic_mla layer {lid} cannot hydrate into non-MLA layer kind {ml_kind!r}"
                    )
                kv_lora_rank, qk_rope_head_dim = _get_mla_layer_dims(attn)
                _validate_mla_layer_split(
                    lid,
                    kv_lora_rank=kv_lora_rank,
                    qk_rope_head_dim=qk_rope_head_dim,
                    layer_head_dim=lv.head_dim,
                    layer_quant=lv.quant,
                    manifest=manifest,
                )
                mla_dims_by_layer[lid] = (kv_lora_rank, qk_rope_head_dim)
            else:
                if ml_kind not in ("full_attention", "sliding_attention"):
                    raise MongrelKVCompatibilityError(
                        f"Non-MLA MKKV scope {page.scope!r} cannot hydrate into {ml_kind!r} layer {lid}"
                    )
                ltype = getattr(ml, "layer_type", None)
                if ltype is not None:
                    model_is_global = ltype == "full_attention"
                    if model_is_global != lv.is_global:
                        raise MongrelKVCompatibilityError(
                            f"MKKV layer {lid} is_global={lv.is_global} mismatches model layer_type={ltype!r}"
                        )
                if attn is not None:
                    m_nkv = getattr(attn, "n_kv_heads", None)
                    m_hd = getattr(attn, "head_dim", None)
                    if m_nkv is not None and int(m_nkv) != page.n_kv_heads:
                        raise MongrelKVCompatibilityError(
                            f"MKKV layer {lid} n_kv_heads={page.n_kv_heads} != model {m_nkv}"
                        )
                    if m_hd is not None and int(m_hd) != lv.head_dim:
                        raise MongrelKVCompatibilityError(
                            f"MKKV layer {lid} head_dim={lv.head_dim} != model {m_hd}"
                        )
        layer_offsets.add(int(target.offset))
        populated_set.add(lid)

    # Mandatory 100% KV-owning global full-attention / MLA layer coverage (spec/MKKV-v2.md §7).
    if model_layers is not None:
        concrete = _concrete_layer_count(model, model_layers)
        if is_mla:
            non_mla = [
                ml_idx
                for ml_idx in range(concrete)
                if _classify_model_layer(model_layers[ml_idx]) != "mla_attention"
            ]
            if non_mla:
                raise MongrelKVCompatibilityError(
                    f"MKKV generic_mla (scope_id=9) requires a pure compressed-latent MLA model; "
                    f"unsupported non-MLA concrete layer(s) {non_mla[:4]} present"
                )
            required_global = list(range(concrete))
        else:
            required_global = [
                ml_idx
                for ml_idx in range(concrete)
                if _classify_model_layer(model_layers[ml_idx]) == "full_attention"
            ]
        missing_model_global = [
            ml_idx for ml_idx in required_global if ml_idx not in populated_set
        ]
        if missing_model_global:
            raise MongrelKVCompatibilityError(
                f"MKKV scope {page.scope!r} leaves KV-owning global layer(s) "
                f"{missing_model_global} uncovered (model requires 100% global coverage: "
                f"{required_global}, page provides {list(page.layer_ids)})"
            )
    missing_cache_global = [
        lid
        for lid, c in enumerate(cache)
        if _is_plain_kv_cache(c) and lid not in populated_set
    ]
    if missing_cache_global:
        raise MongrelKVCompatibilityError(
            f"MKKV scope {page.scope!r} leaves KV-owning global cache layer(s) "
            f"{missing_cache_global} uncovered (100% global-layer coverage required)"
        )

    # Resolve pure-GQA partial/full prefix overlap (Issue 4) vs fail-closed mismatch.
    if len(layer_offsets) > 1:
        raise MongrelKVCompatibilityError(
            f"MKKV target layers have inconsistent cache offsets {sorted(layer_offsets)}"
        )
    existing_offset = next(iter(layer_offsets)) if layer_offsets else pos_offset
    page_end = pos_offset + page.n_tokens
    is_pure_gqa = (not is_mla) and _is_pure_gqa_mkkv_cache(
        model, cache, page.has_local_layers
    )
    source_token_start = 0
    load_tokens = page.n_tokens
    partial_overlap = False

    if existing_offset < pos_offset:
        raise MongrelKVCompatibilityError(
            f"MKKV target cache offset ({existing_offset}) < requested pos_offset ({pos_offset})"
        )
    if existing_offset > pos_offset:
        if not is_pure_gqa:
            raise MongrelKVCompatibilityError(
                f"MKKV target cache offset ({existing_offset}) != requested pos_offset ({pos_offset}); "
                "partial prefix overlap is only supported for complete pure-GQA global caches"
            )
        partial_overlap = True
        # Ensure full-page wire integrity even when slicing a suffix (spec/SECURITY.md §3.3).
        if hydrated_entry is None and not page.has_decoded_tensors:
            page.validate_numeric()
        if existing_offset >= page_end:
            return MongrelKVHydrationResult(
                format=f"mkkv_v{page.version}",
                n_tokens=0,
                pos_offset=pos_offset,
                populated_layers=(),
                untouched_swa_layers=(),
                extra_metadata={
                    "scope": page.scope,
                    "is_mixed_v2": page.is_mixed_v2,
                    "captured_token_origin": captured_token_origin,
                    "delta_pos": delta_pos,
                    "layer_quants": {lv.layer_id: lv.quant.label for lv in page.layers},
                    "partial_overlap": True,
                    "already_covered": True,
                    "source_token_start": page.n_tokens,
                    "page_n_tokens": page.n_tokens,
                    "effective_start_offset": existing_offset,
                    "injected_tokens": 0,
                    "hydrated_cache_hit": hydrated_entry is not None,
                },
            )
        source_token_start = existing_offset - pos_offset
        load_tokens = page_end - existing_offset

    # Guard against stale / prior-tenant SWA state in caller-supplied caches (spec/MKKV-v2.md §7).
    expired_swa_lids: List[int] = []
    for lid, c in enumerate(cache):
        if _is_rotating_kv_cache(c) and lid not in populated_set:
            if allow_verified_prefilled_swa and pos_offset > 0:
                if c.offset != pos_offset:
                    raise MongrelKVCompatibilityError(
                        f"Untouched SWA layer {lid} cache offset ({c.offset}) != verified prefilled pos_offset ({pos_offset})"
                    )
                if page.n_tokens >= c.max_size:
                    expired_swa_lids.append(lid)
            elif not c.empty() or c.offset != 0:
                raise MongrelKVCompatibilityError(
                    f"Untouched SWA layer {lid} cache is non-empty (offset={c.offset}); "
                    "refusing stale/unverified SWA state during sparse MKKV hydration"
                )
    expired_swa_set = set(expired_swa_lids)

    if not allow_partial_layer_type_mismatch:
        final_offsets_by_type: Dict[str, set] = {}
        for lid, c in enumerate(cache):
            if _is_rotating_kv_cache(c):
                kind = "sliding_attention"
            elif _is_plain_kv_cache(c):
                kind = "full_attention"
            else:
                continue
            final_off = (
                page_end
                if lid in populated_set
                else (0 if lid in expired_swa_set else c.offset)
            )
            final_offsets_by_type.setdefault(kind, set()).add(final_off)
        for kind, offs in final_offsets_by_type.items():
            if len(offs) > 1:
                raise MongrelKVCompatibilityError(
                    f"Partial scope {page.scope!r} leaves {kind} layers at inconsistent offsets {sorted(offs)}"
                )

    # Pass 2: stage MLX tensors (either from hydrated cache or direct MLX device dequant).
    staged: List[Tuple[int, Any, Any]] = []
    check_list: List[Any] = []
    bool_checks: List[Any] = []

    if hydrated_entry is not None and hydrated_entry.mkkv_layers is not None:
        for lid, k_cached, v_cached in hydrated_entry.mkkv_layers:
            if source_token_start > 0:
                staged.append(
                    (
                        lid,
                        k_cached[:, :, source_token_start:, :],
                        v_cached[:, :, source_token_start:, :],
                    )
                )
            else:
                staged.append((lid, k_cached, v_cached))
    else:
        for lv in page.layers:
            lid = lv.layer_id
            shape_thd = (page.n_tokens, page.n_kv_heads, lv.head_dim)
            ks = lv.k_scales_f16 if lv.k_scales_f16 is not None else b""
            vs = lv.v_scales_f16 if lv.v_scales_f16 is not None else b""
            k_q = lv.quant.k_storage_quant

            if is_mla:
                kv_lora_rank, qk_rope_head_dim = mla_dims_by_layer[lid]
                if delta_pos == 0 and not lv.quant.is_fwht and lv.k_data is not None:
                    k_full_mx, k_needs_check = _stage_mkkv_quant_wire_mx(
                        lv.k_data,
                        ks,
                        k_q,
                        shape_thd,
                        dtype,
                        token_start=source_token_start,
                        token_count=load_tokens,
                        bool_checks=bool_checks,
                    )
                    c_kv_mx = k_full_mx[..., :kv_lora_rank]
                    if qk_rope_head_dim > 0:
                        k_pe_mx = k_full_mx[..., kv_lora_rank:]
                    else:
                        k_pe_mx = mx.zeros((1, 1, load_tokens, 0), dtype=dtype)
                    if k_needs_check:
                        check_list.append(c_kv_mx)
                        if qk_rope_head_dim > 0:
                            check_list.append(k_pe_mx)
                else:
                    if lv.k is not None:
                        k_full_np = lv.k
                    else:
                        k_full_np, _ = lv.dequantize(
                            page.n_tokens, page.n_kv_heads, scope=page.scope
                        )
                    k_np = k_full_np[source_token_start : source_token_start + load_tokens]
                    c_kv_np = np.ascontiguousarray(k_np[..., :kv_lora_rank])
                    c_kv_mx = _cast_mx_lazy(
                        np.transpose(c_kv_np, (1, 0, 2))[None, ...], dtype
                    )
                    check_list.append(c_kv_mx)
                    if qk_rope_head_dim > 0:
                        k_pe_np = np.ascontiguousarray(k_np[..., kv_lora_rank:])
                        if delta_pos != 0:
                            if rope_dim is not None:
                                r_dim = int(rope_dim)
                                r_base = float(
                                    rope_base if rope_base is not None else 10000.0
                                )
                                r_type = str(
                                    rope_type if rope_type is not None else "traditional"
                                )
                                r_freq_scale = 1.0
                            else:
                                r_dim, r_base, r_type, r_freq_scale = (
                                    _infer_layer_rope_params(
                                        model, lid, qk_rope_head_dim
                                    )
                                )
                            k_pe_np = rebase_partial_rope_keys(
                                k_pe_np,
                                delta_pos=delta_pos,
                                rope_dim=r_dim,
                                rope_base=r_base,
                                rope_type=r_type,
                                freq_scale=r_freq_scale,
                            )
                        k_pe_mx = _cast_mx_lazy(
                            np.transpose(k_pe_np, (1, 0, 2))[None, ...], dtype
                        )
                        check_list.append(k_pe_mx)
                    else:
                        k_pe_mx = mx.zeros((1, 1, load_tokens, 0), dtype=dtype)
                staged.append((lid, c_kv_mx, k_pe_mx))
                continue

            v_q = lv.quant.v_storage_quant
            if v_q is None:
                raise MongrelKVCompatibilityError(
                    f"MKKV layer {lid} quant {lv.quant.label!r} has no V plane"
                )
            v_needs_fwht = lv.quant in (
                KvQuantKind.K_INT8_V_INT4_G32_FWHT,
                KvQuantKind.K_INT4_V_INT4_G32_FWHT,
            )

            if delta_pos == 0 and lv.k_data is not None:
                k_mx, k_needs_check = _stage_mkkv_quant_wire_mx(
                    lv.k_data,
                    ks,
                    k_q,
                    shape_thd,
                    dtype,
                    token_start=source_token_start,
                    token_count=load_tokens,
                    bool_checks=bool_checks,
                )
                if k_needs_check:
                    check_list.append(k_mx)
            else:
                if lv.k is not None:
                    k_np = lv.k[source_token_start : source_token_start + load_tokens]
                elif lv.k_data is not None:
                    k_full = dequantize_mkkv_tensor(lv.k_data, ks, k_q, shape_thd)
                    k_np = k_full[source_token_start : source_token_start + load_tokens]
                else:
                    raise MongrelKVValidationError(
                        f"MKKV layer {lid} has neither decoded K tensor nor raw wire bytes"
                    )
                if delta_pos != 0:
                    if rope_dim is not None:
                        r_dim = int(rope_dim)
                        r_base = float(
                            rope_base if rope_base is not None else 1_000_000.0
                        )
                        r_type = str(
                            rope_type if rope_type is not None else "proportional"
                        )
                        r_freq_scale = 1.0
                    elif model is not None:
                        r_dim, r_base, r_type, r_freq_scale = _infer_layer_rope_params(
                            model, lid, lv.head_dim
                        )
                    else:
                        raise MongrelKVCompatibilityError(
                            "Non-zero RoPE delta requires either a model with resolvable RoPE parameters "
                            "or explicit rope_dim/rope_base/rope_type arguments"
                        )
                    # Critical Issue 4 invariant: delta_pos = pos_offset - captured_token_origin (never double-shifted!).
                    k_np = rebase_partial_rope_keys(
                        k_np,
                        delta_pos=delta_pos,
                        rope_dim=r_dim,
                        rope_base=r_base,
                        rope_type=r_type,
                        freq_scale=r_freq_scale,
                    )
                k_mx = _cast_mx_lazy(np.transpose(k_np, (1, 0, 2))[None, ...], dtype)
                check_list.append(k_mx)

            # Non-FWHT V wire bytes stage directly on MLX device; FWHT V applies exact FP64 inverse H_d first.
            if lv.v_data is not None and not v_needs_fwht:
                v_mx, v_needs_check = _stage_mkkv_quant_wire_mx(
                    lv.v_data,
                    vs,
                    v_q,
                    shape_thd,
                    dtype,
                    token_start=source_token_start,
                    token_count=load_tokens,
                    bool_checks=bool_checks,
                )
                if v_needs_check:
                    check_list.append(v_mx)
            elif lv.v is not None:
                v_np = lv.v[source_token_start : source_token_start + load_tokens]
                v_mx = _cast_mx_lazy(np.transpose(v_np, (1, 0, 2))[None, ...], dtype)
                check_list.append(v_mx)
            elif lv.v_data is not None:
                row_el = page.n_kv_heads * lv.head_dim
                g_per_row = row_el // 32
                d_start = (source_token_start * row_el) // 2
                d_end = ((source_token_start + load_tokens) * row_el) // 2
                s_start = source_token_start * g_per_row * 2
                s_end = (source_token_start + load_tokens) * g_per_row * 2
                v_rot = dequantize_mkkv_tensor(
                    lv.v_data[d_start:d_end],
                    vs[s_start:s_end],
                    v_q,
                    (load_tokens, page.n_kv_heads, lv.head_dim),
                )
                v_np = fwht_f32_last_dim(v_rot)
                v_mx = _cast_mx_lazy(np.transpose(v_np, (1, 0, 2))[None, ...], dtype)
                check_list.append(v_mx)
            else:
                raise MongrelKVValidationError(
                    f"MKKV layer {lid} has neither decoded V tensor nor raw wire bytes"
                )

            staged.append((lid, k_mx, v_mx))

        if staged:
            staged_arrs = [arr for _, k_mx, v_mx in staged for arr in (k_mx, v_mx)]
            _eval_and_verify_finite_mx(
                staged_arrs, check_list, dtype, bool_checks=bool_checks
            )
            if hydrated_cache_store is not None and source_token_start == 0:
                pcache, hkey, h_tenant, h_epoch = hydrated_cache_store
                entry = _HydratedMlxPage(
                    format=f"mkkv_v{page.version}",
                    n_tokens=page.n_tokens,
                    memory_bytes=256 + _estimate_mlx_arrays_bytes(staged_arrs),
                    mkkv_layers=tuple(staged),
                    mkkv_has_local_layers=page.has_local_layers,
                    mkkv_scope=page.scope,
                    mkkv_meta={
                        "scope": page.scope,
                        "is_mixed_v2": page.is_mixed_v2,
                        "layer_quants": {
                            lv.layer_id: lv.quant.label for lv in page.layers
                        },
                    },
                )
                pcache.put_hydrated_if_current(
                    hkey,
                    entry,
                    entry.memory_bytes,
                    tenant_id=h_tenant,
                    expected_epoch=h_epoch,
                )

    # Phase 2 transactional commit with per-entry try/except rollback (F2).
    saved_states = [
        (
            cache[lid],
            cache[lid].keys,
            cache[lid].values,
            cache[lid].offset,
            getattr(cache[lid], "_idx", None),
        )
        for lid, _, _ in staged
    ]
    saved_expired_swa = [
        (
            cache[lid],
            cache[lid].keys,
            cache[lid].values,
            cache[lid].offset,
            getattr(cache[lid], "_idx", None),
        )
        for lid in expired_swa_lids
    ]
    try:
        for lid, k_mx, v_mx in staged:
            cache[lid].update_and_fetch(k_mx, v_mx)
        for lid in expired_swa_lids:
            cache[lid].keys = None
            cache[lid].values = None
            cache[lid].offset = 0
            if hasattr(cache[lid], "_idx"):
                cache[lid]._idx = 0
    except Exception:
        _rollback_kv_entries(saved_states)
        _rollback_kv_entries(saved_expired_swa)
        raise

    untouched_swa = tuple(
        lid
        for lid, c in enumerate(cache)
        if _is_rotating_kv_cache(c) and lid not in populated_set
    )
    return MongrelKVHydrationResult(
        format=f"mkkv_v{page.version}",
        n_tokens=load_tokens,
        pos_offset=pos_offset,
        populated_layers=tuple(lid for lid, _, _ in staged),
        untouched_swa_layers=untouched_swa,
        extra_metadata={
            "scope": page.scope,
            "is_mixed_v2": page.is_mixed_v2,
            "captured_token_origin": captured_token_origin,
            "delta_pos": delta_pos,
            "layer_quants": {lv.layer_id: lv.quant.label for lv in page.layers},
            "partial_overlap": partial_overlap,
            "source_token_start": source_token_start,
            "page_n_tokens": page.n_tokens,
            "effective_start_offset": existing_offset,
            "injected_tokens": load_tokens,
            "hydrated_cache_hit": hydrated_entry is not None,
        },
    )


def _hydrate_mhsp(
    model: Optional[Any],
    cache: List[Any],
    page: Qwen4StatePage,
    *,
    pos_offset: int,
    dtype: Any,
    ple_eos_token_id: Optional[int],
    hydrated_entry: Optional[_HydratedMlxPage] = None,
    hydrated_cache_store: Optional[Tuple[MongrelKVPageCache, Any]] = None,
) -> MongrelKVHydrationResult:
    _require_mlx()
    if pos_offset != 0:
        raise MongrelKVCompatibilityError(
            "MHSP hybrid-state pages are full prefix snapshots and require pos_offset == 0"
        )
    if page.multimodal is not None and (
        page.multimodal.has_media or page.multimodal.has_canvas_mrope
    ):
        raise MongrelKVCompatibilityError(
            "MHSP v3 multimodal pages with media or Canvas M-RoPE are not supported by text-only MLX hydration"
        )
    if hydrated_entry is None and not page.tensors_decoded:
        raise MongrelKVValidationError(
            "Cannot hydrate metadata-only MHSP page without decoded tensors or raw_blob"
        )
    hdr = page.header
    n_pos = page.envelope.n_pos
    if len(cache) != hdr.n_layers:
        raise MongrelKVCompatibilityError(
            f"MHSP header declares n_layers={hdr.n_layers}, but model cache has {len(cache)} entries"
        )

    model_layers = _resolve_model_layers(model) if model is not None else None
    if model_layers is not None and len(model_layers) != hdr.n_layers:
        raise MongrelKVCompatibilityError(
            f"MHSP n_layers={hdr.n_layers} != model layers {len(model_layers)}"
        )

    if model is not None:
        raw_args = getattr(model, "args", None)
        text_args = getattr(raw_args, "text", None) or raw_args
        if text_args is not None:
            for attr, exp in (
                ("hidden_size", hdr.hidden),
                ("vocab_size", hdr.vocab),
                ("hc_count", hdr.hc),
                ("ple_conv_kernel_size", hdr.ple_conv_k),
                ("ngram_size", hdr.ple_ngram),
            ):
                val = getattr(text_args, attr, None)
                if val is not None and int(val) != exp:
                    raise MongrelKVCompatibilityError(
                        f"MHSP {attr}={exp} mismatches model {val}"
                    )

    ple_cache_indices = [
        i
        for i, c in enumerate(cache)
        if _is_arrays_cache(c) and len(c.cache) >= 4
    ]
    if ple_cache_indices and ple_cache_indices != [hdr.ple_index]:
        raise MongrelKVCompatibilityError(
            f"MHSP ple_index={hdr.ple_index} mismatches cache PLE layer(s) {ple_cache_indices}"
        )

    resolved_ple_eos = ple_eos_token_id
    if model_layers is not None:
        model_ple_indices = [
            i
            for i, ml in enumerate(model_layers)
            if getattr(ml, "ple", None) is not None
        ]
        if model_ple_indices:
            if model_ple_indices != [hdr.ple_index]:
                raise MongrelKVCompatibilityError(
                    f"MHSP ple_index={hdr.ple_index} mismatches model PLE layer(s) {model_ple_indices}"
                )
            ple_cache = cache[hdr.ple_index]
            if not _is_arrays_cache(ple_cache) or len(ple_cache.cache) < 4:
                raise MongrelKVCompatibilityError(
                    f"MHSP PLE layer {hdr.ple_index} requires ArraysCache(size>=4)"
                )
            ple_mod = model_layers[hdr.ple_index].ple
            if int(getattr(ple_mod, "d", hdr.hidden)) != hdr.hidden:
                raise MongrelKVCompatibilityError(
                    f"MHSP hidden={hdr.hidden} mismatches model PLE d={ple_mod.d}"
                )
            if int(getattr(ple_mod, "hc", hdr.hc)) != hdr.hc:
                raise MongrelKVCompatibilityError(
                    f"MHSP hc={hdr.hc} mismatches model PLE hc={ple_mod.hc}"
                )
            exp_conv_len = (hdr.ple_conv_k - 1) * hdr.ple_ngram
            if (
                int(getattr(ple_mod, "short_conv_state_len", exp_conv_len))
                != exp_conv_len
            ):
                raise MongrelKVCompatibilityError(
                    f"MHSP PLE conv length {exp_conv_len} mismatches model {ple_mod.short_conv_state_len}"
                )
            if hasattr(ple_mod, "ple_embedding"):
                if (
                    int(getattr(ple_mod.ple_embedding, "ngram_size", hdr.ple_ngram))
                    != hdr.ple_ngram
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP ple_ngram={hdr.ple_ngram} mismatches model {ple_mod.ple_embedding.ngram_size}"
                    )
                model_eos = int(ple_mod.ple_embedding.eos_token_id)
                if resolved_ple_eos is None:
                    resolved_ple_eos = model_eos
                elif resolved_ple_eos != model_eos:
                    raise MongrelKVCompatibilityError(
                        f"ple_eos_token_id ({resolved_ple_eos}) != model PLE eos_token_id ({model_eos})"
                    )
    if resolved_ple_eos is None:
        resolved_ple_eos = 0

    staged_qsa: List[
        Tuple[int, Any, Any, Optional[Tuple[Any, Any]]]
    ] = []
    staged_gdn: List[
        Tuple[int, Any, Any, Optional[Any], Optional[Any]]
    ] = []
    check_list_mhsp: List[Any] = []
    bool_checks_mhsp: List[Any] = []
    mtp_kv_present = False
    ple_hydrated = False

    if (
        hydrated_entry is not None
        and hydrated_entry.mhsp_qsa is not None
        and hydrated_entry.mhsp_gdn is not None
    ):
        for lid, k_mx, v_mx, idx_pair in hydrated_entry.mhsp_qsa:
            target = cache[lid]
            if _is_cache_list(target):
                if len(target.caches) < 2 or not (
                    _is_plain_kv_cache(target[0]) and _is_plain_kv_cache(target[1])
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} CacheList must hold (KVCache, KVCache)"
                    )
                if not target[0].empty() or not target[1].empty():
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} target cache must be empty before hydration"
                    )
                if idx_pair is None:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} missing indexer state required by CacheList(KVCache, KVCache)"
                    )
            elif _is_plain_kv_cache(target):
                if not target.empty():
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} target KVCache must be empty before hydration"
                    )
            else:
                raise MongrelKVCompatibilityError(
                    f"MHSP QSA layer {lid} requires CacheList or KVCache, got {type(target).__name__}"
                )
            staged_qsa.append((lid, k_mx, v_mx, idx_pair))
        for lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx in hydrated_entry.mhsp_gdn:
            target = cache[lid]
            if not _is_arrays_cache(target) or len(target.cache) < 2:
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} requires ArraysCache(size>=2), got {type(target).__name__}"
                )
            if not target.empty():
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} target ArraysCache must be empty before hydration"
                )
            if lid == hdr.ple_index and len(target.cache) >= 4:
                ple_hydrated = True
            staged_gdn.append((lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx))
        if ple_cache_indices and not ple_hydrated:
            raise MongrelKVCompatibilityError(
                f"MHSP did not populate model PLE layer {hdr.ple_index}"
            )
        mtp_kv_present = hydrated_entry.mhsp_mtp_kv_present
        last_h_nextn_mx = hydrated_entry.mhsp_last_h_nextn
    else:
        for layer in page.layers:
            row = layer.row
            if row.layer_type == MHSP_LAYER_TYPE_MTP:
                mtp_kv_present = layer.k_bytes is not None
                continue
            lid = row.layer_id
            target = cache[lid]
            if row.layer_type == MHSP_LAYER_TYPE_QSA:
                if _is_cache_list(target):
                    if len(target.caches) < 2 or not (
                        _is_plain_kv_cache(target[0])
                        and _is_plain_kv_cache(target[1])
                    ):
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} CacheList must hold (KVCache, KVCache)"
                        )
                    if not target[0].empty() or not target[1].empty():
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} target cache must be empty before hydration"
                        )
                    has_idx_cache = True
                elif _is_plain_kv_cache(target):
                    if not target.empty():
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} target KVCache must be empty before hydration"
                        )
                    has_idx_cache = False
                else:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} requires CacheList or KVCache, got {type(target).__name__}"
                    )

                if model_layers is not None:
                    attn = getattr(model_layers[lid], "self_attn", None)
                    if attn is None:
                        raise MongrelKVCompatibilityError(
                            f"Model layer {lid} is not a QSA attention layer"
                        )
                    if (
                        int(attn.n_kv_heads) != hdr.n_kv_heads
                        or int(attn.head_dim) != hdr.head_dim
                    ):
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} KV geometry mismatches model"
                        )
                    idx_mod = getattr(attn, "indexer", None)
                    if idx_mod is not None:
                        if int(idx_mod.head_dim) != hdr.idx_hd:
                            raise MongrelKVCompatibilityError(
                                f"MHSP QSA layer {lid} indexer head_dim={hdr.idx_hd} != model {idx_mod.head_dim}"
                            )
                        if int(idx_mod.compress_ratio) != hdr.idx_kpool:
                            raise MongrelKVCompatibilityError(
                                f"MHSP QSA layer {lid} idx_kpool={hdr.idx_kpool} != model {idx_mod.compress_ratio}"
                            )
                        if row.pool_stride != int(idx_mod.compress_ratio):
                            raise MongrelKVCompatibilityError(
                                f"MHSP QSA layer {lid} pool_stride={row.pool_stride} != model {idx_mod.compress_ratio}"
                            )

                if layer.k_bytes is None or layer.v_bytes is None:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} missing KV payload"
                    )
                kv_shape = (n_pos, hdr.n_kv_heads, hdr.head_dim)
                k_mx, k_chk = _stage_hybrid_kv_mx(
                    layer.k_bytes,
                    hdr.kv_type,
                    kv_shape,
                    dtype,
                    bool_checks=bool_checks_mhsp,
                )
                v_mx, v_chk = _stage_hybrid_kv_mx(
                    layer.v_bytes,
                    hdr.kv_type,
                    kv_shape,
                    dtype,
                    bool_checks=bool_checks_mhsp,
                )
                if k_chk:
                    check_list_mhsp.append(k_mx)
                if v_chk:
                    check_list_mhsp.append(v_mx)

                idx_pair: Optional[Tuple[Any, Any]] = None
                if has_idx_cache:
                    if layer.indexer is None:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} missing indexer state required by CacheList(KVCache, KVCache)"
                        )
                    if row.pool_stride > MHSP_INDEXER_RING_ENTRIES:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} pool_stride={row.pool_stride} exceeds ring capacity {MHSP_INDEXER_RING_ENTRIES}"
                        )
                    idx_stage_bytes = 2 * n_pos * hdr.idx_hd * 4
                    if idx_stage_bytes > MAX_HYBRID_PAGE_BYTES:
                        raise MongrelKVValidationError(
                            f"MHSP QSA layer {lid} indexer staging size {idx_stage_bytes} exceeds {MAX_HYBRID_PAGE_BYTES}"
                        )
                    raw_k_buf = np.zeros((1, 1, n_pos, hdr.idx_hd), dtype=np.float32)
                    ring_start = max(0, n_pos - MHSP_INDEXER_RING_ENTRIES)
                    if n_pos > ring_start:
                        ring_slots = np.arange(ring_start, n_pos, dtype=np.intp) & (
                            MHSP_INDEXER_RING_ENTRIES - 1
                        )
                        raw_k_buf[0, 0, ring_start:n_pos, :] = layer.indexer.ring[
                            ring_slots
                        ]
                    blk_v_buf = np.zeros((1, 1, n_pos, hdr.idx_hd), dtype=np.float32)
                    stride = row.pool_stride
                    if row.n_pool > 0:
                        blk_v_buf[
                            0, 0, stride - 1 : row.n_pool * stride : stride, :
                        ] = layer.indexer.pooled_keys[: row.n_pool]
                    idx_pair = (
                        _cast_mx_lazy(raw_k_buf, dtype),
                        _cast_mx_lazy(blk_v_buf, dtype),
                    )
                staged_qsa.append((lid, k_mx, v_mx, idx_pair))

            elif row.layer_type == MHSP_LAYER_TYPE_GDN:
                if not _is_arrays_cache(target) or len(target.cache) < 2:
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} requires ArraysCache(size>=2), got {type(target).__name__}"
                    )
                if not target.empty():
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} target ArraysCache must be empty before hydration"
                    )
                if model_layers is not None:
                    lin = getattr(model_layers[lid], "linear_attn", None)
                    if lin is None:
                        raise MongrelKVCompatibilityError(
                            f"Model layer {lid} is not a GatedDeltaNet linear_attention layer"
                        )
                    if (
                        int(lin.n_k) != hdr.gdn_nk
                        or int(lin.n_v) != hdr.gdn_nv
                        or int(lin.dk) != hdr.gdn_dk
                        or int(lin.dv) != hdr.gdn_dv
                        or int(lin.conv_kernel_size) != hdr.gdn_dconv
                    ):
                        raise MongrelKVCompatibilityError(
                            f"MHSP GDN layer {lid} geometry mismatches model"
                        )
                if (
                    layer.gdn is None
                    or layer.gdn.conv_state is None
                    or (
                        layer.gdn.state is None
                        and layer.gdn.raw_state_bytes is None
                    )
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} missing conv_state or recurrent state"
                    )
                conv_mx = _cast_mx_lazy(layer.gdn.conv_state[None, ...], dtype)
                if layer.gdn.raw_state_bytes is not None:
                    state_mx = _stage_recurrent_state_mx(
                        layer.gdn.raw_state_bytes,
                        (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk),
                        page.recurrent_quant,
                        bool_checks=bool_checks_mhsp,
                    )
                else:
                    assert layer.gdn.state is not None
                    state_mx = mx.array(layer.gdn.state[None, ...], dtype=mx.float32)

                ple_conv_mx = None
                ple_tok_mx = None
                if lid == hdr.ple_index and len(target.cache) >= 4:
                    ple_len = (hdr.ple_conv_k - 1) * hdr.ple_ngram
                    ple_dim = hdr.hc * hdr.hidden
                    ple_conv_mx = _cast_mx_lazy(
                        page.ple_conv.reshape(1, ple_len, ple_dim), dtype
                    )
                    hist_need = max(0, hdr.ple_ngram - 1)
                    if hist_need > 0:
                        tail = page.tok_hist[-hist_need:].tolist()
                        if len(tail) < hist_need:
                            tail = [resolved_ple_eos] * (hist_need - len(tail)) + tail
                        xored = [int(t) ^ int(resolved_ple_eos) for t in tail]
                        ple_tok_mx = mx.array([xored], dtype=mx.int32)
                    ple_hydrated = True
                staged_gdn.append((lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx))

        if ple_cache_indices and not ple_hydrated:
            raise MongrelKVCompatibilityError(
                f"MHSP did not populate model PLE layer {hdr.ple_index}"
            )

        last_h_nextn_mx = mx.array(page.last_h_nextn, dtype=mx.float32)
        eval_list: List[Any] = [last_h_nextn_mx]
        for _, k_mx, v_mx, idx_pair in staged_qsa:
            eval_list.extend((k_mx, v_mx))
            if idx_pair is not None:
                eval_list.extend(idx_pair)
                check_list_mhsp.extend(idx_pair)
        for _, conv_mx, state_mx, ple_conv_mx, ple_tok_mx in staged_gdn:
            eval_list.extend((conv_mx, state_mx))
            check_list_mhsp.append(conv_mx)
            if ple_conv_mx is not None:
                eval_list.append(ple_conv_mx)
                check_list_mhsp.append(ple_conv_mx)
            if ple_tok_mx is not None:
                eval_list.append(ple_tok_mx)
        _eval_and_verify_finite_mx(
            eval_list, check_list_mhsp, dtype, bool_checks=bool_checks_mhsp
        )
        if hydrated_cache_store is not None:
            pcache, hkey, h_tenant, h_epoch = hydrated_cache_store
            entry = _HydratedMlxPage(
                format=f"mhsp_v{page.envelope.version}",
                n_tokens=n_pos,
                memory_bytes=256 + _estimate_mlx_arrays_bytes(eval_list),
                mhsp_qsa=tuple(staged_qsa),
                mhsp_gdn=tuple(staged_gdn),
                mhsp_mtp_kv_present=mtp_kv_present,
                mhsp_last_h_nextn=last_h_nextn_mx,
                mhsp_meta={
                    "recurrent_quant": page.recurrent_quant.label,
                    "kv_type": "f16" if hdr.kv_type == Qwen4KvType.F16 else "q8_0",
                    "ple_index": hdr.ple_index,
                },
            )
            pcache.put_hydrated_if_current(
                hkey,
                entry,
                entry.memory_bytes,
                tenant_id=h_tenant,
                expected_epoch=h_epoch,
            )

    # Phase 2 transactional commit with per-entry try/except rollback (F2).
    saved_qsa = []
    for lid, _, _, idx_pair in staged_qsa:
        target = cache[lid]
        if _is_cache_list(target):
            c0 = target[0]
            c1 = target[1] if idx_pair is not None else None
            saved_qsa.append(
                (
                    c0,
                    c0.keys,
                    c0.values,
                    c0.offset,
                    getattr(c0, "_idx", None),
                )
            )
            if c1 is not None:
                saved_qsa.append(
                    (
                        c1,
                        c1.keys,
                        c1.values,
                        c1.offset,
                        getattr(c1, "_idx", None),
                    )
                )
        else:
            saved_qsa.append(
                (
                    target,
                    target.keys,
                    target.values,
                    target.offset,
                    getattr(target, "_idx", None),
                )
            )
    saved_gdn = [(cache[lid], list(cache[lid].cache)) for lid, _, _, _, _ in staged_gdn]
    try:
        for lid, k_mx, v_mx, idx_pair in staged_qsa:
            target = cache[lid]
            if _is_cache_list(target):
                target[0].update_and_fetch(k_mx, v_mx)
                if idx_pair is not None:
                    target[1].update_and_fetch(idx_pair[0], idx_pair[1])
            else:
                target.update_and_fetch(k_mx, v_mx)
        for lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx in staged_gdn:
            target = cache[lid]
            target[0] = conv_mx
            target[1] = state_mx
            if ple_conv_mx is not None:
                target[2] = ple_conv_mx
            if ple_tok_mx is not None:
                target[3] = ple_tok_mx
    except Exception:
        _rollback_kv_entries(saved_qsa)
        _rollback_array_entries(saved_gdn)
        raise

    return MongrelKVHydrationResult(
        format=f"mhsp_v{page.envelope.version}",
        n_tokens=n_pos,
        pos_offset=0,
        populated_layers=tuple(lid for lid, _, _, _ in staged_qsa),
        recurrent_layers=tuple(lid for lid, _, _, _, _ in staged_gdn),
        mtp_kv_present=mtp_kv_present,
        last_h_nextn=last_h_nextn_mx,
        extra_metadata={
            "recurrent_quant": page.recurrent_quant.label,
            "kv_type": "f16" if hdr.kv_type == Qwen4KvType.F16 else "q8_0",
            "ple_index": hdr.ple_index,
            "hydrated_cache_hit": hydrated_entry is not None,
        },
    )


def _hydrate_chsp(
    model: Optional[Any],
    cache: List[Any],
    page: CascadeStatePage,
    *,
    pos_offset: int,
    dtype: Any,
    hydrated_entry: Optional[_HydratedMlxPage] = None,
    hydrated_cache_store: Optional[Tuple[MongrelKVPageCache, Any]] = None,
) -> MongrelKVHydrationResult:
    _require_mlx()
    if pos_offset != 0:
        raise MongrelKVCompatibilityError(
            "CHSP hybrid-state pages are full prefix snapshots and require pos_offset == 0"
        )
    if hydrated_entry is None and not page.tensors_decoded:
        raise MongrelKVValidationError(
            "Cannot hydrate metadata-only CHSP page without decoded tensors or raw_blob"
        )
    hdr = page.header
    n_pos = page.envelope.n_pos
    expected_entries = hdr.n_mamba + hdr.n_attn
    if len(cache) != expected_entries:
        raise MongrelKVCompatibilityError(
            f"CHSP expects {expected_entries} cache entries ({hdr.n_mamba} Mamba + {hdr.n_attn} Attn), got {len(cache)}"
        )

    pattern_slots: List[str] = []
    if hdr.layer_pattern:
        try:
            pat_str = hdr.layer_pattern.decode("ascii")
        except UnicodeDecodeError as exc:
            raise MongrelKVValidationError(
                "CHSP layer_pattern must be valid ASCII"
            ) from exc
        for ch in pat_str:
            if ch == "M":
                pattern_slots.append("M")
            elif ch in ("*", "A"):
                pattern_slots.append("*")
            elif ch in ("E", "-"):
                continue
            else:
                raise MongrelKVValidationError(
                    f"CHSP layer_pattern contains unsupported char {ch!r}"
                )
        if len(pattern_slots) != expected_entries:
            raise MongrelKVCompatibilityError(
                f"CHSP layer_pattern has {len(pattern_slots)} stateful layers != n_mamba+n_attn ({expected_entries})"
            )

    if model is not None:
        args = getattr(model, "args", None)
        if args is not None:
            for attr, exp in (
                ("mamba_num_heads", hdr.ssm_n_heads),
                ("mamba_head_dim", hdr.ssm_head_dim),
                ("ssm_state_size", hdr.ssm_state_size),
                ("conv_kernel", hdr.ssm_conv_kernel),
                ("n_groups", hdr.ssm_n_groups),
                ("num_key_value_heads", hdr.n_kv_heads),
            ):
                val = getattr(args, attr, None)
                if val is not None and int(val) != exp:
                    raise MongrelKVCompatibilityError(
                        f"CHSP {attr}={exp} mismatches model {val}"
                    )
            m_hd = getattr(args, "head_dim", None)
            if m_hd is None and getattr(args, "num_attention_heads", None):
                m_hd = int(args.hidden_size) // int(args.num_attention_heads)
            if m_hd is not None and int(m_hd) != hdr.head_dim:
                raise MongrelKVCompatibilityError(
                    f"CHSP head_dim={hdr.head_dim} mismatches model {m_hd}"
                )

    try:
        pos_contract_str = hdr.position_contract.decode("ascii")
    except UnicodeDecodeError as exc:
        raise MongrelKVValidationError(
            "CHSP position_contract must be valid ASCII"
        ) from exc

    staged_mamba: List[Tuple[int, Any, Any]] = []
    staged_attn: List[Tuple[int, Any, Any]] = []
    check_list_chsp: List[Any] = []
    bool_checks_chsp: List[Any] = []

    if (
        hydrated_entry is not None
        and hydrated_entry.chsp_mamba is not None
        and hydrated_entry.chsp_attn is not None
    ):
        for c_idx, conv_mx, ssm_mx in hydrated_entry.chsp_mamba:
            target = cache[c_idx]
            if not _is_arrays_cache(target) or len(target.cache) < 2:
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] ArraysCache requires size >= 2"
                )
            if not target.empty():
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] ArraysCache must be empty before hydration"
                )
            staged_mamba.append((c_idx, conv_mx, ssm_mx))
        for c_idx, k_mx, v_mx in hydrated_entry.chsp_attn:
            target = cache[c_idx]
            if not _is_plain_kv_cache(target):
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] requires KVCache"
                )
            if not target.empty():
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] KVCache must be empty before hydration"
                )
            staged_attn.append((c_idx, k_mx, v_mx))
        last_hidden_mx = hydrated_entry.chsp_last_hidden
    else:
        mamba_idx = 0
        attn_idx = 0
        for c_idx, target in enumerate(cache):
            expected_slot = pattern_slots[c_idx] if pattern_slots else None
            if _is_arrays_cache(target):
                if expected_slot is not None and expected_slot != "M":
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] is ArraysCache but layer_pattern expects attention"
                    )
                if len(target.cache) < 2:
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] ArraysCache requires size >= 2"
                    )
                if not target.empty():
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] ArraysCache must be empty before hydration"
                    )
                if mamba_idx >= hdr.n_mamba:
                    raise MongrelKVCompatibilityError(
                        f"Model cache has more ArraysCache entries than CHSP n_mamba={hdr.n_mamba}"
                    )
                mlayer = page.mamba_layers[mamba_idx]
                conv_mx = _cast_mx_lazy(mlayer.conv_state[None, ...], dtype)
                if mlayer.raw_state_bytes is not None:
                    ssm_mx = _stage_recurrent_state_mx(
                        mlayer.raw_state_bytes,
                        (hdr.ssm_n_heads, hdr.ssm_head_dim, hdr.ssm_state_size),
                        page.recurrent_quant,
                        bool_checks=bool_checks_chsp,
                    )
                else:
                    assert mlayer.ssm_state is not None
                    ssm_mx = mx.array(mlayer.ssm_state[None, ...], dtype=mx.float32)
                staged_mamba.append((c_idx, conv_mx, ssm_mx))
                mamba_idx += 1
            elif _is_plain_kv_cache(target):
                if expected_slot is not None and expected_slot != "*":
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] is KVCache but layer_pattern expects Mamba"
                    )
                if not target.empty():
                    raise MongrelKVCompatibilityError(
                        f"CHSP cache[{c_idx}] KVCache must be empty before hydration"
                    )
                if attn_idx >= hdr.n_attn:
                    raise MongrelKVCompatibilityError(
                        f"Model cache has more KVCache entries than CHSP n_attn={hdr.n_attn}"
                    )
                alayer = page.attn_layers[attn_idx]
                kv_shape = (n_pos, hdr.n_kv_heads, hdr.head_dim)
                k_mx, k_chk = _stage_hybrid_kv_mx(
                    alayer.k_bytes,
                    hdr.kv_type,
                    kv_shape,
                    dtype,
                    bool_checks=bool_checks_chsp,
                )
                v_mx, v_chk = _stage_hybrid_kv_mx(
                    alayer.v_bytes,
                    hdr.kv_type,
                    kv_shape,
                    dtype,
                    bool_checks=bool_checks_chsp,
                )
                if k_chk:
                    check_list_chsp.append(k_mx)
                if v_chk:
                    check_list_chsp.append(v_mx)
                staged_attn.append((c_idx, k_mx, v_mx))
                attn_idx += 1
            else:
                raise MongrelKVCompatibilityError(
                    f"CHSP cache[{c_idx}] unsupported cache type {type(target).__name__}"
                )

        if mamba_idx != hdr.n_mamba or attn_idx != hdr.n_attn:
            raise MongrelKVCompatibilityError(
                f"CHSP slot count mismatch: hydrated ({mamba_idx} Mamba, {attn_idx} Attn), "
                f"expected ({hdr.n_mamba}, {hdr.n_attn})"
            )

        last_hidden_mx = mx.array(page.last_hidden, dtype=mx.float32)
        eval_list: List[Any] = [last_hidden_mx]
        for _, conv_mx, ssm_mx in staged_mamba:
            eval_list.extend((conv_mx, ssm_mx))
            check_list_chsp.append(conv_mx)
        for _, k_mx, v_mx in staged_attn:
            eval_list.extend((k_mx, v_mx))
        _eval_and_verify_finite_mx(
            eval_list, check_list_chsp, dtype, bool_checks=bool_checks_chsp
        )
        if hydrated_cache_store is not None:
            pcache, hkey, h_tenant, h_epoch = hydrated_cache_store
            entry = _HydratedMlxPage(
                format=f"chsp_v{page.envelope.version}",
                n_tokens=n_pos,
                memory_bytes=256 + _estimate_mlx_arrays_bytes(eval_list),
                chsp_mamba=tuple(staged_mamba),
                chsp_attn=tuple(staged_attn),
                chsp_last_hidden=last_hidden_mx,
                chsp_meta={
                    "recurrent_quant": page.recurrent_quant.label,
                    "kv_type": "f16" if hdr.kv_type == CascadeKvType.F16 else "q8_0",
                    "position_contract": pos_contract_str,
                },
            )
            pcache.put_hydrated_if_current(
                hkey,
                entry,
                entry.memory_bytes,
                tenant_id=h_tenant,
                expected_epoch=h_epoch,
            )

    # Phase 2 transactional commit with per-entry try/except rollback (F2).
    saved_mamba = [
        (cache[c_idx], list(cache[c_idx].cache)) for c_idx, _, _ in staged_mamba
    ]
    saved_attn = [
        (
            cache[c_idx],
            cache[c_idx].keys,
            cache[c_idx].values,
            cache[c_idx].offset,
            getattr(cache[c_idx], "_idx", None),
        )
        for c_idx, _, _ in staged_attn
    ]
    try:
        for c_idx, conv_mx, ssm_mx in staged_mamba:
            cache[c_idx][0] = conv_mx
            cache[c_idx][1] = ssm_mx
        for c_idx, k_mx, v_mx in staged_attn:
            cache[c_idx].update_and_fetch(k_mx, v_mx)
    except Exception:
        _rollback_array_entries(saved_mamba)
        _rollback_kv_entries(saved_attn)
        raise

    return MongrelKVHydrationResult(
        format=f"chsp_v{page.envelope.version}",
        n_tokens=n_pos,
        pos_offset=0,
        populated_layers=tuple(c_idx for c_idx, _, _ in staged_attn),
        recurrent_layers=tuple(c_idx for c_idx, _, _ in staged_mamba),
        last_hidden=last_hidden_mx,
        extra_metadata={
            "recurrent_quant": page.recurrent_quant.label,
            "kv_type": "f16" if hdr.kv_type == CascadeKvType.F16 else "q8_0",
            "position_contract": pos_contract_str,
            "hydrated_cache_hit": hydrated_entry is not None,
        },
    )


def _resolve_captured_token_origin(
    page: Union[ParsedPage, LoadedMongrelKVPage],
    explicit_origin: Optional[int],
) -> int:
    manifest_origin: Optional[int] = None
    if isinstance(page, LoadedMongrelKVPage) and isinstance(page.manifest, dict):
        raw_orig = page.manifest.get("captured_token_origin")
        if raw_orig is not None:
            if (
                isinstance(raw_orig, bool)
                or not isinstance(raw_orig, int)
                or raw_orig < 0
            ):
                raise MongrelKVValidationError(
                    f"manifest.captured_token_origin must be integer >= 0, got {raw_orig!r}"
                )
            manifest_origin = raw_orig
    if explicit_origin is not None:
        if (
            isinstance(explicit_origin, bool)
            or not isinstance(explicit_origin, int)
            or explicit_origin < 0
        ):
            raise MongrelKVValidationError(
                f"captured_token_origin must be integer >= 0, got {explicit_origin!r}"
            )
        if manifest_origin is not None and manifest_origin != explicit_origin:
            raise MongrelKVCompatibilityError(
                f"Explicit captured_token_origin ({explicit_origin}) conflicts with manifest ({manifest_origin})"
            )
        return explicit_origin
    return manifest_origin if manifest_origin is not None else 0


def hydrate_prompt_cache(
    model: Optional[Any],
    cache: List[Any],
    page: Union[ParsedPage, LoadedMongrelKVPage],
    *,
    pos_offset: int = 0,
    captured_token_origin: Optional[int] = None,
    dtype: Optional[Any] = None,
    rope_dim: Optional[int] = None,
    rope_base: Optional[float] = None,
    rope_type: Optional[str] = None,
    ple_eos_token_id: Optional[int] = None,
    allow_partial_layer_type_mismatch: bool = False,
    _allow_verified_prefilled_swa: bool = False,
    page_cache: Optional[MongrelKVPageCache] = None,
    raw_blob: Optional[bytes] = None,
    raw_blob_loader: Optional[Callable[[], bytes]] = None,
    tenant_id: str = "",
    policy_digest: str = "",
    model_key: Any = None,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> MongrelKVHydrationResult:
    """Hydrate a validated `.mkkv`, `MHSP`, or `CHSP` page into native stock mlx_lm / mlx_vlm caches."""
    _require_mlx()
    if _is_diffusion_model(model):
        raise MongrelKVCompatibilityError(
            "MongrelKV injection is not supported with diffusion models."
        )
    resolved_dtype = _infer_model_dtype(model) if dtype is None else dtype
    origin = _resolve_captured_token_origin(page, captured_token_origin)
    inner = page.page if isinstance(page, LoadedMongrelKVPage) else page

    hydrated_entry: Optional[_HydratedMlxPage] = None
    hydrated_store: Optional[Tuple[MongrelKVPageCache, Any, str, Tuple[int, int]]] = None
    if page_cache is not None and isinstance(page, LoadedMongrelKVPage):
        delta_pos = pos_offset - origin
        rope_key = (
            (delta_pos, rope_dim, rope_base, rope_type)
            if isinstance(inner, MongrelKVPage)
            else None
        )
        m_id = (
            model_key
            if model_key is not None
            else (id(model) if model is not None else None)
        )
        hyd_epoch = page_cache._hydrated_epoch(tenant_id)
        hkey = page_cache._build_hydrated_key(
            tenant_id=tenant_id,
            sha256=page.sha256,
            crc32=page.crc32,
            magic=inner.magic,
            policy_digest=policy_digest,
            hydrated_epoch=hyd_epoch,
            model_key=m_id,
            dtype_str=str(resolved_dtype),
            rope_key=rope_key,
            ple_eos_token_id=ple_eos_token_id if isinstance(inner, Qwen4StatePage) else None,
        )
        hydrated_entry = page_cache.hydrated_cache.get(hkey)
        if hydrated_entry is not None:
            page_cache.stats["hydrated_hits"] += 1
        else:
            page_cache.stats["hydrated_misses"] += 1
            hydrated_store = (page_cache, hkey, tenant_id, hyd_epoch)

    # On hydrated cache miss with stripped/metadata-only page, parse raw_blob lazily for MLX GPU dequant.
    if hydrated_entry is None:
        if (
            isinstance(inner, (Qwen4StatePage, CascadeStatePage))
            and not inner.tensors_decoded
        ):
            blob_bytes = raw_blob
            if blob_bytes is None and raw_blob_loader is not None:
                blob_bytes = raw_blob_loader()
            if (
                blob_bytes is None
                and page_cache is not None
                and isinstance(page, LoadedMongrelKVPage)
            ):
                blob_bytes = page_cache._load_pinned_blob_fallback(
                    tenant_id,
                    page.sha256,
                    page.crc32,
                    max_blob_bytes=max_blob_bytes,
                )
            if blob_bytes is not None:
                inner = parse_mongrelkv_page(
                    blob_bytes,
                    strict_bolt_geometry=strict_bolt_geometry,
                    decode_tensors=True,
                    decode_recurrent_states=False,
                    validate_numeric=False,
                    max_blob_bytes=max_blob_bytes,
                    max_decoded_bytes=max_decoded_bytes,
                )
        elif isinstance(inner, MongrelKVPage) and any(
            lv.k is None and lv.k_data is None for lv in inner.layers
        ):
            blob_bytes = raw_blob
            if blob_bytes is None and raw_blob_loader is not None:
                blob_bytes = raw_blob_loader()
            if (
                blob_bytes is None
                and page_cache is not None
                and isinstance(page, LoadedMongrelKVPage)
            ):
                blob_bytes = page_cache._load_pinned_blob_fallback(
                    tenant_id,
                    page.sha256,
                    page.crc32,
                    max_blob_bytes=max_blob_bytes,
                )
            if blob_bytes is not None:
                inner = parse_mongrelkv_page(
                    blob_bytes,
                    strict_bolt_geometry=strict_bolt_geometry,
                    decode_tensors=False,
                    decode_recurrent_states=False,
                    validate_numeric=False,
                    max_blob_bytes=max_blob_bytes,
                    max_decoded_bytes=max_decoded_bytes,
                )

    if isinstance(inner, MongrelKVPage):
        manifest_obj = (
            page.manifest
            if isinstance(page, LoadedMongrelKVPage)
            and isinstance(page.manifest, Mapping)
            else None
        )
        return _hydrate_mkkv(
            model,
            cache,
            inner,
            pos_offset=pos_offset,
            captured_token_origin=origin,
            dtype=resolved_dtype,
            rope_dim=rope_dim,
            rope_base=rope_base,
            rope_type=rope_type,
            allow_partial_layer_type_mismatch=allow_partial_layer_type_mismatch,
            allow_verified_prefilled_swa=_allow_verified_prefilled_swa,
            manifest=manifest_obj,
            hydrated_entry=hydrated_entry,
            hydrated_cache_store=hydrated_store,
        )
    if origin != 0:
        raise MongrelKVCompatibilityError(
            f"Hybrid state pages require captured_token_origin == 0, got {origin}"
        )
    if isinstance(inner, Qwen4StatePage):
        return _hydrate_mhsp(
            model,
            cache,
            inner,
            pos_offset=pos_offset,
            dtype=resolved_dtype,
            ple_eos_token_id=ple_eos_token_id,
            hydrated_entry=hydrated_entry,
            hydrated_cache_store=hydrated_store,
        )
    if isinstance(inner, CascadeStatePage):
        return _hydrate_chsp(
            model,
            cache,
            inner,
            pos_offset=pos_offset,
            dtype=resolved_dtype,
            hydrated_entry=hydrated_entry,
            hydrated_cache_store=hydrated_store,
        )
    raise MongrelKVValidationError(f"Unsupported page type {type(inner).__name__}")


def prepare_and_hydrate_prompt_cache(
    model: Any,
    prompt_tokens: Sequence[int],
    page: Union[ParsedPage, LoadedMongrelKVPage],
    *,
    pos_offset: int = 0,
    captured_token_origin: Optional[int] = None,
    max_kv_size: Optional[int] = None,
    input_embeddings: Optional[Any] = None,
    prefill_step_size: int = 2048,
    dtype: Optional[Any] = None,
    rope_dim: Optional[int] = None,
    rope_base: Optional[float] = None,
    rope_type: Optional[str] = None,
    ple_eos_token_id: Optional[int] = None,
    prompt_cache: Optional[List[Any]] = None,
    page_cache: Optional[MongrelKVPageCache] = None,
    raw_blob: Optional[bytes] = None,
    raw_blob_loader: Optional[Callable[[], bytes]] = None,
    tenant_id: str = "",
    policy_digest: str = "",
    model_key: Any = None,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: Optional[int] = None,
    max_decoded_bytes: Optional[int] = None,
) -> Tuple[List[Any], List[int], MongrelKVHydrationResult]:
    """Allocate (or reuse) a prompt cache, optionally prefill `prompt_tokens[:pos_offset]`, and hydrate."""
    _require_mlx()
    if _is_diffusion_model(model):
        raise MongrelKVCompatibilityError(
            "MongrelKV injection is not supported with diffusion models."
        )
    if _is_looped_model(model):
        raise MongrelKVCompatibilityError(
            "MongrelKV hydration is unsupported for looped/recurrent-depth models"
        )
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
    ):
        raise MongrelKVValidationError(
            f"pos_offset must be an integer >= 0, got {pos_offset!r}"
        )
    origin = _resolve_captured_token_origin(page, captured_token_origin)
    delta_pos = pos_offset - origin
    inner = page.page if isinstance(page, LoadedMongrelKVPage) else page
    manifest_obj = (
        page.manifest
        if isinstance(page, LoadedMongrelKVPage) and isinstance(page.manifest, Mapping)
        else None
    )
    if isinstance(inner, MongrelKVPage):
        if inner.scope not in SCOPE_TO_WIRE_ID:
            raise MongrelKVValidationError(f"Unknown MKKV scope {inner.scope!r}")
        if not inner.layers:
            raise MongrelKVValidationError("MKKV page contains zero layers")
        for lv in inner.layers:
            expected_mkkv_layer_kv_lengths(
                inner.scope, lv.quant, inner.n_tokens, inner.n_kv_heads, lv.head_dim
            )
        is_mla = bool(getattr(inner, "is_mla", False))
        mlayers = _resolve_model_layers(model) if model is not None else None
        if mlayers is not None:
            concrete_n = _concrete_layer_count(model, mlayers)
            recurrent_lids = [
                i
                for i in range(concrete_n)
                if _classify_model_layer(mlayers[i]) in ("gdn", "mamba2")
            ]
            if recurrent_lids:
                raise MongrelKVCompatibilityError(
                    f"Stateless MKKV pages cannot hydrate hybrid recurrent model with "
                    f"GDN/Mamba2 layers {recurrent_lids[:4]}; use MHSP or CHSP hybrid state pages"
                )
        if is_mla:
            if mlayers is None:
                raise MongrelKVCompatibilityError(
                    "Hydrating MKKV generic_mla (scope_id=9) pages requires a target compressed-latent MLA model"
                )
            if inner.n_kv_heads != 1:
                raise MongrelKVCompatibilityError(
                    f"MKKV generic_mla requires n_kv_heads=1 for compressed latent cache, got {inner.n_kv_heads}"
                )
        pre_populated = set()
        for lv in inner.layers:
            lid = lv.layer_id
            if lid in pre_populated:
                raise MongrelKVCompatibilityError(f"Duplicate MKKV layer_id {lid}")
            if mlayers is not None:
                if lid < 0 or lid >= len(mlayers):
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer_id {lid} out of range for model with {len(mlayers)} layers"
                    )
                ml = mlayers[lid]
                ml_kind = _classify_model_layer(ml)
                attn = getattr(ml, "self_attn", None)
                if is_mla:
                    if ml_kind != "mla_attention":
                        raise MongrelKVCompatibilityError(
                            f"MKKV generic_mla layer {lid} cannot hydrate into non-MLA layer kind {ml_kind!r}"
                        )
                    kv_lora_rank, qk_rope_head_dim = _get_mla_layer_dims(attn)
                    _validate_mla_layer_split(
                        lid,
                        kv_lora_rank=kv_lora_rank,
                        qk_rope_head_dim=qk_rope_head_dim,
                        layer_head_dim=lv.head_dim,
                        layer_quant=lv.quant,
                        manifest=manifest_obj,
                    )
                    if delta_pos != 0 and qk_rope_head_dim > 0 and rope_dim is None:
                        _infer_layer_rope_params(model, lid, qk_rope_head_dim)
                else:
                    if ml_kind not in ("full_attention", "sliding_attention"):
                        raise MongrelKVCompatibilityError(
                            f"Non-MLA MKKV scope {inner.scope!r} cannot hydrate into {ml_kind!r} layer {lid}"
                        )
                    ltype = getattr(ml, "layer_type", None)
                    if ltype is not None:
                        if (ltype == "full_attention") != lv.is_global:
                            raise MongrelKVCompatibilityError(
                                f"MKKV layer {lid} is_global={lv.is_global} mismatches model layer_type={ltype!r}"
                            )
                    if attn is not None:
                        m_nkv = getattr(attn, "n_kv_heads", None)
                        m_hd = getattr(attn, "head_dim", None)
                        if m_nkv is not None and int(m_nkv) != inner.n_kv_heads:
                            raise MongrelKVCompatibilityError(
                                f"MKKV layer {lid} n_kv_heads={inner.n_kv_heads} != model {m_nkv}"
                            )
                        if m_hd is not None and int(m_hd) != lv.head_dim:
                            raise MongrelKVCompatibilityError(
                                f"MKKV layer {lid} head_dim={lv.head_dim} != model {m_hd}"
                            )
                    if delta_pos != 0 and rope_dim is None:
                        _infer_layer_rope_params(model, lid, lv.head_dim)
            if prompt_cache is not None:
                if lid < 0 or lid >= len(prompt_cache):
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer_id {lid} out of range for cache length {len(prompt_cache)}"
                    )
                target = prompt_cache[lid]
                if _is_arrays_cache(target):
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} cannot hydrate into recurrent ArraysCache"
                    )
                if (is_mla or lv.is_global) and not _is_plain_kv_cache(target):
                    raise MongrelKVCompatibilityError(
                        f"MKKV global layer {lid} requires KVCache, got {type(target).__name__}"
                    )
                if not (is_mla or lv.is_global) and not _is_any_kv_cache(target):
                    raise MongrelKVCompatibilityError(
                        f"MKKV local layer {lid} requires RotatingKVCache/KVCache, got {type(target).__name__}"
                    )
            pre_populated.add(lid)
        if mlayers is not None:
            concrete_n = _concrete_layer_count(model, mlayers)
            if is_mla:
                non_mla = [
                    i
                    for i in range(concrete_n)
                    if _classify_model_layer(mlayers[i]) != "mla_attention"
                ]
                if non_mla:
                    raise MongrelKVCompatibilityError(
                        f"MKKV generic_mla (scope_id=9) requires a pure compressed-latent MLA model; "
                        f"unsupported non-MLA concrete layer(s) {non_mla[:4]} present"
                    )
            req_kind = "mla_attention" if is_mla else "full_attention"
            req_lids = [
                i for i in range(concrete_n) if _classify_model_layer(mlayers[i]) == req_kind
            ]
            missing = [i for i in req_lids if i not in pre_populated]
            if missing:
                raise MongrelKVCompatibilityError(
                    f"MKKV scope {inner.scope!r} leaves KV-owning global layer(s) "
                    f"{missing} uncovered (model requires 100% global coverage: {req_lids})"
                )
        if prompt_cache is not None:
            missing_cache_global = [
                lid
                for lid, c in enumerate(prompt_cache)
                if _is_plain_kv_cache(c) and lid not in pre_populated
            ]
            if missing_cache_global:
                raise MongrelKVCompatibilityError(
                    f"MKKV scope {inner.scope!r} leaves KV-owning global cache layer(s) "
                    f"{missing_cache_global} uncovered (100% global-layer coverage required)"
                )
            # Pre-validate supplied cache offsets and untouched SWA invariants BEFORE prefill mutates cache.
            target_offsets = {int(prompt_cache[lid].offset) for lid in pre_populated}
            if len(target_offsets) > 1:
                raise MongrelKVCompatibilityError(
                    f"MKKV target layers have inconsistent cache offsets {sorted(target_offsets)}"
                )
            pre_existing_off = next(iter(target_offsets)) if target_offsets else 0
            if pre_existing_off > pos_offset:
                pre_pure_gqa = (not is_mla) and _is_pure_gqa_mkkv_cache(
                    model, prompt_cache, inner.has_local_layers
                )
                if not pre_pure_gqa:
                    raise MongrelKVCompatibilityError(
                        f"MKKV target cache offset ({pre_existing_off}) != requested pos_offset ({pos_offset}); "
                        "partial prefix overlap is only supported for complete pure-GQA global caches"
                    )
            for lid, c in enumerate(prompt_cache):
                if _is_rotating_kv_cache(c) and lid not in pre_populated:
                    if not c.empty() or c.offset != 0:
                        raise MongrelKVCompatibilityError(
                            f"Untouched SWA layer {lid} cache is non-empty (offset={c.offset}); "
                            "refusing stale/unverified SWA state during sparse MKKV hydration"
                        )
                    if pos_offset > pre_existing_off:
                        raise MongrelKVCompatibilityError(
                            f"Supplied prompt_cache cannot prefill untouched SWA layer {lid} for "
                            f"sparse MKKV hydration at pos_offset={pos_offset}; omit prompt_cache "
                            "so verified SWA prefix state can be constructed cleanly"
                        )
    tokens = [int(t) for t in prompt_tokens]
    if pos_offset > 0 or delta_pos != 0:
        if not isinstance(inner, MongrelKVPage):
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset or captured_token_origin is only supported for .mkkv pages"
            )
        if delta_pos != 0 and inner.has_local_layers:
            raise MongrelKVCompatibilityError(
                "Non-zero RoPE delta is unsupported for MKKV scopes containing local SWA layers"
            )
        if input_embeddings is not None:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset or RoPE delta is not supported with multimodal input_embeddings"
            )
    if pos_offset > 0 and len(tokens) <= pos_offset:
        raise MongrelKVValidationError(
            f"Prompt token length ({len(tokens)}) must exceed pos_offset ({pos_offset}) "
            "to leave at least 1 continuation token"
        )

    cache = (
        prompt_cache
        if prompt_cache is not None
        else _make_model_prompt_cache(model, max_kv_size=max_kv_size)
    )
    existing_off = (
        int(cache[0].offset)
        if (prompt_cache is not None and cache and hasattr(cache[0], "offset"))
        else 0
    )
    saved_kv_prefill: List[Tuple[Any, Any, Any, int, Any]] = []
    saved_arr_prefill: List[Tuple[Any, List[Any]]] = []
    if prompt_cache is not None and pos_offset > existing_off:
        for entry in cache:
            if _is_any_kv_cache(entry):
                saved_kv_prefill.append(
                    (
                        entry,
                        entry.keys,
                        entry.values,
                        entry.offset,
                        getattr(entry, "_idx", None),
                    )
                )
            elif _is_arrays_cache(entry):
                saved_arr_prefill.append((entry, list(entry.cache)))
            elif _is_cache_list(entry):
                for sub in getattr(entry, "caches", ()):
                    if _is_any_kv_cache(sub):
                        saved_kv_prefill.append(
                            (
                                sub,
                                sub.keys,
                                sub.values,
                                sub.offset,
                                getattr(sub, "_idx", None),
                            )
                        )
                    elif _is_arrays_cache(sub):
                        saved_arr_prefill.append((sub, list(sub.cache)))
    try:
        if pos_offset > existing_off:
            step = max(1, int(prefill_step_size))
            prefix = tokens[existing_off:pos_offset]
            y = mx.array(prefix, dtype=mx.int32)
            prefill_target = model
            if (
                getattr(model, "_language_model", None) is None
                and getattr(model, "_model", None) is None
                and getattr(model, "language_model", None) is not None
                and (
                    getattr(model, "vision_tower", None) is not None
                    or getattr(model, "vision_model", None) is not None
                )
            ):
                prefill_target = model.language_model
            for start in range(0, len(prefix), step):
                chunk = y[start : start + step]
                prefill_target(chunk[None], cache=cache)
                _eval_cache_states(cache)
            continuation = tokens[pos_offset:]
        elif pos_offset > 0:
            continuation = tokens[pos_offset:]
        else:
            continuation = tokens

        hydration = hydrate_prompt_cache(
            model,
            cache,
            page,
            pos_offset=pos_offset,
            captured_token_origin=origin,
            dtype=dtype,
            rope_dim=rope_dim,
            rope_base=rope_base,
            rope_type=rope_type,
            ple_eos_token_id=ple_eos_token_id,
            _allow_verified_prefilled_swa=(pos_offset > 0 and prompt_cache is None),
            page_cache=page_cache,
            raw_blob=raw_blob,
            raw_blob_loader=raw_blob_loader,
            tenant_id=tenant_id,
            policy_digest=policy_digest,
            model_key=model_key,
            strict_bolt_geometry=strict_bolt_geometry,
            max_blob_bytes=max_blob_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
    except Exception:
        if saved_kv_prefill:
            _rollback_kv_entries(saved_kv_prefill)
        if saved_arr_prefill:
            _rollback_array_entries(saved_arr_prefill)
        raise
    return cache, continuation, hydration
