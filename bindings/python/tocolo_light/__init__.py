"""Local model-aware raw-text token estimates. No network or runtime dependencies."""

from __future__ import annotations

import ctypes as _c
import json as _json
import os as _os
import sys as _sys
from _thread import RLock as _RLock
from dataclasses import dataclass
from pathlib import Path as _Path
from typing import Iterable, Iterator, Literal, Mapping, overload

__version__ = "0.1.0"
__all__ = [
    "ChatEstimate",
    "Detail",
    "Estimate",
    "Estimator",
    "FitPlan",
    "Fragment",
    "MediaCounts",
    "MediaEstimator",
    "Mode",
    "SplitBoundary",
    "Stream",
    "TokenRange",
    "V1Estimator",
    "V1Mode",
    "__version__",
    "estimate",
    "estimate_v1",
    "families",
    "tokens",
    "tokens_batch",
    "tokens_range",
    "tokens_range_batch",
]

Mode = Literal["balanced", "fast", "full", "tiny", "selective"]
V1Mode = Literal["balanced", "fast", "full", "tiny"]
Detail = Literal["auto", "low", "medium", "high", "original"]
SplitBoundary = Literal["char", "word", "line", "paragraph"]
_V1_MODES = ("balanced", "fast", "full", "tiny")
_MODES = ("balanced", "fast", "full", "tiny", "selective")
_DETAILS = ("auto", "low", "medium", "high", "original")
_BOUNDARIES = ("char", "word", "line", "paragraph")


class _Output(_c.Structure):
    _fields_ = [("tokens", _c.c_uint64), ("sampled_bytes", _c.c_uint64)]


class _TokenRange(_c.Structure):
    _fields_ = [
        ("low", _c.c_uint64),
        ("median", _c.c_uint64),
        ("high", _c.c_uint64),
    ]


class _ToolOverhead(_c.Structure):
    _fields_ = [
        ("base", _c.c_uint32),
        ("per_tool", _c.c_uint32),
    ]


class _ChatOverhead(_c.Structure):
    _fields_ = [
        ("per_message", _c.c_uint32),
        ("per_name", _c.c_uint32),
        ("reply_primer", _c.c_uint32),
    ]


class _MediaCounts(_c.Structure):
    _fields_ = [
        ("image", _c.c_uint64),
        ("audio", _c.c_uint64),
        ("video", _c.c_uint64),
        ("clipped_audio", _c.c_uint8),
        ("reserved", _c.c_uint8 * 7),
    ]


def _configure_estimate_fn(fn):
    fn.argtypes = [
        _c.c_int32,
        _c.c_int32,
        _c.c_void_p,
        _c.c_size_t,
        _c.POINTER(_Output),
    ]
    fn.restype = _c.c_int32


def _load():
    suffix = {"darwin": "libtocolo_light.dylib", "win32": "tocolo_light.dll"}.get(
        _sys.platform, "libtocolo_light.so"
    )
    path = _Path(
        _os.environ.get("TOCOLO_LIGHT_LIBRARY", _Path(__file__).with_name(suffix))
    )
    if not path.is_absolute():
        raise ImportError("TOCOLO_LIGHT_LIBRARY must be an absolute path")
    lib = _c.CDLL(str(path))
    if lib.tocolo_light_v1_abi_version() != 1:
        raise ImportError("Incompatible Tocolo Light ABI")
    lib.tocolo_light_v1_family_name.argtypes = [_c.c_int32]
    lib.tocolo_light_v1_family_name.restype = _c.c_char_p
    lib.tocolo_light_v1_resolve.argtypes = [_c.c_char_p, _c.c_size_t]
    lib.tocolo_light_v1_resolve.restype = _c.c_int32
    for fn in (lib.tocolo_light_v1_estimate, lib.tocolo_light_v1_estimate_valid_utf8):
        _configure_estimate_fn(fn)
    for name in ("tocolo_light_v3_resolve", "tocolo_light_v3_resolve_loose"):
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = [_c.c_char_p, _c.c_size_t]
            fn.restype = _c.c_int32
    fn = getattr(lib, "tocolo_light_v3_profile_name", None)
    if fn is not None:
        fn.argtypes = [_c.c_int32]
        fn.restype = _c.c_char_p
    for name in ("tocolo_light_v3_estimate", "tocolo_light_v3_estimate_valid_utf8"):
        fn = getattr(lib, name, None)
        if fn is not None:
            _configure_estimate_fn(fn)
    for name in (
        "tocolo_light_v3_tokens_batch",
        "tocolo_light_v3_tokens_batch_valid_utf8",
    ):
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = [
                _c.c_int32,
                _c.c_int32,
                _c.POINTER(_c.c_void_p),
                _c.POINTER(_c.c_size_t),
                _c.c_size_t,
                _c.POINTER(_c.c_uint64),
            ]
            fn.restype = _c.c_int32
    for name in (
        "tocolo_light_v3_prefix_within_tokens",
        "tocolo_light_v3_prefix_within_tokens_valid_utf8",
    ):
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.argtypes = [
                _c.c_int32,
                _c.c_void_p,
                _c.c_size_t,
                _c.c_uint64,
                _c.POINTER(_c.c_uint64),
            ]
            fn.restype = _c.c_int32
    if hasattr(lib, "tocolo_light_v3_stream_init"):
        lib.tocolo_light_v3_stream_init.argtypes = [_c.c_int32, _c.c_void_p]
        lib.tocolo_light_v3_stream_init.restype = _c.c_int32
        for name in (
            "tocolo_light_v3_stream_resume",
            "tocolo_light_v3_stream_resume_valid_utf8",
        ):
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.argtypes = [
                    _c.c_int32,
                    _c.c_void_p,
                    _c.c_size_t,
                    _c.c_uint64,
                    _c.c_void_p,
                ]
                fn.restype = _c.c_int32
        for name in (
            "tocolo_light_v3_stream_push",
            "tocolo_light_v3_stream_push_valid_utf8",
        ):
            fn = getattr(lib, name)
            fn.argtypes = [
                _c.c_void_p,
                _c.c_void_p,
                _c.c_size_t,
                _c.POINTER(_c.c_uint64),
            ]
            fn.restype = _c.c_int32
        lib.tocolo_light_v3_stream_tokens.argtypes = [
            _c.c_void_p,
            _c.POINTER(_c.c_uint64),
        ]
        lib.tocolo_light_v3_stream_tokens.restype = _c.c_int32
        for name in (
            "tocolo_light_v3_fragment_prepare",
            "tocolo_light_v3_fragment_prepare_valid_utf8",
        ):
            fn = getattr(lib, name)
            fn.argtypes = [_c.c_int32, _c.c_void_p, _c.c_size_t, _c.c_void_p]
            fn.restype = _c.c_int32
        lib.tocolo_light_v3_fragment_join.argtypes = [
            _c.c_void_p,
            _c.c_void_p,
            _c.c_void_p,
        ]
        lib.tocolo_light_v3_fragment_join.restype = _c.c_int32
        lib.tocolo_light_v3_fragment_tokens.argtypes = [
            _c.c_void_p,
            _c.POINTER(_c.c_uint64),
        ]
        lib.tocolo_light_v3_fragment_tokens.restype = _c.c_int32
        fn = getattr(lib, "tocolo_light_v3_fragment_averaged_tokens", None)
        if fn is not None:
            fn.argtypes = [_c.c_void_p, _c.POINTER(_c.c_uint64)]
            fn.restype = _c.c_int32
    fn = getattr(lib, "tocolo_light_v3_tokens_range", None)
    if fn is not None:
        for name in (
            "tocolo_light_v3_tokens_range",
            "tocolo_light_v3_tokens_range_valid_utf8",
        ):
            rfn = getattr(lib, name)
            rfn.argtypes = [
                _c.c_int32,
                _c.c_void_p,
                _c.c_size_t,
                _c.POINTER(_TokenRange),
            ]
            rfn.restype = _c.c_int32
    fn = getattr(lib, "tocolo_light_v3_tokens_range_batch", None)
    if fn is not None:
        for name in (
            "tocolo_light_v3_tokens_range_batch",
            "tocolo_light_v3_tokens_range_batch_valid_utf8",
        ):
            rbfn = getattr(lib, name)
            rbfn.argtypes = [
                _c.c_int32,
                _c.POINTER(_c.c_void_p),
                _c.POINTER(_c.c_size_t),
                _c.c_size_t,
                _c.POINTER(_TokenRange),
            ]
            rbfn.restype = _c.c_int32
    fn = getattr(lib, "tocolo_light_v3_prefix_within_tokens_at", None)
    if fn is not None:
        for name in (
            "tocolo_light_v3_prefix_within_tokens_at",
            "tocolo_light_v3_prefix_within_tokens_at_valid_utf8",
        ):
            pfn = getattr(lib, name)
            pfn.argtypes = [
                _c.c_int32,
                _c.c_void_p,
                _c.c_size_t,
                _c.c_uint64,
                _c.c_int32,
                _c.POINTER(_c.c_uint64),
            ]
            pfn.restype = _c.c_int32
    fn = getattr(lib, "tocolo_light_v3_overlap_start", None)
    if fn is not None:
        for name in (
            "tocolo_light_v3_overlap_start",
            "tocolo_light_v3_overlap_start_valid_utf8",
        ):
            ofn = getattr(lib, name)
            ofn.argtypes = [
                _c.c_int32,
                _c.c_void_p,
                _c.c_size_t,
                _c.c_uint64,
                _c.c_int32,
                _c.POINTER(_c.c_uint64),
            ]
            ofn.restype = _c.c_int32
    fn = getattr(lib, "tocolo_light_v3_tool_overhead", None)
    if fn is not None:
        fn.argtypes = [_c.c_int32, _c.POINTER(_ToolOverhead)]
        fn.restype = _c.c_int32
    fn = getattr(lib, "tocolo_light_v3_chat_overhead", None)
    if fn is not None:
        fn.argtypes = [_c.c_int32, _c.POINTER(_ChatOverhead)]
        fn.restype = _c.c_int32
    fn = getattr(lib, "tocolo_light_media_resolve", None)
    if fn is not None:
        fn.argtypes = [_c.c_char_p, _c.c_size_t]
        fn.restype = _c.c_int32
        lib.tocolo_light_media_profile_name.argtypes = [_c.c_int32]
        lib.tocolo_light_media_profile_name.restype = _c.c_char_p
        lib.tocolo_light_media_image.argtypes = [
            _c.c_int32,
            _c.c_uint32,
            _c.c_uint32,
            _c.c_int32,
            _c.POINTER(_MediaCounts),
        ]
        lib.tocolo_light_media_image.restype = _c.c_int32
        lib.tocolo_light_media_audio.argtypes = [
            _c.c_int32,
            _c.c_uint64,
            _c.c_uint32,
            _c.POINTER(_MediaCounts),
        ]
        lib.tocolo_light_media_audio.restype = _c.c_int32
        lib.tocolo_light_media_video.argtypes = [
            _c.c_int32,
            _c.c_uint32,
            _c.c_uint32,
            _c.c_int32,
            _c.c_uint64,
            _c.c_uint8,
            _c.POINTER(_MediaCounts),
        ]
        lib.tocolo_light_media_video.restype = _c.c_int32
    return lib


_lib = _load()
if "TOCOLO_LIGHT_LIBRARY" not in _os.environ and (
    _Path(__file__).with_name("_accelerator.abi3.so").is_file()
    or _Path(__file__).with_name("_accelerator.pyd").is_file()
):
    try:
        from . import _accelerator
    except ImportError as exc:
        # The 3.10 limited API predates the per-interpreter GIL opt-in.
        # Use the already-loaded ctypes backend when CPython rejects only
        # this optional extension. Keep loader and ABI errors visible.
        if "does not support loading in subinterpreters" not in str(exc):
            raise
        _accelerator = None
else:
    _accelerator = None
_utf8 = None
if _sys.implementation.name == "cpython":
    # Borrow the cached UTF-8 representation for the lifetime of the Python str.
    # Attribute lookup caches a shared ctypes function. Indexing creates a
    # private binding so other extensions can set their own signatures.
    _utf8 = _c.pythonapi["PyUnicode_AsUTF8AndSize"]
    _utf8.argtypes = [_c.py_object, _c.POINTER(_c.c_ssize_t)]
    _utf8.restype = _c.c_void_p


def families() -> tuple[str, ...]:
    """Return the available canonical profile names."""
    names = []
    while raw := _lib.tocolo_light_v1_family_name(len(names)):
        names.append(raw.decode("ascii"))
    return tuple(names)


@dataclass(frozen=True, slots=True)
class FitPlan:
    """Proposed window. Check kept_leading and drop_end for required messages."""

    kept_leading: int
    drop_start: int
    drop_end: int
    dropped_count: int
    kept_count: int
    total_tokens: int


@dataclass(frozen=True, slots=True)
class TokenRange:
    """Cross-model (low, median, high) token estimate range across 10 frontier families."""

    low: int
    median: int
    high: int


@dataclass(frozen=True, slots=True)
class Estimate:
    """Approximate raw-text count without request framing, tools or media."""

    tokens: int
    family: str
    mode: str
    sampled_bytes: int
    total_bytes: int
    quality: Literal["estimate"] = "estimate"
    method: Literal["tocolo-light-v1", "tocolo-light-v3"] = "tocolo-light-v3"

    @property
    def sampled(self) -> bool:
        return self.sampled_bytes < self.total_bytes


@dataclass(frozen=True, slots=True)
class ChatEstimate:
    """Approximate token count for a chat message list including template framing."""

    tokens: int
    message_count: int
    framing_tokens: int
    total_bytes: int
    family: str
    mode: str
    quality: Literal["estimate"] = "estimate"
    method: Literal["tocolo-light-chat-v1"] = "tocolo-light-chat-v1"


@dataclass(frozen=True, slots=True)
class MediaCounts:
    """Metadata-only multimodal token breakdown."""

    image: int = 0
    audio: int = 0
    video: int = 0
    clipped_audio: bool = False
    method: Literal["tocolo-light-media-v1"] = "tocolo-light-media-v1"

    @property
    def total(self) -> int:
        return self.image + self.audio + self.video


def _ctypes_count(
    checked_fn, valid_utf8_fn, fam_id: int, mode_id: int, text: str | bytes
) -> tuple[_Output, int]:
    result = _Output()
    if isinstance(text, str) and _utf8 is not None:
        length = _c.c_ssize_t()
        pointer = _utf8(text, _c.byref(length))
        size = length.value
        status = valid_utf8_fn(fam_id, mode_id, pointer, size, _c.byref(result))
    else:
        if isinstance(text, str):
            text = str.encode(text)
        if not isinstance(text, bytes):
            raise TypeError("expected str or UTF-8 bytes")
        size = bytes.__len__(text)
        status = checked_fn(fam_id, mode_id, text, size, _c.byref(result))
    if status:
        raise ValueError("Expected valid UTF-8 bytes")
    return result, size


_CHAT_OVERHEAD_CACHE: dict[int, tuple[int, int, int]] = {}
_TOOL_OVERHEAD_CACHE: dict[int, tuple[int, int]] = {}
_BATCH_BYTES = 1 << 20


def _utf8_byte_len(val: str | bytes, exact: bool = True) -> int:
    if isinstance(val, bytes):
        return bytes.__len__(val)
    if str.isascii(val):
        return str.__len__(val)
    # Use a cheap upper bound when only sizing a batch.
    return len(str.encode(val)) if exact else 4 * str.__len__(val)


ChatMessage = (
    Mapping[str, object]
    | tuple[str | bytes | None, object]
    | tuple[str | bytes | None, object, str | bytes | None]
)


_TEXT_BLOCK_TYPES = frozenset(("text", "input_text", "output_text"))


def _enum_index(value: object, choices: tuple[str, ...], message: str) -> int:
    if not isinstance(value, str):
        raise ValueError(message)
    key = value if type(value) is str else str.__str__(value)
    try:
        return choices.index(key)
    except ValueError:
        raise ValueError(message) from None


def _is_text_block(kind: object) -> bool:
    return kind is None or (
        isinstance(kind, str) and str.__str__(kind) in _TEXT_BLOCK_TYPES
    )


def _snapshot_turn(message: ChatMessage) -> ChatMessage:
    """Keep a generator's current fields before it reuses a dict or block list."""
    if isinstance(message, Mapping):
        role = message.get("role")
        content = message.get("content")
        name = message.get("name")
    elif isinstance(message, tuple) and len(message) in (2, 3):
        role, content = message[:2]
        name = message[2] if len(message) == 3 else None
    else:
        # Preserve deferred validation for older turns outside the window.
        return message
    if isinstance(content, (list, tuple)):
        blocks = []
        for part in content:
            if not isinstance(part, Mapping):
                blocks.append(part)
                continue
            kind = part.get("type")
            block = {"type": kind}
            if _is_text_block(kind):
                block["text"] = part.get("text")
            blocks.append(block)
        content = blocks
    return {"role": role, "content": content, "name": name}


def _push_content_parts(
    content: object, parts: list[str | bytes], need_bytes: bool
) -> int:
    if content is None:
        return 0
    if isinstance(content, (str, bytes)):
        parts.append(content)
        return _utf8_byte_len(content, need_bytes)
    if isinstance(content, (list, tuple)):
        added = 0
        for block in content:
            if not (isinstance(block, dict) or isinstance(block, Mapping)):
                raise TypeError("Expected content block mapping")
            kind = block.get("type")
            if not _is_text_block(kind):
                continue
            txt = block.get("text")
            if txt is None:
                continue
            if not isinstance(txt, (str, bytes)):
                raise TypeError("expected str or UTF-8 bytes")
            parts.append(txt)
            added += _utf8_byte_len(txt, need_bytes)
        return added
    raise TypeError("message role and content must be str or bytes")


class Estimator:
    """Unified all-26 (+ universal) estimator (defaults to universal and selective mode)."""

    __slots__ = ("_id", "_mode", "_family")

    def __init__(
        self,
        model: str = "universal",
        mode: Mode = "selective",
        *,
        strict: bool = True,
    ):
        if not isinstance(model, str):
            raise TypeError("model must be a string")
        if not isinstance(strict, bool):
            raise TypeError("strict must be a bool")
        mode_id = _enum_index(
            mode, _MODES, "mode must be selective, balanced, fast, full or tiny"
        )
        if _accelerator is None and not hasattr(_lib, "tocolo_light_v3_estimate"):
            raise RuntimeError("Loaded native library was built without v3 support")
        name = str.encode(model)
        if strict:
            resolver = getattr(
                _lib, "tocolo_light_v3_resolve", _lib.tocolo_light_v1_resolve
            )
        else:
            resolver = getattr(_lib, "tocolo_light_v3_resolve_loose", None)
            if resolver is None:
                raise RuntimeError(
                    "Loaded native library was built without loose v3 resolution"
                )
        self._id = resolver(name, len(name))
        if self._id < 0:
            raise ValueError(f"Unknown Tocolo Light model or family: {model!r}")
        self._mode = mode_id
        namer = getattr(
            _lib, "tocolo_light_v3_profile_name", _lib.tocolo_light_v1_family_name
        )
        self._family = namer(self._id).decode("ascii")

    @classmethod
    def for_model(cls, model: str, mode: Mode = "selective") -> Estimator:
        """Resolve any model name flexibly (prefix match + fallback to universal)."""
        return cls(model, mode, strict=False)

    @property
    def family(self) -> str:
        return self._family

    @property
    def mode(self) -> Mode:
        return _MODES[self._mode]

    def _count(self, text: str | bytes) -> tuple[_Output, int]:
        return _ctypes_count(
            _lib.tocolo_light_v3_estimate,
            _lib.tocolo_light_v3_estimate_valid_utf8,
            self._id,
            self._mode,
            text,
        )

    def tokens(self, text: str | bytes) -> int:
        """Estimate tokens, omitting metadata."""
        if _accelerator is not None:
            return _accelerator.count_v3(self._id, self._mode, text, False)
        return self._count(text)[0].tokens

    def estimate(self, text: str | bytes) -> Estimate:
        """Estimate tokens and include sampling metadata."""
        if _accelerator is not None:
            count, scored, size = _accelerator.count_v3(
                self._id, self._mode, text, True
            )
            return Estimate(
                count,
                self._family,
                _MODES[self._mode],
                scored,
                size,
                method="tocolo-light-v3",
            )
        result, size = self._count(text)
        return Estimate(
            result.tokens,
            self._family,
            _MODES[self._mode],
            result.sampled_bytes,
            size,
            method="tocolo-light-v3",
        )

    def tokens_batch(self, texts: Iterable[str | bytes]) -> list[int]:
        """Estimate tokens for an iterable of str or UTF-8 bytes in one native batch."""
        if _accelerator is not None:
            return _accelerator.count_v3_batch(self._id, self._mode, texts)
        fn_batch = getattr(_lib, "tocolo_light_v3_tokens_batch", None)
        fn_valid = getattr(_lib, "tocolo_light_v3_tokens_batch_valid_utf8", None)
        if fn_batch is None or fn_valid is None:
            return [self._count(t)[0].tokens for t in texts]
        out: list[int] = []
        tile = 256
        buf_ptrs = (_c.c_void_p * tile)()
        buf_lens = (_c.c_size_t * tile)()
        buf_out = (_c.c_uint64 * tile)()
        keep: list[object] = []
        n = 0
        payload = 0
        all_trusted = True

        def flush() -> None:
            nonlocal n, all_trusted, payload
            if n == 0:
                return
            fn = fn_valid if all_trusted else fn_batch
            status = fn(self._id, self._mode, buf_ptrs, buf_lens, n, buf_out)
            keep.clear()
            count = n
            n = 0
            payload = 0
            all_trusted = True
            if status == -2:
                raise ValueError("Expected valid UTF-8 bytes")
            if status != 0:
                raise ValueError(f"Invalid Tocolo Light arguments ({status})")
            for i in range(count):
                out.append(buf_out[i])

        length = _c.c_ssize_t()
        for item in texts:
            if isinstance(item, str):
                if _utf8 is not None:
                    ptr = _utf8(item, _c.byref(length))
                    buf_ptrs[n] = ptr
                    buf_lens[n] = length.value
                    keep.append(item)
                else:
                    raw = str.encode(item)
                    buf_ptrs[n] = _c.cast(raw, _c.c_void_p).value
                    buf_lens[n] = len(raw)
                    keep.append(raw)
            elif isinstance(item, bytes):
                buf_ptrs[n] = _c.cast(item, _c.c_void_p).value
                buf_lens[n] = bytes.__len__(item)
                keep.append(item)
                all_trusted = False
            else:
                raise TypeError("expected str or UTF-8 bytes")
            payload += buf_lens[n]
            n += 1
            if n == tile or payload >= _BATCH_BYTES:
                flush()
        flush()
        return out

    def fits(self, text: str | bytes, max_tokens: int) -> bool:
        """Return True when the estimated token count does not exceed max_tokens."""
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 0
        ):
            raise ValueError("max_tokens must be a non-negative integer")
        if isinstance(text, str):
            if str.isascii(text) and str.__len__(text) <= max_tokens:
                return True
        elif isinstance(text, bytes):
            # Validate UTF-8 even if short, matching tokens() contract.
            return self.tokens(text) <= max_tokens
        else:
            raise TypeError("expected str or UTF-8 bytes")
        return self.tokens(text) <= max_tokens

    def prefix_within_tokens(
        self,
        text: str | bytes,
        max_tokens: int,
        *,
        boundary: SplitBoundary = "char",
    ) -> int:
        """Return UTF-8 byte offset of a Full prefix within max_tokens."""
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 0
        ):
            raise ValueError("max_tokens must be a non-negative integer")
        b_id = _enum_index(
            boundary, _BOUNDARIES, "boundary must be char, word, line, or paragraph"
        )
        capped_max = min(max_tokens, 0xFFFFFFFFFFFFFFFF)
        if _accelerator is not None:
            return _accelerator.prefix_v3(self._id, text, capped_max, b_id)
        cut = _c.c_uint64()
        fn_at = getattr(_lib, "tocolo_light_v3_prefix_within_tokens_at", None)
        if isinstance(text, str) and _utf8 is not None:
            length = _c.c_ssize_t()
            pointer = _utf8(text, _c.byref(length))
            if fn_at is not None:
                status = _lib.tocolo_light_v3_prefix_within_tokens_at_valid_utf8(
                    self._id, pointer, length.value, capped_max, b_id, _c.byref(cut)
                )
            else:
                status = _lib.tocolo_light_v3_prefix_within_tokens_valid_utf8(
                    self._id, pointer, length.value, capped_max, _c.byref(cut)
                )
        else:
            raw = str.encode(text) if isinstance(text, str) else text
            if not isinstance(raw, bytes):
                raise TypeError("expected str or UTF-8 bytes")
            raw_len = bytes.__len__(raw)
            if fn_at is not None:
                status = fn_at(
                    self._id, raw, raw_len, capped_max, b_id, _c.byref(cut)
                )
            else:
                status = _lib.tocolo_light_v3_prefix_within_tokens(
                    self._id, raw, raw_len, capped_max, _c.byref(cut)
                )
        if status == -2:
            raise ValueError("Expected valid UTF-8 bytes")
        if status:
            raise ValueError("Stream overflow or corrupt state")
        return cut.value

    @overload
    def truncate(
        self, text: str, max_tokens: int, *, boundary: SplitBoundary = "char"
    ) -> str: ...
    @overload
    def truncate(
        self, text: bytes, max_tokens: int, *, boundary: SplitBoundary = "char"
    ) -> bytes: ...

    def truncate(
        self,
        text: str | bytes,
        max_tokens: int,
        *,
        boundary: SplitBoundary = "char",
    ) -> str | bytes:
        """Return a UTF-8 prefix of text fitting within max_tokens."""
        cut = self.prefix_within_tokens(text, max_tokens, boundary=boundary)
        if isinstance(text, bytes):
            if type(text) is bytes:
                return text if cut >= len(text) else text[:cut]
            return bytes.__getitem__(text, slice(None, cut))
        if cut == 0:
            return ""
        if str.isascii(text):
            if type(text) is str:
                return text if cut >= len(text) else text[:cut]
            return str.__getitem__(text, slice(None, cut))
        raw = str.encode(text)
        if cut >= len(raw):
            return text if type(text) is str else raw.decode("utf-8")
        return raw[:cut].decode("utf-8")

    def chunks(
        self,
        text: str,
        max_tokens: int,
        *,
        overlap_tokens: int = 0,
        boundary: SplitBoundary = "char",
    ) -> Iterator[str]:
        """Yield UTF-8 slices of text fitting within max_tokens with optional overlap & boundary snapping."""
        if not isinstance(text, str):
            raise TypeError("chunks expects a str")
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 0
        ):
            raise ValueError("max_tokens must be a non-negative integer")
        if (
            isinstance(overlap_tokens, bool)
            or not isinstance(overlap_tokens, int)
            or overlap_tokens < 0
        ):
            raise ValueError("overlap_tokens must be a non-negative integer")
        b_id = _enum_index(
            boundary, _BOUNDARIES, "boundary must be char, word, line, or paragraph"
        )
        if str.__len__(text) == 0:
            return
        is_ascii = str.isascii(text)
        if not is_ascii:
            raw_check = str.encode(text)
        else:
            raw_check = None
        if max_tokens == 0:
            return
        max_tokens = min(max_tokens, 0xFFFFFFFFFFFFFFFF)
        overlap_tokens = min(overlap_tokens, 0xFFFFFFFFFFFFFFFF)
        eff_overlap = min(overlap_tokens, max(0, max_tokens - 1))

        if _accelerator is not None:
            raw = raw_check
            total = str.__len__(text) if is_ascii else len(raw)
            pos = 0
            while pos < total:
                cut = _accelerator.prefix_v3(self._id, text, max_tokens, b_id, pos)
                if cut == 0:
                    if is_ascii:
                        cut = 1
                    else:
                        lead = raw[pos]
                        cut = (
                            1
                            if lead < 0x80
                            else (2 if lead < 0xE0 else (3 if lead < 0xF0 else 4))
                        )
                chunk_str = (
                    str.__getitem__(text, slice(pos, pos + cut))
                    if is_ascii
                    else raw[pos : pos + cut].decode("utf-8")
                )
                yield chunk_str
                if pos + cut >= total:
                    break
                if eff_overlap == 0:
                    pos += cut
                    continue
                step = _accelerator.overlap_v3(
                    self._id, text, pos, cut, eff_overlap, b_id
                )
                pos += step
            return

        # Pure ctypes zero-copy O(N) path (borrows CPython's UTF-8 buffer directly).
        raw = raw_check
        total = str.__len__(text) if is_ascii else len(raw)
        pos = 0
        cut_out = _c.c_uint64()
        fn_at = getattr(_lib, "tocolo_light_v3_prefix_within_tokens_at_valid_utf8", None)
        fn_plain = getattr(_lib, "tocolo_light_v3_prefix_within_tokens_valid_utf8", None)
        fn_ov = getattr(_lib, "tocolo_light_v3_overlap_start_valid_utf8", None)
        est_valid = getattr(_lib, "tocolo_light_v3_estimate_valid_utf8", None)
        if _utf8 is not None and (fn_at is not None or fn_plain is not None):
            length = _c.c_ssize_t()
            base_ptr = _utf8(text, _c.byref(length))
            total = length.value
            res_out = _Output()
            while pos < total:
                rem = total - pos
                if fn_at is not None:
                    status = fn_at(
                        self._id, base_ptr + pos, rem, max_tokens, b_id, _c.byref(cut_out)
                    )
                else:
                    status = fn_plain(
                        self._id, base_ptr + pos, rem, max_tokens, _c.byref(cut_out)
                    )
                if status:
                    raise ValueError("Expected valid UTF-8 bytes")
                cut = cut_out.value
                if cut == 0:
                    if is_ascii:
                        cut = 1
                    else:
                        lead = raw[pos]
                        cut = (
                            1
                            if lead < 0x80
                            else (2 if lead < 0xE0 else (3 if lead < 0xF0 else 4))
                        )
                chunk_str = (
                    str.__getitem__(text, slice(pos, pos + cut))
                    if is_ascii
                    else raw[pos : pos + cut].decode("utf-8")
                )
                yield chunk_str
                if pos + cut >= total:
                    break
                if eff_overlap == 0:
                    pos += cut
                    continue
                if fn_ov is not None:
                    st_ov = fn_ov(
                        self._id, base_ptr + pos, cut, eff_overlap, b_id, _c.byref(cut_out)
                    )
                    if st_ov:
                        raise ValueError("Expected valid UTF-8 bytes")
                    pos += cut_out.value
                    continue
                # Backward exponential bracketing directly on base_ptr + pos.
                if is_ascii and est_valid is not None:
                    lo = 1
                    hi = max(1, cut - eff_overlap)
                    step = max(32, eff_overlap * 3)
                    while hi > lo:
                        cand = max(lo, hi - step)
                        est_valid(self._id, 2, base_ptr + pos + cand, cut - cand, _c.byref(res_out))
                        if res_out.tokens <= eff_overlap:
                            hi = cand
                            if hi == lo:
                                break
                            step *= 2
                        else:
                            lo = cand + 1
                            break
                    while lo < hi:
                        mid = (lo + hi) // 2
                        est_valid(self._id, 2, base_ptr + pos + mid, cut - mid, _c.byref(res_out))
                        if res_out.tokens <= eff_overlap:
                            hi = mid
                        else:
                            lo = mid + 1
                    next_char = hi
                else:
                    full_est = Estimator(self._family, "full")
                    lo = 1
                    hi = len(chunk_str)
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if full_est.tokens(chunk_str[mid:]) <= eff_overlap:
                            hi = mid
                        else:
                            lo = mid + 1
                    next_char = hi
                if next_char < len(chunk_str) and boundary != "char":
                    if not chunk_str[next_char - 1].isspace():
                        ws = next_char
                        while ws < len(chunk_str) and not chunk_str[ws].isspace():
                            ws += 1
                        while ws < len(chunk_str) and chunk_str[ws].isspace():
                            ws += 1
                        if ws < len(chunk_str):
                            next_char = ws
                pos += (
                    max(1, next_char)
                    if is_ascii
                    else len(chunk_str[: max(1, next_char)].encode("utf-8"))
                )
            return

        if raw is None:
            raw = str.encode(text)
        full_est = Estimator(self._family, "full") if eff_overlap > 0 else None
        while pos < total:
            view = raw[pos:]
            cut = self.prefix_within_tokens(view, max_tokens, boundary=boundary)
            if cut == 0:
                lead = raw[pos]
                cut = (
                    1
                    if lead < 0x80
                    else (2 if lead < 0xE0 else (3 if lead < 0xF0 else 4))
                )
            chunk_str = raw[pos : pos + cut].decode("utf-8")
            yield chunk_str
            if pos + cut >= total:
                break
            if eff_overlap == 0:
                pos += cut
                continue
            lo = 1
            hi = len(chunk_str)
            while lo < hi:
                mid = (lo + hi) // 2
                if full_est.tokens(chunk_str[mid:]) <= eff_overlap:
                    hi = mid
                else:
                    lo = mid + 1
            next_char = hi
            if next_char < len(chunk_str) and boundary != "char":
                if not chunk_str[next_char - 1].isspace():
                    ws = next_char
                    while ws < len(chunk_str) and not chunk_str[ws].isspace():
                        ws += 1
                    while ws < len(chunk_str) and chunk_str[ws].isspace():
                        ws += 1
                    if ws < len(chunk_str):
                        next_char = ws
            pos += len(chunk_str[: max(1, next_char)].encode("utf-8"))

    def stream(self) -> Stream:
        """Start an append-only streaming counter matching Full mode bit-for-bit."""
        return Stream._from_id(self._id, self._family)

    def resume(self, prefix: str | bytes, known_tokens: int) -> Stream:
        """Resume a stream in O(1) time from a known raw-prefix token count."""
        return Stream._resume_id(self._id, self._family, prefix, known_tokens)

    def prepare(self, text: str | bytes) -> Fragment:
        """Pre-score a static fragment once for O(1) associative join and splicing."""
        return Fragment._prepare(self._id, self._family, text)

    def chat_overhead(self) -> tuple[int, int, int]:
        """Return (per_message, per_name, reply_primer) chat framing tokens."""
        cached = _CHAT_OVERHEAD_CACHE.get(self._id)
        if cached is not None:
            return cached
        fn = getattr(_lib, "tocolo_light_v3_chat_overhead", None)
        if fn is None:
            raise RuntimeError("Loaded native library was built without chat support")
        oh = _ChatOverhead()
        if fn(self._id, _c.byref(oh)) != 0:
            raise RuntimeError("Invalid estimator profile")
        res = (oh.per_message, oh.per_name, oh.reply_primer)
        _CHAT_OVERHEAD_CACHE[self._id] = res
        return res

    def _role_cost(self, role: str | bytes, cache: dict[str, int]) -> int:
        # A subclass can be unhashable or define equality unrelated to its
        # UTF-8 spelling. Only reuse costs for short, built-in strings.
        if type(role) is not str or len(role) > 32:
            return self.tokens(role)
        cost = cache.get(role)
        if cost is None:
            cost = self.tokens(role)
            if len(cache) < 32:
                cache[role] = cost
        return cost

    def _collect_chat(
        self,
        messages: Iterable[ChatMessage],
        need_bytes: bool,
    ) -> tuple[int, int, int, int]:
        if _accelerator is not None and hasattr(_accelerator, "chat_collect_v3"):
            return _accelerator.chat_collect_v3(
                self._id, self._mode, messages, need_bytes
            )
        per_msg, per_name, primer = self.chat_overhead()
        role_cache: dict[str, int] = {}
        parts: list[str | bytes] = []
        text_tokens = 0
        payload = 0
        framing = 0
        total_bytes = 0
        count = 0
        for msg in messages:
            if isinstance(msg, dict):
                role = msg.get("role")
                content = msg.get("content")
                name = msg.get("name")
            elif isinstance(msg, Mapping):
                role = msg.get("role")
                content = msg.get("content")
                name = msg.get("name")
            elif isinstance(msg, tuple) and len(msg) in (2, 3):
                role = msg[0]
                content = msg[1]
                name = msg[2] if len(msg) == 3 else None
            else:
                raise TypeError(
                    "Each message must be a mapping with 'role'/'content' or a (role, content) tuple"
                )
            if role is None:
                role = ""
            if not isinstance(role, (str, bytes)):
                raise TypeError("message role and content must be str or bytes")
            count += 1
            framing += per_msg
            text_tokens += self._role_cost(role, role_cache)
            content_bytes = _push_content_parts(content, parts, need_bytes)
            payload += content_bytes
            if need_bytes:
                total_bytes += _utf8_byte_len(role) + content_bytes
            if name is not None:
                if not isinstance(name, (str, bytes)):
                    raise TypeError("message name must be str, bytes, or None")
                framing += per_name
                parts.append(name)
                name_bytes = _utf8_byte_len(name, need_bytes)
                payload += name_bytes
                if need_bytes:
                    total_bytes += name_bytes
            if len(parts) >= 256 or payload >= _BATCH_BYTES:
                text_tokens += sum(self.tokens_batch(parts))
                parts.clear()
                payload = 0
        if count > 0:
            framing += primer
        if parts:
            text_tokens += sum(self.tokens_batch(parts))
        return text_tokens + framing, count, framing, total_bytes

    def chat_estimate(self, messages: Iterable[ChatMessage]) -> ChatEstimate:
        """Estimate tokens for an iterable of chat messages (dicts or (role, content) tuples)."""
        total, count, framing, total_bytes = self._collect_chat(messages, True)
        return ChatEstimate(
            tokens=total,
            message_count=count,
            framing_tokens=framing,
            total_bytes=total_bytes,
            family=self._family,
            mode=_MODES[self._mode],
        )

    def chat_tokens(self, messages: Iterable[ChatMessage]) -> int:
        """Estimate total tokens for a sequence of chat messages."""
        return self._collect_chat(messages, False)[0]

    def tool_overhead(self) -> tuple[int, int]:
        """Return (base, per_tool) tool-declaration framing tokens."""
        cached = _TOOL_OVERHEAD_CACHE.get(self._id)
        if cached is not None:
            return cached
        fn = getattr(_lib, "tocolo_light_v3_tool_overhead", None)
        if fn is None:
            return (12, 8)
        oh = _ToolOverhead()
        if fn(self._id, _c.byref(oh)) != 0:
            raise RuntimeError("Invalid estimator profile")
        res = (oh.base, oh.per_tool)
        _TOOL_OVERHEAD_CACHE[self._id] = res
        return res

    def tools_tokens(self, tools: Iterable[Mapping[str, object]]) -> int:
        """Estimate total tokens for OpenAI/Anthropic/Gemini tool declarations."""
        base, per_tool = self.tool_overhead()
        parts: list[str] = []
        count = 0
        payload = 0
        subtotal = 0
        for item in tools:
            if not (isinstance(item, dict) or isinstance(item, Mapping)):
                raise TypeError("Each tool must be a mapping")
            fn_obj = item.get("function")
            src = (
                fn_obj
                if (isinstance(fn_obj, dict) or isinstance(fn_obj, Mapping))
                else item
            )
            raw_name = src.get("name")
            raw_desc = src.get("description")
            name = "" if raw_name is None else raw_name
            desc = "" if raw_desc is None else raw_desc
            params = src.get("parameters")
            if params is None:
                params = src.get("input_schema", "")
            if not isinstance(name, str) or not isinstance(desc, str):
                raise TypeError("tool name and description must be strings")
            params_str = (
                params
                if isinstance(params, str)
                else ""
                if params is None
                else _json.dumps(params, separators=(",", ":"), ensure_ascii=False)
            )
            count += 1
            parts.append(name)
            parts.append(desc)
            parts.append(params_str)
            payload += (
                _utf8_byte_len(name, False)
                + _utf8_byte_len(desc, False)
                + _utf8_byte_len(params_str, False)
            )
            if len(parts) >= 256 or payload >= _BATCH_BYTES:
                subtotal += sum(self.tokens_batch(parts))
                parts.clear()
                payload = 0
        if count == 0:
            return 0
        return base + count * per_tool + subtotal + sum(self.tokens_batch(parts))

    def fit_messages(
        self,
        messages: Iterable[ChatMessage],
        max_tokens: int,
        *,
        keep_leading: int = 1,
    ) -> FitPlan:
        """Prioritize up to keep_leading messages, then the newest suffix.

        A plan may retain fewer leading messages or no suffix. Check both
        boundaries before sending. Budget for tools and media separately.
        """
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens < 0
        ):
            raise ValueError("max_tokens must be a non-negative integer")
        if (
            isinstance(keep_leading, bool)
            or not isinstance(keep_leading, int)
            or keep_leading < 0
        ):
            raise ValueError("keep_leading must be a non-negative integer")
        # Fit scans newest-first. Snapshot one-shot iterables at yield time,
        # while ordinary lists/tuples keep the no-copy path.
        seq = messages if type(messages) in (list, tuple) else [
            _snapshot_turn(m) for m in messages
        ]
        if _accelerator is not None and hasattr(_accelerator, "fit_messages_v3"):
            kl, ds, de, dr, kc, tot = _accelerator.fit_messages_v3(
                self._id, self._mode, seq, max_tokens, keep_leading
            )
            return FitPlan(
                kept_leading=kl,
                drop_start=ds,
                drop_end=de,
                dropped_count=dr,
                kept_count=kc,
                total_tokens=tot,
            )
        n = len(seq)
        if n == 0:
            return FitPlan(0, 0, 0, 0, 0, 0)
        per_msg, per_name, primer = self.chat_overhead()
        role_cache: dict[str, int] = {}
        tok = self.tokens

        def msg_cost(m) -> int:
            if isinstance(m, dict):
                role = m.get("role")
                content = m.get("content")
                name = m.get("name")
            elif isinstance(m, Mapping):
                role = m.get("role")
                content = m.get("content")
                name = m.get("name")
            elif isinstance(m, tuple) and len(m) in (2, 3):
                role, content = m[0], m[1]
                name = m[2] if len(m) == 3 else None
            else:
                raise TypeError("Each message must be a mapping or (role, content) tuple")
            if role is None:
                role = ""
            if not isinstance(role, (str, bytes)):
                raise TypeError("message role and content must be str or bytes")
            rt = self._role_cost(role, role_cache)
            c = per_msg + rt
            if isinstance(content, (str, bytes)):
                c += tok(content)
            elif content is not None:
                cparts: list[str | bytes] = []
                _push_content_parts(content, cparts, False)
                if cparts:
                    c += sum(self.tokens_batch(cparts))
            if name is not None:
                c += per_name + tok(name)
            return c

        pinned = min(keep_leading, n)
        total = 0
        kept_leading = 0
        for i in range(pinned):
            cost = msg_cost(seq[i])
            nxt = (primer + cost) if kept_leading == 0 else (total + cost)
            if nxt > max_tokens:
                break
            total = nxt
            kept_leading += 1
        drop_end = n
        if kept_leading == pinned:
            chunk = 8
            hi = n
            stopped = False
            while hi > pinned and not stopped:
                lo = max(pinned, hi - chunk)
                parts: list[str] = []
                base_costs: list[int] = []
                part_counts: list[int] = []
                batch_ok = True
                for i in range(hi - 1, lo - 1, -1):
                    m = seq[i]
                    p0 = len(parts)
                    # Custom getters may have side effects or raise. Access
                    # them once, only if this turn is actually considered.
                    if type(m) is dict:
                        role = m.get("role")
                        content = m.get("content")
                        name = m.get("name")
                    elif type(m) is tuple and len(m) in (2, 3):
                        role, content = m[0], m[1]
                        name = m[2] if len(m) == 3 else None
                    else:
                        batch_ok = False
                        break
                    if role is None:
                        role = ""
                    if type(role) is not str:
                        batch_ok = False
                        break
                    try:
                        rt = self._role_cost(role, role_cache)
                    except UnicodeEncodeError:
                        batch_ok = False
                        break
                    base = per_msg + rt
                    fast = True
                    if content is not None:
                        if isinstance(content, str):
                            if not str.isascii(content):
                                try:
                                    str.encode(content)
                                except UnicodeEncodeError:
                                    fast = False
                            if fast:
                                parts.append(content)
                        else:
                            fast = False
                    if fast and name is not None:
                        if isinstance(name, str):
                            if not str.isascii(name):
                                try:
                                    str.encode(name)
                                except UnicodeEncodeError:
                                    fast = False
                            if fast:
                                base += per_name
                                parts.append(name)
                        else:
                            fast = False
                    if not fast:
                        del parts[p0:]
                        batch_ok = False
                        break
                    part_counts.append(len(parts) - p0)
                    base_costs.append(base)
                counts = self.tokens_batch(parts) if parts else []
                pi = 0
                for k, base in enumerate(base_costs):
                    cost = base
                    for _ in range(part_counts[k]):
                        cost += counts[pi]
                        pi += 1
                    nxt = (primer + cost) if total == 0 else (total + cost)
                    if nxt > max_tokens:
                        stopped = True
                        break
                    total = nxt
                    drop_end = hi - 1 - k
                if not stopped and not batch_ok:
                    for idx in range(hi - 1 - len(base_costs), lo - 1, -1):
                        cost = msg_cost(seq[idx])
                        nxt = (primer + cost) if total == 0 else (total + cost)
                        if nxt > max_tokens:
                            stopped = True
                            break
                        total = nxt
                        drop_end = idx
                hi = lo
                if chunk < 32:
                    chunk <<= 1
        dropped = max(0, drop_end - kept_leading)
        return FitPlan(
            kept_leading=kept_leading,
            drop_start=kept_leading,
            drop_end=drop_end,
            dropped_count=dropped,
            kept_count=n - dropped,
            total_tokens=total,
        )


class Stream:
    """Append-only Full counter. Operations on the same stream are serialized."""

    __slots__ = ("_buf", "_family", "_pending", "_lock")

    def __new__(cls, *args, **kwargs):
        # Both native backends may release the GIL. The state, pending UTF-8
        # and checkpoint must move together, including on free-threaded Python.
        obj = super().__new__(cls)
        obj._lock = _RLock()
        return obj

    def __init__(self, model: str = "universal", *, strict: bool = True):
        est = Estimator(model, "full", strict=strict)
        self._pending = b""
        if _accelerator is not None:
            self._buf = _accelerator.stream_init(est._id)
            self._family = est._family
            return
        if not hasattr(_lib, "tocolo_light_v3_stream_init"):
            raise RuntimeError(
                "Loaded native library was built without v3 stream support"
            )
        self._buf = (_c.c_uint8 * 40)()
        self._family = est._family
        if _lib.tocolo_light_v3_stream_init(est._id, self._buf) != 0:
            raise ValueError(f"Unknown Tocolo Light model or family: {model!r}")

    @classmethod
    def for_model(cls, model: str) -> Stream:
        """Start a stream by resolving any model name flexibly (fallback to universal)."""
        return cls(model, strict=False)

    @classmethod
    def resume(
        cls,
        prefix: str | bytes,
        known_tokens: int,
        model: str = "universal",
        *,
        strict: bool = True,
    ) -> Stream:
        """Resume a stream in O(1) time from a known raw-prefix token count."""
        est = Estimator(model, "full", strict=strict)
        return cls._resume_id(est._id, est._family, prefix, known_tokens)

    @classmethod
    def resume_for_model(
        cls, prefix: str | bytes, known_tokens: int, model: str
    ) -> Stream:
        """Flexibly resolve model (fallback to universal) and resume in O(1) time."""
        return cls.resume(prefix, known_tokens, model, strict=False)

    @classmethod
    def _resume_id(
        cls, fam_id: int, family: str, prefix: str | bytes, known_tokens: int
    ) -> Stream:
        if (
            isinstance(known_tokens, bool)
            or not isinstance(known_tokens, int)
            or known_tokens < 0
        ):
            raise ValueError("known_tokens must be a non-negative integer")
        if known_tokens > 0xFFFFFFFFFFFFFFFF:
            raise ValueError("Invalid prefix token count")
        if _accelerator is not None:
            obj = cls.__new__(cls)
            obj._buf = _accelerator.stream_resume(fam_id, prefix, known_tokens)
            obj._family = family
            obj._pending = b""
            return obj
        if not hasattr(_lib, "tocolo_light_v3_stream_resume"):
            raise RuntimeError(
                "Loaded native library was built without v3 resume support"
            )
        obj = cls.__new__(cls)
        obj._buf = (_c.c_uint8 * 40)()
        obj._family = family
        obj._pending = b""
        if isinstance(prefix, str) and _utf8 is not None:
            length = _c.c_ssize_t()
            pointer = _utf8(prefix, _c.byref(length))
            status = _lib.tocolo_light_v3_stream_resume_valid_utf8(
                fam_id, pointer, length.value, known_tokens, obj._buf
            )
        else:
            raw = str.encode(prefix) if isinstance(prefix, str) else prefix
            if not isinstance(raw, bytes):
                raise TypeError("expected str or UTF-8 bytes")
            status = _lib.tocolo_light_v3_stream_resume(
                fam_id, raw, bytes.__len__(raw), known_tokens, obj._buf
            )
        if status == -2:
            raise ValueError("Expected valid UTF-8 bytes")
        if status != 0:
            raise ValueError("Invalid prefix token count")
        return obj

    @classmethod
    def _from_id(cls, fam_id: int, family: str) -> Stream:
        if _accelerator is not None:
            obj = cls.__new__(cls)
            obj._buf = _accelerator.stream_init(fam_id)
            obj._family = family
            obj._pending = b""
            return obj
        if not hasattr(_lib, "tocolo_light_v3_stream_init"):
            raise RuntimeError(
                "Loaded native library was built without v3 stream support"
            )
        obj = cls.__new__(cls)
        obj._buf = (_c.c_uint8 * 40)()
        obj._family = family
        obj._pending = b""
        if _lib.tocolo_light_v3_stream_init(fam_id, obj._buf) != 0:
            raise ValueError("Invalid stream profile")
        return obj

    @property
    def family(self) -> str:
        return self._family

    @property
    def pending_bytes(self) -> int:
        """Number of incomplete trailing UTF-8 bytes currently buffered (0..=3)."""
        with self._lock:
            return len(self._pending)

    def copy(self) -> Stream:
        """Return an instant checkpoint copy of this stream."""
        with self._lock:
            obj = Stream.__new__(Stream)
            if _accelerator is not None:
                obj._buf = bytearray(self._buf)
            else:
                obj._buf = (_c.c_uint8 * 40).from_buffer_copy(self._buf)
            obj._family = self._family
            obj._pending = self._pending
            return obj

    __copy__ = copy

    def __deepcopy__(self, memo: dict) -> Stream:
        return self.copy()

    def _push_complete(self, chunk: str | bytes) -> int:
        if _accelerator is not None:
            return _accelerator.stream_push(self._buf, chunk)
        out = _c.c_uint64()
        if isinstance(chunk, str) and _utf8 is not None:
            length = _c.c_ssize_t()
            pointer = _utf8(chunk, _c.byref(length))
            status = _lib.tocolo_light_v3_stream_push_valid_utf8(
                self._buf, pointer, length.value, _c.byref(out)
            )
        else:
            raw = str.encode(chunk) if isinstance(chunk, str) else chunk
            if not isinstance(raw, bytes):
                raise TypeError("expected str or UTF-8 bytes")
            status = _lib.tocolo_light_v3_stream_push(
                self._buf, raw, bytes.__len__(raw), _c.byref(out)
            )
        if status == -2:
            raise ValueError("Expected valid UTF-8 bytes")
        if status:
            raise ValueError("Stream overflow or corrupt state")
        return out.value

    def push(self, chunk: str | bytes) -> int:
        """Append a complete UTF-8 chunk and return the updated Full token estimate."""
        with self._lock:
            if self._pending:
                raise ValueError(
                    "Cannot call push() while incomplete UTF-8 bytes are pending; use push_bytes()"
                )
            return self._push_complete(chunk)

    def push_bytes(self, chunk: bytes | bytearray | memoryview) -> int:
        """Append raw UTF-8 bytes that may split multi-byte characters across chunks."""
        if isinstance(chunk, (bytearray, memoryview)):
            raw = bytes(chunk)
        elif isinstance(chunk, bytes):
            raw = chunk if type(chunk) is bytes else bytes.__getitem__(chunk, slice(None))
        else:
            raise TypeError("expected bytes, bytearray, or memoryview")
        with self._lock:
            if not raw:
                return self.tokens()
            if not self._pending:
                try:
                    return self._push_complete(raw)
                except ValueError:
                    pass
            data = self._pending + raw if self._pending else raw
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError as err:
                if err.reason == "unexpected end of data":
                    prefix = data[: err.start].decode("utf-8")
                    if prefix:
                        self._push_complete(prefix)
                    self._pending = data[err.start :]
                    return self.tokens()
                raise ValueError("Expected valid UTF-8 bytes") from None
            tokens = self._push_complete(text)
            self._pending = b""
            return tokens

    def finish(self) -> int:
        """Verify no truncated UTF-8 sequence remains and return the final token count."""
        with self._lock:
            if self._pending:
                raise ValueError("Incomplete trailing UTF-8 sequence at end of stream")
            return self.tokens()

    def tokens(self) -> int:
        """Return the current Full token estimate in O(1) time."""
        with self._lock:
            if _accelerator is not None:
                return _accelerator.stream_tokens(self._buf)
            out = _c.c_uint64()
            if _lib.tocolo_light_v3_stream_tokens(self._buf, _c.byref(out)) != 0:
                raise RuntimeError("Corrupt stream state")
            return out.value


class Fragment:
    """Reusable O(1) associative fragment monoid (64-byte handle-free state)."""

    __slots__ = ("_buf", "_id", "_family")

    def __init__(
        self, text: str | bytes, model: str = "universal", *, strict: bool = True
    ):
        est = Estimator(model, "full", strict=strict)
        frag = Fragment._prepare(est._id, est._family, text)
        self._buf = frag._buf
        self._id = frag._id
        self._family = frag._family

    @classmethod
    def for_model(cls, text: str | bytes, model: str) -> Fragment:
        """Prepare a fragment by resolving any model name flexibly (fallback to universal)."""
        return cls(text, model, strict=False)

    @classmethod
    def _prepare(cls, fam_id: int, family: str, text: str | bytes) -> Fragment:
        if _accelerator is not None:
            obj = cls.__new__(cls)
            obj._buf = _accelerator.fragment_prepare(fam_id, text)
            obj._id = fam_id
            obj._family = family
            return obj
        if not hasattr(_lib, "tocolo_light_v3_fragment_prepare"):
            raise RuntimeError(
                "Loaded native library was built without v3 fragment support"
            )
        obj = cls.__new__(cls)
        obj._buf = (_c.c_uint8 * 64)()
        obj._id = fam_id
        obj._family = family
        if isinstance(text, str) and _utf8 is not None:
            length = _c.c_ssize_t()
            pointer = _utf8(text, _c.byref(length))
            status = _lib.tocolo_light_v3_fragment_prepare_valid_utf8(
                fam_id, pointer, length.value, obj._buf
            )
        else:
            raw = str.encode(text) if isinstance(text, str) else text
            if not isinstance(raw, bytes):
                raise TypeError("expected str or UTF-8 bytes")
            status = _lib.tocolo_light_v3_fragment_prepare(
                fam_id, raw, bytes.__len__(raw), obj._buf
            )
        if status == -2:
            raise ValueError("Expected valid UTF-8 bytes")
        if status:
            raise ValueError("Stream overflow or corrupt state")
        return obj

    @property
    def family(self) -> str:
        return self._family

    def join(self, other: Fragment) -> Fragment:
        """Combine two fragments in O(1) time (must share the same family)."""
        if not isinstance(other, Fragment):
            raise TypeError("expected a Fragment")
        out = Fragment.__new__(Fragment)
        out._id = self._id
        out._family = self._family
        if _accelerator is not None:
            out._buf = _accelerator.fragment_join(self._buf, other._buf)
            return out
        out._buf = (_c.c_uint8 * 64)()
        status = _lib.tocolo_light_v3_fragment_join(self._buf, other._buf, out._buf)
        if status == -1:
            raise ValueError("cannot join Fragments from different families")
        if status != 0:
            raise ValueError("Fragment length overflow or corrupt state")
        return out

    def splice(self, insert: str | bytes, suffix: Fragment) -> int:
        """Count self + insert + suffix in O(len(insert)) time."""
        if not isinstance(suffix, Fragment):
            raise TypeError("expected a Fragment")
        if self._id != suffix._id:
            raise ValueError("cannot join Fragments from different families")
        mid = Fragment._prepare(self._id, self._family, insert)
        return self.join(mid).join(suffix).tokens()

    def tokens(self) -> int:
        """Return the exact Full token count in O(1) time."""
        if _accelerator is not None:
            return _accelerator.fragment_tokens(self._buf)
        out = _c.c_uint64()
        if _lib.tocolo_light_v3_fragment_tokens(self._buf, _c.byref(out)) != 0:
            raise RuntimeError("Corrupt fragment state")
        return out.value

    def averaged_tokens(self) -> int:
        """Return the O(1) parity-averaged token count (eliminates odd-byte edit flicker)."""
        if _accelerator is not None:
            return _accelerator.fragment_averaged_tokens(self._buf)
        if not hasattr(_lib, "tocolo_light_v3_fragment_averaged_tokens"):
            raise RuntimeError(
                "Loaded native library was built without averaged_tokens support"
            )
        out = _c.c_uint64()
        if _lib.tocolo_light_v3_fragment_averaged_tokens(self._buf, _c.byref(out)) != 0:
            raise RuntimeError("Corrupt fragment state")
        return out.value


class V1Estimator:
    """Legacy first-generation (tocolo-light-v1) estimator."""

    __slots__ = ("_id", "_mode", "_family")

    def __init__(self, model: str = "o200k", mode: V1Mode = "balanced"):
        if not isinstance(model, str):
            raise TypeError("model must be a string")
        mode_id = _enum_index(mode, _V1_MODES, "mode must be balanced, fast, full or tiny")
        name = str.encode(model)
        self._id = _lib.tocolo_light_v1_resolve(name, len(name))
        if self._id < 0:
            raise ValueError(f"Unknown Tocolo Light model or family: {model!r}")
        self._mode = mode_id
        self._family = _lib.tocolo_light_v1_family_name(self._id).decode("ascii")

    @property
    def family(self) -> str:
        return self._family

    @property
    def mode(self) -> V1Mode:
        return _V1_MODES[self._mode]

    def _count(self, text: str | bytes) -> tuple[_Output, int]:
        return _ctypes_count(
            _lib.tocolo_light_v1_estimate,
            _lib.tocolo_light_v1_estimate_valid_utf8,
            self._id,
            self._mode,
            text,
        )

    def tokens(self, text: str | bytes) -> int:
        """Estimate tokens with v1, omitting metadata."""
        if _accelerator is not None:
            return _accelerator.count(self._id, self._mode, text, False)
        return self._count(text)[0].tokens

    def estimate(self, text: str | bytes) -> Estimate:
        """Estimate tokens with v1 and include sampling metadata."""
        if _accelerator is not None:
            count, scored, size = _accelerator.count(self._id, self._mode, text, True)
            return Estimate(
                count,
                self._family,
                _V1_MODES[self._mode],
                scored,
                size,
                method="tocolo-light-v1",
            )
        result, size = self._count(text)
        return Estimate(
            result.tokens,
            self._family,
            _V1_MODES[self._mode],
            result.sampled_bytes,
            size,
            method="tocolo-light-v1",
        )


_UNIVERSAL: Estimator | None = None


def _default() -> Estimator:
    global _UNIVERSAL
    if _UNIVERSAL is None:
        _UNIVERSAL = Estimator("universal", "selective")
    return _UNIVERSAL


def estimate(
    text: str | bytes,
    model: str = "universal",
    mode: Mode = "selective",
    *,
    strict: bool = True,
) -> Estimate:
    """Convenience entry point for a single unified estimate (defaults to universal)."""
    if (
        type(model) is str
        and model == "universal"
        and type(mode) is str
        and mode == "selective"
        and strict is True
    ):
        return _default().estimate(text)
    return Estimator(model, mode, strict=strict).estimate(text)


def tokens(
    text: str | bytes,
    model: str = "universal",
    mode: Mode = "selective",
    *,
    strict: bool = True,
) -> int:
    """Drop-in token count (defaults to the model-agnostic universal profile)."""
    if (
        type(model) is str
        and model == "universal"
        and type(mode) is str
        and mode == "selective"
        and strict is True
    ):
        return _default().tokens(text)
    return Estimator(model, mode, strict=strict).tokens(text)


def tokens_batch(
    texts: Iterable[str | bytes],
    model: str = "universal",
    mode: Mode = "selective",
    *,
    strict: bool = True,
) -> list[int]:
    """Estimate token counts for an iterable of texts in one call (defaults to universal)."""
    if (
        type(model) is str
        and model == "universal"
        and type(mode) is str
        and mode == "selective"
        and strict is True
    ):
        return _default().tokens_batch(texts)
    return Estimator(model, mode, strict=strict).tokens_batch(texts)


def tokens_range(text: str | bytes, mode: Mode = "selective") -> TokenRange:
    """Estimate the (low, median, high) token range across 10 frontier families."""
    mode_id = _enum_index(
        mode, _MODES, "mode must be selective, balanced, fast, full or tiny"
    )
    if _accelerator is not None and hasattr(_accelerator, "tokens_range_v3"):
        lo, med, hi = _accelerator.tokens_range_v3(mode_id, text)
        return TokenRange(low=lo, median=med, high=hi)
    fn = getattr(_lib, "tocolo_light_v3_tokens_range", None)
    if fn is None:
        raise RuntimeError("Loaded native library was built without tokens_range support")
    out = _TokenRange()
    if isinstance(text, str) and _utf8 is not None:
        length = _c.c_ssize_t()
        pointer = _utf8(text, _c.byref(length))
        status = _lib.tocolo_light_v3_tokens_range_valid_utf8(
            mode_id, pointer, length.value, _c.byref(out)
        )
    else:
        raw = str.encode(text) if isinstance(text, str) else text
        if not isinstance(raw, bytes):
            raise TypeError("expected str or UTF-8 bytes")
        status = fn(mode_id, raw, bytes.__len__(raw), _c.byref(out))
    if status == -2:
        raise ValueError("Expected valid UTF-8 bytes")
    if status != 0:
        raise ValueError(f"Invalid Tocolo Light arguments ({status})")
    return TokenRange(low=out.low, median=out.median, high=out.high)


def tokens_range_batch(
    texts: Iterable[str | bytes], mode: Mode = "selective"
) -> list[TokenRange]:
    """Estimate (low, median, high) frontier token ranges across an iterable in L2-tiled batches."""
    mode_id = _enum_index(
        mode, _MODES, "mode must be selective, balanced, fast, full or tiny"
    )
    if _accelerator is not None and hasattr(_accelerator, "tokens_range_batch_v3"):
        return [
            TokenRange(low=lo, median=med, high=hi)
            for lo, med, hi in _accelerator.tokens_range_batch_v3(mode_id, texts)
        ]
    fn_batch = getattr(_lib, "tocolo_light_v3_tokens_range_batch", None)
    fn_valid = getattr(_lib, "tocolo_light_v3_tokens_range_batch_valid_utf8", None)
    if fn_batch is None or fn_valid is None:
        return [tokens_range(item, mode) for item in texts]
    out: list[TokenRange] = []
    tile = 256
    buf_ptrs = (_c.c_void_p * tile)()
    buf_lens = (_c.c_size_t * tile)()
    buf_out = (_TokenRange * tile)()
    keep: list[object] = []
    n = 0
    payload = 0
    all_trusted = True

    def flush() -> None:
        nonlocal n, all_trusted, payload
        if n == 0:
            return
        fn = fn_valid if all_trusted else fn_batch
        status = fn(mode_id, buf_ptrs, buf_lens, n, buf_out)
        keep.clear()
        count = n
        n = 0
        payload = 0
        all_trusted = True
        if status == -2:
            raise ValueError("Expected valid UTF-8 bytes")
        if status != 0:
            raise ValueError(f"Invalid Tocolo Light arguments ({status})")
        for i in range(count):
            r = buf_out[i]
            out.append(TokenRange(low=r.low, median=r.median, high=r.high))

    for item in texts:
        if isinstance(item, str) and _utf8 is not None:
            length = _c.c_ssize_t()
            ptr = _utf8(item, _c.byref(length))
            keep.append(item)
            buf_ptrs[n] = ptr
            buf_lens[n] = length.value
        else:
            raw = str.encode(item) if isinstance(item, str) else item
            if not isinstance(raw, bytes):
                raise TypeError("expected str or UTF-8 bytes")
            keep.append(raw)
            buf_ptrs[n] = _c.cast(raw, _c.c_void_p).value
            buf_lens[n] = bytes.__len__(raw)
            if not isinstance(item, str):
                all_trusted = False
        payload += buf_lens[n]
        n += 1
        if n == tile or payload >= _BATCH_BYTES:
            flush()
    flush()
    return out


def estimate_v1(
    text: str | bytes, model: str = "o200k", mode: V1Mode = "balanced"
) -> Estimate:
    """Convenience entry point for a single legacy v1 estimate."""
    return V1Estimator(model, mode).estimate(text)


def _check_media_status(status: int, raw: _MediaCounts) -> MediaCounts:
    if status == -7:
        raise OverflowError("Media token count overflow")
    if status != 0:
        raise ValueError("Unsupported or invalid media request")
    return MediaCounts(
        image=raw.image,
        audio=raw.audio,
        video=raw.video,
        clipped_audio=bool(raw.clipped_audio),
    )


class MediaEstimator:
    """Zero-allocation metadata-only multimodal token estimator (requires specific model ID)."""

    __slots__ = ("_id", "_profile")

    def __init__(self, model: str):
        if not isinstance(model, str):
            raise TypeError("model must be a string")
        fn = getattr(_lib, "tocolo_light_media_resolve", None)
        if fn is None:
            raise RuntimeError("Loaded native library was built without media support")
        raw = str.encode(model)
        self._id = fn(raw, len(raw))
        if self._id < 0:
            raise ValueError(f"Unsupported media model: {model!r}")
        self._profile = _lib.tocolo_light_media_profile_name(self._id).decode("ascii")

    @property
    def profile(self) -> str:
        return self._profile

    def image(
        self, width: int, height: int, detail: Detail = "auto"
    ) -> MediaCounts:
        """Count tokens for a still image from pixel dimensions and detail mode."""
        detail_id = _enum_index(
            detail, _DETAILS, "detail must be auto, low, medium, high or original"
        )
        if (
            isinstance(width, bool)
            or isinstance(height, bool)
            or not isinstance(width, int)
            or not isinstance(height, int)
            or width < 0
            or height < 0
            or width > 0xFFFFFFFF
            or height > 0xFFFFFFFF
        ):
            raise ValueError("width and height must be u32 integers")
        out = _MediaCounts()
        status = _lib.tocolo_light_media_image(
            self._id, width, height, detail_id, _c.byref(out)
        )
        return _check_media_status(status, out)

    def audio(self, frames: int, rate: int) -> MediaCounts:
        """Count tokens for an audio clip from PCM frame count and sample rate in Hz."""
        if (
            isinstance(frames, bool)
            or isinstance(rate, bool)
            or not isinstance(frames, int)
            or not isinstance(rate, int)
            or frames < 0
            or rate < 0
            or frames > 0xFFFFFFFFFFFFFFFF
            or rate > 0xFFFFFFFF
        ):
            raise ValueError("frames and rate must be non-negative integers")
        out = _MediaCounts()
        status = _lib.tocolo_light_media_audio(
            self._id, frames, rate, _c.byref(out)
        )
        return _check_media_status(status, out)

    def video(
        self,
        width: int,
        height: int,
        millis: int,
        detail: Detail = "auto",
        soundtrack: bool = False,
    ) -> MediaCounts:
        """Count tokens for a video clip from dimensions, duration in ms, detail, and soundtrack."""
        if not isinstance(soundtrack, bool):
            raise TypeError("soundtrack must be a bool")
        detail_id = _enum_index(
            detail, _DETAILS, "detail must be auto, low, medium, high or original"
        )
        if (
            isinstance(width, bool)
            or isinstance(height, bool)
            or isinstance(millis, bool)
            or not isinstance(width, int)
            or not isinstance(height, int)
            or not isinstance(millis, int)
            or width < 0
            or height < 0
            or millis < 0
            or width > 0xFFFFFFFF
            or height > 0xFFFFFFFF
            or millis > 0xFFFFFFFFFFFFFFFF
        ):
            raise ValueError("width, height, and millis must be non-negative integers")
        out = _MediaCounts()
        status = _lib.tocolo_light_media_video(
            self._id,
            width,
            height,
            detail_id,
            millis,
            1 if soundtrack else 0,
            _c.byref(out),
        )
        return _check_media_status(status, out)
