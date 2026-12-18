"""Local model-aware raw-text token estimates. No network or runtime dependencies."""

from __future__ import annotations

import ctypes as _c
import os as _os
import sys as _sys
from dataclasses import dataclass
from pathlib import Path as _Path
from typing import Iterable, Iterator, Literal, overload

__version__ = "0.1.0"
__all__ = [
    "Estimate",
    "Estimator",
    "Mode",
    "V3Estimator",
    "V3Mode",
    "__version__",
    "estimate",
    "estimate_v3",
    "families",
]

Mode = Literal["balanced", "fast", "full", "tiny"]
V3Mode = Literal["balanced", "fast", "full", "tiny", "selective"]
_MODES = ("balanced", "fast", "full", "tiny")
_V3_MODES = ("balanced", "fast", "full", "tiny", "selective")


class _Output(_c.Structure):
    _fields_ = [("tokens", _c.c_uint64), ("sampled_bytes", _c.c_uint64)]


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
    for name in ("tocolo_light_v3_estimate", "tocolo_light_v3_estimate_valid_utf8"):
        fn = getattr(lib, name, None)
        if fn is not None:
            _configure_estimate_fn(fn)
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
    return lib


_lib = _load()
if (
    "TOCOLO_LIGHT_LIBRARY" not in _os.environ
    and _Path(__file__).with_name("_accelerator.abi3.so").is_file()
):
    from . import _accelerator
else:
    _accelerator = None
_utf8 = None
if _sys.implementation.name == "cpython":
    # Borrow the cached UTF-8 representation for the lifetime of the Python str.
    _utf8 = _c.pythonapi.PyUnicode_AsUTF8AndSize
    _utf8.argtypes = [_c.py_object, _c.POINTER(_c.c_ssize_t)]
    _utf8.restype = _c.c_void_p


def families() -> tuple[str, ...]:
    """Return the available canonical profile names."""
    names = []
    while raw := _lib.tocolo_light_v1_family_name(len(names)):
        names.append(raw.decode("ascii"))
    return tuple(names)


@dataclass(frozen=True, slots=True)
class Estimate:
    """Approximate raw-text count without request framing, tools or media."""

    tokens: int
    family: str
    mode: str
    sampled_bytes: int
    total_bytes: int
    quality: Literal["estimate"] = "estimate"
    method: Literal["tocolo-light-v1", "tocolo-light-v3"] = "tocolo-light-v1"

    @property
    def sampled(self) -> bool:
        return self.sampled_bytes < self.total_bytes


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


class Estimator:
    """Reuse this object for repeated calls. Unrecognized models raise ValueError."""

    __slots__ = ("_id", "_mode", "_family")

    def __init__(self, model: str = "o200k", mode: Mode = "balanced"):
        if not isinstance(model, str):
            raise TypeError("model must be a string")
        if mode not in _MODES:
            raise ValueError("mode must be balanced, fast, full or tiny")
        name = str.encode(model)
        self._id = _lib.tocolo_light_v1_resolve(name, len(name))
        if self._id < 0:
            raise ValueError(f"Unknown Tocolo Light model or family: {model!r}")
        self._mode = _MODES.index(mode)
        self._family = _lib.tocolo_light_v1_family_name(self._id).decode("ascii")

    @property
    def family(self) -> str:
        return self._family

    @property
    def mode(self) -> Mode:
        return _MODES[self._mode]

    def _count(self, text: str | bytes) -> tuple[_Output, int]:
        return _ctypes_count(
            _lib.tocolo_light_v1_estimate,
            _lib.tocolo_light_v1_estimate_valid_utf8,
            self._id,
            self._mode,
            text,
        )

    def tokens(self, text: str | bytes) -> int:
        """Estimate tokens, omitting metadata."""
        if _accelerator is not None:
            return _accelerator.count(self._id, self._mode, text, False)
        return self._count(text)[0].tokens

    def estimate(self, text: str | bytes) -> Estimate:
        """Estimate tokens and include the actual sampling budget used."""
        if _accelerator is not None:
            tokens, scored, size = _accelerator.count(self._id, self._mode, text, True)
            return Estimate(tokens, self._family, _MODES[self._mode], scored, size)
        result, size = self._count(text)
        return Estimate(
            result.tokens, self._family, _MODES[self._mode], result.sampled_bytes, size
        )


class V3Estimator:
    """Unified all-26 v3 estimator (defaults to o200k and selective mode)."""

    __slots__ = ("_id", "_mode", "_family")

    def __init__(self, model: str = "o200k", mode: V3Mode = "selective"):
        if not isinstance(model, str):
            raise TypeError("model must be a string")
        if mode not in _V3_MODES:
            raise ValueError("mode must be selective, balanced, fast, full or tiny")
        if _accelerator is None and not hasattr(_lib, "tocolo_light_v3_estimate"):
            raise RuntimeError("Loaded native library was built without v3 support")
        name = str.encode(model)
        self._id = _lib.tocolo_light_v1_resolve(name, len(name))
        if self._id < 0:
            raise ValueError(f"Unknown Tocolo Light model or family: {model!r}")
        self._mode = _V3_MODES.index(mode)
        self._family = _lib.tocolo_light_v1_family_name(self._id).decode("ascii")

    @property
    def family(self) -> str:
        return self._family

    @property
    def mode(self) -> V3Mode:
        return _V3_MODES[self._mode]

    def _count(self, text: str | bytes) -> tuple[_Output, int]:
        return _ctypes_count(
            _lib.tocolo_light_v3_estimate,
            _lib.tocolo_light_v3_estimate_valid_utf8,
            self._id,
            self._mode,
            text,
        )

    def tokens(self, text: str | bytes) -> int:
        """Estimate tokens with v3, omitting metadata."""
        if _accelerator is not None:
            return _accelerator.count_v3(self._id, self._mode, text, False)
        return self._count(text)[0].tokens

    def tokens_batch(self, texts: Iterable[str | bytes]) -> list[int]:
        """Estimate tokens for an iterable of str or UTF-8 bytes in one native batch."""
        if _accelerator is not None:
            return _accelerator.count_v3_batch(self._id, self._mode, texts)
        return [self._count(t)[0].tokens for t in texts]

    def fits(self, text: str | bytes, max_tokens: int) -> bool:
        """Return True when the estimated token count does not exceed max_tokens."""
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0:
            raise ValueError("max_tokens must be a non-negative integer")
        if isinstance(text, str):
            if text.isascii() and len(text) <= max_tokens:
                return True
        elif isinstance(text, bytes):
            # Validate UTF-8 even if short, matching tokens() contract.
            return self.tokens(text) <= max_tokens
        else:
            raise TypeError("expected str or UTF-8 bytes")
        return self.tokens(text) <= max_tokens

    def prefix_within_tokens(self, text: str | bytes, max_tokens: int) -> int:
        """Return the UTF-8 byte offset of the longest v3 Full prefix fitting within max_tokens."""
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0:
            raise ValueError("max_tokens must be a non-negative integer")
        if _accelerator is not None:
            return _accelerator.prefix_v3(self._id, text, max_tokens)
        cut = _c.c_uint64()
        if isinstance(text, str) and _utf8 is not None:
            length = _c.c_ssize_t()
            pointer = _utf8(text, _c.byref(length))
            status = _lib.tocolo_light_v3_prefix_within_tokens_valid_utf8(
                self._id, pointer, length.value, max_tokens, _c.byref(cut)
            )
        else:
            raw = str.encode(text) if isinstance(text, str) else text
            if not isinstance(raw, bytes):
                raise TypeError("expected str or UTF-8 bytes")
            status = _lib.tocolo_light_v3_prefix_within_tokens(
                self._id, raw, len(raw), max_tokens, _c.byref(cut)
            )
        if status:
            raise ValueError("Expected valid UTF-8 bytes")
        return cut.value

    @overload
    def truncate(self, text: str, max_tokens: int) -> str: ...
    @overload
    def truncate(self, text: bytes, max_tokens: int) -> bytes: ...

    def truncate(self, text: str | bytes, max_tokens: int) -> str | bytes:
        """Return the longest UTF-8 prefix of text fitting within max_tokens."""
        cut = self.prefix_within_tokens(text, max_tokens)
        if isinstance(text, bytes):
            return text[:cut]
        if cut == 0:
            return ""
        raw = str.encode(text)
        if cut >= len(raw):
            return text
        return raw[:cut].decode("utf-8")

    def chunks(self, text: str, max_tokens: int) -> Iterator[str]:
        """Yield non-overlapping UTF-8 slices of text each fitting within max_tokens."""
        if not isinstance(text, str):
            raise TypeError("chunks expects a str")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 0:
            raise ValueError("max_tokens must be a non-negative integer")
        if max_tokens == 0 or not text:
            return
        raw = str.encode(text)
        pos = 0
        total = len(raw)
        while pos < total:
            view = raw[pos:]
            cut = self.prefix_within_tokens(view, max_tokens)
            if cut == 0:
                # Single scalar exceeds max_tokens; advance by one UTF-8 scalar.
                lead = raw[pos]
                cut = 1 if lead < 0x80 else (2 if lead < 0xE0 else (3 if lead < 0xF0 else 4))
            yield raw[pos : pos + cut].decode("utf-8")
            pos += cut

    def estimate(self, text: str | bytes) -> Estimate:
        """Estimate tokens with v3 and include sampling metadata."""
        if _accelerator is not None:
            tokens, scored, size = _accelerator.count_v3(
                self._id, self._mode, text, True
            )
            return Estimate(
                tokens,
                self._family,
                _V3_MODES[self._mode],
                scored,
                size,
                method="tocolo-light-v3",
            )
        result, size = self._count(text)
        return Estimate(
            result.tokens,
            self._family,
            _V3_MODES[self._mode],
            result.sampled_bytes,
            size,
            method="tocolo-light-v3",
        )


def estimate(
    text: str | bytes, model: str = "o200k", mode: Mode = "balanced"
) -> Estimate:
    """Convenience entry point for a single v1 estimate."""
    return Estimator(model, mode).estimate(text)


def estimate_v3(
    text: str | bytes, model: str = "o200k", mode: V3Mode = "selective"
) -> Estimate:
    """Convenience entry point for a single unified all-26 v3 estimate."""
    return V3Estimator(model, mode).estimate(text)
