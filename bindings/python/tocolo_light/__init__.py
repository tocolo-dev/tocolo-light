"""Local model-aware raw-text token estimates. No network or runtime dependencies."""

from __future__ import annotations

import ctypes as _c
import os as _os
import sys as _sys
from dataclasses import dataclass
from pathlib import Path as _Path
from typing import Literal

__version__ = "0.1.0"
__all__ = ["Estimate", "Estimator", "Mode", "__version__", "estimate", "families"]

Mode = Literal["balanced", "fast", "full", "tiny"]
_MODES = ("balanced", "fast", "full", "tiny")


class _Output(_c.Structure):
    _fields_ = [("tokens", _c.c_uint64), ("sampled_bytes", _c.c_uint64)]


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
        fn.argtypes = [
            _c.c_int32,
            _c.c_int32,
            _c.c_void_p,
            _c.c_size_t,
            _c.POINTER(_Output),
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
    mode: Mode
    sampled_bytes: int
    total_bytes: int
    quality: Literal["estimate"] = "estimate"
    method: Literal["tocolo-light-v1"] = "tocolo-light-v1"

    @property
    def sampled(self) -> bool:
        return self.sampled_bytes < self.total_bytes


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
        result = _Output()
        if isinstance(text, str) and _utf8 is not None:
            length = _c.c_ssize_t()
            pointer = _utf8(text, _c.byref(length))
            size = length.value
            status = _lib.tocolo_light_v1_estimate_valid_utf8(
                self._id, self._mode, pointer, size, _c.byref(result)
            )
        else:
            if isinstance(text, str):
                text = str.encode(text)
            if not isinstance(text, bytes):
                raise TypeError("expected str or UTF-8 bytes")
            size = bytes.__len__(text)
            status = _lib.tocolo_light_v1_estimate(
                self._id, self._mode, text, size, _c.byref(result)
            )
        if status:
            raise ValueError("Expected valid UTF-8 bytes")
        return result, size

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


def estimate(
    text: str | bytes, model: str = "o200k", mode: Mode = "balanced"
) -> Estimate:
    """Convenience entry point for a single estimate."""
    return Estimator(model, mode).estimate(text)
