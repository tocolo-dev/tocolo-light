"""In-process token counting through the Lexcount v1 C ABI."""

import ctypes as c
import json
import os
import sys
import weakref
from pathlib import Path
from threading import RLock


class Counter:
    """Reuse as a context manager. library is the path to the native shared library."""

    def __init__(self, model, *, cache=None, exact_text=False, library=None):
        path = library or os.environ.get("LEXCOUNT_LIBRARY")
        if not path:
            filename = {"win32": "lexcount.dll", "darwin": "liblexcount.dylib"}.get(
                sys.platform, "liblexcount.so"
            )
            path = Path(__file__).parent / filename
            if not path.is_file():
                raise ValueError(
                    "Set LEXCOUNT_LIBRARY or install a native Lexcount wheel"
                )
        self._lock = RLock()
        self._lib = lib = c.CDLL(os.fspath(path))
        lib.lexcount_v1_open.argtypes = [
            c.c_char_p,
            c.c_char_p,
            c.c_uint8,
            c.POINTER(c.c_void_p),
        ]
        lib.lexcount_v1_open.restype = c.c_void_p
        lib.lexcount_v1_count.argtypes = [c.c_void_p, c.c_char_p]
        lib.lexcount_v1_text.argtypes = [c.c_void_p, c.c_char_p, c.c_size_t]
        lib.lexcount_v1_text.restype = c.c_void_p
        lib.lexcount_v1_count.restype = c.c_void_p
        lib.lexcount_v1_close.argtypes = [c.c_void_p]
        lib.lexcount_v1_free.argtypes = [c.c_void_p]
        lib.lexcount_v1_close.restype = lib.lexcount_v1_free.restype = None
        self._handle = c.c_void_p()
        if "\0" in model or (cache is not None and b"\0" in os.fsencode(cache)):
            raise ValueError("model and cache must be NUL-free")
        error = lib.lexcount_v1_open(
            model.encode(),
            os.fsencode(cache) if cache is not None else None,
            exact_text,
            c.byref(self._handle),
        )
        if error:
            self._read(error)
        self._cleanup = weakref.finalize(self, lib.lexcount_v1_close, self._handle)

    def _read(self, pointer):
        try:
            result = json.loads(c.string_at(pointer))
        finally:
            self._lib.lexcount_v1_free(pointer)
        if "error" in result:
            raise ValueError(result["error"])
        return result

    def count(self, request):
        with self._lock:
            if not self._cleanup.alive:
                raise ValueError("closed counter")
            return self._read(
                self._lib.lexcount_v1_count(self._handle, json.dumps(request).encode())
            )

    def text(self, text, calibration=None):
        if calibration is not None:
            return self.count({"op": "text", "text": text, "calibration": calibration})
        with self._lock:
            if not self._cleanup.alive:
                raise ValueError("closed counter")
            raw = text.encode()
            return self._read(self._lib.lexcount_v1_text(self._handle, raw, len(raw)))

    def user_message(self, text, calibration=None):
        """Count a complete single-user prompt using the model’s measured framing or default checkpoint template."""
        request = {"op": "user_message", "text": text}
        if calibration is not None:
            request["calibration"] = calibration
        return self.count(request)

    def speech_request(self, text, voice):
        """Count a speech synthesis request with a named preset voice."""
        return self.count({"op": "speech_request", "text": text, "voice": voice})

    def image(self, width, height, detail="auto"):
        return self.count(
            {"op": "image", "width": width, "height": height, "detail": detail}
        )

    def audio(self, frames, sample_rate, direction):
        return self.count(
            {
                "op": "audio",
                "frames": frames,
                "sample_rate": sample_rate,
                "direction": direction,
            }
        )

    def wav_file(self, path, direction):
        return self.count(
            {"op": "wav_file", "path": os.fspath(path), "direction": direction}
        )

    def pdf(self, path):
        return self.count({"op": "pdf_file", "path": os.fspath(path)})

    def close(self):
        with self._lock:
            self._cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
