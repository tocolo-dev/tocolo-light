"""In-process token counting with the native Lexcount library."""

import ctypes as c
import json
import os
import struct
import sys
import weakref
from array import array as _array
from contextlib import contextmanager
from functools import cache as _cache
from pathlib import Path as _Path
from threading import Condition

from .types import (
    Batch,
    Buffer,
    Chunk,
    ChunkBoundary,
    ContextCheck,
    ContextSampleCheck,
    CostEstimate,
    CurrencyCost,
    ExchangeRate,
    Count,
    CountBreakdown,
    CountUnit,
    Detail,
    Direction,
    ModelComparison,
    Path,
    PdfCount,
    PricingTier,
    Quality,
    RequestCount,
    RequestProfile,
    SampleEstimate,
    SampledContextCheck,
    SectionProfile,
    StreamCounters,
    StreamStats,
    TokenizerFormat,
    TrimResult,
    TrimStrategy,
    Usage,
)

__all__ = [
    "Counter",
    "CounterPool",
    "StreamCounter",
    "artifacts",
    "compare_request",
    "compare_text",
    "model_info",
    "models",
    "Batch",
    "Buffer",
    "Chunk",
    "ChunkBoundary",
    "ContextCheck",
    "ContextSampleCheck",
    "CostEstimate",
    "CurrencyCost",
    "ExchangeRate",
    "Count",
    "CountBreakdown",
    "CountUnit",
    "Detail",
    "Direction",
    "ModelComparison",
    "Path",
    "PdfCount",
    "PricingTier",
    "Quality",
    "RequestCount",
    "RequestProfile",
    "SampleEstimate",
    "SampledContextCheck",
    "SectionProfile",
    "StreamCounters",
    "StreamStats",
    "TokenizerFormat",
    "TrimResult",
    "TrimStrategy",
    "Usage",
]


@_cache
def _load(path):
    lib = c.CDLL(os.fspath(path))
    lib.lexcount_v2_abi_version.argtypes = []
    lib.lexcount_v2_abi_version.restype = c.c_uint32
    abi = lib.lexcount_v2_abi_version()
    if abi != 2:
        raise ValueError(f"incompatible Lexcount native library ABI version {abi} (expected 2)")
    lib.lexcount_v2_open.argtypes = [
        c.c_char_p,
        c.c_char_p,
        c.c_uint8,
        c.POINTER(c.c_void_p),
    ]
    lib.lexcount_v2_open.restype = c.c_void_p
    lib.lexcount_v2_open_artifact.argtypes = [
        c.c_char_p,
        c.c_char_p,
        c.c_size_t,
        c.c_uint8,
        c.POINTER(c.c_void_p),
    ]
    lib.lexcount_v2_open_artifact.restype = c.c_void_p
    lib.lexcount_v2_open_tokenizer_bytes.argtypes = [
        c.c_char_p,
        c.c_char_p,
        c.c_char_p,
        c.c_char_p,
        c.c_size_t,
        c.POINTER(c.c_void_p),
    ]
    lib.lexcount_v2_open_tokenizer_bytes.restype = c.c_void_p
    lib.lexcount_v2_open_tokenizer_file.argtypes = [
        c.c_char_p,
        c.c_char_p,
        c.c_char_p,
        c.c_char_p,
        c.POINTER(c.c_void_p),
    ]
    lib.lexcount_v2_open_tokenizer_file.restype = c.c_void_p
    lib.lexcount_v2_counter_info.argtypes = [c.c_void_p]
    lib.lexcount_v2_counter_info.restype = c.c_void_p
    lib.lexcount_v2_count.argtypes = [c.c_void_p, c.c_char_p]
    lib.lexcount_v2_count.restype = c.c_void_p
    lib.lexcount_v2_close.argtypes = [c.c_void_p]
    lib.lexcount_v2_free.argtypes = [c.c_void_p]
    lib.lexcount_v2_close.restype = lib.lexcount_v2_free.restype = None
    lib.lexcount_v2_text_tokens.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_size_t,
        c.POINTER(c.c_uint64),
    ]
    lib.lexcount_v2_text_batch.argtypes = [
        c.c_void_p,
        c.c_void_p,
        c.c_size_t,
        c.POINTER(c.c_size_t),
        c.c_size_t,
        c.POINTER(c.c_uint64),
    ]
    lib.lexcount_v2_estimate_sampled.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_size_t,
        c.c_char_p,
    ]
    lib.lexcount_v2_check_context_sampled.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_size_t,
        c.c_uint64,
        c.c_uint8,
        c.c_char_p,
    ]
    lib.lexcount_v2_fits.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_size_t,
        c.c_uint64,
        c.POINTER(c.c_uint8),
    ]
    lib.lexcount_v2_truncate_byte_len.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_size_t,
        c.c_uint64,
        c.POINTER(c.c_size_t),
    ]
    lib.lexcount_v2_text_tokens_with_special.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_size_t,
        c.c_uint8,
        c.POINTER(c.c_uint64),
    ]
    lib.lexcount_v2_token_spans.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_size_t,
        c.POINTER(c.c_void_p),
        c.POINTER(c.c_size_t),
    ]
    lib.lexcount_v2_chunks_ends.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_size_t,
        c.c_uint64,
        c.POINTER(c.c_void_p),
        c.POINTER(c.c_size_t),
    ]
    lib.lexcount_v2_chunk_with_meta.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_size_t,
        c.c_uint64,
        c.c_uint64,
        c.c_uint8,
        c.POINTER(c.c_void_p),
        c.POINTER(c.c_size_t),
    ]
    lib.lexcount_v2_free_u64_array.argtypes = [c.c_void_p]
    lib.lexcount_v2_free_u64_array.restype = None
    lib.lexcount_v2_media.argtypes = [c.c_void_p, c.c_char_p, c.c_size_t, c.c_char_p]
    lib.lexcount_v2_media.restype = c.c_void_p
    lib.lexcount_v2_pool_new.argtypes = [c.c_char_p, c.POINTER(c.c_void_p)]
    lib.lexcount_v2_pool_open.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_uint8,
        c.POINTER(c.c_void_p),
    ]
    lib.lexcount_v2_pool_len.argtypes = [c.c_void_p, c.POINTER(c.c_size_t)]
    lib.lexcount_v2_pool_preload.argtypes = [c.c_void_p, c.c_char_p, c.c_uint8]
    lib.lexcount_v2_pool_evict.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.POINTER(c.c_uint8),
    ]
    lib.lexcount_v2_pool_clear.argtypes = [c.c_void_p]
    lib.lexcount_v2_pool_compare.argtypes = [c.c_void_p, c.c_char_p]
    lib.lexcount_v2_pool_compare_text.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_size_t,
        c.c_char_p,
    ]
    lib.lexcount_v2_compare.argtypes = [c.c_char_p]
    lib.lexcount_v2_compare_text.argtypes = [c.c_char_p, c.c_size_t, c.c_char_p]
    lib.lexcount_v2_pool_new.restype = lib.lexcount_v2_pool_open.restype = c.c_void_p
    lib.lexcount_v2_pool_len.restype = lib.lexcount_v2_pool_preload.restype = c.c_void_p
    lib.lexcount_v2_pool_evict.restype = lib.lexcount_v2_pool_clear.restype = c.c_void_p
    lib.lexcount_v2_pool_compare.restype = lib.lexcount_v2_compare.restype = c.c_void_p
    lib.lexcount_v2_pool_compare_text.restype = lib.lexcount_v2_compare_text.restype = c.c_void_p
    lib.lexcount_v2_pool_close.argtypes = [c.c_void_p]
    lib.lexcount_v2_pool_close.restype = None
    lib.lexcount_v2_stream_new.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)]
    lib.lexcount_v2_stream_push.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_size_t,
        c.POINTER(c.c_uint64),
    ]
    lib.lexcount_v2_stream_push_bytes.argtypes = [
        c.c_void_p,
        c.c_char_p,
        c.c_size_t,
        c.POINTER(c.c_uint64),
    ]
    lib.lexcount_v2_stream_feed.argtypes = [c.c_void_p, c.c_char_p, c.c_size_t]
    lib.lexcount_v2_stream_feed_bytes.argtypes = [c.c_void_p, c.c_char_p, c.c_size_t]
    lib.lexcount_v2_stream_reset.argtypes = [c.c_void_p]
    lib.lexcount_v2_stream_tokens.argtypes = [c.c_void_p, c.POINTER(c.c_uint64)]
    lib.lexcount_v2_stream_counters.argtypes = [
        c.c_void_p,
        c.POINTER(c.c_uint64),
        c.POINTER(c.c_uint64),
    ]
    lib.lexcount_v2_stream_stats.argtypes = [c.c_void_p]
    lib.lexcount_v2_stream_cost.argtypes = [c.c_void_p, c.c_char_p]
    lib.lexcount_v2_stream_cost_with_input.argtypes = [
        c.c_void_p,
        c.c_uint64,
        c.c_char_p,
    ]
    lib.lexcount_v2_stream_finish.argtypes = [c.c_void_p]
    lib.lexcount_v2_stream_close.argtypes = [c.c_void_p]
    lib.lexcount_v2_stream_close.restype = None
    lib.lexcount_v2_models.argtypes = []
    lib.lexcount_v2_model_info.argtypes = [c.c_char_p]
    lib.lexcount_v2_artifacts.argtypes = []
    for f in (
        lib.lexcount_v2_text_tokens,
        lib.lexcount_v2_text_batch,
        lib.lexcount_v2_estimate_sampled,
        lib.lexcount_v2_check_context_sampled,
        lib.lexcount_v2_fits,
        lib.lexcount_v2_truncate_byte_len,
        lib.lexcount_v2_text_tokens_with_special,
        lib.lexcount_v2_token_spans,
        lib.lexcount_v2_chunks_ends,
        lib.lexcount_v2_chunk_with_meta,
        lib.lexcount_v2_stream_new,
        lib.lexcount_v2_stream_push,
        lib.lexcount_v2_stream_push_bytes,
        lib.lexcount_v2_stream_feed,
        lib.lexcount_v2_stream_feed_bytes,
        lib.lexcount_v2_stream_reset,
        lib.lexcount_v2_stream_tokens,
        lib.lexcount_v2_stream_counters,
        lib.lexcount_v2_stream_stats,
        lib.lexcount_v2_stream_cost,
        lib.lexcount_v2_stream_cost_with_input,
        lib.lexcount_v2_stream_finish,
        lib.lexcount_v2_models,
        lib.lexcount_v2_model_info,
        lib.lexcount_v2_artifacts,
    ):
        f.restype = c.c_void_p
    return lib


def _library(library=None):
    path = library or os.environ.get("LEXCOUNT_LIBRARY")
    if not path:
        filename = {"win32": "lexcount.dll", "darwin": "liblexcount.dylib"}.get(
            sys.platform, "liblexcount.so"
        )
        path = _Path(__file__).parent / filename
        if not path.is_file():
            raise ValueError("Set LEXCOUNT_LIBRARY or install a native Lexcount wheel")
    return _load(os.fspath(path))


def _read(lib, pointer):
    if not pointer:
        raise RuntimeError("lexcount returned NULL")
    try:
        result = json.loads(c.string_at(pointer))
    finally:
        lib.lexcount_v2_free(pointer)
    if isinstance(result, dict) and "error" in result:
        raise ValueError(result["error"])
    return result


def models(*, library=None):
    lib = _library(library)
    return _read(lib, lib.lexcount_v2_models())


def model_info(model, *, library=None):
    name = _c_string(model, "model")
    lib = _library(library)
    return _read(lib, lib.lexcount_v2_model_info(name))


def artifacts(*, library=None):
    lib = _library(library)
    return _read(lib, lib.lexcount_v2_artifacts())


def _u64_arg(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < 0
        or value >= (1 << 64)
    ):
        raise ValueError(f"{name} must be an integer in 0..=2^64-1")
    return value


def _utf8_bytes(text):
    if not isinstance(text, str):
        raise TypeError("text must be str")
    return str.encode(text, "utf-8")


def _c_string(value, name):
    data = _utf8_bytes(value)
    if b"\0" in data:
        raise ValueError(f"{name} must be NUL-free")
    return data


_SPECIAL_MODES = {"default": 0, "ordinary_only": 1, "allow_all": 2}
_CHUNK_BOUNDARIES = {"token": 0, "line": 1, "paragraph": 2, "sentence": 3}


def _json_bytes(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8")


def _list_arg(values, name):
    if isinstance(values, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an iterable (not str or bytes)")
    return list(values)


def _model_list(models):
    return _list_arg(models, "models")


def _build_compare_payload(
    models,
    *,
    text=None,
    request=None,
    cache=None,
    exact_text=False,
    output_tokens=0,
    cache_read_tokens=0,
    batch_pricing=False,
    prices=None,
    only_fitting=False,
    sort_by_cost=False,
):
    payload = {
        "models": _model_list(models),
        "exact_text": bool(exact_text),
        "output_tokens": output_tokens,
        "cache_read_tokens": cache_read_tokens,
        "batch_pricing": bool(batch_pricing),
        "only_fitting": bool(only_fitting),
        "sort_by_cost": bool(sort_by_cost),
    }
    if text is not None:
        payload["text"] = text
    if request is not None:
        payload["request"] = request
    if cache is not None:
        payload["cache"] = os.fspath(cache)
    if prices is not None:
        payload["prices"] = prices
    return _json_bytes(payload)


def compare_text(
    models,
    text,
    *,
    cache=None,
    exact_text=False,
    output_tokens=0,
    cache_read_tokens=0,
    batch_pricing=False,
    prices=None,
    only_fitting=False,
    sort_by_cost=False,
    library=None,
):
    lib = _library(library)
    data = _utf8_bytes(text)
    payload = _build_compare_payload(
        models,
        cache=cache,
        exact_text=exact_text,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        batch_pricing=batch_pricing,
        prices=prices,
        only_fitting=only_fitting,
        sort_by_cost=sort_by_cost,
    )
    return _read(lib, lib.lexcount_v2_compare_text(data, len(data), payload))


def compare_request(
    models,
    request,
    *,
    cache=None,
    exact_text=False,
    output_tokens=0,
    cache_read_tokens=0,
    batch_pricing=False,
    prices=None,
    only_fitting=False,
    sort_by_cost=False,
    library=None,
):
    lib = _library(library)
    payload = _build_compare_payload(
        models,
        request=request,
        cache=cache,
        exact_text=exact_text,
        output_tokens=output_tokens,
        cache_read_tokens=cache_read_tokens,
        batch_pricing=batch_pricing,
        prices=prices,
        only_fitting=only_fitting,
        sort_by_cost=sort_by_cost,
    )
    return _read(lib, lib.lexcount_v2_compare(payload))


class _Handle:
    _closed_error = "closed counter"

    def _initialize(self, lib):
        self._lib = lib
        self._condition = Condition()
        self._active = 0
        self._closing = False
        self._handle = c.c_void_p()

    @contextmanager
    def _use(self):
        # Convert user arguments before entering. A conversion hook can call
        # close(), which would otherwise wait for its own active call.
        with self._condition:
            if self._closing:
                raise ValueError(self._closed_error)
            self._active += 1
        try:
            yield self._handle
        finally:
            with self._condition:
                self._active -= 1
                if self._active == 0 and self._closing:
                    self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closing = True
            self._condition.wait_for(lambda: self._active == 0)
            cleanup = getattr(self, "_cleanup", None)
            self._handle = c.c_void_p()
            if cleanup is not None:
                cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class CounterPool(_Handle):
    """Share verified engines while the pool is open. Returned counters own their handles."""

    _closed_error = "closed pool"

    def __init__(self, cache, *, library=None):
        self._initialize(_library(library))
        path = os.fsencode(cache)
        if b"\0" in path:
            raise ValueError("cache must be NUL-free")
        error = self._lib.lexcount_v2_pool_new(path, c.byref(self._handle))
        if error:
            _read(self._lib, error)
        if not self._handle.value:
            raise RuntimeError("lexcount returned NULL pool handle")
        self._cleanup = weakref.finalize(
            self, self._lib.lexcount_v2_pool_close, c.c_void_p(self._handle.value)
        )
        self._cleanup.atexit = False

    def open(self, model, *, exact_text=False):
        name = _c_string(model, "model")
        strict = bool(exact_text)
        result = Counter.__new__(Counter)
        result._initialize(self._lib)
        with self._use() as handle:
            error = self._lib.lexcount_v2_pool_open(
                handle, name, strict, c.byref(result._handle)
            )
        result._finish_open(error)
        return result

    def compare_text(
        self,
        models,
        text,
        *,
        exact_text=False,
        output_tokens=0,
        cache_read_tokens=0,
        batch_pricing=False,
        prices=None,
        only_fitting=False,
        sort_by_cost=False,
    ):
        data = _utf8_bytes(text)
        payload = _build_compare_payload(
            models,
            exact_text=exact_text,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            batch_pricing=batch_pricing,
            prices=prices,
            only_fitting=only_fitting,
            sort_by_cost=sort_by_cost,
        )
        with self._use() as handle:
            return _read(
                self._lib,
                self._lib.lexcount_v2_pool_compare_text(
                    handle, data, len(data), payload
                ),
            )

    def compare_request(
        self,
        models,
        request,
        *,
        exact_text=False,
        output_tokens=0,
        cache_read_tokens=0,
        batch_pricing=False,
        prices=None,
        only_fitting=False,
        sort_by_cost=False,
    ):
        payload = _build_compare_payload(
            models,
            request=request,
            exact_text=exact_text,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            batch_pricing=batch_pricing,
            prices=prices,
            only_fitting=only_fitting,
            sort_by_cost=sort_by_cost,
        )
        with self._use() as handle:
            return _read(self._lib, self._lib.lexcount_v2_pool_compare(handle, payload))

    def len(self):
        out = c.c_size_t()
        with self._use() as handle:
            error = self._lib.lexcount_v2_pool_len(handle, c.byref(out))
            if error:
                _read(self._lib, error)
        return out.value

    def __len__(self):
        return self.len()

    def preload(self, models, *, exact_text=False):
        payload = _json_bytes(_model_list(models))
        strict = bool(exact_text)
        with self._use() as handle:
            error = self._lib.lexcount_v2_pool_preload(handle, payload, strict)
            if error:
                _read(self._lib, error)

    def evict(self, model):
        name = _c_string(model, "model")
        evicted = c.c_uint8()
        with self._use() as handle:
            error = self._lib.lexcount_v2_pool_evict(handle, name, c.byref(evicted))
            if error:
                _read(self._lib, error)
        return bool(evicted.value)

    def clear(self):
        with self._use() as handle:
            error = self._lib.lexcount_v2_pool_clear(handle)
            if error:
                _read(self._lib, error)


class StreamCounter(_Handle):
    """Incremental streaming output token & cost counter.

    Amortized O(N) on normal prose with whitespace/newline flush seams;
    unbroken seam-free runs re-count the active tail (quadratic worst case).
    """

    _closed_error = "closed stream"

    def __init__(self, *args, **kwargs):
        raise TypeError("use Counter.stream() to create a StreamCounter")

    def push(self, delta):
        data = _utf8_bytes(delta)
        tokens = c.c_uint64()
        with self._use() as handle:
            error = self._lib.lexcount_v2_stream_push(
                handle, data, len(data), c.byref(tokens)
            )
            if error:
                _read(self._lib, error)
        return tokens.value

    def push_bytes(self, chunk):
        if type(chunk) is not bytes:
            chunk = memoryview(chunk).tobytes()
        tokens = c.c_uint64()
        with self._use() as handle:
            error = self._lib.lexcount_v2_stream_push_bytes(
                handle, chunk, len(chunk), c.byref(tokens)
            )
            if error:
                _read(self._lib, error)
        return tokens.value

    def feed(self, delta):
        data = _utf8_bytes(delta)
        with self._use() as handle:
            error = self._lib.lexcount_v2_stream_feed(handle, data, len(data))
            if error:
                _read(self._lib, error)

    def feed_bytes(self, chunk):
        if type(chunk) is not bytes:
            chunk = memoryview(chunk).tobytes()
        with self._use() as handle:
            error = self._lib.lexcount_v2_stream_feed_bytes(handle, chunk, len(chunk))
            if error:
                _read(self._lib, error)

    def reset(self):
        with self._use() as handle:
            error = self._lib.lexcount_v2_stream_reset(handle)
            if error:
                _read(self._lib, error)

    def tokens(self):
        tokens = c.c_uint64()
        with self._use() as handle:
            error = self._lib.lexcount_v2_stream_tokens(handle, c.byref(tokens))
            if error:
                _read(self._lib, error)
        return tokens.value

    def counters(self):
        """O(1) non-flushing read of `(total_bytes, chunk_count)`."""
        total_bytes = c.c_uint64()
        chunk_count = c.c_uint64()
        with self._use() as handle:
            error = self._lib.lexcount_v2_stream_counters(
                handle, c.byref(total_bytes), c.byref(chunk_count)
            )
            if error:
                _read(self._lib, error)
        return {"total_bytes": total_bytes.value, "chunk_count": chunk_count.value}

    def stats(self):
        with self._use() as handle:
            return _read(self._lib, self._lib.lexcount_v2_stream_stats(handle))

    def cost(self, *, prices=None):
        prices_bytes = _json_bytes(prices) if prices is not None else None
        with self._use() as handle:
            return _read(
                self._lib, self._lib.lexcount_v2_stream_cost(handle, prices_bytes)
            )

    def cost_with_input(self, input_tokens, *, prices=None):
        if (
            isinstance(input_tokens, bool)
            or not isinstance(input_tokens, int)
            or input_tokens < 0
            or input_tokens > 0xFFFFFFFFFFFFFFFF
        ):
            raise ValueError("input_tokens must be an integer in 0..=2^64-1")
        prices_bytes = _json_bytes(prices) if prices is not None else None
        with self._use() as handle:
            return _read(
                self._lib,
                self._lib.lexcount_v2_stream_cost_with_input(
                    handle, input_tokens, prices_bytes
                ),
            )

    def finish(self):
        with self._use() as handle:
            return _read(self._lib, self._lib.lexcount_v2_stream_finish(handle))


class Counter(_Handle):
    """Reusable native counter. Multiple threads can count on one live handle."""

    def __init__(self, model, *, cache=None, exact_text=False, library=None):
        self._initialize(_library(library))
        cache_bytes = os.fsencode(cache) if cache is not None else None
        if cache_bytes is not None and b"\0" in cache_bytes:
            raise ValueError("cache must be NUL-free")
        error = self._lib.lexcount_v2_open(
            _c_string(model, "model"),
            cache_bytes,
            bool(exact_text),
            c.byref(self._handle),
        )
        self._finish_open(error)

    @classmethod
    def from_artifact_bytes(cls, model, data, *, exact_text=False, library=None):
        """Open a catalog model using in-memory artifact bytes verified against its pinned SHA-256."""
        if type(data) is not bytes:
            data = memoryview(data).tobytes()
        result = cls.__new__(cls)
        result._initialize(_library(library))
        error = result._lib.lexcount_v2_open_artifact(
            _c_string(model, "model"),
            data,
            len(data),
            bool(exact_text),
            c.byref(result._handle),
        )
        result._finish_open(error)
        return result

    @classmethod
    def from_tokenizer_bytes(cls, name, format, data, *, pattern=None, library=None):
        """Load a custom local tokenizer from raw bytes."""
        if type(data) is not bytes:
            data = memoryview(data).tobytes()
        result = cls.__new__(cls)
        result._initialize(_library(library))
        error = result._lib.lexcount_v2_open_tokenizer_bytes(
            _c_string(name, "name"),
            _c_string(format, "format"),
            _c_string(pattern, "pattern") if pattern is not None else None,
            data,
            len(data),
            c.byref(result._handle),
        )
        result._finish_open(error)
        return result

    @classmethod
    def from_tokenizer_file(cls, name, format, path, *, pattern=None, library=None):
        """Load a custom local tokenizer from a filesystem path."""
        raw_path = os.fsencode(path)
        if b"\0" in raw_path:
            raise ValueError("path must be NUL-free")
        result = cls.__new__(cls)
        result._initialize(_library(library))
        error = result._lib.lexcount_v2_open_tokenizer_file(
            _c_string(name, "name"),
            _c_string(format, "format"),
            _c_string(pattern, "pattern") if pattern is not None else None,
            raw_path,
            c.byref(result._handle),
        )
        result._finish_open(error)
        return result

    def stream(self):
        """Create an incremental O(N) streaming output token counter."""
        result = StreamCounter.__new__(StreamCounter)
        result._initialize(self._lib)
        with self._use() as handle:
            error = self._lib.lexcount_v2_stream_new(handle, c.byref(result._handle))
        if error:
            _read(self._lib, error)
        if not result._handle.value:
            raise RuntimeError("lexcount returned NULL stream handle")
        result._cleanup = weakref.finalize(
            result, self._lib.lexcount_v2_stream_close, c.c_void_p(result._handle.value)
        )
        result._cleanup.atexit = False
        return result

    def _finish_open(self, error):
        lib = self._lib
        if error:
            _read(lib, error)
        if not self._handle.value:
            raise RuntimeError("lexcount returned NULL counter handle")
        self._cleanup = weakref.finalize(
            self, lib.lexcount_v2_close, c.c_void_p(self._handle.value)
        )
        self._cleanup.atexit = False

        profile = _read(lib, lib.lexcount_v2_counter_info(self._handle))
        self._method, self._quality = profile["method"], profile["quality"]
        self._unit = profile.get("unit", "tokens")

    def count(self, request):
        data = _json_bytes(request)
        with self._use() as handle:
            return _read(self._lib, self._lib.lexcount_v2_count(handle, data))

    def text(self, text, calibration=None):
        if calibration is not None:
            return self.count({"op": "text", "text": text, "calibration": calibration})
        data = _utf8_bytes(text)
        tokens = c.c_uint64()
        with self._use() as handle:
            error = self._lib.lexcount_v2_text_tokens(
                handle, data, len(data), c.byref(tokens)
            )
            if error:
                _read(self._lib, error)
        return {
            "tokens": tokens.value,
            "quality": self._quality,
            "unit": self._unit,
            "method": self._method,
        }

    def text_batch(self, texts):
        """Return raw token counts in input order using one native call."""
        if isinstance(texts, (str, bytes, bytearray)):
            raise TypeError("expected an iterable of strings")
        buf = bytearray()
        # Accumulate native-size offsets in one pass, even for unsized iterators.
        offsets = None
        for text in texts:
            if offsets is None:
                offsets = _array("Q" if c.sizeof(c.c_size_t) == 8 else "I")
            buf.extend(_utf8_bytes(text))
            offsets.append(len(buf))
        if offsets is None:
            with self._use():
                return []
        n = len(offsets)
        ends = (c.c_size_t * n).from_buffer(offsets)
        counts = (c.c_uint64 * n)()
        buf_ptr = (c.c_char * len(buf)).from_buffer(buf) if buf else None
        with self._use() as handle:
            error = self._lib.lexcount_v2_text_batch(
                handle, buf_ptr, len(buf), ends, n, counts
            )
            if error:
                _read(self._lib, error)
        return counts[:]  # ctypes can unpack the whole slice in C.

    def text_with_special(self, text, special="default"):
        if not isinstance(special, str) or special not in _SPECIAL_MODES:
            raise ValueError(f"invalid special mode: {special!r}")
        mode = _SPECIAL_MODES[special]
        data = _utf8_bytes(text)
        tokens = c.c_uint64()
        with self._use() as handle:
            error = self._lib.lexcount_v2_text_tokens_with_special(
                handle, data, len(data), mode, c.byref(tokens)
            )
            if error:
                _read(self._lib, error)
        method = (
            self._method
            if mode == 0
            else (f"ordinary:{self._method}" if mode == 1 else f"allow_special:{self._method}")
        )
        return {
            "tokens": tokens.value,
            "quality": self._quality,
            "unit": self._unit,
            "method": method,
        }

    def estimate_sampled(
        self,
        text,
        *,
        max_relative_error=0.01,
        window_bytes=1024,
        min_strata=32,
        max_strata=1024,
        max_sample_fraction=0.25,
    ):
        data = _utf8_bytes(text)
        opts = _json_bytes(
            {
                "max_relative_error": max_relative_error,
                "window_bytes": window_bytes,
                "min_strata": min_strata,
                "max_strata": max_strata,
                "max_sample_fraction": max_sample_fraction,
            }
        )
        with self._use() as handle:
            return _read(
                self._lib,
                self._lib.lexcount_v2_estimate_sampled(handle, data, len(data), opts),
            )

    def estimate_file_sampled(
        self,
        path,
        *,
        max_relative_error=0.01,
        window_bytes=1024,
        min_strata=32,
        max_strata=1024,
        max_sample_fraction=0.25,
    ):
        return self.count(
            {
                "op": "estimate_file_sampled",
                "path": os.fspath(path),
                "options": {
                    "max_relative_error": max_relative_error,
                    "window_bytes": window_bytes,
                    "min_strata": min_strata,
                    "max_strata": max_strata,
                    "max_sample_fraction": max_sample_fraction,
                },
            }
        )

    def check_context_sampled(
        self,
        text,
        reserved_output=0,
        *,
        limits=None,
        provisional=False,
        max_relative_error=0.01,
        window_bytes=1024,
        min_strata=32,
        max_strata=1024,
        max_sample_fraction=0.25,
    ):
        reserved_output = _u64_arg(reserved_output, "reserved_output")
        provisional = bool(provisional)
        data = _utf8_bytes(text)
        opts = _json_bytes(
            {
                "limits": limits,
                "options": {
                    "max_relative_error": max_relative_error,
                    "window_bytes": window_bytes,
                    "min_strata": min_strata,
                    "max_strata": max_strata,
                    "max_sample_fraction": max_sample_fraction,
                },
            }
        )
        with self._use() as handle:
            return _read(
                self._lib,
                self._lib.lexcount_v2_check_context_sampled(
                    handle, data, len(data), reserved_output, provisional, opts
                ),
            )

    def fits(self, text, budget):
        budget = _u64_arg(budget, "budget")
        data = _utf8_bytes(text)
        out = c.c_uint8()
        with self._use() as handle:
            error = self._lib.lexcount_v2_fits(
                handle, data, len(data), budget, c.byref(out)
            )
            if error:
                _read(self._lib, error)
        return bool(out.value)

    def truncate(self, text, budget):
        budget = _u64_arg(budget, "budget")
        data = _utf8_bytes(text)
        out_len = c.c_size_t()
        with self._use() as handle:
            error = self._lib.lexcount_v2_truncate_byte_len(
                handle, data, len(data), budget, c.byref(out_len)
            )
            if error:
                _read(self._lib, error)
        n = out_len.value
        if n == len(data):
            return text
        if n == 0:
            return ""
        return data[:n].decode("utf-8")

    def chunks(self, text, budget):
        budget = _u64_arg(budget, "budget")
        data = _utf8_bytes(text)
        ends_ptr = c.c_void_p()
        count = c.c_size_t()
        with self._use() as handle:
            error = self._lib.lexcount_v2_chunks_ends(
                handle, data, len(data), budget, c.byref(ends_ptr), c.byref(count)
            )
            try:
                if error:
                    _read(self._lib, error)
                n = count.value
                if n == 0:
                    return []
                ends = struct.unpack(
                    f"={n}Q", (c.c_ubyte * (n * 8)).from_address(ends_ptr.value)
                )
            finally:
                if ends_ptr.value:
                    self._lib.lexcount_v2_free_u64_array(ends_ptr)
        if len(ends) == 1 and ends[0] == len(data):
            return [text]
        out = []
        prev = 0
        for end in ends:
            out.append(data[prev:end].decode("utf-8"))
            prev = end
        return out

    def chunk_with(self, text, *, max_tokens, overlap_tokens=0, boundary="token"):
        max_tokens = _u64_arg(max_tokens, "max_tokens")
        overlap_tokens = _u64_arg(overlap_tokens, "overlap_tokens")
        if not isinstance(boundary, str) or boundary not in _CHUNK_BOUNDARIES:
            raise ValueError(f"invalid boundary: {boundary!r}")
        b_code = _CHUNK_BOUNDARIES[boundary]
        data = _utf8_bytes(text)
        triples_ptr = c.c_void_p()
        count = c.c_size_t()
        with self._use() as handle:
            error = self._lib.lexcount_v2_chunk_with_meta(
                handle,
                data,
                len(data),
                max_tokens,
                overlap_tokens,
                b_code,
                c.byref(triples_ptr),
                c.byref(count),
            )
            try:
                if error:
                    _read(self._lib, error)
                n = count.value
                if n == 0:
                    return []
                triples = list(
                    struct.iter_unpack(
                        "=QQQ", (c.c_ubyte * (n * 24)).from_address(triples_ptr.value)
                    )
                )
            finally:
                if triples_ptr.value:
                    self._lib.lexcount_v2_free_u64_array(triples_ptr)
        data_len = len(data)
        return [
            {
                "text": text if (s == 0 and e == data_len) else data[s:e].decode("utf-8"),
                "start_byte": s,
                "end_byte": e,
                "tokens": t,
            }
            for s, e, t in triples
        ]

    def anthropic_messages(self, request):
        return self.count({"op": "anthropic_messages", "request": request})

    def anthropic_messages_detailed(self, request):
        return self.count({"op": "anthropic_messages_detailed", "request": request})

    def gemini_request(self, request, *, cached_tokens=None):
        payload = {"op": "gemini_request", "request": request}
        if cached_tokens is not None:
            payload["cached_tokens"] = cached_tokens
        return self.count(payload)

    def gemini_request_detailed(self, request, *, cached_tokens=None):
        payload = {"op": "gemini_request_detailed", "request": request}
        if cached_tokens is not None:
            payload["cached_tokens"] = cached_tokens
        return self.count(payload)

    def chat(self, request):
        return self.count({"op": "chat", "request": request})

    def chat_detailed(self, request):
        return self.count({"op": "chat_detailed", "request": request})

    def openai_responses(self, request, *, prior_tokens=None):
        payload = {"op": "openai_responses", "request": request}
        if prior_tokens is not None:
            payload["prior_tokens"] = prior_tokens
        return self.count(payload)

    def count_request(self, request):
        return self.count({"op": "count_request", "request": request})

    def profile_request(self, request, *, prices=None):
        return self.count(
            {"op": "profile_request", "request": request, "prices": prices}
        )

    def count_requests_batch(self, requests):
        return self.count(
            {"op": "count_requests_batch", "requests": _list_arg(requests, "requests")}
        )

    def token_spans(self, text):
        data = _utf8_bytes(text)
        pairs_ptr = c.c_void_p()
        count = c.c_size_t()
        with self._use() as handle:
            error = self._lib.lexcount_v2_token_spans(
                handle, data, len(data), c.byref(pairs_ptr), c.byref(count)
            )
            try:
                if error:
                    _read(self._lib, error)
                n = count.value
                if n == 0:
                    return []
                return list(
                    struct.iter_unpack(
                        "=QQ", (c.c_ubyte * (n * 16)).from_address(pairs_ptr.value)
                    )
                )
            finally:
                if pairs_ptr.value:
                    self._lib.lexcount_v2_free_u64_array(pairs_ptr)

    def trim_request(
        self,
        request,
        *,
        max_tokens,
        reserved_output=0,
        strategy="drop_oldest",
        preserve_tool_pairs=True,
        truncate_last=False,
    ):
        return self.count(
            {
                "op": "trim_request",
                "request": request,
                "options": {
                    "max_tokens": max_tokens,
                    "reserved_output": reserved_output,
                    "strategy": strategy,
                    "preserve_tool_pairs": preserve_tool_pairs,
                    "truncate_last": truncate_last,
                },
            }
        )

    def trim_requests_batch(
        self,
        requests,
        *,
        max_tokens,
        reserved_output=0,
        strategy="drop_oldest",
        preserve_tool_pairs=True,
        truncate_last=False,
    ):
        return self.count(
            {
                "op": "trim_requests_batch",
                "requests": _list_arg(requests, "requests"),
                "options": {
                    "max_tokens": max_tokens,
                    "reserved_output": reserved_output,
                    "strategy": strategy,
                    "preserve_tool_pairs": preserve_tool_pairs,
                    "truncate_last": truncate_last,
                },
            }
        )

    def check_context(self, input_tokens, reserved_output=0, *, limits=None):
        return self.count(
            {
                "op": "check_context",
                "input_tokens": input_tokens,
                "reserved_output": reserved_output,
                "limits": limits,
            }
        )

    def currency_cost(self, usage, pricing):
        """Price usage with a local tariff or an explicit USD exchange ratio."""
        return self.count({"op": "currency_cost", "usage": usage, "pricing": pricing})

    def cost(self, usage, *, prices=None):
        return self.count({"op": "cost", "usage": usage, "prices": prices})

    def plan_batch(
        self, tokens, *, max_tokens, max_items, overhead_tokens=0, order="input"
    ):
        return self.count(
            {
                "op": "plan_batch",
                "tokens": _list_arg(tokens, "tokens"),
                "planner": {
                    "max_tokens": max_tokens,
                    "max_items": max_items,
                    "overhead_tokens": overhead_tokens,
                },
                "order": order,
            }
        )

    def plan_batch_with_costs(
        self,
        tokens,
        costs_trillionths,
        max_cost_trillionths,
        *,
        max_tokens,
        max_items,
        overhead_tokens=0,
        order="input",
    ):
        return self.count(
            {
                "op": "plan_batch_with_costs",
                "tokens": _list_arg(tokens, "tokens"),
                "costs_trillionths": [
                    str(c) for c in _list_arg(costs_trillionths, "costs_trillionths")
                ],
                "max_cost_trillionths": str(max_cost_trillionths),
                "planner": {
                    "max_tokens": max_tokens,
                    "max_items": max_items,
                    "overhead_tokens": overhead_tokens,
                },
                "order": order,
            }
        )

    def _media(self, data, options):
        if type(data) is not bytes:
            data = memoryview(data).tobytes()
        request = _json_bytes(options)
        with self._use() as handle:
            return _read(
                self._lib, self._lib.lexcount_v2_media(handle, data, len(data), request)
            )

    def image_bytes(self, data, detail="auto"):
        return self._media(data, {"op": "image", "detail": detail})

    def audio_bytes(self, data, direction, *, allow_resample=False):
        return self._media(
            data,
            {"op": "audio", "direction": direction, "allow_resample": allow_resample},
        )

    def audio_file(self, path, direction, *, allow_resample=False):
        return self.count(
            {
                "op": "audio_file",
                "path": os.fspath(path),
                "direction": direction,
                "allow_resample": allow_resample,
            }
        )

    def video(self, duration_ms, *, fps=None, width=None, height=None, detail="auto"):
        req = {"op": "video", "duration_ms": duration_ms, "detail": detail}
        if fps is not None:
            req["fps"] = fps
        if width is not None:
            req["width"] = width
        if height is not None:
            req["height"] = height
        return self.count(req)

    def wav_bytes(self, data, direction):
        return self._media(data, {"op": "wav", "direction": direction})

    def pdf_bytes(self, data):
        return self._media(data, {"op": "pdf"})

    def image_file(self, path, detail="auto"):
        return self.count(
            {"op": "image_file", "path": os.fspath(path), "detail": detail}
        )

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

    def audio(self, frames, sample_rate, direction, *, allow_resample=False):
        return self.count(
            {
                "op": "audio",
                "frames": frames,
                "sample_rate": sample_rate,
                "direction": direction,
                "allow_resample": allow_resample,
            }
        )

    def wav_file(self, path, direction):
        return self.count(
            {"op": "wav_file", "path": os.fspath(path), "direction": direction}
        )

    def pdf_file(self, path):
        return self.count({"op": "pdf_file", "path": os.fspath(path)})
