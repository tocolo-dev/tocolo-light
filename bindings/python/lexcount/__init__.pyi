import sys
from collections.abc import Iterable, Mapping
from typing import Any, Literal

if sys.version_info >= (3, 11):
    from typing import Never, Self
else:
    from typing_extensions import Never, Self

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

def models(*, library: Path | None = ...) -> list[dict[str, Any]]: ...
def model_info(model: str, *, library: Path | None = ...) -> dict[str, Any]: ...
def artifacts(*, library: Path | None = ...) -> dict[str, dict[str, Any]]: ...
def compare_text(
    models: Iterable[str],
    text: str,
    *,
    cache: Path | None = ...,
    exact_text: bool = ...,
    output_tokens: int = ...,
    cache_read_tokens: int = ...,
    batch_pricing: bool = ...,
    prices: Mapping[str, Any] | None = ...,
    only_fitting: bool = ...,
    sort_by_cost: bool = ...,
    library: Path | None = ...,
) -> list[ModelComparison]: ...
def compare_request(
    models: Iterable[str],
    request: Mapping[str, Any],
    *,
    cache: Path | None = ...,
    exact_text: bool = ...,
    output_tokens: int = ...,
    cache_read_tokens: int = ...,
    batch_pricing: bool = ...,
    prices: Mapping[str, Any] | None = ...,
    only_fitting: bool = ...,
    sort_by_cost: bool = ...,
    library: Path | None = ...,
) -> list[ModelComparison]: ...

class CounterPool:
    def __init__(self, cache: Path, *, library: Path | None = ...) -> None: ...
    def open(self, model: str, *, exact_text: bool = ...) -> Counter: ...
    def compare_text(
        self,
        models: Iterable[str],
        text: str,
        *,
        exact_text: bool = ...,
        output_tokens: int = ...,
        cache_read_tokens: int = ...,
        batch_pricing: bool = ...,
        prices: Mapping[str, Any] | None = ...,
        only_fitting: bool = ...,
        sort_by_cost: bool = ...,
    ) -> list[ModelComparison]: ...
    def compare_request(
        self,
        models: Iterable[str],
        request: Mapping[str, Any],
        *,
        exact_text: bool = ...,
        output_tokens: int = ...,
        cache_read_tokens: int = ...,
        batch_pricing: bool = ...,
        prices: Mapping[str, Any] | None = ...,
        only_fitting: bool = ...,
        sort_by_cost: bool = ...,
    ) -> list[ModelComparison]: ...
    def len(self) -> int: ...
    def __len__(self) -> int: ...
    def preload(self, models: Iterable[str], *, exact_text: bool = ...) -> None: ...
    def evict(self, model: str) -> bool: ...
    def clear(self) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, *args: object) -> None: ...

class StreamCounter:
    def __init__(self, *args: Never, **kwargs: Never) -> None: ...
    def push(self, delta: str) -> int: ...
    def push_bytes(self, chunk: Buffer) -> int: ...
    def feed(self, delta: str) -> None: ...
    def feed_bytes(self, chunk: Buffer) -> None: ...
    def reset(self) -> None: ...
    def tokens(self) -> int: ...
    def counters(self) -> StreamCounters: ...
    def stats(self) -> StreamStats: ...
    def cost(self, *, prices: Mapping[str, Any] | None = ...) -> CostEstimate: ...
    def cost_with_input(
        self, input_tokens: int, *, prices: Mapping[str, Any] | None = ...
    ) -> CostEstimate: ...
    def finish(self) -> Count: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, *args: object) -> None: ...

class Counter:
    def __init__(
        self,
        model: str,
        *,
        cache: Path | None = ...,
        exact_text: bool = ...,
        library: Path | None = ...,
    ) -> None: ...
    @classmethod
    def from_artifact_bytes(
        cls,
        model: str,
        data: Buffer,
        *,
        exact_text: bool = ...,
        library: Path | None = ...,
    ) -> Self: ...
    @classmethod
    def from_tokenizer_bytes(
        cls,
        name: str,
        format: TokenizerFormat,
        data: Buffer,
        *,
        pattern: str | None = ...,
        library: Path | None = ...,
    ) -> Self: ...
    @classmethod
    def from_tokenizer_file(
        cls,
        name: str,
        format: TokenizerFormat,
        path: Path,
        *,
        pattern: str | None = ...,
        library: Path | None = ...,
    ) -> Self: ...
    def stream(self) -> StreamCounter: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, *args: object) -> None: ...
    @property
    def accelerated(self) -> bool: ...
    def text_tokens(self, text: str) -> int: ...
    def recount(self, text: str) -> Count: ...
    def text(self, text: str, calibration: Mapping[str, Any] | None = ...) -> Count: ...
    def text_with_special(
        self,
        text: str,
        special: Literal["default", "ordinary_only", "allow_all"] = ...,
    ) -> Count: ...
    def estimate_sampled(
        self,
        text: str,
        *,
        max_relative_error: float = ...,
        window_bytes: int = ...,
        min_strata: int = ...,
        max_strata: int = ...,
        max_sample_fraction: float = ...,
    ) -> SampleEstimate: ...
    def estimate_file_sampled(
        self,
        path: Path,
        *,
        max_relative_error: float = ...,
        window_bytes: int = ...,
        min_strata: int = ...,
        max_strata: int = ...,
        max_sample_fraction: float = ...,
    ) -> SampleEstimate: ...
    def check_context_sampled(
        self,
        text: str,
        reserved_output: int = ...,
        *,
        limits: Mapping[str, Any] | None = ...,
        provisional: bool = ...,
        max_relative_error: float = ...,
        window_bytes: int = ...,
        min_strata: int = ...,
        max_strata: int = ...,
        max_sample_fraction: float = ...,
    ) -> ContextSampleCheck: ...
    def text_batch(self, texts: Iterable[str]) -> list[int]: ...
    def fits(self, text: str, budget: int) -> bool: ...
    def truncate(self, text: str, budget: int) -> str: ...
    def chunks(self, text: str, budget: int) -> list[str]: ...
    def chunk_with(
        self,
        text: str,
        *,
        max_tokens: int,
        overlap_tokens: int = ...,
        boundary: ChunkBoundary = ...,
    ) -> list[Chunk]: ...
    def anthropic_messages(self, request: Mapping[str, Any]) -> Count: ...
    def anthropic_messages_detailed(self, request: Mapping[str, Any]) -> RequestCount: ...
    def gemini_request(
        self, request: Mapping[str, Any], *, cached_tokens: int | None = ...
    ) -> Count: ...
    def gemini_request_detailed(
        self, request: Mapping[str, Any], *, cached_tokens: int | None = ...
    ) -> RequestCount: ...
    def chat(self, request: Mapping[str, Any]) -> Count: ...
    def chat_detailed(self, request: Mapping[str, Any]) -> RequestCount: ...
    def openai_responses(
        self, request: Mapping[str, Any], *, prior_tokens: int | None = ...
    ) -> RequestCount: ...
    def count_request(self, request: Mapping[str, Any]) -> RequestCount: ...
    def profile_request(
        self,
        request: Mapping[str, Any],
        *,
        prices: Mapping[str, Any] | None = ...,
    ) -> RequestProfile: ...
    def count_requests_batch(self, requests: Iterable[Mapping[str, Any]]) -> list[RequestCount]: ...
    def token_spans(self, text: str) -> list[tuple[int, int]]: ...
    def trim_request(
        self,
        request: Mapping[str, Any],
        *,
        max_tokens: int,
        reserved_output: int = ...,
        strategy: TrimStrategy = ...,
        preserve_tool_pairs: bool = ...,
        truncate_last: bool = ...,
    ) -> TrimResult: ...
    def trim_requests_batch(
        self,
        requests: Iterable[Mapping[str, Any]],
        *,
        max_tokens: int,
        reserved_output: int = ...,
        strategy: TrimStrategy = ...,
        preserve_tool_pairs: bool = ...,
        truncate_last: bool = ...,
    ) -> list[TrimResult]: ...
    def check_context(
        self,
        input_tokens: int,
        reserved_output: int = ...,
        *,
        limits: Mapping[str, Any] | None = ...,
    ) -> ContextCheck: ...
    def cost(
        self, usage: Usage | Mapping[str, Any], *, prices: Mapping[str, Any] | None = ...
    ) -> CostEstimate: ...
    def currency_cost(
        self, usage: Usage | Mapping[str, Any], pricing: Mapping[str, Any]
    ) -> CurrencyCost: ...
    def plan_batch(
        self,
        tokens: Iterable[int],
        *,
        max_tokens: int,
        max_items: int,
        overhead_tokens: int = ...,
        order: Literal["input", "first_fit_decreasing"] = ...,
    ) -> list[Batch]: ...
    def plan_batch_with_costs(
        self,
        tokens: Iterable[int],
        costs_trillionths: Iterable[int | str],
        max_cost_trillionths: int | str,
        *,
        max_tokens: int,
        max_items: int,
        overhead_tokens: int = ...,
        order: Literal["input", "first_fit_decreasing"] = ...,
    ) -> list[Batch]: ...
    def count(self, request: Mapping[str, Any]) -> Any: ...
    def user_message(
        self, text: str, calibration: Mapping[str, Any] | None = ...
    ) -> Count: ...
    def speech_request(self, text: str, voice: str) -> Count: ...
    def image(self, width: int, height: int, detail: Detail = ...) -> Count: ...
    def image_file(self, path: Path, detail: Detail = ...) -> Count: ...
    def image_bytes(self, data: Buffer, detail: Detail = ...) -> Count: ...
    def audio(
        self,
        frames: int,
        sample_rate: int,
        direction: Direction,
        *,
        allow_resample: bool = ...,
    ) -> Count: ...
    def audio_bytes(
        self, data: Buffer, direction: Direction, *, allow_resample: bool = ...
    ) -> Count: ...
    def audio_file(
        self, path: Path, direction: Direction, *, allow_resample: bool = ...
    ) -> Count: ...
    def video(
        self,
        duration_ms: int,
        *,
        fps: float | None = ...,
        width: int | None = ...,
        height: int | None = ...,
        detail: Detail = ...,
    ) -> Count: ...
    def wav_file(self, path: Path, direction: Direction) -> Count: ...
    def wav_bytes(self, data: Buffer, direction: Direction) -> Count: ...
    def pdf_file(self, path: Path) -> PdfCount: ...
    def pdf_bytes(self, data: Buffer) -> PdfCount: ...
