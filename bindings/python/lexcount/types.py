"""Public value types shared by the Python interface and its type declarations."""

import sys
from os import PathLike
from typing import Any, Literal, TypeAlias, TypedDict

if sys.version_info >= (3, 11):
    from typing import NotRequired
else:
    from typing_extensions import NotRequired

Path: TypeAlias = str | PathLike[str]
Detail: TypeAlias = Literal["auto", "high", "low", "original"]
Direction: TypeAlias = Literal["input", "output"]
Quality: TypeAlias = Literal["exact", "estimate", "formula"]
CountUnit: TypeAlias = Literal[
    "tokens", "audio_tokens", "encoder_positions", "codec_frames", "placeholders"
]
Buffer: TypeAlias = bytes | bytearray | memoryview


class Count(TypedDict):
    tokens: int
    quality: Quality
    unit: CountUnit
    method: str


class PdfCount(TypedDict):
    tokens: int
    quality: Literal["estimate", "formula"]
    pages: int
    extracted_text: Count | None
    visual_allowance: int
    scanned_warning: NotRequired[bool]


class ContextCheck(TypedDict):
    fits: bool | None
    remaining_context: int | None
    input_overflow: int
    output_overflow: int
    context_overflow: int | None


class Chunk(TypedDict):
    text: str
    start_byte: int
    end_byte: int
    tokens: int


ChunkBoundary: TypeAlias = Literal["token", "line", "paragraph", "sentence"]

TokenizerFormat: TypeAlias = Literal[
    "hf_json", "tokenizer.json", "tiktoken", "tekken", "sentencepiece"
]


class Batch(TypedDict):
    items: list[int]
    tokens: int
    cost_trillionths_usd: NotRequired[str]


class StreamCounters(TypedDict):
    total_bytes: int
    chunk_count: int


class StreamStats(TypedDict):
    tokens: int
    quality: Literal["exact", "estimate", "formula"]
    unit: CountUnit
    method: str
    total_bytes: int
    chunk_count: int


class CountBreakdown(TypedDict):
    text: int
    framing: int
    tools: int
    response_format: int
    images: int
    audio: int
    pdf: int
    video: int


TrimStrategy: TypeAlias = Literal["drop_oldest", "keep_first_and_last"]


class RequestCount(TypedDict):
    total: int
    quality: Quality
    method: str
    breakdown: CountBreakdown
    cached_input_tokens: NotRequired[int]
    warnings: NotRequired[list[str]]


class TrimResult(TypedDict):
    request: dict[str, Any]
    count: RequestCount
    dropped_messages: int
    truncated_last: bool


class Usage(TypedDict, total=False):
    input: int
    output: int
    cache_read: int
    cache_write: int
    input_audio: int
    output_audio: int
    reasoning: int
    batch: bool


PricingTier: TypeAlias = Literal[
    "standard", "batch", "long_context", "batch_long_context"
]


class CostEstimate(TypedDict):
    source: str
    tier: PricingTier
    total_usd: str
    total_trillionths_usd: str
    trillionths_usd: dict[str, str]


class ExchangeRate(TypedDict):
    numerator: int
    denominator: int
    source: str


class CurrencyCost(TypedDict):
    currency: str
    source: str
    tier: PricingTier
    exchange_rate: NotRequired[ExchangeRate]
    trillionths: dict[str, str]
    total_trillionths: str
    total: str


class ModelComparison(TypedDict):
    model: str
    provider: str
    tokens: int
    output_tokens: int
    quality: Quality
    method: str
    fits_context: bool | None
    remaining_context: int | None
    context_window: int | None
    estimated_cost_usd: str | None
    cost_trillionths_usd: str | None


class SampleEstimate(TypedDict):
    tokens: int
    lower_bound_95: int
    upper_bound_95: int
    quality: Quality
    method: str
    relative_error_95: float
    sampled_bytes: int
    total_bytes: int
    strata: int
    exact_fallback: bool


class ContextSampleCheck(TypedDict):
    estimate: SampleEstimate
    context: ContextCheck
    provisional: bool


SampledContextCheck: TypeAlias = ContextSampleCheck


class SectionProfile(TypedDict):
    label: str
    kind: Literal["system", "message", "tool", "response_format", "framing"]
    index: NotRequired[int]
    role: NotRequired[Literal["system", "developer", "user", "assistant", "tool"]]
    tokens: int
    share_pct: float
    breakdown: CountBreakdown
    estimated_usd: NotRequired[str]


class RequestProfile(TypedDict):
    model: str
    total: int
    quality: Quality
    method: str
    breakdown: CountBreakdown
    context: ContextCheck
    estimated_cost: NotRequired[CostEstimate]
    sections: list[SectionProfile]
    top_contributors: list[SectionProfile]
    warnings: NotRequired[list[str]]
