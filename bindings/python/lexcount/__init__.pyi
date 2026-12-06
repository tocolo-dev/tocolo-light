import sys
from collections.abc import Iterable, Mapping
from os import PathLike
from typing import Any, Literal, TypeAlias, TypedDict

if sys.version_info >= (3, 11):
    from typing import Self
else:
    from typing_extensions import Self

Path: TypeAlias = str | PathLike[str]
Detail: TypeAlias = Literal["auto", "high", "low", "original"]
Direction: TypeAlias = Literal["input", "output"]
Buffer: TypeAlias = bytes | bytearray | memoryview

class Count(TypedDict):
    tokens: int
    quality: Literal["exact", "estimate", "formula"]
    method: str

class PdfCount(TypedDict):
    tokens: int
    quality: Literal["estimate", "formula"]
    pages: int
    extracted_text: Count | None
    visual_allowance: int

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

class Batch(TypedDict):
    items: list[int]
    tokens: int

class CountBreakdown(TypedDict):
    text: int
    framing: int
    tools: int
    response_format: int
    images: int
    audio: int
    pdf: int
    video: int

class RequestCount(TypedDict):
    total: int
    quality: Literal["exact", "estimate", "formula"]
    method: str
    breakdown: CountBreakdown
    warnings: list[str]

class CostEstimate(TypedDict):
    source: str
    tier: str
    total_usd: str
    total_trillionths_usd: str
    trillionths_usd: dict[str, str]

def models(*, library: Path | None = ...) -> list[dict[str, Any]]: ...
def model_info(model: str, *, library: Path | None = ...) -> dict[str, Any]: ...

class CounterPool:
    def __init__(self, cache: Path, *, library: Path | None = ...) -> None: ...
    def open(self, model: str, *, exact_text: bool = ...) -> Counter: ...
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
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, *args: object) -> None: ...
    def text(self, text: str, calibration: Mapping[str, Any] | None = ...) -> Count: ...
    def text_batch(self, texts: Iterable[str]) -> list[int]: ...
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
    def gemini_request(self, request: Mapping[str, Any]) -> Count: ...
    def gemini_request_detailed(self, request: Mapping[str, Any]) -> RequestCount: ...
    def chat(self, request: Mapping[str, Any]) -> Count: ...
    def chat_detailed(self, request: Mapping[str, Any]) -> RequestCount: ...
    def openai_responses(self, request: Mapping[str, Any]) -> RequestCount: ...
    def count_request(self, request: Mapping[str, Any]) -> RequestCount: ...
    def check_context(
        self,
        input_tokens: int,
        reserved_output: int = ...,
        *,
        limits: Mapping[str, int] | None = ...,
    ) -> ContextCheck: ...
    def cost(
        self, usage: Mapping[str, int], *, prices: Mapping[str, Any] | None = ...
    ) -> CostEstimate: ...
    def plan_batch(
        self,
        tokens: Iterable[int],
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
    def pdf(self, path: Path) -> PdfCount: ...
    def pdf_bytes(self, data: Buffer) -> PdfCount: ...
