"""Executed and type-checked against the installed wheel."""

from typing import Literal, get_args, get_origin

from lexcount import (
    Counter,
    Count,
    CountUnit,
    CurrencyCost,
    Quality,
    SampledContextCheck,
)
from lexcount.types import (
    ChunkBoundary,
    ContextSampleCheck,
    Detail,
    Direction,
    PricingTier,
    TokenizerFormat,
    TrimStrategy,
)

for alias in (
    ChunkBoundary,
    CountUnit,
    Detail,
    Direction,
    PricingTier,
    Quality,
    TokenizerFormat,
    TrimStrategy,
):
    assert get_origin(alias) is Literal and get_args(alias)

assert set(get_args(Quality)) == {"exact", "estimate", "formula"}
assert "tokens" in get_args(CountUnit)
assert SampledContextCheck is ContextSampleCheck
with Counter("gpt-4o") as counter:
    accelerated: bool = counter.accelerated
    changed: Count = counter.recount("hello world")
    answer: Count = counter.text("hello world")
    raw: int = counter.text_tokens("hello world")
    assert raw == answer["tokens"] == 2
    fee: CurrencyCost = counter.currency_cost(
        {"input": 1000},
        {
            "kind": "local",
            "currency": "KRW",
            "prices": {
                "source": "example",
                "models": {"gpt-4o": {"input": 1250000000}},
            },
        },
    )
    assert fee["currency"] == "KRW" and fee["total"] == "1.250000000000"
