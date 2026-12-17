"""Check predictions and route resolution in a private, tokenizer-free Rust build."""

import functools
import json
import subprocess

import preview
from boundary_count import EXACT
from boundary_labels import OUT
from energy import digest
from panel_references import model
from profiles import PROFILES
from v2_benchmark import native

FOLDER = OUT / "audit-native"
PROXIES = tuple(i for i in range(len(PROFILES)) if i not in EXACT)
OPS = ("bytes4", "chars4", "v2fast", "v2balanced", "fast", "balanced", "incremental")


@functools.cache
def binary():
    return native(
        False,
        folder=FOLDER,
        light=preview.core(FOLDER),
        source="audit_bench.rs",
        reference=False,
    )


def table_paths(i, prefix=None):
    if prefix is None:
        if i in EXACT:
            preview.verify(i)
            return tuple(preview.filenames(i).values())
        prefix = "proxy"
    return tuple(
        OUT / f"{prefix}-{k}-{PROFILES[i][0]}.bin" for k in ("corrected", "delta")
    )


def predict(i, texts, *, aliases=(), prefix=None, donor=None):
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    if donor is not None:
        assert donor in EXACT and donor != i and prefix is None
    paths = table_paths(i if donor is None else donor, prefix)
    result = subprocess.run(
        [binary(), *paths, model(i), *aliases],
        input=json.dumps(texts, ensure_ascii=False).encode(),
        stdout=subprocess.PIPE,
        check=True,
    )
    family, rows = json.loads(result.stdout)
    assert family == PROFILES[i][0] and len(rows) == len(texts)
    values = dict(zip(OPS, zip(*rows, strict=True), strict=True))
    assert all(
        (len(s.encode()) + 3) // 4 == b and (len(s) + 3) // 4 == c
        for s, b, c in zip(texts, values["bytes4"], values["chars4"], strict=True)
    )
    return values, [digest(p) for p in paths]


def scores(pred, truth):
    assert len(pred) == len(truth) > 0 and sum(truth) > 0
    miss = [a - b for a, b in zip(pred, truth, strict=True)]
    large = [20 * abs(m) <= y for m, y in zip(miss, truth, strict=True) if y >= 20]
    return {
        "wape": round(100 * sum(map(abs, miss)) / sum(truth), 4),
        "bias": round(100 * sum(miss) / sum(truth), 4),
        "mae": round(sum(map(abs, miss)) / len(pred), 4),
        "worst": max(map(abs, miss)),
        "within_five_pct_20_plus": (
            round(100 * sum(large) / len(large), 4) if large else None
        ),
    }
