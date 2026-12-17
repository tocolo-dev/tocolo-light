"""Cross-check peer accuracy on the frozen v2 suites with matching tokenizers."""

import argparse
import functools
import json
import subprocess
import tempfile
from pathlib import Path

from peers import OUT, check, kimi, stage
from peers_compiled import go
from profiles import ROOT
from v2_benchmark import BENCH, FRESH

MATRIX_SHA = "a050614eeb1aa4e820faef980e1b06f1ddcd81e6535e09415e4414bcef97b2f3"


def counts(family):
    file = BENCH / f"parallel-{family}-0.jsonl"
    with file.open() as rows:
        return {Path(r["file"]).stem: r["counts"] for r in map(json.loads, rows)}


def paired(calculated, ref):
    y = ref["regular"]
    ours = [abs(c - t) for c, t in zip(ref["balanced"], y, strict=True)]
    errors = [abs(c - t) for c, t in zip(calculated, y, strict=True)]
    return {
        "wape": round(100 * sum(errors) / sum(y), 4),
        "v2_balanced_wape": round(100 * sum(ours) / sum(y), 4),
        "balanced_closer": sum(a < b for a, b in zip(ours, errors, strict=True)),
        "ties": sum(a == b for a, b in zip(ours, errors, strict=True)),
        "texts": len(y),
    }


def score(directory):
    # Reuse the pinned source and checks from the original comparison.
    stage(directory)
    from tocount import TextEstimator, estimate_text_tokens
    from token_calibrator import TokenEstimator

    matrices = OUT / "matrices.json"
    check(matrices, MATRIX_SHA)
    learned = TokenEstimator(json.loads(matrices.read_bytes()))
    stock = TokenEstimator()
    methods = {
        "tocount_english": functools.partial(
            estimate_text_tokens, estimator=TextEstimator.TIKTOKEN_O200K.LINEAR_ENGLISH
        ),
        "tocount_all": functools.partial(
            estimate_text_tokens, estimator=TextEstimator.TIKTOKEN_O200K.LINEAR_ALL
        ),
        "tocount_universal": estimate_text_tokens,
        "zlogic_builtin": functools.partial(stock.estimate, "gpt-4o"),
        "zlogic_mixed": functools.partial(learned.estimate, "gpt-4o"),
    }
    command, env = go(directory)
    raw = subprocess.check_output(
        command + [matrices] + [BENCH / (k + ".json") for k in FRESH],
        env=env,
        cwd=directory,
    )
    go_rows = list(map(json.loads, raw.splitlines()))
    enc = kimi()
    base, moonshot = counts("o200k"), counts("kimi")
    with (BENCH / "node-o200k-0.jsonl").open() as rows:
        tokenx = {
            Path(r["file"]).stem: r["counts"]["tokenx"] for r in map(json.loads, rows)
        }
    results = {}
    for name, go_result in zip(FRESH, go_rows, strict=True):
        texts = json.loads((BENCH / f"{name}.json").read_bytes())
        if [len(enc.encode_ordinary(s)) for s in texts] != moonshot[name]["regular"]:
            raise ValueError(f"Kimi mismatch in {name}")
        panel = {k: paired(map(fn, texts), base[name]) for k, fn in methods.items()}
        panel["tokenx"] = paired(tokenx[name], base[name])
        results[name] = {
            "o200k": panel,
            "kimi": {
                "tokenestimate": paired(
                    go_result["counts"]["estimate"], moonshot[name]
                ),
                "tokenestimate_sampled": paired(
                    go_result["counts"]["sample"], moonshot[name]
                ),
            },
        }
        print(name, {k: v["wape"] for k, v in panel.items()}, flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=BENCH) as scratch:
        summary = score(Path(scratch))
    report = ROOT / "docs/v2-peers.json"
    if args.check:
        if json.loads(report.read_bytes()) != summary:
            raise ValueError("Peer report changed")
    else:
        report.write_text(json.dumps(summary, indent=2) + "\n")
