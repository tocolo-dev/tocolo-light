"""Replay public dated usage evidence and score signed errors by workload and source."""

import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from accuracy import diagnostic_summary, metrics
from common import FIXTURES, ROOT, expect, outcome, read, require
from holdout import replay, replay_usage
from tocolo import CounterPool

sys.path.insert(0, str(ROOT / "scripts/eval"))
from score_hosted_probes import diagnostic_texts, measured_counts


def data(cache, refs, fetch=False):
    import tiktoken

    sources = read(FIXTURES / "hosted_probe_sources.json")
    samples = diagnostic_texts(refs / "hosted", sources, fetch)
    enc = tiktoken.get_encoding("o200k_base")
    baseline = [len(enc.encode_ordinary(s)) for s in samples.values()]

    def load(item):
        model, spec = item
        try:
            return model, measured_counts(
                model, spec, refs / "hosted", samples, baseline, fetch
            )
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as exc:
            return model, {"error": str(exc)}

    with ThreadPoolExecutor(max_workers=4) as pool:
        observations = dict(pool.map(load, sources["routes"].items()))
    return sources, samples, observations


def run(cache, refs):
    sources, samples, observations = data(cache, refs)
    old = read(ROOT / "docs/evidence/hosted-probe-results.json")
    expect(old["prompts"], list(samples))
    results = {}
    for model, rows in observations.items():
        if "error" in rows:
            results[model] = {"status": "unavailable", "error": rows["error"]}
            continue

        def compare(model=model, rows=rows):
            # A fresh counter per route bounds memory when different families are interleaved.
            with CounterPool(str(cache)) as pool, pool.open(model) as c:
                vals = dict(
                    zip(samples, c.text_batch(list(samples.values())), strict=True)
                )
                raw = c.text("")
            old_method = old["models"][model]["method"]
            old_vals = dict(
                zip(samples, old["tokens_by_method"][old_method], strict=True)
            )
            require(rows, "empty measurement group")
            pairs = {k: [vals[k], observed] for k, observed in rows.items()}
            stats = diagnostic_summary(pairs, old_vals)
            return {
                "status": "review" if stats["p95_regressions"] else "passed",
                "method": raw["method"],
                "local_quality": raw["quality"],
                "observed": sources["routes"][model],
                "unit": "envelope-adjusted raw input",
                "pairs": pairs,
                "baseline_method": old_method,
                **stats,
            }

        results[model] = outcome(compare)

    def anthropic():
        cases = read(FIXTURES / "anthropic_chat.json")
        ids = set()
        recordings = defaultdict(list)
        with CounterPool(str(cache)) as pool:
            for row in cases:
                require(row["response_id"] not in ids, "duplicate response ID")
                ids.add(row["response_id"])
                # The cases preserve whole requests and dated public source URLs.
                with pool.open(row["request"]["model"]) as c:
                    actual = c.anthropic_messages(row["request"])
                expect(actual, {"quality": "estimate", "tokens": row["tokens"]})
                recordings[row["source"]].append((actual["tokens"], row["tokens"]))
        return {
            "unit": "recorded Messages input tokens",
            "distinct_responses": len(ids),
            "by_source": {k: metrics(v) for k, v in recordings.items()},
        }

    return {
        "public_diagnostics": results,
        "anthropic_requests": outcome(anthropic),
        "source_holdout": outcome(lambda: replay(cache, refs)),
        "usage_recordings": outcome(lambda: replay_usage(cache, refs)),
        "distinct_diagnostic_texts": len(set(samples.values())),
        "declared_routes": len(sources["routes"]),
        "scope": "historical public diagnostics, shared inputs across routes; no population accuracy claim",
    }
