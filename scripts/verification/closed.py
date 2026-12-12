"""Replay public dated usage evidence and score signed errors by workload and source."""

import math
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from lexcount import CounterPool
from holdout import replay, replay_usage
from common import FIXTURES, ROOT, expect, outcome, read, require

sys.path.insert(0, str(ROOT / "scripts/eval"))
from score_hosted_probes import diagnostic_texts, measured_counts


def workload(name):
    if name.startswith(
        (
            "py-",
            "json",
            "html",
            "regex",
            "camel",
            "snake",
            "base64",
            "hex",
            "uuid",
            "url",
        )
    ):
        return "code and structured"
    if name.startswith(("spaces", "tabs", "newlines", "mixed-ws", "digits", "float")):
        return "numbers and whitespace"
    if name.startswith(("en-", "rare-word", "repeat-tok")):
        return "English and repetition"
    return "multilingual and symbols"


def metrics(pairs):
    errors = [measured - expected for measured, expected in pairs]
    misses = sorted(max(0, -e) for e in errors)
    absolute = sum(abs(e) for e in errors)
    denominator = sum(expected for _, expected in pairs)
    return {
        "n": len(pairs),
        "matches": errors.count(0),
        "mae": absolute / len(pairs),
        "wape": absolute / denominator if denominator else None,
        "under_fraction": sum(e < 0 for e in errors) / len(pairs),
        "under_p95": misses[math.ceil(0.95 * len(misses)) - 1],
        "under_max": max(misses),
    }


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
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            return model, {"error": str(exc)}
        except Exception as exc:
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

        def compare():
            # A fresh counter per route bounds memory when different families are interleaved.
            with CounterPool(str(cache)) as pool, pool.open(model) as c:
                vals = dict(
                    zip(samples, c.text_batch(list(samples.values())), strict=True)
                )
                method = c.text("")["method"]
            old_method = old["models"][model]["method"]
            old_vals = dict(
                zip(samples, old["tokens_by_method"][old_method], strict=True)
            )
            grouped = defaultdict(list)
            old_groups = defaultdict(list)
            changes = []
            for name, expected in rows.items():
                group = workload(name)
                grouped[group].append((vals[name], expected))
                old_groups[group].append((old_vals[name], expected))
                if vals[name] != old_vals[name]:
                    changes.append(
                        {
                            "prompt": name,
                            "current": vals[name],
                            "baseline": old_vals[name],
                            "observed": expected,
                        }
                    )
            require(rows, "empty measurement group")
            current = {k: metrics(v) for k, v in grouped.items()}
            previous = {k: metrics(v) for k, v in old_groups.items()}
            review = [
                k for k in current if current[k]["under_p95"] > previous[k]["under_p95"]
            ]
            return {
                "status": "review" if review else "passed",
                "method": method,
                "observed": sources["routes"][model],
                "unit": "envelope-adjusted raw input",
                "summary": metrics([(vals[k], v) for k, v in rows.items()]),
                "workloads": current,
                "baseline_method": old_method,
                "p95_regressions": review,
                "changes": changes,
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
