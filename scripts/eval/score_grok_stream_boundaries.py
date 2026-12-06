"""Test whether recurring Grok 4.7 stream boundaries improve separate prompt counts."""

import argparse
import gzip
import hashlib
import json
from collections import Counter as Frequencies
from collections import defaultdict
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from statistics import median_low

import regex
import tiktoken
from score_hosted_probes import diagnostic_texts, load_source, measured_counts, score
from score_openrouter_tasks import evaluate, read_study
from score_public_usage import ROOT, Counter, held_out
from score_traces import read_trace

INDEX = "https://www.vals.ai/_astro/public_trajectories.BLT8ukHf.json"
INDEX_SHA = "88bd87ea78a94bbde98ba8b22fede6c886fae0831a27869f908259af36ce7f0b"
MODEL = "grok-4.7"
BASE = tiktoken.get_encoding("o200k_base")
PIECES = regex.compile(BASE._pat_str)


@lru_cache(maxsize=65536)
def one_token(piece):
    return len(BASE.encode_ordinary(piece)) == 1


def channels(step):
    native = ((step.get("extra") or {}).get("vals") or {}).get("native_response") or {}
    vals = ((step.get("metrics") or {}).get("extra") or {}).get("vals") or {}
    timeline = (vals.get("performance") or {}).get("timeline") or []
    for channel, key in (("reasoning", "reasoning"), ("content", "output_text")):
        text = native.get(key)
        if not isinstance(text, str) or not text:
            continue
        ends = []
        for line in timeline:
            if line.get("channel") != channel:
                continue
            for event in line.get("events") or []:
                if event["type"] != channel + "_delta":
                    continue
                start, end = (
                    event.get("channel_text_" + edge + "_char")
                    for edge in ("start", "end")
                )
                if type(start) is not int or type(end) is not int or end < start:
                    raise ValueError("Invalid character offsets")
                if start != end:
                    ends.append((start, end))
        if (
            ends
            and ends[0][0] == 0
            and ends[-1][1] == len(text)
            and all(a[1] == b[0] for a, b in pairwise(ends))
        ):
            yield text, {end for _, end in ends}


def collect(args):
    index = load_source(args.sources / "program.json", INDEX, args.fetch)
    if hashlib.sha256(index).hexdigest() != INDEX_SHA:
        raise ValueError("Unrecognized ProgramBench index")
    (run,) = (r for r in json.loads(index)["runs"] if r["model"] == "grok/" + MODEL)
    counts = [defaultdict(Frequencies), defaultdict(Frequencies)]
    tasks_with_split = Frequencies()
    totals = [Frequencies(), Frequencies()]
    for task in sorted(run["tasks"], key=lambda task: task["key"]):
        key, artifact = task["key"], task["trajectory"]["artifact"]
        if Path(key).name != key:
            raise ValueError("Invalid task key")
        data = load_source(
            args.sources / MODEL / (key + ".gz"), artifact["url"], args.fetch
        )
        if data.startswith(b"\x1f\x8b"):
            data = gzip.decompress(data)
        if (
            len(data) != artifact["size_bytes"]
            or hashlib.sha256(data).hexdigest() != artifact["sha256"]
        ):
            raise ValueError(f"Unexpected trajectory for {key}")
        fold = int(hashlib.sha256(key.encode()).hexdigest(), 16) % 3 == 0
        totals[fold]["tasks"] += 1
        seen = set()
        for step in json.loads(data)["steps"]:
            for text, ends in channels(step):
                totals[fold]["complete_channels"] += 1
                totals[fold]["nonempty_stream_deltas"] += len(ends)
                for match in PIECES.finditer(text):
                    piece = match.group()
                    if not (
                        2 <= len(piece) <= 32 and piece.isascii() and one_token(piece)
                    ):
                        continue
                    cuts = tuple(
                        i for i in range(1, len(piece)) if match.start() + i in ends
                    )
                    counts[fold][piece][cuts] += 1
                    if cuts:
                        seen.add(piece)
        if not fold:
            tasks_with_split.update(seen)
    rules = {}
    agreements = total_test = 0
    for piece, histogram in counts[0].items():
        cuts, n = histogram.most_common(1)[0]
        if (
            cuts
            and n >= 10
            and n >= 0.8 * histogram.total()
            and tasks_with_split[piece] >= 3
        ):
            rules[piece] = len(cuts)
            agreements += counts[1][piece][cuts]
            total_test += counts[1][piece].total()
    return rules, {
        "index": INDEX,
        "index_sha256": INDEX_SHA,
        "training": totals[0],
        "test": totals[1],
        "candidate_pieces": len(rules),
        "same_internal_cuts_on_test": agreements,
        "test_occurrences_of_candidate_pieces": total_test,
    }


def evaluate_counts(args, rules):
    fixtures = ROOT / "tests/fixtures"
    manifest = json.loads((fixtures / "hosted_probe_sources.json").read_bytes())
    samples = diagnostic_texts(args.diagnostics, manifest, args.fetch)
    refs = measured_counts(
        MODEL,
        manifest["routes"][MODEL],
        args.diagnostics,
        samples,
        [len(BASE.encode_ordinary(t)) for t in samples.values()],
        args.fetch,
    )
    tasks, groups, system, _ = read_study(args.archive)
    actual = {}
    for name, digest in json.loads(
        (fixtures / "trace_sources.json").read_bytes()
    ).items():
        if name.split("/")[2] == MODEL:
            _, prompt, count = read_trace((name, digest), args.traces, args.fetch)
            if actual.setdefault(prompt, count) != count:
                raise ValueError("Conflicting input count")
    with Counter(MODEL) as native:

        @lru_cache(maxsize=256)
        def predictions(text):
            original = native.text(text)["tokens"]
            extra = sum(rules.get(m.group(), 0) for m in PIECES.finditer(text))
            return original, original + extra

        results = {}
        for j, method in enumerate(("shipped", "with_stream_splits")):
            task_counts = {
                i: predictions(system)[j] + predictions(t["prompt"])[j]
                for i, t in tasks.items()
            }
            study = evaluate(tasks, groups["x-ai/" + MODEL], task_counts)
            del study["predicted_holdout_totals"]
            offset = median_low(
                n - predictions(t)[j] for t, n in actual.items() if not held_out(t)
            )
            errors = [
                abs(predictions(t)[j] + offset - n)
                for t, n in actual.items()
                if held_out(t)
            ]
            results[method] = {
                "openrouter_20_tasks_3_repeats": study,
                "tokenwaster_held_out": {
                    "prompts": len(errors),
                    "offset": offset,
                    "exact": errors.count(0),
                    "absolute_error_sum": sum(errors),
                    "largest_error": max(errors),
                },
                "diagnostic_content": score(
                    samples, [predictions(t)[j] for t in samples.values()], refs
                ),
            }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sources", "diagnostics", "traces", "archive", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    rules, report = collect(args)
    report["input_validation"] = evaluate_counts(args, rules)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
