"""Compare raw local counts with YFarmX's public, envelope-adjusted route measurements."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import urlencode

from compare_proxies import reference_counts
from score_public_usage import ROOT, Counter

FIXTURES = ROOT / "tests/fixtures"


def load_source(path, url, fetch):
    if not path.exists() and fetch:
        data = subprocess.check_output(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "30", url]
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return path.read_bytes()


def diagnostic_texts(sources, manifest, fetch):
    data = load_source(sources / "samples.js", manifest["samples_url"], fetch)
    if hashlib.sha256(data).hexdigest() != manifest["samples_sha256"]:
        raise ValueError("The public comparison page's sample asset has changed")
    # The published comparison expands a sample when a reader clicks its label.
    # Read only the verified literal array backing those elements. Never run site code.
    array = data.decode().split("var g=[", 1)[1].split("],_=new Map", 1)[0]
    pattern = r'\{name:`([^`]+)`,text:(`[^`]*`|"(?:\\.|[^"\\])*")\}'
    samples = {}
    for name, literal in re.findall(pattern, array):
        if literal.startswith("`"):
            if "\\" in literal or "${" in literal:
                raise ValueError(f"Unexpected template literal for {name}")
            samples[name] = literal[1:-1]
        else:
            samples[name] = json.loads(literal)
    if len(samples) != 50:
        raise ValueError("Expected 50 distinct diagnostic strings")
    return samples


def measured_counts(model, spec, sources, samples, baseline, fetch):
    control = "openai/gpt-4o"
    url = "https://yfarmx.com/api/model-compare?" + urlencode(
        {"a": spec["route"], "b": control}
    )
    path = sources / (spec["route"].replace("/", "--") + ".json")
    saved = json.loads(load_source(path, url, fetch))
    target = saved["models"][spec["route"]]
    if (
        not target["measured"]
        or target["measured_at"] != spec["date"]
        or set(saved["strings"]) != samples.keys()
    ):
        raise ValueError(f"Unrecognized source measurements for {model}")
    if saved["models"][control]["counts"] != dict(zip(samples, baseline, strict=True)):
        raise ValueError(f"The published GPT-4o control failed for {model}")
    rows = [
        (k, target["counts"].get(k), k in target["corrupt"]) for k in sorted(samples)
    ]
    digest = hashlib.sha256(
        json.dumps(rows, separators=(",", ":")).encode()
    ).hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"The published observations for {model} have changed")
    return {
        k: value for k, value, corrupt in rows if not corrupt and type(value) is int
    }


def score(samples, counts, observed):
    differences = {
        k: abs(n - observed[k])
        for k, n in zip(samples, counts, strict=True)
        if k in observed
    }
    return {
        "n": len(differences),
        "matches": sum(e == 0 for e in differences.values()),
        "largest_error": max(differences.values()),
        "absolute_error_sum": sum(differences.values()),
        "wape": sum(differences.values()) / sum(observed.values()),
    }


def shared_hosted_scores(samples, baseline, methods, results, measurements):
    # Discard a string everywhere if any measured route lacks a usable count.
    shared = set(samples)
    for values in measurements.values():
        shared.intersection_update(values)
    if not measurements or not shared:
        raise ValueError("No shared hosted prompts")
    rows = {}
    for model, values in measurements.items():
        observed = {k: v for k, v in values.items() if k in shared}
        predicted = methods[results[model]["method"]]
        rows[model] = {
            "measured": score(samples, predicted, observed),
            "baseline": score(samples, baseline, observed),
        }
    return {
        "prompts": [k for k in samples if k in shared],
        "excluded_prompts": [k for k in samples if k not in shared],
        "models": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--sources", required=True, type=Path)
    parser.add_argument(
        "--reference-sources",
        type=Path,
        help="Also compare with pinned SDK/checkpoint tokenizers using this reference-source cache",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download missing public comparison records",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    manifest = json.loads((FIXTURES / "hosted_probe_sources.json").read_bytes())
    cohort = json.loads((FIXTURES / "proxy_cohort.json").read_bytes())
    samples = diagnostic_texts(args.sources, manifest, args.fetch)
    with Counter("gpt-4o") as baseline_counter:
        baseline = [baseline_counter.text(t)["tokens"] for t in samples.values()]
    results = {}
    methods = {}
    catalog = {m["id"]: m for m in json.loads((ROOT / "data/models.json").read_bytes())}
    pins = json.loads((ROOT / "data/artifacts.json").read_bytes())
    references = {}
    measurements = {}
    for model in cohort:
        with Counter(model, cache=args.cache) as c:
            method = c.text("")["method"]
            if "missing_asset" in method:
                raise ValueError(f"Missing tokenizer for {model}")
            if method not in methods:
                methods[method] = [c.text(t)["tokens"] for t in samples.values()]
        entry = {"method": method, "measured": None, "baseline": None}
        if spec := manifest["routes"].get(model):
            observed = measured_counts(
                model, spec, args.sources, samples, baseline, args.fetch
            )
            measurements[model] = observed
            entry["measured"] = score(samples, methods[method], observed)
            entry["baseline"] = score(samples, baseline, observed)
        row = catalog[model]
        if args.reference_sources and row["backend"] in ("artifact", "reference"):
            repo = row["artifact"]
            if repo not in references:
                truth = reference_counts(
                    repo,
                    pins[repo],
                    args.cache,
                    args.reference_sources,
                    list(samples.values()),
                    args.fetch,
                )
                observed = dict(zip(samples, truth, strict=True))
                references[repo] = {
                    "tokens": truth,
                    "baseline": score(samples, baseline, observed),
                }
            entry["local_reference"] = {
                "artifact": repo,
                "score": score(
                    samples,
                    methods[method],
                    dict(zip(samples, references[repo]["tokens"], strict=True)),
                ),
            }
        results[model] = entry
    report = {
        "attribution": manifest["attribution"],
        "methodology": manifest["methodology"],
        "prompts": list(samples),
        "baseline_tokens": baseline,
        "tokens_by_method": methods,
        "common_hosted": shared_hosted_scores(
            samples, baseline, methods, results, measurements
        ),
        "models": results,
    }
    if args.reference_sources:
        report["local_references"] = references
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
