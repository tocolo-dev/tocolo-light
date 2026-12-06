"""Replay first-generation Nova measurements using public archives."""

import argparse
import csv
import json
from pathlib import Path

from score_hosted_probes import FIXTURES, diagnostic_texts, load_source, measured_counts
from score_public_usage import Counter

REVISION = "4333e4c9574df338aee99f4452596fdfd1f4cd4b"
STUDY = "https://raw.githubusercontent.com/victorsalmon/LLM-bench-data/" + REVISION
SELECTION = {"digits-9", "digits-12", "digits-30"}


def long_requests(cache, fetch, nova, generic):
    def source(name):
        return load_source(cache / name, f"{STUDY}/data/{name}", fetch).decode()

    rows = csv.DictReader(source("experiment-session5-raw.csv").splitlines())
    observed = {
        row["sample_type"]: row
        for row in rows
        if row["model_id"] == "amazon/nova-pro-v1" and row["status"] == "success"
    }
    results = {}
    for sample in ("prose", "code", "blended"):
        text = source(f"samples/{sample}-sample.txt")
        row = observed[sample]
        if len(text.split()) != int(row["word_count"]):
            raise ValueError(f"Unexpected input for {sample}")
        results[sample] = {
            "recorded_request_tokens": int(row["prompt_tokens"]),
            "candidate_raw": nova.text(text)["tokens"],
            "generic_raw": generic.text(text)["tokens"],
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((FIXTURES / "hosted_probe_sources.json").read_bytes())
    prompts = diagnostic_texts(args.diagnostics, manifest, args.fetch)
    report = {
        "selection": sorted(SELECTION),
        "models": {},
        "long_study_revision": REVISION,
    }
    with Counter("gpt-4o") as generic:
        baseline = [generic.text(t)["tokens"] for t in prompts.values()]
        for variant in ("micro", "lite", "pro"):
            model = f"amazon.nova-{variant}-v1:0"
            with Counter(model) as nova:
                observed = measured_counts(
                    model,
                    manifest["routes"][model],
                    args.diagnostics,
                    prompts,
                    baseline,
                    args.fetch,
                )
                changes = {}
                for (name, text), old in zip(prompts.items(), baseline, strict=True):
                    new = nova.text(text)["tokens"]
                    if old != new:
                        changes[name] = {
                            "recorded": observed[name],
                            "candidate": new,
                            "generic": old,
                        }
                report["models"][model] = {"changed_diagnostics": changes}
                if variant == "pro":
                    report["nova_pro_long_requests"] = long_requests(
                        args.study, args.fetch, nova, generic
                    )
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
