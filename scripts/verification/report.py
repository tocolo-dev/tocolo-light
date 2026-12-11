"""Render the release table from this run's evidence, or aggregate real local run history."""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from common import read


def release(path):
    with gzip.open(path, "rt") as f:
        report = json.load(f)
    run, evidence = report["run"], report["evidence"]
    lines = [
        "# Local verification results",
        "",
        f"Run `{run['run_id']}` tested `{run['source']['commit']}` on {run['platform']}.",
        "",
        f"**Release gate: {run['verdict'].upper()}**",
        "",
        "| Lane | Result | Seconds |",
        "| --- | --- | ---: |",
    ]
    for name, lane in run["lanes"].items():
        lines.append(f"| {name} | {lane['status']} | {lane['seconds']:.1f} |")
    for name in ("inventory", "inventory-hf"):
        if name not in evidence or "results" not in evidence[name]:
            continue
        inv = evidence[name]["results"]
        count = sum(
            v["provisioned"]["status"] == "passed"
            and v["empty"]["status"] == "passed"
            and v["metadata"]["status"] == "passed"
            and v["operations"]["status"] == "passed"
            for v in inv["identifiers"].values()
        )
        deep = Counter(g["oracle"]["status"] for g in inv["configs"])
        tested = sum(
            g["oracle"].get("counts", 0)
            for g in inv["configs"]
            if g["oracle"]["status"] == "passed"
        )
        lines += [
            "",
            f"**{name}.** {count}/{len(inv['identifiers'])} identifiers passed metadata, "
            f"empty-cache, provisioned, strict-mode and advertised-operation checks. "
            f"{sum(v['status'] == 'passed' for v in inv['pins'].values())}/{len(inv['pins'])} manifest entries passed. "
            f"Across {len(inv['configs'])} engine configurations, {deep['passed']} passed external-reference checks "
            f"({tested:,} raw counts) and {deep['regression_only']} had local replay evidence. "
            f"The two bundled encodings supplied {sum(v.get('span_lists', 0) for v in inv['bundled'].values())} additional whole-span comparisons.",
        ]
        if budgets := inv.get("budgets"):
            passed = [row for row in budgets.values() if row["status"] == "passed"]
            checks = sum(row["fit_cases"] for row in passed)
            lines.append(
                f"Budget consistency passed on {len(passed)}/{len(budgets)} representative "
                f"routes ({checks:,} comparisons against the local full count)."
            )
    if "packages" in evidence:
        lines += [
            "",
            "## Package consumers",
            "",
            "| Consumer | Clean result | Shared cases passed |",
            "| --- | --- | ---: |",
        ]
        for name, row in evidence["packages"].items():
            if not isinstance(row, dict):
                continue
            cases = row.get("cases", {})
            clean = (
                row["status"]
                if all(x["status"] == "passed" for x in cases.values())
                else "failed"
            )
            count = (
                f"{sum(x['status'] == 'passed' for x in cases.values())}/{len(cases)}"
                if cases
                else "could not run"
            )
            lines.append(f"| {name} | {clean} | {count} |")
        control = (
            evidence["packages"]
            .get("ruby", {})
            .get("explicit_fiddle_control", {})
            .get("cases", {})
        )
        if control:
            lines += [
                "",
                f"The Ruby diagnostic with Fiddle installed separately passed {sum(x['status'] == 'passed' for x in control.values())}/{len(control)} cases.",
            ]
    if "public_diagnostics" in evidence.get("closed", {}).get("results", {}):
        closed = evidence["closed"]["results"]
        ok = [(m, r) for m, r in closed["public_diagnostics"].items() if "summary" in r]
        lines += [
            "",
            "## Public provider evidence",
            "",
            f"{len(ok)}/{closed['declared_routes']} dated routes ran on {closed['distinct_diagnostic_texts']} distinct diagnostic strings. "
            f"The sources supplied {sum(r['summary']['n'] for _, r in ok):,} usable route/input measurements. "
            f"These comparisons detect regressions against the frozen baseline. Their signed errors describe this corpus.",
            "",
            "| Largest undercounts | Exact matches | Maximum undercount |",
            "| --- | ---: | ---: |",
        ]
        for m, r in sorted(ok, key=lambda row: -row[1]["summary"]["under_max"])[:5]:
            s = r["summary"]
            lines.append(f"| {m} | {s['matches']}/{s['n']} | {s['under_max']} |")
        holdout = closed.get("source_holdout", {}).get("records", [])
        if holdout:
            lines.extend(
                [
                    "",
                    f"The independent Messages holdout matched {sum(r['error'] == 0 for r in holdout)}/{len(holdout)} complete requests.",
                ]
            )
            for r in holdout:
                if r["error"]:
                    lines.append(
                        f"- {r['observed_model']} ({r['class']}) returned {r['local_tokens']} locally against {r['input_tokens']} observed input tokens."
                    )
    if "mutations" in evidence:
        lines += ["", "## Mutation controls", ""]
        for name, r in evidence["mutations"].items():
            if isinstance(r, dict) and "specific_failure_detected" in r:
                lines.append(
                    f"- {name}: {r['status']} · original {r['original_passed']}, specific failure {r['specific_failure_detected']}, restored {r['restored_passed']}."
                )
    if "anneal" in evidence or "proof" in evidence:
        lines += ["", "## Formal checks"]
    if "anneal" in evidence:
        a = evidence["anneal"]
        lines += [
            "",
            "",
            f"Anneal status: **{a['status']}**. "
            f"{a.get('scope', a.get('error', ''))}. Production receipt: {a.get('receipt') or 'none'}. "
            f"Unicode scalar comparisons: {a.get('enumerated_unicode_scalars', 0):,}.",
        ]
    if "harness" in evidence.get("proof", {}):
        proof = evidence["proof"]
        lines += [
            "",
            f"Kani {proof['version']} verified the public context decision over symbolic 64-bit inputs and optional limits. Harness `{proof['harness']}`.",
        ]
    if "performance" in evidence and "results" in evidence["performance"]:
        p = evidence["performance"]["results"]
        lines += [
            "",
            "## Performance baseline",
            "",
            "| Model | New handle + first count (ms) | Warm scalar (µs) | Batch of 256 (ms) | Long text (ms) | Fitting truncation (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, v in p["rows"].items():
            lines.append(
                f"| {name} | {v['new_handle_first_count_ns'] / 1e6:.2f} | {v['warm_scalar_ns'] / 1e3:.2f} | "
                f"{v['warm_batch_256_ns'] / 1e6:.3f} | {v['long_count_ns'] / 1e6:.2f} | {v['long_truncate_at_exact_budget_ns'] / 1e6:.2f} |"
            )
        lines += [
            "",
            f"Median of {p['median_trials']} trials with a warm filesystem cache. Process peak RSS {p['process_peak_rss_bytes'] / 2**20:.1f} MiB.",
        ]
        for label, row in p.get("prefix_checks", {}).items():
            lines.append(
                f"\n{row['model']} ({label}, {row['utf8_bytes']:,} bytes) rejected "
                f"a three-token budget in {row['fits_budget_3_ns'] / 1e3:.1f} µs."
            )
    lines += [
        "",
        "## Scope and follow-up",
        "",
        "A failed clean consumer blocks release. Unsupported advisory proof methods remain visible. "
        "Native platform labels refer to the binaries actually executed. See the issue register for reproductions and improvements. [Issue register](ISSUES.md)",
        "",
        f"Evidence fingerprint: `{run['source']['content_sha256']}`. Source stayed stable during this run: {run['stable_source']}.",
    ]
    return "\n".join(lines) + "\n"


def export_run(path, destination):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, str):
            value = value.replace(str(Path.home()), "<home>")
            return re.sub(
                r"(?:/private)?/var/folders/[^/]+/[^/]+/T/lexcount-consumer-[^/]+",
                "<consumer>",
                value,
            )
        return value

    with gzip.open(path, "rt", encoding="utf-8") as f:
        data = json.load(f)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(
        gzip.compress(
            json.dumps(clean(data), ensure_ascii=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )


def monthly(directory, month):
    groups = defaultdict(list)
    problems = Counter()
    source_failures = Counter()
    minutes = []
    for file in sorted(directory.glob("*/summary.json")):
        s = read(file)
        if s["utc"][:7] != month or "verdict" not in s:
            continue
        if s["human_maintenance_minutes"] is not None:
            minutes.append(s["human_maintenance_minutes"])
        for lane, row in s["lanes"].items():
            groups[lane].append(row["seconds"])
            for issue in row["findings"]:
                problems[issue["case"]] += 1
                if issue["status"] == "unavailable":
                    source_failures[issue["case"]] += 1
        # Downloads that ultimately succeeded can still reveal unreliable upstreams.
        if "prepare" in s["lanes"]:
            with gzip.open(file.parent / "evidence.json.gz", "rt") as f:
                prep = json.load(f)["evidence"]["prepare"]
            for pin in prep.get("pins", {}).values():
                for err in pin.get("primary_errors", []):
                    source_failures[err["origin"]] += 1
    return {
        "month": month,
        "recorded_human_maintenance_hours": sum(minutes) / 60 if minutes else None,
        "runs_with_time_entries": len(minutes),
        "mean_wall_seconds_by_lane": dict(
            sorted(
                ((k, sum(v) / len(v)) for k, v in groups.items()), key=lambda p: -p[1]
            )
        ),
        "distinct_failing_or_review_cases": len(problems),
        "observed_failing_or_review_cases": dict(problems),
        "source_incidents": dict(source_failures),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    rel = sub.add_parser("release")
    rel.add_argument("evidence", type=Path)
    exp = sub.add_parser("export")
    exp.add_argument("evidence", type=Path)
    exp.add_argument("destination", type=Path)
    mon = sub.add_parser("month")
    mon.add_argument("directory", type=Path)
    mon.add_argument("month")
    a = parser.parse_args()
    if a.mode == "export":
        export_run(a.evidence, a.destination)
        raise SystemExit(0)
    print(
        release(a.evidence)
        if a.mode == "release"
        else json.dumps(monthly(a.directory, a.month), indent=2)
    )
