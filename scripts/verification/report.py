"""Render the release table from this run's evidence, or aggregate real local run history."""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from accuracy import agreement, diagnostic_summary, observed_digest
from common import (
    BUDGET_MODELS,
    BUNDLED_MODELS,
    PIN_FIELDS,
    RELATION_MODELS,
    ROOT,
    check_usage_replay,
    korean_artifacts,
    operation_cases,
    read,
    require,
    wasm_expectation,
)
from holdout import holdout_regressions
from mutations import MUTATIONS
from run import LANES, PROOF, findings, source_identity

# Minimum independent inputs for each regression family, by artifact origin.
SEGMENTATION_MINIMUM = {
    "Alibaba-NLP/gte-multilingual-base": 3,
    "intfloat/multilingual-e5-large": 3,
    "nlpai-lab/KoE5": 3,
    "CohereLabs/cohere-transcribe-03-2026": 2,
    "microsoft/Phi-3-mini-4k-instruct": 2,
    "nvidia/NV-Embed-v2": 2,
}

PROCESSOR_CHECKS = {
    "gemini.processor": ("images", "videos", "audio", "pdfs", "requests", "rejections"),
    "openai.processor": ("images", "rejections"),
    "claude.processor": ("images", "pdfs", "requests", "rejections"),
    "qwen.processor": ("images", "requests", "rejections"),
    "openembed.processor": ("images", "requests", "rejections"),
    "voyage.processor": ("images", "videos", "rejections"),
    "mistral.processor": ("images",),
    "gemma4.processor": ("images",),
    "llama4.processor": ("images",),
    "glm.processor": ("images", "rejections"),
    "nano-omni.processor": ("images", "videos", "audio"),
}


def read_run(path):
    with gzip.open(path, "rt") as f:
        report = json.load(f)
    return report["run"], report["evidence"]


def advertised_operations(row):
    # Independent of the worker. A new advertised capability must have its
    # own invocation, even when metadata and raw text passed.
    ops = {
        op
        for field, op in (
            ("video", "video"),
            ("vision", "image"),
            ("pdf", "pdf"),
            ("single_user", "user_message"),
        )
        if row.get(field)
    }
    if row["task"] == "reranking":
        ops.add("rerank_pair")
    return ops | {"audio." + k for k in row.get("audio", {})}


def check_native_builds(evidence):
    """Only inventory-hf uses a separate library with Hugging Face tokenizers."""
    default = evidence["inventory"].get("library_sha256")
    for lane in ("inventory", "inventory-hf", "contracts", "closed", "performance"):
        receipt = evidence[lane]
        hf = lane == "inventory-hf"
        features = "cli,ffi,parallel" + (",hf-tokenizers" if hf else "")
        digest = receipt.get("library_sha256")
        require(
            receipt.get("features") == features
            and isinstance(digest, str)
            and re.fullmatch(r"[a-f0-9]{64}", digest),
            f"{lane} missing or invalid native build",
        )
        if hf:
            require(digest != default, f"{lane} repeated native build")
        else:
            require(digest == default, f"{lane} native build differs from inventory")


def _recompute(row, prepared, baseline, method):
    """Verify the scored input set and rebuild every aggregate from integer pairs."""
    pairs = row.get("pairs")
    prompts = baseline["prompts"]
    if not isinstance(pairs, dict) or not pairs or not pairs.keys() <= set(prompts):
        return False
    if not all(
        isinstance(pair, list)
        and len(pair) == 2
        and all(type(n) is int and n >= 0 for n in pair)
        for pair in pairs.values()
    ):
        return False
    observed = {key: pair[1] for key, pair in pairs.items()}
    if prepared.get("observed_sha256") != observed_digest(observed):
        return False
    old = dict(zip(prompts, baseline["tokens_by_method"][method], strict=True))
    stats = diagnostic_summary(pairs, old)
    # Python treats booleans and some floats as equal to integers.
    return all(
        json.dumps(row.get(k), sort_keys=True) == json.dumps(v, sort_keys=True)
        for k, v in stats.items()
    )


def check_public_diagnostics(references, closed):
    # Preparation and scoring share an extractor. Compare both with the
    # frozen usable counts so a dropped prompt cannot disappear from both.
    sources = read(ROOT / "tests/fixtures/hosted_probe_sources.json")["routes"]
    baseline = read(ROOT / "docs/evidence/hosted-probe-results.json")
    prepared = references["routes"]
    results = closed["public_diagnostics"]
    prompts = baseline["prompts"]
    distinct = references["distinct_inputs"], closed["distinct_diagnostic_texts"]
    require(
        results.keys() == prepared.keys() == sources.keys()
        and type(closed["declared_routes"]) is int
        and len(sources) == closed["declared_routes"] > 0
        and len(set(prompts)) == len(prompts) > 0
        and all(type(n) is int and n == len(prompts) for n in distinct),
        "incomplete provider replay",
    )
    for name, row in results.items():
        previous = baseline["models"][name]
        measured = previous["measured"]["n"]
        require(
            row.get("status") == prepared[name].get("status") == "passed"
            and row.get("observed") == sources[name]
            and row.get("baseline_method") == previous["method"]
            and row.get("p95_regressions") == []
            and row.get("local_quality") in ("exact","estimate","formula")
            and _recompute(row, prepared[name], baseline, previous["method"])
            and type(prepared[name]["observations"]) is int
            and len(row["pairs"]) == prepared[name]["observations"] == measured,
            f"inconsistent provider replay for {name}",
        )


def check_release(run, evidence):
    """Reject stale, partial and inconsistent local results before a release."""
    missing = set(LANES) - set(run["lanes"])
    require(not missing, f"missing release checks {sorted(missing)}")
    require(run["verdict"] == "passed", "the recorded run failed")
    require(
        run["stable_source"] and run["source"] == run["source_at_end"],
        "source changed during verification",
    )
    require(not run["source"]["dirty"], "run the release profile on a clean commit")
    require(run["source"] == source_identity(), "receipt does not match this checkout")
    require(
        set(run["requested"]) == set(run["lanes"]) == set(evidence),
        "requested checks, recorded checks and evidence disagree",
    )
    for lane, row in run["lanes"].items():
        if lane in LANES:
            require(row["status"] == "passed", f"{lane} did not pass")
        require(
            not row["findings"]
            and evidence[lane]
            and not any(findings(evidence[lane])),
            f"{lane} has unresolved findings or empty evidence",
        )

    check_native_builds(evidence)
    catalog = read(ROOT / "data/models.json")
    models = {row["id"] for row in catalog}
    korean = korean_artifacts(catalog)
    pins = read(ROOT / "data/artifacts.json")
    prepare = evidence["prepare"]
    require(
        prepare.get("provisioning", {}).get("status") == "passed"
        and set(prepare["pins"]) == {p["sha256"] for p in pins.values()}
        and all(row.get("status") == "passed" for row in prepare["pins"].values()),
        "missing artifact digest coverage",
    )
    exact = {m["artifact"] for m in catalog if m["backend"] == "artifact"}
    expected = {m["id"]: advertised_operations(m) for m in catalog}
    groups = defaultdict(set)
    for repo, pin in pins.items():
        groups[tuple(pin.get(k) for k in PIN_FIELDS)].add(repo)
    for name in ("inventory", "inventory-hf"):
        inv = evidence[name]["results"]
        for label in ("catalog", "manifest"):
            require(
                inv.get(label, {}).get("status") == "passed",
                f"{name} missing {label} check",
            )
        require(set(inv["identifiers"]) == models, f"{name} model coverage mismatch")
        for model, results in inv["identifiers"].items():
            for field in ("metadata", "empty", "provisioned", "operations"):
                require(
                    results.get(field, {}).get("status") == "passed",
                    f"{name} missing {field} for {model}",
                )
            operations = results["operations"].get("operations")
            require(
                isinstance(operations, list) and expected[model] == set(operations),
                f"{name} missing operations for {model}",
            )
        for model in BUNDLED_MODELS:
            row = inv["bundled"].get(model, {})
            require(
                row.get("status") == "passed"
                and row["counts"] == row["span_lists"] > 0,
                f"{name} missing bundled spans for {model}",
            )
            require(
                row.get("special_policy_cases", 0) > 0,
                f"{name} missing special-token checks for {model}",
            )
        origins = [key for group in inv["configs"] for key in group["origins"]]
        require(
            sorted(origins) == sorted(pins)
            and set(inv["pins"]) == set(pins)
            and all(r.get("status") == "passed" for r in inv["pins"].values()),
            f"{name} pin coverage mismatch",
        )
        budget_origins = {
            r.get("artifact") for r in catalog if r["id"] in inv["budgets"]
        }
        for group in inv["configs"]:
            key = tuple(group["key"][k] for k in PIN_FIELDS)
            origins = set(group["origins"])
            require(
                groups.get(key) == origins,
                f"{name} tokenizer configuration mismatch",
            )
            require(
                not origins.isdisjoint(budget_origins),
                f"{name} missing budget comparisons for {group['origins'][0]}",
            )
            require(
                group["corrupt"]["status"] == "passed"
                and set(group["corrupt"]["trials"])
                == {"wrong length", "wrong hash at correct length"},
                f"{name} missing corrupt artifact checks",
            )
            oracle = group["oracle"]
            independent = not origins.isdisjoint(exact)
            require(
                group.get("requires_independent_reference") is independent
                and (
                    oracle.get("status") == "passed"
                    or (not independent and oracle.get("status") == "regression_only")
                )
                and type(oracle.get("counts")) is int
                and oracle["counts"] > 0,
                f"{name} missing independent counts or replay for {group['origins'][0]}",
            )
            for origin in origins & SEGMENTATION_MINIMUM.keys():
                require(
                    oracle["status"] == "passed"
                    and type(oracle.get("segmentation_cases")) is int
                    and oracle["segmentation_cases"] >= SEGMENTATION_MINIMUM[origin],
                    f"{name} missing segmentation checks for {origin}",
                )
            if not korean.isdisjoint(group["origins"]):
                require(
                    oracle["status"] == "passed"
                    and oracle.get("hangul_forms") == 33_117
                    and oracle["counts"] >= 33_117,
                    f"{name} missing Hangul forms for {group['origins'][0]}",
                )
        require(
            set(BUDGET_MODELS) <= set(inv["budgets"])
            and len(inv["budgets"]) >= len(inv["configs"]) + len(BUDGET_MODELS)
            and all(
                row["status"] == "passed"
                and row["fit_cases"] > 0
                and row.get("recount_cases", 0) >= 10
                for row in inv["budgets"].values()
            ),
            f"{name} missing budget comparisons",
        )

    rust = evidence["rust"]
    for name in (
        "verification",
        "format",
        "clippy",
        "hf-clippy",
        "minimal",
        "native-spm",
        "wasm",
        "wasm-slim",
        "crate",
    ):
        require(
            rust.get(name, {}).get("status") == "passed", f"missing Rust check {name}"
        )
    # unittest exits successfully on empty discovery and skipped native checks.
    summaries = rust["verification"].get("test_summaries", [])
    require(
        "OK" in summaries
        and any(re.search(r"^Ran [1-9]\d* tests? in ", line) for line in summaries),
        "incomplete Python verification tests",
    )
    for name in (
        "default",
        "debug",
        "release",
        "hf-release",
        "crate_consumer",
        "fresh_consumer",
    ):
        row = rust.get(name, {})
        require(
            row.get("status") == "passed"
            and any(
                re.search(r"ok\. [1-9]\d* passed", line)
                for line in row.get("test_summaries", [])
            ),
            f"no Rust tests ran for {name}",
        )
    closed = evidence["closed"]["results"]
    check_public_diagnostics(prepare["references"], closed)
    requests = read(ROOT / "tests/fixtures/anthropic_chat.json")
    holdout = closed["source_holdout"]
    recordings = read(ROOT / "verification/references.json")
    regressions = holdout_regressions(
        holdout["records"],
        read(ROOT / "tests/fixtures/contracts/holdout-baseline.json"),
        recordings,
    )
    require(
        closed["anthropic_requests"].get("status") == holdout.get("status") == "passed"
        and closed["anthropic_requests"]["distinct_responses"] == len(requests) > 0
        and holdout.get("regressions") == regressions == [],
        "incomplete Messages replay",
    )
    check_usage_replay(closed.get("usage_recordings", {}), recordings)
    operations = operation_cases()
    cases = {c["id"] for c in operations}
    by_id = {m["id"]: m for m in catalog}
    contracts = evidence["contracts"]["results"]
    required = cases | {
        "catalog.routes",
        "wordpiece.whole-words",
        "sampling.hard-admission",
        "gemini.sdk",
        *PROCESSOR_CHECKS,
        *("relations." + model for model in RELATION_MODELS),
        "relations.qwen-max",
    }
    require(
        required <= set(contracts)
        and all(row["status"] == "passed" for row in contracts.values())
        and contracts["catalog.routes"]["identifiers"] == len(models),
        "missing or incomplete operation contracts",
    )
    for name, metrics in PROCESSOR_CHECKS.items():
        for metric in metrics:
            count = contracts[name].get(metric)
            require(
                type(count) is int and count > 0, f"{name} missing {metric} evidence"
            )
    consumers = {
        "wheel",
        "tocolo-native",
        "tocolo-wasm",
        "tocolo-wasm-slim",
        "ruby",
        "c",
        "cpp",
        "go",
        "swift",
        "jvm",
        "jvm-jna",
        "dotnet",
    }
    require(consumers <= set(evidence["packages"]), "missing package consumers")
    for name in consumers:
        package = evidence["packages"][name]
        require(
            package["status"] == "passed"
            and set(package["cases"]) == cases
            and all(row["status"] == "passed" for row in package["cases"].values()),
            f"incomplete package contracts for {name}",
        )
        for case in operations:
            row = package["cases"][case["id"]]
            contract = case
            if name in ("tocolo-wasm", "tocolo-wasm-slim"):
                model = by_id[case.get("canonical_model", case["model"])]
                contract = wasm_expectation(case, model, name.endswith("-slim"))
            # Success may mean an intended rejection. A receipt must preserve
            # which path was exercised, including the expected reason.
            require(
                "error" not in row
                and ("expected_error" in row) == ("error" in contract)
                and row.get("expected_error") == contract.get("error"),
                f"{name} {case['id']} package rejection mismatch",
            )
    if "browser" in evidence:
        for variant, name in [
            ("full", "tocolo-wasm"),
            ("slim", "tocolo-wasm-slim"),
        ]:
            row = evidence["browser"][variant]
            require(
                row["status"] == "passed"
                and row["archive_sha256"] == evidence["packages"][name]["digest"],
                f"wrong browser archive for {variant}",
            )
        require(
            all(
                evidence["browser"][flavor]["playground"] == "passed"
                for flavor in ("full", "slim")
            ),
            "missing playground checks",
        )
    perf = evidence["performance"]["results"]
    require(
        perf["median_trials"] > 0 and perf["rows"] and perf["prefix_checks"],
        "missing performance results",
    )
    proof = evidence["proof"]
    require(
        proof["harness"] == PROOF
        and "1 successfully verified harnesses" in proof["summary"],
        "wrong or incomplete Kani proof",
    )
    for name, *_ in MUTATIONS:
        row = evidence["mutations"][name]
        require(
            row["original_passed"]
            and row["specific_failure_detected"]
            and row["restored_passed"],
            f"inconclusive mutation {name}",
        )


def release(path):
    run, evidence = read_run(path)
    full = set(LANES) <= set(run["lanes"])
    scope = "Release profile" if full else "Selected checks"
    if run["source"]["dirty"]:
        scope += " on a modified checkout"
    lines = [
        "# Local verification results",
        "",
        f"Run `{run['run_id']}` tested `{run['source']['commit']}` on {run['platform']}.",
        "",
        f"**{scope} {run['verdict'].lower()}.**"
        + ("" if full else " This run did not cover the full release profile."),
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
        references = [
            g["oracle"] for g in inv["configs"] if g["oracle"]["status"] == "passed"
        ]
        tested = sum(row.get("counts", 0) for row in references)
        lines += [
            "",
            f"**{name}.** {count}/{len(inv['identifiers'])} identifiers passed metadata, "
            f"empty-cache, provisioned, strict-mode and advertised-operation checks. "
            f"{sum(v['status'] == 'passed' for v in inv['pins'].values())}/{len(inv['pins'])} manifest entries passed. "
            f"Across {len(inv['configs'])} engine configurations, {deep['passed']} passed external-reference checks "
            f"({tested:,} raw counts) and {deep['regression_only']} had local replay evidence. "
            f"Bundled models supplied {sum(v.get('span_lists', 0) for v in inv['bundled'].values()):,} additional whole-span comparisons "
            f"and {sum(v.get('special_policy_cases', 0) for v in inv['bundled'].values()):,} special-token policy checks.",
        ]
        forms = [row["hangul_forms"] for row in references if row.get("hangul_forms")]
        if forms:
            lines.append(
                f"Of those raw counts, {sum(forms):,} check the same Hangul forms across "
                f"{len(forms)} configurations and {tested - sum(forms):,} cover other inputs."
            )
        segments = [
            r["segmentation_cases"] for r in references if r.get("segmentation_cases")
        ]
        if segments:
            lines.append(
                f"Separate segmentation checks covered {sum(segments):,} inputs "
                f"across {len(segments)} configurations."
            )
        pairs = sum(
            row["operations"]["status"] == "passed"
            and "rerank_pair" in row["operations"].get("operations", [])
            for row in inv["identifiers"].values()
        )
        if pairs:
            lines.append(
                f"Each of {pairs} reranking routes processed one Korean query–document pair."
            )
        if budgets := inv.get("budgets"):
            passed = [row for row in budgets.values() if row["status"] == "passed"]
            checks = sum(row["fit_cases"] for row in passed)
            lines.append(
                f"Budget consistency passed on {len(passed)}/{len(budgets)} representative "
                f"routes ({checks:,} comparisons against the local full count). "
                f"Incremental recount matched fresh text on {sum(r.get('recount_cases', 0) for r in passed):,} revisions."
            )
    contracts = evidence.get("contracts", {}).get("results", {})
    if any(name in contracts for name in PROCESSOR_CHECKS):
        lines += [
            "",
            "## Processor comparisons",
            "",
            "| Processor | Result | Images | Videos | Audio | PDFs | Requests | Expected errors |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name in PROCESSOR_CHECKS:
            row = contracts.get(name, {})
            counts = " | ".join(
                str(row.get(k, "–"))
                for k in ("images", "videos", "audio", "pdfs", "requests", "rejections")
            )
            lines.append(f"| {name} | {row.get('status', 'unrecorded')} | {counts} |")
    if "packages" in evidence:
        lines += [
            "",
            "## Package consumers",
            "",
            "| Consumer | Clean result | Shared cases passed | Of which, expected errors |",
            "| --- | --- | ---: | ---: |",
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
            rejected = sum(
                x["status"] == "passed" and "expected_error" in x
                for x in cases.values()
            )
            lines.append(f"| {name} | {clean} | {count} | {rejected} |")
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
        ]
        raw = defaultdict(list)
        for _, row in ok:
            if "local_quality" in row and "pairs" in row:
                raw[row["local_quality"]].extend(row["pairs"].values())
        if raw:
            lines += [
                "Local quality describes the raw tokenizer. Hosted preprocessing can change the observed count. "
                "The relative cutoff allows one token at 500 observed tokens. WAPE divides total absolute error by total observed tokens.",
                "",
                "| Raw quality | Equal | Within one | Within 0.2% | WAPE |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            for quality, pairs in sorted(raw.items()):
                stats = agreement(pairs)
                rate = "n/a" if stats["wape"] is None else f"{stats['wape']:.3%}"
                lines.append(
                    f"| {quality} | {stats['matches']}/{len(pairs)} | {stats['within_one']}/{len(pairs)} | "
                    f"{stats['within_0_2_percent']}/{stats['positive_observations']} | {rate} |"
                )
            lines.append("")
        lines += [
            "| Largest undercounts | Equal totals | Maximum undercount |",
            "| --- | ---: | ---: |",
        ]
        for m, r in sorted(ok, key=lambda row: -row[1]["summary"]["under_max"])[:5]:
            s = r["summary"]
            lines.append(f"| {m} | {s['matches']}/{s['n']} | {s['under_max']} |")
        groups = defaultdict(list)
        for row in closed.get("usage_recordings", {}).get("records", []):
            groups[(row["model"], row["kind"])].append(row["error"])
        if groups:
            lines += [
                "",
                "Public recordings compare raw text, routed chat requests and visible replies separately. Reply counts may include hidden delimiters.",
                "",
            ]
            for (model, kind), errors in sorted(groups.items()):
                label = {
                    "single_input": "single-user inputs",
                    "routed_input": "OpenRouter chat requests",
                    "reply": "visible replies",
                }[kind]
                lines.append(
                    f"- `{model}` {label} matched {errors.count(0)}/{len(errors)}. Local minus recorded ranged from {min(errors)} to {max(errors)} tokens."
                )
        for key, label in [
            ("router_inputs", "OpenRouter"),
            ("direct_inputs", "Direct API"),
        ]:
            routes = closed.get("usage_recordings", {}).get(key, [])
            if not routes:
                continue
            lines.extend(
                [
                    "",
                    f"{label} recordings from selected requests. These include overlapping prompts.",
                    "",
                    "| Endpoint | Matches | Undercounts | Local minus recorded |",
                    "| --- | ---: | ---: | ---: |",
                ]
            )
            for endpoint in sorted({r["endpoint"] for r in routes}):
                errors = [r["error"] for r in routes if r["endpoint"] == endpoint]
                lines.append(
                    f"| `{endpoint}` | {errors.count(0)}/{len(errors)} | {sum(v < 0 for v in errors)} | {min(errors)} to {max(errors)} |"
                )
            processed = [r for r in routes if r.get("processed") is not None]
            if processed:
                hits = sum(r["processed"] == r["observed"] for r in processed)
                lines.extend(
                    [
                        "",
                        f"On the embedding subset with a pinned checkpoint, its default single-input postprocessor matched {hits}/{len(processed)}. "
                        "This is a separate diagnostic on one shared text. Raw counts exclude automatic markers.",
                    ]
                )
        examples = closed.get("usage_recordings", {}).get("complex_inputs", [])
        if examples:
            lines.extend(
                [
                    "",
                    "Selected public request regressions. The total rows include matched Gemini bodies on different services. Media rows compare one component only.",
                    "",
                    "| Route | Compared field | Matches | Local minus recorded |",
                    "| --- | --- | ---: | ---: |",
                ]
            )
            groups = defaultdict(list)
            for row in examples:
                groups[row["route"], row["field"]].append(row["error"])
            for (route, field), errors in sorted(groups.items()):
                lines.append(
                    f"| `{route}` | `{field}` | {errors.count(0)}/{len(errors)} | {min(errors)} to {max(errors)} |"
                )
        holdout = closed.get("source_holdout", {}).get("records", [])
        if holdout:
            lines.extend(
                [
                    "",
                    f"The public Messages regression set matched {sum(r['error'] == 0 for r in holdout)}/{len(holdout)} complete requests.",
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
                r"(?:/private)?/var/folders/[^/]+/[^/]+/T/tocolo-consumer-[^/]+",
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
    check = sub.add_parser(
        "check", help="Check a complete release receipt against this checkout"
    )
    check.add_argument("evidence", type=Path)
    exp = sub.add_parser("export")
    exp.add_argument("evidence", type=Path)
    exp.add_argument("destination", type=Path)
    mon = sub.add_parser("month")
    mon.add_argument("directory", type=Path)
    mon.add_argument("month")
    a = parser.parse_args()
    if a.mode == "check":
        try:
            run, evidence = read_run(a.evidence)
            check_release(run, evidence)
        except (
            AssertionError,
            KeyError,
            TypeError,
            IndexError,
            ValueError,
            OSError,
            EOFError,
        ) as exc:
            raise SystemExit(f"Release check failed: {exc}") from exc
        print(f"Release evidence matches clean commit {run['source']['commit']}")
        raise SystemExit(0)
    if a.mode == "export":
        export_run(a.evidence, a.destination)
        raise SystemExit(0)
    print(
        release(a.evidence)
        if a.mode == "release"
        else json.dumps(monthly(a.directory, a.month), indent=2)
    )
