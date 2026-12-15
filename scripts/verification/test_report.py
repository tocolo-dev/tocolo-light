"""Offline checks for false positives in the release decision."""

import unittest
from unittest.mock import patch

from accuracy import diagnostic_summary, observed_digest
from common import (
    BUDGET_MODELS,
    BUNDLED_MODELS,
    PIN_FIELDS,
    RELATION_MODELS,
    check_usage_replay,
    outcome,
)
from holdout import holdout_regressions
from report import LANES, MUTATIONS, PROCESSOR_CHECKS, PROOF, check_release, release
from run import findings


class ReleaseCheck(unittest.TestCase):
    def setUp(self):
        source = {"commit": "abc", "content_sha256": "123", "dirty": False}
        self.run_info = {
            "run_id": "fixture",
            "platform": "test",
            "source": source,
            "source_at_end": source.copy(),
            "stable_source": True,
            "requested": list(LANES),
            "verdict": "passed",
            "lanes": {
                k: {"status": "passed", "seconds": 1, "findings": []} for k in LANES
            },
        }
        self.data = {k: {"status": "passed"} for k in LANES}
        self.data["prepare"].update(
            provisioning={"status": "passed"},
            pins={"hash": {"status": "passed"}},
            references={
                "distinct_inputs": 2,
                "routes": {"provider": {
                    "status": "passed", "observations": 2,
                    "observed_sha256": observed_digest({"one": 9, "two": 11}),
                }},
            },
        )
        for name in ("inventory", "inventory-hf", "contracts", "closed", "performance"):
            self.data[name]["library_sha256"] = (
                "b" if name == "inventory-hf" else "a"
            ) * 64
            self.data[name]["features"] = "cli,ffi,parallel" + (
                ",hf-tokenizers" if name == "inventory-hf" else ""
            )
        for name in ("inventory", "inventory-hf"):
            self.data[name]["results"] = {
                "catalog": {"status": "passed"},
                "manifest": {"status": "passed"},
                "identifiers": {
                    "model": {
                        "metadata": {"status": "passed"},
                        "empty": {"status": "passed"},
                        "provisioned": {"status": "passed"},
                        "operations": {
                            "status": "passed",
                            "operations": ["rerank_pair"],
                        },
                    }
                },
                "bundled": {
                    k: {
                        "status": "passed",
                        "counts": 1,
                        "span_lists": 1,
                        "special_policy_cases": 1,
                    }
                    for k in BUNDLED_MODELS
                },
                "pins": {"origin": {"status": "passed"}},
                "configs": [
                    {
                        "origins": ["origin"],
                        "key": dict.fromkeys(PIN_FIELDS) | {"sha256": "hash"},
                        "corrupt": {
                            "status": "passed",
                            "trials": ["wrong length", "wrong hash at correct length"],
                        },
                        "requires_independent_reference": True,
                        "oracle": {"status": "passed", "counts": 1},
                    }
                ],
                "budgets": {
                    k: {"status": "passed", "fit_cases": 3, "recount_cases": 10}
                    for k in (*BUDGET_MODELS, "model")
                },
            }
        self.data["closed"]["results"] = {
            "distinct_diagnostic_texts": 2,
            "public_diagnostics": {
                "provider": {
                    "status": "passed",
                    "observed": {"route": "test"},
                    "baseline_method": "reference",
                    "local_quality": "estimate",
                    "pairs": {"one": [9,9], "two": [10,11]},
                    **diagnostic_summary({"one": [9,9], "two": [10,11]}, {"one":9,"two":10}),
                },
            },
            "declared_routes": 1,
            "source_holdout": {
                "status": "passed",
                "regressions": [],
                "records": [
                    {
                        "request_sha256": "held",
                        "file": "anthropic-test_prefill.yaml",
                        "source": "public",
                        "input_tokens": 16,
                        "local_tokens": 16,
                        "error": 0,
                    }
                ],
            },
            "anthropic_requests": {"status": "passed", "distinct_responses": 1},
            "usage_recordings": {
                "direct_inputs": [
                    {
                        "recording_sha256": endpoint,
                        "wire_sha256": endpoint,
                        "model": "example",
                        "endpoint": endpoint,
                        "error": 0,
                        "observed": 4,
                        "local": 4,
                        "local_quality": "exact"
                        if endpoint == "embeddings"
                        else "estimate",
                    }
                    for endpoint in (
                        "embeddings",
                        "generateContent",
                        "messages",
                        "responses",
                    )
                ],
                "router_inputs": [
                    {
                        "recording_sha256": digest,
                        "wire_sha256": digest,
                        "endpoint": endpoint,
                        "error": -2,
                        "observed": 4,
                        "local": 2,
                        "model": "BAAI/bge-m3"
                        if endpoint == "embeddings"
                        else "gpt-4o",
                        "raw": 0,
                        "processed": 2 if endpoint == "embeddings" else None,
                    }
                    for digest, endpoint in (
                        ("a", "embeddings"),
                        ("b", "chat/completions"),
                    )
                ],
                "records": (
                    [{"model": "amazon.nova-lite-v1:0", "kind": "single_input"}] * 4
                    + [{"model": "amazon.nova-lite-v1:0", "kind": "reply"}] * 4
                    + [{"model": "grok-4.3", "kind": "reply"}] * 2
                    + [{"model": "grok-4.3", "kind": "routed_input"}]
                    + [{"model": "amazon.nova-pro-v1:0", "kind": "routed_input"}]
                ),
            },
        }
        self.data["rust"] = {
            name: {"status": "passed", "test_summaries": ["test result: ok. 1 passed"]}
            for name in (
                "default",
                "debug",
                "release",
                "hf-release",
                "crate_consumer",
                "fresh_consumer",
            )
        }
        self.data["rust"].update(
            {
                k: {"status": "passed"}
                for k in (
                    "format",
                    "clippy",
                    "hf-clippy",
                    "minimal",
                    "native-spm",
                    "wasm",
                    "wasm-slim",
                    "crate",
                )
            }
        )
        self.data["rust"]["verification"] = {
            "status": "passed",
            "test_summaries": ["Ran 1 test in 0.001s", "OK"],
        }
        self.data["proof"].update(
            harness=PROOF, summary="1 successfully verified harnesses"
        )
        self.data["performance"]["results"] = {
            "median_trials": 1,
            "rows": {"model": {}},
            "prefix_checks": {"model": {}},
        }
        contracts = {
            k: {"status": "passed"}
            for k in (
                "example",
                "catalog.routes",
                "wordpiece.whole-words",
                "sampling.hard-admission",
                "gemini.sdk",
                *("relations." + model for model in RELATION_MODELS),
                "relations.qwen-max",
            )
        }
        for name, metrics in PROCESSOR_CHECKS.items():
            contracts[name] = {"status": "passed", **dict.fromkeys(metrics, 1)}
        contracts["catalog.routes"]["identifiers"] = 1
        self.data["contracts"]["results"] = contracts
        self.data["mutations"] = {
            name: dict(
                original_passed=True,
                specific_failure_detected=True,
                restored_passed=True,
            )
            for name, *_ in MUTATIONS
        }
        self.data["packages"] = {
            name: {"status": "passed", "cases": {"example": {"status": "passed"}}}
            for name in (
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
            )
        }
        self.enterContext(patch("report.source_identity", return_value=source.copy()))
        self.operation = {"id": "example", "model": "model", "payload": {"op": "text"}}
        self.enterContext(
            patch("report.operation_cases", return_value=[self.operation])
        )
        usage = self.data["closed"]["results"]["usage_recordings"]
        recordings = [
            {
                "file": prefix + "-" + row["recording_sha256"],
                "sha256": row["recording_sha256"],
                "expect": {k: row[k] for k in ("model", "endpoint", "observed")},
            }
            for prefix in ("router", "direct")
            for row in usage[prefix + "_inputs"]
        ]
        # Distinguish observations from the same model and request kind.
        for index, item in enumerate(usage["records"]):
            source = f"usage-{index}"
            usage["records"][index] = dict(
                item, source=source, observed=27, local=24, error=-3
            )
            recordings.append({
                "file": source,
                "url": source,
                "model": item["model"],
                "observations": {item["kind"]: 27},
            })
        recordings.append({
            "file": "anthropic-test_prefill.yaml",
            "url": "public",
            "input_tokens_by_request": {"held": 16},
        })
        files = {
            "models.json": [
                {
                    "id": "model",
                    "artifact": "origin",
                    "backend": "artifact",
                    "task": "reranking",
                }
            ],
            "artifacts.json": {"origin": {"sha256": "hash"}},
            "hosted_probe_sources.json": {"routes": {"provider": {"route": "test"}}},
            "hosted-probe-results.json": {
                "prompts": ["one", "two"],
                "tokens_by_method": {"reference":[9,10]},
                "models": {"provider": {"method": "reference", "measured": {"n": 2}}},
            },
            "holdout-baseline.json": {"held": 3},
            "anthropic_chat.json": [{}],
            "references.json": recordings,
        }
        examples = []
        for route, count in (("vertex", 9), ("developer", 10), ("messages", 8)):
            sample = {"index": 0, "field": "total", "observed": count, "requires": ["text"]}
            breakdown = dict(
                text=9, framing=0, tools=0, response_format=0,
                images=0, pdf=0, audio=0, video=0,
            )
            if route == "messages":
                sample["max_error"] = 1
                sample["requires"].append("pdf")
                breakdown.update(text=7, pdf=2)
            else:
                sample.update(pair="same", wire_sha256="body", local_baseline=9)
            files["references.json"].append({
                "file": "request-" + route,
                "sha256": route,
                "route": route,
                "model": "model",
                "samples": [sample],
            })
            examples.append({
                "recording_sha256": route, "index": 0, "wire_sha256": "body",
                "route": route, "model": "model", "field": "total",
                "quality": "estimate", "local": 9, "observed": count, "error": 9 - count,
                "local_total": 9, "breakdown": breakdown,
            })
        self.data["closed"]["results"]["usage_recordings"]["complex_inputs"] = examples
        self.enterContext(patch("report.read", side_effect=lambda p: files[p.name]))

    def check(self):
        check_release(self.run_info, self.data)

    def test_complete(self):
        self.check()

    def test_incomplete_or_inconsistent_router_replay(self):
        routes = self.data["closed"]["results"]["usage_recordings"]["router_inputs"]
        for field in ("error", "wire_sha256", "recording_sha256"):
            with (
                self.subTest(field=field),
                patch.dict(routes[0], {field: 0 if field == "error" else "b"}),
                self.assertRaisesRegex(AssertionError, "OpenRouter request replay"),
            ):
                self.check()
        routes.pop()
        with self.assertRaisesRegex(AssertionError, "OpenRouter request replay"):
            self.check()

    def test_local_embedding_processor_must_match_even_if_host_differs(self):
        row = self.data["closed"]["results"]["usage_recordings"]["router_inputs"][0]
        self.assertNotEqual(row["processed"], row["observed"])
        self.check()
        for changed in (
            {"local": 1, "error": -3},
            {"processed": None},
            {"raw": 1},
        ):
            with (
                patch.dict(row, changed),
                self.assertRaisesRegex(AssertionError, "embedding processor replay"),
            ):
                self.check()

    def test_direct_api_replay_requires_each_pin_and_exact_embedding_totals(self):
        rows = self.data["closed"]["results"]["usage_recordings"]["direct_inputs"]
        for changes in ({"local_quality": "estimate"}, {"local": 3, "error": -1}):
            with (
                patch.dict(rows[0], changes),
                self.assertRaisesRegex(AssertionError, "embedding receipt regression"),
            ):
                self.check()
        rows.pop()
        with self.assertRaisesRegex(AssertionError, "direct request replay"):
            self.check()

    def test_complex_replay_requires_complete_comparable_evidence(self):
        rows = self.data["closed"]["results"]["usage_recordings"]["complex_inputs"]
        for index, change in [
            (0, {"wire_sha256": "other"}),
            (1, {"local": 10, "error": 0}),
            (1, {"quality": "exact"}),
            (2, {"observed": 9, "error": 0}),
            (2, {"local": 10, "error": 2}),
            (2, {"field": "images"}),
            (2, {"index": 1}),
            (2, {"local": 9.0}),
            (2, {"local_total": 10}),
            (2, {"breakdown": dict(rows[2]["breakdown"], text=7.0)}),
            (2, {"breakdown": dict(rows[2]["breakdown"], framing=True, text=6)}),
            (2, {"breakdown": dict(rows[2]["breakdown"], pdf=0, text=9)}),
            # Dropping the PDF still leaves an error of one token.
            (2, {"breakdown": dict(rows[2]["breakdown"], pdf=0),
                 "local": 7, "local_total": 7, "error": -1}),
        ]:
            with self.subTest(change=change), patch.dict(rows[index], change):
                with self.assertRaises(AssertionError):
                    self.check()
        rows.pop()
        with self.assertRaisesRegex(AssertionError, "missing request-"):
            self.check()

    def test_equal_estimates_alone_do_not_validate_gemini_pairs(self):
        rows = self.data["closed"]["results"]["usage_recordings"]["complex_inputs"]
        for row in rows[:2]:
            row["breakdown"]["text"] = 2_000_000
            row["local"] = row["local_total"] = 2_000_000
            row["error"] = row["local"] - row["observed"]
        with self.assertRaisesRegex(AssertionError, "local baseline"):
            self.check()

    def test_only_the_selected_component_is_scored_for_media(self):
        from report import ROOT, read

        pins = read(ROOT / "verification/references.json")
        replay = self.data["closed"]["results"]["usage_recordings"]
        row = replay["complex_inputs"][0]
        sample = {"index": 1, "field": "pdf", "requires": ["text", "pdf"],
                  "observed": 520, "max_error": 0}
        pin = next(p for p in pins if p["file"] == "request-vertex")
        pin["samples"].append(sample)
        breakdown = dict(row["breakdown"], text=24, tools=25, pdf=520)
        item = dict(row, index=1, field="pdf", local=520, observed=520,
                    error=0, local_total=569, breakdown=breakdown)
        replay["complex_inputs"].append(item)
        self.check()
        for change in [
            dict(breakdown, pdf=519, text=25),
            dict(breakdown, pdf=0, images=520),
            dict(breakdown, images=-1, text=25),
        ]:
            with (
                self.subTest(change=change),
                patch.dict(item, breakdown=change),
                self.assertRaises(AssertionError),
            ):
                self.check()

    def test_route_and_embedding_model_are_tied_to_each_recording(self):
        replay = self.data["closed"]["results"]["usage_recordings"]
        router = replay["router_inputs"][0]
        with (
            patch.dict(router, model="mistral-embed", processed=None),
            self.assertRaisesRegex(AssertionError, "OpenRouter request replay"),
        ):
            self.check()
        direct = replay["direct_inputs"]
        # Keep the same endpoint histogram but swap two identities.
        with (
            patch.dict(direct[0], endpoint="responses", local_quality="estimate"),
            patch.dict(direct[3], endpoint="embeddings", local_quality="exact"),
            self.assertRaisesRegex(AssertionError, "direct request replay"),
        ):
            self.check()

    def test_usage_records_cannot_gain_matches_by_changing_error_or_source(self):
        records = self.data["closed"]["results"]["usage_recordings"]["records"]
        for change in [
            {"source": records[1]["source"]},
            {"error": 0},
            {"observed": 24, "error": 0},
            {"local": 24.0},
        ]:
            with (
                self.subTest(change=change),
                patch.dict(records[0], change),
                self.assertRaisesRegex(AssertionError, "Nova or Grok"),
            ):
                self.check()

    def test_embedding_regression_also_fails_the_standalone_closed_lane(self):
        from report import ROOT, read

        recordings = read(ROOT / "verification/references.json")
        rows = self.data["closed"]["results"]["usage_recordings"]

        def problems():
            return list(findings(outcome(lambda: check_usage_replay(rows, recordings))))

        self.assertEqual(problems(), [])
        for changes in (
            {"local_quality": "estimate"},
            {"local": 3, "error": -1},
            {"local": 4.0},
        ):
            with (
                self.subTest(changes=changes),
                patch.dict(rows["direct_inputs"][0], changes),
            ):
                self.assertEqual(problems()[0]["status"], "failed")

    def test_missing_grok_recording(self):
        self.data["closed"]["results"]["usage_recordings"]["records"].pop()
        with self.assertRaisesRegex(AssertionError, "incomplete Nova or Grok"):
            self.check()

    def test_setup_alone_is_not_a_release(self):
        self.run_info["lanes"] = {"prepare": self.run_info["lanes"]["prepare"]}
        with patch("report.read_run", return_value=(self.run_info, {"prepare": {}})):
            self.assertIn("did not cover the full release", release(None))
        with self.assertRaisesRegex(AssertionError, "missing release checks"):
            self.check()

    def test_incomplete_inventory(self):
        inv = self.data["inventory"]["results"]
        for section, key, message in [
            (inv["identifiers"]["model"], "operations", "missing operations"),
            (inv["bundled"], BUNDLED_MODELS[0], "missing bundled spans"),
            (
                inv["bundled"][BUNDLED_MODELS[0]],
                "special_policy_cases",
                "missing special-token checks",
            ),
            (inv["budgets"], "model", "missing budget comparisons"),
            (inv["budgets"]["model"], "recount_cases", "missing budget comparisons"),
        ]:
            with self.subTest(key=key), patch.dict(section):
                del section[key]
                with self.assertRaisesRegex(AssertionError, message):
                    self.check()

    def test_cannot_count_the_same_build_twice(self):
        self.data["inventory-hf"]["library_sha256"] = self.data["inventory"][
            "library_sha256"
        ]
        with self.assertRaisesRegex(AssertionError, "repeated native build"):
            self.check()

    def test_native_checks_use_the_inventory_build(self):
        hf = self.data["inventory-hf"]
        for lane in ("contracts", "closed", "performance"):
            for field, value in [
                ("features", hf["features"]),
                ("library_sha256", hf["library_sha256"]),
                ("library_sha256", "c" * 64),
                ("features", None),
                ("library_sha256", None),
            ]:
                with (
                    self.subTest(lane=lane, field=field, value=value),
                    patch.dict(self.data[lane]),
                ):
                    if value is None:
                        del self.data[lane][field]
                    else:
                        self.data[lane][field] = value
                    with self.assertRaisesRegex(AssertionError, lane):
                        self.check()

    def test_native_inventory_requires_a_digest_and_the_right_features(self):
        for lane in ("inventory", "inventory-hf"):
            for invalid in (
                {"features": "cli"},
                {"library_sha256": None},
                {"library_sha256": "invalid"},
            ):
                with (
                    self.subTest(lane=lane, invalid=invalid),
                    patch.dict(self.data[lane], invalid),
                    self.assertRaisesRegex(AssertionError, lane),
                ):
                    self.check()

    def test_exact_config_cannot_opt_out_of_comparison(self):
        group = self.data["inventory"]["results"]["configs"][0]
        group.update(
            requires_independent_reference=False,
            oracle={"status": "regression_only", "counts": 1},
        )
        with self.assertRaisesRegex(AssertionError, "missing independent"):
            self.check()

    def test_missing_advertised_operations(self):
        self.data["inventory"]["results"]["identifiers"]["model"]["operations"][
            "operations"
        ].clear()
        with self.assertRaisesRegex(AssertionError, "missing operations"):
            self.check()

    def test_malformed_inventory_configuration(self):
        inv = self.data["inventory"]["results"]
        with (
            patch.dict(inv["configs"][0]["key"], {"format": "unknown"}),
            self.assertRaisesRegex(AssertionError, "configuration mismatch"),
        ):
            self.check()
        inv["pins"]["origin"].clear()
        with self.assertRaisesRegex(AssertionError, "pin"):
            self.check()

    def test_messages_worker_flags_the_historical_prefill_error(self):
        from report import ROOT, read

        rows = self.data["closed"]["results"]["source_holdout"]["records"]
        baseline = read(ROOT / "tests/fixtures/contracts/holdout-baseline.json")
        recordings = read(ROOT / "verification/references.json")
        self.assertEqual(holdout_regressions(rows, baseline, recordings), [])
        rows[0].update(local_tokens=19, error=3)
        self.assertEqual(holdout_regressions(rows, baseline, recordings), ["held"])

    def test_messages_replay_rejects_stale_or_inconsistent_counts(self):
        holdout = self.data["closed"]["results"]["source_holdout"]
        row = holdout["records"][0]
        for change in (
            {"local_tokens": 19, "error": 3},  # The original prefill discrepancy.
            {"local_tokens": 19},
            {"input_tokens": 19, "local_tokens": 19},
            {"local_tokens": 16.0},
            {"input_tokens": 16.0},
            {"error": False},
            {"source": "other"},
            {"file": "other"},
        ):
            with (
                self.subTest(change=change),
                patch.dict(row, change),
                self.assertRaisesRegex(AssertionError, "Messages replay"),
            ):
                self.check()
        holdout["regressions"].append("held")
        with self.assertRaisesRegex(AssertionError, "Messages replay"):
            self.check()

    def test_both_diagnostic_passes_can_drop_the_same_input(self):
        self.data["prepare"]["references"]["routes"]["provider"]["observations"] = 1
        row = self.data["closed"]["results"]["public_diagnostics"]["provider"]
        for counts in (row["summary"], row["workloads"]["multilingual and symbols"]):
            counts.update(n=1, matches=0)
        with self.assertRaisesRegex(AssertionError, "provider replay"):
            self.check()

    def test_provider_counts_reconcile_with_workloads_and_source(self):
        closed = self.data["closed"]["results"]
        row = closed["public_diagnostics"]["provider"]
        for target, change in (
            (closed, {"distinct_diagnostic_texts": 1}),
            (row, {"observed": {"route": "other"}}),
            (row, {"baseline_method": "other"}),
            (row, {"p95_regressions": ["test"]}),
            (row, {"workloads": {}}),
            (row, {"workloads": None}),
            (row, {"summary": None}),
            (row["summary"], {"matches": 3}),
            (row["summary"], {"matches": True}),
            (row["summary"], {"within_0_2_percent": 2}),
            (row["summary"], {"wape": 0.0}),
            (row["pairs"], {"one": [9.0,9]}),
            (row["pairs"], {"one": [9,10]}),
            (row["pairs"], {"two": [11,11]}),
            (row, {"local_quality": "verified"}),
            (row, {"changes": [{"prompt":"one"}]}),
            (row["workloads"]["multilingual and symbols"], {"matches": 0}),
            (row["workloads"]["multilingual and symbols"], {"under_max": 2}),
        ):
            with (
                self.subTest(change=change),
                patch.dict(target, change),
                self.assertRaisesRegex(AssertionError, "provider replay"),
            ):
                self.check()

    def test_incomplete_provider_diagnostics(self):
        closed = self.data["closed"]["results"]
        with (
            patch.dict(closed["public_diagnostics"]["provider"]["summary"], {"n": 0}),
            self.assertRaisesRegex(AssertionError, "provider replay"),
        ):
            self.check()
        closed["source_holdout"]["records"][0]["request_sha256"] = "other"
        with self.assertRaisesRegex(AssertionError, "Messages replay"):
            self.check()

    def test_missing_rust_step_or_empty_verification_discovery(self):
        rust = self.data["rust"]
        for lines in (
            ["Ran 0 tests in 0.00s", "OK"],
            ["Ran 2 tests in 0.01s", "OK (skipped=2)"],
        ):
            with (
                patch.dict(rust["verification"], {"test_summaries": lines}),
                self.assertRaisesRegex(
                    AssertionError, "incomplete Python verification tests"
                ),
            ):
                self.check()
        for step in ("wasm", "native-spm"):
            with self.subTest(step=step), patch.dict(rust):
                del rust[step]
                with self.assertRaisesRegex(AssertionError, f"missing Rust check {step}"):
                    self.check()

    def test_stale_checkout(self):
        for field, replacement in [
            ("commit", "old"),
            ("content_sha256", "stale"),
            ("dirty", True),
        ]:
            with (
                self.subTest(field=field),
                patch(
                    "report.source_identity",
                    return_value={**self.run_info["source"], field: replacement},
                ),
                self.assertRaisesRegex(AssertionError, "does not match"),
            ):
                self.check()

    def test_nested_failure(self):
        self.data["packages"]["ruby"]["cases"]["example"]["status"] = "failed"
        with self.assertRaisesRegex(AssertionError, "packages"):
            self.check()

    def test_managed_packages_cannot_be_skipped(self):
        for name in ("jvm", "jvm-jna", "dotnet"):
            with self.subTest(name=name):
                record = self.data["packages"].pop(name)
                with self.assertRaisesRegex(
                    AssertionError, "missing package consumers"
                ):
                    self.check()
                self.data["packages"][name] = record

    def test_success_cannot_be_replaced_by_rejection(self):
        row = self.data["packages"]["ruby"]["cases"]["example"]
        row["expected_error"] = "unexpected"
        with self.assertRaisesRegex(AssertionError, "ruby example package rejection"):
            self.check()

    def test_pdf_feature_rejection_only_for_wasm(self):
        self.operation.update(payload={"op": "openai_responses"}, requires_pdf=True)
        for package in ("tocolo-wasm", "tocolo-wasm-slim"):
            row = self.data["packages"][package]["cases"]["example"]
            row["expected_error"] = "PDF inspection requires"
        self.check()
        for reason in ("bundled", None):
            with self.subTest(reason=reason):
                if reason:
                    row["expected_error"] = reason
                else:
                    del row["expected_error"]
                with self.assertRaisesRegex(
                    AssertionError, "wasm-slim example package rejection"
                ):
                    self.check()

    def test_missing_case(self):
        self.data["packages"]["swift"]["cases"].clear()
        with self.assertRaisesRegex(AssertionError, "swift"):
            self.check()

    def test_empty_rust_suite(self):
        self.data["rust"]["release"]["test_summaries"] = ["test result: ok. 0 passed"]
        with self.assertRaisesRegex(AssertionError, "no Rust tests"):
            self.check()

    def test_fresh_consumer_cannot_be_replaced_by_locked_crate(self):
        del self.data["rust"]["fresh_consumer"]
        with self.assertRaisesRegex(AssertionError, "fresh_consumer"):
            self.check()

    def test_missing_reference(self):
        del self.data["contracts"]["results"]["gemini.sdk"]
        with self.assertRaisesRegex(AssertionError, "contracts"):
            self.check()

    def test_release_requires_opt_in_korean_embedding(self):
        del self.data["contracts"]["results"][
            "relations.kakaocorp/kanana-2-3b-embedding"
        ]
        with self.assertRaisesRegex(AssertionError, "contracts"):
            self.check()

    def test_inventory_report_distinguishes_repeated_hangul_inputs_and_pairs(self):
        inv = self.data["inventory"]
        oracle = inv["results"]["configs"][0]["oracle"]
        oracle.update(hangul_forms=33_117, counts=33_398)
        with patch("report.read_run", return_value=(self.run_info, {"inventory": inv})):
            text = release(None)
            self.assertIn("33,117 check the same Hangul forms", text)
            self.assertIn("281 cover other inputs", text)
            self.assertIn("one Korean query–document pair", text)
            oracle["status"] = "failed"
            self.assertNotIn("Hangul forms", release(None))

    def test_package_table_distinguishes_expected_errors(self):
        cases = self.data["packages"]["c"]["cases"]
        cases["invalid"] = {"status": "passed", "expected_error": "bad input"}
        cases["broken"] = {"status": "failed", "error": "consumer exit 1"}
        evidence = {"packages": self.data["packages"]}
        with patch("report.read_run", return_value=(self.run_info, evidence)):
            self.assertIn("| c | failed | 2/3 | 1 |", release(None))

    def test_processor_table_separates_counts_from_errors(self):
        evidence = {"contracts": self.data["contracts"]}
        evidence["contracts"]["results"]["voyage.processor"].update(
            images=14, videos=42, rejections=8
        )
        with patch("report.read_run", return_value=(self.run_info, evidence)):
            self.assertIn(
                "| voyage.processor | passed | 14 | 42 | – | – | – | 8 |", release(None)
            )

    def test_processor_requires_each_modality(self):
        rows = self.data["contracts"]["results"]
        for name, metrics in PROCESSOR_CHECKS.items():
            for metric in metrics:
                for value in (None, 0, True):
                    with (
                        self.subTest(processor=name, metric=metric, value=value),
                        patch.dict(rows[name], {metric: value}),
                        self.assertRaisesRegex(AssertionError, f"missing {metric}"),
                    ):
                        self.check()

    def test_missing_processor(self):
        del self.data["contracts"]["results"]["voyage.processor"]
        with self.assertRaisesRegex(AssertionError, "contracts"):
            self.check()

    def test_mismatched_browser_package(self):
        self.run_info["requested"].append("browser")
        self.run_info["lanes"]["browser"] = {"status": "passed", "findings": []}
        self.data["browser"] = {"full": {"status": "passed", "archive_sha256": "wrong"}}
        self.data["packages"]["tocolo-wasm"]["digest"] = "right"
        with self.assertRaisesRegex(AssertionError, "wrong browser archive"):
            self.check()

    def test_both_builds_require_segmentation_evidence(self):
        with patch("report.SEGMENTATION_MINIMUM", {"origin": 2}):
            for key in ("inventory", "inventory-hf"):
                oracle = self.data[key]["results"]["configs"][0]["oracle"]
                for n in (None, True, 1):
                    oracle["segmentation_cases"] = n
                    with self.assertRaisesRegex(AssertionError, "missing segmentation"):
                        self.check()
                oracle["segmentation_cases"] = 2
            self.check()

    def test_korean_config_requires_every_hangul_form(self):
        with patch("report.korean_artifacts", return_value={"origin"}):
            with self.assertRaisesRegex(AssertionError, "missing Hangul forms"):
                self.check()
            for key in ("inventory", "inventory-hf"):
                group = self.data[key]["results"]["configs"][0]
                group["oracle"].update(hangul_forms=33_117, counts=33_117)
            self.check()
            group["oracle"]["hangul_forms"] -= 1
            with self.assertRaisesRegex(AssertionError, "missing Hangul forms"):
                self.check()

    def test_unchecked_exact_config(self):
        self.data["inventory-hf"]["results"]["configs"][0]["oracle"]["status"] = (
            "regression_only"
        )
        with self.assertRaisesRegex(AssertionError, "missing independent"):
            self.check()
