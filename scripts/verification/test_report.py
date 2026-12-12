"""Offline checks for false positives in the release decision."""

import unittest
from unittest.mock import patch

from common import BUDGET_MODELS, BUNDLED_MODELS, check_usage_replay, outcome
from run import findings
from report import LANES, MUTATIONS, PROCESSOR_CHECKS, PROOF, check_release, release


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
        self.data["prepare"]["pins"] = {"hash": {}}
        for name in ("inventory", "inventory-hf"):
            self.data[name]["results"] = {
                "identifiers": {
                    "model": {
                        k: {"status": "passed"}
                        for k in ("metadata", "empty", "provisioned", "operations")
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
                "pins": {"origin": {}},
                "configs": [
                    {
                        "origins": ["origin"],
                        "corrupt": {"status": "passed", "trials": ["length", "digest"]},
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
            "public_diagnostics": {"provider": {}},
            "declared_routes": 1,
            "source_holdout": {"records": [{}]},
            "usage_recordings": {
                "direct_inputs": [
                    {
                        "recording_sha256": endpoint,
                        "wire_sha256": endpoint,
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
            name: {"test_summaries": ["test result: ok. 1 passed"]}
            for name in (
                "default",
                "debug",
                "release",
                "hf-release",
                "crate_consumer",
                "fresh_consumer",
            )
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
        self.enterContext(
            patch("report.operation_cases", return_value=[{"id": "example"}])
        )
        self.enterContext(
            patch(
                "report.read",
                side_effect=lambda path: (
                    [{"id": "model"}]
                    if path.name == "models.json"
                    else [{"file": "router-" + k, "sha256": k} for k in ("a", "b")]
                    + [
                        {"file": "direct-" + k, "sha256": k}
                        for k in (
                            "embeddings",
                            "generateContent",
                            "messages",
                            "responses",
                        )
                    ]
                    if path.name == "references.json"
                    else {"origin": {"sha256": "hash"}}
                ),
            )
        )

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
            {"model": "unknown"},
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

    def test_processor_table_separates_counts_from_errors(self):
        evidence = {"contracts": self.data["contracts"]}
        evidence["contracts"]["results"]["voyage.processor"].update(
            images=14, videos=42, rejections=8
        )
        with patch("report.read_run", return_value=(self.run_info, evidence)):
            self.assertIn(
                "| voyage.processor | passed | 14 | 42 | – | – | 8 |", release(None)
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

    def test_unchecked_exact_config(self):
        self.data["inventory-hf"]["results"]["configs"][0]["oracle"]["status"] = (
            "regression_only"
        )
        with self.assertRaisesRegex(AssertionError, "missing independent"):
            self.check()
