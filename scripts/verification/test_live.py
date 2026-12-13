"""No network or real keys. Exercise selection, cost, receipt and replay boundaries."""

import base64
import hashlib
import http.client
import json
import tempfile
import unicodedata
import unittest
import urllib.error
from decimal import Decimal
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

from scripts import validate_live as live
from scripts.verification import live_router as router


def model(remote="openai/gpt-4o", kind=router.CHAT):
    return {
        "id": remote,
        "canonical_slug": remote + "-20241201",
        "architecture": {
            "input_modalities": ["text"],
            "output_modalities": ["text" if kind == router.CHAT else "embeddings"],
        },
        "endpoints": ["/api/v1/" + kind],
        "supported_parameters": ["max_tokens", "tools"] if kind == router.CHAT else [],
        "pricing": {
            "prompt": "0.0000025",
            "completion": "0.00001" if kind == router.CHAT else "0",
        },
    }


def snapshot(*rows):
    return {
        "fetched_at": "fixture",
        router.CHAT: {"data": list(rows)},
        router.EMBED: {"data": []},
    }


def lookup(remote):
    if not remote.startswith("openrouter/"):
        return {"id": remote}
    if remote.startswith("openrouter/openai/gpt-4o"):
        return {"id": "gpt-4o"}
    raise ValueError("unknown model")


class Local:
    def __init__(self, model, cache=None):
        self.model = model

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def text(self, text):
        return {"tokens": len(text), "quality": "exact"}

    def chat_detailed(self, request):
        return {"total": 24, "quality": "estimate", "method": "chat"}

    def count_request(self, request):
        return {"total": 11, "quality": "estimate", "method": "embedding"}


class DirectCounter(Local):
    anthropic_messages_detailed = Local.chat_detailed
    gemini_request_detailed = Local.chat_detailed
    openai_responses = Local.chat_detailed


def plan(
    models="auto",
    budget="1",
    tokens=10000,
    suite="smoke",
    data=None,
    shard=1,
    shards=1,
    top_text=0,
    top_embeddings=0,
    include_free=False,
    resolver=lookup,
    cache=None,
    pool_cls=None,
):
    args = SimpleNamespace(
        provider="openrouter",
        models=models,
        suite=suite,
        budget_usd=Decimal(budget),
        budget_tokens=tokens,
        refresh=False,
        execute=False,
        cache=cache,
        shard=shard,
        shards=shards,
        top_text=top_text,
        top_embeddings=top_embeddings,
        include_free=include_free,
    )
    with patch.object(live, "catalog_snapshot", return_value=data or snapshot(model())):
        return live.plan(args, Local, resolver, pool_cls)


GOOD_KEY = {
    "limit": 1,
    "limit_remaining": 1,
    "limit_reset": None,
    "is_management_key": False,
    "include_byok_in_limit": True,
}


def usage(count=20, cost="0.00003", provider="example"):
    return {
        "model": "openai/gpt-4o",
        "provider": provider,
        "choices": [{"message": {"content": "keep out"}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": count, "completion_tokens": 1, "cost": cost},
    }


class NativeCounts(unittest.TestCase):
    services: ClassVar = {
        "openai": (
            "gpt-5-mini",
            "https://api.openai.com/v1/responses/input_tokens",
            {"object": "response.input_tokens", "input_tokens": 21},
            {"Authorization": "Bearer example-key"},
        ),
        "anthropic": (
            "claude-sonnet-4-6",
            "https://api.anthropic.com/v1/messages/count_tokens",
            {"input_tokens": 21},
            {"x-api-key": "example-key", "anthropic-version": "2023-06-01"},
        ),
        "gemini": (
            "gemini-3.8-flash",
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:countTokens",
            {"totalTokens": 21},
            {"x-goog-api-key": "example-key"},
        ),
    }

    def collect(self, service, suite, response=None):
        name, url, default, headers = self.services[service]
        info = {
            "id": name,
            "provider": "google" if service == "gemini" else service,
            "task": "generation",
        }
        args = SimpleNamespace(
            provider=service,
            models=name,
            suite=suite,
            budget_usd=Decimal(0),
            budget_tokens=100_000,
            cache=None,
        )
        with patch.object(
            live, "http_json", return_value=default if response is None else response
        ) as post:
            report, routes = live.plan(args, DirectCounter, {name: info}.__getitem__)
            post.assert_not_called()
            journal = StringIO()
            live.run_probes(report, routes, "example-key", journal)
            self.assertNotIn("example-key", journal.getvalue())
            self.assertNotIn("example-key", json.dumps(report))
            self.assertNotIn("base64,", journal.getvalue())
            rows = live.validated_results(report)
            self.assertEqual(len(rows), len(live.SUITES[suite]))
            for row, call in zip(rows, post.call_args_list, strict=True):
                address, wire, actual = call.args
                self.assertEqual(address, url)
                expected = dict(headers)
                if row["probe"].endswith("_beta"):
                    expected["anthropic-beta"] = "interleaved-thinking-2025-05-14"
                self.assertEqual(actual, expected)
                self.assertNotIn("betas", wire)
                self.assertNotIn("raw_tokens", row)
                self.assertEqual(row["live_tokens"], 21)
                self.assertEqual(row["endpoint"], "count")
                self.assertEqual(
                    row["request_sha256"],
                    hashlib.sha256(live.encode_body(wire)).hexdigest(),
                )
            offline = live.replay(report, None, DirectCounter)
            self.assertEqual(offline["summary"]["raw_deltas"]["cases"], 0)
            self.assertEqual(post.call_count, len(rows))
        return report

    def test_native_suites_only_reach_their_count_endpoints(self):
        for suite, services in live.direct_inputs.PROVIDERS.items():
            for provider in live.KEYS:
                with self.subTest(provider=provider, suite=suite):
                    if provider in services:
                        self.collect(provider, suite)
                    else:
                        with self.assertRaisesRegex(ValueError, "direct provider"):
                            live.plan(
                                SimpleNamespace(provider=provider, suite=suite),
                                None,
                                None,
                            )
        with self.assertRaisesRegex(ValueError, "direct count"):
            live.payload("openai", "gpt-5-mini", live.PROBES["bitmap"], router.CHAT)
        with self.assertRaisesRegex(ValueError, "unrecognized"):
            live.payload(
                "openai",
                "gpt-5-mini",
                {"name": "bitmap", "native": "pdf-detail"},
                "count",
            )

    def test_pdf_layout_changes_one_control_at_a_time(self):
        parts = [
            live.direct_inputs.request("openai", "gpt-5-mini", live.PROBES[name])[
                "input"
            ][0]["content"][-1]
            for name in live.SUITES["pdf-layout"]
        ]
        image, near, far, bar, high, low = parts
        self.assertEqual(low, {**high, "detail": "low"})
        self.assertTrue(all(p["detail"] == "high" for p in parts[:-1]))
        self.assertEqual(len({p["file_data"] for p in parts}), 5)

        def pdf(part):
            return base64.b64decode(part["file_data"].split(",")[1], validate=True)

        self.assertEqual(pdf(near).replace(b"270 Td", b"520 Td"), pdf(far))
        self.assertNotIn(b"(Lab notes)", pdf(image))
        self.assertEqual(pdf(bar).count(b" re f"), 1)
        self.assertEqual(pdf(high).count(b" re f"), 2)

    def test_header_only_changes_are_visible_in_plans_and_replay(self):
        report = self.collect("anthropic", "interleaved")
        ordinary, flag, manual, both = report["plan"]
        for base, beta in [(ordinary, flag), (manual, both)]:
            self.assertEqual(base["request_sha256"], beta["request_sha256"])
            self.assertNotEqual(base["probe_sha256"], beta["probe_sha256"])
            self.assertEqual(beta["betas"], ["interleaved-thinking-2025-05-14"])
        for key in ("plan", "results"):
            del report[key][-1]["betas"]
        report["plan_sha256"] = live.plan_digest(report)
        with self.assertRaisesRegex(ValueError, "direct count request"):
            live.validated_results(report)

    def test_responses_protocol_rejects_wrong_envelopes_and_missing_counts(self):
        for response in (
            {"input_tokens": 21},
            {"object": "response", "input_tokens": 21},
            {"object": "response.input_tokens"},
            {"object": "response.input_tokens", "input_tokens": True},
            {"object": "response.input_tokens", "input_tokens": 0},
            {"object": "response.input_tokens", "input_tokens": 21, "error": "bad"},
        ):
            with self.subTest(response=response), self.assertRaises(live.FailedRequest):
                self.collect("openai", "documents", response)

    def test_only_complete_known_gemini_modality_counts_are_retained(self):
        details = [
            {"modality": "DOCUMENT", "tokenCount": 16, "extra": "drop me"},
            {"modality": "TEXT", "tokenCount": 5},
        ]
        for data in [
            details,
            details[:1],
            [{"modality": "other", "tokenCount": 21}],
            [{"modality": "TEXT", "tokenCount": False}],
            [None],
        ]:
            report = self.collect(
                "gemini", "documents", {"totalTokens": 21, "promptTokensDetails": data}
            )
            row = report["results"][-1]
            self.assertNotIn("drop me", json.dumps(report))
            if data == details:
                self.assertEqual(row["modalities"], {"DOCUMENT": 16, "TEXT": 5})
                row["modalities"]["TEXT"] = 6
                with self.assertRaisesRegex(ValueError, "modalities"):
                    live.validated_results(report)
            else:
                self.assertNotIn("modalities", row)


class RouterPlan(unittest.TestCase):
    def test_raw_deltas_do_not_mix_endpoints_or_quality_groups(self):
        rows = [
            {
                "model": "m",
                "local_model": "m",
                "served": "m",
                "upstream": "a",
                "probe": f"p{i}",
                "quality": quality,
                "raw_tokens": i + 8,
                "local_tokens": n - 1,
                "live_tokens": n,
                "endpoint": endpoint,
            }
            for i, (endpoint, n, quality) in enumerate(
                [
                    ("input", 499, "estimate"),
                    ("other", 500, "exact"),
                    ("input", 501, "estimate"),
                ]
            )
        ]
        summary = live.score(rows)
        self.assertEqual(summary["by_quality"]["exact"]["matches"], 0)
        self.assertEqual(summary["by_quality"]["estimate"]["within_one"], 2)
        self.assertEqual(summary["requests"]["within_0_2_percent"], 2)
        self.assertEqual(
            summary["by_observed_length"]["under_500"]["within_0_2_percent"], 0
        )
        self.assertEqual(summary["raw_deltas"]["cases"], 1)
        self.assertEqual(rows[-1]["anchor"], "p0")
        self.assertNotIn("anchor", rows[1])
        self.assertNotIn("wape", summary["raw_deltas"])
        self.assertEqual(live.score(rows), summary)

    def test_anthropic_converter_rejects_unmapped_controls(self):
        probe = live.PROBES["single_tool_schema"]
        tool = probe["tools"][0]
        for extra in (
            {"thinking": {"type": "adaptive"}},
            {"output_config": {"effort": "low"}},
            {"tool_choice": {"type": "auto"}},
            {"tools": [tool, {**tool, "input_examples": [{"city": "Seoul"}]}]},
            {"tools": [{**tool, "strict": True}]},
        ):
            with (
                self.subTest(extra=extra),
                self.assertRaisesRegex(ValueError, "unmapped Anthropic probe field"),
            ):
                live.to_anthropic_payload({**probe, **extra}, "model")

    def test_converters_reject_controls_the_probe_format_cannot_represent(self):
        probe = live.PROBES["single_user_english"]
        message = probe["messages"][0]
        for provider, endpoint in (
            ("anthropic", "count"),
            ("gemini", "count"),
            ("openrouter", router.CHAT),
            ("openrouter", router.EMBED),
        ):
            for extra in (
                {"generationConfig": {"responseSchema": {"type": "OBJECT"}}},
                {"tool_choice": "none"},
                {"messages": [{**message, "name": "observer"}]},
                {"messages": [{**message, "role": "tool"}]},
                {"messages": [{**message, "content": [{"text": "extra"}]}]},
            ):
                with (
                    self.subTest(provider=provider, endpoint=endpoint, extra=extra),
                    self.assertRaisesRegex(ValueError, "unmapped"),
                ):
                    live.payload(provider, "model", {**probe, **extra}, endpoint)

    def test_embedding_payload_never_silently_keeps_only_the_first_message(self):
        for name in ("system_plus_multiturn", "single_tool_schema"):
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(ValueError, "embedding"),
            ):
                live.payload("openrouter", "model", live.PROBES[name], router.EMBED)

    def test_count_replay_checks_preflight_envelope_and_provider(self):
        for service, name in (
            ("openai", "gpt-5-mini"),
            ("gemini", "gemini-3.8-flash"),
            ("anthropic", "claude-sonnet-4-6"),
        ):
            info = {
                "id": name,
                "provider": "google" if service == "gemini" else service,
                "task": "generation",
            }
            args = SimpleNamespace(
                provider=service,
                models=name,
                suite="full",
                budget_usd=Decimal(0),
                budget_tokens=10_000,
                cache=None,
            )
            report, _ = live.plan(args, DirectCounter, {name: info}.__getitem__)
            report["status"] = "complete"
            report["results"] = [
                dict(row, served=name, upstream=service, live_tokens=8)
                for row in report["plan"]
            ]
            self.assertEqual(len(live.validated_results(report)), 4)
            with self.subTest(service=service):
                row = report["results"][0]
                row["upstream"] = "unknown"
                with self.assertRaisesRegex(ValueError, "count provider"):
                    live.validated_results(report)
                row["upstream"] = service
                # Simulate a converter change outside the nested generation
                # body. The original plan and payload digest still match.
                with (
                    patch.object(live, "count_body", return_value={"contents": []}),
                    self.assertRaisesRegex(ValueError, "count request"),
                ):
                    live.validated_results(report)

    def test_raw_counts_cannot_turn_a_structured_probe_into_an_anchor(self):
        report, _ = plan(suite="full")
        report["status"] = "complete"
        report["results"] = [
            dict(
                row,
                served=row["model"],
                upstream="example",
                live_tokens=7,
                completion_tokens=1,
                cost_usd="0",
            )
            for row in report["plan"]
        ]
        self.assertEqual(len(live.validated_results(report)), 4)
        structured = [row for row in report["results"] if "raw_tokens" not in row]
        self.assertEqual(len(structured), 2)
        for row in structured:
            with self.subTest(probe=row["probe"]):
                row["raw_tokens"] = 16
                with self.assertRaisesRegex(ValueError, "raw count"):
                    live.validated_results(report)
                del row["raw_tokens"]

    def test_count_providers_reject_error_objects_even_with_positive_counts(self):
        route = router.Route(
            "model", "model", "count", "direct", True, (0, 0, 0), "model"
        )
        for name, field in (("anthropic", "input_tokens"), ("gemini", "totalTokens")):
            response = {field: 10, "error": {"message": "private"}}
            with self.subTest(provider=name):
                with (
                    patch.object(live, "http_json", return_value=response),
                    self.assertRaisesRegex(live.FailedRequest, "provider error") as exc,
                ):
                    live.call(name, route, live.PROBES["single_tool_schema"], "secret")
                self.assertNotIn("private", str(exc.exception))

    def test_execution_requires_the_full_flag(self):
        with (
            patch(
                "sys.argv",
                ["validate_live.py", "--exe", "--models", "auto", "--out", "run.json"],
            ),
            patch("sys.stderr", new_callable=StringIO),
            patch.object(live, "check_output"),
            patch.object(live, "plan", return_value=plan()) as planner,
            patch.object(live, "execute") as execute,
            self.assertRaises(SystemExit) as exit_code,
        ):
            live.main()
        self.assertEqual(exit_code.exception.code, 2)
        planner.assert_not_called()
        execute.assert_not_called()

    def test_embedding_markers_use_the_context_window_but_not_the_raw_cap(self):
        data = snapshot()
        row = model("mongodb/voyage-4", router.EMBED)
        data[router.EMBED]["data"] = [row]
        for cap, window, remote, expected in (
            (9, 11, 11, 2),  # 9 raw + 2 markers
            (8, 11, 11, 0),
            (9, 10, 11, 0),
            (9, 11, 10, 0),
        ):
            limits = {"max_input_tokens": cap, "context_window": window}
            catalog = {"voyage-4": {"task": "embedding", "limits": limits}}
            row["context_length"] = remote
            routes, _ = router.discover(data, catalog, lookup)
            with patch.object(
                Local, "text", return_value={"tokens": 9, "quality": "exact"}
            ):
                probes = live.group(routes[0], "openrouter", "smoke", None, Local)
            self.assertEqual(len(probes), expected)

    def test_chat_reserves_output_against_combined_and_output_limits(self):
        for cap, window, output, expected in (
            (24, 25, 1, 2),
            (23, 25, 1, 0),
            (24, 24, 1, 0),
            (24, 25, 0, 0),
        ):
            limits = {
                "max_input_tokens": cap,
                "context_window": window,
                "max_output_tokens": output,
            }
            catalog = {"gpt-4o": {"task": "generation", "limits": limits}}
            routes, _ = router.discover(snapshot(model()), catalog, lookup)
            probes = live.group(routes[0], "openrouter", "smoke", None, Local)
            self.assertEqual(len(probes), expected)

    def test_prices_are_per_token_and_limit_is_per_million(self):
        row = model()
        row["pricing"]["overrides"] = [
            {"min_prompt_tokens": 5000, "prompt": "0.000009"}
        ]
        row["pricing"]["request"] = "0.0001"
        report, routes = plan(data=snapshot(row))
        self.assertEqual(
            Decimal(report["totals"]["projected_usd"]),
            2 * (24 * Decimal("0.000009") + Decimal("0.00011")),
        )
        wire = routes[row["id"]].body({})
        self.assertEqual(wire["max_tokens"], 1)
        self.assertEqual(
            wire["provider"]["max_price"],
            {"prompt": 9, "completion": 10, "request": 0.0001},
        )
        self.assertFalse(wire["provider"]["allow_fallbacks"])
        self.assertTrue(wire["provider"]["require_parameters"])

    def test_reasoning_routes_with_a_different_output_parameter(self):
        row = model()
        row["supported_parameters"] = ["max_completion_tokens"]
        report, routes = plan(data=snapshot(row))
        body = routes[row["id"]].body({})
        self.assertEqual(body["max_completion_tokens"], 16)
        self.assertNotIn("max_tokens", body)
        self.assertEqual(report["plan"][0]["output_limit"], 16)
        self.assertEqual(
            Decimal(report["totals"]["projected_usd"]), Decimal("0.000440")
        )

    def test_invalid_cost_and_usage(self):
        for invalid in (None, True, "-1", "nan", "inf", {}, "1e99999", "0.1 USD"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                router.rates({"prompt": invalid, "completion": "0.000001"})
        for invalid in (-1, None, True, 1.1, "1"):
            with self.assertRaises(live.FailedRequest):
                router.tokens(invalid)
        missing = model()
        del missing["pricing"]["prompt"]
        with self.assertRaisesRegex(ValueError, "missing price"):
            plan(models=missing["id"], data=snapshot(missing))

    def test_optional_suites_preserve_the_existing_plans(self):
        # Fingerprints cover payloads, wire bodies, order and reservations.
        data = snapshot(model())
        data[router.EMBED]["data"] = [model("mongodb/voyage-4", router.EMBED)]
        for suite, expected in {
            "smoke": "e1babe2bddc5ac6e285dac098962fcf71a4df2fe2e067a3ed6dfa5731dfd2056",
            "full": "c3840f4fa90810144c4b8a212d05bf32cc5e80befe9a62775ddac940b5516e07",
            "extended": "e874ea1895029fb23ac258e517d96583aadf345f2915fb10633047b486d66f9d",
        }.items():
            report, _ = plan(suite=suite, data=data)
            self.assertEqual(report["plan_sha256"], expected, suite)

    def test_korean_suite_keeps_distinct_inputs_for_chat_and_embedding(self):
        data = snapshot(model())
        data[router.EMBED]["data"] = [model("mongodb/voyage-4", router.EMBED)]
        report, routes = plan(suite="korean", data=data)
        self.assertEqual(report["totals"]["requests"], 8)
        for name, route in routes.items():
            rows = [r for r in report["plan"] if r["model"] == name]
            self.assertEqual(len({r["request_sha256"] for r in rows}), 4)
            payloads = [
                live.request_bodies("openrouter", route, live.PROBES[r["probe"]])[1]
                for r in rows
            ]
            nfc, nfd, compact, chat = [
                b["input"] if "input" in b else b["messages"][0]["content"]
                for b in payloads
            ]
            self.assertNotEqual(nfc, nfd)
            self.assertEqual(nfd, unicodedata.normalize("NFD", nfc))
            self.assertEqual(nfc, unicodedata.normalize("NFC", nfd))
            self.assertEqual(compact, nfc.replace(" ", ""))
            self.assertIn("ㅠㅠ", chat)

    def test_korean_suite_skips_a_route_if_the_decomposition_does_not_fit(self):
        with patch.object(
            Local,
            "chat_detailed",
            side_effect=[
                {"total": n, "quality": "estimate", "method": "fixture"}
                for n in [10, 60, 12, 22]
            ],
        ):
            data = snapshot(dict(model(), context_length=50))
            with self.assertRaisesRegex(ValueError, "no probes"):
                plan(suite="korean", data=data)

    def test_auto_skips_missing_installs_but_explicit_and_integrity_errors_fail(self):
        data = snapshot(model(), model("openai/gpt-4.1"))
        message = "invalid tokenizer artifact: install the tokenizer for chat"

        def resolve(name):
            return {"id": name.removeprefix("openrouter/openai/")}

        original = Local.chat_detailed

        def missing(counter, request):
            if counter.model == "gpt-4o":
                raise ValueError(message)
            return original(counter, request)

        with patch.object(Local, "chat_detailed", missing):
            report, _ = plan(data=data, resolver=resolve)
            self.assertEqual(
                report["skipped"], {"openai/gpt-4o": "local tokenizer required"}
            )
            self.assertEqual({r["model"] for r in report["plan"]}, {"openai/gpt-4.1"})
            with self.assertRaisesRegex(ValueError, "install the tokenizer"):
                plan("openai/gpt-4o", data=data, resolver=resolve)

        with (
            patch.object(
                Local,
                "chat_detailed",
                side_effect=ValueError("invalid tokenizer artifact: bad SHA-256"),
            ),
            self.assertRaisesRegex(ValueError, "bad SHA-256"),
        ):
            plan(data=data, resolver=resolve)

    def test_pool_batches_shared_files_without_reordering_budget_selection(self):
        names = ["test/first", "test/middle", "other/third"]
        data = snapshot(*(model(n) for n in names))
        history = []

        class Pool:
            def __init__(self, cache):
                history.append(cache)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                history.append("closed")

            def open(self, name):
                history.append(name)
                return Local(name)

            def clear(self):
                history.append("clear")

        def resolve(name):
            return {"id": name.removeprefix("openrouter/")}

        catalog = [{"id": n, "task": "generation", "artifact": n} for n in names]
        pins = {
            n: {"sha256": "middle" if i == 1 else "shared"} for i, n in enumerate(names)
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(live, "ROOT", Path(directory)),
        ):
            folder = Path(directory) / "data"
            folder.mkdir()
            (folder / "models.json").write_text(json.dumps(catalog))
            (folder / "artifacts.json").write_text(json.dumps(pins))
            normal, _ = plan(data=data, resolver=resolve)
            pooled, _ = plan(
                data=data, resolver=resolve, cache="verified", pool_cls=Pool
            )
        self.assertEqual(normal["plan_sha256"], pooled["plan_sha256"])
        self.assertEqual(normal["plan"], pooled["plan"])
        self.assertEqual(
            history,
            ["verified", names[0], names[2], "clear", names[1], "clear", "closed"],
        )

    def test_budget_and_shard_never_split_probe_pairs(self):
        with patch.object(live, "http_json", side_effect=AssertionError("network")):
            full, _ = plan()
            for kw in (
                {"budget": "0"},
                {"tokens": full["totals"]["reserved_tokens"] - 1},
            ):
                for models in ("auto", "openai/gpt-4o"):
                    with self.assertRaises(ValueError):
                        plan(models, **kw)
        data = snapshot(
            model(), model("anthropic/claude-opus-5.5"), model("amazon/nova-pro-v1")
        )
        all_rows = plan(data=data)[0]["plan"]
        partitioned = []
        for i in (1, 2):
            try:
                partitioned.extend(plan(data=data, shard=i, shards=2)[0]["plan"])
            except ValueError as error:
                self.assertIn("no probes", str(error))
        self.assertEqual(len(all_rows), 6)
        self.assertCountEqual(all_rows, partitioned)

    def test_redirected_preview_is_explicit_only_and_requires_matching_usage(self):
        preview = "google/gemini-2.5-pro-preview"
        local = "gemini-2.5-pro-preview-06-05"
        data = snapshot({**model(preview), "canonical_slug": "google/" + local})
        catalog = {local: {"task": "generation"}}

        def lookup_preview(route):
            if route == "openrouter/google/" + local:
                return catalog[local] | {"id": local}
            raise ValueError("unknown model")

        routes, skipped = router.discover(data, catalog, lookup_preview)
        self.assertFalse(routes)
        self.assertEqual(skipped[preview], "served model differs from listing")
        routes, skipped = router.discover(data, catalog, lookup_preview, {preview: ""})
        self.assertFalse(skipped)
        (route,) = routes
        self.assertEqual(route.local, local)
        response = dict(usage(provider="Google"), model="google/gemini-2.5-pro")
        with self.assertRaisesRegex(live.FailedRequest, "unverified served model"):
            router.observation(response, preview, route.canonical, router.CHAT)

    def test_reviewed_pro_modes_keep_wire_pricing_and_reject_release_drift(self):
        def resolve(key):
            return {"id": key.removeprefix("openrouter/openai/")}

        for pro, (local, date) in router._PRO_ESTIMATES.items():
            with self.subTest(pro=pro):
                row = dict(model(pro), canonical_slug=f"{pro}-{date}")
                row["architecture"]["tokenizer"] = "GPT"
                row["pricing"]["prompt"] = "0.000009"
                base = model("openai/" + local)
                report, routes = plan(data=snapshot(row, base), resolver=resolve)
                self.assertEqual(report["selected_routes"], 2)
                self.assertEqual(report["selected_local_ids"], 1)
                route = routes[pro]
                self.assertEqual((route.local, route.match), (local, "mode estimate"))
                self.assertEqual(route.prices[0], Decimal("0.000009"))
                self.assertEqual(route.body({})["model"], pro)
                self.assertFalse(
                    router.served_matches(
                        pro, route.canonical, router.CHAT, base["id"], "OpenAI"
                    )
                )
                for change in (
                    {"canonical_slug": pro + "-20990101"},
                    {"hugging_face_id": "different/model"},
                    {"architecture": dict(row["architecture"], tokenizer="Other")},
                ):
                    bad = dict(row, **change)
                    self.assertIsNone(
                        router.match(
                            bad, {local: {"backend": "measured_o200k"}}, lookup
                        )[0]
                    )
                self.assertIsNone(
                    router.match(row, {local: {"backend": "artifact"}}, lookup)[0]
                )
                # A first-class local ID should supersede this planner estimate.
                native = local + "-pro"
                self.assertEqual(
                    router.match(row, {native: {}}, resolve),
                    (native, "route"),
                )
        self.assertIsNone(
            router.match(model("openai/gpt-6.3-astra-pro"), {}, lookup)[0]
        )

    def test_explicit_mode_comparison_keeps_wire_identity_and_receipts_separate(self):
        base = "openai/gpt-6-luna"
        pro = base + "-pro"
        data = snapshot(model(base), model(pro))
        report, routes = plan(f"{base}=gpt-6-luna,{pro}=gpt-6-luna", data=data)
        self.assertEqual(report["selected_routes"], 2)
        self.assertEqual(report["selected_local_ids"], 1)
        rows = report["plan"]
        self.assertEqual(len({r["request_sha256"] for r in rows}), len(rows))
        self.assertEqual({r["match"] for r in rows}, {"explicit"})
        route = routes[pro]
        payload = live.request_bodies(
            "openrouter", route, live.PROBES[rows[0]["probe"]]
        )[1]
        self.assertEqual(payload["model"], pro)
        for served in (base, routes[base].canonical):
            response = dict(usage(provider="OpenAI"), model=served)
            with self.assertRaisesRegex(live.FailedRequest, "unverified served model"):
                router.observation(response, pro, route.canonical, router.CHAT)

    def test_never_strip_an_unknown_provider_or_guess_a_snapshot(self):
        rows = [
            model(f)
            for f in (
                "other/gpt-4o",
                "openai/gpt-4o-2025-01-01",
                "openai/gpt-4o:free",
                "openai/not-chat",
                "perplexity/sonar",
            )
        ]
        rows[3]["supported_parameters"] = []
        data = snapshot(*rows, model())
        report, _ = plan(data=data)
        self.assertEqual(len(report["skipped"]), len(rows))
        with self.assertRaisesRegex(ValueError, "unmapped"):
            plan(models="other/gpt-4o", data=data)
        self.assertEqual(
            plan(models="other/gpt-4o=gpt-4o", data=data)[0]["plan"][0]["match"],
            "explicit",
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            plan(data=snapshot(model(), model()))

    def test_unreviewed_checkpoint_requires_an_exact_pinned_release(self):
        name = "recursive/flint-v1.1:free"
        local = "RecursiveSI/flint-v1.1"
        free = dict(
            model(name),
            pricing={"prompt": "0", "completion": "0"},
            hugging_face_id=local,
        )
        report, _ = plan(data=snapshot(free), include_free=True)
        self.assertEqual(report["plan"][0]["local_model"], local)
        for remote, checkpoint in (
            ("other/gpt-4o", "gpt-4o"),
            ("other/ergo-1.0", "amazon/ergo-1.0"),
            ("other/flint-v1.2", local),
            ("other/flint-v1.1", local.lower()),
        ):
            row = dict(model(remote), hugging_face_id=checkpoint)
            with (
                self.subTest(remote=remote),
                self.assertRaisesRegex(ValueError, "unmapped"),
            ):
                plan(models=remote, data=snapshot(row))

    def test_synthetic_probes_preserve_local_caveats(self):
        result = {
            "total": 9,
            "quality": "estimate",
            "method": "chat",
            "warnings": ["framing"],
        }
        with patch.object(Local, "chat_detailed", return_value=result):
            report, _ = plan()
        self.assertEqual(report["plan"][0]["local_warnings"], ["framing"])

    def test_weekly_selection_preserves_rank_holes_and_separate_endpoints(self):
        first = model()
        second = model("other/gpt-4o")
        extra = model("upstage/solar-pro4")
        data = snapshot(first, second, extra)
        data[router.EMBED]["data"] = [model("mongodb/voyage-4", router.EMBED)]
        report, _ = plan(top_text=2, data=data)
        self.assertEqual(report["selected_routes"], 1)
        self.assertEqual(
            report["weekly_rankings"][router.CHAT], [first["id"], second["id"]]
        )
        self.assertEqual(report["weekly_rankings"][router.EMBED], [])
        self.assertEqual(report["skipped"], {second["id"]: "unmapped"})
        report, _ = plan(top_text=3, top_embeddings=10, data=data)
        self.assertEqual(
            [(r["model"], r["weekly_rank"]) for r in report["plan"][::2]],
            [(first["id"], 1), ("mongodb/voyage-4", 1), (extra["id"], 3)],
        )
        limit = sum(r["reserved_tokens"] for r in report["plan"][:2])
        report, _ = plan(top_text=3, top_embeddings=1, data=data, tokens=limit)
        self.assertEqual(report["selected_routes"], 1)
        self.assertEqual(report["plan"][0]["model"], first["id"])

    def test_weekly_catalog_is_distinct_and_explicitly_sorted(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "rank.json"
            path.write_text(json.dumps(snapshot(model())))
            with self.assertRaisesRegex(ValueError, "weekly rankings"):
                live.catalog_snapshot(False, path, weekly=True)
            with patch.object(live, "http_json", return_value={"data": []}) as fetch:
                live.catalog_snapshot(True, path, weekly=True)
            self.assertEqual(
                [call.args[0] for call in fetch.call_args_list],
                [
                    f"{router.API}/models?output_modalities={key}&sort=top-weekly"
                    for key in ("text", "embeddings")
                ],
            )
            self.assertEqual(
                live.catalog_snapshot(False, path, weekly=True)["sort"], "top-weekly"
            )

    def test_free_variants_require_their_own_explicit_listing_and_zero_price(self):
        standard = model()
        name = standard["id"] + ":free"
        free = dict(
            standard,
            id=name,
            pricing={"prompt": "0", "completion": "0"},
            supported_parameters=["max_tokens"],
        )
        data = snapshot(standard, free)
        self.assertIn(name, plan(data=data)[0]["skipped"])
        ranked = plan(data=data, include_free=True, top_text=2)[0]
        self.assertEqual(
            (ranked["selected_routes"], ranked["selected_local_ids"]), (2, 1)
        )
        self.assertEqual(ranked["shared_local_ids"], {"gpt-4o": [standard["id"], name]})
        with self.assertRaisesRegex(ValueError, "not listed"):
            plan(name, data=snapshot(standard))
        report, routes = plan(name, suite="full", data=data)
        self.assertEqual(report["selected_local_ids"], 1)
        self.assertEqual(report["shared_local_ids"], {})
        self.assertEqual(report["selected_routes"], 1)
        self.assertEqual(routes[name].local, "gpt-4o")
        self.assertEqual(routes[name].body({})["model"], name)
        self.assertFalse(routes[name].tools)
        self.assertFalse(Decimal(report["totals"]["reserved_usd"]))
        self.assertGreater(report["totals"]["reserved_tokens"], 0)
        for rate in ("prompt", "completion", "request", "internal_reasoning"):
            free["pricing"] = {"prompt": "0", "completion": "0", rate: "0.000001"}
            with self.assertRaisesRegex(ValueError, "nonzero price"):
                plan(name, data=data)
        free["pricing"] = {"prompt": "0", "completion": "0"}
        free["context_length"] = 2
        with self.assertRaisesRegex(ValueError, "context is too small"):
            plan(name, data=data)
        for variant in ("openai/gpt-4o:free:free", "openai/gpt-4o:batch"):
            with self.assertRaisesRegex(ValueError, "variant"):
                plan(variant, data=snapshot(dict(free, id=variant)))

    def test_reviewed_gateway_names_and_drift(self):
        catalog = {
            m["id"] for m in json.loads((live.ROOT / "data/models.json").read_bytes())
        }
        seen = set()
        fields = {"checkpoint": "hugging_face_id", "canonical": "canonical_slug"}
        for kind, rows in router.NAMES.items():
            for name, local in rows.items():
                with self.subTest(model=name):
                    self.assertNotIn(name, seen)
                    seen.add(name)
                    self.assertIn(local, catalog)
                    row = model(name)
                    if kind in fields:
                        key = fields[kind]
                        row[key] = local
                        if kind == "canonical":
                            row[key] = {
                                "qwen/qwen3.8-max-0902": "qwen/qwen3.8-max-20260902",
                                "nvidia/nemotron-3.5-embed-1b": "nvidia/nemotron-3.5-embed-1b-20261021",
                                "nvidia/nemotron-3.5-embed-8b": "nvidia/nemotron-3.5-embed-8b-20261021",
                            }.get(
                                name,
                                f"{name.split('/')[0]}/{local.split('/')[-1].lower()}",
                            )
                        changed = dict(row, **{key: "other/release"})
                        result, skips = router.discover(
                            snapshot(changed), catalog, lookup
                        )
                        self.assertFalse(result)
                        self.assertIn("changed", skips[name])
                    self.assertEqual(router.match(row, catalog, lookup), (local, kind))

    def test_nemotron_embeddings_require_the_listed_release_and_size(self):
        data = snapshot()
        rows = data[router.EMBED]["data"]
        for suffix in ("1b", "1b:free", "8b:free"):
            name = f"nvidia/nemotron-3.5-embed-{suffix}"
            row = model(name, router.EMBED)
            row["canonical_slug"] = name.removesuffix(":free") + "-20261021"
            if name.endswith(":free"):
                row["pricing"]["prompt"] = "0"
            rows.append(row)
        one = "nvidia/Nemotron-3.5-Embed-1B-BF16"
        eight = "nvidia/Nemotron-3.5-Embed-8B-BF16"
        standard, free, large = rows
        report, routes = plan(data=data)
        self.assertEqual(set(routes), {standard["id"]})
        self.assertEqual(report["selected_local_ids"], 1)
        report, routes = plan(data=data, include_free=True)
        self.assertEqual(routes[free["id"]].local, one)
        self.assertEqual(routes[large["id"]].local, eight)
        self.assertEqual(report["selected_local_ids"], 2)
        self.assertEqual(report["selected_routes"], 3)
        free["canonical_slug"] = large["canonical_slug"]
        large["hugging_face_id"] = one
        report, routes = plan(data=data, include_free=True)
        self.assertEqual(set(routes), {standard["id"]})
        self.assertEqual(report["skipped"][free["id"]], "changed canonical slug")
        self.assertEqual(report["skipped"][large["id"]], "changed checkpoint")

    def test_mistral_embed_2312_uses_the_reviewed_mistral_alias(self):
        remote = "mistralai/mistral-embed-2312"
        data = snapshot()
        data[router.EMBED]["data"] = [model(remote, router.EMBED)]
        report, routes = plan(data=data)
        self.assertEqual(routes[remote].local, "mistral-embed")
        self.assertEqual(report["plan"][0]["match"], "alias")
        served = "mistral-embed-2312"
        matches = router.served_matches
        self.assertTrue(matches(remote, remote, router.EMBED, served, "Mistral"))
        self.assertFalse(matches(remote, remote, router.EMBED, served, "Other"))
        self.assertFalse(matches(remote, remote, router.CHAT, served, "Mistral"))

    def test_search_filter_checks_the_model_name_and_preserves_provider_blocks(self):
        chat = "nousresearch/hermes-4-405b"
        blocked = (
            "nousresearch/WebSearch",
            "relace/relace-search",
            "x-ai/Grok-4.20-Multi-Agent",
            "OpenRouter/Auto",
            "Perplexity/Sonar",
        )
        data = snapshot(model(chat), *(model(name) for name in blocked))
        catalog = {chat: {"task": "generation"}}
        routes, skipped = router.discover(data, catalog, lookup)
        self.assertEqual([r.remote for r in routes], [chat])
        self.assertEqual(skipped, dict.fromkeys(blocked, "search or router"))

    def test_only_reviewed_perplexity_text_embeddings_bypass_the_search_filter(self):
        data = snapshot(model("perplexity/sonar"))
        expected = {
            "cohere/embed-english-v3.0": "CohereLabs/Cohere-embed-english-v3.0",
            "cohere/embed-multilingual-v3.0": "CohereLabs/Cohere-embed-multilingual-v3.0",
            "perplexity/pplx-embed-v1-0.6b": "perplexity-ai/pplx-embed-v1-0.6b",
            "perplexity/pplx-embed-v1-4b": "perplexity-ai/pplx-embed-v1-4b",
        }
        context = "perplexity/pplx-embed-v2-context-9b"
        data[router.EMBED]["data"] = [
            model(remote, router.EMBED) for remote in [*expected, context]
        ]
        report, _ = plan(data=data)
        self.assertEqual(
            {r["model"]: r["local_model"] for r in report["plan"]}, expected
        )
        self.assertEqual(set(report["skipped"]), {"perplexity/sonar", context})

    def test_embedding_probes_are_single_unframed_inputs(self):
        data = snapshot()
        record = model("mongodb/voyage-4", router.EMBED)
        data[router.EMBED]["data"] = [record]
        report, routes = plan(suite="full", data=data)
        self.assertEqual(len(report["plan"]), 2)
        route = routes[record["id"]]
        for row in report["plan"]:
            self.assertEqual(row["method"], "embedding")
            body = route.body(
                live.payload(
                    "openrouter",
                    route.remote,
                    live.PROBES[row["probe"]],
                    route.endpoint,
                )
            )
            self.assertEqual(
                set(body), {"model", "input", "provider", "encoding_format"}
            )
            self.assertEqual(body["encoding_format"], "float")
            self.assertFalse(body["provider"]["allow_fallbacks"])
            self.assertEqual(body["provider"]["max_price"]["prompt"], 2.5)
        record["context_length"] = 2
        with self.assertRaisesRegex(ValueError, "context"):
            plan(record["id"], data=data)


class LiveReceipts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "run.json"
        auth = patch.object(live, "_require_api_key", return_value="example-secret")
        self.addCleanup(auth.stop)
        auth.start()
        self.enterContext(
            patch.dict("sys.modules", {"tocolo": SimpleNamespace(model_info=lookup)})
        )
        self.report, self.routes = plan()

    def run_with(self, *responses):
        with patch.object(
            live, "http_json", side_effect=[{"data": GOOD_KEY}, *responses]
        ):
            live.execute(self.report, self.routes, self.out)
        return json.loads(self.out.read_bytes())

    def test_limit_is_checked_before_inference(self):
        for invalid in (
            {"limit": 2},
            {"limit": None},
            {"limit_reset": "weekly"},
            {"include_byok_in_limit": False},
            {"limit_remaining": 0},
            {"is_management_key": True},
            {"limit_remaining": None},
        ):
            with (
                self.subTest(invalid=invalid),
                patch.object(
                    live, "http_json", return_value={"data": {**GOOD_KEY, **invalid}}
                ) as get,
            ):
                with self.assertRaises(ValueError):
                    live.execute(self.report, self.routes, self.out)
                self.assertEqual(get.call_count, 1)
                self.assertEqual(get.call_args.args, (router.API + "/key",))

    def test_plan_and_replay_reject_removed_or_redirected_local_ids(self):
        report = self.run_with(usage(), usage())
        for answer in (ValueError("removed"), {"id": "different"}):
            with (
                self.subTest(answer=answer),
                patch("tocolo.model_info", side_effect=[answer, answer]) as changed,
            ):
                with self.assertRaisesRegex(ValueError, "exact local model ID"):
                    plan(models="openai/gpt-4o=gpt-4o", resolver=changed)
                with self.assertRaisesRegex(ValueError, "exact local model ID"):
                    live.replay(report, None, Local)

    def test_replay_and_deltas_use_the_same_upstream(self):
        report = self.run_with(usage(), usage(26))
        self.assertNotIn("example-secret", self.out.read_text())
        self.assertNotIn("keep out", self.out.read_text())
        self.assertEqual(report["summary"]["requests"]["under"], 1)
        self.assertEqual(report["summary"]["raw_deltas"]["cases"], 1)
        self.assertEqual(report["reported_cost_usd"], "0.00006")
        with patch.object(live, "http_json", side_effect=AssertionError("network")):
            replay = live.replay(report, None, Local)
            self.assertEqual(replay["summary"], report["summary"])
            report["results"][0]["probe_sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "probe changed"):
                live.replay(report, None, Local)

    def test_offline_comparison_separates_hosted_changes_from_local_changes(self):
        old = self.run_with(usage(12), usage(33))
        new = json.loads(self.out.read_bytes())
        new["results"][0]["live_tokens"] = 13
        new["results"][1]["live_tokens"] = 30
        with patch.object(live, "http_json", side_effect=AssertionError("network")):
            report = live.replay(new, None, Local, old)
        summary = report["hosted_comparison"]
        self.assertEqual(summary["comparable"], 2)
        self.assertEqual(summary["changes"], {"higher": 1, "lower": 1})
        self.assertEqual(summary["excluded"], {})
        self.assertEqual([r["hosted_input_change"] for r in report["results"]], [1, -3])
        self.assertEqual(report["absolute_error_change"], {"equal": 2})

    def test_hosted_comparison_never_pools_unknown_or_changed_routes(self):
        old = self.run_with(usage(), usage(26))
        new = json.loads(self.out.read_bytes())
        del new["results"][0]["upstream"]
        new["results"][1]["upstream"] = "other"
        report = live.replay(new, None, Local, old)
        summary = report["hosted_comparison"]
        self.assertEqual(summary["comparable"], 0)
        self.assertEqual(
            summary["excluded"], {"unknown_upstream": 1, "different_route": 1}
        )
        for row in report["results"]:
            self.assertNotIn("hosted_input_change", row)
        old["results"][0]["probe_sha256"] = "edited"
        with self.assertRaisesRegex(ValueError, "probe changed"):
            live.replay(new, None, Local, old)
        with self.assertRaisesRegex(ValueError, "same provider"):
            live.replay(new, None, Local, dict(old, provider="gemini"))

    def test_hosted_comparison_skips_a_moving_catalog_alias(self):
        old = self.run_with(usage(), usage(26))
        current = json.loads(self.out.read_bytes())
        for row in current["plan"] + current["results"]:
            row["canonical"] = "openai/gpt-4o-20250101"
        current["plan_sha256"] = live.plan_digest(current)
        summary = live.replay(current, None, Local, old)["hosted_comparison"]
        self.assertEqual(summary["comparable"], 0)
        self.assertEqual(summary["excluded"], {"different_route": 2})

    def test_blank_upstream_labels_cannot_anchor_deltas_or_hosted_changes(self):
        report = self.run_with(usage(provider=" "), usage(26, provider=" "))
        self.assertEqual(report["summary"]["raw_deltas"]["cases"], 0)
        for row in report["results"]:
            self.assertNotIn("upstream", row)
            row["upstream"] = " "  # Legacy receipt.
        replay = live.replay(report, None, Local, report)
        self.assertEqual(replay["summary"]["raw_deltas"]["cases"], 0)
        self.assertEqual(
            replay["hosted_comparison"]["excluded"], {"unknown_upstream": 2}
        )

    def test_hosted_comparison_accounts_for_failed_or_missing_probes(self):
        full = self.run_with(usage(), usage(26))
        early = dict(
            full,
            status="stopped",
            results=[dict(full["results"][0], error=400)],
            reported_cost_usd=full["results"][0]["cost_usd"],
        )
        forward = live.replay(full, None, Local, early)["hosted_comparison"]
        backward = live.replay(early, None, Local, full)["hosted_comparison"]
        self.assertEqual(forward["excluded"], {"failed": 1, "new": 1})
        self.assertEqual(backward["baseline_only"], 1)
        self.assertEqual(backward["comparable"], 0)

    def test_reviewed_plan_binds_requests_and_both_budgets(self):
        original = self.report
        live.write(self.out, original)
        # Refreshing a catalog without a change to the requested rows is fine.
        fresh, _ = plan()
        fresh["catalog_fetched_at"] = "later"
        live.match_plan(self.out, fresh)
        changed = model()
        changed["pricing"]["prompt"] = "0.000003"
        for kw in (
            {"budget": "0.9"},
            {"tokens": 9000},
            {"suite": "full"},
            {"data": snapshot(changed)},
        ):
            with (
                self.subTest(kw=kw),
                self.assertRaisesRegex(ValueError, "plan changed"),
            ):
                live.match_plan(self.out, plan(**kw)[0])
        with (
            patch.object(router.Route, "body", return_value={"new": "gateway-default"}),
            self.assertRaisesRegex(ValueError, "plan changed"),
        ):
            live.match_plan(self.out, plan()[0])
        original["plan"][0]["local_tokens"] += 1
        live.write(self.out, original)
        with self.assertRaisesRegex(ValueError, "plan changed"):
            live.match_plan(self.out, fresh)

    def test_existing_receipt_or_journal_is_never_replaced_by_execution(self):
        for path in (self.out.with_name(self.out.name + ".pending"), self.out):
            path.write_text("original")
            with (
                patch.object(
                    live, "http_json", side_effect=AssertionError("no network")
                ),
                self.assertRaisesRegex(ValueError, "new output path"),
            ):
                live.execute(self.report, self.routes, self.out)
            self.assertEqual(path.read_text(), "original")
            path.unlink()

    def test_plans_and_replays_preserve_receipts_and_interrupted_journals(self):
        self.run_with(usage(), usage())
        journal = self.out.with_name(self.out.name + ".pending")
        for path in (self.out, journal, live.LIVE / "openrouter.json"):
            for kind in ("plan", "replay", "live"):
                with self.subTest(path=path, kind=kind), self.assertRaises(ValueError):
                    live.check_output(path, kind)
        plan_path = self.out.with_name("plan.json")
        live.write(plan_path, plan()[0])
        live.check_output(plan_path, "plan")
        with self.assertRaises(ValueError):
            live.check_output(plan_path, "live")

    def test_replay_separates_improved_and_worsened_observations(self):
        report = self.run_with(usage(), usage(26))
        with patch.object(
            Local,
            "chat_detailed",
            return_value={"total": 22, "quality": "estimate", "method": "new"},
        ):
            replay = live.replay(report, None, Local)
        self.assertEqual(replay["absolute_error_change"], {"better": 1, "worse": 1})
        self.assertEqual(replay["summary"]["by_endpoint"][router.CHAT]["max_under"], 4)

    def test_provider_changed(self):
        report = self.run_with(usage(), usage(provider="different"))
        self.assertEqual(report["summary"]["raw_deltas"]["cases"], 0)

    def test_stop_on_unknown_or_excess_charge(self):
        for bad in (
            usage(cost=None),
            usage(cost="1.5"),
            usage(1024),
            usage(0),
            usage(True),
            {**usage(), "model": "other"},
            {"error": "private"},
            live.FailedRequest(429),
            live.FailedRequest("timeout"),
        ):
            with self.subTest(response=bad):
                self.report, self.routes = plan()
                with self.assertRaises(live.FailedRequest):
                    self.run_with(bad)
                report = json.loads(self.out.read_bytes())
                self.assertEqual(report["status"], "stopped")
                self.assertEqual(len(report["results"]), 1)
                self.assertNotIn("private", self.out.read_text())
                self.out.unlink()

    def test_charged_but_unscorable_result_preserves_cost_and_stops(self):
        mismatch = dict(usage(cost="0.00004"), model="unexpected/model")
        with self.assertRaisesRegex(live.FailedRequest, "unverified served model"):
            self.run_with(usage(), mismatch)
        report = live.read_receipt(self.out)
        self.assertEqual(report["status"], "stopped")
        self.assertEqual(report["summary"]["requests"]["cases"], 1)
        self.assertEqual(report["reported_cost_usd"], "0.00007")
        self.assertEqual(report["missing_cost_receipts"], 0)
        self.assertNotIn("live_tokens", report["results"][1])
        self.assertNotIn("keep out", self.out.read_text())
        self.assertEqual(live.replay(report, None, Local)["summary"], report["summary"])

    def test_provider_errors_preserve_only_the_reported_cost(self):
        for response in (
            {"error": "private", "usage": {"cost": "0.00004"}},
            {"usage": {"cost": "0.00004", "is_byok": True}},
        ):
            with self.subTest(response=response):
                self.report, self.routes = plan()
                with self.assertRaisesRegex(live.FailedRequest, "provider error"):
                    self.run_with(response)
                report = live.read_receipt(self.out)
                self.assertEqual(report["reported_cost_usd"], "0.00004")
                self.assertEqual(report["missing_cost_receipts"], 0)
                self.assertEqual(report["summary"]["requests"]["cases"], 0)
                self.assertNotIn("private", self.out.read_text())
                self.out.unlink()

    def test_rejected_requests_are_visible_and_never_scored_as_zero(self):
        report = self.run_with(live.FailedRequest(400), usage())
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["summary"]["failed"], 1)
        self.assertEqual(report["summary"]["requests"]["cases"], 1)
        self.assertEqual(report["missing_cost_receipts"], 1)

    def test_network_failures_do_not_echo_headers_or_bodies(self):
        self.assertIsNone(live.NoRedirect().redirect_request("request"))
        with patch("urllib.request.build_opener") as opener:
            opener.return_value.open.side_effect = urllib.error.HTTPError(
                "https://example.invalid", 403, "secret", {}, BytesIO(b"private")
            )
            with self.assertRaises(live.FailedRequest) as exc:
                live.http_json(
                    "https://example.invalid", {}, {"Authorization": "secret"}
                )
            self.assertEqual(str(exc.exception), "request failed (403)")
            self.assertEqual(opener.return_value.open.call_count, 1)
        with self.assertRaisesRegex(ValueError, "HTTPS"):
            live.http_json("http://example.invalid")

    def test_protocol_failure_does_not_echo_an_untrusted_response_line(self):
        with patch("urllib.request.build_opener") as opener:
            send = opener.return_value.open
            send.side_effect = http.client.BadStatusLine("private response")
            with self.assertRaises(live.FailedRequest) as exc:
                live.http_json("https://example.invalid")
            self.assertEqual(str(exc.exception), "request failed (transport or decoding)")
            self.assertEqual(send.call_count, 1)

    def test_count_only_protocols(self):
        for name, field in (("anthropic", "input_tokens"), ("gemini", "totalTokens")):
            route = router.Route(
                "model", "model", "count", "direct", True, (0, 0, 0), "model"
            )
            with patch.object(live, "http_json", return_value={field: 10}) as post:
                result = live.call(
                    name, route, live.PROBES["single_tool_schema"], "secret"
                )
            self.assertEqual(result["live_tokens"], 10)
            self.assertIn("count", post.call_args.args[0])
            wire = post.call_args.args[1]
            if name == "gemini":
                self.assertEqual(set(wire), {"generateContentRequest"})
                wire = wire["generateContentRequest"]
                self.assertEqual(wire["model"], "models/model")
            self.assertIn("tools", wire)

    def test_reject_unscorable_responses(self):
        good = usage()
        for response in (
            {**good, "choices": []},
            {**good, "choices": [{"finish_reason": "content_filter"}]},
            {**good, "choices": [None]},
            {**good, "usage": {**good["usage"], "total_tokens": 12}},
            {**good, "usage": {**good["usage"], "is_byok": True}},
        ):
            with self.assertRaises(live.FailedRequest):
                router.observation(response, good["model"], "dated", router.CHAT)
        embedding = {"model": "e", "usage": {"prompt_tokens": 7, "total_tokens": 7}}
        for data in (
            [],
            [{"index": 0, "embedding": []}],
            [{"index": True, "embedding": [0.5]}],
        ):
            with self.assertRaises(live.FailedRequest):
                router.observation(dict(embedding, data=data), "e", "e", router.EMBED)
        data = [{"index": 0, "embedding": [0.5]}]
        self.assertEqual(
            router.observation(dict(embedding, data=data), "e", "e", router.EMBED),
            {"live_tokens": 7, "served": "e"},
        )

    def test_embedding_vendor_names_are_scoped_to_route_and_upstream(self):
        for model_id, upstream, served in (
            ("openai/text-embedding-3-small", "OpenAI", "text-embedding-3-small"),
            ("baai/bge-m3", "DeepInfra", "BAAI/bge-m3"),
            ("perplexity/pplx-embed-v1-4b", "Perplexity", "pplx-embed-v1-4b"),
        ):
            data = snapshot()
            data[router.EMBED]["data"] = [model(model_id, router.EMBED)]
            local = router.ALIASES.get(model_id, served)
            report, _ = plan(models=f"{model_id}={local}", data=data)
            response = {
                "model": served,
                "provider": upstream,
                "usage": {"prompt_tokens": 7, "total_tokens": 7, "cost": 0},
                "data": [{"index": 0, "embedding": [0.5]}],
            }
            observed = router.observation(response, model_id, model_id, router.EMBED)
            self.assertEqual(observed["served"], served)
            report["results"] = [dict(row, **observed) for row in report["plan"]]
            report["status"] = "complete"
            self.assertEqual(live.replay(report, None, Local)["summary"]["failed"], 0)
            report["results"][0]["upstream"] = "other"
            with self.assertRaisesRegex(ValueError, "served model"):
                live.replay(report, None, Local)
            for change in ({"provider": "other"}, {"model": served + "-v3"}):
                with self.assertRaisesRegex(live.FailedRequest, "served model"):
                    router.observation(
                        dict(response, **change), model_id, model_id, router.EMBED
                    )
            self.assertFalse(
                router.served_matches(model_id, model_id, router.CHAT, served, upstream)
            )

    def test_replay_preserves_rejections_and_rejects_inconsistent_records(self):
        original = self.run_with(live.FailedRequest(400), usage())
        original["results"][1]["raw_delta_error"] = 50
        result = live.replay(original, None, Local)
        self.assertEqual(result["summary"]["failed"], 1)
        self.assertNotIn("raw_delta_error", result["results"][1])
        for field, value in (
            ("live_tokens", True),
            ("served", "other"),
            ("model", "other"),
            ("endpoint", "embeddings"),
        ):
            changed = json.loads(self.out.read_bytes())
            changed["results"][1][field] = value
            with self.assertRaises((live.FailedRequest, ValueError)):
                live.replay(changed, None, Local)
        original["results"][1] = original["results"][0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            live.replay(original, None, Local)

    def test_replay_rejects_contradictory_final_status(self):
        complete = self.run_with(usage(), usage())
        failed = [dict(complete["results"][0], error=400), complete["results"][1]]
        for status, rows in (
            ("complete", failed),
            ("partial", complete["results"]),
            ("partial", failed[:1]),
        ):
            with self.subTest(status=status, n=len(rows)), self.assertRaisesRegex(
                ValueError, "receipt status"
            ):
                live.validated_results(dict(complete, status=status, results=rows))

    def test_replay_rejects_a_boolean_in_place_of_a_planned_number(self):
        complete = self.run_with(usage(), usage())
        row = complete["results"][0]
        self.assertEqual(row["output_limit"], 1)
        row["output_limit"] = True
        with self.assertRaisesRegex(ValueError, "changed probe receipt"):
            live.validated_results(complete)

    def test_replay_checks_plan_coverage_and_successful_usage(self):
        truncated = self.run_with(usage(), usage())
        for field in ("plan", "results"):
            truncated[field].pop()
        with self.assertRaisesRegex(ValueError, "changed probe plan"):
            live.replay(truncated, None, Local)
        for change in (
            {"live_tokens": 0},
            {"live_tokens": 100000},
            {"completion_tokens": 2},
            {"cost_usd": "5"},
            {"cost_usd": None},
        ):
            report = json.loads(self.out.read_bytes())
            report["results"][0].update(change)
            with (
                self.subTest(change=change),
                self.assertRaises((live.FailedRequest, ValueError)),
            ):
                live.replay(report, None, Local)
        del report["results"][0]["cost_usd"]
        with self.assertRaisesRegex(live.FailedRequest, "incomplete chat"):
            live.replay(report, None, Local)

    def test_replay_matches_provider_input_without_consulting_current_prices(self):
        original = self.run_with(usage(), usage())
        with patch.object(
            live, "request_bodies", side_effect=AssertionError("live prices")
        ):
            self.assertEqual(
                live.replay(original, None, Local)["summary"], original["summary"]
            )
        with (
            patch.object(live, "payload", return_value={"messages": []}),
            self.assertRaisesRegex(ValueError, "probe changed"),
        ):
            live.replay(original, None, Local)

    def test_provider_resource_names(self):
        for provider, prefix, name in (
            ("openai", "openai/", "gpt-5-mini"),
            ("gemini", "models/", "gemini-2.5-pro"),
            ("anthropic", "anthropic/", "claude-sonnet-4-6"),
        ):
            info = {
                "provider": "google" if provider == "gemini" else provider,
                "id": name,
                "task": "generation",
            }
            (route,) = live.direct_routes(
                provider, {prefix + name: ""}, {name: info}.__getitem__
            )
            self.assertEqual(route.remote, name)

    def test_direct_snapshot_is_never_silently_replaced(self):
        info = {"provider": "google", "id": "gemini-2.5-pro", "task": "generation"}
        with self.assertRaisesRegex(ValueError, "canonical"):
            list(
                live.direct_routes(
                    "gemini", {"gemini-2.5-pro-20990101": ""}, lambda k: info
                )
            )
        (route,) = live.direct_routes(
            "gemini", {"gemini-2.5-pro-20990101": "gemini-2.5-pro"}, lambda k: info
        )
        self.assertEqual(route.match, "explicit")

    def test_canonical_mappings_require_a_provider_and_version_match(self):
        row = {**model("openai/example"), "canonical_slug": "openai/gpt-4o"}
        self.assertEqual(plan(data=snapshot(row))[0]["plan"][0]["match"], "canonical")
        row["id"] = "other/example"
        with self.assertRaisesRegex(ValueError, "unmapped"):
            plan(models=row["id"], data=snapshot(row))

    def test_interrupted_journal_recovery_never_retries(self):
        self.report["status"] = "running"
        live.write(self.out, self.report)
        row = dict(
            self.report["plan"][0],
            live_tokens=14,
            served="openai/gpt-4o",
            completion_tokens=0,
            cost_usd="0",
        )
        journal = self.out.with_name(self.out.name + ".pending")
        journal.write_text(json.dumps(row) + "\n" + '{"incomplete"')
        receipt = live.read_receipt(self.out)
        with patch.object(live, "http_json", side_effect=AssertionError("no retry")):
            report = live.replay(receipt, None, Local)
        self.assertEqual(report["unattempted"], 1)
        self.assertEqual(report["summary"]["requests"]["cases"], 1)

    def test_pending_call_is_never_counted_as_unattempted(self):
        observed = []

        def respond(*args, **kwargs):
            if args[0].endswith("/key"):
                return {"data": GOOD_KEY}
            # Simulate reading the on-disk state before a response arrives.
            receipt = live.read_receipt(self.out)
            observed.append(live.replay(receipt, None, Local))
            return usage()

        with patch.object(live, "http_json", side_effect=respond):
            live.execute(self.report, self.routes, self.out)
        for index, replay in enumerate(observed):
            self.assertEqual(replay["unattempted"], 1 - index)
            self.assertEqual(replay["summary"]["requests"]["cases"], index)
            self.assertEqual(replay["summary"]["failed"], 1)
            self.assertEqual(replay["results"][-1]["error"], "interrupted")

    def test_corrupt_journal_cannot_mark_a_different_call_pending(self):
        live.write(self.out, dict(self.report, status="running"))
        journal = self.out.with_name(self.out.name + ".pending")
        mark = '{"pending":0}\n'
        for bad in ('{"pending":1}\n', '{"pending":false}\n', mark * 2):
            journal.write_text(bad)
            with self.assertRaisesRegex(ValueError, "invalid pending"):
                live.read_receipt(self.out)

    def test_interrupted_execution_preserves_prior_rows(self):
        with self.assertRaises(KeyboardInterrupt):
            self.run_with(usage(), KeyboardInterrupt())
        receipt = live.read_receipt(self.out)
        self.assertEqual(receipt["status"], "stopped")
        self.assertEqual(receipt["summary"]["failed"], 1)
        self.assertEqual(receipt["summary"]["requests"]["cases"], 1)

    def test_unknown_pricing_shape_is_unavailable(self):
        for bad in ([], None, {"overrides": ["bad"]}, {"overrides": 12}):
            with self.assertRaises(ValueError):
                router.rates(bad)
