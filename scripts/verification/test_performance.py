import unittest

from compare_performance import summarize


class PairedTimings(unittest.TestCase):
    def test_benchmarks_reject_proxy_or_different_pin(self):
        from common import check_benchmark_method

        digest = "a" * 64
        check_benchmark_method("qwen-max", "tiktoken:" + digest, digest)
        for method in ("o200k_base_proxy_missing_asset", "tiktoken:" + "b" * 64):
            with (
                self.subTest(method=method),
                self.assertRaisesRegex(AssertionError, "pinned artifact"),
            ):
                check_benchmark_method("qwen-max", method, digest)

    def test_repeated_slowdown_only(self):
        flat = ([100] * 12, [100] * 12)
        slow = ([100] * 12, [110] * 12)
        self.assertFalse(summarize([flat, slow, flat])["investigate"])
        self.assertFalse(summarize([slow, flat, slow])["investigate"])
        result = summarize([slow, flat, slow, slow])
        self.assertTrue(result["investigate"])
        self.assertEqual(result["median_change_pct"], 10)
        self.assertEqual(result["median_ns"], [100, 110])

    def test_three_percent_is_not_above_three_percent(self):
        pairs = [([100] * 12, [103] * 12)] * 5
        self.assertFalse(summarize(pairs)["investigate"])

    def test_reject_changed_and_unstable_answers(self):
        from compare_performance import measure

        class Stub:
            method = "same"
            sampled = 1

            def text(self, _):
                return {"tokens": 1, "method": self.method}

            def estimate_sampled(self, _):
                return {"tokens": self.sampled}

        a, b = Stub(), Stub()
        b.method = "proxy"
        with self.assertRaisesRegex(AssertionError, "fidelity"):
            measure([a, b], "query", "x", 1, 3, None)
        b.method = "same"
        b.sampled = 2
        with self.assertRaisesRegex(AssertionError, "operation changed"):
            measure([a, b], "sample", "x", 1, 3, None)
        answers = iter((1, 2))
        a.estimate_sampled = lambda _: {"tokens": next(answers)}
        b.sampled = 1
        with self.assertRaisesRegex(AssertionError, "unstable"):
            measure([a, b], "sample", "x", 1, 3, None)

    def test_request_fidelity_and_breakdown_are_observable(self):
        from compare_performance import measure

        class Stub:
            quality = "estimate"
            framing = 8

            def text(self, _):
                return {"tokens": 1}

            def user_message(self, _):
                return {"tokens": 9, "quality": self.quality}

            def anthropic_messages_detailed(self, _):
                return {"total": 9, "breakdown": {"framing": self.framing}}

        a, b = Stub(), Stub()
        b.quality = "exact"
        b.framing = 7
        for case in ("user-message", "messages"):
            with (
                self.subTest(case=case),
                self.assertRaisesRegex(AssertionError, "operation changed"),
            ):
                measure([a, b], case, "{}", 1, 3, None)

    def test_specialist_profiles_and_controls(self):
        from compare_performance import (
            ENGINES,
            EXTENDED,
            HISTORICAL,
            ROOT,
            read,
            workloads,
        )

        catalog = {row["id"]: row for row in read(ROOT / "data/models.json")}
        cases = list(workloads(extended=True))
        default = {(m, label) for m, label, *_ in workloads()}
        engines = ENGINES | EXTENDED | HISTORICAL
        self.assertEqual(set(ENGINES), {m for m, _ in default})
        self.assertEqual(set(engines), {m for m, *_ in cases})
        self.assertEqual(len(cases), len({(m, label) for m, label, *_ in cases}))
        self.assertFalse(set(HISTORICAL) & set(ENGINES))
        self.assertIn(("claude-sonnet-5-5", "messages"), default)
        self.assertIn(("claude-opus-5-5", "messages"), default)
        for model in (
            "qwen4-max",
            "qwen3.8-flash",
            "claude-fable-5-2",
            "claude-haiku-5-5",
        ):
            self.assertIn((model, "user-message"), default)
        for model in engines:
            self.assertIn(model, catalog)
            self.assertTrue(
                any(
                    m == model and label == "empty-scalar" and not text
                    for m, label, text, _ in cases
                )
            )
        self.assertTrue(
            {"WordPiece", "Unigram", "SentencePiece", "Metaspace BPE"}
            <= set(EXTENDED.values())
        )
        long_docs = {m: text for m, label, text, _ in cases if label == "long-multilingual"}
        self.assertEqual(
            set(long_docs), {"gpt-4o", "Qwen/Qwen4-35B-A3B", "text-embedding-3-small"}
        )
        self.assertGreater(len(long_docs["gpt-4o"].encode()), 320 * 1024)
        for model in EXTENDED:
            expected = {"query", "document", "empty-scalar"}
            if model in long_docs:
                expected.add("long-multilingual")
            self.assertEqual(expected, {label for m, label, *_ in cases if model == m})
        self.assertTrue(any(catalog[m]["task"] == "embedding" for m in EXTENDED))
