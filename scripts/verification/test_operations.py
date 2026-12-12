"""Check the JSON operation manifest against independent cases and the real decoder."""

import os
import re
import unittest
from functools import partial
from pathlib import Path

from common import FIXTURES, ROOT, expect, operation_cases, read, rejects

CONTRACT = read(ROOT / "verification/operations.json")
OPS = CONTRACT["operations"]
TAG = CONTRACT["tag"]
LIBRARY = Path(os.environ.get("LEXCOUNT_LIBRARY", ""))
CACHE = Path(os.environ.get("LEXCOUNT_TEST_CACHE", ""))


class OperationContract(unittest.TestCase):
    def check_result(self, kind, value, *, partial=False):
        if kind.endswith("[]"):
            self.assertIsInstance(value, list)
            for row in value:
                self.check_result(kind[:-2], row, partial=partial)
        elif kind == "ByteRange":
            self.assertIsInstance(value, list)
            self.assertEqual(len(value), 2)
            self.assertTrue(all(type(i) is int for i in value))
            self.assertTrue(0 <= value[0] <= value[1])
        elif kind in ("boolean", "string"):
            self.assertIs(type(value), bool if kind == "boolean" else str)
        else:
            self.assertIsInstance(value, dict)
            fields = CONTRACT["objects"][kind]
            if not partial:
                self.assertLessEqual(set(fields), value.keys())
            if kind in CONTRACT["units"]:
                self.assertIn(value["unit"], CONTRACT["units"][kind])
                self.assertIs(type(value["tokens"]), int)
                self.assertGreaterEqual(value["tokens"], 0)

    def test_contract_fixtures(self):
        # test_binding_surface independently checks fixture coverage against Request.
        self.assertEqual(
            (CONTRACT["abi"], TAG, CONTRACT["error"]), (2, "op", {"error": "string"})
        )
        successes = set()
        for case in operation_cases():
            with self.subTest(case=case["id"]):
                payload = case["payload"]
                op = payload[TAG]
                schema = OPS[op]
                required = set(schema["required"])
                optional = schema.get("optional", {})
                self.assertTrue(required.isdisjoint(optional))
                self.assertLessEqual(set(optional.values()), {"nullable", "default"})
                self.assertLessEqual(required, payload.keys())
                self.assertLessEqual(payload.keys() - {TAG}, required | optional.keys())
                self.assertNotEqual("error" in case, "expected" in case)
                if "error" in case:
                    self.assertIsInstance(case["error"], str)
                    self.assertTrue(case["error"])
                else:
                    self.check_result(schema["result"], case["expected"], partial=True)
                    successes.add(op)
        self.assertEqual(successes, OPS.keys())

    @unittest.skipUnless(
        LIBRARY.is_file(), "set LEXCOUNT_LIBRARY for native decoder checks"
    )
    def test_native_arguments(self):
        from lexcount import Counter

        examples = {
            c["payload"][TAG]: c["payload"]
            for c in operation_cases()
            if "expected" in c
        }
        with Counter("gpt-4o", library=LIBRARY) as counter:
            for op, schema in OPS.items():
                with self.subTest(operation=op):
                    optional = schema.get("optional", {})
                    # Serde lists every accepted key when rejecting an unknown one.
                    # Read only quoted field names, independent of ordering and wording.
                    with self.assertRaisesRegex(ValueError, "unknown field") as error:
                        counter.count({TAG: op, "__probe": True})
                    fields = set(re.findall(r"`([^`]+)`", str(error.exception)))
                    self.assertEqual(
                        fields, {"__probe", *schema["required"], *optional}
                    )
                    for key in schema["required"]:
                        missing = dict(examples[op])
                        del missing[key]
                        rejects(
                            partial(counter.count, missing), f"missing field `{key}`"
                        )
                    for key, mode in optional.items():
                        # Stop before execution regardless of the model's capabilities.
                        # A nullable field accepts null and reaches the trailing probe.
                        payload = {TAG: op, key: None, "__probe": True}
                        message = (
                            "unknown field" if mode == "nullable" else "invalid type"
                        )
                        rejects(partial(counter.count, payload), message)

    @unittest.skipUnless(
        LIBRARY.is_file() and os.environ.get("LEXCOUNT_TEST_CACHE") and CACHE.is_dir(),
        "requires the provisioned release cache",
    )
    def test_native_results(self):
        from lexcount import CounterPool

        with CounterPool(CACHE, library=LIBRARY) as pool:
            for case in operation_cases():
                with self.subTest(case=case["id"]), pool.open(case["model"]) as counter:
                    payload = dict(case["payload"])
                    if "path" in payload:
                        payload["path"] = str(FIXTURES / payload["path"])
                    if "error" in case:
                        rejects(partial(counter.count, payload), case["error"])
                        continue
                    spec = OPS[payload[TAG]]
                    value = counter.count(payload)
                    self.check_result(spec["result"], value)
                    expect(value, case["expected"])
                    # The JSON decoder accepts omissions even if a provider
                    # requires that option for this particular operation.
                    minimal = {k: payload[k] for k in [TAG, *spec["required"]]}
                    if minimal != payload:
                        try:
                            counter.count(minimal)
                        except ValueError as error:
                            self.assertNotIn("missing field", str(error))
