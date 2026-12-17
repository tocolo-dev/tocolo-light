"""Exercise the stdin path on the prepared checkout, including all 19 families."""

import json
import subprocess
import sys

import confirm_benchmark
import workload
from energy import digest
from profiles import ROOT


def run(family, raw, *, success=True):
    result = subprocess.run(
        [sys.executable, str(ROOT / "lab/workload.py"), "--family", family, "--json"],
        input=raw,
        capture_output=True,
        check=False,
    )
    if success:
        assert result.returncode == 0, (family, result.returncode, result.stderr)
        return json.loads(result.stdout)
    assert result.returncode == 2
    assert result.stdout == b"" and b"DO_NOT_REPEAT" not in result.stderr
    return result.stderr


def check():
    first = "Please summarize this report and list three next steps for me."
    second = "3e23a8a1a494336e4f45c14170afef8a1427dc9e8341f99b9e83193a4cbca7"
    examples = (json.dumps(first) + "\n" + json.dumps(second)).encode()
    panel = run("o200k", examples)
    assert panel["texts"] == 2 and panel["reference_tokens"] == 52
    assert panel["counts_20_plus"] == 1 and panel["utf8_bytes"] == 124
    methods = panel["methods"]
    assert methods["chars4"] == methods["bytes4"]
    assert methods["chars4"]["wape"] == 100 * 28 / 52
    assert methods["chars4"]["bias_pct"] == -100 * 20 / 52
    assert methods["chars4"]["under_by_over_10_pct_20_plus"] == 1
    assert methods["next_fast"]["wape"] == 0
    assert methods["next_balanced"]["worst_abs_tokens"] == 1
    assert methods["next_balanced"]["within_1_under_20"] == 100
    empty = run("o200k", b'""\r\n')
    assert empty["reference_tokens"] == 0
    assert empty["methods"]["next_fast"]["wape"] is None
    for raw in (
        b"DO_NOT_REPEAT",
        b'{"name":"DO_NOT_REPEAT"}',
        b'"\xffDO_NOT_REPEAT"',
        b"123",
        b"\n",
    ):
        message = run("o200k", b'"DO_NOT_REPEAT"\n' + raw, success=False)
        assert b"line 2" in message
    assert b"standard input" in run("o200k", b"", success=False)
    print(
        "Verified streaming input, equal lengths, invalid input and empty strings",
        flush=True,
    )

    (path,) = confirm_benchmark.paths("confirm")
    suite = json.loads((ROOT / "docs/confirm.json").read_bytes())["timings"]["confirm"]
    texts = json.loads(path.read_bytes())
    raw = b"".join(json.dumps(s, ensure_ascii=False).encode() + b"\n" for s in texts)
    expected = {path.name: digest(path)}
    assert set(suite) == set(workload.FAMILIES)
    for name, row in suite.items():
        assert row["files"] == expected
        result = run(name, raw)
        assert result["family"] == name
        assert result["texts"] == row["documents"] == len(texts)
        scores = result["methods"]
        common = set(scores).intersection(row["methods"])
        assert common == {
            "bytes4",
            "chars4",
            "next_fast",
            "blocks",
            "next_balanced",
            "sampled",
        }
        for k in common:
            assert round(scores[k]["wape"], 4) == row["methods"][k]["wape"], (name, k)
        print(
            name, len(texts), "inputs and", len(common), "controls verified", flush=True
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    check()
