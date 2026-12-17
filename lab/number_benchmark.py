"""Check the pure-digit guard against the frozen revision and independent counts."""

import argparse
import json
import subprocess

import field_benchmark as field
import numerals
import preview
from boundary_report import export
from energy import digest, put
from language_benchmark import capture
from number_inputs import DIR, FAMILIES, samples
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import native
from world_benchmark import light

NATIVE = DIR.parent / "number-native"
REPORT = ROOT / "docs/numbers.json"
BEFORE = ("new_fast", "new_balanced")
AFTER = ("fast", "balanced", "whole_fast", "whole_balanced", "regular")
FILES = [DIR / "inputs.json"]


def tables(i):
    return preview.verify(i, revised=True)


def build():
    core = preview.core(NATIVE, revised=True)
    preview.enable_splice(core)
    numerals.install(core)
    return native(False, folder=NATIVE, source="number_bench.rs", light=core)


def test():
    for task in (
        ["test", "--release", "--lib", "-p", "tocolo-light"],
        ["clippy", "--release", "--bin", "v2-benchmark", "--", "-D", "warnings"],
        [
            "clippy",
            "--release",
            "-p",
            "tocolo-light",
            "--lib",
            "--tests",
            "--",
            "-D",
            "warnings",
        ],
    ):
        subprocess.run(
            ["cargo", task[0], "--offline", *task[1:]], check=True, cwd=NATIVE
        )


def score():
    frozen = field.check_frozen()
    exe = build()
    before = field.NATIVE / "target/release/v2-benchmark"
    assert digest(before) == frozen["executable"]
    capture(
        before, "numbers", FILES, BEFORE, field.weights, DIR / "before", FAMILIES, light
    )
    capture(exe, "numbers", FILES, AFTER, tables, DIR / "after", FAMILIES)
    put(DIR / "build.sha256", digest(exe).encode())


def report():
    import numpy as np
    from language_report import read_predictions
    from query_report import stats

    cases = samples()
    texts = json.loads(FILES[0].read_bytes())
    assert texts == [t for _, t in cases]
    kinds = np.array([k for k, _ in cases])
    lengths = np.array([len(s.encode()) for s in texts])
    files = {p.name: digest(p) for p in FILES}
    sha = digest(NATIVE / "target/release/v2-benchmark")
    assert sha == (DIR / "build.sha256").read_text()
    result = {
        "reference": BASE,
        "before": field.check_frozen()["executable"],
        "after": sha,
        "texts": len(texts),
        "inputs": files,
        "families": {},
    }
    for i in FAMILIES:
        source = DIR / f"truth-{i}.bin"
        expected = np.fromfile(source, "<u4").astype(np.int64)
        data = {}
        for label, ops, params in (
            ("before", BEFORE, field.weights(i)),
            ("after", AFTER, tables(i)),
        ):
            pred = read_predictions(
                DIR / label / f"numbers-{i}.bin", ops, params, files, len(texts)
            )
            data.update(zip(ops, pred.astype(np.int64), strict=True))
        np.testing.assert_array_equal(expected, data.pop("regular"))
        for mode, cap in (("fast", 2048), ("balanced", 4096)):
            part = lengths <= cap
            # Beyond the sample budget the old shortcut could miss the
            # only non-digit. Track those changes separately by category.
            unchanged = ((kinds == "mixed") & part) if i in (16, 22) else lengths > 0
            np.testing.assert_array_equal(
                data[mode][unchanged], data["new_" + mode][unchanged]
            )
            np.testing.assert_array_equal(data[mode][part], data["whole_" + mode][part])
        groups = {}
        for name in sorted(set(kinds.tolist())):
            selected = kinds == name
            row = {
                "texts": int(selected.sum()),
                "reference": int(expected[selected].sum()),
                "changed": {
                    k: int((data[k][selected] != data["new_" + k][selected]).sum())
                    for k in ("fast", "balanced")
                },
            }
            for k, p in data.items():
                score = stats(expected[None, selected], p[None, selected])
                row[k] = {key: score[key] for key in ("wape", "bias", "mae")}
            groups[name] = row
        result["families"][PROFILES[i][0]] = {
            "tables": tables(i),
            "independent": digest(source),
            "groups": groups,
            "changed": {
                k: int((data[k] != data["new_" + k]).sum())
                for k in ("fast", "balanced")
            },
        }
        print(
            PROFILES[i][0],
            {
                k: (v["new_balanced"]["wape"], v["balanced"]["wape"])
                for k, v in groups.items()
            },
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tasks", nargs="+", choices=("test", "score", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    for name in args.tasks:
        if name == "test":
            build()
            test()
        elif name == "score":
            score()
        else:
            export(REPORT, report(), args.check)
