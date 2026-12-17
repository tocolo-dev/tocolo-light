"""Compare longer contexts on existing validation groups. Leave transfer sealed."""

import argparse
import json

import command_benchmark as earlier
import command_report
import family_timing
import language_report as score
import numpy as np
import piece_benchmark
import preview
import six_benchmark as suite
from boundary_count import EXACT
from boundary_report import export
from energy import BASE, digest
from panel_report import checksum
from profiles import PROFILES, ROOT
from six_benchmark import DIR, OLD, OPS, TRIALS, VALIDATE, paths, weights

REPORT = ROOT / "docs/six.json"
FROZEN = DIR / "validation.json"


def load(group, i, sha, files, size):
    pred = score.read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, size)
    rows = dict(zip(OPS, pred, strict=True))
    if group != "128000":
        control = score.read_predictions(
            earlier.DIR / f"{group}-{i}.bin",
            earlier.OPS,
            earlier.weights(i),
            files,
            size,
        )
        for op in OLD:
            np.testing.assert_array_equal(rows[op], control[earlier.OPS.index(op)])
    n = command_report.sizes(group)
    small = (n <= 48) & (PROFILES[i][0] != "mistral-legacy")
    for op in ("tag", "deep"):
        np.testing.assert_array_equal(
            rows[op + "48"], np.where(small, rows["expanded"], rows[op])
        )
    selection = n <= 2048
    np.testing.assert_array_equal(rows["deep"][selection], rows["deep2048"][selection])
    long = n > 4096
    for op in ("plain", "tag", "deep", "delta"):
        np.testing.assert_array_equal(rows[op][long], rows[op + "_both"][long])
    np.testing.assert_array_equal(rows["trio"][n <= 1536], rows["trio1536"][n <= 1536])
    return pred


def reference(group, i, sha, files):
    if group == "128000":
        old = json.loads(earlier.runfile(group, i, 0).read_bytes())["counts"]
        truth = np.array(old["regular"], dtype=np.int64)
    else:
        folder = earlier.DIR if group == "challenge" else piece_benchmark.DIR
        truth = np.fromfile(folder / f"truth-{i}.bin", "<u4").astype(np.int64)
    pred = dict(zip(OPS, load(group, i, sha, files, len(truth)), strict=True))
    if group == "128000":
        for op in pred.keys() & old.keys():
            np.testing.assert_array_equal(pred[op], old[op])
        pred["sampled"] = old["sampled"]
    return truth, pred


def report(validation):
    hashes = {i: weights(i) for i in EXACT}
    for i in EXACT:
        preview.verify(i)
    output = {
        "reference": BASE,
        "shared_parameter_manifest_sha256": digest(preview.PARAMETERS),
        "table_manifest_sha256": {
            PROFILES[i][0]: checksum(h) for i, h in hashes.items()
        },
    }
    for group in VALIDATE:
        files = {p.name: digest(p) for p in paths(group)}
        result = score.aggregate(
            group, hashes, files, OPS, load, *command_report.inputs(group)
        )
        output[group] = result
        print(group, result["documents"], flush=True)
        for name, data in result["methods"].items():
            print(name, data["wape"], data["max_wape"], data.get("mae_under_20"))
    if validation:
        return output
    assert output == json.loads(FROZEN.read_bytes())
    output.update(family_timing.measure(suite, TRIALS, hashes, reference))
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    validation = args.stage == "validation"
    export(FROZEN if validation else REPORT, report(validation), args.check)
