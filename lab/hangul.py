"""Time equivalent loops for Hangul with ordinary spaces. No new prices."""

import argparse
import json
import sys

import family_timing
import lexicon_benchmark as parent
import lexicon_report
import numpy as np
from arch_checks import test_native
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from language_benchmark import capture
from language_report import read_predictions
from lexicon_benchmark import EXACT, paths, weights
from profiles import PROFILES, ROOT
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

DIR = OUT / "hangul"
NATIVE = OUT / "hangul-native"
EXE = NATIVE / "target/release/v2-benchmark"
FROZEN = DIR / "frozen.json"
SCORES = DIR / "scores.json"
REPORT = ROOT / "docs/hangul.json"
GROUPS = (*parent.VALIDATE, *parent.GROUPS)
TIMED = ("directives_ko", "related_ko", "everyday")
JOBS = tuple(
    (g, i)
    for g in TIMED
    for i in (EXACT if g == "directives_ko" else (*REPRESENTATIVE, 13, 18))
)
LOOPS = ("spaces", "variable", "following", "double", "ascii_gaps", "choose_end")
OPS = ("selective", "separated", *LOOPS)


def build():
    parent.check_frozen()
    src = parent.NATIVE / "light"
    dest = NATIVE / "light"
    for file in (src / "Cargo.toml", src / "build.rs", *(src / "src").rglob("*")):
        if file.is_file():
            put(dest / file.relative_to(src), file.read_bytes())
    stem = dest / "src/v2/lexicon"
    assert (
        stem.with_suffix(".rs").read_bytes() == (ROOT / "lab/lexicon.rs").read_bytes()
    )
    mod = stem.with_suffix(".rs")
    put(mod, mod.read_bytes() + b"\npub mod hangul;\n")
    put(stem / "hangul.rs", (ROOT / "lab/hangul.rs").read_bytes())
    native(True, folder=NATIVE, light=dest, source="hangul_bench.rs")
    test_native(NATIVE)


def frozen():
    prior = parent.check_frozen()
    return {
        "reference": prior["reference"],
        "parent": digest(parent.FROZEN),
        "inputs": prior["inputs"],
        "parameters": prior["parameters"],
        "sources": {
            k: digest(ROOT / "lab" / k)
            for k in ("hangul.rs", "hangul_bench.rs", "hangul.py")
        },
        "executable": digest(EXE),
        "operations": list(OPS),
        "timed": list(TIMED),
    }


def timed(g):
    assert g in TIMED
    return (*OPS, "regular")


def runfile(g, i, j):
    return DIR / f"meter-{g}-{i}-{j}.json"


def reference(g, i, sha, files):
    y, control = lexicon_report.reference(g, i, sha, files)
    names = (*OPS, "accepted", "chosen")
    values = read_predictions(DIR / f"{g}-{i}.bin", names, sha, files, len(y))
    pred = dict(zip(names, values.astype(np.int64), strict=True))
    for k in OPS:
        target = "separated" if k in LOOPS else k
        np.testing.assert_array_equal(pred[k], control[target])
    assert np.isin(pred["accepted"], [1, 2]).all()
    assert np.isin(pred["chosen"], [1, 2]).all()
    return y, pred


def verify(data, tables):
    answer = {}
    for g in GROUPS:
        n = None
        chosen = None
        hashes = {}
        for i in EXACT:
            y, p = reference(g, i, tables[i], data["inputs"][g])
            if n is None:
                n = len(y)
                chosen = np.stack([p["accepted"], p["chosen"]])
            np.testing.assert_array_equal(
                chosen, np.stack([p["accepted"], p["chosen"]])
            )
            assert n == len(y)
            hashes[PROFILES[i][0]] = digest(DIR / f"{g}-{i}.bin")
        answer[g] = {
            "texts": n,
            "following": int((chosen[0] == 2).sum()),
            "choose_end": int((chosen[1] == 2).sum()),
            "have_spaces": sum(
                " " in s for f in paths(g) for s in json.loads(f.read_bytes())
            ),
            "same_counts": n * len(EXACT) * len(LOOPS),
            "outputs": hashes,
        }
        print(g, n, answer[g]["following"], flush=True)
    return answer


def run(stage, check, resume):
    if stage == "build":
        build()
        return
    state = frozen()
    if stage == "freeze":
        export(FROZEN, state, check)
        return
    assert state == json.loads(FROZEN.read_bytes())
    tables = {i: state["parameters"][PROFILES[i][0]] for i in EXACT}
    if stage == "score":
        for g in GROUPS:
            capture(
                EXE,
                g,
                paths(g),
                (*OPS, "accepted", "chosen"),
                tables.__getitem__,
                DIR,
                EXACT,
                light,
            )
        assert state == frozen()
        return
    if stage == "measure":
        record(EXE, JOBS, resume, weights, runfile, paths, timed)
        assert state == frozen()
        return
    state["validation"] = verify(state, tables)
    if stage == "report":
        assert state == json.loads(SCORES.read_bytes())
        state.update(
            family_timing.measure(sys.modules[__name__], JOBS, tables, reference)
        )
        assert state["timing_protocol"]["executable"] == state["executable"]
    export(REPORT if stage == "report" else SCORES, state, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stages",
        nargs="+",
        choices=("build", "freeze", "score", "scores", "measure", "report"),
    )
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    DIR.mkdir(parents=True, exist_ok=True)
    for stage in args.stages:
        run(stage, args.check, args.resume)
