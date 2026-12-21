"""Fit the original pair-plus-context design using a pair-only prior."""

import argparse
import subprocess

import family_fit
import family_labels
import one_fit
import passage_fit
import structure_fit
import web_fit
from adapt_inputs import read
from build import digest, put
from confirm_build import change
from labels import EXACT
from residual_cases import pin
from traces import HERE, ROOT

PLAN = HERE / "ALTERNATE.md"
WORK = ROOT / "alternate"
CODE = WORK / "fit.rs"
EXE = WORK / "fit"
PINS = HERE / "alternate_fits.json"
KEYS = ("rebase",)


def source():
    # The caller supplies a separate root for the prior, labels and outputs.
    src = passage_fit.source()
    src = change(
        src,
        "let schedule = [(0, 0), (1, 0), (4, 0), (0, 1), (1, 1), (4, 4)];",
        "let schedule = [(1,0)];",
    )
    src = change(src, "data.len() * schedule.len() * 2", "data.len() * schedule.len()")
    src = change(
        src, 'format!("t{sep}p{ctx}{doc}-{i}.tlp")', 'format!("rebase-{i}.tlp")'
    )
    return src


def pack(k, i):
    assert k in KEYS
    return WORK / f"{k}-{i}.tlp"


def prior(i):
    pair = one_fit.pack(0, i).read_bytes()[8:]
    assert len(pair) == 65536
    return bytes([80, 16, 0, 16, i, 0, 0, 0]) + pair + bytes(65536)


def meta():
    assert CODE.read_text() == source()
    for i in EXACT:
        b = pack("rebase", i).read_bytes()
        initial = prior(i)
        assert len(b) == len(initial) and b[:8] == initial[:8]
        assert (WORK / f"original-{i}.tlp").read_bytes() == initial
    return {
        "plan": digest(PLAN),
        "source": digest(CODE),
        "training": digest(passage_fit.GOLD),
        "prior": digest(one_fit.PINS),
        "tables": {"rebase": {str(i): digest(pack("rebase", i)) for i in EXACT}},
    }


def run(jobs):
    assert one_fit.meta() == read(one_fit.PINS)
    passage_fit.main("check", jobs)
    web_fit.inputs()
    for i in EXACT:
        put(WORK / f"original-{i}.tlp", prior(i))
        put(WORK / f"all4-1-{i}.tlp", family_fit.pack(i).read_bytes())
        put(WORK / f"counts-{i}.bin", family_labels.target(i).read_bytes())
        put(WORK / f"train/reference-{i}.bin", passage_fit.target(i).read_bytes())
    for name in ("context.bin", "documents.bin"):
        put(WORK / name, (passage_fit.WORK / name).read_bytes())
    put(CODE, source().encode())
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "-Dwarnings", CODE, "-o", EXE], check=True
    )
    subprocess.run(
        [
            EXE,
            family_labels.DESIGN,
            WORK,
            WORK,
            web_fit.WORK,
            structure_fit.WORK,
            str(jobs),
            *map(str, EXACT),
        ],
        check=True,
    )
    pin(PINS, meta())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("fit", "check"))
    parser.add_argument("--jobs", type=int, default=1)
    a = parser.parse_args()
    if not __debug__ or a.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if a.op == "fit":
        run(a.jobs)
    assert read(PINS) == meta()
    print("verified", len(EXACT), "tables")
