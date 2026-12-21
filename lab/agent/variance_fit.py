"""Fit a variance penalty on within-document differences, using training data only."""

import argparse
import subprocess

import family_fit
import family_labels
import passage_fit
import structure_fit
import tail_fit
import web_fit
from adapt_inputs import read
from build import digest, put
from confirm_build import change
from labels import EXACT
from residual_cases import pin
from traces import HERE, ROOT

PLAN = HERE / "VARIANCE.md"
CHOICE = HERE / "variance_base.json"
PINS = HERE / "variance_fits.json"
WORK = ROOT / "variance"
CODE = WORK / "fit.rs"
EXE = WORK / "fit"
KEYS = tuple("var" + str(i) for i in (0, 1, 4, 16, 64, 256))


def source():
    s = tail_fit.source().split("fn main() {")[0]
    # Keep the design and supervised counts exactly as before. Append the
    # zero response for each artificial difference, replacing no real target.
    s = change(
        s,
        "assert_eq!(target.len(), x.target.len());",
        "assert_eq!(target.len(), original_rows); target.resize(x.target.len(), [0]);",
    )
    return s + (HERE / "variance_fit.rs").read_text()


def choice():
    m = read(CHOICE)
    assert m["plan"] == digest(PLAN)
    assert m["training"] == digest(passage_fit.PINS)
    assert m["base"] in passage_fit.KEYS
    return m["base"]


def pack(k, i):
    assert k in KEYS
    return WORK / f"{k}-{i}.tlp"


def meta():
    assert CODE.read_text() == source()
    key = choice()
    for i in EXACT:
        assert pack("var0", i).read_bytes() == passage_fit.pack(key, i).read_bytes()
        for k in KEYS:
            b = pack(k, i).read_bytes()
            assert len(b) == 131080 and b[:8] == bytes([80, 16, 0, 16, i, 0, 0, 0])
    return {
        "source": digest(CODE),
        "choice": digest(CHOICE),
        "tables": {k: {str(i): digest(pack(k, i)) for i in EXACT} for k in KEYS},
    }


def run(jobs):
    passage_fit.main("check", jobs)
    web_fit.inputs()
    assert read(structure_fit.INPUTS)["binary"] == digest(structure_fit.BINARY)
    core = choice()
    sep, d = core[1:].split("p")
    put(CODE, source().encode())
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "-Dwarnings", CODE, "-o", EXE], check=True
    )
    subprocess.run(
        [
            EXE,
            family_labels.DESIGN,
            family_fit.BASE,
            WORK,
            web_fit.WORK,
            structure_fit.WORK,
            passage_fit.WORK,
            sep,
            *d,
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
    print("verified", len(KEYS) * len(EXACT), "tables")
