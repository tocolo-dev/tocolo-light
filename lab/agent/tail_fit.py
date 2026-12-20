"""Reuse the 19-response design and change only offline training weights."""

import argparse
import subprocess

import cpu_use
import family_fit
import family_labels
import tail_inputs as src
import tail_labels as labels
from adapt_inputs import read
from build import digest, put
from first_pass import meter
from labels import EXACT
from residual_cases import pin
from traces import HERE

CODE = src.BASE / "solve.rs"
EXE = src.BASE / "solve"
PINS = HERE / "tail_fits.json"
KEYS = [f"w{weight}-b{boost}" for weight in (0, 1, 4) for boost in (1, 4, 16)]
CONTROL = KEYS[0]


def source():
    return (
        family_fit.source().split("fn fit_one(")[0] + (HERE / "tail_fit.rs").read_text()
    )


def pack(k, i):
    return src.BASE / f"{k}-{i}.tlp"


def meta():
    return {
        "source": digest(CODE),
        "calibration": digest(labels.TRAIN),
        "control": digest(family_fit.PINS),
        "tables": {k: {str(i): digest(pack(k, i)) for i in EXACT} for k in KEYS},
    }


def validate():
    assert CODE.read_text() == source()
    for i in EXACT:
        reference = family_fit.pack(i).read_bytes()
        assert reference == pack(CONTROL, i).read_bytes()
        for k in KEYS:
            v = pack(k, i).read_bytes()
            assert v[:8] == reference[:8] and len(v) == len(reference)
            assert (v == reference) == (k == CONTROL)
    print(
        len(EXACT) * len(KEYS), "checked", len(EXACT), "identical controls", flush=True
    )


def check():
    family_fit.check()
    labels.check(True)
    assert meta() == read(PINS)
    validate()


def build():
    put(CODE, source().encode())
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "-Dwarnings", CODE, "-o", EXE], check=True
    )


def fit(jobs, observe):
    family_fit.check()
    labels.check(True)
    build()
    cmd = [
        EXE,
        family_labels.DESIGN,
        family_fit.BASE,
        src.BASE,
        str(jobs),
        *map(str, EXACT),
    ]
    if observe:
        cpu_use.observe(meter(), cmd)
    else:
        subprocess.run(cmd, check=True)
    validate()
    pin(PINS, meta())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "fit", "check"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--observe", action="store_true")
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive number of jobs")
    if args.op == "build":
        build()
    else:
        if args.op == "fit":
            fit(args.jobs, args.observe)
        check()
