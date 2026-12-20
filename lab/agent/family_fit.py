"""Keep the original five scores bit-identical while fitting the other families."""

import argparse
import subprocess

import cpu_use
import family_labels as labels
import natural_fit
import numpy as np
import stand
from adapt_inputs import read
from build import digest, put
from confirm_build import change
from first_pass import meter
from labels import EXACT
from residual_cases import pin
from traces import HERE
from truth import MODELS

BASE = labels.BASE
PINS = HERE / "family_fit.json"
CODE = BASE / "family.rs"
SOLVER = BASE / "solve"
CHOICE = "all4-1"


def source():
    # Change only the number of simultaneous responses per fit, column
    # ownership and executable entry point. Reuse both observe() and fit().
    s = (HERE / "adapt_fit.rs").read_text().split("fn main() {")[0]
    s = change(s, "const MODELS: usize = 5;", "const MODELS: usize = 1;")
    s = change(
        s, "columns: Vec<Vec<(u32, i32)>>,", "columns: Arc<Vec<Vec<(u32, i32)>>>,"
    )
    s = change(
        s,
        "columns: vec![Vec::new(); COLS],",
        "columns: Arc::new(vec![Vec::new(); COLS]),",
    )
    s = change(
        s, "self.columns[j].push", "Arc::get_mut(&mut self.columns).unwrap()[j].push"
    )
    return s + (HERE / "family_fit.rs").read_text()


def original(i):
    return stand.PACKS / stand.filename(i, "plain128")


def pack(i):
    return BASE / f"{CHOICE}-{i}.tlp"


def metadata():
    return {
        "labels": digest(labels.PINS),
        "source": digest(CODE),
        "five": digest(natural_fit.PINS),
        "name": CHOICE,
        "original": {str(i): digest(original(i)) for i in EXACT},
        "tables": {str(i): digest(pack(i)) for i in EXACT},
    }


def validate():
    known = read(stand.HERE / "plain_packs.json")
    for i in EXACT:
        f = original(i)
        assert known[f.name] == digest(f)
        assert (BASE / f"original-{i}.tlp").read_bytes() == f.read_bytes()
        ref = read(natural_fit.PINS)
        before = f.read_bytes()
        after = pack(i).read_bytes()
        assert len(after) == len(before) == 131080 and before[:8] == after[:8]

        def decode(b):
            return np.r_[
                np.frombuffer(b, "u1", 65536, 8).astype(int),
                np.frombuffer(b, "i1", 65536, 65544).astype(int),
            ]

        change = abs(decode(before) - decode(after))
        assert 0 < change.max() <= 16
        if i in MODELS:
            assert digest(pack(i)) == ref["tables"][CHOICE][str(i)]
    print("19 valid packs, five reproduced byte for byte", flush=True)


def check():
    assert read(labels.PINS) == labels.meta()
    assert CODE.read_text() == source() and metadata() == read(PINS)
    validate()


def train(jobs, observe):
    labels.check()
    put(CODE, source().encode())
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "-Dwarnings", CODE, "-o", SOLVER], check=True
    )
    for i in EXACT:
        put(BASE / f"original-{i}.tlp", original(i).read_bytes())
    cmd = [SOLVER, labels.DESIGN, BASE, str(jobs), *map(str, EXACT)]
    if observe:
        cpu_use.observe(meter(), cmd)
    else:
        subprocess.run(cmd, check=True)
    validate()
    pin(PINS, metadata())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("fit", "check"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--observe", action="store_true")
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive number of jobs")
    if args.op == "fit":
        train(args.jobs, args.observe)
    check()
