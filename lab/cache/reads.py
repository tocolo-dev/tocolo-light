"""Change only the input loads of Pair128 in an isolated release build."""

import argparse
import json

import balance
import compare
import numpy as np
import stand_run
from application import sweeps
from build import control
from cache_lab import HERE, LAB, PILOT, export_core
from labels import EXACT
from pair_check import values

CRATE = LAB / "reads-worker"
EXE = CRATE / "target/release/cascade"
TESTS = ("windows", "direct", "shifted", "three", "joined")
METHODS = ("regular", "pair128", *TESTS)
BASE = "78d31b7"


def source(path, src):
    if path.startswith("src/v3/") and path.endswith(".rs"):
        src = control(path, BASE).decode()
    if path == "src/v3/pair128.rs":
        src += (
            "\n#[allow(missing_docs)] pub mod reads {\n"
            + (HERE / "reads.rs").read_text()
            + "\n}\n"
        )
    if path == "src/v3/mod.rs":
        src += "\npub use pair128::reads::Reads;\n"
    return src


def build():
    export_core(CRATE, source)
    methods = [("pair128", "c")]
    methods.extend((k, f"light::v3::Reads::<{v}>(c)") for v, k in enumerate(TESTS, 1))
    branches = []
    for k, expr in methods:
        branches.append(f"""
        "{k}" => {{
            let profile = Estimator::new(model).unwrap().profile();
            let file = format!("plain/{{}}-plain128.tlp",profile.name());
            let data = fs::read(lab.join(file)).unwrap();
            let c = light::v3::experimental::Pair128::from_weights(&data).unwrap();
            assert_eq!(c.profile(),profile);
            let s = {expr};
            serve(args,&[("{k}",&|t| s.tokens(t))],start);
        }}
        """)
    template = (HERE / "compare.rs").read_text()
    marker = '        "compact" => {'
    assert template.count(marker) == 1
    compare.build(CRATE, template.replace(marker, "".join(branches) + marker))


def parity():
    files = []
    for m in (stand_run, balance):
        assert m.signature() == json.loads((m.ROOT / "manifest.json").read_bytes())
        files.extend(m.STUDY.path(g) for g in m.STUDY.groups)
    edge = LAB / "synthetic/plain.json"
    assert json.loads(edge.read_bytes()) == list(stand_run.synthetic())
    files.append(edge)
    n = 0
    for i in EXACT:
        actual = values(EXE, files, i, "pair128")
        with (
            np.load(stand_run.ROOT / f"{i}.npz") as a,
            np.load(balance.ROOT / f"{i}.npz") as b,
        ):
            saved = np.r_[a["plain128"], b["pair128"]]
        np.testing.assert_array_equal(actual[: len(saved)], saved)
        for k in TESTS:
            np.testing.assert_array_equal(actual, values(EXE, files, i, k), err_msg=k)
        n += len(actual)
    print(f"Equal predictions on {n} examples for each of {len(TESTS)} variants")


def prepare(group, profile):
    data = stand_run.STUDY.answers(profile, group)
    return {**data, **dict.fromkeys(METHODS[1:], data["plain128"])}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "check", "measure", "report"))
    if not __debug__:
        raise RuntimeError("Use checks")
    action = p.parse_args().op
    if action == "build":
        build()
    elif action == "check":
        parity()
    else:
        cases = [
            {"group": g, "profile": i} for g in stand_run.STUDY.groups for i in PILOT
        ]
        sweeps("reads", EXE, METHODS, cases, prepare, action == "measure")
