"""Time-independent checks for one correction per one, two or four pairs."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import alternate_fit
import numpy as np
import one_eval
import passage_fit
import sampling_probe as probe
import structure_eval as shared
import web_screen
from adapt_inputs import read
from build import digest, put
from cache_lab import csv_out
from confirm_build import change
from labels import EXACT
from residual_cases import pin
from traces import HERE, REPORT

WORK = alternate_fit.WORK
OUTPUT = REPORT / "alternate"
CODE = WORK / "check.rs"
EXE = WORK / "check"
FITS = {"t16p10": passage_fit, "rebase": alternate_fit}
LAYOUTS = {
    f"every{k}_{key}_{r}": (k, w, n, r)
    for k in (1, 2, 4)
    for key, (w, n) in one_eval.LAYOUTS.items()
    for r in (0, 1)
}


def call(name, text="s", fallback="before as u64"):
    k, w, n, r = LAYOUTS[name]
    size = w + 2 * int(k == 1)
    return f"alternate::count::<{k},{size},{n},{r}>(a,h,{text},|_|{fallback})"


def source():
    probe_src = probe.SRC.read_text()
    phase = (HERE / "phase_probe.rs").read_text().split("impl Table")[0]
    alpha = change(probe_src.split("fn main() {")[0], "fn phase(", "const fn phase(")
    body = probe_src[probe_src.index("fn main() {") :]
    checks = ",".join(call(name) for name in LAYOUTS)
    body = change(
        body,
        "for x in table.score(text) {",
        f"""
        let a:&[u8;65536]=table.pair.as_slice().try_into().unwrap();
        let h:&[u8;65536]=table.extra.as_slice().try_into().unwrap();
        let s=std::str::from_utf8(text).unwrap();
        let before=table.score(text)[1];
        let output=[{checks}];
        let expected=table.partial(text,&{list(LAYOUTS.values())},before);
        assert_eq!(output.map(|v|i64::try_from(v).unwrap()).as_slice(),expected.as_slice());
        for x in expected {{
        """,
    )
    return (
        alpha
        + phase
        + (HERE / "alternate_reference.rs").read_text()
        + "\nmod packet{ use super::phase;\n"
        + one_eval.locations()
        + "}\n"
        + "mod alternate{\n"
        + (HERE / "alternate.rs").read_text()
        + "}\n"
        + body
    )


def array(k):
    return WORK / f"{k}-counts.npy"


def direct(i, path, r):
    arr = run(i, r["fit"], [path])
    return arr[:, list(LAYOUTS).index(r["layout"])]


def run(i, k, paths):
    data = subprocess.check_output([EXE, FITS[k].pack(k, i), *paths])
    return np.frombuffer(data, dtype="<i8").reshape(-1, len(LAYOUTS))


def signature():
    assert CODE.read_text() == source()
    return {
        "training": digest(alternate_fit.PINS),
        "inputs": digest(one_eval.fit.WORK / "answers.json"),
        "layouts": list(LAYOUTS),
        "code": digest(CODE),
        "binary": digest(EXE),
        "results": {k: digest(array(k)) for k in FITS},
    }


def generate(jobs):
    assert one_eval.signature() == read(one_eval.fit.WORK / "answers.json")
    assert all(m.meta() == read(m.PINS) for m in FITS.values())
    put(CODE, source().encode())
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "-Dwarnings", CODE, "-o", EXE], check=True
    )
    paths = [shared.sources(*k) for k in shared.KEYS]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for k in FITS:
            scores = np.stack(list(pool.map(partial(run, k=k, paths=paths), EXACT)))
            if k == "t16p10":
                other = np.concatenate(
                    [
                        np.load(shared.scores(passage_fit, k, *key))
                        for key in shared.KEYS
                    ],
                    axis=1,
                )
                for m, s in (
                    ("every1_s32_0", "calibrated"),
                    ("every1_m16_0", "p16x"),
                    ("every1_m16_1", "p16m"),
                    ("every1_l16_0", "p16y"),
                ):
                    np.testing.assert_array_equal(
                        scores[:, :, list(LAYOUTS).index(m)],
                        other[:, :, shared.METHODS.index(s)],
                    )
            np.save(array(k), scores)
            print(k, scores.size, "verified", flush=True)
    pin(WORK / "checks.json", signature())


def report():
    assert read(WORK / "checks.json") == signature()
    refs = [shared.reference(*k) for k in shared.KEYS]
    cuts = np.cumsum([0, *[a.shape[1] for a in refs]])
    rows = []
    for k in FITS:
        values = np.load(array(k))
        assert values.shape == (len(EXACT), cuts[-1], len(LAYOUTS))
        for g, panels in shared.GROUPS.items():
            js = [j for j, (p, _) in enumerate(shared.KEYS) if p in panels]
            y = np.concatenate([refs[j] for j in js], axis=1)
            x = np.concatenate([values[:, cuts[j] : cuts[j + 1]] for j in js], axis=1)
            for j, name in enumerate(LAYOUTS):
                rows.append(
                    dict(
                        group=g, fit=k, layout=name, **web_screen.moments(y, x[:, :, j])
                    )
                )
    csv_out("accuracy.csv", rows, OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("run", "report"))
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or a.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if a.op == "run":
        generate(a.jobs)
    report()
