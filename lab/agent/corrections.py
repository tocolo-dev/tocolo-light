"""Shrink hash corrections where skipping one would be particularly noisy."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import alternate_eval
import family_fit
import family_labels
import numpy as np
import passage_fit
import structure_eval as shared
import structure_fit
import web_fit
from adapt_inputs import read
from build import digest, put
from cache_lab import csv_out
from confirm_build import change
from labels import EXACT
from residual_cases import pin
from traces import HERE, REPORT, ROOT
from web_screen import moments

PLAN = HERE / "CORRECTIONS.md"
WORK = ROOT / "corrections"
OUTPUT = REPORT / "corrections"
PINS = HERE / "correction_fits.json"
KEYS = tuple(f"shrink{w}" for w in (0, 1, 4, 16, 64, 256))
CODE = WORK / "fit.rs"
EXE = WORK / "fit"


def source():
    text = passage_fit.source()
    replacements = [
        ("mode: &str, penalty: f64", "mode: &str, penalty: f64, strength:f64"),
        (
            "indices.push((j, diag));",
            """
        let b=if j<SIDE {0.} else {
            strength*column.iter().map(|&(row, count)| self.scale[row as usize]*f64::from(count.abs())).sum::<f64>()
        };
        indices.push((j,diag,b));""",
        ),
        ("for &(j, diag) in &indices {", "for &(j,diag,b) in &indices {"),
        (
            "(moment[i] + diag * f64::from(old)) / (diag + penalty)",
            "(moment[i] + diag * f64::from(old)-b*f64::from(prior[i]))/(diag+penalty+b)",
        ),
        (
            "let root = PathBuf::from(args.next().unwrap());",
            "let root=PathBuf::from(args.next().unwrap());let output=PathBuf::from(args.next().unwrap());",
        ),
        (
            "let schedule = [(0, 0), (1, 0), (4, 0), (0, 1), (1, 1), (4, 4)];",
            "let schedule=[0,1,4,16,64,256];",
        ),
        ("data.len() * schedule.len() * 2", "data.len()*schedule.len()"),
        (
            "let (ctx, doc) = schedule[s % schedule.len()];",
            "let (ctx,doc)=(1,0);let w=schedule[s];",
        ),
        ("let sep = [16, 256][s / schedule.len()];", "let sep=16;"),
        (
            'design.fit(&entry.residuals, "all", 1.)',
            'design.fit(&entry.residuals,"all",1.,f64::from(w)/16.)',
        ),
        ("if ctx == 0 && doc == 0 {", "if w==0 {"),
        (
            'tiles.join(format!("tiles{sep}-{i}.tlp"))',
            'root.join(format!("t16p10-{i}.tlp"))',
        ),
        (
            'root.join(format!("t{sep}p{ctx}{doc}-{i}.tlp"))',
            'output.join(format!("shrink{w}-{i}.tlp"))',
        ),
        ('println!("trained {i} {sep} {ctx}{doc}")', 'println!("trained {i} {w}")'),
    ]
    for old, new in replacements:
        text = change(text, old, new)
    return text


def pack(k, i):
    assert k in KEYS
    return WORK / f"{k}-{i}.tlp"


def meta():
    assert CODE.read_text() == source()
    for i in EXACT:
        assert (
            pack("shrink0", i).read_bytes()
            == passage_fit.pack("t16p10", i).read_bytes()
        )
        for k in KEYS:
            b = pack(k, i).read_bytes()
            assert len(b) == 131080 and b[:8] == bytes([80, 16, 0, 16, i, 0, 0, 0])
    return {
        "plan": digest(PLAN),
        "source": digest(CODE),
        "training": digest(passage_fit.GOLD),
        "base": digest(passage_fit.PINS),
        "tables": {k: {str(i): digest(pack(k, i)) for i in EXACT} for k in KEYS},
    }


def fit(jobs):
    passage_fit.main("check", jobs)
    web_fit.inputs()
    put(CODE, source().encode())
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "-Dwarnings", CODE, "-o", EXE], check=True
    )
    subprocess.run(
        [
            EXE,
            family_labels.DESIGN,
            family_fit.BASE,
            passage_fit.WORK,
            WORK,
            web_fit.WORK,
            structure_fit.WORK,
            str(jobs),
            *map(str, EXACT),
        ],
        check=True,
    )
    pin(PINS, meta())


def array(k):
    return WORK / f"{k}.npy"


def calculate(i, key, paths):
    data = subprocess.check_output([alternate_eval.EXE, pack(key, i), *paths])
    return np.frombuffer(data, dtype="<i8").reshape(-1, len(alternate_eval.LAYOUTS))


def signature():
    return {
        "weights": digest(PINS),
        "positions": digest(alternate_eval.WORK / "checks.json"),
        "scores": {k: digest(array(k)) for k in KEYS},
    }


def predict(jobs):
    assert read(alternate_eval.WORK / "checks.json") == alternate_eval.signature()
    paths = [shared.sources(*key) for key in shared.KEYS]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for k in KEYS:
            scores = np.stack(
                list(pool.map(partial(calculate, key=k, paths=paths), EXACT))
            )
            if k == "shrink0":
                np.testing.assert_array_equal(
                    scores, np.load(alternate_eval.array("t16p10"))
                )
            np.save(array(k), scores)
            print(k, scores.size, "checked", flush=True)
    pin(WORK / "checks.json", signature())


def report():
    assert read(WORK / "checks.json") == signature()
    refs = [shared.reference(*k) for k in shared.KEYS]
    cuts = np.cumsum([0, *[a.shape[1] for a in refs]])
    rows = []
    for k in KEYS:
        values = np.load(array(k))
        assert values.shape == (len(EXACT), cuts[-1], len(alternate_eval.LAYOUTS))
        for g, panels in shared.GROUPS.items():
            js = [j for j, (p, _) in enumerate(shared.KEYS) if p in panels]
            y = np.concatenate([refs[j] for j in js], axis=1)
            x = np.concatenate([values[:, cuts[j] : cuts[j + 1]] for j in js], axis=1)
            for j, name in enumerate(alternate_eval.LAYOUTS):
                rows.append(dict(group=g, fit=k, layout=name, **moments(y, x[:, :, j])))
    csv_out("accuracy.csv", rows, OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("fit", "run", "report"))
    parser.add_argument("--jobs", type=int, default=1)
    a = parser.parse_args()
    if not __debug__ or a.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if a.op == "fit":
        fit(a.jobs)
    assert read(PINS) == meta()
    if a.op == "run":
        predict(a.jobs)
    if a.op != "fit":
        report()
