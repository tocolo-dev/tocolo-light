"""Repeat development estimates at preassigned phase offsets, without seed selection."""

import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from statistics import median

import alternate_eval
import challenge
import numpy as np
import passage_fit
import sampling_probe
import structure_eval as shared
import trial_source
import web_fit
from adapt_inputs import read
from build import digest, put
from cache_lab import csv_out
from confirm_build import change
from labels import EXACT
from residual_cases import pin
from traces import HERE, REPORT, ROOT
from web_screen import moments

PLAN = HERE / "POSITIONS.md"
WORK = ROOT / "positions"
OUTPUT = REPORT / "positions"
CODE = WORK / "probe.rs"
EXE = WORK / "probe"
N = 16
LAYOUTS = {
    "tuned": "every1_s32_0",
    "full24": "every1_m16_0",
    "full32": "every1_l16_1",
    "half24": "every2_m16_0",
    "half32": "every2_l16_1",
    "quarter32": "every4_l16_1",
    "halfWide": "every2_m32_0",
}
SPLIT = {"mix24": "full24", "mix32": "full32", "mixHalf": "half32"}


def source():
    head, main = sampling_probe.SRC.read_text().split("fn main() {")
    phase = (HERE / "phase_probe.rs").read_text().split("impl Table")[0]
    phase = change(phase, "rule: usize)", "rule: usize, seed: u32)")
    phase = change(phase, "phase(j + 1)", "phase(j + 1 + seed)")
    phase = change(phase, "phase((j >> 1) + 1)", "phase((j >> 1) + 1 + seed)")
    scorer = (HERE / "alternate_reference.rs").read_text()
    scorer = change(scorer, "fallback: i64,", "fallback: i64, seed: u32,")
    scorer = change(scorer, "coordinate(j, rule)", "coordinate(j, rule, seed)")
    values = [alternate_eval.LAYOUTS[k] for k in LAYOUTS.values()]
    main = change(
        main,
        "let pack = fs::read",
        'let control=files.next().unwrap()=="old";\nlet pack = fs::read',
    )
    main = change(
        main,
        "for x in table.score(text) {",
        f"""
        let grid={values};
        let cap=if n<32768{{4096}}else if n<131072{{8192}}else{{16384}};
        let basic=if n<=cap+7 {{table.score(text)[1]}} else {{0}};
        for j in 0..{N} {{
            let seed=j*8192;
            let baseline=table.partial(text,&grid[..1],basic,seed)[0];
            let estimates=if control{{vec![baseline]}}else{{table.partial(text,&grid,baseline,seed)}};
            for x in estimates {{
    """,
    )
    main = change(main, "rows = &rows[4 + n..];", "}\nrows = &rows[4 + n..];")
    return head + phase + scorer + "fn main() {" + main


def signature():
    assert CODE.read_text() == source()
    return {
        "plan": digest(PLAN),
        "build": digest(CODE),
        "control": digest(challenge.OUTPUT / "accuracy.csv"),
        "input": digest(alternate_eval.WORK / "checks.json"),
        "fits": [digest(f.PINS) for f in (web_fit, passage_fit)],
        "outputs": [digest(WORK / (name + ".npy")) for name in ("old", "new")],
    }


def generate(jobs):
    assert read(alternate_eval.WORK / "checks.json") == alternate_eval.signature()
    assert web_fit.meta() == read(web_fit.PINS) and passage_fit.meta() == read(
        passage_fit.PINS
    )
    put(CODE, source().encode())
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "-Dwarnings", CODE, "-o", EXE], check=True
    )
    paths = [shared.sources(*key) for key in shared.KEYS]

    def run(i, key):
        weights = (
            web_fit.pack("web000", i) if key == "old" else passage_fit.pack("t16p10", i)
        )
        data = subprocess.check_output([EXE, key, weights, *paths])
        return np.frombuffer(data, dtype="<i8").reshape(
            -1, N, 1 if key == "old" else len(LAYOUTS)
        )

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for key in ("old", "new"):
            a = np.stack(list(pool.map(partial(run, key=key), EXACT)))
            np.save(WORK / (key + ".npy"), a)
            print(key, a.shape, "verified", flush=True)
    pin(WORK / "checks.json", signature())


def report():
    assert read(WORK / "checks.json") == signature()
    lengths = np.concatenate(
        [trial_source.lengths(shared.sources(*key)) for key in shared.KEYS]
    )
    refs = [shared.reference(*key) for key in shared.KEYS]
    y = np.concatenate(refs, axis=1)
    data = {"before": np.load(WORK / "old.npy")[:, :, :, 0]}
    values = np.load(WORK / "new.npy")
    for j, k in enumerate(LAYOUTS):
        data[k] = values[:, :, :, j]
    for k, base in SPLIT.items():
        data[k] = np.where(lengths[None, :, None] < 131072, data["tuned"], data[base])
    with (challenge.OUTPUT / "accuracy.csv").open() as src:
        earlier = {(r["group"], r["method"]): r for r in csv.DictReader(src)}
    rows = []
    summary = []
    for group, panels in shared.GROUPS.items():
        mask = np.concatenate(
            [
                np.full(v.shape[1], p in panels)
                for (p, _), v in zip(shared.KEYS, refs, strict=True)
            ]
        )
        for k, x in data.items():
            assert x.shape == (*y.shape, N)
            run = []
            for j in range(N):
                r = moments(y[:, mask], x[:, mask, j])
                if j == 0:
                    control = earlier[group, k]
                    for field in r:
                        assert float(control[field]) == float(r[field]), (
                            group,
                            k,
                            field,
                            control[field],
                            r[field],
                        )
                part = {
                    f: r[f]
                    for f in (
                        "wape",
                        "p99",
                        "worst_under",
                        "worst_over",
                        "under5",
                        "over5",
                        "token_tail",
                        "under512",
                        "under_tail",
                    )
                }
                part.update(
                    {
                        "outside5": r["under5"] + r["over5"],
                        "outside10": r["under10"] + r["over10"],
                    }
                )
                rows.append({"group": group, "method": k, "seed": j * 8192, **part})
                run.append(part)
            for field in run[0]:
                results = [t[field] for t in run]
                summary.append(
                    {
                        "group": group,
                        "method": k,
                        "metric": field,
                        "current": results[0],
                        "median": median(results),
                        "min": min(results),
                        "max": max(results),
                    }
                )
    csv_out("schedules.csv", rows, OUTPUT)
    csv_out("summary.csv", summary, OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("run", "report"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if args.op == "run":
        generate(args.jobs)
    report()
