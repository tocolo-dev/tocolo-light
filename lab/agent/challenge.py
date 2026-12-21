"""Development cost trial. Compare the 14 fixed configurations from CHALLENGE.md."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from statistics import median

import alternate_eval as alt
import isolated_matrix
import numpy as np
import one_eval
import packet_time
import pair_check
import passage_fit
import recheck
import structure_eval as shared
import trial_source as trial
from adapt_inputs import read
from application import GAP_MS
from build import digest
from cache_lab import LAB, PILOT, csv_out
from residual_cases import pin
from traces import HERE, REPORT, ROOT
from web_screen import moments

PLAN = HERE / "CHALLENGE.md"
WORK = ROOT / "challenge"
OUTPUT = REPORT / "challenge"
CRATE = LAB / "challenge-worker"
EXE = CRATE / "target/release/cascade"
META = WORK / "inputs.json"
PATHS = {g: recheck.file(g) for g in packet_time.PANELS}


def recipe(layout, fit="t16p10", *, split=False):
    r = {"fit": fit, "layout": layout}
    if split:
        r.update(below="calibrated", threshold=131072)
    return r


METHODS = {
    "before": recipe("calibrated", "web000"),
    "after": recipe("calibrated", "web000"),
    "tuned": recipe("calibrated"),
    "solo16": recipe("m16", "onepair"),
    "solo19": recipe("m16", "onelow3"),
    "full24": recipe("p16q"),
    "full32": recipe("every1_l16_1"),
    "half24": recipe("every2_m16_0"),
    "half32": recipe("every2_l16_1"),
    "quarter32": recipe("every4_l16_1"),
    "halfWide": recipe("every2_m32_0"),
    "mix24": recipe("p16q", split=True),
    "mix32": recipe("every1_l16_1", split=True),
    "mixHalf": recipe("every2_l16_1", split=True),
}


def dest(i):
    return WORK / f"{i}.json"


def signature():
    assert (CRATE / "Cargo.toml").read_text() == trial.manifest()
    assert digest(CRATE / "Cargo.lock") == digest(HERE / "staging.lock")
    return {
        "plan": digest(PLAN),
        "methods": METHODS,
        "gap": GAP_MS,
        "binary": digest(EXE),
        "worker": digest(CRATE / "src/main.rs"),
        "builder": digest(HERE / "trial_source.py"),
        "timers": digest(HERE / "isolated_matrix.py"),
        "packet": digest(packet_time.META),
        "alternate": digest(alt.WORK / "checks.json"),
        "single": digest(one_eval.fit.WORK / "answers.json"),
        "truth": {str(i): digest(dest(i)) for i in PILOT},
    }


def prepare(jobs):
    assert packet_time.signature() == read(packet_time.META)
    assert alt.signature() == read(alt.WORK / "checks.json")
    assert one_eval.signature() == read(one_eval.fit.WORK / "answers.json")
    assert passage_fit.meta() == read(passage_fit.PINS)
    assert len(METHODS) == 14
    trial.build(CRATE, METHODS)

    def check(i):
        previous = read(recheck.expected(i))
        text = packet_time.BASE / "cases.bin"
        data = {g: {"y": previous[g]} for g in PATHS}
        for k, r in METHODS.items():
            v = pair_check.values(EXE, list(PATHS.values()), i, k)
            np.testing.assert_array_equal(v, trial.direct(i, text, r), err_msg=k)
            for g, part in zip(PATHS, np.split(v, 3), strict=True):
                if k in ("before", "after"):
                    np.testing.assert_array_equal(part, previous[g])
                data[g][k] = part.tolist()
        pin(dest(i), data)
        print(i, "verified", len(METHODS) * 96, "counts", flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(check, PILOT))
    pin(META, signature())


def accuracy():
    assert read(passage_fit.WORK / "scores/outputs.json") == shared.signature(
        passage_fit
    )
    assert read(alt.WORK / "checks.json") == alt.signature()
    assert read(one_eval.fit.WORK / "answers.json") == one_eval.signature()
    refs = [shared.reference(*key) for key in shared.KEYS]
    y = np.concatenate(refs, axis=1)
    blocks = [
        np.load(shared.scores(passage_fit, "t16p10", *key)) for key in shared.KEYS
    ]
    tuned = np.concatenate(blocks, axis=1)
    other = np.load(alt.array("t16p10"))
    lengths = np.concatenate(
        [trial.lengths(shared.sources(*key)) for key in shared.KEYS]
    )
    old = []
    for p, f in shared.KEYS:
        if p == shared.VALID:
            import packet_eval

            z = packet_eval.cases.FORMATS.index(f)
            old.append(packet_eval.predictions(p)["before"][z])
        else:
            old.append(np.load(shared.probe.WORK / f"{p}-{f}-x.npy"))
    before = np.concatenate(old, axis=1)
    rows = []
    for k, r in METHODS.items():
        layout = r["layout"]
        if r["fit"] == "web000":
            x = before
        elif r["fit"].startswith("one"):
            key = one_eval.fit.TABLES.index(r["fit"][3:])
            x = np.load(one_eval.array(key))[:, :, one_eval.METHODS.index(layout)]
        else:
            if layout in alt.LAYOUTS:
                x = other[:, :, list(alt.LAYOUTS).index(layout)]
            else:
                x = tuned[:, :, shared.METHODS.index(layout)]
            if "below" in r:
                small = tuned[:, :, shared.METHODS.index(r["below"])]
                x = np.where(lengths < r["threshold"], small, x)
        for group, panels in shared.GROUPS.items():
            include = np.concatenate(
                [
                    np.full(v.shape[1], p in panels)
                    for (p, _), v in zip(shared.KEYS, refs, strict=True)
                ]
            )
            rows.append(
                dict(group=group, method=k, **moments(y[:, include], x[:, include]))
            )
    csv_out("accuracy.csv", rows, OUTPUT)


def measure(report):
    assert read(META) == signature()
    table = isolated_matrix.run(
        WORK,
        OUTPUT,
        PATHS,
        {k: EXE for k in METHODS},
        {i: read(dest(i)) for i in PILOT},
        report,
    )
    summary = []
    for g in ("coding", "search"):
        for k in METHODS:
            rs = [
                r
                for r in table
                if r["method"] == k and (g == "coding") == (r["group"] == "coding")
            ]
            item = {
                "panel": g,
                "method": k,
                "pairs": len(rs),
                "wins": sum(r["before_first_ns_ratio"] < 1 for r in rs),
            }
            for f in (
                "first_ns",
                "pressure_ns",
                "reuse_ns",
                "first_energy_nj",
                "first_instructions",
                "first_cycles",
                "before_first_ns_ratio",
                "before_first_energy_nj_ratio",
                "after_first_ns_ratio",
                "after_first_energy_nj_ratio",
            ):
                item[f] = round(median(r[f] for r in rs), 8)
            summary.append(item)
            print(
                g,
                k,
                round(item["first_ns"]),
                "ns",
                round(item["before_first_ns_ratio"], 3),
                "vs before",
            )
    csv_out("summary.csv", summary, OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("prepare", "accuracy", "measure", "report"))
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or a.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if a.op in ("prepare", "accuracy"):
        accuracy()
        if a.op == "prepare":
            prepare(a.jobs)
    else:
        measure(a.op == "report")
