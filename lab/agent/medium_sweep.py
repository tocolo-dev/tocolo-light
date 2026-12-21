"""Evaluate repeated coverage layouts offline on the four earlier evaluation panels."""

import argparse
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from statistics import geometric_mean, median

import medium_cases as cases
import numpy as np
import packet_eval
import recheck_truth as labels
import sampling_probe as probe
import trial_source as trial
from adapt_inputs import read
from build import digest, put
from cache_lab import csv_out
from labels import EXACT
from residual_cases import pin
from traces import HERE, REPORT, ROOT

WORK = ROOT / "medium"
OUTPUT = REPORT / "medium"
META = HERE / "medium_sweep.json"
EXE = WORK / "coverage"
BUDGETS = {
    "step4": [(4096, 4, 1)],
    "step6": [(4096, 6, 1)],
    "dense": [(5120, 2, 1)],
    "plus4": [(5120, 4, 1)],
    "plus6": [(5120, 6, 1)],
    "reduced": [(5120, 2, 2), (5120, 2, 4)],
    "half": [(6144, 2, 2)],
    "quarter": [(6144, 2, 4)],
}
LAYOUTS = {"chosen": (4096, 16, 2, 1, False)}
FAMILIES = {}
for family, options in BUDGETS.items():
    for (points, stride, period), lanes, mirror in product(
        options, (8, 16), (False, True)
    ):
        tag = f"{family}_{period}_{lanes}_{int(mirror)}"
        LAYOUTS[tag] = (points, lanes, stride, period, mirror)
        FAMILIES[tag] = family
FIELDS = ("wape", "p99", "token_tail", "misses")
GROUPS = {"coding": ("coding", "smith"), "search": ("final", "transfer")}


def build():
    base = probe.SRC.read_text()
    header = base.split("    // The scalar positions")[0] + "}\n"
    main = base[base.index("fn main()") :].replace(
        "table.score(text)", "table.coverage(text)"
    )
    cfg = (
        "const CONFIG:&[(usize,usize,usize,usize,bool)]=&"
        + str(list(LAYOUTS.values())).lower()
        + ";\n"
    )
    source = WORK / "coverage.rs"
    put(
        source,
        (header + cfg + (HERE / "medium_reference.rs").read_text() + main).encode(),
    )
    subprocess.run(
        ["rustc", "--edition=2024", "-O", "-Dwarnings", source, "-o", EXE], check=True
    )


def sources():
    # Keep the corpus local. Record only aggregates across renderings and profiles.
    for p in labels.PANELS[1:]:
        data = packet_eval.predictions(p)
        for f, name in enumerate(packet_eval.cases.FORMATS):
            path = labels.folder(p, name) / "text.json"
            assert (
                digest(path)
                == read(labels.BASE / p / "reference.json")["data"][name]["text.json"]
            )
            texts = read(path)
            pos = [j for j, s in enumerate(texts) if 32768 <= len(s.encode()) < 131072]
            yield (
                p,
                [texts[j] for j in pos],
                data["regular"][f][:, pos],
                data["chosen"][f][:, pos],
            )


def path(g, ext):
    return WORK / (g + "." + ext)


def prepare():
    work = {g: [] for g in GROUPS}
    for p, texts, y, x in sources():
        g = "coding" if p in GROUPS["coding"] else "search"
        work[g].append((texts, y, x))
    for g, rows in work.items():
        texts = [s for v, _, _ in rows for s in v]
        pin(path(g, "json"), texts)
        with path(g, "bin").open("wb") as f:
            for s in texts:
                b = s.encode()
                f.write(struct.pack("<I", len(b)) + b)
        for j, ext in ((1, "truth.npy"), (2, "chosen.npy")):
            a = np.concatenate([r[j] for r in rows], axis=1)
            assert a.shape == (len(EXACT), len(texts))
            np.save(path(g, ext), a)
        print(g, len(texts), "medium inputs", flush=True)


def score(i):
    values = []
    for g in GROUPS:
        saved = np.load(path(g, "chosen.npy"))[list(EXACT).index(i)]
        result = subprocess.check_output([EXE, trial.pack(i), path(g, "bin")])
        a = np.frombuffer(result, dtype="<i8").reshape(len(saved), 8, len(LAYOUTS))
        np.testing.assert_array_equal(saved, a[:, 0, 0])
        values.append(a)
    print(i, "verified", flush=True)
    return values


def rows(g):
    y = np.load(path(g, "truth.npy"))
    blob = np.load(path(g, "all.npy"))
    assert blob.shape == (*y.shape, 8, len(LAYOUTS))
    for schedule in range(8):
        for j, k in enumerate(LAYOUTS):
            r = probe.metrics(y, blob[:, :, schedule, j])
            yield {
                "group": g,
                "method": k,
                "shift": schedule,
                "misses": r["under5"] + r["over5"],
                **r,
            }


def ratios(actual, ref):
    def ratio(k):
        a, b = actual[k], ref[k]
        if k == "misses" and not min(a, b):
            a += 0.5
            b += 0.5
        return a / b

    return {k: ratio(k) for k in FIELDS}


def summary(records):
    v = {(r["group"], r["method"], r["shift"]): r for r in records}
    assert len(v) == 2 * len(LAYOUTS) * 8
    aggregated = []
    for g, k in product(GROUPS, LAYOUTS):
        r = v[g, k, 0]
        item = {"group": g, "method": k, "budget": FAMILIES.get(k, "baseline")}
        parts = []
        for name, stat in (("current", lambda a: a[0]), ("median", median)):

            def metrics(m, g=g, stat=stat):
                return {f: stat([v[g, m, s][f] for s in range(8)]) for f in FIELDS}

            value = metrics(k)
            rel = ratios(value, metrics("chosen"))
            for field in FIELDS:
                item[f"{name}_{field}"] = value[field]
                item[f"{name}_{field}_ratio"] = rel[field]
                parts.append(rel[field])
        for f in (
            "n",
            "under5",
            "over5",
            "under10",
            "over10",
            "worst_under",
            "worst_over",
        ):
            item[f] = r[f]
        item["error"] = geometric_mean(parts)
        aggregated.append(item)
    return aggregated


def run(jobs):
    trial.verified()
    build()
    prepare()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        values = list(pool.map(score, EXACT))
    for j, g in enumerate(GROUPS):
        np.save(path(g, "all.npy"), np.stack([v[j] for v in values]))
    r = [row for g in GROUPS for row in rows(g)]
    report = summary(r)
    csv_out("schedules.csv", r, OUTPUT)
    csv_out("accuracy.csv", report, OUTPUT)
    methods = {}
    for k in BUDGETS:
        candidates = [x for x in report if x["group"] == "coding" and x["budget"] == k]
        best = min(candidates, key=lambda x: (x["error"], x["method"]))
        methods[best["method"]] = list(LAYOUTS[best["method"]])
        print(k, best["method"], round(best["error"], 4), flush=True)
    pin(
        META,
        {
            "plan": digest(cases.PLAN),
            "earlier": digest(labels.CHOICE),
            "schedule": digest(OUTPUT / "schedules.csv"),
            "summary": digest(OUTPUT / "accuracy.csv"),
            "reference": digest(HERE / "medium_reference.rs"),
            "methods": methods,
            "inputs": {
                g: {
                    ext: digest(path(g, ext))
                    for ext in ("json", "bin", "all.npy", "truth.npy", "chosen.npy")
                }
                for g in GROUPS
            },
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    run(args.jobs)
