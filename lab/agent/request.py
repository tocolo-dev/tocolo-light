"""Final long-request costs in Rust. Use the implementation selected before timing."""

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import median

import family_fit
import feedback
import fixed_transfer
import headroom
import linked
import numpy as np
import scale
from adapt_inputs import read
from application import GAP_MS
from build import OUT, PIN, PROJECT, digest, verify_export
from cache_lab import HERE as CACHE
from cache_lab import LAB, PILOT, csv_out
from confirm_build import change
from guard_report import guard, sensitivity
from labels import EXACT
from quiet import trace
from report import stats
from residual_cases import pin
from study import Study
from traces import HERE, REPORT, ROOT
from truth import encoder, table

CRATE = LAB / "request-worker"
EXE = CRATE / "target/release/cascade"
FOLDER = ROOT / "request"
OUTPUT = REPORT / "request"
PANELS = {
    "coding": ("coding", "records", 96),
    "search": ("web", "plain", 32),
    "search2": ("web2", "records", 0),
}
METHODS = ("regular", "pair128", "sampled", "hf", "chars4", "bytes4")
LENGTH_BATCH = 1024


def path(group):
    return FOLDER / f"{group}.json"


class Individual(Study):
    def individual(self, files, i, order, truth, sequence):
        observed = {}
        for k in order:
            time.sleep(self.gap_ms / 1000)
            item = super().individual(files, i, [k], truth, sequence)
            observed.update(item["times"])
        return {"times": observed}


FIRST = Study(FOLDER, EXE, tuple(PANELS), METHODS, path, (), repeat=2, gap_ms=GAP_MS)
SINGLE = Individual(
    FOLDER,
    EXE,
    tuple(PANELS),
    ("regular", "sampled", "pair128", "chars4"),
    path,
    (),
    isolated=32,
    repeat=1,
    pressure=(0, 32),
    gap_ms=GAP_MS,
)


def source():
    src = (CACHE / "compare.rs").read_text()
    start = "    let start = Instant::now();\n    match name {"
    src = change(src, start, scale.POOL + start)
    marker = '        "compact" => {'
    return change(
        src,
        marker,
        """
        "pair128" => {
            let p=Estimator::new(model).unwrap().profile();
            let file=format!("agentlab/families/all4-1-{}.tlp",p.index());
            let data=fs::read(lab.join(file)).unwrap();
            let c=light::v3::experimental::Pair128::from_weights(&data).unwrap();
            assert_eq!(p,c.profile());
            serve(args,&[("pair128",&|s|c.tokens(s))],start);
        }
        "hf" => {
            let p=Estimator::new(model).unwrap().profile();
            let file=lab.join("agentlab/request/routes.json");
            let routes:std::collections::BTreeMap<String,String>=
                serde_json::from_slice(&fs::read(file).unwrap()).unwrap();
            let tokenizer=tokenizers::from_file(&routes[&p.index().to_string()]).unwrap();
            let options=tokenizers::EncodeOptions::no_specials()
                .without_padding()
                .without_truncation();
            let buffer=std::cell::RefCell::new(Vec::with_capacity(1<<18));
            let encode=|s:&str|{
                let mut ids=buffer.borrow_mut();
                ids.clear();
                tokenizer.encode_into(s,&options,&mut ids).unwrap();
                ids.len() as u64
            };
            serve(args,&[("hf",&encode)],start);
        }
        """
        + marker,
    )


def signature():
    verify_export()
    assert (CRATE / "src/main.rs").read_text() == source()
    return {
        "plan": digest(HERE / "REQUEST.md"),
        "driver": digest(HERE / "request.py"),
        "clock": digest(CACHE / "first_pass.py"),
        "schedule": digest(CACHE / "study.py"),
        "rust": {
            s: digest(PROJECT / f"src/v3/{s}.rs") for s in ("pair128", "segmented")
        },
        "reference": PIN,
        "binary": digest(EXE),
        "lock": digest(CRATE / "Cargo.lock"),
        "routes": digest(FOLDER / "routes.json"),
        "packs": {str(i): digest(family_fit.pack(i)) for i in PILOT},
        "tokenizers": {str(i): digest(table(i)) for i in PILOT},
        "files": {g: digest(path(g)) for g in PANELS},
        "answers": {str(i): digest(FOLDER / f"{i}.npz") for i in PILOT},
        "length_batch": LENGTH_BATCH,
        "gap_ms": GAP_MS,
        "pool": 4,
    }


def prepare(jobs, write):
    family_fit.check()
    routes = {str(i): str(table(i)) for i in PILOT}
    pin(FOLDER / "routes.json", routes)
    assert read(FOLDER / "routes.json") == routes
    panels = {}
    truth = {}
    lengths = []
    for g, (panel, fmt, start) in PANELS.items():
        cases = headroom.episodes(panel, fmt)[start : start + 32]
        rows = ["".join(c) for c in cases]
        assert len(rows) == 32
        pin(path(g), rows)
        panels[g] = rows
        sizes = [len(s.encode()) for s in rows]
        lengths.append(
            {
                "group": g,
                "n": len(rows),
                "min_bytes": min(sizes),
                "median_bytes": median(sizes),
                "max_bytes": max(sizes),
            }
        )
        truth[g] = next(feedback.inputs(panel, fmt))[1][:, start : start + 32, -1]
    texts = [s for records in panels.values() for s in records]
    assert len(set(texts)) == 96

    def check(i):
        dest = FOLDER / f"{i}.npz"
        if write:
            results = FIRST.predict([path(g) for g in PANELS], i)
            enc = encoder(i)
            results["y"] = np.asarray([len(enc(s)) for s in texts], dtype="i8")
            results["edges"] = np.arange(0, 97, 32)
            np.savez(dest, **results)
        with np.load(dest) as archive:
            saved = dict(archive)
        np.testing.assert_array_equal(saved["edges"], np.arange(0, 97, 32))
        for key in ("regular", "hf"):
            np.testing.assert_array_equal(saved["y"], saved[key])
        np.testing.assert_array_equal(
            saved["bytes4"], [(len(s.encode()) + 3) // 4 for s in texts]
        )
        np.testing.assert_array_equal(
            saved["chars4"], [(len(s) + 3) // 4 for s in texts]
        )
        mask = saved["fallback"] == 1
        assert set(saved["fallback"]) <= {0, 1}
        np.testing.assert_array_equal(saved["sampled"][mask], saved["y"][mask])
        summaries = []
        for group, (panel, fmt, start) in PANELS.items():
            a = FIRST.answers(i, group)
            expected = fixed_transfer.control(panel, fmt, i)[start : start + 32, -1]
            np.testing.assert_array_equal(a["pair128"], expected)
            np.testing.assert_array_equal(a["y"], truth[group][list(EXACT).index(i)])
            for k in METHODS:
                summaries.append(
                    dict(
                        group=group,
                        profile=i,
                        method=k,
                        n=len(a[k]),
                        exact_fallback=int(a["fallback"].sum())
                        if k == "sampled"
                        else "",
                        **stats(a["y"], a[k]),
                    )
                )
        print("confirmed 96 final counts per method", i, flush=True)
        return summaries

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        data = [r for records in pool.map(check, PILOT) for r in records]
    pin(FOLDER / "manifest.json", signature())
    csv_out("inputs.csv", lengths, OUTPUT)
    csv_out("accuracy.csv", data, OUTPUT)


def individual_wins():
    rows = []
    for g in PANELS:
        for i in PILOT:
            trials = [read(FOLDER / "isolated" / f"{g}-{i}-{j}.json") for j in range(4)]
            for mib in SINGLE.pressure:
                times = {
                    k: np.median([t["times"][k][str(mib)] for t in trials], axis=0)
                    for k in SINGLE.methods
                }
                for key in SINGLE.methods:
                    assert times[key].shape == (32,) and min(times[key]) > 0
                    a = times["regular"] / times[key]
                    b = times["sampled"] / times[key]
                    rows.append(
                        {
                            "group": g,
                            "profile": i,
                            "mib": mib,
                            "method": key,
                            "faster_regular": int((a > 1).sum()),
                            "faster_sampled": int((b > 1).sum()),
                            "tenfold_regular": int((a >= 10).sum()),
                            "tenfold_sampled": int((b >= 10).sum()),
                            "vs_regular": round(float(np.median(a)), 6),
                            "vs_sampled": round(float(np.median(b)), 6),
                        }
                    )
    csv_out("wins.csv", rows, OUTPUT)


def measure(kind):
    report = kind == "report"
    spec = signature()
    if kind in ("first", "report"):
        FIRST.run(False, report, spec, output=OUTPUT, length_batch=LENGTH_BATCH)
    if kind in ("single", "report"):
        SINGLE.run(True, report, spec, output=OUTPUT, length_batch=LENGTH_BATCH)
        individual_wins()
    if report:
        history = trace(OUT / (os.environ["MONITOR"] + ".jsonl"))
        times = [r[0] for r in history]
        stage = str(FOLDER.relative_to(LAB))
        csv_out(
            "guard.csv",
            [
                guard(history, times, stage + "/" + k, count)
                for k, count in (("first", 144), ("isolated", 48))
            ],
            OUTPUT,
        )
        csv_out("sensitivity.csv", list(sensitivity(stage + "/first")), OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "op", choices=("build", "prepare", "check", "first", "single", "report")
    )
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Use checks and positive jobs")
    if args.op == "build":
        linked.build(CRATE, source)
    elif args.op in ("prepare", "check"):
        prepare(args.jobs, args.op == "prepare")
    else:
        measure(args.op)
