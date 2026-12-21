"""Compile eight medium-size finalists, verify predictions and compare first-pass costs."""

import argparse
import csv
import subprocess
from concurrent.futures import ThreadPoolExecutor
from statistics import median

import energy
import isolated_matrix
import medium_cases as cases
import medium_sweep as sweep
import numpy as np
import packet
import pair_check
import recheck
import recheck_truth as labels
import staging
import trial_source as trial
from adapt_inputs import read
from application import GAP_MS
from build import digest, put
from cache_lab import LAB, PILOT, csv_out
from confirm_build import change
from labels import EXACT, model
from residual_cases import pin
from traces import HERE

CRATE = LAB / "medium-worker"
EXE = CRATE / "target/release/cascade"
WORK = sweep.WORK / "screen"
OUTPUT = sweep.OUTPUT / "screen"
PATHS = {"coding": recheck.file("coding"), "smith": WORK / "smith.json"}
META = WORK / "inputs.json"


def methods():
    plan = read(sweep.META)
    assert plan["plan"] == digest(cases.PLAN) and plan["earlier"] == digest(
        labels.CHOICE
    )
    assert all(list(sweep.LAYOUTS[k]) == v for k, v in plan["methods"].items())
    assert len(plan["methods"]) == 8
    return ("before", "chosen", *plan["methods"])


def source():
    head = staging.main_source().split("    let path = root.join(")[0]
    calls = {"chosen": "light::v3::packet::medium::frozen(&c,s)"}
    for k in methods()[2:]:
        points, lanes, step, period, mirror = sweep.LAYOUTS[k]
        load = (lanes - 1) * step + 4 if period == 1 else 2 * lanes
        params = (points // lanes, lanes, step, period, int(mirror), load)
        v = ",".join(map(str, params))
        calls[k] = f"light::v3::packet::medium::estimate::<{v}>(&c,a,h,s)"
    ops = {k: f'("{k}",&|s|{v})' for k, v in calls.items()}
    branches = "".join(f'"{k}"=>serve(args,&[{op}],start),' for k, op in ops.items())
    prior = trial.branch("before", trial.recipes()["before"])
    return (
        head
        + "match method {"
        + prior
        + """
        _=>{
            let path=root.join(format!("agentlab/passages/t16p10-{i}.tlp"));
            let start=Instant::now();
            let data=fs::read(path).unwrap();
            let c=light::v3::experimental::Pair128::from_weights(&data).unwrap();
            assert_eq!(c.profile().index(),i);
            let a:&[u8;65536]=data[8..65544].try_into().unwrap();
            let h:&[u8;65536]=data[65544..].try_into().unwrap();
            match method{
                "check"=>serve(args,&[OPS],start),
                BRANCHES
                _=>panic!("unknown medium method"),
            }
        }
    }
}
""".replace("OPS", ",".join(ops.values())).replace("BRANCHES", branches)
    )


def build():
    trial.verified()
    core = packet.CRATE / "core"
    for p in [core / "build.rs", core / "Cargo.toml", *(core / "src").rglob("*")]:
        if p.is_file():
            content = p.read_bytes()
            if p.name == "packet.rs":
                assert content == packet.SRC.read_bytes()
                content += b"\npub mod medium;\n"
            put(CRATE / "core" / p.relative_to(core), content)
    put(CRATE / "core/src/v3/packet/medium.rs", (HERE / "medium.rs").read_bytes())
    put(CRATE / "src/main.rs", source().encode())
    put(
        CRATE / "Cargo.toml",
        change(
            trial.manifest(), 'path="../packet-worker/core"', 'path="core"'
        ).encode(),
    )
    put(CRATE / "Cargo.lock", (HERE / "staging.lock").read_bytes())
    subprocess.run(["cargo", "fmt", "--package", "cascade"], cwd=CRATE, check=True)
    lib = [
        "-p",
        "tocolo-light",
        "--lib",
        "--no-default-features",
        "--features",
        "experimental",
    ]
    for op, flags in (
        ("clippy", [*lib, "--", "-Dwarnings"]),
        ("clippy", ["--bin", "cascade", "--", "-Dwarnings"]),
        ("build", ["--bin", "cascade"]),
    ):
        subprocess.run(
            ["cargo", op, "--release", "--offline", "--locked", *flags],
            cwd=CRATE,
            check=True,
        )


def answers(i):
    return WORK / f"{i}.json"


def signature():
    return {
        "method": list(methods()),
        "sweep": digest(sweep.META),
        "reservation": digest(cases.META),
        "program": digest(EXE),
        "source": digest(CRATE / "src/main.rs"),
        "script": digest(HERE / "medium_time.py"),
        "settings": digest(trial.CHECK),
        "kernel": digest(HERE / "medium.rs"),
        "matrix": digest(HERE / "isolated_matrix.py"),
        "gap": GAP_MS,
        "truth": {str(i): digest(answers(i)) for i in PILOT},
        "panels": {g: digest(p) for g, p in PATHS.items()},
    }


def check(i, files):
    expected = {}
    with energy.worker(str(EXE), files, "check:" + model(i)) as (_, n, cmd):
        for k in methods()[1:]:
            expected[k] = np.asarray(cmd(k, 0))
            assert expected[k].shape == (n,)
    return expected


def prepare(jobs):
    build()
    data = [read(labels.folder("smith", f) / "text.json") for f in cases.base.FORMATS]
    texts = [data[j % 2][j] for j in range(32, len(data[0]))]
    pin(PATHS["smith"], [s for s in texts if 32768 <= len(s.encode()) < 131072][:32])
    assert all(
        32768 <= len(s.encode()) < 131072 for p in PATHS.values() for s in read(p)
    )
    meta = read(sweep.META)
    known = {}
    for g, info in meta["inputs"].items():
        assert all(digest(sweep.path(g, e)) == v for e, v in info.items())
        known[g] = np.load(sweep.path(g, "all.npy"))

    def verify(i):
        total = 0
        for g, array in known.items():
            v = check(i, [sweep.path(g, "json")])
            for k, x in v.items():
                np.testing.assert_array_equal(
                    x, array[list(EXACT).index(i), :, 0, list(sweep.LAYOUTS).index(k)]
                )
            total += len(x)
        stress = WORK / "boundaries.json"
        old = pair_check.values(trial.EXE, [stress], i, "chosen")
        verify_runs = check(i, [stress])
        for x in verify_runs.values():
            np.testing.assert_array_equal(x, old)
        if i in PILOT:
            paths = list(PATHS.values())
            v = check(i, paths)
            np.testing.assert_array_equal(
                v["chosen"], pair_check.values(trial.EXE, paths, i, "chosen")
            )
            v["before"] = pair_check.values(trial.EXE, paths, i, "before")
            results = {
                p: {k: x[32 * j : 32 * (j + 1)].tolist() for k, x in v.items()}
                for j, p in enumerate(PATHS)
            }
            for r in results.values():
                r["y"] = r["chosen"]
            pin(answers(i), results)
        print(i, total, len(old), "matches per method", flush=True)
        return {
            "profile": i,
            "medium": total,
            "boundaries": len(old),
            "methods": len(verify_runs),
        }

    pin(
        WORK / "boundaries.json",
        [
            "",
            "z",
            "x" * 32767,
            "0" * 32768,
            "9" * 131071,
            "抄" * 20000,
            " " * 131072,
            "a2" * 65536,
            "ß" * 70000,
        ],
    )
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        csv_out("parity.csv", list(pool.map(verify, EXACT)), OUTPUT)
    pin(META, signature())


def ranking(rows):
    assert digest(sweep.OUTPUT / "accuracy.csv") == read(sweep.META)["summary"]
    with (sweep.OUTPUT / "accuracy.csv").open() as fp:
        acc = {(r["group"], r["method"]): r for r in csv.DictReader(fp)}
    results = []
    for k in methods()[1:]:
        costs = [r for r in rows if r["method"] == k]

        def relative(field, g=None, costs=costs):
            return median(x[field] for x in costs if g is None or x["group"] == g)

        t = relative("chosen_first_ns_ratio")
        e = relative("chosen_first_energy_nj_ratio")
        paired = {p: relative("before_first_ns_ratio", p) for p in PATHS}
        speed = t <= 1.15 and max(paired.values()) <= 1.05
        r = acc["coding", k]
        a = float(r["error"])
        quality = improved = True
        for schedule in ("current", "median"):
            for metric, limit in (
                ("wape", 0.90),
                ("p99", 0.90),
                ("misses", 0.80),
                ("token_tail", 1),
            ):
                key = f"{schedule}_{metric}_ratio"
                ratio = float(r[key])
                quality &= ratio <= limit
                if metric != "token_tail":
                    improved &= ratio < 1
            ok = float(acc["search", k][f"{schedule}_wape_ratio"]) <= 1.05
            quality &= ok
            improved &= ok
        results.append(
            {
                "method": k,
                "coding_vs_before": paired["coding"],
                "smith_vs_before": paired["smith"],
                "ns": relative("first_ns"),
                "time_ratio": t,
                "energy_ratio": e,
                "error_ratio": a,
                "wape": r["current_wape"],
                "p99": r["current_p99"],
                "misses": r["current_misses"],
                "score": (t * a) ** 0.375 * e**0.25,
                "speed": int(speed),
                "qualified": int(speed and quality),
                "improved": int(speed and improved),
            }
        )
    for label in ("qualified", "improved"):
        pool = [r for r in results if r[label]]
        if pool:
            winner = min(pool, key=lambda r: (r["score"], r["method"]))["method"]
            return results, label, winner
    return results, "unchanged", "chosen"


def run(report, freeze):
    assert read(META) == signature()
    rows = isolated_matrix.run(
        WORK,
        OUTPUT,
        PATHS,
        dict.fromkeys(methods(), EXE),
        {i: read(answers(i)) for i in PILOT},
        report,
    )
    results, label, winner = ranking(rows)
    csv_out("selection.csv", results, OUTPUT)
    print(label, winner, flush=True)
    if freeze:
        pin(
            cases.CHOICE,
            {
                "plan": digest(cases.PLAN),
                "panels": digest(cases.META),
                "sweep": digest(sweep.META),
                "ranking": digest(OUTPUT / "selection.csv"),
                "previous": digest(labels.CHOICE),
                "winner": winner,
                "status": label,
                "layout": list(sweep.LAYOUTS[winner]),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("prepare", "measure", "report", "freeze"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if args.op == "prepare":
        prepare(args.jobs)
    else:
        run(args.op != "measure", args.op == "freeze")
