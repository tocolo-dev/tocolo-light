"""Test alternate Rust copies of the fixed mix24 scorer on identical requests."""

import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from statistics import median

import challenge
import energy
import head_cost as head
import isolated_matrix
import numpy as np
import packet
import packet_eval
import pair_check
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
from traces import HERE, REPORT, ROOT

CRATE = LAB / "fill-worker"
EXE = CRATE / "target/release/cascade"
WORK = ROOT / "fill"
OUTPUT = REPORT / "fill"
SCREEN = OUTPUT / "screen"
DECISION = OUTPUT / "screen/selection.csv"
KEYS = {
    "chosen": None,
    "fill": (32, 18, False),
    **{
        name + str(g): (g, size, True)
        for g in (16, 32, 64)
        for name, size in (("word", 18), ("pair", 20))
    },
}
STAGES = {"screen": challenge.PATHS, "confirm": head.PATHS}


def source():
    assert trial.choice() == challenge.METHODS["mix24"]
    preamble = staging.main_source().split("    let path = root.join(")[0]
    calls = {}
    for k, args in KEYS.items():
        if args is None:
            calls[k] = (
                "if s.len()<131072 {c.tokens(s)} else {light::v3::packet::count::<18,1536,0,32>(&c,s)}"
            )
        else:
            params = ",".join(str(x).lower() for x in args)
            calls[k] = f"light::v3::packet::fill::estimate::<{params}>(&c,s)"
    ops = {k: f'("{k}",&|s|{v})' for k, v in calls.items()}
    methods = "".join(f'"{k}"=>serve(args,&[{op}],start),' for k, op in ops.items())
    return (
        preamble
        + """
    let path=root.join(format!("agentlab/passages/t16p10-{i}.tlp"));
    let start=Instant::now();
    let data=fs::read(path).unwrap();
    let c=light::v3::experimental::Pair128::from_weights(&data).unwrap();
    assert_eq!(c.profile().index(),i);
    match method {
        "check"=>serve(args,&[OPS],start),
        METHODS
        _=>panic!("unknown variant"),
    }
}
""".replace("OPS", ",".join(ops.values())).replace("METHODS", methods)
    )


def assemble():
    trial.verified()
    core = packet.CRATE / "core"
    for p in [core / "build.rs", core / "Cargo.toml", *(core / "src").rglob("*")]:
        if p.is_file():
            data = p.read_bytes()
            if p.name == "packet.rs":
                assert data == (HERE / "packet.rs").read_bytes()
                data += b"\npub mod fill;\n"
            put(CRATE / "core" / p.relative_to(core), data)
    put(CRATE / "core/src/v3/packet/fill.rs", (HERE / "fill.rs").read_bytes())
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
    for cmd, flags in (
        ("clippy", [*lib, "--", "-Dwarnings"]),
        ("clippy", ["--bin", "cascade", "--", "-Dwarnings"]),
        ("test", [*lib, "packet::"]),
        ("build", ["--bin", "cascade"]),
    ):
        subprocess.run(
            ["cargo", cmd, "--release", "--locked", "--offline", *flags],
            cwd=CRATE,
            check=True,
        )


def same(i, paths, expected):
    with energy.worker(str(EXE), paths, "check:" + model(i)) as (_, n, cmd):
        assert len(expected) == n
        for k in KEYS:
            np.testing.assert_array_equal(cmd(k, 0), expected, err_msg=f"{k}/{i}")
    return n


def prepare(jobs):
    trial.verified()
    assert read(head.META) == head.signature()
    assert read(challenge.META) == challenge.signature()
    boundary = WORK / "boundary.json"
    pin(
        boundary,
        [
            "",
            "a",
            "ab",
            "一",
            "a" * 131072,
            "界" * 65536,
            " " * 200000,
            "0" * 500000,
            *staging.boundary_texts(),
        ],
    )
    panels = {}
    for p in head.PATHS:
        y = packet_eval.predictions(p)["chosen"]
        for j, f in enumerate(packet_eval.cases.FORMATS):
            path = labels.folder(p, f) / "text.json"
            assert (
                digest(path)
                == read(labels.BASE / p / "reference.json")["data"][f]["text.json"]
            )
            panels[path] = y[j]

    def verify(i):
        index = list(EXACT).index(i)
        n = 0
        for path, values in panels.items():
            n += same(i, [path], values[index])
        files = [boundary, *challenge.PATHS.values()]
        control = pair_check.values(trial.EXE, files, i, "chosen")
        size = same(i, files, control)
        if i in PILOT:
            for j, p in enumerate(challenge.PATHS):
                v = read(challenge.dest(i))[p]["mix24"]
                np.testing.assert_array_equal(
                    control[size - 96 + j * 32 : size - 64 + j * 32], v
                )
        print(i, n, "held back and", size, "other predictions verified", flush=True)
        return {"profile": i, "held_back": n, "other": size, "variants": len(KEYS)}

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        csv_out("parity.csv", list(pool.map(verify, EXACT)), OUTPUT)
    pin(WORK / "screen/inputs.json", signature("screen"))


def signature(stage):
    return {
        "plan": digest(HERE / "FILL.md"),
        "source": digest(HERE / "fill.py"),
        "kernel": digest(HERE / "fill.rs"),
        "matrix": digest(HERE / "isolated_matrix.py"),
        "parity": digest(OUTPUT / "parity.csv"),
        "crate": digest(CRATE / "src/main.rs"),
        "worker": digest(EXE),
        "frozen": digest(trial.CHECK),
        "selection": None if stage == "screen" else digest(DECISION),
        "stage": stage,
        "cases": digest(head.META if stage == "confirm" else challenge.META),
        "gap": GAP_MS,
        "methods": list(KEYS),
    }


def summary(stage, results):
    coding = {"coding", "smith"}
    metrics = []
    for k in KEYS:
        item = {"method": k}
        for group in ("coding", "search"):
            rows = [
                r
                for r in results
                if r["method"] == k and (r["group"] in coding) == (group == "coding")
            ]
            item[group + "_pairs"] = len(rows)
            item[group + "_wins"] = sum(r["chosen_first_ns_ratio"] < 1 for r in rows)
            for metric in (
                "first_ns",
                "first_energy_nj",
                "chosen_first_ns_ratio",
                "chosen_pressure_ns_ratio",
                "chosen_reuse_ns_ratio",
                "chosen_first_energy_nj_ratio",
            ):
                item[group + "_" + metric] = round(median(v[metric] for v in rows), 8)
        t = item["search_chosen_first_ns_ratio"]
        energy_cost = item["search_chosen_first_energy_nj_ratio"]
        item["qualified"] = int(
            t <= 0.95 and item["coding_chosen_first_ns_ratio"] <= 1.05
        )
        item["score"] = t**0.6 * energy_cost**0.4
        metrics.append(item)
    if stage == "screen":
        pool = [r for r in metrics if r["qualified"]]
        winner = (
            min(pool, key=lambda r: (r["score"], r["method"]))["method"]
            if pool
            else "chosen"
        )
    else:
        import csv

        with DECISION.open() as f:
            (winner,) = [r["method"] for r in csv.DictReader(f) if r["selected"] == "1"]
        assert winner != "chosen"
    for item in metrics:
        item["selected"] = int(item["method"] == winner)
        print(
            item["method"],
            item["search_chosen_first_ns_ratio"],
            item["coding_chosen_first_ns_ratio"],
            item["search_chosen_first_energy_nj_ratio"],
            "selected" if item["selected"] else "",
        )
    csv_out("selection.csv", metrics, OUTPUT / stage)


def measure(stage, report):
    assert read(head.META) == head.signature()
    assert read(challenge.META) == challenge.signature()
    trial.verified()
    base = WORK / stage
    if stage == "confirm" and not report:
        pin(base / "inputs.json", signature(stage))
    assert read(base / "inputs.json") == signature(stage)
    data = {}
    for i in PILOT:
        a = read(challenge.dest(i) if stage == "screen" else head.file(i))
        data[i] = {
            p: dict.fromkeys(
                ("y", *KEYS), a[p]["mix24" if stage == "screen" else "chosen"]
            )
            for p in STAGES[stage]
        }
    table = isolated_matrix.run(
        base, OUTPUT / stage, STAGES[stage], dict.fromkeys(KEYS, EXE), data, report
    )
    summary(stage, table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("build", "prepare", "measure", "report"))
    parser.add_argument("--stage", choices=tuple(STAGES), default="screen")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    if args.op == "build":
        assemble()
    elif args.op == "prepare":
        prepare(args.jobs)
    else:
        measure(args.stage, args.op == "report")
