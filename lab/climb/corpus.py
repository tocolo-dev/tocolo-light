"""Which counter should estimate one aggregate total for a large collection?

Post-hoc diagnostic only. Use the same random indices for every profile and
proxy, sampling without replacement inside length bins. Separate selection
of a fresh sample from the evaluation of pre-existing counts on the sample.
"""

import argparse
import json
import os
import shutil
import subprocess
from dataclasses import dataclass

import energy
import energy_report
import numpy as np
from accuracy import write_csv
from alternatives import SAMPLES, references
from batch import CRATE
from build import FIELD, HERE, OUT, PIN, control, digest, put, verify_export
from labels import EXACT, PROFILES, group_counts, inputs, model
from measure import PROCESSES, ROUNDS, observe_idle
from quiet import Gate

WARM = ("everyday", "test_mixed", "longform")
GROUPS = (*WARM, "test_rust", "test_commands", "test_documents")
PROXIES = ("sel", "five", "specialized")
STRATEGIES = {"rate32": "bytes", "rate12": "bytes", **{k + "32": k for k in PROXIES}}
METHODS = ["regular", "batch", *PROXIES, *STRATEGIES, *(k + "_par" for k in STRATEGIES)]
SEED = 853821
DRAWS = 1024
SIMPLE = ("sel", "tiny", "universal", "five")
RATIOS = {"rate32": "bytes", "char32": "chars", **{k + "32": k for k in SIMPLE}}


@dataclass(frozen=True)
class Suite:
    stage: str
    raw: tuple[str, ...]
    ratios: dict[str, str]
    methods: list[str]

    @property
    def exe(self):
        return OUT / self.stage / "replay"


ORIGINAL = Suite("corpus", PROXIES, STRATEGIES, METHODS)
CONTROL = Suite(
    "controls",
    (*SIMPLE, *SAMPLES),
    RATIOS,
    ["batch", "regular_par", *(k + "_par" for k in (*SAMPLES, *SIMPLE, *RATIOS))],
)


def build(suite):
    verify_export()
    src = (
        (HERE / "corpus.rs").read_bytes()
        if suite is CONTROL
        else control("lab/climb/corpus.rs", "b505521f0ebdf005bea3532e434b4dd7637bce89")
    )
    put(CRATE / "src/bin/replay.rs", src)
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--offline",
            "-j1",
            "--bin",
            "replay",
            "--target-dir",
            FIELD / "target",
        ],
        cwd=CRATE,
        check=True,
    )
    suite.exe.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(FIELD / "target/release/replay", suite.exe)


def data(g, ids, suite):
    tag = "heldout" if g.startswith("test_") else "validation"
    a = [references(g, i) if suite is CONTROL else group_counts(tag, i, g) for i in ids]
    counts = {k: np.stack([d[k] for d in a]) for k in ("y", *suite.raw)}
    texts = [s for p in inputs(g) for s in json.loads(p.read_bytes())]
    sizes = [len(s.encode()) for s in texts]
    assert len(sizes) == counts["y"].shape[1]
    counts["bytes"] = np.array([sizes], dtype=np.int64)
    if suite is CONTROL:
        counts["chars"] = np.array([[len(t) for t in texts]], dtype=np.int64)
        assert np.all(counts["universal"] == counts["universal"][0])
    return counts


def draw(seed, n):
    mask = (1 << 64) - 1
    seed = (seed + 0x9E3779B97F4A7C15) & mask
    z = seed
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    return seed, ((z ^ (z >> 31)) * n) >> 64


def simulate(values, seeds, suite):
    sizes = values["bytes"][0]
    powers = np.array([int(x).bit_length() for x in sizes])
    bins = [np.flatnonzero(powers == bit).tolist() for bit in np.unique(powers)]
    # With this corpus size every intermediate product fits in signed i64.
    bound = max(int(x.sum(axis=1).max()) for x in values.values())
    assert bound * (bound + 1) < 2**63
    exact = values["y"]
    result = {"regular": exact.sum(axis=1, keepdims=True)}
    sampled = {}
    for k in suite.raw:
        result[k] = values[k].sum(axis=1, keepdims=True)
        sampled[k] = 0
    for stride in (12, 32):
        proxies = {k: v for k, v in suite.ratios.items() if k.endswith(str(stride))}
        if not proxies:
            continue
        for name in proxies:
            result[name] = np.zeros((len(exact), len(seeds)), np.int64)
            sampled[name] = 0
        state = list(seeds)
        for ids in bins:
            n = len(ids)
            k = min(n, max(2, (n + stride - 1) // stride))
            idx = np.empty((len(seeds), k), np.int32)
            for j, s in enumerate(state):
                order = ids.copy()
                for p in range(k):
                    s, off = draw(s, n - p)
                    order[p], order[p + off] = order[p + off], order[p]
                state[j] = s
                idx[j] = order[:k]
            y = exact[:, idx].sum(axis=2)
            for name, proxy in proxies.items():
                x = values[proxy]
                total = x[:, ids].sum(axis=1, keepdims=True)
                observed = x[:, idx].sum(axis=2)
                a = np.where(observed == 0, n, total)
                b = np.where(observed == 0, k, observed)
                result[name] += (a * y + b // 2) // b
                sampled[name] += k
    return result, sampled


def analyze(suite):
    records = []
    for g in GROUPS:
        print(g, flush=True)
        counts = data(g, EXACT, suite)
        pred, sampled = simulate(counts, range(SEED, SEED + DRAWS), suite)
        for name, values in pred.items():
            if name == "regular":
                continue
            signed = 100 * (values - pred["regular"]) / pred["regular"]
            for i in [None, *range(len(EXACT))]:
                err = signed if i is None else signed[i]
                a = abs(err)
                records.append(
                    {
                        "group": g,
                        "profile": "pooled" if i is None else PROFILES[EXACT[i]][0],
                        "method": name,
                        "n": counts["y"].shape[1],
                        "sampled": sampled[name],
                        "draws_per_profile": signed.shape[1],
                        "mean_signed_pct": round(float(err.mean()), 6),
                        "median_abs_pct": round(float(np.median(a)), 6),
                        "p95_abs_pct": round(float(np.quantile(a, 0.95)), 6),
                        "max_abs_pct": round(float(a.max()), 6),
                        "within_1pct": round(float(100 * np.mean(a <= 1)), 4),
                    }
                )
    write_csv(suite.stage + ".csv", records)


def timed(suite):
    energy_report.ROUNDS = ROUNDS
    energy.OUT = OUT / "task"
    folder = OUT / "trials" / suite.stage
    folder.mkdir(parents=True, exist_ok=True)
    gate = Gate(OUT / (os.environ.get("MONITOR", "load") + ".jsonl"))
    read = energy.meter()
    binary = digest(suite.exe)
    assert "RAYON_NUM_THREADS" not in os.environ
    jobs = []
    for g in WARM:
        counts = data(g, (0,), suite)
        pred, _ = simulate(counts, range(SEED, SEED + PROCESSES), suite)
        jobs.append((g, counts["y"].size, pred))
    for index in range(PROCESSES):
        for g, n, pred in jobs[index:] + jobs[:index]:
            paths = inputs(g)
            file = folder / f"{g}-0-{index}.json"
            if file.exists():
                row = json.loads(file.read_bytes())
                assert row["binary"] == binary and row["methods"] == suite.methods
                assert row["files"] == {p.name: digest(p) for p in paths}
                continue

            def run(g=g, paths=paths, index=index):
                return energy.observe(
                    g,
                    str(suite.exe),
                    index,
                    read,
                    ROUNDS,
                    50,
                    paths,
                    suite.methods,
                    model=f"{SEED + index}:{model(0)}",
                )

            with observe_idle():
                r = gate.run(run)
            for k, z in r.pop("counts").items():
                name = k.removesuffix("_par") if k != "batch" else "regular"
                expected = pred[name][0, index if name in suite.ratios else 0]
                assert z == [int(expected)], (g, k, z, expected)
            r.update(
                binary=binary,
                reference=PIN,
                model=model(0),
                seed=SEED + index,
                n=n,
                total=int(pred["regular"][0, 0]),
                methods=suite.methods,
            )
            file.write_text(json.dumps(r))
            print(
                g,
                index,
                " ".join(
                    f"{k}={energy_report.timing([r], k, n, r['total'])['ns']:.1f}"
                    for k in suite.methods
                ),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "analyze", "time"))
    parser.add_argument("--controls", action="store_true")
    if not __debug__:
        raise RuntimeError("Use checks")
    args = parser.parse_args()
    {"build": build, "analyze": analyze, "time": timed}[args.mode](
        CONTROL if args.controls else ORIGINAL
    )
