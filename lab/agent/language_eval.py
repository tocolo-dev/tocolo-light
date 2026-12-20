"""Test the frozen mixed scores on new coding issues and other long inputs."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import adapt_eval
import adapt_worker as rust
import agent_counts as ac
import energy
import language_cases as cases
import language_screen as screen
import language_truth as ref
import numpy as np
from adapt_inputs import read
from build import PIN, digest, verify_export
from cache_lab import csv_out, json_out
from labels import model
from language_cases import CHOICE, FORMATS, ROOT, STEPS, SUITES
from traces import HERE, REPORT
from truth import MODELS

# 'fit' is always the prior tool calibration. Use the new table for
# the three explicitly named stream modes, sampled totals and fixed caps.
KERNELS = {
    "mixed_pair": "pair",
    "mixed_roll": "rolling",
    "mixed_auto": "auto",
    "mixed_scan": "scan",
    **{k: k for k in (*rust.CAPPED, *rust.FIXED)},
}
METHODS = tuple(k for k in rust.METHODS if k not in ("agent_roll", "blend_roll")) + (
    "mixed_pair",
    "mixed_roll",
    "mixed_auto",
    "mixed_scan",
)
WHOLE = (*rust.WHOLE, "mixed_pair", "mixed_scan", "scan", "chars4")
SEEDED = tuple(k for k in rust.SEEDED if k in METHODS) + ("mixed_roll",)
OTHER = (
    "regular",
    "sampled",
    "pair",
    "fit_pair",
    "mixed_pair",
    "fixed2",
    "fixed4",
    "mixed_scan",
    "legacy",
    "bytes4",
    "chars4",
)
OUTPUT = REPORT / "languages"


def paths(i, k, file):
    if k in KERNELS:
        return [file, screen.table(CHOICE, i)]
    return rust.paths(i, k, file)


def worker(i, k, file):
    if k in KERNELS:
        return energy.worker(
            str(rust.EXE), paths(i, k, file), KERNELS[k] + ":" + model(i)
        )
    return rust.worker(i, k, file)


COVERAGE = adapt_eval.Coverage(
    tables=(
        *adapt_eval.Coverage().tables[:2],
        (CHOICE, "mixed_roll", "mixed_auto", "mixed_scan", "mixed_pair"),
    ),
    selected=CHOICE,
    path=screen.table,
    worker=worker,
)


def fingerprint(key, i):
    return {
        "profile": i,
        "model": model(i),
        "reference": PIN,
        "binary": digest(rust.EXE),
        "worker_lock": digest(HERE / "Cargo.lock"),
        "truth": ref.meta(key, i),
        "profiles": {k: digest(screen.table(k, i)) for k in cases.KEYS},
        "kernels": KERNELS,
    }


def panel(key):
    def inputs(i, k, timed=False):
        assert not timed
        return paths(i, k, ref.episode_file(key, i))

    def call(i, k, timed=False):
        assert not timed
        return worker(i, k, ref.episode_file(key, i))

    return ac.Panel(
        ROOT / key,
        OUTPUT / key,
        rust.EXE,
        inputs,
        call,
        partial(fingerprint, key),
        partial(ref.verify, key),
        partial(cases.episodes, key),
        METHODS,
        WHOLE,
        STEPS,
        SEEDED,
    )


def agents(key, jobs, score):
    source = panel(key)
    assert cases.meta()["agents"][key]["shared_additions"] == 0
    if score:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(partial(ac.label, panel=source), MODELS))
    adapt_eval.report(source, jobs, COVERAGE)


def ordinary(key, jobs, score):
    folder = ROOT / key
    assert len(cases.documents(key)) == cases.meta()["suites"][key]["cases"]
    tags = np.asarray(read(folder / "groups.json"))
    old, new = (np.asarray(ref.verify(key, i)) for i in (10, 11))
    comparison = []
    for tag in ("all", *sorted(set(tags))):
        mask = np.ones(len(tags), dtype=bool) if tag == "all" else tags == tag
        d = old[mask] - new[mask]
        comparison.append(
            {
                "group": tag,
                "cases": len(d),
                "qwen35": int(old[mask].sum()),
                "qwen4": int(new[mask].sum()),
                "different": int((d != 0).sum()),
                "absolute": int(abs(d).sum()),
                "worst": int(abs(d).max()),
            }
        )
    csv_out(key + "_references.csv", comparison, OUTPUT)

    def compare(i):
        actual = np.asarray(ref.verify(key, i))
        assert len(tags) == len(actual)
        meta = fingerprint(key, i)
        f = folder / f"counts-{i}.json"
        if score:
            values = {}
            for k in OTHER:
                with worker(i, k, folder / "cases.json") as (_, n, cmd):
                    assert n == len(actual) and cmd("whole", 1) > 0
                    values[k] = cmd("values", 0)[:n]
                if k == "regular":
                    np.testing.assert_array_equal(
                        values[k], actual, err_msg=f"{key}/{i}"
                    )
            json_out(f, {"meta": meta, "counts": values})
        saved = read(f)
        assert saved["meta"] == meta
        values = saved["counts"]
        assert set(values) == set(OTHER)
        np.testing.assert_array_equal(values["regular"], actual)
        rows = []
        for group in ("all", *sorted(set(tags))):
            ix = (
                np.arange(len(tags))
                if group == "all"
                else np.flatnonzero(tags == group)
            )
            for k in OTHER:
                y, p = actual[ix], np.asarray(values[k])[ix]
                assert (p > 0).all()
                rows.append(
                    {
                        "suite": key,
                        "group": group,
                        "profile": i,
                        "method": k,
                        "abs_error": int(abs(p - y).sum()),
                        "signed_error": int((p - y).sum()),
                        **ac.stats(y, p),
                    }
                )
        print("checked", key, i, len(actual), flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = [r for part in pool.map(compare, MODELS) for r in part]
    csv_out(key + ".csv", rows, OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("score", "report"))
    p.add_argument("--key", choices=(*FORMATS, *SUITES))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    verify_export()
    rust.check()
    cases.meta()
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    for key in (args.key,) if args.key else (*FORMATS, *SUITES):
        run = agents if key in FORMATS else ordinary
        run(key, args.jobs, args.op == "score")
