"""Test the frozen mixed scores on new coding issues and other long inputs."""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import adapt_eval
import adapt_worker as rust
import agent_counts as ac
import energy
import language_screen as screen
import numpy as np
from adapt_inputs import read
from build import PIN, digest, verify_export
from cache_lab import csv_out, json_out
from labels import model
from language_cases import CHOICE, FORMATS
from language_truth import PREVIOUS, References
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


@dataclass(frozen=True)
class Study:
    ref: References
    output: Path
    methods: tuple
    whole: tuple
    seeded: tuple
    other: tuple
    kernels: dict

    def table(self, k, i):
        if self.ref.timed:
            return self.ref.cases.table(k, i)
        return screen.table(k, i)

    def paths(self, i, k, file):
        if k in self.kernels:
            # The additional capped variants always use the newly selected table.
            selected = CHOICE if k.startswith("mixed_") else self.ref.cases.CHOICE
            return [file, self.table(selected, i)]
        return rust.paths(i, k, file)

    def worker(self, i, k, file):
        if k in self.kernels:
            return energy.worker(
                str(rust.EXE), self.paths(i, k, file), self.kernels[k] + ":" + model(i)
            )
        return rust.worker(i, k, file)

    @property
    def coverage(self):
        tables = (
            *adapt_eval.Coverage().tables[:2],
            (CHOICE, "mixed_roll", "mixed_auto", "mixed_scan", "mixed_pair"),
        )
        if self.ref.timed:
            tables += (
                (
                    self.ref.cases.CHOICE,
                    "dual_roll",
                    "dual_auto",
                    "dual_scan",
                    "dual_pair",
                ),
            )
        return adapt_eval.Coverage(
            tables, self.ref.cases.CHOICE, self.table, self.worker
        )

    def fingerprint(self, key, i):
        return {
            "profile": i,
            "model": model(i),
            "reference": PIN,
            "binary": digest(rust.EXE),
            "worker_lock": digest(HERE / "Cargo.lock"),
            "truth": self.ref.meta(key, i),
            "profiles": {k: digest(self.table(k, i)) for k in self.ref.cases.KEYS},
            "kernels": self.kernels,
        }

    def panel(self, key):
        def inputs(i, k, timed=False):
            return self.paths(i, k, self.ref.episode_file(key, i, timed))

        def call(i, k, timed=False):
            return self.worker(i, k, self.ref.episode_file(key, i, timed))

        return ac.Panel(
            self.ref.cases.ROOT / key,
            self.output / key,
            rust.EXE,
            inputs,
            call,
            partial(self.fingerprint, key),
            partial(self.ref.verify, key),
            partial(self.ref.cases.episodes, key),
            self.methods,
            self.whole,
            self.ref.cases.STEPS,
            self.seeded,
        )

    def agents(self, key, jobs, score):
        source = self.panel(key)
        if not self.ref.timed:
            assert self.ref.cases.meta()["agents"][key]["shared_additions"] == 0
        if score:
            with ThreadPoolExecutor(max_workers=jobs) as pool:
                list(pool.map(partial(ac.label, panel=source), MODELS))
        adapt_eval.report(source, jobs, self.coverage)
        if self.ref.timed:
            from traces import TIMED

            long = self.ref.cases.meta()["agents"]["long_seeds"]
            assert long >= TIMED
            groups = {
                "timed": slice(TIMED),
                "64k": slice(long),
                "32k": slice(long, None),
            }
            timed, strata = [], []
            for i in MODELS:
                counts = ac.read(i, source)
                for k in source.methods:
                    for name, s in groups.items():
                        for metric, (a, b) in ac.comparison(
                            counts["truth"][s], counts[k][s]
                        ).items():
                            row = {
                                "profile": i,
                                "method": k,
                                "metric": metric,
                                **ac.stats(a, b),
                            }
                            if name == "timed":
                                timed.append(row)
                            else:
                                strata.append({"original_prefix": name, **row})
            csv_out("timed_errors.csv", timed, source.output)
            csv_out("strata.csv", strata, source.output)

    def ordinary(self, key, jobs, score):
        folder = self.ref.cases.ROOT / key
        assert (
            len(self.ref.cases.documents(key))
            == self.ref.cases.meta()["suites"][key]["cases"]
        )
        tags = np.asarray(read(folder / "groups.json"))
        old, new = (np.asarray(self.ref.verify(key, i)) for i in (10, 11))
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
        csv_out(key + "_references.csv", comparison, self.output)

        def compare(i):
            actual = np.asarray(self.ref.verify(key, i))
            assert len(tags) == len(actual)
            meta = self.fingerprint(key, i)
            f = folder / f"counts-{i}.json"
            if score:
                values = {}
                for k in self.other:
                    with self.worker(i, k, folder / "self.ref.cases.json") as (
                        _,
                        n,
                        cmd,
                    ):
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
            assert set(values) == set(self.other)
            np.testing.assert_array_equal(values["regular"], actual)
            rows = []
            for group in ("all", *sorted(set(tags))):
                ix = (
                    np.arange(len(tags))
                    if group == "all"
                    else np.flatnonzero(tags == group)
                )
                for k in self.other:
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
        csv_out(key + ".csv", rows, self.output)


INITIAL = Study(PREVIOUS, OUTPUT, METHODS, WHOLE, SEEDED, OTHER, KERNELS)
panel = INITIAL.panel
fingerprint = INITIAL.fingerprint


def prospect():
    import prospect_cases as final

    ref = References(final, final.PLAN, "prospect", True)
    dual = {
        "dual_pair": "pair",
        "dual_roll": "rolling",
        "dual_auto": "auto",
        "dual_scan": "scan",
    }
    return Study(
        ref,
        REPORT / "prospect",
        (*METHODS, *dual),
        (*WHOLE, "dual_pair", "dual_scan"),
        (*SEEDED, "dual_roll"),
        (*OTHER, "dual_pair", "dual_scan"),
        {**KERNELS, **dual},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("score", "report"))
    p.add_argument("--key")
    p.add_argument("--prospect", action="store_true")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    verify_export()
    rust.check()
    study = prospect() if args.prospect else INITIAL
    study.ref.cases.meta()
    names = (*FORMATS, *study.ref.cases.SUITES)
    if args.key and args.key not in names:
        p.error("invalid key")
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    for key in (args.key,) if args.key else names:
        run = study.agents if key in FORMATS else study.ordinary
        run(key, args.jobs, args.op == "score")
