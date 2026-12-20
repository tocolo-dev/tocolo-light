"""Pick fixed sample limits on previously measured issues before fresh evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor

import adapt_fit as fit
import adapt_prior as prior
import adapt_screen as screen
import agent_counts as ac
import grid
import numpy as np
from build import digest, put
from cache_lab import csv_out
from residual_cases import pin
from traces import HERE, REPORT
from truth import MODELS

PACKS = {
    "standard": "original",
    "agent": "all-1",
    "balanced": "floor-all-4",
    "blend": "blend-all-0.25",
}
SELECTED = HERE / "adapt_packs.json"
ROOT = fit.ROOT / "packs"
CAPS = (512, 1024, 2048, 4096, 8192)
WIDTHS = (16, 32, 64, 128)


def path(name, i):
    return ROOT / f"{name}-{i}.tlp"


def metadata():
    return {
        "original": digest(fit.PINS),
        "policies": digest(prior.PINS),
        "keys": PACKS,
        "hashes": {
            name: {str(i): digest(path(name, i)) for i in MODELS} for name in PACKS
        },
    }


def export():
    prior.check()
    for name, k in PACKS.items():
        for i in MODELS:
            header = fit.original(i).read_bytes()[:8]
            table = fit.table(k, i)
            raw = (table[:65536] + 64).astype("u1").tobytes() + table[65536:].astype(
                "i1"
            ).tobytes()
            put(path(name, i), header + raw)
            if name == "standard":
                assert digest(path(name, i)) == ac.pack(i)
    pin(SELECTED, metadata())


def predict(plan, y, what, cap=None, width=32, placement="golden"):
    s = grid.units(plan, cap, width, placement)
    if what == "advance":
        return np.c_[
            y[:, 0], y[:, :1] + ((s.reshape(len(y), -1).cumsum(axis=1) + 32) // 64)
        ]
    return np.clip((s + 32) // 64, 1, plan[0])


def variable(n):
    return np.where(n < 32768, 4096, np.where(n < 131072, 8192, 16384))


def screen_all(jobs):
    export()
    rows = []
    for tag, panel in screen.DEV.items():
        data = panel.episodes()
        labels = {i: ac.read(i, panel) for i in MODELS}
        for op in ("advance", "whole"):
            geo = grid.points(data, op)

            def run(key, op=op, geo=geo, labels=labels, tag=tag):
                i, name = key
                y = labels[i]["truth"]
                plan = grid.prepare(i, geo, path(name, i))

                def obs(cap, width, policy):
                    if op == "advance":
                        target = np.diff(y)
                        p = np.diff(predict(plan, y, op, cap, width))
                    else:
                        target = y[:, -1]
                        phase = "strata" if policy == "current" else "golden"
                        p = predict(plan, y, op, cap, width, phase)
                    if name == "standard":
                        if policy == "full":
                            ref = (
                                np.diff(labels[i]["rolling"])
                                if op == "advance"
                                else labels[i]["scan"][:, -1]
                            )
                            np.testing.assert_array_equal(ref, p)
                        if policy == "current":
                            np.testing.assert_array_equal(labels[i]["pair"][:, -1], p)
                    size = plan[1] * 2
                    used = size if cap is None else np.minimum(size, cap)
                    return screen.measured(
                        {
                            "panel": tag,
                            "profile": i,
                            "operation": op,
                            "pack": name,
                            "active_bytes": int(used.sum()),
                            "bytes": int(plan[0].sum()),
                        },
                        policy,
                        target,
                        p,
                    )

                result = [obs(None, 32, "full")]
                if op == "whole":
                    result.append(obs(variable(plan[0]), 32, "current"))
                for cap in CAPS:
                    for width in WIDTHS:
                        if cap // width >= 8:
                            result.append(obs(cap, width, f"{cap}x{width}"))
                return result

            with ThreadPoolExecutor(max_workers=jobs) as pool:
                for part in pool.map(
                    run,
                    [(i, name) for name in ("standard", "balanced") for i in MODELS],
                ):
                    rows.extend(part)
            print("checked samples", tag, op, flush=True)
    csv_out("adapt_budget.csv", rows, REPORT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("export", "screen"))
    p.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    args = p.parse_args()
    if args.op == "screen":
        screen_all(args.jobs)
    else:
        export()
