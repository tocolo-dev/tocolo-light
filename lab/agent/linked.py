"""Link the unmodified Light crate as a real Rust dependency and replay both panels."""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial

import agent_counts as ac
import confirm
import confirm_build
import energy
import native
import numpy as np
from build import digest, put, verify_export
from cache_lab import LAB, PROJECT, csv_out
from fragments import predict, split
from labels import model
from traces import HERE, REPORT
from truth import MODELS

CRATE = LAB / "integrated-agent"
EXE = CRATE / "target/release/cascade"
OUTPUT = REPORT / "integrated"
PANELS = {"first": ac.FIRST, "confirmation": confirm.NEXT}
ROLLING = ("rolling", "auto", "scan")


def source():
    # Preserve the measurement loop and all exact baselines. Swap only the
    # private extension methods for calls to the real public Rust API.
    text = (HERE / "replay.rs").read_text()
    change = confirm_build.change
    text = change(text, "append::Rolling, ", "")
    text = change(text, "#[cfg(test)]\nmod checks;", (HERE / "linked.rs").read_text())
    lo = text.index("    fn rolling<const STEP")
    hi = text.index("\n}", lo)
    text = text[:lo] + text[hi:]
    lo = text.index('                "half" =>')
    hi = text.index("                _ => panic!", lo)
    return (
        text[:lo]
        + '                "rolling" | "auto" | "scan" => run.linked(c, name),\n'
        + text[hi:]
    )


def build(crate=CRATE, main=source):
    verify_export()
    assert (crate / "../../../..").resolve() == PROJECT
    manifest = confirm_build.change(
        native.MANIFEST, 'path="core"', 'path="../../../.."'
    )
    put(crate / "Cargo.toml", manifest.encode())
    put(crate / "Cargo.lock", (HERE / "Cargo.lock").read_bytes())
    put(crate / "src/main.rs", main().encode())
    flags = ["--release", "--locked", "--offline"]
    for cmd in [
        ["clippy", *flags, "--all-targets", "--", "-D", "warnings"],
        ["test", *flags, "--bin", "cascade", "--", "--nocapture"],
        ["build", *flags, "--bin", "cascade"],
    ]:
        subprocess.run(["cargo", *cmd], cwd=crate, check=True)


def worker(i, k, timed=False, *, panel):
    return energy.worker(str(EXE), panel.paths(i, k, timed), k + ":" + model(i))


def check(name, i):
    panel = PANELS[name]
    panel.verify(i)
    linked = replace(panel, exe=EXE, worker=partial(worker, panel=panel))
    truth = ac.read(i, panel)
    rows = []

    def same(k, writes, observed):
        np.testing.assert_array_equal(observed, truth[k], err_msg=k)
        rows.append(
            {
                "panel": name,
                "profile": i,
                "method": k,
                "writes": writes,
                "boundaries": int(observed.size),
                "different": int((observed != truth[k]).sum()),
                "binary": digest(EXE),
            }
        )

    for k in (*ROLLING, "pair", "legacy", "stream"):
        same(k, 1, ac.predictions(i, k, linked))
    data = panel.episodes()
    file = panel.root / f"integrated-{i}.json"
    for n in (8, 64):
        parts = [[x[0], *[p for s in x[1:] for p in split(s, n)]] for x in data]
        put(
            file,
            json.dumps(
                [
                    [row, int(y)]
                    for row, y in zip(parts, truth["truth"][:, 0], strict=True)
                ],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode(),
        )
        for k in ROLLING:
            same(k, n, predict(EXE, i, k, file, n))
    print(name, model(i), "all integrated outputs match", flush=True)
    return rows


def validate(jobs):
    verify_export()
    assert digest(CRATE / "Cargo.lock") == digest(HERE / "Cargo.lock")
    assert (CRATE / "src/main.rs").read_text() == source()
    rows = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for name in PANELS:
            for values in pool.map(partial(check, name), MODELS):
                rows.extend(values)
    csv_out("parity.csv", rows, OUTPUT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("build", "check"))
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ.pop("TOKENIZERS_PARALLELISM", None)
    if args.op == "build":
        build()
    else:
        validate(args.jobs)
