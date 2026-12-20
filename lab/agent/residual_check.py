"""Check the Rust sparse scans against integer totals on earlier long texts."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import agent_counts as ac
import balance
import energy
import numpy as np
import residual_fit as fit
import residual_worker as rust
import residuals
import stand_run
from build import digest
from cache_lab import json_out
from labels import EXACT, model
from traces import HERE

MANIFEST = HERE / "residual_packs.json"


def verify(i):
    expected = json.loads(MANIFEST.read_bytes())
    hashes = rust.pin(i, rust.VARIANTS)
    assert hashes == expected["packs"][str(i)]
    return hashes


def freeze():
    info = {
        "calibration": digest(fit.OUT / "fit.json"),
        "source": digest(HERE / "sparse.rs"),
        "selection": digest(HERE / "RESIDUAL.md"),
        "packs": {str(i): rust.pin(i, rust.VARIANTS, write=True) for i in EXACT},
    }
    if MANIFEST.exists():
        assert info == json.loads(MANIFEST.read_bytes())
    else:
        json_out(MANIFEST, info)


def scores(i, geo, *, updates):
    # Decode the staged bytes exactly as the Rust worker will. The
    # development screens are independent of this file representation.
    x, idx, starts = geo
    yield from residuals.units(i, geo, updates=updates, rules={"rolling": (1, 4, 0)})
    for variant in rust.VARIANTS:
        raw = rust.pack(i, variant).read_bytes()
        other = np.frombuffer(raw, "u1", 65536).astype("i2") - 64
        chosen = np.frombuffer(raw, "u1", 65536, len(raw) - 131072).astype("i2") - 64
        adjust = np.frombuffer(raw, "i1", 65536, len(raw) - 65536).astype("i2")
        mask, gain = rust.shape(variant)
        keep = (mask >> (idx & 7)) & 1
        pick = x & 65535
        h = (x * np.uint32(0x9E3779B9)) >> 16
        score = np.where(
            keep, 4 * chosen[pick] + int(gain * 4) * adjust[h], 4 * other[pick]
        )
        if updates:
            score[starts] *= -1
        yield variant, np.add.reduceat(score, starts, dtype="i8")


def check(jobs):
    freeze()
    for i in EXACT:
        ac.pack(i)
    texts = []
    for source in (stand_run, balance):
        for g in source.inputs.LARGE:
            texts.extend(json.loads(source.STUDY.path(g).read_bytes()))
    assert len(texts) == 3354
    geometry = residuals.points(texts, updates=False)
    sizes = np.array([len(x.encode()) for x in texts])
    file = fit.OUT / "whole.json"
    json_out(file, [[[s[:1], s[1:]], 0] for s in texts])

    def replay(i):
        for k, total in scores(i, geometry, updates=False):
            control = k == "rolling"
            context = (
                energy.worker(str(rust.EXE), [file], "scan:" + model(i))
                if control
                else rust.worker(i, k, file, empty=True)
            )
            with context as (_, n, cmd):
                assert n == len(texts) and cmd("whole", 1) > 0
                actual = cmd("values", 0)[:n]
                expected = np.clip((total + 128) // 256, 1, sizes)
                np.testing.assert_array_equal(expected, actual, err_msg=f"{i} {k}")
        print("integer replay matched", i, flush=True)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(replay, EXACT))
    print(len(texts) * len(EXACT) * (1 + len(rust.VARIANTS)), "whole counts matched")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    check(p.parse_args().jobs)
