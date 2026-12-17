"""Decompose full-scan error, coverage and the cost of sampling corrections."""

import argparse
import functools
import json

import document_report as docs
import family_timing
import multirate_benchmark as suite
import numpy as np
import practical_report as paired
from boundary_fit import hash32
from boundary_report import export
from energy import digest
from language_report import read_predictions
from multirate_benchmark import (
    DIR,
    GROUPS,
    JOBS,
    OPS,
    REPRESENTATIVE,
    check_frozen,
    paths,
    profiles,
)
from profiles import PROFILES, ROOT
from query_report import stats
from six_fit import hash6

SCORES = DIR / "validation.json"
REPORT = ROOT / "docs/multirate.json"
# cap, width, 4-byte inverse sampling rate, 6-byte inverse sampling rate
CONFIGS = {
    "bal2": (2048, 64, 1, 1),
    "bal4": (4096, 64, 1, 1),
    "bal8": (8192, 64, 1, 1),
    "bal16": (16384, 64, 1, 1),
    **{f"width{w}": (4096, w, 1, 1) for w in (16, 32, 128)},
    **{
        f"{kind}{kb}_{suffix}": (1024 * kb, 32, k if kind == "tri" else 1, k)
        for kind in ("tri", "pair")
        for kb, k, suffix in (
            (2, 2, "half"),
            (4, 2, "half"),
            (4, 4, "quarter"),
            (8, 4, "quarter"),
        )
    },
}


@functools.cache
def texts(group):
    return [s for p in paths(group) for s in json.loads(p.read_bytes())]


def reference(group, i, sha, files):
    y, prior = docs.reference(group, i, sha, files)
    z = read_predictions(DIR / f"{group}-{i}.bin", OPS, sha, files, len(y))
    p = dict(zip(OPS, z.astype(np.int64), strict=True))
    b = docs.lengths(group)[0]
    assert ((z > 0) & (z <= b)).all()
    eq = np.testing.assert_array_equal
    eq(p["next_fast"], prior["next_fast"])
    eq(p["next_balanced"], prior["next_balanced"])
    eq(p["fast4"], prior["fixed4096"])
    eq(
        p["next_balanced"],
        np.where(b >= 131072, p["bal16"], np.where(b >= 32768, p["bal8"], p["bal4"])),
    )
    for k, (cap, *_) in CONFIGS.items():
        mask = b <= cap + 7
        eq(p[k][mask], p["full_balanced"][mask])
    return y, p


def phase(x):
    x = (x * 0x9E3779B9) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    return (((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF) >> 16


@functools.cache
def plan(cap, width, r4, r6):
    n = cap // width
    bins = [(i << 16) + phase(i + 1) for i in range(n)]

    def rate(k):
        masks = np.array(
            [k if i % k == phase(0x100000 + i // k) % k else 0 for i in range(n)]
        )
        assert masks.sum() == n
        return masks[:, None]

    return np.asarray(bins), rate(r4), rate(r6)


def audit(group, i, p):
    # Build every pair in Python first. Then use absolute positions to
    # reconstruct each sampled prediction, independent of the Rust loads.
    files = suite.machine_preview.filenames(i)
    raw = np.fromfile(files["corrected.bin"], "u1")
    tri = raw[: 1 << 24]
    patch = raw[1 << 24 :].view("i1")
    extra = np.fromfile(files["extra.bin"], "u1").reshape(-1, 2)
    candidates = [
        j
        for j, s in enumerate(texts(group))
        if len(s.encode()) >= 16392 and s[:1] != s[1:2] and not s[:1].isdigit()
    ]
    chosen = candidates[:: max(1, len(candidates) // 8)][:8]
    assert chosen
    for j in chosen:
        src = texts(group)[j].encode()
        n = len(src)
        buf = b"\xff\xff" + src + b"\xff" * 7
        x = np.ndarray(((n + 1) // 2,), "<u8", buffer=buf, strides=(2,)) & np.uint64(
            (1 << 48) - 1
        )
        mid = (x >> 8).astype(np.uint32)
        a = tri[mid & 0xFFFFFF].astype(np.int64) - 64
        b = 2 * patch[hash32(mid) >> 12].astype(np.int64)
        h = hash6(x)
        entries = extra[h >> 43]
        c = np.where(
            entries[:, 0] == (h >> 35).astype("u1"), entries[:, 1].view("i1"), 0
        ).astype(np.int64)
        all_points = a + b + c
        body = (n - 6) // 2
        ends = int(all_points[0] + all_points[1 + body :].sum())

        def finish(z, n=n):
            return min(n, max(1, (int(z) + 32) // 64))

        assert finish(all_points.sum()) == p["full_balanced"][j]
        for name, cfg in CONFIGS.items():
            cap, width, _, _ = cfg
            bins, w4, w6 = plan(*cfg)
            count = len(bins)
            k = cap // 2
            first = (
                1
                + np.arange(count) * (width // 2)
                + (body - k) * bins // (count * 65536)
            )
            idx = first[:, None] + np.arange(width // 2)
            assert idx.max() <= body and np.all(np.diff(idx.ravel()) > 0)
            subtotal = int((a[idx] + b[idx] * w4 + c[idx] * w6).sum()) * body
            scaled = (abs(subtotal) // k) * (-1 if subtotal < 0 else 1)
            assert finish(ends + scaled) == p[name][j], (group, i, j, name)
    return len(chosen) * (1 + len(CONFIGS))


def panel(group, tables):
    files = {f.name: digest(f) for f in paths(group)}
    rows = [reference(group, i, tables[i], files) for i in profiles(group)]
    y = np.stack([v for v, _ in rows])
    p = {k: np.stack([z[k] for _, z in rows]) for k in OPS}
    b = docs.lengths(group)[0]
    longest = b >= 16392
    assert longest.any()
    out = {
        "texts": len(b),
        "bytes": int(b.sum()),
        "families": len(rows),
        "audited": sum(
            audit(group, i, z)
            for i, (_, z) in zip(profiles(group), rows, strict=True)
            if i in REPRESENTATIVE
        ),
        "methods": {k: stats(y, z) for k, z in p.items()},
        "longer_than_cap": {
            "texts": int(longest.sum()),
            "methods": {k: stats(y[:, longest], z[:, longest]) for k, z in p.items()},
        },
    }
    if group == "documents":
        keys = np.array(
            [k for _, k, _ in json.loads((docs.SOURCE / "groups.json").read_bytes())]
        )
        strata = [(keys == k, np.arange((keys == k).sum())) for k in sorted(set(keys))]
        trials = paired.bootstrap(y, list(p.values()), strata)
        trial = dict(zip(p, trials, strict=True))
        out["paired"] = {
            "seed": paired.SEED,
            "repeats": paired.REPEATS,
            "difference_ci95_pp": {
                f"{a}_minus_{r}": paired.interval(trial[a] - trial[r])
                for a, r in (
                    ("tri2_half", "next_fast"),
                    ("tri4_half", "fast4"),
                    ("tri4_quarter", "bal2"),
                    ("tri8_quarter", "bal4"),
                    ("pair2_half", "bal2"),
                    ("pair4_half", "bal4"),
                    ("pair4_quarter", "bal4"),
                    ("width16", "bal4"),
                    ("width32", "bal4"),
                    ("width128", "bal4"),
                    ("full_fast", "next_fast"),
                    ("full_balanced", "next_balanced"),
                )
            },
        }
    print(
        group, {k: round(v["wape"], 3) for k, v in out["methods"].items()}, flush=True
    )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("validation", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    result = check_frozen()
    tables = {i: result["parameters"][PROFILES[i][0]] for i in profiles("documents")}
    result["validation"] = {g: panel(g, tables) for g in GROUPS}
    timed = args.stage == "report"
    if timed:
        assert json.loads(SCORES.read_bytes()) == result
        result.update(family_timing.measure(suite, JOBS, tables, reference))
        assert result["timing_protocol"]["executable"] == result["executable"]
    export(REPORT if timed else SCORES, result, args.check)
