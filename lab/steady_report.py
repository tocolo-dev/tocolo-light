"""Verify estimates at every byte, including all single-character previews."""

import argparse
import functools
import json
from decimal import Decimal

import family_timing
import grid_audit
import grid_inputs as edits
import grid_report
import numpy as np
import steady_benchmark as suite
from boundary_report import export
from energy import digest
from guard_report import scores
from language_report import read_predictions
from profiles import PROFILES, ROOT
from steady_benchmark import DIR, EXACT, LIVE, NEW, OPS, TEST, VALIDATE

PRIOR = DIR / "validation.json"
SCORES = DIR / "scores.json"
REPORT = ROOT / "docs/steady.json"
equal = np.testing.assert_array_equal
PAIRS = (
    ("steady3", "next_fast"),
    ("steady4", "next_fast"),
    ("steady6", "next_balanced"),
    ("steady6", "full6"),
    ("steady6", "grid_four"),
    ("steady6", "selective"),
    ("steady6", "steady4"),
)


@functools.lru_cache(1)
def lengths(group):
    texts = [s for p in suite.paths(group) for s in json.loads(p.read_bytes())]
    return texts, np.array([len(s.encode()) for s in texts])


@functools.cache
def live_positions():
    return json.loads(suite.SITES.read_bytes())["groups"]


def reference(g, i, sha, files):
    if g in LIVE:
        j = np.array(live_positions()[g]["ids"])
        y, p = reserved(i)
        source = {k: v[j] for k, v in p.items()}
        y = y[j]
    else:
        y, source = grid_report.reference(g, i, sha, files)
    names = suite.methods(g)
    pred = read_predictions(DIR / f"{g}-{i}.bin", names, sha, files, len(y))
    p = dict(zip(names, pred.astype(np.int64), strict=True))
    for k, v in p.items():
        if k in source:
            equal(v, source[k])
        elif k in suite.FAST:
            equal(v, p["steady" + k[-1]])
    if g not in LIVE:
        _, n = lengths(g)
        assert (pred <= n).all()
        use = n <= 4103
        equal(p["full6"][use], p["next_balanced"][use])
    return y, p


@functools.cache
def reserved(i):
    info = json.loads(suite.FROZEN.read_bytes())
    return reference(
        "edits", i, info["parameters"][PROFILES[i][0]], info["inputs"]["edits"]
    )


def batches(texts):
    j = 0
    size = 0
    raw = []
    for text in texts:
        b = text.encode()
        size += len(b)
        raw.append(b)
        if size >= 1 << 20:
            yield j, raw
            j += len(raw)
            raw = []
            size = 0
    if raw:
        yield j, raw


@functools.cache
def direct(i):
    table = np.memmap(
        suite.OUT / f"quick-direct-{PROFILES[i][0]}.bin", mode="r", dtype="u1"
    )
    assert table.size == 1 << 24
    return table


class Both:
    """Two independent lanes of every document. Use signed sums until the end."""

    def __init__(self, seq):
        n = self.n = np.array(list(map(len, seq)), np.int64)
        assert n.min() > 0
        start = self.start = n.cumsum() - n
        byte = np.arange(int(n.sum()))
        row = np.repeat(np.arange(len(seq)), n)
        position = byte - start[row]
        self.even = position % 2 == 0
        padded = b"\xff" * 2 + (b"\xff" * 5).join(seq) + b"\xff" * 5
        windows = np.ndarray(
            (len(padded) - 7,), buffer=padded, dtype="<u8", strides=(1,)
        )
        six = windows[byte + 5 * row] & np.uint64(0xFFFFFFFFFFFF)
        key = (six >> 8).astype(np.uint32)
        self.three = key & 0xFFFFFF
        self.four = (key * np.uint32(0x9E3779B9)) >> 12
        hashed = six * np.uint64(0x9E3779B97F4A7C15)
        self.slot = hashed >> 43
        self.tag = (hashed >> 35).astype("u1")

    def lanes(self, raw):
        def total(active):
            return np.add.reduceat(np.where(active, raw, 0), self.start, dtype=np.int64)

        return total(self.even), total(~self.even) + 64

    def predict(self, tables, quick):
        main, four, labels, values = tables
        x = main[self.three].astype(np.int64) - 64
        y = x + 2 * four[self.four].astype(np.int64)
        z = y + np.where(labels[self.slot] == self.tag, values[self.slot], 0)
        pred = {}
        standalone = quick[self.three].astype(np.int64) - 64
        for k, v in zip((*NEW, "raw3"), (standalone, y, z, x), strict=True):
            a, b = self.lanes(v)
            pred[k] = np.clip((a + b + 64) // 128, 1, self.n)
            if k == "steady6":
                pred["full6"] = np.clip((a + 32) // 64, 1, self.n)
        return pred


def verify(texts, rows):
    runs = np.array([grid_audit.same_scalar(t) for t in texts])
    numbers = np.array([s.isascii() and s.isdigit() for s in texts])
    checked = 0
    for j, seq in batches(texts):
        check = Both(seq)
        chunk = slice(j, j + len(seq))
        for i, p in rows.items():
            name = PROFILES[i][0]
            z = check.predict(grid_audit.tables(i), direct(i))
            for k in (*NEW, "raw3"):
                equal(z[k], p[k][chunk], err_msg=f"{name} {k} at {j}")
            use = runs[chunk]
            if name not in ("glm4", "glm5"):
                use = use | numbers[chunk]
            equal(
                p["full6"][chunk],
                np.where(use, p["next_balanced"][chunk], z["full6"]),
                err_msg=name,
            )
        checked += len(seq)
    assert checked == len(texts)
    return checked * len(rows) * (len(NEW) + 1)


def read(g, snap):
    data = {
        i: reference(g, i, snap["parameters"][PROFILES[i][0]], snap["inputs"][g])
        for i in EXACT
    }
    return np.stack([t for t, _ in data.values()]), {i: v for i, (_, v) in data.items()}


def receipt(g):
    return {
        f.name: digest(f)
        for i in EXACT
        for ext in ("bin", "json")
        for f in (DIR / f"{g}-{i}.{ext}",)
    }


def audit(new, check):
    info = suite.check_frozen()
    answer = {"frozen": digest(suite.FROZEN), "checks": {}, "files": {}}
    for g in TEST if new else VALIDATE:
        _, rows = read(g, info)
        if g in LIVE:
            n = live_positions()[g]["insertions"]
            checked = {"verified_against_edits": n * len(EXACT) * len(suite.methods(g))}
        else:
            texts, _ = lengths(g)
            checked = {"independent": verify(texts, rows)}
            if g == "edits":
                assert len(texts) % 6 == 0
                # check_edits in the Rust worker checks ten operations
                # per group, width and family, including deleting an edit.
                checked["rust_edits"] = len(texts) // 6 * 10 * len(NEW) * len(EXACT)
        print(g, checked, flush=True)
        answer["checks"][g] = checked
        answer["files"].update(receipt(g))
    export(
        DIR / ("audit-edits.json" if new else "audit-validation.json"), answer, check
    )


def series(new, info):
    audit_path = DIR / ("audit-edits.json" if new else "audit-validation.json")
    data = json.loads(audit_path.read_bytes())
    assert data["frozen"] == digest(suite.FROZEN)
    groups = TEST if new else VALIDATE
    assert tuple(data["checks"]) == groups
    result = {}
    verified = {}
    for g in groups:
        y, p = read(g, info)
        z = {k: np.stack([p[i][k] for i in EXACT]) for k in OPS}
        verified.update(receipt(g))
        entry = {
            "texts": y.shape[1],
            "checks": data["checks"][g],
            "methods": {k: scores(y, v) for k, v in z.items()},
            "by_family": {
                PROFILES[i][0]: {
                    k: round(float(100 * abs(v[j] - y[j]).sum() / y[j].sum()), 5)
                    for k, v in z.items()
                }
                for j, i in enumerate(EXACT)
            },
        }
        if g == "edits":
            tags = json.loads(edits.KEYS.read_bytes())
            entry["changes"] = grid_report.transitions(y, z, tags, OPS, PAIRS)
        result[g] = entry
        print(
            g, {k: round(v["wape"], 3) for k, v in entry["methods"].items()}, flush=True
        )
    assert data["files"] == verified
    return {"groups": result, "audit": digest(audit_path)}


def crossover(data):
    """Smallest number of proposals beating rescans including initial preparation."""

    def first(build, update, scan):
        build, update, scan = (Decimal(str(v)) for v in (build, update, scan))
        if build < scan:
            return 1
        return 2 + int((build - scan) // (scan - update)) if update < scan else None

    return {
        f"{w}_vs_{baseline}": {
            unit: first(
                data[f"build{w}"][unit], data[f"preview{w}"][unit], data[baseline][unit]
            )
            for unit in ("ns", "uJ")
        }
        for w in (3, 4, 6)
        for baseline in (f"steady{w}", "selective", "next_balanced", "regular")
    }


def report(stage):
    info = suite.check_frozen()
    info["validation"] = series(False, info)
    if stage != "validation":
        assert info == json.loads(PRIOR.read_bytes())
        info["test"] = series(True, info)
    if stage == "report":
        assert info == json.loads(SCORES.read_bytes())
        tables = {i: info["parameters"][PROFILES[i][0]] for i in EXACT}
        info.update(family_timing.measure(suite, suite.JOBS, tables, reference))
        assert info["timing_protocol"]["executable"] == info["executable"]
        info["first_win"] = {
            g: {
                name: crossover(row["methods"])
                for name, row in info["timings"][g].items()
            }
            for g in LIVE
        }
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stage",
        choices=("audit-validation", "audit-edits", "validation", "scores", "report"),
    )
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    if args.stage.startswith("audit"):
        audit(args.stage == "audit-edits", args.check)
    else:
        target = {"validation": PRIOR, "scores": SCORES, "report": REPORT}[args.stage]
        export(target, report(args.stage), args.check)
