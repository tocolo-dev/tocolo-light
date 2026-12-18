"""Compare a full local sum with reusing a base at any UTF-8 edit position."""

import argparse
import json
import random
import statistics

import grid_benchmark as grid
import grid_inputs as edits
from arch_checks import test_native
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from language_benchmark import capture
from profiles import PROFILES, ROOT
from v2_benchmark import native
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = OUT / "steady-native"
EXE = NATIVE / "target/release/v2-benchmark"
DIR = OUT / "steady"
FROZEN = DIR / "frozen.json"
SITES = DIR / "sites.json"
SITE_SEED = 6414777
# Keep reference batches short, especially for the large source documents.
LIVE = {
    "live-small": (0, 512, 128),
    "live-medium": (513, 8192, 48),
    "live-long": (8193, 1 << 20, 12),
}
VALIDATE = (
    "everyday",
    "field",
    "confirm",
    "challenge",
    "documents",
    "longform",
    "separators",
    "edges",
)
TEST = ("edits", *LIVE)
TIMED = ("everyday", "confirm", *LIVE)
JOBS = tuple((g, i) for g in TIMED for i in REPRESENTATIVE)
NEW = ("steady3", "steady4", "steady6")
OPS = (*grid.SIMPLE, "grid_four", "full6", *NEW, "raw3")
FAST = (
    "preview3",
    "preview4",
    "preview6",
    "slot3",
    "slot4",
    "slot6",
    "build3",
    "build4",
    "build6",
)


def build():
    grid.prior.check_frozen()
    source = grid.NATIVE / "light"
    core = NATIVE / "light"
    assert (source / "src/v2/fold/grid.rs").read_bytes() == (
        ROOT / "lab/grid.rs"
    ).read_bytes()
    for path in (
        source / "Cargo.toml",
        source / "build.rs",
        *(source / "src").rglob("*"),
    ):
        if path.is_file():
            put(core / path.relative_to(source), path.read_bytes())
    mod = core / "src/v2/fold.rs"
    put(mod, mod.read_bytes() + b"\npub mod steady;\n")
    put(mod.with_suffix("") / "steady.rs", (ROOT / "lab/steady.rs").read_bytes())
    native(True, folder=NATIVE, light=core, source="steady_bench.rs")
    test_native(NATIVE)


def panels(texts):
    """Draw a subset for timing only. Keep all three positions in each draw."""
    size = len(edits.NAMES)
    assert size == 6 and len(texts) % size == 0
    for name, (lo, hi, limit) in LIVE.items():
        rows = [
            j
            for j in range(0, len(texts), size)
            if lo <= len(texts[j + 1].encode()) <= hi
        ]
        rng = random.Random(f"{SITE_SEED}/{name}")
        data = []
        for j in rng.sample(rows, min(limit, len(rows))):
            _, prefix, append, _, front, middle = texts[j : j + size]
            extra = append[len(prefix) :]
            assert len(extra) == 1
            for offset, at, s in (
                (2, len(prefix), append),
                (4, 0, front),
                (5, len(prefix) // 2, middle),
            ):
                assert prefix[:at] + extra + prefix[at:] == s
                data.append((j + offset, [prefix, len(prefix[:at].encode()), extra]))
        rng.shuffle(data)
        if data:
            ids, values = zip(*data, strict=True)
            yield name, list(ids), list(values)


def paths(g):
    if g in LIVE:
        return [DIR / f"{g}.json"]
    return grid.paths(g)


def sites(check):
    meta = edits.verified()
    result = {"grid": digest(edits.PANEL), "seed": SITE_SEED, "groups": {}}
    texts = json.loads(edits.INPUT.read_bytes())
    assert len(texts) == meta["texts"]
    for name, ids, rows in panels(texts):
        path = paths(name)[0]
        edits.save(path, rows, check)
        n = [len(v[0].encode()) for v in rows]
        assert len(set(ids)) == len(ids) == 3 * LIVE[name][2]
        result["groups"][name] = {
            "ids": ids,
            "source_bytes": [min(n), statistics.median(n), max(n)],
            "insertions": len(rows),
            "sha256": digest(path),
        }
    assert tuple(result["groups"]) == tuple(LIVE)
    export(SITES, result, check)


def methods(g):
    return (*OPS, *FAST) if g in LIVE else OPS


def timed(g):
    assert g in TIMED
    return (*methods(g), "regular")


def runfile(g, i, j):
    return DIR / f"meter-{g}-{i}-{j}.json"


def snapshot():
    parent = grid.check_frozen()
    files = ("steady.rs", "steady_bench.rs", "steady_benchmark.py", "steady_report.py")
    live = json.loads(SITES.read_bytes())
    assert live["grid"] == digest(edits.PANEL)
    inputs = {g: {p.name: digest(p) for p in paths(g)} for g in (*VALIDATE, *TEST)}
    for g, hashes in inputs.items():
        if g in LIVE:
            assert list(hashes.values()) == [live["groups"][g]["sha256"]]
        else:
            assert parent["inputs"][g] == hashes
    for i in EXACT:
        assert grid.weights(i) == parent["parameters"][PROFILES[i][0]]
    return {
        "parent": digest(grid.FROZEN),
        "reference": parent["reference"],
        "sources": {name: digest(ROOT / "lab" / name) for name in files},
        "executable": digest(EXE),
        "parameters": parent["parameters"],
        "inputs": inputs,
        "live": live,
        "methods": {g: list(methods(g)) for g in inputs},
        "timed": list(TIMED),
    }


def check_frozen():
    value = json.loads(FROZEN.read_bytes())
    assert value == snapshot()
    return value


def run(stage, check, resume):
    if stage == "build":
        build()
        return
    if stage == "sites":
        sites(check)
        return
    if stage == "freeze":
        sites(True)
        export(FROZEN, snapshot(), check)
        return
    info = check_frozen()
    if stage == "measure":
        record(EXE, JOBS, resume, grid.weights, runfile, paths, timed)
    else:
        for group in VALIDATE if stage == "validation" else TEST:
            capture(
                EXE,
                group,
                paths(group),
                methods(group),
                lambda i: info["parameters"][PROFILES[i][0]],
                DIR,
                EXACT,
                light,
            )
    assert info == check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stages",
        nargs="+",
        choices=("build", "sites", "freeze", "validation", "score", "measure"),
    )
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    DIR.mkdir(parents=True, exist_ok=True)
    for stage in args.stages:
        run(stage, args.check, args.resume)
