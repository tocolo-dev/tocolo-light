"""Freeze the grid and observations before scoring the reserved edit groups."""

import argparse
import json
from functools import lru_cache

import grid_build
import grid_inputs as edits
import lexicon_benchmark as prior
import lexicon_edges
import policy_benchmark as policy
from boundary_count import EXACT
from boundary_report import export
from energy import digest
from grid_build import EXE
from grid_inputs import DIR
from language_benchmark import capture
from panel_references import model
from profiles import BASE, PROFILES, ROOT
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = grid_build.NATIVE
FROZEN = DIR / "frozen.json"
VALIDATE = (
    "everyday",
    "field",
    "confirm",
    "challenge",
    "documents",
    "longform",
    "separators",
    "assistance",
    "dialogs_ja",
    *prior.GROUPS,
    "edges",
)
TIMED = ("everyday", "field", "confirm", "documents", "longform")
JOBS = tuple((g, i) for g in TIMED for i in REPRESENTATIVE)
SIMPLE = ("bytes4", "chars4", "next_fast", "next_balanced", "selective")
PHRASES = ("separated", "short_selective")
GRID = ("grid_fast", "grid_four", "grid_full", "grid_half", "grid_quarter")
ROUTES = ("fade512", "prefix512", "fade4096", "prefix4096", "fade_quarter")
OPS = (*SIMPLE, *PHRASES, *GRID, *ROUTES)


def paths(g):
    if g == "edits":
        return [edits.INPUT]
    if g == "edges":
        return [lexicon_edges.INPUT]
    if g in prior.GROUPS or g in prior.VALIDATE:
        return prior.paths(g)
    return policy.paths(g)


def weights(i):
    return prior.weights(i)


def timed(g):
    assert g in TIMED
    return (*OPS, "regular")


def runfile(g, i, j):
    return DIR / f"meter-{g}-{i}-{j}.json"


def packed(g, part):
    return DIR / f"{part}-{g}.json"


def uses_price(s):
    if not s or s.isascii() or len(s) > 4096:
        return False
    if prior.RUN.search(s):
        return prior.eligible(s, True)
    return bool(prior.pieces(s, True))


@lru_cache(1)
def layout(g):
    """Check eligibility and prepare the prefixes for the older Rust worker."""
    texts = [s for p in paths(g) for s in json.loads(p.read_bytes())]
    size = []
    use = []
    heads = {}
    tails = {}
    plans = {512: [], 4096: []}
    for i, text in enumerate(texts):
        raw = text.encode()
        size.append(len(raw))
        use.append(uses_price(text))
        for cap, cuts in plans.items():
            if len(raw) <= cap:
                continue
            v = raw[:cap].decode(errors="ignore")
            if uses_price(v):
                tail = text[len(v) :]
                assert (
                    tail
                    and text == v + tail
                    and len(v.encode()) + len(tail[0].encode()) > cap
                )
                cuts.append(
                    (
                        i,
                        heads.setdefault(v, len(heads)),
                        tails.setdefault(tail, len(tails)),
                    )
                )
    return texts, size, use, heads, tails, plans


def snapshot():
    parent = prior.check_frozen()
    controls = json.loads(policy.FROZEN.read_bytes())
    labels = json.loads(edits.LABELS.read_bytes())
    edges = json.loads(lexicon_edges.LABELS.read_bytes())
    assert labels["sources"] == digest(edits.PANEL)
    assert edges["frozen"] == digest(prior.FROZEN)
    assert edges["inputs"] == digest(lexicon_edges.INPUT)
    assert edges["generator"] == digest(ROOT / "lab/lexicon_edges.py")
    for i in EXACT:
        name = PROFILES[i][0]
        assert labels["families"][name]["sha256"] == digest(DIR / f"truth-{i}.bin")
        assert edges["references"][name]["sha256"] == digest(
            lexicon_edges.OUT / f"truth-{i}.bin"
        )
        assert parent["parameters"][name] == weights(i)
    inputs = {g: {p.name: digest(p) for p in paths(g)} for g in (*VALIDATE, "edits")}
    for g in VALIDATE:
        if g != "edges":
            assert (
                inputs[g]
                == (parent if g in parent["inputs"] else controls)["inputs"][g]
            )
    files = (
        "grid.rs",
        "grid_bench.rs",
        "grid_build.py",
        "grid_inputs.py",
        "grid_benchmark.py",
        "grid_audit.py",
        "grid_report.py",
        "family_timing.py",
        "energy.py",
    )
    return {
        "reference": BASE,
        "previous": digest(prior.FROZEN),
        "policy": digest(policy.FROZEN),
        "sources": {name: digest(ROOT / "lab" / name) for name in files},
        "parameters": parent["parameters"],
        "input_manifest": edits.verified(),
        "labels": labels,
        "edges": digest(lexicon_edges.LABELS),
        "inputs": inputs,
        "executable": digest(EXE),
        "operations": list(OPS),
        "timed": list(TIMED),
    }


def check_frozen():
    data = json.loads(FROZEN.read_bytes())
    assert data == snapshot()
    return data


def run(stage, check, resume):
    if stage == "freeze":
        export(FROZEN, snapshot(), check)
        return
    frozen = check_frozen()

    def table(i):
        return frozen["parameters"][PROFILES[i][0]]

    if stage == "measure":
        record(EXE, JOBS, resume, weights, runfile, paths, timed)
    else:
        for g in VALIDATE if stage == "validation" else ("edits",):
            new = g == "edits"
            methods = (*OPS, "regular") if new else OPS
            route = (lambda i: "exact:" + model(i)) if new else light
            capture(EXE, g, paths(g), methods, table, DIR, EXACT, route)
            _, _, _, heads, tails, _ = layout(g)
            if heads:
                for tag, items, exe, ops in (
                    ("heads", heads, prior.EXE, ("separated",)),
                    ("tails", tails, EXE, ("grid_four", "next_balanced")),
                ):
                    file = packed(g, tag)
                    edits.save(file, list(items), False)
                    capture(exe, tag + "-" + g, [file], ops, table, DIR, EXACT, light)
    assert frozen == check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stages", nargs="+", choices=("freeze", "validation", "score", "measure")
    )
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    for stage in args.stages:
        run(stage, args.check, args.resume)
