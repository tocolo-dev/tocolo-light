"""Validate the optional Han-character route and freeze a separate reading test."""

import argparse
import json

import confirm_benchmark
import document_benchmark
import han_fit
import machine_preview
from boundary_count import EXACT
from boundary_report import export
from energy import digest, put
from han_fit import DIR, EXE
from han_inputs import SUITE
from kimi_bridge import KIMI, pieces
from language_benchmark import capture, check_inputs, pack, verify
from machine_pins import FILES
from panel_references import reference
from peers import HASHES, TOOLS, check
from profiles import BASE, PROFILES, ROOT
from v2_benchmark import LAB
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = han_fit.NATIVE
SOURCE = LAB / SUITE
PINS = ROOT / "lab/han_inputs.json"
FROZEN = DIR / "frozen.json"
GROUP = "reading"
CHINESE = "chinese"
VALIDATE = ("field", "transfer", "challenge", "confirm", "documents")
JOBS = tuple((CHINESE, i) for i in EXACT) + tuple(
    (g, i) for g in ("field", "documents") for i in REPRESENTATIVE
)
METHODS = (
    "bytes4",
    "chars4",
    "next_fast",
    "next_balanced",
    "solo",
    "pair512",
    "pair1024",
    "han_fast",
    "han_balanced",
    "blend",
)
OPS = (*METHODS, "route_fast", "route_balanced")


def selected():
    return [
        not key.startswith("jsquad_")
        for _, key, _ in json.loads((SOURCE / "groups.json").read_bytes())
    ]


def pinned():
    return json.loads(PINS.read_bytes())


def references():
    verify(SOURCE, pinned(), DIR)
    # A few long contexts can cross Kimi's consecutive-run limit. Replay
    # those counts with the exact chunking used by its tokenizer.
    check(TOOLS / "tokenization_kimi.py", HASHES["tokenization_kimi.py"])
    texts = json.loads((DIR / "inputs.json").read_bytes())
    name = PROFILES[KIMI][0]
    engine, count = reference(
        KIMI, (SOURCE / "methods.tsv").read_text().splitlines()[KIMI].split("\t")[-1]
    )
    values = []
    cuts = 0
    for s in texts:
        parts = list(pieces(s))
        assert "".join(parts) == s
        values.append(sum(count(piece) for piece in parts))
        cuts += len(parts) - 1
    with (SOURCE / "labels.tsv").open() as f:
        gaps = [
            abs(n - int(row.split()[KIMI])) for n, row in zip(values, f, strict=True)
        ]
    file = DIR / f"truth-{KIMI}.bin"
    if not cuts:
        assert file.read_bytes() == pack(values)
    put(file, pack(values))
    rec = json.loads((DIR / "counts.json").read_bytes())
    assert rec["checks"][name]["engine"] == engine
    rec["checks"][name].update(
        sha256=digest(file),
        differences=sum(x > 0 for x in gaps),
        absolute_gap=sum(gaps),
        additional_cuts=cuts,
    )
    rec["kimi_definition"] = HASHES["tokenization_kimi.py"]
    put(DIR / "counts.json", json.dumps(rec).encode())
    assert not any(r["differences"] for r in rec["checks"].values()), rec["checks"]
    print(
        len(texts),
        "texts agree on all",
        len(EXACT),
        "families. Kimi cuts",
        cuts,
        flush=True,
    )
    subset = [s for s, keep in zip(texts, selected(), strict=True) if keep]
    put(DIR / "chinese.json", json.dumps(subset, ensure_ascii=False).encode())


def paths(group):
    if group == GROUP:
        return [DIR / "inputs.json"]
    if group == CHINESE:
        return [DIR / "chinese.json"]
    if group == "documents":
        return document_benchmark.paths(group)
    return confirm_benchmark.paths(group)


def timed(group):
    if group == CHINESE:
        return (*METHODS, "regular", "sampled")
    return (
        "next_fast",
        "next_balanced",
        "han_fast",
        "han_balanced",
        "blend",
        "regular",
    )


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def tables(i):
    return {**machine_preview.verify(i), **han_fit.verify(i)}


def snapshot():
    check_inputs(SOURCE, pinned())
    prior = document_benchmark.check_frozen()
    training = han_fit.manifest()
    assert training == json.loads(han_fit.PARAMETERS.read_bytes())
    scripts = (
        "han_benchmark.py",
        "han_report.py",
        "han_bench.rs",
        "han_inputs.py",
        "han_fit.py",
        "han.rs",
        "han_calibrate.rs",
    )
    return {
        "reference": BASE,
        "source": pinned(),
        "checks": digest(DIR / "counts.json"),
        "data": {
            group: {p.name: digest(p) for p in paths(group)}
            for group in (*VALIDATE, GROUP, CHINESE)
        },
        "files": {k: digest(ROOT / "lab" / k) for k in scripts},
        "training": training["training"],
        "calibration": digest(han_fit.PARAMETERS),
        "assembly": prior["files"],
        "controls": [prior["executable"], prior["previous"]],
        "executable": digest(EXE),
        "parameters": {PROFILES[i][0]: tables(i) for i in EXACT},
        "methods": list(OPS),
    }


def check_frozen():
    saved = json.loads(FROZEN.read_bytes())
    assert saved == snapshot()
    return saved


def run(task, resume, check):
    if task == "pins":
        export(PINS, {k: digest(SOURCE / k) for k in FILES}, check)
        return
    if task == "references":
        references()
        return
    if task == "freeze":
        if not check:
            han_fit.build()
        export(FROZEN, snapshot(), check)
        return
    check_frozen()
    if task == "measure":
        record(EXE, JOBS, resume, tables, runfile, paths, timed)
    else:
        for group in VALIDATE if task == "validation" else (GROUP,):
            capture(EXE, group, paths(group), OPS, tables, DIR, EXACT, light)
    check_frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks",
        nargs="+",
        choices=("pins", "references", "freeze", "validation", "score", "measure"),
    )
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    DIR.mkdir(exist_ok=True)
    for task in args.tasks:
        run(task, args.resume, args.check)
