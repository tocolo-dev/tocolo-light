"""Control for script, sample limit, phrase width and how the dictionary was built."""

import argparse
import functools
import json

import kana_fit as fit
import phrase_benchmark as previous
from boundary_count import EXACT
from boundary_report import export
from energy import digest, put
from kana_fit import EXE
from kana_references import DIR, GROUPS, SOURCE, pinned
from language_benchmark import capture, check_inputs
from profiles import BASE, PROFILES, ROOT
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = fit.NATIVE
FROZEN = DIR / "frozen.json"
VALIDATE = (*previous.VALIDATE, *previous.GROUPS)
CONTROLS = (
    "bytes4",
    "chars4",
    "next_fast",
    "next_balanced",
    "selective",
    "folded",
    "brief512",
)
MODES = (
    "isolated",
    "pairs",
    "observed",
    "small",
    "pure",
    "expanded",
    "compact",
    "kana",
)
OPS = (*CONTROLS, *MODES)
JOBS = tuple(
    (g, i) for g in ("everyday", "commands_ja", *GROUPS) for i in REPRESENTATIVE
)


def paths(g):
    return [DIR / f"{g}.json"] if g in GROUPS else previous.paths(g)


def timed(g):
    assert g in (*GROUPS, *VALIDATE)
    return (*OPS, "regular")


def runfile(g, i, j):
    return DIR / f"meter-{g}-{i}-{j}.json"


def weights(i):
    return {
        **previous.weights(i),
        **{"kana-" + k: digest(fit.path(i, k)) for k in fit.TABLES},
    }


def snapshot():
    prior = previous.check_frozen()
    check_inputs(SOURCE, pinned())
    params = json.loads(fit.PARAMETERS.read_bytes())
    assert params == fit.manifest()
    config = {}
    for i in EXACT:
        name = PROFILES[i][0]
        v = weights(i)
        assert all(v[k] == h for k, h in prior["parameters"][name].items())
        assert all(
            v["kana-" + k] == params["parameters"][name]["hashes"][k]
            for k in fit.TABLES
        )
        config[name] = v
    files = (
        "kana.rs",
        "kana_bench.rs",
        "kana_fit.py",
        "kana_inputs.py",
        "kana_references.py",
        "kana_benchmark.py",
        "kana_report.py",
        "family_timing.py",
        "energy.py",
    )
    return {
        "reference": BASE,
        "parameters": config,
        "previous": digest(previous.FROZEN),
        "fit": digest(fit.PARAMETERS),
        "sources": {k: digest(ROOT / "lab" / k) for k in files},
        "input_manifest": pinned(),
        "inputs": {
            g: {f.name: digest(f) for f in paths(g)} for g in (*VALIDATE, *GROUPS)
        },
        "independent": digest(DIR / "counts.json"),
        "executable": digest(EXE),
        "operations": list(OPS),
    }


def check_frozen():
    data = json.loads(FROZEN.read_bytes())
    assert data == snapshot()
    return data


def starts(s):
    b = s.encode()
    if not 6 <= len(b) <= 4096:
        return False
    for j in (0, len(b) // 2, len(b) - 1):
        while b[j] & 192 == 128:
            j -= 1
        if 224 <= b[j] < 240 and b[j : j + 3].decode() in fit.SCRIPTS:
            return True
    return False


def pieces(s):
    """Return (text, ordinary score) for disjoint spans of a candidate."""
    if not starts(s) or previous.fit.RUN.search(s):
        return []
    if sum(c in fit.SCRIPTS for c in s) < 2:
        return []
    parts = []
    covered = 0
    head = 0
    for hit in fit.SYMBOLS.finditer(s):
        if hit.start() != head:
            parts.append((s[head : hit.start()], True))
        parts.append((hit.group(), False))
        covered += len(hit.group().encode())
        head = hit.end()
    if 4 * covered < 3 * len(s.encode()):
        return []
    if head < len(s):
        parts.append((s[head:], True))
    assert "".join(t for t, _ in parts) == s
    return parts


@functools.cache
def layout(g):
    texts = [s for f in paths(g) for s in json.loads(f.read_bytes())]
    routed = {}
    fragments = {}
    for j, s in enumerate(texts):
        if not s.isascii() and len(s) <= 4096 and (parts := pieces(s)):
            routed[j] = parts
            for part, byte in parts:
                if byte:
                    fragments.setdefault(part, len(fragments))
    return texts, routed, fragments


def partfile(g):
    return DIR / f"parts-{g}.json"


def run(stage, check, resume):
    if stage == "freeze":
        export(FROZEN, snapshot(), check)
        return
    saved = check_frozen()

    def key(i):
        return saved["parameters"][PROFILES[i][0]]

    if stage == "measure":
        record(EXE, JOBS, resume, weights, runfile, paths, timed)
    else:
        for g in VALIDATE if stage == "validation" else GROUPS:
            capture(EXE, g, paths(g), OPS, key, DIR, EXACT, light)
            if g in GROUPS:
                capture(
                    previous.EXE,
                    "old-" + g,
                    paths(g),
                    CONTROLS,
                    previous.weights,
                    DIR,
                    EXACT,
                    light,
                )
            if fragments := layout(g)[2]:
                file = partfile(g)
                put(file, json.dumps(list(fragments), ensure_ascii=False).encode())
                capture(
                    previous.EXE,
                    "parts-" + g,
                    [file],
                    ("selective",),
                    previous.weights,
                    DIR,
                    EXACT,
                    light,
                )
    check_frozen()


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
