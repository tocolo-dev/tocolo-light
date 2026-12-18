"""Freeze the sparse index and compare widths, price sources, and run boundaries."""

import argparse
import functools
import json

import kana_benchmark as previous
import lexicon_fit as fit
import lexicon_trie as trie
from boundary_count import EXACT
from boundary_report import export
from energy import digest, put
from language_benchmark import capture, check_inputs
from lexicon_fit import EXE
from lexicon_references import DIR, GROUPS, SOURCE, pinned
from profiles import BASE, PROFILES, ROOT
from world_benchmark import REPRESENTATIVE, light, record

NATIVE = fit.NATIVE
FROZEN = DIR / "frozen.json"
VALIDATE = (
    "everyday",
    "longform",
    "challenge",
    "field",
    "commands_zh",
    "commands_ja",
    "separators",
    "assistance",
    *previous.GROUPS,
)
CONTROLS = ("bytes4", "chars4", "next_fast", "next_balanced", "selective", "expanded")
CROSS = (*CONTROLS, "kana")
MODES = (
    "trained4",
    "trained10",
    "index2",
    "index4",
    "unanchored",
    "linear10",
    "index10",
    "triples10",
    "brief10",
    "joined10",
    "mixed10",
    "rapid10",
    "local10",
    "walk",
    "walk_local",
    "separated",
    "shortcut",
    "short_selective",
    "short_fast",
)
OPS = (*CONTROLS, *MODES)
FRAGMENT_OPS = ("selective", "next_fast")
RUN = previous.previous.fit.RUN
JOBS = tuple(
    (g, i)
    for g in ("everyday", "dialogs_ja", "separators", *GROUPS)
    for i in (*REPRESENTATIVE, 13, 18)
)
assert PROFILES[13][0] == "mistral-legacy" and PROFILES[18][0] == "minimax"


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
        **{"lexicon-" + k: digest(fit.path(i, k)) for k in (*fit.TABLES, *trie.FILES)},
    }


def snapshot():
    prior = previous.check_frozen()
    check_inputs(SOURCE, pinned())
    params = json.loads(fit.PARAMETERS.read_bytes())
    assert params == fit.manifest()
    compiled = trie.manifest()
    assert json.loads(trie.PARAMETERS.read_bytes()) == compiled
    config = {}
    for i in EXACT:
        name = PROFILES[i][0]
        v = weights(i)
        assert all(v[k] == h for k, h in prior["parameters"][name].items())
        assert all(
            v["lexicon-" + k] == params["parameters"][name]["hashes"][k]
            for k in fit.TABLES
        )
        assert all(
            v["lexicon-" + k] == compiled["parameters"][name][k]["sha256"]
            for k in trie.FILES
        )
        config[name] = v
    files = (
        "lexicon.rs",
        "lexicon_bench.rs",
        "lexicon_fit.py",
        "lexicon_trie.py",
        "lexicon_inputs.py",
        "lexicon_references.py",
        "lexicon_benchmark.py",
        "lexicon_report.py",
        "family_timing.py",
        "energy.py",
    )
    return {
        "reference": BASE,
        "parameters": config,
        "previous": digest(previous.FROZEN),
        "fit": digest(fit.PARAMETERS),
        "trie": digest(trie.PARAMETERS),
        "sources": {k: digest(ROOT / "lab" / k) for k in files},
        "input_manifest": pinned(),
        "inputs": {
            g: {p.name: digest(p) for p in paths(g)} for g in (*VALIDATE, *GROUPS)
        },
        "independent": digest(DIR / "counts.json"),
        "executable": digest(EXE),
        "operations": list(OPS),
    }


def check_frozen():
    data = json.loads(FROZEN.read_bytes())
    assert data == snapshot()
    return data


def eligible(s, wide):
    raw = s.encode()
    if not 6 <= len(raw) <= 4096:
        return False

    def probe(k):
        while raw[k] & 192 == 128:
            k -= 1
        return raw[k:].decode()[0] in fit.SCRIPT

    if (
        s[0] not in fit.SCRIPT
        and s[-1] not in fit.SCRIPT
        and not probe(len(raw) // 2)
        and (not wide or not (probe(len(raw) // 4) or probe(3 * len(raw) // 4)))
    ):
        return False
    return sum(c in fit.SCRIPT for c in s) >= 2


def pieces(s, wide=False):
    if not eligible(s, wide) or RUN.search(s):
        return []
    raw = s.encode()
    parts = []
    pos = 0
    missing = 0
    for hit in fit.SYMBOLS.finditer(s):
        if pos < hit.start():
            v = s[pos : hit.start()]
            parts.append((v, True))
            missing += len(v.encode())
        parts.append((hit.group(), False))
        pos = hit.end()
    if pos < len(s):
        parts.append((s[pos:], True))
        missing += len(s[pos:].encode())
    spaces = s.count(" ")
    if (2 if wide else 4) * missing > len(raw) - spaces or 2 * spaces > len(raw):
        return []
    assert "".join(s for s, _ in parts) == raw.decode()
    return parts


def join_spaces(parts):
    """Move one ordinary space from a priced span to the following gap."""
    result = []
    for text, gap in parts:
        if gap and result and not result[-1][1] and result[-1][0].endswith(" "):
            old, _ = result.pop()
            if len(old) > 1:
                result.append((old[:-1], False))
            text = " " + text
            if result and result[-1][1]:
                text = result.pop()[0] + text
        result.append((text, gap))
    return result


def split_plan(s):
    """Runs always go to Selective. Probe the remaining pieces as new strings."""
    if not eligible(s, True):
        return []
    pos = 0
    plan = []
    for hit in RUN.finditer(s):
        if pos < hit.start():
            t = s[pos : hit.start()]
            plan.append((t, join_spaces(pieces(t, True))))
        plan.append((hit.group(), []))
        pos = hit.end()
    if pos and pos < len(s):
        plan.append((s[pos:], join_spaces(pieces(s[pos:], True))))
    assert not plan or "".join(t for t, _ in plan) == s
    return plan


@functools.cache
def texts_for(g):
    return [s for file in paths(g) for s in json.loads(file.read_bytes())]


@functools.cache
def cuts(g):
    return {
        j: plan
        for j, s in enumerate(texts_for(g))
        if not s.isascii()
        and len(s) <= 4096
        and RUN.search(s)
        and (plan := split_plan(s))
    }


@functools.cache
def layout(g):
    texts = texts_for(g)
    routed = {}
    fragments = {}
    for j, s in enumerate(texts):
        if not s.isascii() and len(s) <= 4096 and (parts := pieces(s, True)):
            base = pieces(s)
            assert not base or base == parts
            joined = join_spaces(parts)
            assert "".join(t for t, _ in joined) == s
            routed[j] = (base, joined)
            for part, ordinary in base + joined:
                if ordinary:
                    fragments.setdefault(part, len(fragments))
    for j, plan in cuts(g).items():
        assert j not in routed
        for s, joined in plan:
            for part, ordinary in joined or [(s, True)]:
                if ordinary:
                    fragments.setdefault(part, len(fragments))
    return texts, routed, fragments


def partfile(g):
    return DIR / f"parts-{g}.json"


def run(stage, check, resume):
    if stage == "freeze":
        export(FROZEN, snapshot(), check)
        return
    snap = check_frozen()

    def key(i):
        return snap["parameters"][PROFILES[i][0]]

    if stage == "measure":
        record(EXE, JOBS, resume, weights, runfile, paths, timed)
    else:
        for g in VALIDATE if stage == "validation" else GROUPS:
            capture(EXE, g, paths(g), OPS, key, DIR, EXACT, light)
            if g in GROUPS:
                capture(
                    previous.EXE,
                    "control-" + g,
                    paths(g),
                    CROSS,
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
                    FRAGMENT_OPS,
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
