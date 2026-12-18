"""Lock the new dictionary comparisons before opening the short text panels."""

import argparse
import functools
import json

import guard_benchmark as previous
import phrase_fit as fit
from boundary_count import EXACT
from boundary_report import export
from energy import digest, put
from language_benchmark import capture, check_inputs
from phrase_fit import DIR, EXE
from phrase_references import GROUPS, SOURCE, pinned
from profiles import BASE, PROFILES, ROOT
from world_benchmark import REPRESENTATIVE, light, record

FROZEN = DIR / "frozen.json"
NATIVE = fit.NATIVE
LEARNED = ("words", "coefficients", "ending", "folded")
VALIDATE = (*previous.VALIDATE, *previous.GROUPS)
CONTROLS = (
    "bytes4",
    "chars4",
    "next_fast",
    "selective",
    "next_balanced",
    "adaptive",
    "split",
    "dense",
)
VARIANTS = (
    "phrase2",
    "phrase3",
    "phrase4",
    "uncut",
    "phrase128",
    "phrase512",
    "folded",
    "ending",
    "ending128",
    "ending512",
    "brief128",
    "brief512",
)
OPS = (*CONTROLS, *VARIANTS)
AUDIT = (*previous.GROUPS, *GROUPS)
JOBS = tuple((g, i) for g in ("everyday", "reading", *AUDIT) for i in REPRESENTATIVE)


def paths(g):
    return [DIR / (g + ".json")] if g in GROUPS else previous.paths(g)


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def timed(g):
    assert g in (*VALIDATE, *GROUPS)
    return (*OPS, "regular")


def weights(i):
    return {
        **previous.prior.weights(i),
        **{k: digest(fit.path(i, k)) for k in LEARNED},
    }


def snapshots():
    prev = previous.check_frozen()
    check_inputs(SOURCE, pinned())
    params = json.loads(fit.PARAMETERS.read_bytes())
    assert params == fit.manifest()
    tables = {}
    for i in EXACT:
        family = PROFILES[i][0]
        table = weights(i)
        assert all(table[k] == v for k, v in prev["parameters"][family].items())
        for k in LEARNED:
            assert table[k] == params["parameters"][family]["digests"][k]
        tables[family] = table
    sources = (
        "phrase.rs",
        "packed_phrase.rs",
        "phrase_pack.py",
        "phrase_bench.rs",
        "phrase_fit.py",
        "phrase_inputs.py",
        "phrase_references.py",
        "phrase_benchmark.py",
        "phrase_report.py",
        "guard_report.py",
        "family_timing.py",
        "energy.py",
    )
    return {
        "reference": BASE,
        "prior": digest(previous.FROZEN),
        "fit": digest(fit.PARAMETERS),
        "sources": {k: digest(ROOT / "lab" / k) for k in sources},
        "input_manifest": pinned(),
        "inputs": {
            g: {p.name: digest(p) for p in paths(g)} for g in (*VALIDATE, *GROUPS)
        },
        "independent": digest(DIR / "counts.json"),
        "parameters": tables,
        "executable": digest(EXE),
        "operations": list(OPS),
    }


def check_frozen():
    snap = json.loads(FROZEN.read_bytes())
    assert snap == snapshots()
    return snap


def first_probe(s):
    raw = s.encode()
    n = len(raw)
    if not 6 <= n <= 4096:
        return False
    for i in (0, n // 2, n - 1):
        j = i
        while raw[j] & 192 == 128:
            j -= 1
        if 0xE4 <= raw[j] <= 0xE9 and "\u4e00" <= raw[j : j + 3].decode() < "\ua000":
            return True
    return False


def eligible(s):
    h = sum("\u4e00" <= c < "\ua000" for c in s)
    return h >= 2 and 4 * h >= len(s.encode())


def short_candidate(s):
    """Independent routing predicate for the versions with no intermediate fallback."""
    if not first_probe(s) or fit.KANA.search(s):
        return False
    return eligible(s) or (
        fit.RUN.search(s) is not None and sum(map(len, fit.HAN.findall(s))) >= 2
    )


def segments(s):
    """Yield (text, use the original byte fallback) for disjoint pieces."""
    before = 0
    for match in fit.RUN.finditer(s):
        if before < match.start():
            part = s[before : match.start()]
            yield part, not eligible(part)
        yield match.group(), True
        before = match.end()
    if before < len(s):
        part = s[before:]
        yield part, not eligible(part)


@functools.cache
def layout(g):
    assert g in AUDIT
    texts = [s for file in paths(g) for s in json.loads(file.read_bytes())]
    plain = set()
    splits = {}
    pieces = {}
    for j, s in enumerate(texts):
        if not first_probe(s) or fit.KANA.search(s):
            continue
        if eligible(s):
            plain.add(j)
        if fit.RUN.search(s) and sum(map(len, fit.HAN.findall(s))) >= 2:
            parts = list(segments(s))
            assert "".join(t for t, _ in parts) == s
            splits[j] = parts
            for text, byte in parts:
                if byte:
                    pieces.setdefault(text, len(pieces))
    return texts, plain, splits, pieces


def partfile(g):
    return DIR / f"parts-{g}.json"


def run(stage, check, resume):
    if stage == "freeze":
        export(FROZEN, snapshots(), check)
        return
    snap = check_frozen()
    if stage == "measure":
        record(EXE, JOBS, resume, weights, runfile, paths, timed)
    else:

        def parameters(i):
            return snap["parameters"][PROFILES[i][0]]

        for g in VALIDATE if stage == "validation" else GROUPS:
            capture(EXE, g, paths(g), OPS, parameters, DIR, EXACT, light)
            if g in AUDIT and (pieces := layout(g)[3]):
                put(partfile(g), json.dumps(list(pieces), ensure_ascii=False).encode())
                capture(
                    previous.prior.EXE,
                    "parts-" + g,
                    [partfile(g)],
                    ("dense",),
                    previous.prior.weights,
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
