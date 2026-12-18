"""Reprice literal partitions, validate every table entry and compare paired results."""

import argparse
import functools
import json

import family_timing
import guard_references
import kana_references
import kana_report
import lexicon_benchmark as suite
import lexicon_fit as fit
import lexicon_references
import lexicon_trie
import numpy as np
import phrase_references
import policy_references
import policy_report
import practical_report as paired
from boundary_report import export
from energy import digest
from guard_report import scores
from language_report import independent_counts, read_predictions
from lexicon_benchmark import (
    CONTROLS,
    DIR,
    EXACT,
    GROUPS,
    JOBS,
    OPS,
    SOURCE,
    VALIDATE,
    previous,
)
from lexicon_references import select
from profiles import PROFILES, ROOT

PRIOR = DIR / "validation.json"
SCORES = DIR / "scores.json"
REPORT = ROOT / "docs/lexicon.json"
equal = np.testing.assert_array_equal


@functools.cache
def parent():
    return json.loads(previous.FROZEN.read_bytes())["parameters"]


def unpack(data):
    """Recover a dictionary of literal keys. Every occupied slot must be reachable."""
    size = int.from_bytes(data[:4], "little")
    assert size >= 32768 and (size & (size - 1)) == 0
    starts = np.frombuffer(data, "<u4", len(fit.ALPHABET), 4)
    assert int(starts.max()) < size
    first = 4 + starts.nbytes
    main = np.frombuffer(data, "<u8", size, first)
    parts = data[first + main.nbytes :]
    assert len(parts) % 16 == 0
    referenced = np.zeros(len(parts) // 16, np.int32)
    values = {}
    chars = fit.ALPHABET
    for pos in np.flatnonzero(main):
        word = int(main[pos])
        row = word % 65536
        assert 1 <= row <= len(chars)
        col = (int(pos) - int(starts[row - 1])) % size
        assert 1 <= col <= len(chars)
        pair = chars[col - 1] + chars[row - 1]
        saving = (word >> 16) & 15
        if saving:
            values[pair] = saving
        start = (word >> 32) & 65535
        n = (word >> 20) & 4095
        assert saving or n
        assert start + n <= len(referenced)
        tag = 0
        last = 2
        for j in range(start, start + n):
            referenced[j] += 1
            raw = int.from_bytes(parts[16 * j : 16 * (j + 1)], "little")
            gain = raw >> 123
            width = ((raw >> 120) & 7) + 3
            assert gain and width >= last
            last = width
            key = raw % (1 << 120)
            tag |= 1 << (key % 16)
            text = pair
            for _ in range(width - 2):
                key, c = divmod(key, 32768)
                assert 1 <= c <= len(chars)
                text = chars[c - 1] + text
            assert not key and text not in values
            values[text] = gain
        assert tag == word >> 48
    assert (referenced == 1).all()
    return values


@functools.cache
def model(i):
    data, trained, extended = fit.savings(i)
    assert (DIR / "codes.bin").read_bytes() == fit.ALPHABET.encode("utf-16le")
    assert data == fit.path(i, "cost").read_bytes()
    for name, candidates in (("trained", trained), ("extended", extended)):
        baseline = unpack(fit.path(i, name).read_bytes())
        assert baseline == fit.essential(candidates)
        trie = "training-trie" if name == "trained" else "proposal-trie"
        assert lexicon_trie.unpack(fit.path(i, trie).read_bytes()) == baseline
    return data[0], dict(zip(fit.ALPHABET, data[1:], strict=True)), trained, extended


def audit(g, i, p, sha):
    """Use the unpruned proposals, not the sparse index used by the Rust worker."""
    texts, routed, fragments = suite.layout(g)
    anchor, isolated, trained, extended = model(i)
    methods = ("trained4", "trained10", "index2", "index4", "index10")
    table = np.tile(p["selective"], (len(methods) + 1, 1))
    mixed = np.tile(p["selective"], (3, 1))
    fast = p["next_fast"].copy()
    costs = fast_costs = []
    if fragments:
        path = suite.partfile(g)
        assert json.loads(path.read_bytes()) == list(fragments)
        costs, fast_costs = read_predictions(
            DIR / f"parts-{g}-{i}.bin",
            suite.FRAGMENT_OPS,
            sha,
            {path.name: digest(path)},
            len(fragments),
        ).tolist()

    @functools.lru_cache(maxsize=4096)
    def literal(t):
        return tuple(
            kana_report.literal(t, isolated, terms, width)
            for terms, width in (
                (trained, 4),
                (trained, 10),
                (extended, 2),
                (extended, 4),
                (extended, 10),
            )
        )

    for j, (parts, joined) in routed.items():
        limit = len(texts[j].encode())
        a = b = c = anchor
        for t, gap in joined:
            if gap:
                price = costs[fragments[t]]
                a += price
                b += price
                c += fast_costs[fragments[t]]
            else:
                value = literal(t)
                a += value[1]
                b += value[4]
                c += value[4]
        if limit <= 512:
            fast[j] = max(1, min(limit, c))
        mixed[0, j] = max(1, min(limit, a))
        mixed[1, j] = max(1, min(limit, b))
        if not parts:
            continue
        mixed[2, j] = mixed[1, j]
        delta = anchor
        amounts = [0] * len(methods)
        for t, gap in parts:
            if gap:
                price = costs[fragments[t]]
                delta -= min(anchor, price)
                block = [price] * len(amounts)
            else:
                block = literal(t)
            amounts = [a + b for a, b in zip(amounts, block, strict=True)]
        table[:, j] = [max(1, min(limit, x + delta)) for x in amounts] + [
            max(1, min(limit, amounts[-1]))
        ]
    for name, expected in zip((*methods, "unanchored"), table, strict=True):
        equal(p[name], expected)
    for name, expected in zip(("local10", "mixed10", "joined10"), mixed, strict=True):
        equal(p[name], expected)

    def divide(plan, prices):
        value = anchor * (1 - len(plan))
        for s, joined in plan:
            if joined:
                price = anchor + sum(
                    prices[fragments[t]] if gap else literal(t)[4] for t, gap in joined
                )
                value += max(1, min(len(s.encode()), price))
            else:
                value += prices[fragments[s]]
        return value

    split = mixed[1].copy()
    for j, plan in suite.cuts(g).items():
        limit = len(texts[j].encode())
        split[j] = max(1, min(limit, divide(plan, costs)))
        if limit <= 512:
            fast[j] = max(1, min(limit, divide(plan, fast_costs)))
    equal(p["separated"], split)
    equal(p["short_fast"], fast)


@functools.cache
def details(g):
    texts, routed, _ = suite.layout(g)
    if g in GROUPS:
        raw = json.loads((DIR / "inputs.json").read_bytes())
        assert texts == [s for s, v in zip(raw, select(g), strict=True) if v]
    return np.array([len(s.encode()) for s in texts]), np.asarray(
        list(routed), dtype=np.int64
    )


def truth(g, i, files):
    for module in (
        lexicon_references,
        kana_references,
        phrase_references,
        guard_references,
        policy_references,
    ):
        if g in module.GROUPS:
            return np.fromfile(module.DIR / f"truth-{i}.bin", "<u4").astype(np.int64)[
                module.select(g)
            ]
    return policy_report.prior(g, i, files)[0]


def reference(g, i, sha, files):
    old = parent()[PROFILES[i][0]]
    y = truth(g, i, files)
    if g in GROUPS:
        file = DIR / f"control-{g}-{i}.bin"
        ops = suite.CROSS
    else:
        file = previous.DIR / f"{g}-{i}.bin"
        ops = previous.OPS
    prior = read_predictions(file, ops, old, files, len(y))
    v = read_predictions(DIR / f"{g}-{i}.bin", OPS, sha, files, len(y)).astype(np.int64)
    p = dict(zip(OPS, v, strict=True))
    for name in CONTROLS:
        equal(p[name], prior[ops.index(name)])
    p["kana"] = prior[ops.index("kana")].astype(np.int64)
    size, ids = details(g)
    assert (v <= size).all()
    bypass = np.ones(len(size), bool)
    bypass[ids] = False
    for k in suite.MODES:
        if k not in ("separated", "shortcut", "short_selective", "short_fast"):
            equal(p[k][bypass], p["selective"][bypass])
    bypass[list(suite.cuts(g))] = False
    equal(p["separated"][bypass], p["selective"][bypass])
    equal(p["separated"], p["shortcut"])
    equal(p["short_selective"], np.where(size <= 512, p["separated"], p["selective"]))
    fallback = bypass | (size > 512)
    equal(p["short_fast"][fallback], p["next_fast"][fallback])
    equal(p["index10"], p["linear10"])
    equal(p["index10"], p["triples10"])
    equal(p["rapid10"], p["mixed10"])
    equal(p["walk"], p["mixed10"])
    equal(p["walk_local"], p["local10"])
    equal(p["brief10"], np.where(size <= 512, p["index10"], p["selective"]))
    return y, p


def receipt(groups):
    files = {}
    for g in groups:
        parts = suite.layout(g)[2]
        if parts:
            files[f"parts-{g}.json"] = digest(suite.partfile(g))
        for i in EXACT:
            for key in (g, "parts-" + g) if parts else (g,):
                for suffix in ("bin", "json"):
                    name = f"{key}-{i}.{suffix}"
                    files[name] = digest(DIR / name)
    return files


def verify(new, check):
    frozen = suite.check_frozen()
    groups = GROUPS if new else VALIDATE
    for g in groups:
        for i in EXACT:
            name = PROFILES[i][0]
            _, p = reference(g, i, frozen["parameters"][name], frozen["inputs"][g])
            audit(g, i, p, parent()[name])
        print("Verified every literal partition result on", g, flush=True)
    export(
        DIR / ("audit-score.json" if new else "audit-validation.json"),
        {"frozen": digest(suite.FROZEN), "files": receipt(groups)},
        check,
    )


def differences(g, y, z):
    groups = [
        j
        for _, name, j in json.loads((SOURCE / "groups.json").read_bytes())
        if name == g
    ]
    _, index = np.unique(groups, return_inverse=True)
    methods = (
        "next_fast",
        "next_balanced",
        "selective",
        "expanded",
        "kana",
        "trained4",
        "trained10",
        "index2",
        "index4",
        "unanchored",
        "index10",
        "brief10",
        "joined10",
        "mixed10",
        "local10",
        "separated",
        "short_selective",
        "short_fast",
    )
    draws = paired.bootstrap(
        y, [z[k] for k in methods], [(np.ones(len(groups), bool), index)]
    )
    res = dict(zip(methods, draws, strict=True))
    out = {}
    for a, k in (
        [("index10", k) for k in methods if k != "index10"]
        + [
            ("mixed10", k)
            for k in (
                "index10",
                "local10",
                "joined10",
                "selective",
                "kana",
                "next_balanced",
            )
        ]
        + [
            ("short_fast", "next_fast"),
            ("short_selective", "selective"),
            ("separated", "selective"),
            ("separated", "mixed10"),
        ]
    ):
        diff = abs(z[a] - y) - abs(z[k] - y)
        error = diff.sum(1) / y.sum(1)
        out[a + "_minus_" + k] = {
            "point_pp": round(float(100 * error.mean()), 5),
            "ci95_pp": paired.interval(res[a] - res[k]),
            "families_improved": int((error < 0).sum()),
            "closer": int((diff < 0).sum()),
            "further": int((diff > 0).sum()),
        }
    return {
        "seed": paired.SEED,
        "repeats": paired.REPEATS,
        "clusters": int(index.max() + 1),
        "differences": out,
    }


def summarize(g, tables):
    files = {p.name: digest(p) for p in suite.paths(g)}
    data = [reference(g, i, tables[i], files) for i in EXACT]
    y = np.stack([t for t, _ in data])
    z = {k: np.stack([v[k] for _, v in data]) for k in (*OPS, "kana")}
    size, ids = details(g)
    out = {
        "texts": len(size),
        "routed": sum(bool(parts) for parts, _ in suite.layout(g)[1].values()),
        "routed_mixed": len(ids),
        "split": len(suite.cuts(g)),
        "methods": {
            k: scores(y, p) | {"exact": int((p == y).sum())} for k, p in z.items()
        },
        "by_family": {
            PROFILES[i][0]: {
                k: round(100 * float(abs(v - t).sum() / t.sum()), 5)
                for k, v in p.items()
            }
            for i, (t, p) in zip(EXACT, data, strict=True)
        },
    }
    if g in GROUPS:
        out["paired"] = differences(g, y, z)
    print(g, {k: round(v["wape"], 3) for k, v in out["methods"].items()}, flush=True)
    return out, y


def check_audit(new):
    file = DIR / ("audit-score.json" if new else "audit-validation.json")
    data = json.loads(file.read_bytes())
    assert data == {
        "frozen": digest(suite.FROZEN),
        "files": receipt(GROUPS if new else VALIDATE),
    }
    return digest(file)


def report(stage):
    data = suite.check_frozen()
    tables = {i: data["parameters"][PROFILES[i][0]] for i in EXACT}
    data["validation_audit"] = check_audit(False)
    data["validation"] = {g: summarize(g, tables)[0] for g in VALIDATE}
    if stage != "validation":
        assert data == json.loads(PRIOR.read_bytes())
        data["score_audit"] = check_audit(True)
        labels = np.loadtxt(SOURCE / "labels.tsv", dtype=np.int64)
        independent, data["independent_counts"] = independent_counts(
            labels, SOURCE, DIR
        )
        equal(independent, labels)
        assert (np.array([select(g) for g in GROUPS]).sum(0) == 1).all()
        data["excluded"] = json.loads((SOURCE / "excluded.json").read_bytes())
        for g in GROUPS:
            data[g], target = summarize(g, tables)
            equal(target, independent[select(g)][:, EXACT].T)
    if stage == "report":
        assert data == json.loads(SCORES.read_bytes())
        data.update(family_timing.measure(suite, JOBS, tables, reference))
        assert data["executable"] == data["timing_protocol"]["executable"]
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "stage",
        choices=("audit-validation", "audit-score", "validation", "scores", "report"),
    )
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    if args.stage.startswith("audit"):
        verify(args.stage == "audit-score", args.check)
    else:
        target = {"validation": PRIOR, "scores": SCORES, "report": REPORT}
        export(target[args.stage], report(args.stage), args.check)
