"""Test single-byte edits at the two routing limits and added formatting runs."""

import argparse
import json
import random
from statistics import mean

from boundary_count import EXACT
from boundary_report import export
from energy import digest, put, worker
from language_benchmark import pack
from lexicon_references import DIR, SOURCE, pinned
from panel_references import model, reference
from profiles import PROFILES, ROOT

REPORT = ROOT / "docs/lexicon-edges.json"
OUT = DIR / "edges"
INPUT = OUT / "inputs.json"
LABELS = OUT / "labels.json"
FROZEN = DIR / "frozen.json"
SEED = 294158
LANGUAGES = ("ja", "zh", "ko")
LENGTHS = (3, 4, 9, 31, 64)
MARKS = {
    "dash": "-",
    "space": " ",
    "newline": "\n",
    "digit": "7",
    "punctuation": "。",
    "emoji": "💠",
    "alternating": "-=",
    "script": None,
}
SYMBOLS = {"ja": "あ", "zh": "一", "ko": "가"}
CAPS = (512, 4096)
BLOCKS = 48
EXAMPLES = 12
METHODS = (
    "bytes4",
    "chars4",
    "next_fast",
    "next_balanced",
    "selective",
    "walk",
    "separated",
    "short_fast",
    "short_selective",
)


def prefix(text, n):
    """Cut at a scalar boundary, then fill any remaining bytes exactly."""
    raw = text.encode()
    assert n > 0 and len(raw) >= n
    start = raw[:n].decode(errors="ignore")
    extra = n - len(start.encode())
    assert 0 <= extra <= 3
    return start + "?|!"[:extra]


def cases(lang, items):
    """A sweep of separator types and lists of requests cut to specified lengths."""
    rng = random.Random(f"{SEED}-{lang}")
    rows = sorted(items)
    rng.shuffle(rows)
    assert len(rows) > 2 * len(MARKS) * len(LENGTHS) * EXAMPLES
    for name, unit in MARKS.items():
        for length in LENGTHS:
            run = ((unit or SYMBOLS[lang]) * length)[:length]
            for j in range(EXAMPLES):
                a, b = rows.pop(), rows.pop()
                if j % 4 == 0:
                    s = run + a + " " + b
                elif j % 4 == 1:
                    s = a + run + b
                elif j % 4 == 2:
                    s = a + " " + b + run
                else:
                    s = a + run + b + run
                yield s, (lang, name, length, j)
    # Draw with replacement within each list. The four edits in a
    # block are prefixes of one another and deliberately correlated.
    for n in CAPS:
        for j in range(BLOCKS):
            parts = []
            size = 0
            while size < n:
                t = rng.choice(rows)
                parts.append(t)
                size += len(t.encode()) + 1
            base = prefix("\n".join(parts), n - 1)
            for offset in range(4):
                text = base + "abcd"[:offset]
                assert len(text.encode()) == n - 1 + offset
                yield text, (lang, "cap", n, j)


def build():
    frozen = json.loads(FROZEN.read_bytes())
    result = []
    for lang in LANGUAGES:
        name = "directives_" + lang
        path = DIR / (name + ".json")
        assert digest(path) == frozen["inputs"][name][path.name]
        result.extend(cases(lang, json.loads(path.read_bytes())))
    texts, tags = zip(*result, strict=True)
    assert len(set(texts)) == len(texts)
    return list(texts), tags


def labels(check):
    import tiktoken
    import tokenizers

    texts, _ = build()
    OUT.mkdir(exist_ok=True, parents=True)
    file = SOURCE / "methods.tsv"
    assert digest(file) == pinned()["methods.tsv"]
    rows = file.read_text().splitlines()
    encoded = json.dumps(texts, ensure_ascii=False).encode()
    if check:
        assert INPUT.read_bytes() == encoded
    else:
        put(INPUT, encoded)
    result = {
        "generator": digest(ROOT / "lab/lexicon_edges.py"),
        "frozen": digest(FROZEN),
        "texts": len(texts),
        "inputs": digest(INPUT),
        "tiktoken": tiktoken.__version__,
        "tokenizers": tokenizers.__version__,
        "references": {},
    }
    for i in EXACT:
        name, quality, route = rows[i].split("\t")
        assert (name, quality) == PROFILES[i][1:] and quality == "exact"
        engine, count = reference(i, route)
        data = pack(count(s) for s in texts)
        path = OUT / f"truth-{i}.bin"
        if check:
            assert path.read_bytes() == data
        else:
            put(path, data)
        result["references"][PROFILES[i][0]] = {
            "engine": engine,
            "sha256": digest(path),
        }
        print(PROFILES[i][0], len(texts), engine, flush=True)
        del count
    export(LABELS, result, check)


def edits(y, estimates):
    """Only the middle of each group of four crosses the specified limit."""
    import numpy as np

    def describe(value):
        mag = abs(value)
        return {
            "transitions": int(value.size),
            "mean_abs": round(float(mag.mean()), 4),
            "p95_abs": int(np.quantile(mag, 0.95, method="higher")),
            "max_abs": int(mag.max()),
            "over_one": int((mag > 1).sum()),
            "over_five": int((mag > 5).sum()),
            "over_twenty": int((mag > 20).sum()),
        }

    def delta(v):
        return np.diff(v.reshape(v.shape[0], -1, 4), axis=2)

    actual = delta(y)
    result = {"actual_change": describe(actual[:, :, 1]), "methods": {}}
    for key, v in estimates.items():
        change = delta(v)
        diff = change - actual
        result["methods"][key] = {
            "crossing": describe(diff[:, :, 1]),
            "neighbors": describe(diff[:, :, (0, 2)]),
            "decreases": int((change[:, :, 1] < 0).sum()),
            "false_decreases": int(
                ((change[:, :, 1] < 0) & (actual[:, :, 1] >= 0)).sum()
            ),
            "mean_before_pct": round(
                mean(100 * abs(v[:, 1::4] - y[:, 1::4]).sum(1) / y[:, 1::4].sum(1)), 5
            ),
            "mean_after_pct": round(
                mean(100 * abs(v[:, 2::4] - y[:, 2::4]).sum(1) / y[:, 2::4].sum(1)), 5
            ),
        }
    return result


def report():
    import lexicon_benchmark as suite
    import numpy as np
    from phrase_overlap import stats

    frozen = suite.check_frozen()
    texts, tags = build()
    labels = json.loads(LABELS.read_bytes())
    assert labels["generator"] == digest(ROOT / "lab/lexicon_edges.py")
    assert labels["frozen"] == digest(FROZEN)
    assert labels["inputs"] == digest(INPUT)
    assert json.loads(INPUT.read_bytes()) == texts
    assert len(texts) == labels["texts"]
    data = {k: [] for k in ("regular", *METHODS)}
    for i in EXACT:
        family = PROFILES[i][0]
        path = OUT / f"truth-{i}.bin"
        assert digest(path) == labels["references"][family]["sha256"]
        truth = np.fromfile(path, "<u4").astype(np.int64)
        with worker(str(suite.EXE), [INPUT], "exact:" + model(i)) as (_, count, cmd):
            assert count == len(texts) and cmd("verify", 0)
            for k, rows in data.items():
                rows.append(cmd(k, 0))
            np.testing.assert_array_equal(truth, data["regular"][-1])
            np.testing.assert_array_equal(cmd("shortcut", 0), data["separated"][-1])
            np.testing.assert_array_equal(cmd("mixed10", 0), data["walk"][-1])
        print(family, "matched", count, flush=True)
    y = np.asarray(data.pop("regular"), dtype=np.int64)
    z = {k: np.asarray(v, dtype=np.int64) for k, v in data.items()}
    result = {
        "labels": labels,
        "reference_counts": int(y.size),
        "reference_disagreements": 0,
        "methods": list(z),
        "seed": SEED,
        "caps": {},
        "separators": {},
    }
    lang = np.array([t[0] for t in tags])
    kind = np.array([t[1] for t in tags])
    n = np.array([t[2] for t in tags])
    sep = kind != "cap"
    cases = {"all": sep}
    cases.update({k: kind == k for k in MARKS})
    cases.update({k: sep & (lang == k) for k in LANGUAGES})
    cases.update({str(t): sep & (n == t) for t in LENGTHS})
    for k, use in cases.items():
        r = stats(y, z, use)
        a = abs(y[:, use] - z["separated"][:, use])
        b = abs(y[:, use] - z["walk"][:, use])
        r.update(closer=int((a < b).sum()), further=int((a > b).sum()))
        result["separators"][k] = r
    for cap in CAPS:
        result["caps"][str(cap)] = {}
        for group in ("all", *LANGUAGES):
            use = ~sep & (n == cap)
            if group != "all":
                use &= lang == group
            assert int(use.sum()) == 4 * BLOCKS * (
                len(LANGUAGES) if group == "all" else 1
            )
            result["caps"][str(cap)][group] = edits(
                y[:, use], {k: v[:, use] for k, v in z.items()}
            )
    assert suite.check_frozen() == frozen
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("labels", "report"))
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    if args.action == "labels":
        labels(args.check)
    else:
        export(REPORT, report(), args.check)
