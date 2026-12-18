"""Test the short-text finding on complete inputs absent even as substrings."""

import argparse
import json

import machine_fit
import numpy as np
import phrase_benchmark as suite
from boundary_report import export
from energy import digest
from language_report import read_predictions
from phrase_references import DIR, GROUPS, select
from profiles import PROFILES, ROOT
from v2_data import normalize

REPORT = ROOT / "docs/phrase-overlap.json"
SCORES = DIR / "scores.json"
COMPARE = ("selective", "adaptive", "phrase4", "folded", "brief512")


def matching(records, candidates):
    """Mark whole normalized inputs that occur inside one normalized record."""
    end = None
    trie = {}
    for idx, s in enumerate(candidates):
        assert s
        node = trie
        for c in s:
            node = node.setdefault(c, {})
        assert end not in node
        node[end] = idx
    result = set()
    for raw in records:
        s = normalize(raw)
        for i, c in enumerate(s):
            node = trie.get(c)
            if node is None:
                continue
            while True:
                if end in node:
                    result.add(node[end])
                i += 1
                if i == len(s) or (node := node.get(s[i])) is None:
                    break
    return result


def stats(y, rows, use):
    t = y[:, use]
    metrics = {}
    assert t.size and (t > 0).all()
    for k, z in rows.items():
        error = z[:, use] - t
        w = 100 * np.abs(error).sum(1) / t.sum(1)
        bad = abs(error) > 1
        metrics[k] = {
            "wape": round(float(w.mean()), 5),
            "worst_family": round(float(w.max()), 5),
            "families_under_5": int((w <= 5).sum()),
            "exact": int((error == 0).sum()),
            "over_one": int(bad.sum()),
            "estimates": t.size,
        }
    return {"texts": int(use.sum()), "methods": metrics}


def result():
    frozen = suite.check_frozen()
    scores = json.loads(SCORES.read_bytes())
    assert all(scores[k] == value for k, value in frozen.items())
    (training, _, _), _ = machine_fit.data()
    assert len(training) == 894014
    panels = {g: json.loads((DIR / (g + ".json")).read_bytes()) for g in GROUPS}
    queries = [normalize(s) for arr in panels.values() for s in arr]
    assert len(queries) == len(set(queries))
    lookup = set(queries)
    assert not any(normalize(t.decode()) in lookup for t in training)
    found = matching((t.decode() for t in training), queries)
    report = {
        "scores": digest(SCORES),
        "training": len(training),
        "normalized_duplicates": 0,
        "substring_matches": len(found),
    }
    start = 0
    for g, texts in panels.items():
        take = select(g)
        y = np.asarray(
            [np.fromfile(DIR / f"truth-{i}.bin", "<u4")[take] for i in suite.EXACT],
            dtype=np.int64,
        )
        f = DIR / (g + ".json")
        files = {f.name: digest(f)}
        columns = []
        for i in suite.EXACT:
            sha = frozen["parameters"][PROFILES[i][0]]
            columns.append(
                read_predictions(
                    DIR / f"{g}-{i}.bin", suite.OPS, sha, files, len(texts)
                )
            )
        p = {
            k: np.asarray([v[suite.OPS.index(k)] for v in columns], dtype=np.int64)
            for k in COMPARE
        }
        keep = np.array([start + j not in found for j in range(len(texts))])
        longer = np.array([len(s) > 4 for s in texts])
        full = stats(y, p, np.ones_like(keep))
        for k in COMPARE:
            assert full["methods"][k]["wape"] == scores[g]["methods"][k]["wape"]
        report[g] = {
            "all": full,
            "absent": stats(y, p, keep),
            "absent_longer_than_four": stats(y, p, keep & longer),
        }
        print(g, len(texts), int((~keep).sum()), int((keep & longer).sum()))
        start += len(texts)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    export(REPORT, result(), cli.parse_args().check)
