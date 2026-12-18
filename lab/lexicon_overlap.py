"""Check unmatched full requests and sets with the same underlying command IDs."""

import argparse
import json

import lexicon_benchmark as suite
import machine_fit
import numpy as np
from boundary_report import export
from energy import digest
from lexicon_references import DIR, GROUPS, SOURCE, select
from lexicon_report import SCORES, check_audit, reference
from phrase_overlap import matching, stats
from profiles import PROFILES, ROOT
from v2_data import normalize

REPORT = ROOT / "docs/lexicon-overlap.json"
COMMANDS = tuple(g for g in GROUPS if g.startswith("directives_"))
COMPARE = (
    "bytes4",
    "chars4",
    "next_fast",
    "next_balanced",
    "selective",
    "expanded",
    "kana",
    "trained10",
    "index4",
    "index10",
    "brief10",
    "local10",
    "mixed10",
    "separated",
    "short_fast",
    "short_selective",
)


def shared_ids(groups, absent):
    available = {key: set() for key in COMMANDS}
    for (_, key, j), keep in zip(groups, absent, strict=True):
        if key in available and keep:
            assert j not in available[key]
            available[key].add(j)
    common = set.intersection(*available.values())
    return np.array([key in COMMANDS and j in common for _, key, j in groups])


def result():
    frozen = suite.check_frozen()
    scores = json.loads(SCORES.read_bytes())
    assert all(scores[k] == v for k, v in frozen.items())
    assert check_audit(True) == scores["score_audit"]
    (training, _, _), _ = machine_fit.data()
    assert len(training) == 894014
    texts = json.loads((DIR / "inputs.json").read_bytes())
    queries = list(map(normalize, texts))
    lookup = set(queries)
    assert len(texts) == len(lookup) and "" not in lookup
    assert not any(normalize(t.decode()) in lookup for t in training)
    matches = matching((t.decode() for t in training), queries)
    absent = np.array([j not in matches for j in range(len(texts))])
    longer = absent & np.array([len(s) > 10 for s in queries])
    shared = shared_ids(json.loads((SOURCE / "groups.json").read_bytes()), absent)
    assert not (shared & ~absent).any() and shared.any()
    report = {
        "scores": digest(SCORES),
        "training": len(training),
        "normalized_duplicates": 0,
        "substring_matches": len(matches),
        "shared_source_ids": int(shared.sum()) // len(COMMANDS),
    }
    for g in GROUPS:
        use = np.asarray(select(g))
        files = {p.name: digest(p) for p in suite.paths(g)}
        data = [
            reference(g, i, frozen["parameters"][PROFILES[i][0]], files)
            for i in suite.EXACT
        ]
        y = np.stack([t for t, _ in data])
        z = {k: np.stack([p[k] for _, p in data]) for k in COMPARE}
        assert y.shape[1] == int(use.sum())
        masks = {"all": use, "absent": absent, "absent_longer_than_ten": longer}
        if g in COMMANDS:
            assert int(shared[use].sum()) == report["shared_source_ids"]
            masks["matched"] = shared
        report[g] = {k: stats(y, z, v[use]) for k, v in masks.items()}
        for k in COMPARE:
            summary = scores[g]["methods"][k]
            assert all(
                summary[m] == report[g]["all"]["methods"][k][m]
                for m in ("wape", "exact")
            )
        print(g, {k: v["texts"] for k, v in report[g].items()})
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    export(REPORT, result(), cli.parse_args().check)
