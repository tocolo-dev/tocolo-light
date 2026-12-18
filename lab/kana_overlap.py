"""Do the gains survive without even one familiar four-character phrase?"""

import argparse
import json

import kana_benchmark as suite
import machine_fit
import numpy as np
from boundary_report import export
from energy import digest
from kana_fit import SYMBOLS, encode
from kana_references import DIR, GROUPS, select
from kana_report import SCORES
from language_report import read_predictions
from phrase_overlap import matching, stats
from profiles import PROFILES, ROOT
from v2_data import normalize

REPORT = ROOT / "docs/kana-overlap.json"
COMPARE = (
    "chars4",
    "next_balanced",
    "selective",
    "folded",
    "observed",
    "pure",
    "expanded",
    "kana",
)


def novel(texts, observed):
    """Require at least one supported four-character run and zero familiar windows."""
    keys = []
    ids = []
    for idx, text in enumerate(texts):
        for run in SYMBOLS.findall(text):
            for j in range(len(run) - 3):
                keys.append(encode(run[j : j + 4]))
                ids.append(idx)
    ids = np.asarray(ids, np.int64)
    keys = np.asarray(keys, np.uint64)
    known = np.isin(keys, observed, kind="sort")
    has_any = np.bincount(ids, minlength=len(texts)) > 0
    none_seen = np.bincount(ids[known], minlength=len(texts)) == 0
    return has_any & none_seen


def result():
    frozen = suite.check_frozen()
    scores = json.loads(SCORES.read_bytes())
    assert all(scores[k] == v for k, v in frozen.items())
    (training, _, _), _ = machine_fit.data()
    assert len(training) == 894014
    texts = json.loads((DIR / "inputs.json").read_bytes())
    queries = list(map(normalize, texts))
    lookup = set(queries)
    assert len(lookup) == len(queries) and "" not in lookup
    assert not any(normalize(t.decode()) in lookup for t in training)
    matches = matching((t.decode() for t in training), queries)
    absent = np.array([j not in matches for j in range(len(texts))])
    longer = np.array([len(s) > 4 for s in queries])
    keys = np.fromfile(DIR / "keys.bin", "<u8")
    freq = np.fromfile(DIR / "frequency.bin", "<u4")
    observed = keys[(keys >= 1 << 45) & (freq > 0)]
    assert len(observed) > 0
    unseen = novel(texts, observed)
    report = {
        "scores": digest(SCORES),
        "training": len(training),
        "observed_four": len(observed),
        "normalized_duplicates": 0,
        "substring_matches": len(matches),
    }
    for g in GROUPS:
        use = np.asarray(select(g))
        f = DIR / (g + ".json")
        files = {f.name: digest(f)}
        assert json.loads(f.read_bytes()) == [
            t for t, v in zip(texts, use, strict=True) if v
        ]
        truth = []
        counts = {k: [] for k in COMPARE}
        for i in suite.EXACT:
            sha = frozen["parameters"][PROFILES[i][0]]
            truth.append(np.fromfile(DIR / f"truth-{i}.bin", "<u4")[use])
            columns = read_predictions(
                DIR / f"{g}-{i}.bin", suite.OPS, sha, files, int(use.sum())
            )
            for k in COMPARE:
                counts[k].append(columns[suite.OPS.index(k)])
        y = np.asarray(truth, np.int64)
        z = {k: np.asarray(v, np.int64) for k, v in counts.items()}
        masks = {
            "all": use,
            "absent": absent,
            "longer": absent & longer,
            "unseen_four": absent & longer & unseen,
        }
        report[g] = {k: stats(y, z, v[use]) for k, v in masks.items() if v[use].any()}
        for k in COMPARE:
            assert (
                report[g]["all"]["methods"][k]["wape"]
                == scores[g]["methods"][k]["wape"]
            )
        print(g, {k: v["texts"] for k, v in report[g].items()})
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    export(REPORT, result(), cli.parse_args().check)
