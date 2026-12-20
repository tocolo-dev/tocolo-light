"""Reproduce the independent search workload without loading executable content."""

import argparse
import itertools
from collections import Counter
from statistics import median

import family_fit
import family_labels
import traces
from adapt_inputs import fingerprint, read
from build import digest
from cache_lab import json_out
from language_cases import FORMATS, plain
from residual_cases import pin
from traces import HERE, ISSUES, ROOT, STEPS

BASE = ROOT / "search"
SOURCE = BASE / "seeker-6.parquet"
DIGEST = "300002126e71858e63840bc82fb587bdf4d2c3d19b59f99871a2c7c5f85aa401"
URL = "https://huggingface.co/datasets/PolarSeeker/OpenSeeker-v1-Data/resolve/4354b22a7f2119d668785c8a90e9eafcfaffbd7f/default/train/0006.parquet"
SIZE = 86207250
META = HERE / "search_cases.json"
PLAN = HERE / "SEARCH.md"


def pieces(messages):
    pending = []
    for m in messages:
        if m["role"] == "assistant" and pending:
            yield "".join(pending)
            pending = []
        pending.append(traces.line(m))


def inventory():
    roles, transitions = Counter(), Counter()
    questions, data = set(), []
    for row in traces.load(SOURCE, SIZE, DIGEST):
        msgs = row["trajectory"]
        labels = [m["role"] for m in msgs]
        questions.add(row["question"])
        roles.update(labels)
        transitions.update(itertools.pairwise(labels))
        data.append([len(t.encode()) for t in pieces(msgs)])
    print(len(data), len(questions), roles, transitions)
    for n in (4, 8, 16, 32):
        for kb in (32, 64, 128, 256):
            eligible = [a for a in data if len(a) > n and sum(a[:-n]) >= kb * 1024]
            if eligible:
                print(
                    n,
                    kb,
                    len(eligible),
                    median(sum(x[:-n]) for x in eligible),
                    median(y for x in eligible for y in x[-n:]),
                    max(map(sum, eligible)),
                )


def selection():
    family_fit.check()
    seen = {fingerprint(s) for s, _ in family_labels.rows()}
    eligible = []
    skipped = 0
    for j, row in enumerate(traces.load(SOURCE, SIZE, DIGEST)):
        parts = list(pieces(row["trajectory"]))
        if len(parts) <= STEPS:
            continue
        prefix = "".join(parts[:-STEPS])
        if len(prefix.encode()) < 65536:
            continue
        episode = [prefix, *parts[-STEPS:]]
        renders = {"records": episode, "plain": list(map(plain, episode))}
        if any(
            fingerprint(s) in seen for v in renders.values() for s in (*v, "".join(v))
        ):
            skipped += 1
            continue
        eligible.append((fingerprint("Light-search/" + row["question"]), j, renders))
    assert len(eligible) + skipped == 269
    assert len({x[0] for x in eligible}) == len(eligible) >= ISSUES
    chosen = sorted(eligible)[:ISSUES]
    json_out(BASE / "indices.json", [j for _, j, _ in chosen])
    meta = {
        "source": URL,
        "sha256": DIGEST,
        "protocol": digest(PLAN),
        "packs": digest(family_fit.PINS),
        "training": digest(family_labels.DESIGN),
        "steps": STEPS,
        "min_json_prefix": 65536,
        "eligible": len(eligible),
        "excluded_training": skipped,
        "indices": digest(BASE / "indices.json"),
    }
    for k in FORMATS:
        items = [r[k] for _, _, r in chosen]
        assert len({fingerprint("".join(a)) for a in items}) == ISSUES
        path = BASE / k / "episodes.json"
        json_out(path, items)
        meta[k] = {"digest": digest(path), "sizes": traces.describe_lengths(items)}
        print(k, meta[k]["sizes"])
    pin(META, meta)


def episodes(k):
    m = read(META)
    assert m["sha256"] == DIGEST and m["source"] == URL
    assert m["packs"] == digest(family_fit.PINS) and m["protocol"] == digest(PLAN)
    assert m["steps"] == STEPS and m["indices"] == digest(BASE / "indices.json")
    path = BASE / k / "episodes.json"
    assert digest(path) == m[k]["digest"]
    items = read(path)
    assert len(items) == ISSUES and all(len(row) == STEPS + 1 for row in items)
    assert traces.describe_lengths(items) == m[k]["sizes"]
    return items


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("inventory", "select"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    if p.parse_args().op == "inventory":
        inventory()
    else:
        selection()
        for k in FORMATS:
            episodes(k)
