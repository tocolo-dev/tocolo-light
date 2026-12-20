"""Withhold long trajectories by issue. Build separate tool-input calibration data."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import traces
from build import digest
from cache_lab import json_out
from residual_cases import pin
from traces import HERE, ISSUES, ROOT, describe_lengths

FILES = (
    (70817777, traces.DIGEST),
    (78471672, "64a5d435b777a47e2544de1cc3bf61e5452bab1237fc43e70220e13f2f901516"),
    (151806160, "1e388384f0dbf65421b53ef37d4f92c10e1e458f597bf61326fa047b8e21b597"),
)
OUT = ROOT / "adapt"
MANIFEST = HERE / "adapt_inputs.json"
HORIZONS = (32, 8)
HISTORY = ("", "confirmation", "residual", "repetition")
PRIOR = ("issues.json", "confirm.json", "reserve.json", "warning.json")


def fingerprint(s):
    return hashlib.sha256(s.encode()).digest()


def load(j):
    return traces.load(ROOT / f"openhands-{j}.parquet", *FILES[j])


def read(path):
    return json.loads(path.read_bytes())


def prior():
    ids, texts, messages = set(), set(), set()
    for path, name in zip(HISTORY, PRIOR, strict=True):
        spec = read(HERE / name)
        base = ROOT / path
        assert digest(base / "sources.json") == spec["source_ids_sha256"]
        assert digest(base / "episodes.json") == spec["text_sha256"]
        ids.update(issue for issue, _ in read(base / "sources.json"))
        for episode in read(base / "episodes.json"):
            texts.add(fingerprint("".join(episode)))
            messages.update(map(fingerprint, episode[1:]))
    assert len(ids) == len(texts) == 4 * ISSUES
    return ids, texts, messages


def select():
    """Use the last input shard only to test and never to fit coefficients."""
    excluded, final, turns = prior()
    inventory = {}
    for index, row in enumerate(load(2)):
        issue = row["instance_id"]
        if issue in excluded:
            continue
        assert issue not in inventory
        parts = list(traces.chunks(row))
        inventory[issue] = index, parts
    samples = {}
    for steps in HORIZONS:

        def priority(s, steps=steps):
            return fingerprint(f"Light-adapt/{steps}/" + s)

        candidates = [
            issue
            for issue, (_, parts) in inventory.items()
            if issue not in excluded
            and len(parts) > steps
            and sum(len(t.encode()) for t in parts[:-steps]) >= 65536
        ]
        chosen = sorted(candidates, key=priority)[:ISSUES]
        assert len(chosen) == ISSUES
        cases, where = [], []
        for issue in chosen:
            index, parts = inventory[issue]
            assert issue not in excluded
            excluded.add(issue)
            key = fingerprint("".join(parts))
            assert key not in final
            final.add(key)
            turns.update(map(fingerprint, parts))
            where.append([issue, index])
            cases.append(["".join(parts[:-steps]), *parts[-steps:]])
        path = OUT / str(steps)
        json_out(path / "episodes.json", cases)
        json_out(path / "sources.json", where)
        samples[str(steps)] = {
            "eligible": len(candidates),
            "steps": steps,
            "source_ids_sha256": digest(path / "sources.json"),
            "text_sha256": digest(path / "episodes.json"),
            "all": describe_lengths(cases),
            "timed": describe_lengths(cases[:32]),
        }
    assert len(excluded) == len(final) == 6 * ISSUES
    return samples, excluded, turns


def unique_messages(args):
    j, exclude = args
    for i, row in enumerate(load(j)):
        key = row["instance_id"]
        if key in exclude:
            continue
        for pos, value in enumerate(traces.chunks(row)):
            # Omit the common initial prompt, boilerplate tools and very
            # short inputs. Every training target is one complete new turn.
            if pos and 128 <= len(value.encode()) <= 65536:
                yield key, value, [j, i, pos]


def collect(args):
    return list(unique_messages(args))


def build(jobs):
    panels, exclude, used = select()
    provenance, cases, rejected, counts = [], [], Counter(), Counter()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for batch in pool.map(collect, [(j, exclude) for j in (0, 1)]):
            for key, value, row in batch:
                tag = fingerprint(value)
                if tag in used:
                    rejected["shared_or_duplicate"] += 1
                elif counts[key] >= 48:
                    rejected["cap"] += 1
                else:
                    assert key not in exclude
                    cases.append(value)
                    provenance.append([key, *row])
                    used.add(tag)
                    counts[key] += 1
    json_out(OUT / "train.json", cases)
    json_out(OUT / "source.json", provenance)
    meta = {
        "revision": traces.REVISION,
        "files": {str(i): h for i, (_, h) in enumerate(FILES)},
        "prior": {name: digest(HERE / name) for name in PRIOR},
        "reserved_issues": len(exclude),
        "minimum_seed_bytes": 65536,
        "panels": panels,
        "calibration": {
            "issues": len(counts),
            "turns": len(cases),
            "bytes": sum(len(x.encode()) for x in cases),
            "skipped": dict(rejected),
            "source_sha256": digest(OUT / "source.json"),
            "text_sha256": digest(OUT / "train.json"),
        },
    }
    pin(MANIFEST, meta)
    print(json.dumps(meta["calibration"]))
    for steps, panel in panels.items():
        print(steps, json.dumps(panel["all"]))


def spec():
    meta = read(MANIFEST)
    assert meta["prior"] == {name: digest(HERE / name) for name in PRIOR}
    return meta


def training():
    meta = spec()["calibration"]
    assert digest(OUT / "source.json") == meta["source_sha256"]
    assert digest(OUT / "train.json") == meta["text_sha256"]
    data = read(OUT / "train.json")
    assert len(data) == meta["turns"]
    return data


def episodes(steps):
    meta = spec()["panels"][str(steps)]
    path = OUT / str(steps)
    assert digest(path / "episodes.json") == meta["text_sha256"]
    assert digest(path / "sources.json") == meta["source_ids_sha256"]
    data = read(path / "episodes.json")
    assert describe_lengths(data) == meta["all"]
    assert all(len(x) == steps + 1 for x in data)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    build(p.parse_args().jobs)
