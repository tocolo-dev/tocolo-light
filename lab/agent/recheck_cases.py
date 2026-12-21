"""Select complete questions and coding issues without reading any new labels."""

import argparse
import json
from collections import Counter

import adapt_inputs as old
import family_fit
import family_labels
import language_cases
import prospect_cases
import search_cases
import tail_inputs
import traces
from adapt_inputs import fingerprint, read
from build import digest, put
from cache_lab import json_out
from residual_cases import pin
from traces import HERE, ROOT, STEPS

PLAN = HERE / "RECHECK.md"
META = HERE / "recheck_cases.json"
BASE = ROOT / "recheck"
URL = "https://huggingface.co/datasets/PolarSeeker/OpenSeeker-v1-Data/resolve/4354b22a7f2119d668785c8a90e9eafcfaffbd7f/default/train/0003.parquet"
SOURCE = BASE / "seeker-3.parquet"
SIZE = 504412864
SHA = "f36a2ab09601191b75ec6be946900a8b402025ca3c8f4fdbb07ec15051ac65a2"
SPLITS = {"timing": 128, "validation": 256, "final": 512}
FORMATS = search_cases.FORMATS


def prior_coding():
    ids, texts, _ = old.prior()
    for n in old.HORIZONS:
        rows = old.episodes(n)
        ids.update(k for k, _ in read(old.OUT / str(n) / "sources.json"))
        texts.update(fingerprint("".join(row)) for row in rows)
    for src in (language_cases, prospect_cases):
        path = src.ROOT / "sources.json"
        assert digest(path) == src.meta()["agents"]["sources"]
        ids.update(k for k, _ in read(path))
        texts.update(fingerprint("".join(row)) for row in src.episodes("records"))
    path = old.OUT / "source.json"
    assert digest(path) == old.spec()["calibration"]["source_sha256"]
    ids.update(r[0] for r in read(path))
    assert len(ids) == 2190
    return ids, texts


def previous_questions(full):
    seen = set()
    for r in traces.load(search_cases.SOURCE, search_cases.SIZE, search_cases.DIGEST):
        seen.add(r["question"])
        pieces = list(search_cases.pieces(r["trajectory"]))
        if pieces:
            text = "".join(pieces)
            full.update(map(fingerprint, (text, search_cases.plain(text))))
    return seen


def eligible(coding, used, full, seen):
    ranked, stats = [], Counter()
    rows = old.load(2) if coding else traces.load(SOURCE, SIZE, SHA)
    for j, row in enumerate(rows):
        key = row["instance_id" if coding else "question"]
        if key in seen:
            stats["excluded_key"] += 1
            continue
        parts = list(
            traces.chunks(row) if coding else search_cases.pieces(row["trajectory"])
        )
        if len(parts) <= STEPS:
            stats["steps"] += 1
            continue
        first = "".join(parts[:-STEPS])
        if len(first.encode()) < (32768 if coding else 65536):
            stats["length"] += 1
            continue
        chunks = [first, *parts[-STEPS:]]
        renders = {"records": chunks, "plain": list(map(search_cases.plain, chunks))}
        keys = {fingerprint("".join(v)) for v in renders.values()}
        if (
            full & keys
            or used & keys
            or any(fingerprint(s) in used for v in renders.values() for s in v)
        ):
            stats["overlap"] += 1
            continue
        full.update(keys)
        seen.add(key)
        ranked.append(
            (
                fingerprint("Light-recheck/" + key),
                j,
                {
                    k: json.dumps(v, ensure_ascii=False, separators=(",", ":")).encode()
                    for k, v in renders.items()
                },
            )
        )
    stats["eligible"] = len(ranked)
    print("coding" if coding else "search", stats, flush=True)
    return sorted(ranked), dict(stats)


def save(name, entries):
    base = BASE / name
    assert len({r[0] for r in entries}) == len(entries) > 0
    json_out(base / "indices.json", [j for _, j, _ in entries])
    spec = {"indices": digest(base / "indices.json")}
    for fmt in FORMATS:
        path = base / (fmt + ".json")
        put(path, b"[\n" + b",\n".join(x[2][fmt] for x in entries) + b"\n]\n")
        sizes = traces.describe_lengths(json.loads(x[2][fmt]) for x in entries)
        spec[fmt] = {"sha": digest(path), "sizes": sizes}
        print(name, fmt, sizes["end_bytes"], flush=True)
    return spec


def identity():
    return {
        "source": URL,
        "sha": SHA,
        "steps": STEPS,
        "plan": digest(PLAN),
        "prior": search_cases.DIGEST,
        "coding": digest(prospect_cases.META),
        "training": [digest(family_labels.DESIGN), digest(tail_inputs.TRAIN)],
    }


def select():
    family_fit.check()
    used = {fingerprint(s) for s, _ in family_labels.rows()}
    used.update(map(fingerprint, tail_inputs.training()))
    ids, full = prior_coding()
    prior = previous_questions(full)
    code, c = eligible(True, used, full, ids)
    search, s = eligible(False, used, full, prior)
    assert len(search) >= sum(SPLITS.values())
    data = {"coding": save("coding", code)}
    start = 0
    for name, n in SPLITS.items():
        data[name] = save(name, search[start : start + n])
        start += n
    pin(META, dict(identity(), coding_stats=c, search_stats=s, splits=data))


def episodes(name, fmt):
    m = read(META)
    assert m["plan"] == digest(PLAN) and m["sha"] == SHA and m["steps"] == STEPS
    return load_episodes(name, fmt, m["splits"][name])


def load_episodes(name, fmt, meta):
    base = BASE / name
    assert digest(base / "indices.json") == meta["indices"]
    path = base / (fmt + ".json")
    assert digest(path) == meta[fmt]["sha"]
    with path.open("rb") as source:
        rows = [
            json.loads(line.rstrip(b",\n"))
            for line in source
            if line not in (b"[\n", b"]\n")
        ]
    assert all(len(row) == STEPS + 1 for row in rows)
    assert traces.describe_lengths(rows) == meta[fmt]["sizes"]
    return rows


def check():
    m = read(META)
    assert all(m[k] == v for k, v in identity().items())
    seen = set()
    for name, n in {**SPLITS, "coding": m["coding_stats"]["eligible"]}.items():
        index = read(BASE / name / "indices.json")
        assert len(index) == len(set(index)) == n
        if name != "coding":
            assert not seen.intersection(index)
            seen.update(index)
        for fmt in FORMATS:
            assert len(episodes(name, fmt)) == n


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("select", "check"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    if p.parse_args().op == "select":
        select()
    check()
