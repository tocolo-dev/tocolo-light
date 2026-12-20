"""Separate the documents used to fit tail weights from the held-out evaluations."""

import argparse
import struct
from collections import Counter

import family_fit
import family_labels
import prospect_cases as coding
import search_cases as search
import traces
from adapt_inputs import fingerprint, read
from build import digest, put
from cache_lab import json_out
from residual_cases import pin
from traces import HERE, ISSUES, ROOT, STEPS

BASE = ROOT / "risk"
PLAN = HERE / "TAIL.md"
SOURCES = HERE / "tail_sources.json"
TRAIN = HERE / "tail_training.json"
TEST = HERE / "tail_cases.json"
DESIGN = BASE / "extra.bin"
FORMATS = search.FORMATS
GROUPS = ("cmrc", "acl")


def source(name):
    import pyarrow.parquet as pq

    meta = next(r for r in read(SOURCES) if r["name"] == name)
    path = BASE / (name + ".parquet")
    assert path.stat().st_size == meta["size"] and digest(path) == meta["hash"]
    fields = {"cs": ["sentences"], "cmrc": ["context"], "acl": ["year", "abstract"]}
    kind = name.split("-")[0]
    for chunk in pq.ParquetFile(path).iter_batches(
        batch_size=128, columns=fields[kind], use_threads=False
    ):
        for r in chunk.to_pylist():
            if kind == "cs":
                yield " ".join(r["sentences"])
            elif kind == "cmrc":
                yield r["context"]
            elif r["year"] >= 2024 and r["abstract"]:
                yield r["abstract"]


def excluded():
    family_fit.check()
    seen = {fingerprint(t) for t, _ in family_labels.rows()}
    for name in coding.SUITES:
        seen.update(map(fingerprint, coding.documents(name)))
    for key in FORMATS:
        for group in (coding, search):
            for row in group.episodes(key):
                seen.update(fingerprint(t) for t in (*row, "".join(row)))
    return seen


def unique(names, seen):
    counts = Counter()
    texts = []
    for name in names:
        for t in source(name):
            h = fingerprint(t)
            if 512 < len(t.encode()) <= 65536 and h not in seen:
                seen.add(h)
                counts[name] += 1
                texts.append(t)
    assert set(counts) == set(names)
    return texts, dict(counts)


def stage():
    parts, counts = unique(("cs-train", "cmrc-train"), excluded())
    b = bytearray(struct.pack("<I", len(parts)))
    for t in parts:
        data = t.encode()
        b += struct.pack("<I", len(data)) + data
    put(DESIGN, bytes(b))
    json_out(BASE / "train.json", parts)
    pin(
        TRAIN,
        {
            "plan": digest(PLAN),
            "sources": digest(SOURCES),
            "family": digest(family_fit.PINS),
            "coding": digest(coding.META),
            "search": digest(search.META),
            "design": digest(DESIGN),
            "text": digest(BASE / "train.json"),
            "counts": counts,
        },
    )
    print("training", counts)


def training():
    m = read(TRAIN)
    assert m["plan"] == digest(PLAN) and m["sources"] == digest(SOURCES)
    assert m["family"] == digest(family_fit.PINS) and m["coding"] == digest(coding.META)
    assert m["search"] == digest(search.META) and digest(DESIGN) == m["design"]
    f = BASE / "train.json"
    assert digest(f) == m["text"]
    parts = read(f)
    assert len(parts) == sum(m["counts"].values()) == len(set(parts))
    return parts


def next_questions(seen):
    before = set(read(search.BASE / "indices.json"))
    assert len(before) == ISSUES
    picked = []
    for j, row in enumerate(traces.load(search.SOURCE, search.SIZE, search.DIGEST)):
        if j in before:
            continue
        spans = list(search.pieces(row["trajectory"]))
        if len(spans) <= STEPS:
            continue
        prefix = "".join(spans[:-STEPS])
        if len(prefix.encode()) < 65536:
            continue
        episode = [prefix, *spans[-STEPS:]]
        renders = {"records": episode, "plain": list(map(search.plain, episode))}
        if any(
            fingerprint(t) in seen for e in renders.values() for t in (*e, "".join(e))
        ):
            continue
        picked.append((fingerprint("Light-search/" + row["question"]), j, renders))
    assert len(picked) >= ISSUES
    selected = sorted(picked)[:ISSUES]
    ids = [j for _, j, _ in selected]
    assert len(set(ids)) == ISSUES and not (set(ids) & before)
    json_out(BASE / "indices.json", ids)
    info = {"indices": digest(BASE / "indices.json"), "eligible": len(picked)}
    for k in FORMATS:
        rows = [data[k] for _, _, data in selected]
        assert len({fingerprint("".join(row)) for row in rows}) == ISSUES
        f = BASE / k / "episodes.json"
        json_out(f, rows)
        info[k] = {"sha": digest(f), "sizes": traces.describe_lengths(rows)}
    return info


def reserve():
    seen = excluded()
    extra = set(map(fingerprint, training()))
    seen.update(extra)
    # The first selection checked all 269 eligible histories against the
    # earlier training inputs. Exclude the added training examples as well.
    assert read(search.META)["excluded_training"] == 0
    info = {"training": digest(TRAIN), "heldout": next_questions(extra)}
    for k, names in (
        ("cmrc", ("cmrc-validation", "cmrc-test")),
        ("acl", ("acl-train",)),
    ):
        values, counts = unique(names, seen)
        if k == "acl":
            values = sorted(values, key=fingerprint)[:2048]
        path = BASE / k / "texts.json"
        json_out(path, values)
        info[k] = {"distinct": counts, "n": len(values), "sha": digest(path)}
    pin(TEST, info)
    print(info)


def data(k):
    m = read(TEST)
    assert m["training"] == digest(TRAIN)
    if k in FORMATS:
        spec = m["heldout"]
        f = BASE / k / "episodes.json"
        assert spec["indices"] == digest(BASE / "indices.json")
        assert spec[k]["sha"] == digest(f)
        rows = read(f)
        assert traces.describe_lengths(rows) == spec[k]["sizes"]
        return rows
    assert k in GROUPS
    f = BASE / k / "texts.json"
    assert m[k]["sha"] == digest(f)
    texts = read(f)
    assert len(texts) == m[k]["n"]
    return texts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("stage", "reserve", "check"))
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    if args.op == "stage":
        stage()
    training()
    if args.op != "stage":
        if args.op == "reserve":
            reserve()
        for k in (*FORMATS, *GROUPS):
            data(k)
