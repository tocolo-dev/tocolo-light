"""Separate inputs for confirmation. Never load their counts from a fitter."""

import json
import tarfile
from collections import Counter

import adapt_domains as domains
import adapt_inputs as inputs
import center_fit
import language_fit as fit
import language_screen as screen
import traces
from adapt_inputs import fingerprint, read
from build import digest
from cache_lab import json_out
from labels import DATA
from residual_cases import pin
from traces import HERE, ISSUES
from truth import MODELS, ROUTES

SUITES = ("tydi5", "dialogue5", "rust5", "xquad")
FORMATS = ("records", "plain")
STEPS = 16
CHOICE = "exact-all-4"
KEYS = ("standard", "balanced", CHOICE)
ROOT = fit.ROOT / "confirmation"
META = HERE / "language_cases.json"
BASE = DATA / "target/lab/v2"
QUAD = DATA / "target/bench/xquad.tar.gz"


def plain(s):
    """Keep tool schemas and structured fields. Pass message bodies as raw text."""
    out = []
    for line in s.split("\n"):
        if not line:
            continue
        row = json.loads(line)
        content = row.pop("content", None)
        out.append(traces.line(row))
        if isinstance(content, str):
            out.append(content + "\n")
        elif content is not None:
            out.append(traces.line({"content": content}))
    text = "".join(out)
    assert text
    return text


def agents():
    ids, texts, _ = inputs.prior()
    for n in inputs.HORIZONS:
        episodes = inputs.episodes(n)
        ids.update(i for i, _ in read(inputs.OUT / str(n) / "sources.json"))
        texts.update(fingerprint("".join(e)) for e in episodes)
    assert len(ids) == len(texts) == 6 * ISSUES
    messages = set(map(fingerprint, inputs.training()))
    ids.update(r[0] for r in read(inputs.OUT / "source.json"))
    assert len(ids) == 6 * ISSUES + inputs.spec()["calibration"]["issues"]
    picked = {}
    for j, row in enumerate(inputs.load(2)):
        key = row["instance_id"]
        if key in ids:
            continue
        parts = list(traces.chunks(row))
        if len(parts) <= STEPS:
            continue
        seed = "".join(parts[:-STEPS])
        if len(seed.encode()) < 65536:
            continue
        assert key not in picked
        picked[key] = j, [seed, *parts[-STEPS:]]
    chosen = sorted(picked, key=lambda s: fingerprint("Light-language/" + s))[:ISSUES]
    assert len(chosen) == ISSUES
    data, index = [], []
    for key in chosen:
        j, episode = picked[key]
        text = fingerprint("".join(episode))
        assert text not in texts and key not in ids
        texts.add(text)
        data.append(episode)
        index.append([key, j])
    json_out(ROOT / "sources.json", index)
    info = {
        "eligible": len(picked),
        "sources": digest(ROOT / "sources.json"),
        "projects": dict(Counter(key.split("__")[0] for key in chosen)),
        "steps": STEPS,
        "min_original_seed": 65536,
    }
    for form in FORMATS:
        cases = data if form == "records" else [list(map(plain, e)) for e in data]
        p = ROOT / form / "episodes.json"
        hits = [[fingerprint(s) in messages for s in e[1:]] for e in cases]
        json_out(p, cases)
        json_out(p.parent / "seen.json", hits)
        info[form] = {
            "hash": digest(p),
            "overlap": digest(p.parent / "seen.json"),
            "shared_additions": sum(sum(h) for h in hits),
            "all": traces.describe_lengths(cases),
        }
    return info


def quad():
    assert (
        digest(QUAD)
        == "c10cc12b21c523457273e52f5f7e6736aaf9fb758e484289ca2a5428a77561a8"
    )
    with tarfile.open(QUAD) as archive:
        for name in sorted(archive.getnames()):
            if name.endswith(".json"):
                lang = name.split(".")[-2]
                for item in json.load(archive.extractfile(name))["data"]:
                    for p in item["paragraphs"]:
                        yield p["context"], lang


def corpus(key):
    if key == "xquad":
        yield from quad()
        return
    folder = BASE / key
    assert digest(folder / "methods.tsv") == digest(ROUTES)
    with (folder / "texts.jsonl").open("rb") as f:
        for line, (name, kind, label) in zip(
            f, read(folder / "groups.json"), strict=True
        ):
            assert name == key
            if key == "tydi5" and kind != "passage":
                yield "", label
            else:
                yield json.loads(line), label


def others():
    used = set(map(fingerprint, inputs.training()))
    used.update(map(fingerprint, fit.joined()))
    for name in (*center_fit.PARTS, *domains.SUITES):
        with (BASE / name / "texts.jsonl").open("rb") as f:
            used.update(fingerprint(json.loads(line)) for line in f)
    specs = {}
    for k in SUITES:
        d = ROOT / k
        rows, groups, kept = [], [], []
        skip = 0
        for j, (text, group) in enumerate(corpus(k)):
            if len(text.encode()) <= 512:
                continue
            h = fingerprint(text)
            if h in used:
                skip += 1
                continue
            used.add(h)
            kept.append(j)
            groups.append(group)
            rows.append([[text[:1], text[1:]], 0])
        assert rows
        json_out(d / "kept.json", kept)
        json_out(d / "groups.json", groups)
        json_out(d / "cases.json", rows)
        specs[k] = {
            "source": {"xquad.tar.gz": digest(QUAD)}
            if k == "xquad"
            else {
                name: digest(BASE / k / name)
                for name in ("texts.jsonl", "groups.json", "methods.tsv", "labels.tsv")
            },
            "cases": len(rows),
            "bytes": sum(len("".join(r[0]).encode()) for r in rows),
            "duplicates": skip,
            "groups": len(set(groups)),
            "hashes": {
                n: digest(d / n) for n in ("kept.json", "groups.json", "cases.json")
            },
        }
    return specs


def packs():
    return {k: {str(i): digest(screen.table(k, i)) for i in MODELS} for k in KEYS}


def meta():
    m = read(META)
    assert m["packs"] == packs() and m["background"] == digest(inputs.MANIFEST)
    assert m["fit"] == digest(fit.FROZEN) and m["choice"] == CHOICE
    assert m["agents"]["steps"] == STEPS
    return m


def episodes(form):
    item = meta()["agents"][form]
    folder = ROOT / form
    assert digest(folder / "episodes.json") == item["hash"]
    assert digest(folder / "seen.json") == item["overlap"]
    rows = read(folder / "episodes.json")
    assert traces.describe_lengths(rows) == item["all"]
    assert len(rows) == ISSUES and all(len(row) == STEPS + 1 for row in rows)
    return rows


def documents(k):
    item = meta()["suites"][k]
    d = ROOT / k
    assert all(digest(d / name) == h for name, h in item["hashes"].items())
    return ["".join(r[0]) for r in read(d / "cases.json")]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    screen.export()
    result = {
        "fit": digest(fit.FROZEN),
        "background": digest(inputs.MANIFEST),
        "choice": CHOICE,
        "packs": packs(),
        "agents": agents(),
        "suites": others(),
    }
    pin(META, result)
    print(json.dumps(result["agents"]))
    for suite, desc in result["suites"].items():
        print(suite, desc["cases"], desc["groups"], desc["duplicates"])
