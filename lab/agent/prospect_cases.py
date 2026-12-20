"""Hold out the next 128 unique issues and six collections outside the screen."""

import json
from collections import Counter

import adapt_domains as domains
import adapt_inputs as inputs
import center_fit
import language_cases as previous
import language_fit
import language_screen
import literal_fit
import natural_fit as fit
import traces
from adapt_inputs import fingerprint, read
from build import digest
from cache_lab import json_out
from language_cases import BASE, FORMATS
from residual_cases import pin
from traces import HERE, ISSUES, TIMED
from truth import MODELS, ROUTES

STEPS = 8
ROOT = fit.ROOT / "test"
META = HERE / "prospect_cases.json"
PLAN = HERE / "PROSPECT.md"
SUITES = ("mlqa", "multilingual3", "reading4", "source4", "practical12", "transfer11")
CHOICE = "all4-1"
KEYS = (*previous.KEYS, CHOICE)


def table(k, i):
    if k == CHOICE:
        return fit.table(k, i)
    return language_screen.table(k, i)


def packs():
    return {k: {str(i): digest(table(k, i)) for i in MODELS} for k in KEYS}


def agents():
    ids, texts, _ = inputs.prior()
    for steps in inputs.HORIZONS:
        docs = inputs.episodes(steps)
        ids.update(x[0] for x in read(inputs.OUT / str(steps) / "sources.json"))
        texts.update(fingerprint("".join(row)) for row in docs)
    last = previous.ROOT / "sources.json"
    assert digest(last) == previous.meta()["agents"]["sources"]
    ids.update(x[0] for x in read(last))
    texts.update(fingerprint("".join(row)) for row in previous.episodes("records"))
    assert len(ids) == len(texts) == 7 * ISSUES
    used = set(map(fingerprint, inputs.training()))
    used.update(map(fingerprint, literal_fit.training()))
    ids.update(x[0] for x in read(inputs.OUT / "source.json"))
    assert len(ids) == 7 * ISSUES + 1166
    candidates = {}
    skipped = 0
    for j, row in enumerate(inputs.load(2)):
        key = row["instance_id"]
        if key in ids:
            continue
        parts = list(traces.chunks(row))
        if len(parts) <= STEPS:
            continue
        first = "".join(parts[:-STEPS])
        if len(first.encode()) < 32768:
            continue
        pieces = parts[-STEPS:]
        if any(
            fingerprint(s) in used or fingerprint(previous.plain(s)) in used
            for s in pieces
        ):
            skipped += 1
            continue
        assert key not in candidates
        candidates[key] = j, [first, *pieces]

    def rank(key):
        return (
            len(candidates[key][1][0].encode()) < 65536,
            fingerprint("Light-prospect/" + key),
        )

    chosen = sorted(candidates, key=rank)[:ISSUES]
    assert len(chosen) == ISSUES
    long = sum(not rank(key)[0] for key in chosen)
    assert TIMED <= long < ISSUES
    data = []
    index = []
    for key in chosen:
        j, episode = candidates[key]
        h = fingerprint("".join(episode))
        assert h not in texts
        texts.add(h)
        index.append([key, j])
        data.append(episode)
    json_out(ROOT / "sources.json", index)
    result = {
        "excluded_ids": len(ids),
        "skipped_overlap": skipped,
        "eligible": len(candidates),
        "steps": STEPS,
        "min_original_seed": 32768,
        "long_seeds": long,
        "projects": dict(Counter(k.split("__")[0] for k in chosen)),
        "sources": digest(ROOT / "sources.json"),
    }
    for key in FORMATS:
        docs = (
            data if key == "records" else [list(map(previous.plain, e)) for e in data]
        )
        path = ROOT / key / "episodes.json"
        json_out(path, docs)
        result[key] = {
            "hash": digest(path),
            "all": traces.describe_lengths(docs),
            "timed": traces.describe_lengths(docs[:TIMED]),
        }
    return result


def others():
    used = set()
    for rows in [
        inputs.training(),
        literal_fit.training(),
        language_fit.joined(),
        fit.texts(),
    ]:
        used.update(map(fingerprint, rows))
    for name in (*center_fit.PARTS, *domains.SUITES, *previous.SUITES):
        if name in previous.SUITES:
            used.update(map(fingerprint, previous.documents(name)))
        else:
            with (BASE / name / "texts.jsonl").open("rb") as f:
                used.update(fingerprint(json.loads(line)) for line in f)
    summaries = {}
    for key in SUITES:
        path = BASE / key
        assert digest(path / "methods.tsv") == digest(ROUTES)
        rows, groups, keep = [], [], []
        skipped = 0
        with (path / "texts.jsonl").open("rb") as f:
            for j, (line, (src, kind, lang)) in enumerate(
                zip(f, read(path / "groups.json"), strict=True)
            ):
                assert src == key
                if key == "practical12" and kind.startswith("swe_"):
                    continue
                text = json.loads(line)
                if len(text.encode()) <= 512:
                    continue
                h = fingerprint(text)
                if h in used:
                    skipped += 1
                    continue
                used.add(h)
                keep.append(j)
                groups.append(str(lang) if key in SUITES[:3] else kind)
                rows.append([[text[:1], text[1:]], 0])
        assert rows
        for stem, values in [("cases", rows), ("groups", groups), ("kept", keep)]:
            json_out(ROOT / key / (stem + ".json"), values)
        summaries[key] = {
            "source": {
                name: digest(path / name)
                for name in ("texts.jsonl", "groups.json", "methods.tsv", "labels.tsv")
            },
            "hashes": {
                name: digest(ROOT / key / name)
                for name in ("cases.json", "groups.json", "kept.json")
            },
            "duplicates": skipped,
            "cases": len(rows),
            "groups": len(set(groups)),
            "bytes": sum(len("".join(x[0]).encode()) for x in rows),
        }
    return summaries


def meta():
    m = read(META)
    assert m["choice"] == CHOICE and m["packs"] == packs()
    assert m["fit"] == digest(fit.PINS) and m["background"] == digest(previous.META)
    assert m["agents"]["steps"] == STEPS
    return m


def episodes(key):
    item = meta()["agents"][key]
    path = ROOT / key / "episodes.json"
    assert digest(path) == item["hash"]
    data = read(path)
    assert traces.describe_lengths(data) == item["all"]
    assert traces.describe_lengths(data[:TIMED]) == item["timed"]
    return data


def documents(key):
    spec = meta()["suites"][key]
    assert all(digest(ROOT / key / name) == h for name, h in spec["hashes"].items())
    return ["".join(x[0]) for x in read(ROOT / key / "cases.json")]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    fit.check()
    info = {
        "fit": digest(fit.PINS),
        "background": digest(previous.META),
        "choice": CHOICE,
        "packs": packs(),
        "agents": agents(),
        "suites": others(),
    }
    pin(META, info)
    print("issues", info["agents"]["eligible"], info["agents"]["projects"])
    for name, v in info["suites"].items():
        print(name, v["cases"], v["duplicates"], v["groups"])
