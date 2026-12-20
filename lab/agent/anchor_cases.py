"""Select additional unseen SWE-Gym issues using only input lengths and hashes."""

import argparse
from collections import Counter

import adapt_inputs as ai
import language_cases
import literal_fit
import prospect_cases
import traces
from adapt_inputs import fingerprint, read
from build import digest
from cache_lab import json_out
from residual_cases import pin
from traces import HERE, ISSUES, ROOT

BASE = ROOT / "anchor"
META = HERE / "anchor_cases.json"
PLAN = HERE / "ANCHOR.md"
FORMATS = language_cases.FORMATS


def available():
    seen, texts, _ = ai.prior()
    for t in ai.HORIZONS:
        base = ai.OUT / str(t)
        seen.update(x[0] for x in read(base / "sources.json"))
        texts.update(fingerprint("".join(e)) for e in ai.episodes(t))
    for previous in (language_cases, prospect_cases):
        path = previous.ROOT / "sources.json"
        assert previous.meta()["agents"]["sources"] == digest(path)
        seen.update(x[0] for x in read(path))
        texts.update(fingerprint("".join(e)) for e in previous.episodes("records"))
    assert len(seen) == len(texts) == 8 * ISSUES
    seen.update(x[0] for x in read(ai.OUT / "source.json"))
    assert len(seen) == 8 * ISSUES + 1166
    excluded = {fingerprint(t) for t in ai.training() + literal_fit.training()}
    for j, row in enumerate(ai.load(2)):
        key = row["instance_id"]
        if key in seen:
            continue
        chunks = list(traces.chunks(row))
        if len(chunks) <= 1 or fingerprint("".join(chunks)) in texts:
            continue
        good = 0
        for text in reversed(chunks[1:]):
            if (
                fingerprint(text) in excluded
                or fingerprint(language_cases.plain(text)) in excluded
            ):
                break
            good += 1
        if good:
            yield key, j, chunks, good


def inventory():
    sizes = [
        ([len(t.encode()) for t in items], good) for _, _, items, good in available()
    ]
    for steps in (8, 6, 4, 2):
        print(
            steps,
            {
                kb: sum(n >= steps and sum(x[:-steps]) >= 1024 * kb for x, n in sizes)
                for kb in (16, 24, 32, 48, 64)
            },
        )


STEPS = 4
MINIMUM = 16384
AGGREGATE = (0, 0, 5, 11)
ROUTES = (0, 5, 11)


def blend():
    # Private coefficient bytes. A shared fit does not identify a tokenizer,
    # so keep it out of the normal profile pack loader.
    import numpy as np

    def parts(i):
        b = prospect_cases.table(prospect_cases.CHOICE, i).read_bytes()
        size = 1 << 16
        assert len(b) == 8 + 2 * size and b[:8] == bytes([80, 16, 0, 16, i, 0, 0, 0])
        return np.r_[
            np.frombuffer(b, "u1", size, 8).astype(int),
            np.frombuffer(b, "i1", size, 8 + size).astype(int),
        ]

    a = np.rint(np.mean([parts(i) for i in AGGREGATE], axis=0)).astype(int)
    return (a & 255).astype("u1").tobytes()


def select():
    from build import put

    chosen = []
    for key, j, parts, n in available():
        if n >= STEPS:
            first = "".join(parts[:-STEPS])
            if len(first.encode()) >= MINIMUM:
                chosen.append((key, j, [first, *parts[-STEPS:]]))
    chosen.sort(key=lambda x: fingerprint("Light-anchor/" + x[0]))
    assert len(chosen) == len({r[0] for r in chosen}) == 93
    json_out(BASE / "sources.json", [[k, j] for k, j, _ in chosen])
    put(BASE / "shared.bin", blend())
    result = {
        "selection": digest(PLAN),
        "profiles": digest(prospect_cases.META),
        "shared": digest(BASE / "shared.bin"),
        "steps": STEPS,
        "min_prefix": MINIMUM,
        "excluded": 1166 + 8 * ISSUES,
        "source": digest(BASE / "sources.json"),
        "projects": dict(Counter(k.split("/")[0].split("__")[0] for k, _, _ in chosen)),
    }
    for name in FORMATS:
        episodes = [
            e if name == "records" else list(map(language_cases.plain, e))
            for _, _, e in chosen
        ]
        file = BASE / name / "episodes.json"
        json_out(file, episodes)
        result[name] = {"hash": digest(file), **traces.describe_lengths(episodes)}
    pin(META, result)
    print(result)


def episodes(name):
    spec = read(META)
    assert (
        name in FORMATS and spec["steps"] == STEPS and spec["selection"] == digest(PLAN)
    )
    assert spec["profiles"] == digest(prospect_cases.META)
    prospect_cases.meta()
    assert spec["source"] == digest(BASE / "sources.json")
    assert (
        spec["shared"] == digest(BASE / "shared.bin")
        and blend() == (BASE / "shared.bin").read_bytes()
    )
    path = BASE / name / "episodes.json"
    assert spec[name]["hash"] == digest(path)
    rows = read(path)
    assert len(rows) == 93 and all(len(e) == STEPS + 1 for e in rows)
    assert spec[name] == {"hash": digest(path), **traces.describe_lengths(rows)}
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("select", "inventory"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    if p.parse_args().op == "inventory":
        inventory()
    else:
        select()
