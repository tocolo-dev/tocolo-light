"""Screen sparse second lookups on prior draws. No new table fitting."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import agent_counts as ac
import balance
import numpy as np
import stand_run
from cache_lab import LAB, csv_out
from labels import EXACT, PROFILES
from traces import REPORT, STEPS
from truth import MODELS

# Distance in pairs, numerator in quarter units, first index modulo distance.
# A spacing of four makes a correction on one pair in four, for example.
RULES = {
    "all": (1, 4, 0),
    "shrink": (1, 3, 0),
    "base": (1, 0, 0),
    "half_low": (2, 4, 0),
    "half": (2, 6, 0),
    "half_shift": (2, 6, 1),
    "half_high": (2, 7, 0),
    "half_double": (2, 8, 0),
    "quarter_low": (4, 8, 0),
    "quarter": (4, 12, 0),
    "quarter_shift": (4, 12, 1),
    "quarter_high": (4, 16, 0),
    "eighth": (8, 24, 0),
}


def windows(b):
    return np.ndarray((len(b) - 3,), "<u4", b, strides=(1,))


def points(items, *, updates):
    # Each row carries its starting offset in absolute pairs. The first
    # element of every delta negates the terminal score of the old text.
    tokens, phase = [], []
    for row in items:
        if not updates:
            b = row.encode()
            tokens.append(windows(b"\xff" + b + b"\xff" * 2)[::2])
            phase.append(np.arange(len(tokens[-1]), dtype="u1"))
            continue
        n, prev = len(row[0].encode()), row[0].encode()[-3:]
        for added in row[1:]:
            b = added.encode()
            assert len(prev) == 3 and len(b) >= 3
            first = (n - 1) // 2
            before = windows(prev + b"\xff" * 3)[n % 2]
            current = windows(prev + b + b"\xff" * 3)[n % 2 : -1 : 2]
            assert len(current) == (n + len(b) + 1) // 2 - first
            tokens.append(np.r_[before, current])
            phase.append(
                np.r_[first, np.arange(first, first + len(current))].astype("u1")
            )
            prev, n = b[-3:], n + len(b)
    length = np.array(list(map(len, tokens)))
    return np.concatenate(tokens), np.concatenate(phase), length.cumsum() - length


def units(i, geometry, *, updates, rules=RULES):
    ac.pack(i)
    file = LAB / "plain" / (PROFILES[i][0] + "-plain128.tlp")
    raw = file.read_bytes()[8:]
    a = np.frombuffer(raw, "u1", 65536)
    b = np.frombuffer(raw, "i1", 65536, offset=65536)
    x, idx, starts = geometry
    base = a[x & 65535].astype("i2") - 64
    extra = b[(x * np.uint32(0x9E3779B9)) >> 16].astype("i2")
    if updates:
        base[starts] *= -1
        extra[starts] *= -1
    total = np.add.reduceat(base, starts, dtype="i8")
    offsets = {}
    for name, (step, gain, start) in rules.items():
        if (step, start) not in offsets:
            term = extra if step == 1 else extra * ((idx & (step - 1)) == start)
            offsets[step, start] = np.add.reduceat(term, starts, dtype="i8")
        yield name, 4 * total + gain * offsets[step, start]


def growth(i, geo, truth, scorer=units):
    # Keep sub-token information between successive turns.
    for name, total in scorer(i, geo, updates=True):
        change = (total.reshape(-1, STEPS).cumsum(axis=1) + 128) // 256
        yield name, np.column_stack((truth[:, 0], truth[:, :1] + change))


def columns(i, g, k, truth, estimates):
    return {"profile": i, "group": g, "method": k, **ac.stats(truth, estimates)}


def updates(geo, i, scorer):
    values = ac.read(i)
    y = values["truth"]
    rows = []
    for k, x in growth(i, geo, y, scorer):
        if k == "all":
            np.testing.assert_array_equal(x, values["rolling"])
        rows.append(columns(i, "agent", k, np.diff(y), np.diff(x)))
    return rows


def corpus(geo, study, group, sizes, i, scorer):
    ref = study.answers(i, group)
    y = ref["y"]
    rows = []
    for k, total in scorer(i, geo, updates=False):
        x = np.clip((total + 128) // 256, 1, sizes)
        rows.append(columns(i, group, k, y, x))
    return rows


def main(jobs, scorer=units, output="residuals.csv"):
    rows = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        geo = points(ac.FIRST.episodes(), updates=True)
        for result in pool.map(lambda i: updates(geo, i, scorer), MODELS):
            rows.extend(result)
        for tag, source in [("7", stand_run), ("8", balance)]:
            for group in source.inputs.LARGE:
                strings = json.loads(source.STUDY.path(group).read_bytes())
                length = np.array([len(x.encode()) for x in strings])
                assert np.all(length > 512)
                geo = points(strings, updates=False)

                def run(i, g=group, s=source.STUDY, n=length, points=geo):
                    return corpus(points, s, g, n, i, scorer)

                for result in pool.map(run, EXACT):
                    rows.extend(dict(x, group=tag + "_" + group) for x in result)
                print("checked", tag, group, len(strings), flush=True)
    csv_out(output, rows, REPORT)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs", type=int, default=1)
    if not __debug__:
        raise RuntimeError("Enable checks")
    main(p.parse_args().jobs)
