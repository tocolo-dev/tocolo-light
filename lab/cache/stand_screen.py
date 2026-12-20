"""Compare smaller scorers on development inputs only, without a word table."""

import argparse
import csv
import json
from statistics import median

import numpy as np
import recount
from cache_lab import LAB, PILOT, csv_out
from fresh import GROUPS as FIFTH
from fresh import input_file
from labels import inputs
from thermal import DEV
from transfer import GROUPS as SIXTH
from transfer import path

SPECS = (
    "p16",
    "p16+c16",
    "p16+h12",
    "p16+h14",
    "p16+h15",
    "p16+h16",
    "p16+d14",
    "p16+r14",
    "l15+h13",
    "l15+h15",
    "u14+h12",
    "u14+h14",
    "u14+h16",
)
SMALLER = (
    "u14+r14",
    "l15+r14",
    "u14+d14",
    "u14+r15",
    "p16+r15",
    "p16+r14+h14",
    "u14+r14+h14",
    "u14+r13+h13",
    "u14+r12+h14",
    "u14+h15",
)
FULL = ("u14+r14", "u14+r14+h14", "p16+r14", "p16+r14+h14")
LENGTHS = ("129-512", "513-4096", "4097+")


def load(i, folder, spec):
    raw = (LAB / f"scores/{folder}/{spec}-{i}.bin").read_bytes()
    parts = spec.split("+")
    assert len(raw) == sum(1 << int(op[1:]) for op in parts)
    start = 1 << int(parts[0][1:])
    return raw[:start] + raw[start:].translate(bytes(x ^ 128 for x in range(256)))


def lookup(spec, raw):
    parts = spec.split("+")
    width = 1 << int(parts[0][1:])
    table = np.frombuffer(raw, "u1")
    base, extra = table[:width], table[width:].view("i1")

    def score(x):
        word = (x >> 8).astype("u4")
        if parts[0] == "u14":
            index = (word & 127) | ((word >> 1) & 0x3F80)
        else:
            assert parts[0] in ("p16", "l15")
            index = word & (width - 1)
        out = base[index].astype("i4") - 64
        offset = 0
        for op in parts[1:]:
            kind, size = op[0], int(op[1:])
            if kind == "d":
                slot = ((x & 0xFFFFFFFFFF) * np.uint64(0x9E3779B97F4A7C15)) >> (
                    64 - size
                )
            elif kind == "c":
                slot = (word >> 8) & 65535
            else:
                assert kind in ("h", "r")
                key = word if kind == "h" else word & 0xFFFFFF
                slot = (key * np.uint32(0x9E3779B9)) >> (32 - size)
            out += extra[offset : offset + (1 << size)][slot]
            offset += 1 << size
        assert offset == len(extra)
        return out

    return score


def evaluate(layout, spec, raw):
    n, body, take, ends, edge_ptr, w, ptr = layout
    score = lookup(spec, raw)
    edge = np.add.reduceat(score(ends), edge_ptr, dtype=np.int64)
    inner = np.add.reduceat(score(w), ptr, dtype=np.int64)
    num = inner * body
    return np.clip((edge + np.sign(num) * (np.abs(num) // take) + 32) // 64, 1, n)


def cases():
    labels, texts = [], []
    for groups in (
        [(g, p) for _, g in DEV for p in inputs(g)],
        [(f"fifth_{g}", input_file(g)) for g in FIFTH],
        [(f"sixth_{g}", path(g)) for g in SIXTH],
    ):
        for g, p in groups:
            strings = json.loads(p.read_bytes())
            labels.extend([g] * len(strings))
            texts.extend(strings)
    assert len(texts) == 25621
    return np.array(labels), texts


def screen(folder, keys, ids):
    labels, texts = cases()
    mask = np.array(
        [len(t.encode()) > 128 and len(set(t.encode())) > 10 for t in texts]
    )
    names = labels[mask]
    layout = recount.plan(texts)
    size = layout[0]
    groups = {g: (names == g) & (size > 512) for g in dict.fromkeys(names)}
    groups = {g: m for g, m in groups.items() if m.sum() >= 20}
    groups["129-512"] = size <= 512
    groups["513-4096"] = (size > 512) & (size <= 4096)
    groups["4097+"] = size > 4096
    rows = []
    for i in ids:
        splits = [
            LAB / f"{tag}/{i}.npz" for tag in ("validation", "scored", "followup")
        ]

        y = np.concatenate([np.load(p)["y"] for p in splits])[mask]
        for key in keys:
            raw = load(i, folder, key)
            guess = evaluate(layout, key, raw)
            if key == "p16+h16" and folder == "long":
                old = np.load(splits[-1])["pair"]
                sel = mask[-len(old) :]
                large = size[-int(sel.sum()) :] > 512
                np.testing.assert_array_equal(
                    guess[-int(sel.sum()) :][large], old[sel][large]
                )
            for g, m in groups.items():
                delta = guess[m] - y[m]
                total = int(y[m].sum())
                rows.append(
                    {
                        "method": key,
                        "profile": i,
                        "group": g,
                        "n": int(m.sum()),
                        "kib": len(raw) // 1024,
                        "tokens": total,
                        "absolute": int(abs(delta).sum()),
                        "signed": int(delta.sum()),
                        "wape": round(100 * float(abs(delta).sum()) / total, 5),
                        "under": max(0, int(-delta.min())),
                        "over": max(0, int(delta.max())),
                    }
                )
    for key in keys:
        print(
            key,
            *(
                f"{g} {max(r['wape'] for r in rows if r['method'] == key and r['group'] == g):.2f}"
                for g in groups
            ),
        )
    csv_out("plain-" + folder + ".csv", rows, LAB)


def summary():
    """Report all screened candidates, separately from the seventh draw."""
    rows = []
    for folder, specs, count in (
        ("plain", SPECS, 4),
        ("smaller", SMALLER, 4),
        ("plainfull", FULL, 19),
        ("long", ("p16+h16",), 19),
    ):
        with (LAB / f"plain-{folder}.csv").open(newline="") as f:
            tests = list(csv.DictReader(f))
        assert {x["method"] for x in tests} == set(specs)
        for key in specs:
            parts = [x for x in tests if x["method"] == key]
            groups = [x for x in parts if x["group"] not in LENGTHS]
            assert len(groups) == count * 13
            assert len({(r["group"], r["profile"]) for r in groups}) == len(groups)
            worst = max(groups, key=lambda r: float(r["wape"]))
            by_size = {}
            for length in LENGTHS:
                values = [float(r["wape"]) for r in parts if r["group"] == length]
                assert len(values) == count
                by_size[f"worst_{length}"] = max(values)
            rows.append(
                dict(
                    stage=folder,
                    method=key,
                    kib=int(worst["kib"]),
                    profiles=count,
                    cells=len(groups),
                    within5=sum(
                        20 * int(r["absolute"]) <= int(r["tokens"]) for r in groups
                    ),
                    median_wape=round(median(float(r["wape"]) for r in groups), 5),
                    worst_wape=worst["wape"],
                    group=worst["group"],
                    profile=worst["profile"],
                    **by_size,
                )
            )
    csv_out("plain_development.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("keys", nargs="*")
    parser.add_argument("--ids", nargs="+", type=int, default=PILOT)
    if not __debug__:
        raise RuntimeError("Use checks")
    a = parser.parse_args()
    if a.folder == "summary":
        summary()
    else:
        keys = {
            "plain": SPECS,
            "smaller": SMALLER,
            "plainfull": FULL,
            "long": ("p16+h16",),
        }
        screen(a.folder, a.keys or keys[a.folder], a.ids)
