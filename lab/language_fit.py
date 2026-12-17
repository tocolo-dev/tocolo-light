"""Broader calibration and paired alignments. This code never loads evaluation data."""

import argparse
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stride_fit
from boundary_count import EXACT, build
from boundary_fit import (
    GROUPS,
    MODELS,
    PAIR_COUNT,
    centered,
    features,
    fit,
    model_data,
    pack_trigrams,
    prior,
    quantize,
    solve,
    windows,
    write,
)
from boundary_labels import OUT, PROFILES_USED
from boundary_profiles import OTHER, mask_loader, verify
from energy import digest, put
from profiles import PROFILES, ROOT
from v2_fit import INPUTS, LAB, weights

EXTRA = LAB / "sentences6"
DATA = OUT / "language"
PINNED = {
    "texts.jsonl": "f18c1141648818b04e650760cdea2676772a7bcf720fa2c720a6805cd95d54ef",
    "groups.json": "34d5e3e0ebaffbd0200356e04147dbe344f780075d940e25145d7671c5844ef3",
    "labels.tsv": "35a08ebfe579e25f08b9683b1fb455fcf649862e3a987a404f1adbccbc3c226e",
}


@dataclass(frozen=True)
class Calibration:
    folder: Path
    output: Path
    digests: dict[str, str]
    kind: str


SENTENCES = Calibration(EXTRA, DATA, PINNED, "sentence")


def source(spec=SENTENCES):
    folder = spec.folder
    for name, expected in spec.digests.items():
        assert digest(folder / name) == expected, name
    assert digest(folder / "methods.tsv") == INPUTS["methods.tsv"]
    with (folder / "texts.jsonl").open() as stream:
        texts = [json.loads(line).encode() for line in stream]
    y = np.loadtxt(folder / "labels.tsv", dtype=np.float32)
    groups = json.loads((folder / "groups.json").read_bytes())
    assert len(groups) == len(texts) and y.shape == (len(groups), len(PROFILES))
    assert all(row[:2] == [folder.name, spec.kind] for row in groups)
    importance = weights(y, np.asarray([row[1] for row in groups])) ** 0.9
    return texts, y, importance


def spans(spec=SENTENCES):
    exe = build()
    texts, y, _ = source(spec)
    n = np.array(list(map(len, texts)), dtype=np.int32)
    methods = (spec.folder / "methods.tsv").read_text().splitlines()
    coverage = {}
    spec.output.mkdir(parents=True, exist_ok=True)
    for i in EXACT:
        family, model, _ = PROFILES[i]
        path = spec.output / f"{family}.starts"
        with path.open("wb") as out:
            result = subprocess.run(
                [
                    exe,
                    "spans",
                    model,
                    ROOT / "target/assets",
                    spec.folder / "texts.jsonl",
                ],
                stdout=out,
                stderr=subprocess.PIPE,
                check=True,
            )
        assert result.stderr.decode().strip() == methods[i].split("\t")[-1]
        valid = verify(np.fromfile(path, "u1"), n, y[:, i])
        coverage[family] = {
            "sha256": digest(path),
            "covered": int(valid.sum()),
            "total": len(n),
        }
        print(family, int(valid.sum()), len(n), flush=True)
    put(spec.output / "coverage.json", json.dumps(coverage, sort_keys=True).encode())


def augmented():
    return extend(model_data(), mask_loader(), SENTENCES)


def extend(data, previous, spec):
    texts, y, wt = data
    split = len(texts)
    more, labels, importance = source(spec)
    coverage = json.loads((spec.output / "coverage.json").read_bytes())

    def masks(i, lengths, truth):
        family = PROFILES[i][0]
        path = spec.output / f"{family}.starts"
        assert digest(path) == coverage[family]["sha256"]
        extra = np.fromfile(path, "u1")
        valid = verify(extra, lengths[split:], truth[split:])
        base, known = previous(i, lengths[:split], truth[:split])
        mask = np.concatenate([base[:-1], extra, np.zeros(1, np.float32)])
        return mask, np.concatenate([known, valid])

    return (
        texts + more,
        np.vstack([y, labels]),
        np.concatenate([wt, importance]),
    ), masks


def phases(texts):
    # Use each byte as the start of a pair exactly once. The second
    # alignment always omits the guaranteed start of the first token.
    even, n, ptr = windows(texts, 2)
    odd, _, p = windows([t[1:] for t in texts], 2)
    present = n > 1
    first = p[:-1][present]
    prev = np.fromiter((t[0] for t in texts if len(t) > 1), np.uint32)
    odd[first] = (odd[first] & 0xFFFFFF00) | prev
    return np.concatenate([even, odd]), n, np.concatenate([ptr, p[1:] + ptr[-1]])


def aligned_labels(starts, n, ptr):
    even = ptr[: len(n) + 1]
    odd = ptr[len(n) :] - even[-1]
    # Drop the first boundary of each document. Preserve the trailing
    # sentinel and ensure that empty odd phases cannot contribute.
    keep = np.ones(len(starts), bool)
    keep[n.cumsum() - n] = False
    a = centered(starts, n, even, 2)
    b = centered(starts[keep], n - 1, odd, 2)
    return tuple(np.concatenate([x, y]) for x, y in zip(a, b, strict=True))


def dual(
    data, masks, check, corrected, prefix="dual", *, groups=(PROFILES_USED, OTHER)
):
    texts, truth, weights = data
    which = "corrected" if corrected else "direct"
    config = MODELS[which]
    words, n, ptr = phases(texts)
    x, keys, tags, triples = features(words, ptr, config)
    del words
    width = (1 << config.bits) if config.bits else 0
    w = np.tile(weights, 2) * np.float32(2**-0.5)
    x.data *= w.repeat(np.diff(x.indptr))
    penalty = np.repeat(
        np.array([0.3, 0.9, 1.2, 1.5], np.float32),
        [GROUPS, PAIR_COUNT, len(triples), width],
    )
    for group in groups:
        init = np.zeros((x.shape[1], len(group)), np.float32)
        for j, i in enumerate(group):
            if masks is None:
                continue
            mask, valid = masks(i, n, truth[:, i])
            if not valid.any():
                continue
            labels = aligned_labels(mask, n, ptr)
            current = keys
            if not valid.all():
                good = np.tile(valid, 2).repeat(np.diff(ptr))
                current = tuple(k[good] if k is not None else None for k in keys)
                labels = tuple(v[good] for v in labels)
            init[:, j] = prior(current, labels, width, len(triples))
        target = truth[:, group]
        y = np.vstack([target, target - 1]) * w[:, None]
        coeff = init + solve(x, y - x @ init, penalty)
        for i, column in zip(group, coeff.T, strict=True):
            raw = pack_trigrams(quantize(column, tags, triples))
            write(prefix + "-" + which, PROFILES[i][0], raw, check)


def train(name, check):
    data, masks = augmented()
    if name == "stride":
        stride_fit.train(check, data=data, source=masks, name="wide-stride")
    elif name.startswith("dual"):
        dual(data, masks, check, name == "dual-corrected")
    else:
        texts, y, weights = data
        for group in (PROFILES_USED, OTHER):
            tables = fit(MODELS[name], texts, y[:, group].copy(), weights, group, masks)
            for i, blob in zip(group, tables, strict=True):
                write("wide-" + name, PROFILES[i][0], pack_trigrams(blob), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "tasks",
        nargs="+",
        choices=(
            "spans",
            "direct",
            "corrected",
            "dual-direct",
            "dual-corrected",
            "stride",
        ),
    )
    cli.add_argument("--check", action="store_true")
    opts = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for task in opts.tasks:
        if task == "spans":
            spans()
        else:
            train(task, opts.check)
