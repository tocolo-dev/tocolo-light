"""Check each new stand-alone scorer before opening draw seven, then compare."""

import argparse
import json

import energy
import numpy as np
import recount
import stand
import stand_inputs as inputs
import stand_screen as screen
from build import PIN, digest
from cache_lab import HERE, LAB, csv_out, json_out
from evaluate import verify
from labels import EXACT, model, oracle
from report import stats
from study import Study
from transfer import GROUPS as PRIOR
from transfer import path as prior_file

ROOT = LAB / "standalone"
STUDY = Study(
    ROOT,
    stand.EXE,
    inputs.GROUPS,
    stand.METHODS,
    inputs.path,
    ("compact", "segmented", *stand.SIZES, "bytes4"),
    isolated=96,
    repeat=1,
)


def signature():
    verify()
    stand.assemble(True)
    return {
        "reference": PIN,
        "binary": digest(stand.EXE),
        "methods": list(STUDY.methods),
        "groups": list(STUDY.groups),
        "files": [digest(inputs.path(g)) for g in STUDY.groups],
        "keys": [digest(inputs.path(g, True)) for g in STUDY.groups],
        "packs": digest(HERE / "plain_packs.json"),
        "compact": digest(HERE / "compact_packs.json"),
        "segmented": digest(HERE.parent / "climb/segment_packs.json"),
    }


def plan(texts):
    # Exclude possible run overrides only from the independent integer replay.
    # All records stay in the accuracy and timing comparisons.
    b = [s.encode() for s in texts]
    ordinary = np.array([len(set(x)) > 10 for x in b])
    size = np.array(list(map(len, b)))
    short = ordinary & (size <= 128)
    large = ordinary & (size > 128)
    geometry = recount.plan(texts)
    windows = np.concatenate(
        [
            np.ndarray((len(x),), "<u8", b"\xff\xff" + x + b"\xff" * 7, strides=(1,))
            for x, keep in zip(b, short, strict=True)
            if keep
        ]
    )
    ptr = np.cumsum([0, *size[short]])[:-1]
    print(
        "independent windows",
        int(short.sum()),
        int(large.sum()),
        "sampled",
        int(np.sum(geometry[1] != geometry[2])),
        flush=True,
    )
    return size, short, large, geometry, windows, ptr


def independent(plan, i, key, result):
    n, short, large, geometry, windows, ptr = plan
    raw = (stand.PACKS / stand.filename(i, key)).read_bytes()[8:]
    spec = stand.spec(key)
    both = np.add.reduceat(screen.lookup(spec, raw)(windows), ptr, dtype=np.int64)
    tiny = np.clip((both + 128) // 128, 1, n[short])
    np.testing.assert_array_equal(result[short], tiny, err_msg=f"{i} {key} short")
    np.testing.assert_array_equal(
        result[large], screen.evaluate(geometry, spec, raw), err_msg=f"{i} {key} long"
    )


def synthetic():
    # Exercise tails, both sampling transitions, UTF-8 boundaries and run paths.
    seed = ("abcdefghijk LMNOPQRSTU! 123 🙂 中文 हिंदी " * 4096).encode()
    for n in (
        *range(162),
        *range(4080, 4120),
        *range(32758, 32778),
        *range(131062, 131082),
    ):
        t = seed[:n].decode("utf-8", "ignore")
        yield t + "!" * (n - len(t.encode()))
    for n in (1, 2, 7, 8, 15, 16, 32, 63, 64, 65, 127, 128, 129, 512, 513, 9100):
        for atom in (" ", "1", "a", "\0", "中", "😀"):
            yield atom * n


def check():
    verify()
    stand.assemble(True)
    files = [prior_file(g) for g in PRIOR]
    artificial = LAB / "synthetic/plain.json"
    json_out(artificial, list(synthetic()))
    files.append(artificial)
    texts = [s for p in files for s in json.loads(p.read_bytes())]
    geometry = plan(texts)
    n = geometry[0]
    for i in EXACT:
        with np.load(LAB / f"followup/{i}.npz") as previous:
            keep = n[: len(previous["y"])] > 512
            pairs = previous["pair"][keep]
        for k in stand.SIZES:
            with energy.worker(str(stand.EXE), files, f"check-{k}:{model(i)}") as (
                _,
                count,
                cmd,
            ):
                assert count == len(n)
                result = np.asarray(cmd(k, 0))
            independent(geometry, i, k, result)
            if k == "plain128":
                np.testing.assert_array_equal(result[: len(keep)][keep], pairs)
            assert np.all((result <= n) & (result >= (n > 0)))
        print("verified", i, len(n), flush=True)


def score():
    spec = signature()
    manifest = ROOT / "manifest.json"
    if manifest.exists():
        assert json.loads(manifest.read_bytes()) == spec
    else:
        json_out(manifest, spec)
    files = [inputs.path(g) for g in STUDY.groups]
    blocks = [json.loads(p.read_bytes()) for p in files]
    edges = np.cumsum([0, *map(len, blocks)])
    texts = [t for block in blocks for t in block]
    layout = plan(texts)
    n = layout[0]
    assert len(n) == 3026
    for g, a, b in zip(STUDY.groups, edges[:-1], edges[1:], strict=True):
        assert np.all((n[a:b] > 512) == (g in inputs.LARGE))
    for i in EXACT:
        result = ROOT / f"{i}.npz"
        if result.exists():
            with np.load(result) as raw:
                data = dict(raw)
        else:
            teacher = oracle(i)
            y = np.array([teacher(t) for t in texts], np.int64)
            del teacher
            data = dict(y=y, edges=edges, **STUDY.predict(files, i))
        np.testing.assert_array_equal(data["edges"], edges)
        np.testing.assert_array_equal(data["y"], data["regular"])
        np.testing.assert_array_equal((n + 3) // 4, data["bytes4"])
        for k in stand.SIZES:
            independent(layout, i, k, data[k])
        if not result.exists():
            np.savez(result, **data)
        print("verified", i, len(n), flush=True)
    errors()


def errors():
    STUDY.errors()
    rows, extremes = [], []
    for g in STUDY.groups:
        texts = json.loads(inputs.path(g).read_bytes())
        sources = np.array(
            [x[0] for x in json.loads(inputs.path(g, True).read_bytes())]
        )
        blocks = [STUDY.answers(i, g) for i in EXACT]
        y = np.stack([b["y"] for b in blocks])
        for k in STUDY.comparisons:
            z = np.stack([b[k] for b in blocks])
            delta = z - y
            # Preserve only the source category and magnitudes of the worst
            # misses, never a text, source record ID or file name.
            for direction, pos in (("under", delta.argmin()), ("over", delta.argmax())):
                a, b = np.unravel_index(pos, y.shape)
                extremes.append(
                    {
                        "group": g,
                        "method": k,
                        "direction": direction,
                        "source": sources[b],
                        "profile": EXACT[a],
                        "size": len(texts[b].encode()),
                        "truth": y[a, b],
                        "estimate": z[a, b],
                        "compact": blocks[a]["compact"][b],
                        "segmented": blocks[a]["segmented"][b],
                    }
                )
            for src in sorted(set(sources)):
                ix = sources == src
                rows.append(
                    dict(
                        group=g,
                        source=src,
                        n=int(ix.sum()),
                        method=k,
                        **stats(y[:, ix], z[:, ix]),
                    )
                )
    csv_out("standalone_sources.csv", rows)
    csv_out("standalone_extremes.csv", extremes)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("check", "score", "first", "isolated", "report"))
    if not __debug__:
        raise RuntimeError("Use checks")
    op = ap.parse_args().op
    if op == "check":
        check()
    elif op == "score":
        score()
    elif op == "report":
        spec = signature()
        assert spec == json.loads((ROOT / "manifest.json").read_bytes())
        errors()
        STUDY.run(False, True, spec)
        STUDY.run(True, True, spec)
    else:
        STUDY.run(op == "isolated", False, signature())
