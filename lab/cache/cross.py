"""Exploratory interaction of the two changes after the eighth draw."""

import argparse
import json
import subprocess

import balance
import balance_inputs
import center
import numpy as np
import pair_check
import recount
import stand
import stand_inputs
import stand_run
import stand_screen
from cache_lab import HERE, LAB, csv_out, worker
from labels import EXACT

METHODS = ("pair128", "recentered", "half", "both")
EXE = LAB / "cross/target/release/climb"


def replay(study, groups):
    files = [study.path(g) for g in groups]
    texts = [t for f in files for t in json.loads(f.read_bytes())]
    layout = {cap: recount.plan(texts, limit=cap) for cap in (4096, 2048)}
    n = layout[4096][0]
    assert len(n) == len(texts) and n.min() > 512
    np.testing.assert_array_equal(n, layout[2048][0])
    for i in EXACT:
        inputs = [stand.PACKS / stand.filename(i, "plain128"), center.pack(i)]
        result = subprocess.check_output([EXE, *inputs, *files])
        pred = np.array(json.loads(result), dtype=np.int64)
        assert pred.shape == (len(n), 4)
        for col in range(4):
            cap = 4096 if col < 2 else 2048
            raw = inputs[col % 2].read_bytes()[8:]
            expected = stand_screen.evaluate(layout[cap], "p16+h16", raw)
            np.testing.assert_array_equal(expected, pred[:, col])
        np.testing.assert_array_equal(pred[n <= 2055, :2], pred[n <= 2055, 2:])
        pos = 0
        for g in groups:
            old = study.answers(i, g)
            y = old["y"]
            z = pred[pos : pos + len(y)]
            used = int((n[pos : pos + len(y)] > 2055).sum())
            pos += len(y)
            if study is stand_run.STUDY:
                np.testing.assert_array_equal(z[:, 0], old["plain128"])
            else:
                for j, k in enumerate(METHODS[:3]):
                    np.testing.assert_array_equal(z[:, j], old[k])
            assert y.min() >= 20
            yield g, y, z, used
        assert pos == len(n)


def summarize(draw, study, groups):
    data = list(replay(study, groups))
    for g in groups:
        panels = [(y, z, used) for group, y, z, used in data if group == g]
        assert len(panels) == len(EXACT)
        y = np.stack([p[0] for p in panels])
        delta = np.stack([p[1] for p in panels]) - y[:, :, None]
        assert len({p[2] for p in panels}) == 1
        for j, k in enumerate(METHODS):
            d = delta[:, :, j]
            wape = 100 * np.abs(d).sum(axis=1) / y.sum(axis=1)
            yield {
                "draw": draw,
                "group": g,
                "method": k,
                "texts": y.shape[1],
                "over2055": panels[0][2],
                "passed": int((wape <= 5).sum()),
                "worst_wape": round(float(wape.max()), 6),
                "mean_wape": round(float(wape.mean()), 6),
                "tokens": int(y.sum()),
                "absolute": int(np.abs(d).sum()),
                "wape": round(100 * int(np.abs(d).sum()) / int(y.sum()), 6),
                "signed": int(d.sum()),
                "under10": int((10 * d < -y).sum()),
                "outside5": int((20 * np.abs(d) > y).sum()),
            }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("build", "report"))
    if not __debug__:
        raise RuntimeError("Use checks")
    if ap.parse_args().op == "build":
        binary = worker("cross", (HERE / "cross.rs").read_text(), pair_check.source)
        assert binary == EXE
    else:
        center.assemble(check=True)
        csv_out(
            "cross.csv",
            [
                *summarize(7, stand_run.STUDY, stand_inputs.LARGE),
                *summarize(8, balance.STUDY, balance_inputs.LARGE),
            ],
        )
