"""Post hoc decomposition of the frozen estimator's largest held-back errors."""

from functools import cache

import numpy as np
import packet_eval
import recheck_truth as labels
import trial_source as trial
from cache_lab import csv_out
from labels import EXACT
from traces import REPORT


@cache
def pack(i, weights=None):
    t = (trial.pack(i) if weights is None else weights).read_bytes()
    assert len(t) == 131080
    a = np.frombuffer(t, dtype="u1", count=65536, offset=8).astype("i2") - 64
    h = np.frombuffer(t, dtype="i1", offset=65544)
    return a, h


@cache
def grid(windows, pairs):
    x = np.arange(1, windows + 1, dtype="u4") * 0x9E3779B9
    x = (x ^ (x >> 16)) * 0x7FEB352D
    x = (x ^ (x >> 15)) * 0x846CA68B
    starts = np.arange(windows, dtype="i8")[:, None]
    p = (starts << 16) + (x >> 16)[:, None]
    return p, 1 + starts * pairs + np.arange(pairs, dtype="i8")


def sample(data, i, *, weights=None, wider=False):
    # Reconstruct both estimates from the same per-pair scores. All
    # requested texts are long, non-uniform, and outside the run shortcuts.
    n = len(data)
    assert 4104 <= n < 1 << 25
    a, h = pack(i, weights)
    w = np.ndarray(
        ((n + 1) // 2,), dtype="<u4", buffer=b"\xff" + data + b"\xff\xff", strides=(2,)
    )
    scores = a[w & 65535] + h[(w * 0x9E3779B9) >> 16]
    windows, pairs = (1536, 8) if n >= 131072 else (256 if n >= 32768 else 128, 16)
    stride = 2 if wider and 32768 <= n < 131072 else 1
    pairs *= stride
    body = (n - 6) // 2
    take = windows * pairs
    assert body > take
    p, start = grid(windows, pairs)
    idx = start + ((body - take) * p) // (windows << 16)
    ends = int(scores[0]) + int(scores[body + 1 :].sum())
    subtotal = int(scores[idx[:, ::stride]].sum()) * body
    take //= stride
    extrapolated = abs(subtotal) // take

    def finish(s):
        return max(1, min(n, (s + 32) >> 6))

    return finish(ends + (extrapolated if subtotal >= 0 else -extrapolated)), finish(
        int(scores.sum())
    )


def diagnose(panel):
    data = packet_eval.predictions(panel)
    return decompose(panel, data, lambda name: labels.texts(panel, name), sample)


def decompose(panel, data, texts, counter):
    y, x = data["regular"], data["chosen"]
    d = x - y
    out = 20 * abs(d) > y
    mask = out.copy()
    for j in (d.argmax(), d.argmin(), (abs(d) / y).argmax()):
        mask.flat[j] = True
    scan = x.copy()
    sizes = np.zeros_like(y)
    for f, name in enumerate(packet_eval.cases.FORMATS):
        for j, text in enumerate(texts(name)):
            raw = text.encode()
            sizes[f, :, j] = len(raw)
            for k in np.flatnonzero(mask[f, :, j]):
                v, scan[f, k, j] = counter(raw, list(EXACT)[k])
                assert v == x[f, k, j]
    s = scan - y
    result = []
    for group, m in (("over5", out), ("over10", 10 * abs(d) > y)):
        v = abs(d[m])
        u = abs(s[m])
        result.append(
            {
                "panel": panel,
                "group": group,
                "n": v.size,
                "issues": int(m.any(axis=(0, 1)).sum()),
                "below128k": int((sizes[m] < 131072).sum()),
                "records": int(m[0].sum()),
                "profiles": int(m.any(axis=(0, 2)).sum()),
                "absolute": int(v.sum()),
                "full_scan_absolute": int(u.sum()),
                "closer": int((u < v).sum()),
                "within5": int((20 * u <= y[m]).sum()),
                "over10": int((10 * u > y[m]).sum()),
            }
        )
    worst = []
    for name, j in (
        ("under", d.argmin()),
        ("over", d.argmax()),
        ("relative", (abs(d) / y).argmax()),
    ):
        f, k, _ = np.unravel_index(j, d.shape)
        worst.append(
            {
                "panel": panel,
                "extreme": name,
                "format": packet_eval.cases.FORMATS[f],
                "profile": list(EXACT)[k],
                "bytes": int(sizes.flat[j]),
                "tokens": int(y.flat[j]),
                "before_delta": int(data["before"].flat[j] - y.flat[j]),
                "chosen_delta": int(d.flat[j]),
                "full_scan_delta": int(s.flat[j]),
            }
        )
    return result, worst


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    trial.verified()
    assert trial.choice() == {
        "fit": "t16p10",
        "layout": "p16q",
        "below": "calibrated",
        "threshold": 131072,
    }
    cases, extremes = [], []
    for panel in labels.PANELS[1:]:
        a, b = diagnose(panel)
        cases.extend(a)
        extremes.extend(b)
    csv_out("diagnosis.csv", cases, REPORT / "individual")
    csv_out("extremes.csv", extremes, REPORT / "individual")
