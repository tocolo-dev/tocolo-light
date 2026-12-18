"""Learn tiny register prices on the original Fast calibration alone."""

import argparse
import json
from functools import cache

import machine_fit
import numpy as np
import policy_benchmark as policy
from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import export
from energy import digest, put
from profiles import PROFILES, ROOT

DIR = OUT / "density"
PARAMETERS = ROOT / "lab/density_parameters.json"
WIDTH = 16


def table(i):
    return DIR / f"rates-{PROFILES[i][0]}.bin"


@cache
def fixed(i):
    name = PROFILES[i][0]
    file = OUT / f"machine-corrected-{name}.bin"
    assert (
        digest(file)
        == json.loads(policy.FROZEN.read_bytes())["parameters"][name]["corrected.bin"]
    )
    data = np.memmap(file, mode="r", dtype="u1")
    assert len(data) == (1 << 24) + (1 << 20)
    return data[: 1 << 24], data[1 << 24 :].view("i1")


def windows(texts):
    """Return complete, aligned blocks with real left and right neighbors."""
    lengths = np.array(list(map(len, texts)), np.int64)
    n = np.maximum(lengths - 3, 0) // WIDTH
    first = np.cumsum(lengths) - lengths
    span = np.cumsum(n) - n
    offsets = np.repeat(first + 1 - WIDTH * span, n) + WIDTH * np.arange(n.sum())
    data = np.frombuffer(b"".join(texts), dtype="u1")
    return data[offsets[:, None] + np.arange(WIDTH + 2)]


def design(chunks):
    """Three sets of 16 prices. A repeat uses just its own high nibble."""
    body = chunks[:, 1:-1]
    repeat = body == chunks[:, :-2]
    high = (body >> 4) + 32 * repeat
    low = 16 + (body & 15)
    row = 48 * np.arange(len(chunks))[:, None]
    ids = np.concatenate([(row + high).ravel(), (row + low)[~repeat]])
    return np.bincount(ids, minlength=len(chunks) * 48).reshape(-1, 48)


def response(chunks, families):
    """The exact fixed-point Fast score, without endpoints, rounding or extrapolation."""
    words = chunks[:, :-2].copy().view("<u2").astype(np.uint32)
    words |= chunks[:, 2:].copy().view("<u2").astype(np.uint32) << 16
    address = words & 0xFFFFFF
    context = (words * np.uint32(0x9E3779B9)) >> 12
    t = np.empty((len(chunks), len(families)), dtype=np.int64)
    for column, i in enumerate(families):
        base, delta = fixed(i)
        values = (
            base[address].astype(np.int16) - 64 + delta[context].astype(np.int16) * 2
        )
        t[:, column] = values.sum(1)
    return t


def quantize(gram, target):
    """Ridge fit followed by exact integer coordinate improvements."""
    # Coefficients for the ordinary high and low terms must add without overflow.
    top = np.array([63] * 32 + [127] * 16)
    theta = np.linalg.solve(gram.astype(np.float64), target)
    q = np.clip(np.rint(theta), -top, top).astype(np.int64)
    for _ in range(64):
        changed = False
        for j in range(len(q)):
            # Keep an exact tie at the current value.
            step = int(target[j] - gram[j] @ q)
            diag = int(gram[j, j])
            diff = (2 * abs(step) + diag - 1) // (2 * diag)
            candidate = int(q[j]) + (diff if step > 0 else -diff)
            value = min(int(top[j]), max(-int(top[j]), candidate))
            changed |= value != q[j]
            q[j] = value
        if not changed:
            break
    return q.astype("i1")


def fit(check):
    (texts, truth, _), _ = machine_fit.data()
    assert len(texts) == len(truth) == 894014
    gram = np.eye(48, dtype=np.int64) * 64
    cross = np.zeros((48, len(EXACT)), np.int64)
    total = 0
    for start in range(0, len(texts), 8192):
        blocks = windows(texts[start : start + 8192])
        if not len(blocks):
            continue
        # Products and per-chunk sums of these small integers fit in
        # the 53-bit mantissa. Check before adding to the integer fit.
        x = design(blocks).astype(np.float64)
        y = response(blocks, EXACT)
        assert (x[:, :16] + x[:, 32:]).sum() == len(blocks) * WIDTH
        assert (x[:, :16].sum(1) == x[:, 16:32].sum(1)).all()
        a = x.T @ x
        b = x.T @ y
        assert (a == np.rint(a)).all() and (b == np.rint(b)).all()
        gram += a.astype(np.int64)
        cross += b.astype(np.int64)
        total += len(x)
    trained = {}
    for i, col in zip(EXACT, cross.T, strict=True):
        values = quantize(gram, col)
        payload = values.tobytes()
        assert len(payload) == 48
        if check:
            assert table(i).read_bytes() == payload
        else:
            put(table(i), payload)
        trained[PROFILES[i][0]] = digest(table(i))
    print(total, "complete training blocks,", len(trained), "families")
    export(
        PARAMETERS,
        {
            "blocks": total,
            "rows": len(texts),
            "calibration": digest(ROOT / "lab/machine_fit.py"),
            "source": digest(ROOT / "lab/density_fit.py"),
            "controls": digest(policy.FROZEN),
            "parameters": trained,
        },
        check,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    if not __debug__:
        raise RuntimeError("Run with validation enabled")
    DIR.mkdir(exist_ok=True)
    fit(cli.parse_args().check)
