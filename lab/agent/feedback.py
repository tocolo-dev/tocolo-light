"""Predict each addition before using its completed raw prompt count."""

import argparse
import io
import subprocess

import family_truth
import numpy as np
import risk
import search_eval
import search_truth
import tail_eval
import tail_fit
import tail_labels
import tail_screen
from adapt_inputs import read
from build import digest
from cache_lab import csv_out
from labels import EXACT
from residual_cases import pin
from traces import HERE, REPORT, ROOT

OUTPUT = REPORT / "feedback"
FOLDER = ROOT / "feedback"
EXE = FOLDER / "feedback"
CODE = HERE / "feedback.rs"
PINS = HERE / "feedback.json"
RULES = ("none", "updates", "no_prior", "freeze2", "extra32", "jump500")
Q = 1 << 24
PANELS = ("coding", "short", "web", "web2")
P = 1024


def build():
    FOLDER.mkdir(exist_ok=True)
    flags = ["rustc", "--edition=2024", "-Dwarnings", CODE]
    test = FOLDER / "test"
    subprocess.run([*flags, "--test", "-o", test], check=True)
    subprocess.run([test], check=True)
    subprocess.run([*flags, "-O", "-o", EXE], check=True)


def sensors(panel, k, i, choice):
    if panel in ("coding", "short"):
        name = "short_" + k if panel == "short" else k
        d = read(family_truth.BASE / name / f"predictions-{i}.json")["counts"]
        y = family_truth.labels(name, i)
        np.testing.assert_array_equal(d["regular"], y)
        out = {"rolling": d["dual_roll"], "bytes": d["bytes_add"]}
        if panel == "coding":
            data = read(tail_screen.ROOT / name / f"output-{i}.json")["values"]
            assert out["rolling"] == data[tail_fit.CONTROL]["delta"]
            out["extra"] = data[choice]["delta"]
    elif panel == "web":
        y, d = search_eval.data(k, i)
        out = {"rolling": d["dual_roll"], "bytes": d["bytes_add"]}
    else:
        assert panel == "web2"
        y = tail_labels.targets(k, i)
        d = read(tail_eval.path(k, i))
        np.testing.assert_array_equal(d["known"]["regular"], y)
        out = {
            name: d["values"][v]["delta"]
            for name, v in [
                ("rolling", tail_fit.CONTROL),
                ("bytes", "bytes4"),
                ("extra", choice),
            ]
        }
    return y, out


def inputs(panel, k):
    choice = tail_screen.check()
    sources = [sensors(panel, k, i, choice) for i in EXACT]
    y = np.stack([v for v, _ in sources])
    assert (np.diff(y) > 0).all() and y.max() < 10_000_000
    for key in sources[0][1]:
        x = np.stack([d[key] for _, d in sources])
        assert x.shape == y.shape and 0 < x.min() <= x.max() < 10_000_000
        np.testing.assert_array_equal(x[:, :, 0], y[:, :, 0])
        yield key, y, x


def evaluate(y, x, key):
    n = y.shape[-1]
    meta = np.full((*x.shape[:-1], 1), int(key == "bytes"))
    pairs = np.stack([x, y], axis=-1).reshape((*x.shape[:-1], n * 2))
    data = np.concatenate([meta, pairs], axis=-1).reshape(-1, n * 2 + 1)
    buffer = io.BytesIO()
    np.savetxt(buffer, data, fmt="%d")
    result = subprocess.check_output([EXE], input=buffer.getvalue())
    observed = np.fromstring(result, sep=" ", dtype=np.int64).reshape(
        (*x.shape[:-1], n - 1, len(RULES))
    )
    delta = np.diff(x)
    # Column j of inputs x and y is known BEFORE forecasting j+1.
    t = np.arange(n - 1)
    a = x[:, :, :-1] - x[:, :, :1]
    b = y[:, :, :-1] - y[:, :, :1]
    lo, hi = (Q // 2, 2 * Q) if key == "bytes" else (7 * Q // 8, 9 * Q // 8)
    for j, r in enumerate(RULES):
        prior = 0 if r == "no_prior" else P
        elapsed = a
        reported = b
        if r == "freeze2":
            elapsed = a[:, :, t.clip(max=2)]
            reported = b[:, :, t.clip(max=2)]
        if r == "extra32":
            reported = b + 32 * t
        if r == "jump500":
            reported = b + 500 * (t >= 2)
        denom = np.maximum(elapsed + prior, 1)
        gain = ((Q * (reported + prior) + denom // 2) // denom).clip(lo, hi)
        gain[(elapsed <= 0) | (reported <= 0)] = Q
        if r == "none":
            gain.fill(Q)
        forecast = (delta * gain + Q // 2) // Q
        np.testing.assert_array_equal(
            forecast, observed[:, :, :, j], err_msg=f"{key}/{r}"
        )
        np.testing.assert_array_equal(forecast[:, :, 0], delta[:, :, 0])
    return observed


def measure(params, metric, a, b):
    def group(v):
        return v.sum(axis=(0, 2))

    truth = group(a)
    errors = group(abs(a[:, :, :, None] - b))
    draws = np.random.default_rng(7656).integers(0, len(truth), (10000, len(truth)))
    mass = truth[draws].sum(axis=1)
    total = int(truth.sum())
    for j, r in enumerate(RULES):
        pred = b[:, :, :, j]
        d = pred - a
        pp = 100 * (errors[:, j] - errors[:, 0])[draws].sum(axis=1) / mass
        lo, hi = np.quantile(pp, [0.025, 0.975])
        per = 100 * abs(d).sum(axis=(1, 2)) / a.sum(axis=(1, 2))
        yield {
            **params,
            "metric": metric,
            "rule": r,
            "observations": int(a.size),
            "tokens": total,
            "abs_error": int(abs(d).sum()),
            "wape": round(100 * int(abs(d).sum()) / total, 6),
            "bias": round(100 * int(d.sum()) / total, 6),
            "worst_profile": EXACT[int(per.argmax())],
            "worst_wape": round(float(per.max()), 6),
            "under10": int((10 * pred < 9 * a).sum()),
            "over10": int((10 * pred > 11 * a).sum()),
            "worst": int((-d).max(initial=0)),
            "under512": int((d <= -512).sum()),
            "change_pp": round(
                100 * int((errors[:, j] - errors[:, 0]).sum()) / total, 6
            ),
            "low": round(float(lo), 6),
            "high": round(float(hi), 6),
        }


def decisions(params, y, b):
    for j, r in enumerate(RULES):
        if r not in ("none", "updates", "freeze2"):
            continue
        # Compare against the same available baseline for each variant.
        # If feedback stops after the second turn, retain the last raw
        # total there and accumulate estimated changes from that point.
        for early_stop in (False, True):
            if (early_stop and r == "updates") or (not early_stop and r == "freeze2"):
                continue
            p = y[:, :, :-1] + b[:, :, :, j]
            if early_stop:
                p[:, :, 2:] = y[:, :, 2:3] + np.cumsum(b[:, :, 2:, j], axis=2)
            for reserve in (0, 1, 2, 5):
                values = []
                for cap in risk.LIMITS:
                    valid = y[:, :, :-1] <= cap
                    values.append(
                        risk.decisions(y[:, :, 1:][valid], p[valid], cap, reserve)
                    )
                yield {
                    **params,
                    "rule": r,
                    "reports": "two" if early_stop else "every",
                    "reserve": reserve,
                    **{
                        key: (max if key == "largest_missed_tokens" else sum)(
                            a[key] for a in values
                        )
                        for key in values[0]
                    },
                }


def main(rebuild):
    if rebuild:
        build()
    assert search_eval.pins() == read(search_eval.PINS)
    assert tail_eval.manifest() == read(tail_eval.PINS)
    assert family_truth.meta() == read(family_truth.PINS)
    markers = {
        "protocol": digest(HERE / "FEEDBACK.md"),
        "source": digest(CODE),
        "worker": digest(EXE),
        "family": digest(family_truth.PINS),
        "web": digest(search_truth.PINS),
        "web2": digest(tail_eval.PINS),
        "choice": digest(tail_labels.CHOICE),
    }
    errors, risks = [], []
    forecasts = 0
    for panel in PANELS:
        for key in ("records", "plain"):
            for model, y, x in inputs(panel, key):
                params = {"panel": panel, "format": key, "model": model}
                b = evaluate(y, x, model)
                forecasts += b.size
                a = np.diff(y)
                for metric, actual, estimated in (
                    ("delta", a, b),
                    ("later", a[:, :, 2:], b[:, :, 2:]),
                    ("net", a.sum(axis=2, keepdims=True), b.sum(axis=2, keepdims=True)),
                ):
                    errors.extend(measure(params, metric, actual, estimated))
                risks.extend(decisions(params, y, b))
        print(panel, forecasts, "predictions checked", flush=True)
    pin(PINS, dict(markers, forecasts=forecasts))
    csv_out("errors.csv", errors, OUTPUT)
    csv_out("budgets.csv", risks, OUTPUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=("check", "report"))
    if not __debug__:
        raise RuntimeError("Enable checks")
    main(parser.parse_args().op == "check")
