"""Compare estimates to independent labels. Keep requests paired across renderings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import packet
import packet_time
import pair_check
import recheck_cases as cases
import recheck_truth as labels
import trial_source
from adapt_inputs import read
from build import digest
from cache_lab import csv_out
from labels import EXACT
from residual_cases import pin
from sampling_probe import metrics
from web_screen import moments

BASE = packet.WORK / "accuracy"
CONTROLS = ("regular", "sampled", "bytes4", "chars4")


def layout_names(panel):
    labels.open_set(panel)
    if panel == "validation":
        return (*CONTROLS, *packet_time.METHODS)
    choice = read(labels.CHOICE)["selected"]
    return tuple(dict.fromkeys((*CONTROLS, "before", "after", "calibrated", choice)))


def score(i, folder, panel):
    file = folder / "text.json"
    if panel != "validation":
        binary = folder / "text.bin"
        # A locked test compares just the selected scorer and controls.
        # Verify the compiled selection against direct, per-position division.
        before, after, selected = (
            pair_check.values(trial_source.EXE, [file], i, k)
            for k in ("before", "after", "chosen")
        )
        np.testing.assert_array_equal(before, after)
        old = trial_source.recipes()["before"]
        np.testing.assert_array_equal(before, trial_source.direct(i, binary, old))
        ref = {"fit": packet.PACK, "layout": "calibrated"}
        calibrated = pair_check.values(packet.EXE, [file], i, "calibrated")
        np.testing.assert_array_equal(calibrated, trial_source.direct(i, binary, ref))
        np.testing.assert_array_equal(
            selected, trial_source.direct(i, binary, trial_source.choice())
        )
        return np.column_stack([before, after, calibrated, selected])
    raw = packet.verify(i, [folder / "text.bin"])
    before = pair_check.values(packet.EXE, [file], i, "before")
    after = pair_check.values(packet.EXE, [file], i, "after")
    np.testing.assert_array_equal(before, after)
    return np.column_stack([before, after, raw])


def dest(panel, f):
    return BASE / panel / (f + ".npy")


def generate(panel, jobs):
    assert read(packet.CHECK) == packet.signature()
    if panel != "validation":
        trial_source.verified()
    out = BASE / panel
    out.mkdir(exist_ok=True, parents=True)
    names = layout_names(panel)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for f in cases.FORMATS:
            path = labels.folder(panel, f)
            meta = read(labels.BASE / panel / "reference.json")["data"][f]
            for key in ("text.bin", "text.json"):
                assert digest(path / key) == meta[key]
            y = labels.counts(panel, f)
            sampled = labels.counts(panel, f, "sampled")
            lengths = np.array(
                [
                    [(len(s.encode()) + 3) // 4, (len(s) + 3) // 4]
                    for s in labels.texts(panel, f)
                ]
            )
            controls = [y, sampled, *[np.broadcast_to(v, y.shape) for v in lengths.T]]
            values = np.stack(
                list(pool.map(partial(score, folder=path, panel=panel), EXACT))
            )
            methods = (
                packet.METHODS
                if panel == "validation"
                else ("before", "after", "calibrated", "chosen")
            )
            assert values.shape == (*y.shape, len(methods))
            a = np.stack(
                [
                    *controls,
                    *[values[:, :, methods.index(k)] for k in names[len(controls) :]],
                ],
                axis=-1,
            )
            np.save(dest(panel, f), a)
            print(
                panel, f, y.size, "reference counts", len(names), "methods", flush=True
            )
    pin(out / "checks.json", signature(panel))


def signature(panel):
    return {
        **(
            {}
            if panel == "validation"
            else {"selected_build": digest(trial_source.CHECK)}
        ),
        "plan": digest(packet_time.PLAN),
        "choice": None if panel == "validation" else digest(labels.CHOICE),
        "build": digest(packet.CHECK),
        "reference": digest(labels.BASE / panel / "reference.json"),
        "methods": list(layout_names(panel)),
        "results": {f: digest(dest(panel, f)) for f in cases.FORMATS},
    }


def predictions(panel):
    assert read(BASE / panel / "checks.json") == signature(panel)
    names = layout_names(panel)
    # Keep a complete question, its two renderings and every profile together.
    a = np.stack([np.load(dest(panel, f)) for f in cases.FORMATS])
    assert (
        a.shape == (2, len(EXACT), labels.population(panel), len(names)) and a.min() > 0
    )
    data = {k: a[:, :, :, j] for j, k in enumerate(names)}
    for j, f in enumerate(cases.FORMATS):
        np.testing.assert_array_equal(data["regular"][j], labels.counts(panel, f))
        np.testing.assert_array_equal(
            data["sampled"][j], labels.counts(panel, f, "sampled")
        )
    np.testing.assert_array_equal(data["before"], data["after"])
    return data


def pooled(y, x):
    def profiles(a):
        return a.transpose(1, 0, 2).reshape(len(EXACT), -1)

    return moments(profiles(y), profiles(x))


def summary(panel):
    data = predictions(panel)
    y = data["regular"]
    combined = []
    detail = []
    for k, x in data.items():
        combined.append({"panel": panel, "method": k, **pooled(y, x)})
        for z, f in enumerate(cases.FORMATS):
            for j, i in enumerate(EXACT):
                detail.append(
                    {
                        "panel": panel,
                        "format": f,
                        "profile": i,
                        "method": k,
                        **metrics(y[z, j], x[z, j]),
                    }
                )
    return combined, detail


def weights(y, x):
    diff = (x - y).transpose(2, 0, 1).reshape(y.shape[2], -1)
    truth = y.transpose(2, 0, 1).reshape(diff.shape)
    return np.column_stack(
        [
            abs(diff).sum(axis=1),
            truth.sum(axis=1),
            (20 * abs(diff) > truth).sum(axis=1),
            (20 * diff < -truth).sum(axis=1),
            (diff <= -512).sum(axis=1),
            (10 * abs(diff) > truth).sum(axis=1),
        ]
    )


def point(a, n):
    a = a.astype(float)
    a[:, 0] *= 100 / a[:, 1]
    a[:, 2:] *= 100 / n
    return a[:, [0, 2, 3, 4, 5]]


def resample(panel, seed):
    data = predictions(panel)
    y = data["regular"]
    names = tuple(
        dict.fromkeys(
            ("before", "calibrated", read(labels.CHOICE)["selected"], "sampled")
        )
    )
    units = y.shape[2]
    rng = np.random.default_rng(seed)
    multiplicity = np.stack(
        [
            np.bincount(r, minlength=units)
            for r in rng.integers(units, size=(10000, units))
        ]
    ).astype(float)
    values = {k: weights(y, data[k]) for k in names}
    intervals = []
    for k in names[1:]:
        for ref in ("before", "calibrated"):
            if k == ref:
                continue
            actual = point(values[k].sum(axis=0, keepdims=True), y.size) - point(
                values[ref].sum(axis=0, keepdims=True), y.size
            )
            sims = point(multiplicity @ values[k], y.size) - point(
                multiplicity @ values[ref], y.size
            )
            for j, metric in enumerate(
                ("wape", "outside5_pct", "under5_pct", "under512_pct", "outside10_pct")
            ):
                lo, hi = np.quantile(sims[:, j], [0.025, 0.975])
                intervals.append(
                    {
                        "panel": panel,
                        "method": k,
                        "reference": ref,
                        "metric": metric,
                        "units": units,
                        "resamples": len(sims),
                        "difference": round(actual[0, j], 6),
                        "low": round(lo, 6),
                        "high": round(hi, 6),
                    }
                )
    return intervals


def evaluate(stage, jobs, report):
    panels = ("validation",) if stage == "validation" else labels.PANELS[1:]
    out = packet.OUTPUT / stage
    results = []
    detail = []
    uncertainty = []
    for j, panel in enumerate(panels):
        if not report:
            generate(panel, jobs)
        a, b = summary(panel)
        results.extend(a)
        detail.extend(b)
        if stage != "validation":
            uncertainty.extend(resample(panel, 64107 + j))
    csv_out("accuracy.csv", results, out)
    csv_out("profiles.csv", detail, out)
    if uncertainty:
        csv_out("intervals.csv", uncertainty, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("run", "report"))
    p.add_argument("stage", choices=("validation", "final"))
    p.add_argument("--jobs", type=int, default=1)
    a = p.parse_args()
    if not __debug__ or a.jobs < 1:
        raise RuntimeError("Enable checks and use a positive job count")
    evaluate(a.stage, a.jobs, a.op == "report")
