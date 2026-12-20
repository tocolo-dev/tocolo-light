"""Count each anchor boundary independently and compare with exact full Tocolo."""

import argparse
import itertools
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import adapt_worker as worker
import anchor_cases as cases
import numpy as np
from adapt_inputs import read
from build import PIN, digest, verify_export
from cache_lab import csv_out, json_out
from labels import EXACT, model, oracle
from residual_cases import pin
from traces import HERE, REPORT
from truth import ROUTES

LAB = cases.BASE
OUTPUT = REPORT / "anchor"
PINS = HERE / "anchor_truth.json"


def path(name, i):
    return LAB / name / f"labels-{i}.json"


def unseeded(name):
    return LAB / name / "inputs.json"


def pack(name):
    data = cases.episodes(name)
    json_out(unseeded(name), [[e, 0] for e in data])


def run(binary):
    with binary as (_, n, call):
        assert n == 93 and call("seed", 1) > 0 and call("advance", 1) > 0
        v = np.asarray(call("values", 0)).reshape(1 + cases.STEPS, n).T
        assert (v > 0).all()
        return v


def label(i, names):
    count = oracle(i)
    for name in names:
        inputs = read(unseeded(name))
        assert all(known == 0 for _, known in inputs)
        reference = np.array(
            [[count(x) for x in itertools.accumulate(parts)] for parts, _ in inputs]
        )
        assert (np.diff(reference) > 0).all()
        regular = run(worker.worker(i, "regular", unseeded(name)))
        np.testing.assert_array_equal(regular, reference, err_msg=f"{name}/{i}")
        json_out(path(name, i), reference.tolist())
        print(name, i, "checked", reference.size, flush=True)


def pins():
    return {
        "selection": digest(cases.META),
        "implementations": digest(ROUTES),
        "reference": PIN,
        "interpreter": digest(HERE / "anchor_truth.py"),
        "workers": worker.check(),
        "panels": {
            name: {str(i): digest(path(name, i)) for i in EXACT}
            for name in cases.FORMATS
        },
    }


def reference(name):
    data = read(PINS)
    assert data["selection"] == digest(cases.META) and data["reference"] == PIN
    assert data["implementations"] == digest(ROUTES)
    rows = {}
    for i in EXACT:
        f = path(name, i)
        assert digest(f) == data["panels"][name][str(i)]
        rows[i] = np.asarray(read(f))
        assert rows[i].shape == (93, 5) and (np.diff(rows[i]) > 0).all()
    return rows


def report():
    assert read(PINS) == pins()
    controls = []
    for name in cases.FORMATS:
        assert read(unseeded(name)) == [[e, 0] for e in cases.episodes(name)]
        for i, y in reference(name).items():
            controls.append(
                {
                    "format": name,
                    "profile": i,
                    "model": model(i),
                    "requests": y.size,
                    "prefix_tokens": int(y[:, 0].sum()),
                    "added_tokens": int((y[:, -1] - y[:, 0]).sum()),
                    "reference": digest(path(name, i)),
                    "differences": 0,
                }
            )
    csv_out("controls.csv", controls, OUTPUT)
    print(sum(x["requests"] for x in controls), "boundaries")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=("label", "report"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--key", choices=cases.FORMATS)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    verify_export()
    assert len(EXACT) == 19
    if args.op == "label":
        worker.check()
        names = (args.key,) if args.key else cases.FORMATS
        for name in names:
            pack(name)
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(partial(label, names=names), EXACT))
        if not all(path(k, i).exists() for k in cases.FORMATS for i in EXACT):
            print("Label the other format to finish")
            raise SystemExit
        pin(PINS, pins())
    report()
