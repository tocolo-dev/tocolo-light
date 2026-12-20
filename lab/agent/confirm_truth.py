"""Independent token IDs and counts on the second, issue-disjoint panel."""

import argparse
import json

import confirm_inputs as inp
import truth
from build import digest, put
from cache_lab import json_out
from traces import HERE, TIMED

ROOT = inp.ROOT
MANIFEST = HERE / "confirm_truth.json"


def input_file(i, timed=False):
    return ROOT / (("timed" if timed else "all") + f"-{i}.json")


def metadata(i):
    info = truth.metadata(i)
    assert info == json.loads((HERE / "truth.json").read_bytes())[str(i)]
    return {
        "encoders": digest(HERE / "truth.json"),
        "model": info["model"],
        "corpus": digest(inp.MANIFEST),
        "reference": digest(ROOT / f"reference-{i}.json"),
        "all": digest(input_file(i)),
        "timed": digest(input_file(i, True)),
    }


def label(i, data, jobs):
    truth.verify(i)
    labels = truth.sequences(i, data, jobs)
    json_out(ROOT / f"reference-{i}.json", labels)
    requests = [[x, y[0][0]] for x, y in zip(data, labels, strict=True)]
    for timed in (False, True):
        row = requests[:TIMED] if timed else requests
        put(
            input_file(i, timed),
            json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode(),
        )
    print("encoded", i, len(data), flush=True)


def freeze():
    info = {str(i): metadata(i) for i in truth.MODELS}
    if MANIFEST.exists():
        assert info == json.loads(MANIFEST.read_bytes())
    else:
        json_out(MANIFEST, info)


def verify(i):
    assert metadata(i) == json.loads(MANIFEST.read_bytes())[str(i)]
    return json.loads((ROOT / f"reference-{i}.json").read_bytes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("label", "freeze"))
    ap.add_argument("--index", type=int, choices=truth.MODELS)
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable checks")
    if args.op == "label":
        data = inp.episodes()
        for i in truth.MODELS if args.index is None else (args.index,):
            label(i, data, args.jobs)
    if args.index is None:
        freeze()
