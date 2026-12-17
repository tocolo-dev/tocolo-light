"""Compare multilingual training, thinner sampling and speed on exact profiles."""

import argparse
import json
import random
import subprocess
from collections import defaultdict

from boundary_count import EXACT
from boundary_labels import OUT
from boundary_report import validate
from energy import MILLIS, PROCESSES, ROUNDS, digest, meter, observe, private_crate, put
from language_benchmark import capture, check_inputs
from language_benchmark import paths as previous
from panel_references import model
from profiles import PROFILES
from v2_benchmark import native
from world_references import DIR, PINNED, SOURCE

NATIVE = OUT / "world-native"
TABLES = (
    "wide-stride",
    "dual-direct",
    "dual-corrected",
    "world-stride",
    "world-direct",
    "world-corrected",
)
OPS = (
    "bytes4",
    "chars4",
    "fast",
    "balanced",
    "wide_stride",
    "dual_direct",
    "dual_corrected",
    "stride_192",
    "stride_384",
    "stride_768",
    "stride_1536",
    "stride",
    "thin4",
    "thin6",
    "thin8",
    "direct_512",
    "direct_1024",
    "direct",
    "corrected_1024",
    "corrected",
    "overlap_short",
    "overlap",
)
# Keep the full budget comparison on the original mix and long contexts.
# Use the smaller panel across all 19 exact families for the new test.
FULL = (*OPS[7:], "regular", "sampled")
TIMED = (
    "bytes4",
    "chars4",
    "fast",
    "balanced",
    "stride_768",
    "stride",
    "direct",
    "corrected",
    "overlap_short",
    "regular",
    "sampled",
)
REPRESENTATIVE = (0, 5, 8, 11)
TRIALS = tuple((g, i) for g in ("panel", "128000") for i in REPRESENTATIVE)
TEST = tuple(("timing", i) for i in EXACT)


def experiment_crate(root, modules=()):
    return private_crate(
        root,
        boundary=True,
        stride=True,
        modules=modules,
        extensions=(("boundary", "overlap"), ("stride", "thin")),
    )


def build():
    return native(
        True, folder=NATIVE, light=experiment_crate(NATIVE), source="world_bench.rs"
    )


def sample():
    # A deterministic subset based on language labels alone. The language
    # test uses all retained paragraphs. Only the clock uses the subset.
    rows = json.loads((SOURCE / "groups.json").read_bytes())
    by_code = defaultdict(list)
    for j, (_, _, code) in enumerate(rows):
        by_code[code].append(j)
    assert len(by_code) == 235
    rng = random.Random(14822)
    order = [i for k in sorted(by_code) for i in rng.sample(by_code[k], 24)]
    rng.shuffle(order)
    return order


def prepare():
    check_inputs(SOURCE, PINNED)
    texts = json.loads((DIR / "inputs.json").read_bytes())
    with (SOURCE / "texts.jsonl").open() as f:
        assert texts == list(map(json.loads, f))
    subset = [texts[j] for j in sample()]
    put(DIR / "timing.json", json.dumps(subset, ensure_ascii=False).encode())


def paths(group):
    if group == "paragraphs":
        return [DIR / "inputs.json"]
    if group == "timing":
        return [DIR / "timing.json"]
    return previous(group)


def weights(i):
    return {key: digest(OUT / f"{key}-{PROFILES[i][0]}.bin") for key in TABLES}


def light(i):
    return "light:" + model(i)


def runfile(group, i, index):
    return DIR / f"meter-{group}-{i}-{index}.json"


def measure(exe, jobs, resume):
    def methods(group):
        return TIMED if group == "timing" else FULL

    record(exe, jobs, resume, weights, runfile, paths, methods)


def record(exe, jobs, resume, manifest, destination, inputs, methods):
    read = meter()
    hashes = {i: manifest(i) for i in dict.fromkeys(i for _, i in jobs)}
    for index in range(PROCESSES):
        for group, i in jobs[index:] + jobs[:index]:
            route = "exact:" + model(i)
            path = destination(group, i, index)
            files = inputs(group)
            ops = methods(group)
            if resume and path.exists():
                saved = json.loads(path.read_bytes())
                validate(
                    saved,
                    group,
                    route,
                    index,
                    {p.name: digest(p) for p in files},
                    hashes[i],
                    ops,
                )
                assert saved["executable"] == digest(exe)
                continue
            run = observe(
                group, str(exe), index, read, ROUNDS, MILLIS, files, ops, route
            )
            run["tables"] = hashes[i]
            run["executable"] = digest(exe)
            put(path, json.dumps(run).encode())
    assert hashes == {i: manifest(i) for i in hashes}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "actions",
        nargs="+",
        choices=("test", "validation", "paragraphs", "measure", "time-test", "count"),
    )
    cli.add_argument("--model", default=model(0))
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    exe = build()
    for action in args.actions:
        if action == "count":
            slot = next(
                (i for i in EXACT if args.model in (*PROFILES[i][:2], model(i))), None
            )
            if slot is None:
                cli.error(
                    "Select an exact tokenizer family or a representative model ID"
                )
            weights(slot)
            raise SystemExit(subprocess.call([exe, light(slot), "--stdin"]))
        if action == "test":
            subprocess.run(
                [
                    "cargo",
                    "test",
                    "-p",
                    "tocolo-light",
                    "--lib",
                    "--release",
                    "--offline",
                ],
                cwd=NATIVE,
                check=True,
            )
        elif action == "measure":
            measure(exe, TRIALS, args.resume)
        elif action == "time-test":
            prepare()
            measure(exe, TEST, args.resume)
        else:
            if action == "paragraphs":
                prepare()
            for group in (
                ("development", "panel", "flores")
                if action == "validation"
                else (action,)
            ):
                capture(exe, group, paths(group), OPS, weights, DIR, route=light)
