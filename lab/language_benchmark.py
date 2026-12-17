"""Keep language training, independent token counts, predictions and timing separate."""

import argparse
import array
import json
import subprocess
import sys

from boundary_count import EXACT
from boundary_labels import OUT
from energy import (
    MILLIS,
    PROCESSES,
    ROUNDS,
    digest,
    meter,
    observe,
    private_crate,
    put,
    worker,
)
from panel_benchmark import paths as panel_files
from panel_references import model, reference
from profiles import PROFILES
from v2_benchmark import LAB, native

NATIVE = OUT / "language-native"
DIR = OUT / "language"
SOURCE = LAB / "flores6"
PINNED = {
    "texts.jsonl": "f25e74024f423ae7d2efbca60b6f10d119e0df446967eb35120708be737d59c7",
    "groups.json": "fa82254b079a834e2a5327149005ae97765c57a77e83285d6ead2c270582bbef",
    "labels.tsv": "200364bb0128ac83f2866a9015013cd635beda5002c3cb6208b60ecf3b5e3d12",
    "methods.tsv": "928eeb26c1c729574e38ed5dece5950cba72f539d61a71a2300dff138b0579d2",
}
TABLES = (
    "stride3",
    "direct8",
    "corrected8",
    "wide-stride",
    "wide-direct",
    "wide-corrected",
    "dual-direct",
    "dual-corrected",
)
OPS = (
    "bytes4",
    "chars4",
    "fast",
    "balanced",
    "stride3",
    "direct",
    "corrected",
    "old_overlap",
    "wide_stride",
    "wide_direct",
    "wide_corrected",
    "dual_direct",
    "dual_corrected",
    "overlap_direct",
    "overlap_corrected",
    "overlap_short",
    "hybrid",
)
TIMED = OPS[4:]
JOBS = (("panel", 0), ("panel", 5), ("panel", 8), ("panel", 11), ("128000", 0))


def check_inputs(source=SOURCE, pinned=PINNED):
    for k, d in pinned.items():
        assert digest(source / k) == d, k


def paths(group):
    if group == "flores":
        return [DIR / "inputs.json"]
    return panel_files(group)


def weights(i):
    return {key: digest(OUT / f"{key}-{PROFILES[i][0]}.bin") for key in TABLES}


def pack(values):
    data = array.array("I", values)
    assert data.itemsize == 4
    if sys.byteorder == "big":
        data.byteswap()
    return data.tobytes()


def verify(source=SOURCE, pinned=PINNED, output=DIR):
    import tiktoken
    import tokenizers

    check_inputs(source, pinned)
    with (source / "texts.jsonl").open() as stream:
        texts = list(map(json.loads, stream))
    put(output / "inputs.json", json.dumps(texts, ensure_ascii=False).encode())
    routes = (source / "methods.tsv").read_text().splitlines()
    checks = {}
    for i in EXACT:
        name, quality, route = routes[i].split("\t")
        family, original, expected = PROFILES[i]
        assert (name, quality) == (original, expected)
        engine, count = reference(i, route)
        independent = [count(t) for t in texts]
        file = output / f"truth-{i}.bin"
        put(file, pack(independent))
        with (source / "labels.tsv").open() as f:
            gaps = [
                abs(x - int(row.split()[i]))
                for x, row in zip(independent, f, strict=True)
            ]
        checks[family] = {
            "engine": engine,
            "documents": len(texts),
            "sha256": digest(file),
            "differences": sum(x > 0 for x in gaps),
            "absolute_gap": sum(gaps),
        }
        print(family, len(texts), checks[family]["differences"], sum(gaps), flush=True)
        del count
    put(
        output / "counts.json",
        json.dumps(
            {
                "checks": checks,
                "tiktoken": tiktoken.__version__,
                "tokenizers": tokenizers.__version__,
            }
        ).encode(),
    )


def build():
    light = private_crate(
        NATIVE, boundary=True, stride=True, extensions=(("boundary", "overlap"),)
    )
    return native(
        False, folder=NATIVE, light=light, source="language_bench.rs", reference=False
    )


def score(exe, group):
    capture(exe, group, paths(group), OPS, weights, DIR)


def capture(exe, group, files, ops, manifest, output, profiles=EXACT, route=model):
    keys = {p.name: digest(p) for p in files}
    for i in profiles:
        print(group, route(i), flush=True)
        with worker(str(exe), files, route(i)) as (_, size, command):
            assert command("verify", 0)
            predictions = bytearray()
            for op in ops:
                counts = command(op, 0)
                assert len(counts) == size
                predictions.extend(pack(counts))
        path = output / f"{group}-{i}.bin"
        put(path, predictions)
        put(
            path.with_suffix(".json"),
            json.dumps(
                {
                    "files": keys,
                    "tables": manifest(i),
                    "ops": ops,
                    "sha256": digest(path),
                }
            ).encode(),
        )


def measure(exe):
    sample = meter()
    hashes = {i: weights(i) for _, i in JOBS}
    for index in range(PROCESSES):
        for group, i in JOBS[index:] + JOBS[:index]:
            run = observe(
                group,
                str(exe),
                index,
                sample,
                ROUNDS,
                MILLIS,
                paths(group),
                TIMED,
                model(i),
            )
            run["tables"] = hashes[i]
            put(DIR / f"meter-{group}-{i}-{index}.json", json.dumps(run).encode())
    assert hashes == {i: weights(i) for _, i in JOBS}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "actions",
        nargs="+",
        choices=("verify", "test", "validation", "flores", "measure", "count"),
    )
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    cli.add_argument("--model", default=model(0))
    args = cli.parse_args()
    for action in args.actions:
        if action == "count":
            slot = next(
                (i for i in EXACT if args.model in (*PROFILES[i][:2], model(i))), None
            )
            if slot is None:
                cli.error(
                    "Select one of the 19 exact profile names or its representative model ID"
                )
            for key in TABLES:
                if not (OUT / f"{key}-{PROFILES[slot][0]}.bin").exists():
                    cli.error(
                        "Stage the training tables for the requested profile first"
                    )
            raise SystemExit(subprocess.call([build(), args.model, "--stdin"]))
        if action == "verify":
            verify()
            continue
        exe = build()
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
            measure(exe)
        elif action == "validation":
            for group in ("development", "panel"):
                score(exe, group)
        else:
            score(exe, action)
