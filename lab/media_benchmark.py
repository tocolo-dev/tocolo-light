"""Exercise the lab's off-line, metadata-only multimodal counter."""

import argparse
import json
import random
import subprocess
from collections import defaultdict

from boundary_labels import OUT
from boundary_report import export, validate
from energy import MILLIS, PROCESSES, ROUNDS, digest, meter, observe, put
from energy_report import timing
from media_recordings import CHECKSUM, RECORDINGS, REVISION
from panel_references import NAMES, PANEL
from profiles import BASE, PROFILES, REF, ROOT
from v2_benchmark import LAB, native

NATIVE = OUT / "media-native"
DIR = OUT / "media"
REPORT = ROOT / "docs/media-lab.json"
IMAGES = REF / "tests/fixtures/contracts/image-processors.json"
AUDIO = REF / "docs/evidence/gemma-cohere-audio-results.json"
USAGE = REF / "docs/evidence/multimodal-recordings.json"
GEMMA, LLAMA = PROFILES[5][1], PROFILES[8][1]
GEMINI = (
    "gemini-3-flash-preview",
    "gemini-3.5-flash",
    "gemini-4-argon",
    "gemini-4-hydrogen",
)
BASIC = ("auto", "low", "high", "original")
STANDARD = ("auto",)
PROFILES_IMAGE = {
    "gpt-5.4": BASIC,
    "gpt-5.5": BASIC,
    "gpt-6-astra": BASIC,
    "claude-sonnet-4-6": STANDARD,
    "claude-opus-4-7": STANDARD,
    "claude-sonnet-5-5": STANDARD,
    "gemini-2.5-flash": BASIC[:3],
    **{name: (*BASIC, "medium") for name in GEMINI},
    GEMMA: BASIC,
    LLAMA: STANDARD,
    "Qwen/Qwen3.5-9B": STANDARD,
    "Qwen/Qwen4-35B-A3B": STANDARD,
}
TIMED = ("images", "audio", "videos", "mixed")
OPS = ("metadata", "reference_metadata")
BOUNDARIES = (
    (1, 1),
    (1, 200),
    (1, 201),
    (281, 1),
    (1121, 1),
    (65535, 1),
    (27, 28),
    (28, 29),
    (32, 32),
    (48, 48),
    (335, 336),
    (337, 336),
    (384, 384),
    (385, 385),
    (768, 768),
    (1024, 1024),
    (1080, 1920),
    (1280, 720),
    (1920, 1080),
    (2048, 2048),
    (3840, 2160),
    (4096, 512),
    (6001, 6001),
    (65535, 65535),
    (2**32 - 1, 2**32 - 1),
)


def build():
    return native(False, folder=NATIVE, source="media_bench.rs")


def fixtures():
    im = json.loads(IMAGES.read_bytes())
    for k, model in (("gemma4", GEMMA), ("llama4", LLAMA)):
        assert model in im[k]["models"]
        for w, h, *cost in im[k]["rows"]:
            for detail, value in zip(im[k]["details"], cost, strict=True):
                yield f"{k}_processor", model, [["image", w, h, detail]], value
    sound = json.loads(AUDIO.read_bytes())["checkpoints"]
    for name, ref in sound.items():
        if not name.startswith("google/gemma-4-"):
            continue
        for frames, want in ref["samples_to_positions"].items():
            yield "gemma4_audio_processor", name, [["audio", int(frames), 16000]], want
    for e in json.loads(USAGE.read_bytes())["audio"]:
        if e["model"] != "gemini-2.5-flash":
            continue
        source = (
            "developer"
            if e["host"] == "generativelanguage.googleapis.com"
            else "vertex_transfer"
        )
        yield (
            f"gemini25_{source}",
            e["model"],
            [["audio", e["frames"], e["sample_rate"]]],
            e["reported_audio"],
        )
    for w, h, count in ((1024, 1024, 1229), (2048, 2048, 3000), (4096, 512, 2458)):
        yield "gpt6_documented", "gpt-6-astra", [["image", w, h, "high"]], count
    yield from json.loads(RECORDINGS.read_bytes())


def grid():
    rng = random.Random(166923)
    dims = list(BOUNDARIES) + [
        (rng.randint(1, 8192), rng.randint(1, 8192)) for _ in range(2400)
    ]
    for model, details in PROFILES_IMAGE.items():
        for detail in details:
            for w, h in dims:
                yield "image", model, [["image", w, h, detail]]
    for model in GEMINI:
        for ms in [0, 1, 999, 1000, 1001, 1305, 1999, 2000, 10_000, 61_501, 3_600_000]:
            for detail in ("auto", "low", "medium", "high"):
                for w, h in BOUNDARIES:
                    for soundtrack in (False, True):
                        yield "video", model, [["video", w, h, detail, ms, soundtrack]]
    for model in (*GEMINI, "gemini-2.5-flash"):
        for rate in (8000, 16000, 22050, 24000, 44100, 48000):
            for frames in (0, 1, rate - 1, rate, rate + 1, 3_906_123, rate * 600 + 1):
                yield "audio", model, [["audio", frames, rate]]


def mixed():
    # Pair processor outputs with independently tokenized text from the panel.
    # No provider role markers, serialization or tools are added.
    texts = [
        json.loads(line)
        for n in NAMES
        for line in (LAB / n / "texts.jsonl").read_text().splitlines()
    ]
    truth = [
        list(map(int, line.split()))
        for line in (PANEL / "references.tsv").read_text().splitlines()
    ]
    assert len(texts) == len(truth)
    rng = random.Random(22155)
    source = [r for r in fixtures() if r[0] in ("gemma4_processor", "llama4_processor")]
    chosen = rng.sample(range(len(texts)), 8192)
    for j, index in enumerate(chosen):
        _, name, parts, count = source[j % len(source)]
        label = truth[index][5 if name == GEMMA else 8]
        yield [name, parts, texts[index]], label, count


def cases(group):
    if group == "mixed":
        return [row for row, _, _ in mixed()]
    rng = random.Random(461)
    if group == "images":
        sizes = BOUNDARIES[10:22]
        return [
            [name, [["image", *rng.choice(sizes), rng.choice(details)]]]
            for _ in range(128)
            for name, details in PROFILES_IMAGE.items()
        ]
    if group == "audio":
        return [
            [name, [["audio", rng.randint(1, 480000), 16000]]]
            for _ in range(256)
            for name in (
                *GEMINI,
                "gemini-2.5-flash",
                "google/gemma-4-E2B-it",
                "google/gemma-4-12B-it",
            )
        ]
    assert group == "videos"
    return [
        [
            name,
            [
                [
                    "video",
                    *rng.choice(BOUNDARIES[12:22]),
                    rng.choice(("high", "auto")),
                    rng.randint(1, 600000),
                    rng.choice((False, True)),
                ]
            ],
        ]
        for _ in range(512)
        for name in GEMINI
    ]


def prepare():
    for key, rows in (
        ("fixtures", [[n, p] for _, n, p, _ in fixtures()]),
        ("grid", [[n, p] for _, n, p in grid()]),
        *((g, cases(g)) for g in TIMED),
    ):
        put(DIR / f"{key}.json", json.dumps(rows, ensure_ascii=False).encode())


def test(exe):
    source = ROOT / "lab/media.rs"
    lib = NATIVE / "check.rs"
    put(lib, f'#![no_std]\n#[path = "{source}"] pub mod media;\n'.encode())
    subprocess.run(
        [
            "rustc",
            "--edition",
            "2024",
            "--target=wasm32-unknown-unknown",
            "--crate-type=lib",
            lib,
            "-o",
            NATIVE / "media.rlib",
        ],
        check=True,
    )
    subprocess.run(
        ["cargo", "test", "--offline", "--release", "--bin", "v2-benchmark"],
        cwd=NATIVE,
        check=True,
    )
    for name, parts in [
        ("gpt-5.5", [["image", 1024, 1024, "high"]]),
        ("gemini-3.5-flash", [["video", 320, 176, "auto", 10000, True]]),
    ]:
        response = json.loads(
            subprocess.check_output(
                [exe, "count", name, json.dumps(parts)], input=b"hello"
            )
        )
        assert response["estimated_positions"] == response["text"]["raw"] + (
            1229 if name == "gpt-5.5" else 910
        )
    for name, parts in [
        ("unknown", []),
        ("gpt-5.5", [["image", 0, 1, "auto"]]),
        ("gpt-5.5", [["audio", 1, 0]]),
    ]:
        result = subprocess.run(
            [exe, "count", name, json.dumps(parts)],
            check=False,
            input=b"",
            capture_output=True,
        )
        assert result.returncode == 2 and not result.stdout


def measure(exe):
    read = meter()
    for i in range(PROCESSES):
        for g in TIMED:
            ops = OPS + ("text", "mixed") if g == "mixed" else OPS
            data = observe(
                g, str(exe), i, read, ROUNDS, MILLIS, [DIR / f"{g}.json"], ops, "time"
            )
            data["tables"] = {}
            put(DIR / f"{g}-{i}.json", json.dumps(data).encode())


def stats(pairs):
    accepted = [(a, b) for a, b in pairs if a is not None and b is not None]
    diffs = [abs(a - b) for a, b in accepted]
    total = sum(b for _, b in accepted)
    return {
        "cases": len(pairs),
        "both_reject": sum(a is None and b is None for a, b in pairs),
        "different_acceptance": sum((a is None) != (b is None) for a, b in pairs),
        "compared": len(accepted),
        "equal": diffs.count(0),
        "reference_total": total,
        "absolute_error": sum(diffs),
        "worst_error": max(diffs, default=0),
        "wape": round(100 * sum(diffs) / total, 5) if total else None,
    }


def verify(exe, group):
    rows = list(grid() if group == "grid" else fixtures())
    path = DIR / f"{group}.json"
    assert json.loads(path.read_bytes()) == [[r[1], r[2]] for r in rows]
    output = json.loads(subprocess.check_output([exe, "compare", path]))
    pairs = defaultdict(list)
    for record, (light, reference) in zip(rows, output, strict=True):
        kind, name, _, *truth = record
        key = kind + " " + name if group == "grid" else kind
        pairs[key].append((light, truth[0] if truth else reference))
    return {k: stats(v) for k, v in pairs.items()}


def timing_report(g):
    path = DIR / f"{g}.json"
    data = cases(g)
    assert data == json.loads(path.read_bytes())
    methods = OPS + ("text", "mixed") if g == "mixed" else OPS
    jobs = []
    for i in range(PROCESSES):
        row = json.loads((DIR / f"{g}-{i}.json").read_bytes())
        validate(row, g, "time", i, {path.name: digest(path)}, {}, methods)
        for counts in row["counts"].values():
            assert len(counts) == len(data)
        if jobs:
            assert jobs[0]["counts"] == row["counts"]
        jobs.append(row)
    pred = jobs[0]["counts"]
    result = {"inputs": len(data)}
    for op in methods:
        result[op] = timing(jobs, op, len(data), sum(pred[op]))
        del result[op]["J_per_million_input_tokens"]
    if g == "mixed":
        totals = {"text": [], "metadata": [], "mixed": []}
        for i, (_, text, media) in enumerate(mixed()):
            assert pred["mixed"][i] == pred["metadata"][i] + pred["text"][i]
            for op, t in zip(totals, (text, media, text + media), strict=True):
                totals[op].append((pred[op][i], t))
        result["errors"] = {k: stats(v) for k, v in totals.items()}
    return result


def report(exe, check):
    out = {
        "reference": BASE,
        "recordings_revision": REVISION,
        "recording_files_digest": CHECKSUM,
        "sources": {f.name: digest(f) for f in (IMAGES, AUDIO, USAGE, RECORDINGS)},
        "recorded_and_documented": verify(exe, "fixtures"),
        "tocolo_formula_agreement": verify(exe, "grid"),
        "timing": {g: timing_report(g) for g in TIMED},
    }
    export(REPORT, out, check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "actions", nargs="+", choices=("count", "prepare", "test", "measure", "report")
    )
    cli.add_argument("--model", help="Exact media profile for count")
    cli.add_argument("--parts", help="JSON arrays describing each attachment")
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    for action in args.actions:
        if action == "prepare":
            prepare()
            continue
        exe = build()
        if action == "count":
            if not args.parts or not args.model:
                cli.error("count requires --model and --parts")
            raise SystemExit(subprocess.call([exe, "count", args.model, args.parts]))
        if action == "test":
            test(exe)
        elif action == "measure":
            measure(exe)
        elif action == "report":
            report(exe, args.check)
