"""Reconcile private CLI and Rust text estimates with offline processor outputs."""

import argparse
import json
import random
import subprocess
from collections import defaultdict

import audit_runner
import machine_preview
import media_benchmark as media
import panel_report
import preview
from boundary_report import export
from energy import digest
from profiles import BASE, PROFILES, ROOT

REPORT = ROOT / "docs/preview-media.json"
MODES = ("bytes4", "chars4", "v2balanced", "fast", "balanced", "incremental")


def request(exe, model, parts, text, *, mode="balanced", valid=True):
    args = [exe, "--model", model]
    if mode == "fast":
        args.append("--fast")
    for kind, *values in parts:
        if kind == "video":
            values[-1] = "sound" if values[-1] else "silent"
        args.append("--" + kind)
        args.extend(map(str, values))
    p = subprocess.run(args, input=text.encode(), capture_output=True, check=False)
    if not valid:
        assert p.returncode == 2 and not p.stdout
        return None
    assert p.returncode == 0, p.stderr
    row = json.loads(p.stdout)
    assert row["mode"] == mode and row["quality"] == "estimate"
    assert row["tokens"] == sum(
        row[k + "_tokens"] for k in ("text", "image", "audio", "video")
    )
    return row


def fixture_check(exes, prefix=None):
    cases = defaultdict(list)
    sample = "Describe the attached example. 🌇\n"
    control = {i: audit_runner.predict(i, [sample], prefix=prefix)[0] for i in exes}
    for kind, model, parts, expected in media.fixtures():
        if kind.startswith("gemini"):
            # These archived models map to proxy text tables. The media lab
            # tests their metadata separately from the preview.
            continue
        i = 0 if kind == "gpt6_documented" else 8 if model == media.LLAMA else 5
        for mode in ("balanced", "fast"):
            out = request(
                exes[i], model, parts, sample, mode=mode, valid=expected is not None
            )
            if out is not None:
                assert out["text_tokens"] == control[i][mode][0]
                assert out["family"] == PROFILES[i][0]
                assert out["clipped_audio"] == (
                    parts[0][0] == "audio" and parts[0][1] > 480000
                )
                measured = out["tokens"] - out["text_tokens"]
            else:
                measured = None
            assert measured == expected
        cases[kind].append((measured, expected))

    # Formula and summation checks only. The recorded 3 Flash Preview
    # route uses a different text family from this 3.5 Flash CLI exercise.
    model = "gemini-3.5-flash"
    video = ["video", 320, 176, "auto", 10000, True]
    image = ["image", 597, 566, "auto"]
    audio = ["audio", 48000, 16000]
    payload = [video, image, audio, image]
    result = request(exes[5], model, payload, sample)
    assert result["image_tokens"] == 2176 and result["video_tokens"] == 660
    assert result["audio_tokens"] == 250 + 75
    assert result["text_tokens"] == control[5]["balanced"][0]
    assert result["tokens"] == result["text_tokens"] + 3161
    silent = request(exes[5], model, [video[:-1] + [False]], sample)
    assert silent["video_tokens"] == result["video_tokens"]
    assert silent["audio_tokens"] == silent["image_tokens"] == 0
    assert silent["tokens"] == result["text_tokens"] + 660
    for i, name, part in (
        (5, "gemini-3-flash-preview", video),
        (0, "gpt-5.5", audio),
        (5, media.GEMMA, video),
        (5, model, ["audio", 4, 0]),
    ):
        request(exes[i], name, [part], sample, valid=False)
    return {g: media.stats(pairs) for g, pairs in cases.items()}


def compare(rows, prefix=None):
    table = defaultdict(list)
    for i, text, count, media_count in rows:
        table[i].append((text, count, media_count))
    pairs = {k: [] for k in MODES}
    for i, group in table.items():
        strings, _, _ = zip(*group, strict=True)
        # Only Gemma and Llama processor families here.
        # Neither uses the GLM numeric rule. Reuse the independent loop.
        assert i in (5, 8)
        pred, _ = audit_runner.predict(i, strings, prefix=prefix)
        for k in MODES:
            for n, (_, y, m) in zip(pred[k], group, strict=True):
                pairs[k].append((n, y, m))
    return {
        k: {
            "text": media.stats([(x, y) for x, y, m in triples]),
            "total": media.stats([(x + m, y + m) for x, y, m in triples]),
        }
        for k, triples in pairs.items()
    }


def report(*, revised=False, candidate=False):
    checks, independent, _, texts, _ = panel_report.data()
    assert all(r["differences"] == 0 for r in checks["checks"].values())
    earlier = json.loads(media.REPORT.read_bytes())
    assert earlier["reference"] == BASE
    assert earlier["sources"] == {
        p.name: digest(p)
        for p in (media.IMAGES, media.AUDIO, media.USAGE, media.RECORDINGS)
    }
    prefix = "machine" if candidate else "technical" if revised else None
    if candidate:
        exes = {i: machine_preview.build(i) for i in (0, 5, 8)}
        params = {PROFILES[i][0]: machine_preview.verify(i) for i in exes}
    else:
        exes = {i: preview.build(i, revised=revised) for i in (0, 5, 8)}
        params = {PROFILES[i][0]: preview.verify(i, revised=revised) for i in exes}
    fixtures = fixture_check(exes, prefix)
    for k, result in fixtures.items():
        assert result == earlier["recorded_and_documented"][k]
    images = compare(
        (
            (5 if name == media.GEMMA else 8, text, truth, value)
            for (name, _, text), truth, value in media.mixed()
        ),
        prefix,
    )
    old = earlier["timing"]["mixed"]["errors"]
    assert images["v2balanced"] == {"text": old["text"], "total": old["mixed"]}
    valid = [
        m
        for g, _, _, m in media.fixtures()
        if g == "gemma4_audio_processor" and m is not None
    ]
    assert len(valid) == 185
    audio = compare(
        (
            (5, texts[j], independent[j][5], valid[n % len(valid)])
            for n, j in enumerate(random.Random(12004).sample(range(len(texts)), 8192))
        ),
        prefix,
    )
    for kind, case in (("images", images), ("audio", audio)):
        for name, r in case.items():
            assert r["text"]["absolute_error"] == r["total"]["absolute_error"]
            print(kind, name, r["text"]["wape"], r["total"]["wape"])
    return {
        "reference": BASE,
        "text_counts": checks["digest"],
        "metadata": earlier["sources"],
        "params": params,
        "cli_cases": fixtures,
        "images": images,
        "audio": audio,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    variants = cli.add_mutually_exclusive_group()
    variants.add_argument("--revised", action="store_true")
    variants.add_argument("--candidate", action="store_true")
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Run with validation checks enabled")
    name = "candidate" if args.candidate else "revised" if args.revised else "preview"
    result = report(revised=args.revised, candidate=args.candidate)
    if name != "preview":
        original = json.loads(REPORT.read_bytes())
        for key in ("cli_cases", "text_counts", "metadata"):
            assert result[key] == original[key]
        for kind in ("audio", "images"):
            for op in ("v2balanced", "bytes4", "chars4"):
                assert result[kind][op] == original[kind][op]
    export(REPORT.with_name(f"{name}-media.json"), result, args.check)
