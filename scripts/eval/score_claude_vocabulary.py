"""Replay published Claude count_tokens measurements against two native library builds."""

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bindings/python"))
from tocolo import Counter
from score_hosted_probes import load_source

CTOK = "07b303129759284e2cc13369453b69aeb569a278"
CODER = "6dec6199e91498937753508c6bc46599a22a6824"
OPUS = {"3.0": "claude-opus-4-5", "4.7": "claude-opus-4-7", "4.8": "claude-opus-4-8"}


def archive(args, file, url, digest):
    data = load_source(args.sources / file, url, args.fetch)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed archive {file}")
    return json.loads(data)


def measurements(args):
    doc = archive(
        args,
        "pieces_v3.json",
        f"https://raw.githubusercontent.com/sanderland/ctok/{CTOK}/ctok/data/pieces_v3.json",
        "ecc7d2a2ebc5049c9a225a2972012fa78627c460c773a8a2266bbe764a7ad621",
    )
    model = doc["meta"]["witness"]["measured_on"]
    seen = set()
    for group in doc["tokens"].values():
        for row in group.values():
            if row["kind"] == "special":
                continue  # Four internal boundary markers have no standalone input.
            prompt = row["probe"]
            if prompt in seen:
                raise ValueError("Repeated vocabulary witness")
            seen.add(prompt)
            yield "vocabulary_witnesses", model, prompt, row["raw"]

    coder = archive(
        args,
        "coder.json",
        f"https://raw.githubusercontent.com/coder/ai-tokenizer/{CODER}/src/fixtures/claude-count-tokens.json",
        "d5153136932ebafd4c5ce14f3ffa52018847a29fdb627c7becd294ebd2dc0538",
    )
    for case in coder["cases"]:
        for encoding, actual in case["input_tokens"].items():
            yield "coder", coder["encodings"][encoding]["model"], case["text"], actual

    cases = json.loads(
        (ROOT / "tests/fixtures/claude_stream_regressions.json").read_bytes()
    )
    for group, rows in cases.items():
        for version, prompt, content_tokens in rows:
            frame = {"3.0": 7, "4.7": 11, "4.8": 6}[version]
            yield group, OPUS[version], prompt, content_tokens + frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", type=Path, required=True)
    p.add_argument("--fetch", action="store_true")
    p.add_argument(
        "--baseline-library",
        type=Path,
        required=True,
        help="Baseline native library with the Tocolo v2 ABI",
    )
    p.add_argument(
        "--candidate-library",
        type=Path,
        default=os.environ.get("TOCOLO_LIBRARY"),
        help="Candidate Tocolo v2 library (defaults to TOCOLO_LIBRARY)",
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.candidate_library is None:
        p.error("pass --candidate-library or set TOCOLO_LIBRARY")
    libraries = (args.baseline_library.resolve(), args.candidate_library.resolve())
    digests = []
    for library in libraries:
        if not library.is_file():
            p.error(f"expected a library file at {library}")
        with library.open("rb") as stream:
            digests.append(hashlib.file_digest(stream, "sha256").hexdigest())
    groups = defaultdict(dict)
    remaining = []
    with ExitStack() as stack:
        counters = {}
        for suite, model, prompt, actual in measurements(args):
            if model not in counters:
                counters[model] = [
                    stack.enter_context(Counter(model, library=lib))
                    for lib in libraries
                ]
            before, after = [c.user_message(prompt)["tokens"] for c in counters[model]]
            stats = groups[suite].setdefault(
                model,
                {
                    "cases": 0,
                    "old_exact": 0,
                    "exact": 0,
                    "old_absolute_error": 0,
                    "absolute_error": 0,
                    "regressions": 0,
                },
            )
            stats["cases"] += 1
            stats["old_exact"] += before == actual
            stats["exact"] += after == actual
            stats["old_absolute_error"] += abs(before - actual)
            stats["absolute_error"] += abs(after - actual)
            stats["regressions"] += abs(after - actual) > abs(before - actual)
            if after != actual:
                remaining.append(
                    {
                        "suite": suite,
                        "model": model,
                        "text_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                        "reported": actual,
                        "predicted": after,
                    }
                )
    report = {
        "ctok_revision": CTOK,
        "coder_revision": CODER,
        "baseline_sha256": digests[0],
        "candidate_sha256": digests[1],
        "suites": groups,
        "remaining": remaining,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
