"""Replay public cache probes offline. Never execute upstream source or send requests.

Gabriel Voicu's MIT-licensed groundtruth (version 0.3.4) publishes the seed,
sample ID and deterministic filler algorithm. Treat prefix.ts only as a source of
test data. Counts describe complete Responses requests, not raw text.
"""

import argparse
import hashlib
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import tokenizers

ROOT = Path(__file__).resolve().parents[2]
MODEL = "kt/midm-k-3.0-pro"
TOKENIZER = "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16"
REPO = "https://raw.githubusercontent.com/ngvoicu/groundtruth"
PROBE = "5977b0b94f07342a83789736048b1ff48b721ce1"
RESULTS = "4e9cc31fb66b01b7e2a6f7ec4bd2781ace806fbc/results/openrouter-2026-11-18"
PREFIX_SHA = "4f6605d100a8fa02cbc933a768779d2d376cdbeffa055fc547a15e7588b8aecc"
RUNS = {
    "kt--midm-k-3.0-pro": (
        "09-37-28",
        "4ec76f03c7e8c3d0ede41baaf2e3cbd6bc07a7072c728db3859d82c9ef1a051b",
        "49d280ce8c568ad1f3cd9e3cb10e767b6046ca229e55a5a82e10706aad68fffb",
    ),
    "kt--midm-k-3.0-pro-8k": (
        "11-15-02",
        "341a331a5d6e8aee96b6deda5e1edd959a1e97fab5fba6d349f1145199515bef",
        "9e06c8376466e1686cbb52d2c36b29acc96752a15e4ddfa4b444433d404dfbcf",
    ),
}


def require(test, label):
    if not test:
        raise ValueError(label)


def assets(cache, sources):
    pin = json.loads((ROOT / "data/artifacts.json").read_bytes())[TOKENIZER]
    url = f"https://huggingface.co/{TOKENIZER}/resolve/{pin['revision']}/tokenizer.json"
    yield pin["sha256"], cache / pin["sha256"], url
    yield PREFIX_SHA, sources / "prefix.ts.txt", f"{REPO}/{PROBE}/src/prefix.ts"
    for label, (time, summary, usage) in RUNS.items():
        name = f"{label}-2026-11-18T{time}.json"
        yield summary, sources / name, f"{REPO}/{RESULTS}/{name}"
        name = f"{label}.usage.jsonl"
        yield usage, sources / name, f"{REPO}/{RESULTS}/logs/{name}"


def verified(files):
    for digest, path, _ in files:
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == digest, f"SHA-256 mismatch: {path}")
        yield data


def draws(key):
    # FNV-1a seed followed by Mulberry32. The archive uses ASCII keys.
    mask = 0xFFFFFFFF
    state = 2166136261
    for b in key.encode("ascii"):
        state = ((state ^ b) * 16777619) & mask
    while True:
        state = (state + 0x6D2B79F5) & mask
        value = ((state ^ (state >> 15)) * (state | 1)) & mask
        value ^= (value + ((value ^ (value >> 7)) * (value | 61))) & mask
        yield value ^ (value >> 14)


def data_fields(data):
    # Parse a pinned dictionary and header only. No TypeScript runtime is needed.
    source = data.decode()
    vocab = source.split("const WORDS = (")[1].split(").split")[0]
    words = "".join(re.findall('"([^"]*)"', vocab)).split()
    template = source.split("const parts: string[] = [")[1].split("];")[0]
    header = template.split(chr(96))[1] + json.loads(
        template.split(" +\n")[1].strip().rstrip(",")
    )
    return words, header


def prefix(words, header, salt, sample, size):
    sequence = draws(salt + "/" + sample)

    def draw(n):
        return (next(sequence) * n) >> 32

    text = header.replace("${runSalt}", salt).replace("${sampleId}", sample)
    i = 0
    while len(text) < 4 * size:
        i += 1
        phrase = " ".join(words[draw(len(words))] for _ in range(8 + draw(10)))
        text += f"{i}. {phrase}.\n"
    return text


def replay(summary, usage, fields):
    run = json.loads(summary)
    model, salt = run["model"], run["runSalt"]
    req = run["request"]
    require(run["probeVersion"] in ("0.3.3", "0.3.4"), "unknown probe version")
    require(req["path"] == "/responses" and not req["bodyExtra"], "unsupported format")
    first, last = req["body"]["input"]
    require(first["role"] == "developer" and last["role"] == "user", "unexpected roles")
    (developer,), (user,) = first["content"], last["content"]
    require(developer["type"] == user["type"] == "input_text", "expected text")
    size = req["prefixTokens"]
    require(
        f"about {size} tokens of words filler" in developer["text"], "unknown filler"
    )
    key = f"groundtruth-{salt}-"
    records = defaultdict(list)
    for line in usage.splitlines():
        row = json.loads(line)
        if row["status"] != 200:
            continue
        require(row["model"] == row["reply_model"] == model, "different model")
        require(row["sample"].startswith(key), "different run")
        records[row["sample"][len(key) :]].append(row["usage"]["input_tokens"])

    expected = {"control": run["control"]["prime"]["promptTokens"]}
    require(expected["control"] == run["control"]["check"]["promptTokens"], "control")
    for check in run["checks"]:
        if "promptTokens" in check and not check.get("late"):
            expected[check["sampleId"]] = check["promptTokens"]
    for sample, count in expected.items():
        seen = records[sample]
        require(len(seen) >= 2 and set(seen) == {count}, f"disagreement: {sample}")
        yield (
            model,
            size,
            sample,
            prefix(*fields, salt, sample, size),
            user["text"],
            count,
        )


def verify(files, counter):
    data = verified(files)
    engine = tokenizers.Tokenizer.from_buffer(next(data))
    engine.no_padding()
    engine.no_truncation()
    fields = data_fields(next(data))

    def raw(text):
        expected = len(engine.encode(text, add_special_tokens=False))
        actual = counter.text(text)
        require(actual["tokens"] == expected, "native tokenizer mismatch")
        require(
            actual["quality"] == "estimate"
            and actual["method"].startswith("partial:tokenizer.json:"),
            "wrong KT method",
        )
        return expected

    train, held, shorter = [], [], []
    for summary in data:
        for model, size, sample, developer, user, observed in replay(
            summary, next(data), fields
        ):
            require(model == MODEL, "unexpected model")
            split = train if sample.endswith(("-r1", "-r2")) else held
            if size == 2500:
                split = shorter
            split.append(observed - raw(developer) - raw(user))
    require((len(train), len(held), len(shorter)) == (28, 15, 1), "unexpected split")
    offset = statistics.median_low(train)
    require(
        offset == 365 and set(train + held + shorter) == {offset}, "changed lengths"
    )
    print(
        f"{MODEL}: 28 fitted, 15 held out, 1 shorter control. Constant residual {offset}."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache", type=Path, default=ROOT / "target/verification/assets"
    )
    parser.add_argument(
        "--sources", type=Path, default=ROOT / "target/verification/groundtruth"
    )
    parser.add_argument("--list-sources", action="store_true")
    args = parser.parse_args()
    files = assets(args.cache, args.sources)
    if args.list_sources:
        for item in files:
            print(*item, sep="\t")
    else:
        from tocolo import Counter

        with Counter(MODEL, cache=args.cache) as counter:
            verify(files, counter)


if __name__ == "__main__":
    main()
