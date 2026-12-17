"""Scale English inputs and stress mixed layouts using independent tiktoken counts."""

import base64
import json
import random

import tiktoken
from profiles import ROOT
from v2_benchmark import INITIAL, MIXED_SIZES, SIZES, STRUCTURED

DATA = ROOT / "target/lab"
OUT = DATA / "v2/sizes"


def corpus(d, enc):
    with (d / "texts.jsonl").open() as stream:
        raw = "\n\n".join(map(json.loads, stream))
    ids = enc.encode_ordinary(raw)
    decoded, offsets = enc.decode_with_offsets(ids)
    assert decoded == raw
    offsets.append(len(raw))
    return raw, offsets


def save(name, parts, enc):
    # Always re-count complete inputs. Joins and boundary changes affect merges.
    measured = [len(enc.encode_ordinary(s)) for s in parts]
    print(name, len(parts), min(measured), max(measured), flush=True)
    (OUT / f"{name}.json").write_text(json.dumps(parts, ensure_ascii=False))
    (OUT / f"{name}.counts").write_text(json.dumps(measured))


def sizes(enc):
    raw, offsets = corpus(DATA / "english", enc)
    for length in SIZES:
        # Splice at token boundaries. Never split a multi-byte character.
        parts = [
            raw[offsets[i] : offsets[i + length]]
            for i in range(0, len(offsets) - length, length)
            if (not i or offsets[i] != offsets[i - 1])
            and offsets[i + length] != offsets[i + length - 1]
        ]
        if len(parts) > 10000:
            parts = [parts[i * len(parts) // 10000] for i in range(10000)]
        save(f"t{length}", parts, enc)


def mixed(enc):
    sources = [corpus(DATA / "v2" / name, enc) for name in INITIAL]
    for length in MIXED_SIZES:
        rng = random.Random(f"mixed-{length}")
        positions = [0] * len(sources)
        grouped, interleaved = [], []
        while True:
            english = int(length * rng.uniform(0.3, 0.5))
            code = int(length * rng.uniform(0.1, 0.4))
            budgets = (english, length - english - code, code)
            # Non-overlapping pieces per source within one size. Take exactly
            # the same 24 pieces and separators in both arms of a pair.
            pieces = []
            for j, (raw, offsets) in enumerate(sources):
                pos, n = positions[j], budgets[j]
                if pos + n >= len(offsets):
                    break
                cuts = [offsets[pos + i * n // 8] for i in range(9)]
                pieces.append([raw[cuts[i] : cuts[i + 1]] for i in range(8)])
                positions[j] += n
            if len(pieces) != len(sources):
                break
            rng.shuffle(pieces)
            grouped.append("\n\n".join(s for group in pieces for s in group))
            interleaved.append("\n\n".join(s for row in zip(*pieces) for s in row))
            assert len(grouped[-1].encode()) == len(interleaved[-1].encode())
        save(f"grouped{length}", grouped, enc)
        save(f"interleaved{length}", interleaved, enc)


def structured(enc):
    """Controlled formatting tests. These reuse filtered text, never calibration."""
    rng = random.Random(415023)
    with (DATA / "v2/alpaca/texts.jsonl").open() as f:
        texts = list(map(json.loads, f))
    rng.shuffle(texts)
    endpoints = ["albums", "notes", "documents", "products", "books", "trips"]
    out = {k: [] for k in STRUCTURED}

    def compact(x):
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"))

    for i in range(256):
        n = (1, 4, 12, 32)[i % 4]
        rows, calls, logs, numbers = [], [], [], []
        for j in range(n):
            path = rng.choice(endpoints)
            query = texts.pop()
            ident = rng.randrange(10**7)
            rows.append(
                {
                    "id": ident,
                    "category": path,
                    "score": round(rng.random(), 5),
                    "text": query,
                }
            )
            args = {
                "query": query[:80],
                "limit": rng.randint(1, 50),
                "include_archived": bool(j % 2),
            }
            call = {"name": f"search_{path}", "arguments": compact(args)}
            calls.append(
                {
                    "id": "call_" + rng.randbytes(8).hex(),
                    "type": "function",
                    "function": call,
                }
            )
            code = rng.choice([200, 200, 204, 404, 429, 503])
            logs.append(
                f"2026-10-{1 + i % 28:02d}T19:{i % 60:02d}:{j:02d}Z "
                f"request_id={rng.randbytes(12).hex()} GET /api/v1/{path}/{ident} "
                f"status={code} duration_ms={rng.randrange(1500)}"
            )
            numbers.append(
                ",".join(
                    [str(ident)] + [f"{rng.uniform(-500, 500):.4f}" for _ in range(8)]
                )
            )
        out["compact"].append(compact(rows))
        out["indented"].append(json.dumps(rows, ensure_ascii=False, indent=2))
        out["tools"].append(compact({"role": "assistant", "tool_calls": calls}))
        out["logs"].append("\n".join(logs))
        out["csv"].append("\n".join(numbers))
        out["base64"].append(base64.b64encode(rng.randbytes(128 * n)).decode())
    for name, parts in out.items():
        save(name, parts, enc)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    encoder = tiktoken.get_encoding("o200k_base")
    sizes(encoder)
    mixed(encoder)
    structured(encoder)
