"""Exercise cross-operation promises and pinned provider references on the current binary."""

import ast
import base64
import hashlib
import json
import math
import random
import re
import tempfile
from unittest.mock import patch

import tiktoken
from lexcount import Counter, CounterPool, model_info, models
from tokenizers import Tokenizer
from common import (
    FIXTURES,
    ROOT,
    expect,
    operation_cases,
    outcome,
    read,
    rejects,
    require,
    sha,
)
from oracles import budget_relations, corpus

BGE = "BAAI/bge-large-en-v1.5"
PINS = read(ROOT / "data/artifacts.json")


def replay(case, cache):
    payload = dict(case["payload"])
    if payload["op"] == "pdf_file":
        payload["path"] = str(FIXTURES / payload["path"])
    with Counter(case["model"], cache=str(cache)) as c:
        if "error" in case:
            rejects(lambda: c.count(payload), case["error"])
            return
        result = c.count(payload)
        expect(result, case["expected"])
        for field in case.get("absent", []):
            require(field not in result, f"{field} unexpectedly present")
        if "warning" in case:
            require(
                any(case["warning"] in w for w in result["warnings"]),
                "missing pricing warning",
            )


def verified_bytes(path, digest):
    data = path.read_bytes()
    expect(hashlib.sha256(data).hexdigest(), digest)
    return data


def artifact_bytes(cache, origin):
    digest = PINS[origin]["sha256"]
    require(
        re.fullmatch(r"[0-9a-f]{64}", digest), f"invalid artifact SHA-256 for {origin}"
    )
    return verified_bytes(cache / digest, digest)


def bge(cache):
    engine = Tokenizer.from_buffer(artifact_bytes(cache, BGE))
    engine.no_padding()
    engine.no_truncation()
    words = [
        w for w in engine.get_vocab() if w != "hello" and re.fullmatch("[a-z]{2,}", w)
    ]
    words.sort(key=lambda w: (hashlib.sha256(w.encode()).digest(), w))
    selected = ["hello", *words[:255]]
    with Counter(BGE, cache=str(cache), exact_text=True) as c:
        for word in selected:
            expect(len(engine.encode(word, add_special_tokens=False).ids), 1)
            expect(c.text(word)["tokens"], 1)
            require(
                c.fits(word, 1)
                and c.truncate(word, 1) == word
                and c.chunks(word, 1) == [word],
                f"one-token word lost: {word!r}",
            )
    return {"words": len(selected), "reference": "HF Tokenizers 0.22.2"}


def admission():
    text = (" classification" * 80000)[:1000000]
    blob = base64.b64encode(random.Random(41).randbytes(8192)).decode("ascii")
    text = text[:10000] + blob + text[10000 + len(blob) :]
    n = len(tiktoken.get_encoding("o200k_base").encode_ordinary(text))
    require(n == 73394, f"independent reference changed to {n}")
    with Counter("gpt-4o", exact_text=True) as c:
        result = c.check_context_sampled(text, limits={"context_window": 70000})
        expect(
            result,
            {
                "provisional": False,
                "context": {"fits": False, "context_overflow": 3394},
                "estimate": {"tokens": n},
            },
        )
        preview = c.check_context_sampled(
            text, limits={"context_window": 70000}, provisional=True
        )
        require(
            preview["provisional"] or preview["context"]["fits"] is False,
            "preview returned definitive false admission",
        )
    return {"reference_tokens": n, "bytes": len(text), "limit": 70000}


def relations(cache, model):
    texts = corpus()
    with Counter(model, cache=str(cache)) as counter:
        budgets = budget_relations(counter)
        for text in texts[:72]:
            with counter.stream() as stream:
                for byte in text.encode("utf-8"):
                    stream.push_bytes(bytes([byte]))
                count = stream.finish()
            expect(count["tokens"], counter.text(text)["tokens"])
        for s in ["hello world " * 35, "食べる hello 👩🏾‍💻! " * 8, "foo\nbar\n" * 18]:
            pieces = counter.chunks(s, 12)
            expect("".join(pieces), s)
            require(
                all(v and counter.text(v)["tokens"] <= 12 for v in pieces),
                "over-budget chunk",
            )
    return {
        **budgets,
        "stream_partitions": 72,
        "chunk_reassembly": 3,
    }


def gemini(cache):
    from google.genai import local_tokenizer as google

    expect(
        sha(google.__file__),
        "f7cf0985af5b1630b45e1ae151720c13976b8b832f9d482e6f885c3cc60cd1ef",
    )
    # Replace only the SDK's I/O. It still loads the model and runs its own request traversal.
    with patch.object(
        google.loader,
        "_load_model_proto_bytes",
        return_value=artifact_bytes(cache, "google/gemma_pytorch"),
    ):
        sdk = google.LocalTokenizer("gemini-2.5-pro")
    rows = read(FIXTURES / "gemini_chat.json")
    for row in rows:
        req = row["request"]
        cfg = {k: v for k, v in req.items() if k != "contents"}
        expect(
            sdk.count_tokens(req["contents"], config=cfg).total_tokens, row["tokens"]
        )
    routes = [
        m["id"]
        for m in read(ROOT / "data/models.json")
        if m.get("artifact") == "google/gemma_pytorch" and m["backend"] == "reference"
    ]
    require(routes and rows, "empty Gemini comparison")
    with CounterPool(str(cache)) as pool:
        for route in routes:
            with pool.open(route) as counter:
                for row in rows:
                    expect(
                        counter.gemini_request(row["request"]),
                        {"tokens": row["tokens"], "quality": "estimate"},
                    )
    return {
        "independent_requests": len(rows),
        "affected_routes": routes,
        "comparisons": len(rows) * len(routes),
    }


def load_resize(path, digest):
    # Parse exactly the bytes we verified, and only load the pinned function.
    source = verified_bytes(path, digest)
    (node,) = [
        n
        for n in ast.parse(source).body
        if isinstance(n, ast.FunctionDef) and n.name == "smart_resize"
    ]
    namespace = {
        "math": math,
        "__builtins__": {
            "int": int,
            "min": min,
            "max": max,
            "round": round,
            "ValueError": ValueError,
        },
    }
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace
    )
    return namespace["smart_resize"]


def qwen(refs):
    resize = load_resize(
        refs / "qwen_resize.py",
        "7820a0fcca107e75605e08d9b774285ca2b0316f857bc0225c779794705ecf4f",
    )
    sizes = [
        (i, i)
        for i in (
            1,
            31,
            32,
            47,
            48,
            49,
            255,
            256,
            257,
            335,
            336,
            337,
            447,
            448,
            449,
            1200,
            4095,
            4096,
            4097,
            5000,
        )
    ]
    sizes += [(2000, 10), (2001, 10), (10, 2001), (1311, 478), (3800, 9100)]
    configs = {
        "qwen3-vl-30b-a3b": "qwen3vl.json",
        "Qwen/Qwen3.5-27B": "qwen35.json",
        "Qwen/Qwen3-VL-Embedding-2B": "qwen_embed_2B.json",
        "Qwen/Qwen3-VL-Embedding-8B": "qwen_embed_8B.json",
    }
    digests = {
        ref["file"]: ref["sha256"]
        for ref in read(ROOT / "verification/references.json")
    }
    for model, name in configs.items():
        cfg = json.loads(verified_bytes(refs / name, digests[name]))
        factor = cfg["patch_size"] * cfg["merge_size"]
        with Counter(model) as c:
            for width, height in sizes:
                try:
                    h, w = resize(
                        height,
                        width,
                        factor,
                        cfg["size"]["shortest_edge"],
                        cfg["size"]["longest_edge"],
                    )
                except ValueError:
                    rejects(lambda: c.image(width, height), "aspect")
                    continue
                expect(
                    c.image(width, height),
                    {"tokens": h * w // (factor * factor) + 2, "quality": "formula"},
                )
    return {
        "dimension_pairs": len(sizes),
        "routes": len(configs),
        "reference": "Transformers v4.57.1 + checkpoint config",
    }


def catalog_routes():
    from inventory import routing

    catalog = read(ROOT / "data/models.json")
    expect(sorted(m["id"] for m in models()), sorted(m["id"] for m in catalog))
    with tempfile.TemporaryDirectory() as directory, CounterPool(directory) as pool:
        for model in catalog:
            expect(model_info(model["id"]), model)
            try:
                routing(pool, model, None)
            except Exception as exc:
                raise AssertionError(f"{model['id']}: {exc}") from exc
    return {"identifiers": len(catalog), "cache": "empty"}


def run(cache, refs):
    results = {
        case["id"]: outcome(lambda: replay(case, cache)) for case in operation_cases()
    }
    for name, fn in [
        ("catalog.routes", catalog_routes),
        ("wordpiece.whole-words", lambda: bge(cache)),
        ("sampling.hard-admission", admission),
        ("gemini.sdk", lambda: gemini(cache)),
        ("qwen.processor", lambda: qwen(refs)),
    ]:
        results[name] = outcome(fn)
    for model in [BGE, "gpt-4o", "gemini-2.5-pro", "Qwen/Qwen3-8B", "claude-opus-5-5"]:
        results["relations." + model] = outcome(lambda: relations(cache, model))

    def dashscope():
        # A missing asset would silently test the fallback instead.
        with Counter("qwen-max", cache=str(cache)) as c:
            expect(c.text("<|endoftext|>")["tokens"], 1)
            return budget_relations(c)

    results["relations.qwen-max"] = outcome(dashscope)
    return results
