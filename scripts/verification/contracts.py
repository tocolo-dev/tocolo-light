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
from tocolo import Counter, CounterPool, model_info, models
from tokenizers import Tokenizer
from common import (
    FIXTURES,
    RELATION_MODELS,
    ROOT,
    expect,
    operation_cases,
    outcome,
    read,
    rejects,
    require,
    sha,
)
from oracles import budget_relations, corpus, korean_texts
from resolution import gemini_media, openai_media

BGE = "BAAI/bge-large-en-v1.5"
PINS = read(ROOT / "data/artifacts.json")


def replay(case, cache):
    if "canonical_model" in case:
        expect(model_info(case["model"])["id"], case["canonical_model"])
    payload = dict(case["payload"])
    if "path" in payload:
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
                f"missing {case['warning']!r} warning",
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
    texts = corpus()[:72] + korean_texts()
    # Never let a missing tokenizer turn an exact checkpoint comparison into
    # an internally consistent comparison of the fallback estimator.
    exact = model_info(model)["backend"] == "artifact"
    with Counter(model, cache=str(cache), exact_text=exact) as counter:
        budgets = budget_relations(counter)
        for text in texts:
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
        "stream_partitions": len(texts),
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
    # Run the same SDK traversal for Gemma 4. Use the pinned raw tokenizer
    # for each string so the test needs neither Transformers nor a download.
    gemma4 = "google/gemma-4-E4B-it"
    hf = Tokenizer.from_str(artifact_bytes(cache, gemma4).decode())
    hf.no_padding()
    hf.no_truncation()

    class BatchEncoder:
        def encode(self, items):
            return [r.ids for r in hf.encode_batch(items, add_special_tokens=False)]

    with patch.object(
        google.loader, "get_huggingface_tokenizer", return_value=BatchEncoder()
    ):
        sdk4 = google.LocalTokenizer("gemini-3.5-flash")

    rows = read(FIXTURES / "gemini_chat.json")
    require(rows, "empty Gemini comparison")
    # The ordinary fixtures give the same counts under both vocabularies.
    # This marker in a schema string distinguishes the two tokenizer paths.
    marker = {
        "contents": [{"parts": [{"text": "hi"}]}],
        "tools": [
            {"functionDeclarations": [{"name": "find", "description": "<|tool>"}]}
        ],
    }
    catalog = read(ROOT / "data/models.json")
    routes = {}
    with CounterPool(str(cache)) as pool:
        for origin, oracle, n in [("google/gemma_pytorch", sdk, 6), (gemma4, sdk4, 3)]:
            ids = [
                m["id"]
                for m in catalog
                if m.get("artifact") == origin
                and m["provider"] == "google"
                and m["backend"] == "reference"
            ]
            require(ids, f"no Gemini routes for {origin}")
            routes[origin] = ids
            checks = []
            for row in [*rows, {"request": marker, "tokens": n}]:
                req = row["request"]
                cfg = {k: v for k, v in req.items() if k != "contents"}
                tokens = oracle.count_tokens(req["contents"], config=cfg).total_tokens
                if oracle is sdk or req is marker:
                    expect(tokens, row["tokens"])
                checks.append((req, tokens))
            for route in ids:
                with pool.open(route) as counter:
                    for req, tokens in checks:
                        expect(
                            counter.gemini_request(req),
                            {"tokens": tokens, "quality": "estimate"},
                        )
    affected = [route for ids in routes.values() for route in ids]
    return {
        "independent_requests": len(rows) + 1,
        "affected_routes": affected,
        "comparisons": (len(rows) + 1) * len(affected),
        "gemma4_batch_encoder": routes[gemma4],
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


def processor_config(refs, name):
    (digest,) = (
        ref["sha256"]
        for ref in read(ROOT / "verification/references.json")
        if ref["file"] == name
    )
    return json.loads(verified_bytes(refs / name, digest))


def qwen(cache, refs):
    # The serialized Qwen2 split differs from the configured tokenizer.
    # Check both publishers' pinned settings before using the shared regex.
    retrieval = {
        "vultr/VultronRetrieverPrime-Qwen3.5-8B-v2": "qwen35_vultron.json",
        "athrael-soju/ColQwen3.5-4.5B-v4": "qwen35_colqwen.json",
    }
    for repo, filename in retrieval.items():
        config = processor_config(refs, filename)
        expect(PINS[repo]["pattern"], config["pretokenize_regex"])
    embeddings = {
        f"Qwen/Qwen3-VL-Embedding-{size}": f"qwen_embed_{size}.json"
        for size in ("2B", "8B")
    }
    configs = {
        "qwen3-vl-30b-a3b": "qwen3vl.json",
        "Qwen/Qwen3.5-27B": "qwen35.json",
        "jinaai/jina-embeddings-v4": "processor_jina_v4.json",
        **embeddings,
    }
    return {
        **qwen_grids(refs, configs),
        **embedding_requests(cache, embeddings, "qwen_vl_embedding.json"),
    }


def qwen_grids(refs, configs, *, nested=False):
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
    if nested:
        sizes.extend([(2896, 2896), (2897, 2897), (4096, 2048), (4097, 2065)])
    images = rejections = 0
    for model, name in configs.items():
        cfg = processor_config(refs, name)
        if nested:
            expect(cfg, {"processor_class": "Qwen3VLProcessor"})
            cfg = cfg["image_processor"]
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
                    rejections += 1
                    continue
                media_count(
                    c.image(width, height), h * w // (factor * factor) + 2, "formula"
                )
                images += 1
    return {
        "images": images,
        "rejections": rejections,
        "dimension_pairs": len(sizes),
        "routes": len(configs),
        "reference": "Transformers v4.57.1 smart_resize + checkpoint config",
    }


def open_embed(cache, refs):
    configs = {
        f"UCSC-VLAA/OpenEmbed-{size}": f"processor_openembed_{size}.json"
        for size in ("0.8B", "2B", "4B", "9B")
    }
    result = qwen_grids(refs, configs, nested=True)
    # The standalone tokenizer drops some newlines. Transformers 5.23 instead
    # applies NFC before tokenization, then appends the pooling marker.
    requests = embedding_requests(cache, configs, "open_embed.json")
    # Exercise the C ABI's separate raw, profile and pooled comparison paths.
    # Only the raw cap reserves the pooling marker in advance.
    model = "UCSC-VLAA/OpenEmbed-0.8B"
    with CounterPool(str(cache)) as pool, pool.open(model, exact_text=True) as c:
        expect(c.check_context(262_143), {"fits": True})
        expect(c.check_context(262_144), {"fits": False, "input_overflow": 1})
        for total in (262_144, 262_145):
            part = {"type": "text", "text": " hello" * (total - 5)}
            request = {"messages": [{"role": "user", "content": [part]}]}
            fits = total == 262_144
            expect(
                c.profile_request(request), {"total": total, "context": {"fits": fits}}
            )
            (row,) = pool.compare_request([model], request, exact_text=True)
            expect(row, {"tokens": total, "fits_context": fits})
    return {**result, **requests}


def embedding_requests(cache, configs, fixture):
    rows = read(FIXTURES / fixture)
    for model in configs:
        with Counter(model, cache=str(cache), exact_text=True) as c:
            for width, height, text, raw, total in rows:
                expect(c.text_tokens(text), raw)
                parts = []
                if width:
                    parts.append(
                        {"type": "image_dimensions", "width": width, "height": height}
                    )
                if text:
                    parts.append({"type": "text", "text": text})
                request = {"messages": [{"role": "user", "content": parts}]}
                expect(
                    c.count_request(request), {"total": total, "quality": "estimate"}
                )
    return {
        "requests": len(rows) * len(configs),
        "request_reference": "Transformers 5.23.0 AutoProcessor + Tokenizers 0.23.2",
    }


def media_count(actual, tokens, quality="estimate", unit="tokens"):
    expect(actual, {"tokens": tokens, "quality": quality, "unit": unit})


def claude_media():
    # https://platform.claude.com/docs/en/build-with-claude/vision-coordinates
    # Descend through pixel sizes instead of using the runtime's binary search.
    def visual(w, h, high):
        edge, budget = (2576, 4784) if high else (1568, 1568)
        ratio = max(w, h) / min(w, h)
        for side in range(min(max(w, h), edge), 0, -1):
            short = max(1, round(side / ratio))
            tokens = math.ceil(side / 28) * math.ceil(short / 28)
            if tokens <= budget:
                return tokens
        raise AssertionError((w, h))

    # https://platform.claude.com/docs/en/build-with-claude/vision
    examples = {
        (200, 200): (64, 64),
        (1000, 1000): (1296, 1296),
        (1092, 1092): (1521, 1521),
        (1920, 1080): (1560, 2691),
        (2000, 1500): (1564, 3888),
        (3840, 2160): (1560, 4784),
    }
    # Half-pixel ties where changing floating-point operation order can cross a patch.
    sizes = set(examples) | {
        (1, 1),
        (28, 28),
        (29, 28),
        (1, 8000),
        (2354, 2017),
        (2522, 1905),
        (3136, 953),
        (4708, 4034),
        (5044, 3810),
        (6272, 1906),
        (7062, 6051),
        (7566, 5715),
        (3864, 3809),
        (4200, 3473),
        (4368, 3361),
        (5152, 225),
        (5152, 1009),
        (7728, 7618),
    }
    rng = random.Random(28)
    sizes.update((rng.randint(1, 8000), rng.randint(1, 8000)) for _ in range(32))
    sizes |= {(h, w) for w, h in sizes}
    refs = {}
    for high in (False, True):
        refs[high] = {d: visual(*d, high) for d in sorted(sizes)}
        for d, expected in examples.items():
            expect(refs[high][d], expected[high])

    def block(kind, mime, data):
        return {
            "type": kind,
            "source": {
                "type": "base64",
                "media_type": mime,
                "data": base64.b64encode(data).decode("ascii"),
            },
        }

    png, pdf = FIXTURES / "square.png", FIXTURES / "two-pages.pdf"
    image = block("image", "image/png", png.read_bytes())
    document = block("document", "application/pdf", pdf.read_bytes())
    question = "Compare the files. 두 파일의 차이는?"
    text = {"type": "text", "text": question, "cache_control": {"type": "ephemeral"}}
    request = {"messages": [{"role": "user", "content": [image, document, text]}]}
    bad = block("image", "image/jpeg", png.read_bytes())
    mismatch = {"messages": [{"role": "user", "content": [bad]}]}
    ids = [
        m["id"] for m in read(ROOT / "data/models.json") if m["provider"] == "anthropic"
    ]
    for model in ids:
        # Determine the tier from the published version boundary, independent of
        # the catalog's vision field. Require review for new naming conventions.
        version = re.fullmatch(
            r"claude-(?:opus|haiku|sonnet|fable)-([45])(?:-(\d))?(?:-\d{8})?", model
        )
        require(version, f"review Claude image tier for {model}")
        high = (int(version[1]), int(version[2] or 0)) >= (4, 7)
        with Counter(model) as c:
            for (w, h), tokens in refs[high].items():
                media_count(c.image(w, h), tokens, "formula")
            icon = c.image_file(png)
            media_count(icon, 4, "formula")
            expect(c.image_bytes(png.read_bytes()), icon)
            # PDF pages use the standard tier even on high-resolution models.
            result = c.pdf_file(pdf)
            expect(c.pdf_bytes(pdf.read_bytes()), result)
            n = c.text_tokens("hello world\nsecond page")
            expect(
                result,
                {
                    "quality": "estimate",
                    "pages": 2,
                    "extracted_text": {"tokens": n},
                    "visual_allowance": 3060,
                    "tokens": 3060 + n,
                },
            )
            require(not result.get("scanned_warning"), model)
            mixed = c.anthropic_messages_detailed(request)
            total = sum(mixed["breakdown"].values())
            expect(
                mixed,
                {
                    "quality": "estimate",
                    "total": total,
                    "cached_input_tokens": total,
                    "breakdown": {
                        "images": 4,
                        "pdf": result["tokens"],
                        "text": c.text_tokens(question),
                    },
                },
            )
            media_count(c.anthropic_messages(request), total)
            rejects(lambda: c.image(256, 256, "high"), "automatic resolution")
            rejects(
                lambda: c.anthropic_messages(mismatch), "does not match image header"
            )
    return {
        "models": len(ids),
        "images": len(ids) * (len(sizes) + 1),
        "pdfs": len(ids),
        "requests": len(ids),
        "rejections": len(ids) * 2,
        "reference": "Anthropic vision and PDF rules, local Messages consistency",
    }


def voyage(refs):
    # voyageai 0.6.1 count_usage and _compute_basic_usage_for_path. Dimensions
    # and rates describe submitted media, after any SDK optimization.
    sizes = [
        (1, 1),
        (500, 100),
        (503, 100),
        (504, 100),
        (1000, 501),
        (2000, 1000),
        (4000, 4000),
    ]
    clips = [(1000, 2), (1999, 2), (2000, 2), (5000, 1), (3500, 2.5), (10000, 29.97)]
    short = [0, 1, 999, 1000, 1999]

    def pixels(config, kind, width, height):
        prefix = "multimodal_" + kind + "_pixels_"
        return max(config[prefix + "min"], min(config[prefix + "max"], width * height))

    images = videos = rejections = 0
    for model, name in [
        ("voyage-multimodal-3", "processor_voyage3.json"),
        ("voyage-multimodal-3.5", "processor_voyage35.json"),
    ]:
        cfg = processor_config(refs, name)
        with Counter(model) as c:
            for w, h in sizes:
                tokens = (
                    pixels(cfg, "image", w, h)
                    // cfg["multimodal_image_to_tokens_ratio"]
                )
                media_count(c.image(w, h), tokens, "formula")
                images += 1
            rejects(lambda: c.image(4001, 4000), "16 million")
            rejections += 1
            if model == "voyage-multimodal-3":
                rejects(lambda: c.video(2000, width=500, height=100), "video embedding")
                rejections += 1
                continue
            for ms in short:
                rejects(
                    lambda ms=ms: c.video(ms, fps=1, width=500, height=100),
                    "two whole frames",
                )
                rejections += 1
            for ms, fps in clips:
                frames = 2 * int((ms / 1000) * fps / 2)
                for w, h in sizes:
                    total = pixels(cfg, "video", w, h) * frames
                    tokens = total // cfg["multimodal_video_to_tokens_ratio"]
                    media_count(c.video(ms, fps=fps, width=w, height=h), tokens)
                    videos += 1
    return {
        "reference": "Voyage SDK 0.6.1 rules + client configs",
        "images": images,
        "videos": videos,
        "rejections": rejections,
    }


def mistral(refs):
    cfg = processor_config(refs, "processor_mistral.json")
    transform = processor_config(refs, "processor_mistral_image.json")
    expect(transform["transform"], "keep_ratio")
    unit = cfg["patch_size"] * cfg["spatial_merge_size"]
    size = transform["size"]
    # _KeepRatioResize rounds to whole pixels before padding. Half-pixel
    # ties immediately above a grid boundary distinguish the order.
    sizes = [(200, 900), (1, 1), (4000, 1), (1920, 1080)]
    sizes += [(2 * size, 2 * n * unit + i) for n in (1, 4, 15) for i in range(3)]
    with Counter("mistralai/Mistral-Multimodal-Embed-1B") as c:
        for w, h in sizes:
            scale = size / max(w, h)
            positions = math.prod(
                math.ceil(max(1, round(n * scale)) / unit) for n in (w, h)
            )
            media_count(c.image(w, h), positions, "formula", "encoder_positions")
    return {"reference": "Mistral contrastive keep_ratio", "images": len(sizes)}


def image_replacements(family):
    # The optional capture uses real tensors and the checkpoint tokenizer.
    # Replay requires neither PyTorch nor Transformers.
    fixture = read(FIXTURES / "contracts/image-processors.json")
    cases = fixture[family]
    if family == "gemma4":
        prefix, details = "google/gemma-4-", ["auto", "low", "high", "original"]
    else:
        prefix, details = "meta-llama/Llama-4-", ["auto"]
    # A revision change can alter image preprocessing even when the
    # tokenizer bytes are identical.
    pins = {
        m: {k: pin[k] for k in ("revision", "sha256")}
        for m, pin in PINS.items()
        if m.startswith(prefix)
        or (family == "gemma4" and m == "google/embeddinggemma-2")
    }
    require(cases["models"] == pins, f"{family} processor fixtures need refreshing")
    expect(cases["details"], details)
    images = 0
    for model in pins:
        with Counter(model) as c:
            for w, h, *counts in cases["rows"]:
                for detail, tokens in zip(details, counts, strict=True):
                    try:
                        media_count(c.image(w, h, detail), tokens, "formula")
                    except AssertionError as exc:
                        raise AssertionError(
                            f"{model} {w}x{h} {detail}: {exc}"
                        ) from exc
                    images += 1
    return {
        "reference": f"Transformers {fixture['transformers']} + Tokenizers {fixture['tokenizers']}",
        "images": images,
        "routes": len(pins),
    }


def glm(refs):
    # Transformers 5.9.0 Glm4v / Glm46V smart_resize. Stills are repeated
    # over one temporal patch. The pixel budget covers all repeated frames.
    configs = {
        "glm-4.5v": "processor_glm45v.json",
        "glm-4.6v": "processor_glm46v.json",
        "glm-4.6v-flash": "processor_glm46v_flash.json",
    }
    # Captured with both published smart_resize implementations. Null
    # dimensions represent ValueError. No processor imports during replay.
    fixture = read(FIXTURES / "contracts/glm-resize.json")
    images = rejections = 0
    for model, name in configs.items():
        cfg = processor_config(refs, name)
        stride = cfg["patch_size"] * cfg["merge_size"]
        expect([stride, cfg["temporal_patch_size"]], [28, 2])
        expect(cfg["size"], {"shortest_edge": 12544, "longest_edge": 9633792})
        with Counter(model) as c:
            for w, h, rw, rh in fixture["rows"]:
                if rw is None and rh is None:
                    rejects(lambda w=w, h=h: c.image(w, h), "aspect")
                    rejections += 1
                else:
                    # A repeated still occupies one temporal patch, plus delimiters.
                    media_count(c.image(w, h), (rw // stride) * (rh // stride) + 2)
                    images += 1
    return {
        "reference": f"Transformers {fixture['transformers']} GLM grids + checkpoint configs",
        "images": images,
        "rejections": rejections,
    }


def nano_omni(refs):
    cfg = processor_config(refs, "processor_nano_omni.json")
    vision, audio = cfg["vision_config"], cfg["sound_config"]
    # image_processing.py, grids before pixel shuffle. At 2048 square
    # the initial 115x115 patches snap to 114x116 under the patch cap.
    grids = [
        (1, 1, vision["min_num_patches"]),
        (333, 477, 40 * 28),
        (1280, 720, 80 * 46),
        (2048, 2048, 114 * 116),
        (3840, 2160, 154 * 86),
        (4000, 3000, 132 * 100),
    ]
    # Video uses its own target area and wraps each temporal group once.
    frame_grids = [
        (512, 512, vision["video_target_num_patches"]),
        (1920, 1080, 42 * 24),
        (480, 640, 28 * 36),
    ]
    frames = [1, 2, 3, 4, 5]
    lengths = [1, 159, 160, 1279, 1280, 1281, 16000, 32000]
    shuffle = round(1 / cfg["downsample_ratio"]) ** 2
    with Counter("nvidia/nemotron-3-nano-omni-30b-a3b-reasoning") as c:
        for w, h, patches in grids:
            media_count(c.image(w, h), patches // shuffle + 2)
        for w, h, patches in frame_grids:
            for n in frames:
                groups = math.ceil(n / vision["video_temporal_patch_size"])
                media_count(
                    c.video(n * 1000, fps=1, width=w, height=h),
                    groups * (patches // shuffle + 2),
                )
        # processing.py: centered 160-sample hops, then padded convolutions.
        kernel = audio["subsampling_conv_kernel_size"]
        stride = audio["subsampling_conv_stride"]
        for samples in lengths:
            length = 1 + samples // 160
            for _ in range(int(math.log2(audio["subsampling_factor"]))):
                length = (length + 2 * (kernel // 2) - kernel) // stride + 1
            media_count(
                c.audio(samples, audio["sampling_rate"], "input"),
                length,
                unit="placeholders",
            )
    return {
        "reference": "Nano Omni patch grids and Parakeet subsampling",
        "images": len(grids),
        "videos": len(frames) * len(frame_grids),
        "audio": len(lengths),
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
        ("gemini.processor", lambda: gemini_media(cache)),
        ("openai.processor", openai_media),
        ("claude.processor", claude_media),
        ("qwen.processor", lambda: qwen(cache, refs)),
        ("openembed.processor", lambda: open_embed(cache, refs)),
        ("voyage.processor", lambda: voyage(refs)),
        ("mistral.processor", lambda: mistral(refs)),
        ("gemma4.processor", lambda: image_replacements("gemma4")),
        ("llama4.processor", lambda: image_replacements("llama4")),
        ("glm.processor", lambda: glm(refs)),
        ("nano-omni.processor", lambda: nano_omni(refs)),
    ]:
        results[name] = outcome(fn)
    for model in RELATION_MODELS:
        # Kanana is opt-in for local PR runs. The release checker requires
        # every RELATION_MODELS receipt, including this checkpoint.
        if (
            model == "kakaocorp/kanana-2-3b-embedding"
            and not (cache / PINS[model]["sha256"]).is_file()
        ):
            continue
        results["relations." + model] = outcome(lambda: relations(cache, model))

    def dashscope():
        # A missing asset would silently test the fallback instead.
        with Counter("qwen-max", cache=str(cache)) as c:
            expect(c.text("<|endoftext|>")["tokens"], 1)
            return budget_relations(c)

    results["relations.qwen-max"] = outcome(dashscope)
    return results
