"""Resolve the full expected inventory before checking caches, routing and raw-text parity."""

import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from tocolo import Counter, CounterPool, artifacts, model_info, models
from common import (
    ROOT,
    BUDGET_MODELS,
    BUNDLED_MODELS,
    FIXTURES,
    expect,
    outcome,
    read,
    rejects,
    require,
    sha,
)
from oracles import budget_relations, bundled_encoding, compare_config, compare_bundled

FIELDS = ("sha256", "format", "chunking", "pattern", "ordinary_vocab_size")
CLAUDE = read(FIXTURES / "contracts/claude-methods.json")
BASIS = read(ROOT / "data/text_mappings.json")


def method(model, pin):
    name, backend = model["id"], model["backend"]
    if name in BUNDLED_MODELS:
        return bundled_encoding(name).name, "exact"
    if backend in ("cl100k_base", "o200k_base"):
        return backend, "exact"
    if backend == "measured_o200k":
        return "inferred:o200k_base", "estimate"
    if backend == "claude":
        return CLAUDE[name], "estimate"
    basis = BASIS.get(name, {}).get("basis") if backend == "inferred" else None
    if pin:
        prefix = {"partial_fit": "partial:", "configured_model": "configured:"}.get(
            basis, "inferred:" if basis else ""
        )
        fmt = pin.get("format", "tokenizer.json")
        if fmt == "xai_tok":
            fmt = "grok_ascii_words_v1"
        return prefix + fmt + ":" + pin[
            "sha256"
        ], "exact" if backend == "artifact" else "estimate"
    if model.get("artifact"):
        return "o200k_base_proxy_missing_asset", "estimate"
    if backend == "inferred":
        return {
            "digit_fit": "nova_digit_o200k_v1",
            "grok_unicode_fit": "grok_unicode_o200k_v2",
            "configured_model": "configured:o200k_base",
        }[basis], "estimate"
    require(backend == "proxy", f"unreviewed backend {backend}")
    return "o200k_base_proxy", "estimate"


def routing(pool, model, pin):
    name = model["id"]
    label, quality = method(model, pin)
    with pool.open(name) as counter:
        result = counter.text("hello")
        expect(result, {"quality": quality, "method": label, "unit": "tokens"})
    if quality == "exact":
        with pool.open(name, exact_text=True) as strict:
            expect(strict.text("hello"), result)
    else:
        rejects(
            lambda: pool.open(name, exact_text=True), "exact text tokenizer unavailable"
        )
    return {"method": label, "quality": quality}


def declared_operations(counter, model):
    # Exercise an actual call for every advertised direction. Exact known values are
    # independently checked by the versioned contracts and native binding suite.
    checks = []
    if rule := model.get("video"):
        expect(model_info(model["id"])["capabilities"], {"video": rule})
        clip = counter.video(10_000, width=768, height=432)
        expect(clip, {"quality": "estimate", "unit": "tokens"})
        checks.append(("video", clip["tokens"]))
    if model.get("vision"):
        checks.append(("image", counter.image(448, 448)["tokens"]))
    if model.get("pdf"):
        checks.append(("pdf", counter.pdf_file(FIXTURES / "two-pages.pdf")["tokens"]))
    if model.get("single_user"):
        checks.append(("user_message", counter.user_message("hello")["tokens"]))
    audio_caps = model_info(model["id"])["capabilities"].get("audio", {})
    for direction, rule in model.get("audio", {}).items():
        hz = {
            "fish_dac": 44100,
            "ming_latents": 44100,
            "voxtral_tts_reference": 24000,
            "breeze_codec": 24000,
            "muse_spark_open": 24000,
            "muse_voice_transcribe": 24000,
            "mimo_audio_patches": 24000,
        }.get(rule, 16000)
        actual = counter.audio(hz, hz, direction)
        expect(audio_caps[direction], {"rule": rule, "unit": actual["unit"]})
        checks.append(("audio." + direction, actual["tokens"]))
    for op, value in checks:
        require(isinstance(value, int) and value >= 0, f"{op}: {value!r}")
    return {"operations": [op for op, _ in checks]}


def corrupt_check(model, directory, original):
    path = directory / original.name
    with path.open("xb") as file:
        file.write(b"invalid")
    try:
        rejects(lambda: Counter(model["id"], cache=str(directory)), "mismatch")
        if original.is_file():
            shutil.copyfile(original, path)
            with path.open("r+b") as file:
                first = file.read(1)
                file.seek(0)
                file.write(bytes([first[0] ^ 1]))
            rejects(lambda: Counter(model["id"], cache=str(directory)), "mismatch")
            return {"trials": ["wrong length", "wrong hash at correct length"]}
        return {"trials": ["wrong length"]}
    finally:
        path.unlink()


def run(cache):
    catalog = read(ROOT / "data/models.json")
    pins = read(ROOT / "data/artifacts.json")
    groups = defaultdict(list)
    for origin, pin in pins.items():
        # Digests become filenames for reads, writes and cleanup. Fail before
        # building any paths, rather than recording a nonfatal pin outcome.
        digest = pin.get("sha256")
        require(
            isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest),
            f"invalid artifact SHA-256 for {origin}",
        )
        groups[tuple(pin.get(k) for k in FIELDS)].append(origin)
    aliases = defaultdict(list)
    for model in catalog:
        aliases[model.get("artifact")].append(model)
    result = {"identifiers": {}, "configs": [], "pins": {}, "bundled": {}}
    indexed = {m["id"]: m for m in models()}
    registry = artifacts()
    result["catalog"] = outcome(
        lambda: expect(sorted(indexed), sorted(m["id"] for m in catalog))
    )
    result["manifest"] = outcome(lambda: expect(sorted(registry), sorted(pins)))
    for origin, pin in pins.items():

        def pin_contract():
            # Only the runtime fields belong to artifacts(). The manifest also stores
            # generator inputs such as template model lists and reference provenance.
            runtime = {
                k: v
                for k, v in pin.items()
                if k
                in {
                    *FIELDS,
                    "bytes",
                    "license",
                    "revision",
                    "url",
                    "speech_voices",
                    "embedding_special_tokens",
                }
            }
            if "user_template" in pin:
                template = pin["user_template"]
                runtime["user_template"] = {
                    k: template[k] for k in ("style", "fixed_tokens", "sha256")
                }
            expect(registry[origin], runtime)
            require(
                pin["bytes"] > 0 and pin["revision"] and pin["license"],
                "incomplete artifact pin",
            )

        result["pins"][origin] = outcome(pin_contract)
    result["budgets"] = {}

    with (
        tempfile.TemporaryDirectory() as temp,
        CounterPool(temp) as empty,
        CounterPool(str(cache)) as full,
    ):
        for model in catalog:
            name = model["id"]

            def metadata():
                expect(indexed[name], model)
                info = model_info(name)
                expect(info, model)
                pin = pins.get(model.get("artifact"))
                expected = {
                    "backend": model["backend"],
                    "unit": "tokens",
                    "quality_without_cache": method(model, None)[1],
                    "quality_with_cache": method(model, pin)[1],
                }
                if pin:
                    expected.update(
                        artifact=model["artifact"],
                        artifact_sha256=pin["sha256"],
                        artifact_revision=pin["revision"],
                    )
                expect(info["capabilities"]["raw_text"], expected)

            result["identifiers"][name] = {
                "metadata": outcome(metadata),
                "empty": outcome(lambda: routing(empty, model, None)),
            }

        def exercise(model, pin):
            item = result["identifiers"][model["id"]]
            item["provisioned"] = outcome(lambda: routing(full, model, pin))

            def operations():
                with full.open(model["id"]) as counter:
                    if pin and pin.get("embedding_special_tokens"):
                        require(
                            model["task"] == "embedding"
                            and model["id"] == model["artifact"]
                            and not model.get("vision"),
                            "special markers belong only to text embedding checkpoints",
                        )
                        for text in ("hello", " 검색어: 서울 123", "foo\nbar", "[CLS]"):
                            request = {
                                "messages": [
                                    {
                                        "role": "user",
                                        "content": [{"type": "text", "text": text}],
                                    }
                                ]
                            }
                            result = counter.count_request(request)
                            extra = pin["embedding_special_tokens"]
                            raw = counter.text_tokens(text)
                            expect(result["total"], raw + extra)
                            expect(result["breakdown"], {"text": raw, "framing": extra})
                    return declared_operations(counter, model)

            item["operations"] = outcome(operations)

        def check_budgets(name):
            with full.open(name) as c:
                return budget_relations(c)

        for name in BUDGET_MODELS:
            result["budgets"][name] = outcome(lambda: check_budgets(name))

        for model in aliases[None]:
            exercise(model, None)
        digests = {}
        for key, origins in groups.items():
            origin = origins[0]
            pin = pins[origin]
            path = cache / pin["sha256"]
            if key[0] not in digests:
                digests[key[0]] = sha(path) if path.is_file() else None
            group = {"key": dict(zip(FIELDS, key)), "origins": origins}
            result["configs"].append(group)
            assigned = [m for name in origins for m in aliases[name]]
            if not assigned:
                group["oracle"] = {
                    "status": "failed",
                    "error": "no route exercises the configuration",
                }
                continue
            model = next(
                (m for m in assigned if m["backend"] == "artifact"), assigned[0]
            )
            group["requires_independent_reference"] = model["backend"] == "artifact"
            group["corrupt"] = outcome(lambda: corrupt_check(model, Path(temp), path))
            valid = (
                path.is_file()
                and digests[key[0]] == key[0]
                and path.stat().st_size == pin["bytes"]
            )
            if not valid:
                status = {
                    "status": "failed" if path.exists() else "unavailable",
                    "error": "artifact bytes differ"
                    if path.exists()
                    else "missing artifact",
                }
                group["oracle"] = status
                for m in assigned:
                    result["identifiers"][m["id"]].update(
                        provisioned=status, operations=status
                    )
                continue
            for m in assigned:
                # Tied raw tokenizer bytes can have different request processors.
                exercise(m, pins[m["artifact"]])

            def check():
                with full.open(model["id"]) as c:
                    return compare_config(c, path, pin, model["id"], assigned)

            group["oracle"] = outcome(check)
            name = model["id"]
            result["budgets"][name] = outcome(lambda: check_budgets(name))
            if (
                group["requires_independent_reference"]
                and group["oracle"]["status"] == "regression_only"
            ):
                group["exact_capability"] = {
                    "status": "failed",
                    "error": "an advertised exact tokenizer has only local replay evidence",
                }
            full.clear()
        for m in BUNDLED_MODELS:
            result["bundled"][m] = outcome(lambda: compare_bundled(m))
    return result
