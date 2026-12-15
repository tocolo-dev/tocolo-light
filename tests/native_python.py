"""Run against an installed wheel or the source adapter with TOCOLO_LIBRARY."""

import base64
import copy
import pickle
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

from tocolo import Count, Counter, CounterPool, model_info, models
from tocolo.types import Count as ResultCount

assert Count is ResultCount

fixtures = Path(__file__).parent / "fixtures"
_contract = json.loads((fixtures / "binding_contract.json").read_bytes())
with Counter("gpt-4o", exact_text=True) as c:
    try:
        c.rerank_pair("query", "document")
    except ValueError as error:
        assert "rerank pair" in str(error)
    else:
        raise AssertionError("accepted a rerank pair on a chat model")
    stem = ("Testing edits 한글 " * 900) + "\x00"
    for edit in (stem, stem + "hi", "prefix " + stem, stem[20:], "", "hi"):
        assert c.recount(edit) == c.text(edit) == c.count({"op": "recount", "text": edit})
    assert c.text("hello world") == {
        "tokens": 2,
        "quality": "exact",
        "unit": "tokens",
        "method": "o200k_base",
    }
    for text in ["", "a\x00b", "🧪 فارسی"]:
        assert c.text(text) == c.count({"op": "text", "text": text})
        assert c.text_tokens(text) == c.text(text)["tokens"]
    with ThreadPoolExecutor(4) as pool:
        assert all(r["tokens"] == 1 for r in pool.map(c.text, ["ok"] * 64))
        assert list(pool.map(c.text_tokens, ["ok"] * 64)) == [1] * 64
    assert c.image(1024, 1024, "high")["tokens"] == 765
try:
    c.text("closed")
    raise AssertionError("accepted closed handle")
except ValueError:
    pass
with Counter("claude-opus-5-5") as c:
    chat = {"messages": [{"role": "user", "content": "hello"}]}
    plain = c.chat_detailed(chat)
    controlled = c.chat_detailed({**chat, "reasoning_effort": "high"})
    assert controlled["warnings"] == ["chat_template_options_not_modeled"]
    assert controlled["total"] == plain["total"]
    assert not plain.get("warnings") and c.chat_detailed(chat) == plain
    assert c.pdf_file(fixtures / "two-pages.pdf")["pages"] == 2
    assert not hasattr(c, "pdf")
    p = {
        "model": "claude-opus-5-5",
        "method": c.text("")["method"],
        "observed_tokens": 5,
        "proxy_tokens": 2,
    }
    assert c.text("a", p)["tokens"] == 3
try:
    Counter("missing-model")
    raise AssertionError("accepted invalid ID")
except ValueError:
    pass
with Counter("gpt-realtime-2.1") as c:
    assert c.audio(24000, 24000, "output")["tokens"] == 20
    assert c.wav_file(fixtures / "silence.wav", "input")["tokens"] == 1
with Counter("Qwen/Qwen3-ASR-1.7B-hf") as c:
    assert c.wav_file(fixtures / "silence.wav", "input")["tokens"] == 7
for model in json.loads((fixtures.parents[1] / "data" / "models.json").read_bytes()):
    if "audio" not in model:
        continue
    with Counter(model["id"]) as counter:
        for direction, rule in model["audio"].items():
            expected = _contract["one_second_audio"][rule]
            caps = model_info(model["id"])["capabilities"]["audio"][direction]
            rate = caps.get("required_sample_rate")
            assert rate == expected["required_sample_rate"], rule
            hz = rate or 16_000
            count = counter.audio(hz, hz, direction)
            assert count["tokens"] == expected["count"], rule
            assert count["unit"] == caps["unit"], rule
if os.environ.get("TOCOLO_TEST_CACHE"):
    with Counter(
        "mistralai/Voxtral-4B-TTS-2603", cache=os.environ["TOCOLO_TEST_CACHE"]
    ) as model:
        assert model.speech_request("Hello", "neutral_female")["tokens"] == 224
with Counter("qwen3.8-max", cache=os.environ.get("TOCOLO_TEST_CACHE")) as model:
    if os.environ.get("TOCOLO_TEST_CACHE"):
        assert model.user_message("\x1c x\n")["tokens"] == 53
    else:
        try:
            model.user_message("x")
        except ValueError as error:
            assert "install" in str(error)
        else:
            raise AssertionError("counted a prompt without the pinned tokenizer")
with Counter("nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B") as model:
    assert model.audio(1439, 16000, "input")["tokens"] == 1
    assert model.audio(1440, 16000, "input")["tokens"] == 2
if cache := os.environ.get("TOCOLO_TEST_CACHE"):
    refs = json.loads((fixtures / "rerank_pairs.json").read_bytes())
    for group in refs["groups"]:
        with Counter(group["models"][0][0], cache=cache, exact_text=True) as pair:
            for (query, doc), tokens in zip(refs["pairs"], group["counts"], strict=True):
                result = pair.rerank_pair(query, doc)
                assert result["tokens"] == tokens and result["quality"] == "exact"
                assert result == pair.count(
                    {"op": "rerank_pair", "query": query, "document": doc}
                )
    for name, tokens, quality in (
        ("deepseek-ai/DeepSeek-V4.1-Flash-1017", 31, "exact"),
        ("glm-5.3-flash", 13, "estimate"),
    ):
        with Counter(name, cache=cache) as model:
            value = model.user_message("a")
            assert (value["tokens"], value["quality"]) == (tokens, quality)

    with Counter("gemini-4-argon", cache=cache) as model:
        assert model.text("Hello world")["tokens"] == 2
        assert model.user_message("Hello world \n")["tokens"] == 33
print("Python native binding passed")

with Counter("gpt-6.1-sol") as model:
    assert model.user_message("hello world")["tokens"] == 8
if os.environ.get("TOCOLO_TEST_CACHE"):
    with Counter("MiniMax-M4", cache=os.environ["TOCOLO_TEST_CACHE"]) as model:
        assert model.user_message("富士山の山頂にある神社の名前は?")["tokens"] == 207
    with Counter("Amazon-FMR/Ergo", cache=os.environ["TOCOLO_TEST_CACHE"]) as model:
        assert model.user_message("hello")["tokens"] == 49

with Counter("claude-fable-5-2") as model:
    text = "Explain the concept of recursion with a simple example."
    base = model.user_message(text)
    assert base["tokens"] == 24
    profile = {
        "model": "claude-fable-5-2",
        "method": base["method"],
        "observed_tokens": 25,
        "proxy_tokens": 24,
    }
    assert model.user_message(text, profile)["tokens"] == 25

with Counter("BAAI/bge-large-en-v1.5", cache=os.environ.get("TOCOLO_TEST_CACHE")) as embedding:
    # At the raw limit, the request has room for both [CLS] and [SEP].
    inputs = ["hello", " ".join(["hello"] * 510), " ".join(["hello"] * 511)]
    requests = [
        {"messages": [{"role": "user", "content": [{"type": "text", "text": text}]}]}
        for text in inputs
    ]
    assert embedding.text_batch(inputs) == [1, 510, 511]
    counts = embedding.count_requests_batch(requests)
    assert [count["total"] for count in counts] == [3, 512, 513]
    assert embedding.check_context(510)["fits"] is True
    assert embedding.check_context(511)["fits"] is False
    fits = [embedding.profile_request(r)["context"]["fits"] for r in requests]
    assert fits == [True, True, False]
    assert embedding.text_batch(inputs) == [1, 510, 511]

with Counter("gemini-embedding-2") as embedding:
    png = base64.b64encode((fixtures / "square.png").read_bytes()).decode("ascii")
    content = {"content": {"parts": [
        {"text": "hello"},
        {"inline_data": {"mime_type": "image/png", "data": png}},
    ]}}
    detailed = embedding.gemini_request_detailed(content)
    assert detailed["breakdown"]["framing"] == 0
    assert detailed["breakdown"]["images"] == 258
    assert embedding.gemini_request(content)["tokens"] == detailed["total"] == embedding.text("hello")["tokens"] + 258
    assert embedding.audio(88800, 24000, "input")["tokens"] == 93
    assert embedding.image(128, 128)["tokens"] == 258
    assert embedding.pdf_file(fixtures / "two-pages.pdf")["tokens"] == 516

for checkpoint, expected in (
    ("CohereLabs/cohere-transcribe-03-2026", 1),
    ("google/gemma-4-E2B-it", 0),
    ("google/gemma-4-E4B-it", 0),
    ("google/gemma-4-12B-it", 1),
):
    with Counter(checkpoint) as counter:
        assert counter.audio(160, 16000, "input")["tokens"] == expected


with Counter("moonshotai/Kimi-K2.6") as k2:
    assert k2.image(4096, 4096)["tokens"] == 4225
if os.environ.get("TOCOLO_TEST_CACHE"):
    with Counter("moonshotai/Kimi-K3", cache=os.environ["TOCOLO_TEST_CACHE"]) as k3:
        assert k3.user_message("<think>")["tokens"] == 91
    with Counter(
        "moonshotai/kimi-k3.1-pro", cache=os.environ["TOCOLO_TEST_CACHE"]
    ) as gateway:
        assert gateway.user_message("Hello")["tokens"] == 86

if cache := os.environ.get("TOCOLO_TEST_CACHE"):
    # Reference tokenizer.json without truncation. The single-input template adds
    # two markers. Exercise both directions of an erroneous context decision.
    with Counter("Alibaba-NLP/gte-multilingual-base", cache=cache, exact_text=True) as gte:
        lines = json.loads((fixtures / "segmentation.json").read_bytes())
        doc = lines["word_first"] * 585
        log = lines["suffix_first"] * 546
        for text, total in [(doc + "!", 8193), (log, 8192)]:
            request = {"messages": [{"role": "user", "content": [{"type": "text", "text": text}]}]}
            assert gte.text_tokens(text) == total - 2
            assert gte.count_request(request)["total"] == total
            assert gte.profile_request(request)["context"]["fits"] == (total <= 8192)
    with Counter("nvidia/canary-qwen-2.5b", cache=cache, exact_text=True) as canary:
        assert canary.text("<|audioplaceholder|>")["tokens"] == 1
    with Counter("grok-4.20-multi-agent-0309", cache=cache) as multi:
        estimate = multi.text(" whispering nebula stardust")
        assert estimate["tokens"] == 4 and estimate["quality"] == "estimate"
        assert estimate["method"].startswith("configured:grok_ascii_words_v1:")

assert any(m["id"] == "gpt-4o" for m in models())
assert model_info("gpt-4o")["limits"]["context_window"] == 128000
with Counter("gpt-4o") as c:
    texts = ["a\0b", "", "hello world", "東京", ""]
    assert c.text_batch(iter(texts)) == [c.text(t)["tokens"] for t in texts]
    assert c.text_batch([]) == []
    assert c.text_batch("" for _ in range(256)) == [0] * 256
    for length in range(128):
        varied = ["", "a\0b", " ö🧪" * length, "東京", ""]
        assert c.text_batch(varied) == [c.text_tokens(row) for row in varied]
    # Validate as we iterate. The caller can recover the unread suffix on failure.
    rows = iter(["東京", None, "remaining"])
    try:
        c.text_batch(rows)
        raise AssertionError("expected invalid batch row rejection")
    except TypeError:
        assert next(rows) == "remaining"
    assert c.check_context(128000, 1)["context_overflow"] == 1
    assert c.check_context(2, 1, limits={"context_window": 3})["fits"]
    assert c.cost({"input": 1})["total_usd"] == "0.000002500000"
    assert (
        c.cost(
            {"input": 1},
            prices={"source": "private", "models": {"gpt-4o": {"input": 1}}},
        )["total_trillionths_usd"]
        == "1"
    )
    assert c.plan_batch([3, 1], max_items=2, max_tokens=4) == [
        {"items": [0, 1], "tokens": 4}
    ]
    cost_batches = c.plan_batch_with_costs(
        [10, 10, 10], [600, 600, 400], 1000, max_items=10, max_tokens=100
    )
    assert len(cost_batches) == 2
    assert cost_batches[0]["cost_trillionths_usd"] == "600"
    assert cost_batches[1]["cost_trillionths_usd"] == "1000"

    class DisplayAmount(int):
        def __str__(self):
            return "1"

    limit = DisplayAmount(2**64 + 1)
    batches = c.plan_batch_with_costs(
        [1, 1], [limit, "1"], limit, max_items=2, max_tokens=8
    )
    assert [b["cost_trillionths_usd"] for b in batches] == [str(2**64 + 1), "1"]
    try:
        c.plan_batch_with_costs([1], [DisplayAmount(100)], 2, max_items=1, max_tokens=8)
        raise AssertionError("accepted an over-budget item at its display price")
    except ValueError:
        pass
    with c.stream() as stream:
        assert stream.push("hello") == 1
        assert stream.push(" world") == 2
        assert stream.tokens() == 2
        stats = stream.stats()
        assert stats["tokens"] == 2 and stats["chunk_count"] == 2 and stats["total_bytes"] == 11
        assert stream.cost()["total_usd"].startswith("0.")
        assert stream.cost_with_input(1000)["total_usd"].startswith("0.")
        try:
            stream.cost_with_input(1 << 64)
            raise AssertionError("expected 2^64 overflow rejection")
        except ValueError:
            pass
        assert stream.finish()["tokens"] == 2
        try:
            stream.finish()
            raise AssertionError("expected double finish error")
        except ValueError as exc:
            assert "already finished" in str(exc)
        stream.reset()
        assert stream.tokens() == 0
        emoji = "🚀".encode()
        stream.push_bytes(emoji[:2])
        assert stream.push_bytes(emoji[2:]) >= 1
    try:
        c.estimate_sampled("hello world", max_relative_error=float("nan"))
        raise AssertionError("expected allow_nan=False rejection")
    except ValueError:
        pass
    try:
        c.fits("\ud800\udc00", 10)
        raise AssertionError("expected surrogate pair rejection")
    except UnicodeEncodeError:
        pass
    try:
        stream.tokens()
        raise AssertionError("expected closed stream error")
    except ValueError:
        pass
    assert c.pdf_bytes((fixtures / "two-pages.pdf").read_bytes())["pages"] == 2
    trimmed = c.trim_request(
        {
            "system": [{"type": "text", "text": "Be brief."}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Old turn with plenty of extra words to trim."}]},
                {"role": "assistant", "content": [{"type": "text", "text": "Old reply with plenty of extra words too."}]},
                {"role": "user", "content": [{"type": "text", "text": "Now?"}]},
            ],
        },
        max_tokens=30,
        reserved_output=5,
        strategy="drop_oldest",
    )
    assert trimmed["count"]["total"] <= 25 and trimmed["dropped_messages"] >= 1
    for case in json.loads((fixtures / "openai_chat.json").read_text()):
        assert c.chat(case["request"])["tokens"] == case["tokens"]
    detailed = c.chat_detailed(
        {
            "temperature": 0.2,
            "messages": [{"role": "developer", "content": "Be brief."}, {"role": "user", "content": "hi"}],
        }
    )
    assert detailed["total"] == sum(detailed["breakdown"].values())
    assert c.openai_responses({"instructions": "Terse", "input": "hello world"})["total"] > 2
    assert c.chunk_with("one two three four five six", max_tokens=3, overlap_tokens=1, boundary="token")[0]["tokens"] <= 3
    assert c.video(2000, fps=1.0, width=1024, height=1024, detail="high")["tokens"] == 1530
    img = fixtures / "square.png"
    assert c.image_bytes(memoryview(img.read_bytes())) == c.image_file(img)

import tempfile
tiktoken_data = b"aGVsbG8= 0\nIHdvcmxk 1\n"
with Counter.from_tokenizer_bytes("custom-tok", "tiktoken", tiktoken_data, pattern=r"\s*\S+") as custom:
    assert custom.text("hello world")["tokens"] == 2
with Counter.from_tokenizer_file("newline", "hf_json", fixtures / "rstrip-newline.json") as custom:
    assert custom.text_batch(["\n\n", "\n \na"]) == [2, 3]
    assert custom.chunks("\n\n", 1) == ["\n", "\n"]
with tempfile.TemporaryDirectory() as tok_dir:
    tok_path = Path(tok_dir) / "custom.tiktoken"
    tok_path.write_bytes(tiktoken_data)
    with Counter.from_tokenizer_file("custom-file", "tiktoken", tok_path, pattern=r"\s*\S+") as custom_f:
        assert custom_f.text("hello world")["tokens"] == 2

with Counter("gemini-2.5-pro") as gem:
    assert gem.image(1536, 1536, "high")["tokens"] == 4 * 258
with Counter("gpt-6-astra") as astra:
    assert astra.cost({"input": 300_000, "output": 10_000})["tier"] == "long_context"

from tocolo import artifacts, cache as lex_cache, compare_request, compare_text
all_pins = artifacts()
assert "Qwen/Qwen3-8B" in all_pins

# Cross-language symmetry: token_spans, compare_text, compare_request, batch requests
with Counter("gpt-4o", exact_text=True) as gpt_sym:
    spans = gpt_sym.token_spans("hello world")
    assert spans == [(0, 5), (5, 11)], spans
    reqs = [
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "hello " * 20}]}]},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "world " * 20}]}]},
    ]
    batch_counts = gpt_sym.count_requests_batch(reqs)
    assert len(batch_counts) == 2 and all(r["total"] > 10 for r in batch_counts)
    batch_trimmed = gpt_sym.trim_requests_batch(reqs, max_tokens=15, reserved_output=2, truncate_last=True)
    assert len(batch_trimmed) == 2 and all(r["count"]["total"] <= 13 for r in batch_trimmed)

cmp_text = compare_text(["gpt-4o", "claude-opus-5-5"], "Compare token counts across models", output_tokens=100, sort_by_cost=True)
assert len(cmp_text) == 2 and all(row["tokens"] > 0 for row in cmp_text)
rates = {"source": "fixture", "models": {"gpt-4o": {"input": 100, "batch_input": 30}}}
for batch, expected in ((False, "100"), (True, "30")):
    quote = compare_text(["gpt-4o"], "hello", prices=rates, batch_pricing=batch)
    assert quote[0]["cost_trillionths_usd"] == expected


class _InvalidFlag:
    def __bool__(self):
        raise AssertionError("a boolean option invoked user conversion code")


for flag in ("batch_pricing", "only_fitting", "sort_by_cost", "exact_text"):
    for bad in ("false", None, 0, 1, 2, -1, 256, float("nan"), ["false"], {"batch": False}, _InvalidFlag()):
        try:
            compare_text(["gpt-4o"], "hello", prices=rates, **{flag: bad})
            raise AssertionError(f"accepted a non-boolean for {flag}")
        except TypeError as exc:
            assert flag in str(exc)
cmp_req = compare_request(["gpt-4o", "claude-opus-5-5"], {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}, only_fitting=True)
assert len(cmp_req) == 2 and all(row["fits_context"] is True for row in cmp_req)
with tempfile.TemporaryDirectory() as tmp_cache:
    st0 = lex_cache.status("Qwen/Qwen3-8B", tmp_cache)
    assert not st0["verified"] and st0["artifact"] == "Qwen/Qwen3-8B"
    Path(tmp_cache, "junk.tmp").write_bytes(b"stray")
    assert lex_cache.verify(tmp_cache)["orphaned_count"] == 1
    old_artifact = Path(tmp_cache, "a" * 64)
    old_artifact.write_bytes(b"old")
    for operation in (lex_cache.verify, lex_cache.prune):
        try:
            operation(old_artifact)
        except OSError:
            pass
        else:
            raise AssertionError("treated a file as an empty cache")
    try:
        lex_cache.prune(tmp_cache, dry_run=None)
    except TypeError:
        pass
    else:
        raise AssertionError("accepted invalid dry_run")
    preview = lex_cache.prune(tmp_cache, dry_run=True)
    assert preview["would_remove"] == [str(old_artifact)] and preview["removed_count"] == 0
    assert old_artifact.is_file()
    assert lex_cache.prune(tmp_cache)["removed"] == preview["would_remove"]
    assert Path(tmp_cache, "junk.tmp").read_bytes() == b"stray"
    if os.environ.get("TOCOLO_TEST_CACHE"):
        src_art = Path(os.environ["TOCOLO_TEST_CACHE"]) / all_pins["Qwen/Qwen3-8B"]["sha256"]
        lex_cache.install("Qwen/Qwen3-8B", tmp_cache, file=src_art)
        assert lex_cache.status("Qwen/Qwen3-8B", tmp_cache)["verified"]
        assert lex_cache.verify(tmp_cache)["verified_count"] == 1

        from unittest.mock import patch

        # An I/O error does not prove that a file is corrupt.
        with patch.object(lex_cache.os, "open", side_effect=PermissionError):
            try:
                lex_cache.prune(tmp_cache, dry_run=True)
            except PermissionError:
                pass
            else:
                raise AssertionError("prune ignored an unreadable artifact")

        # A blocked later destination must leave earlier entries intact.
        bundle = Path(tmp_cache, "models.lxcb")
        models_in_bundle = ("sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-base-en-v1.5")
        slots = [Path(tmp_cache, all_pins[name]["sha256"]) for name in models_in_bundle]
        with bundle.open("wb") as out:
            out.write(b"LXCB0001" + len(slots).to_bytes(4, "little"))
            for slot in slots:
                payload = (src_art.parent / slot.name).read_bytes()
                out.write(slot.name.encode("ascii") + len(payload).to_bytes(8, "little") + payload)
        slots[0].write_bytes(b"keep")
        slots[1].mkdir()
        try:
            lex_cache.import_bundle(bundle, tmp_cache)
        except ValueError as error:
            assert "cache destination" in str(error)
        else:
            raise AssertionError("import replaced a directory")
        assert slots[0].read_bytes() == b"keep"
        assert not list(Path(tmp_cache).glob(".tocolo-tmp-*"))
        slots[1].rmdir()
        imported = lex_cache.import_bundle(bundle, tmp_cache)
        assert imported["imported_count"] == len(slots)
        for row in imported["imported"] + lex_cache.verify(tmp_cache)["verified"]:
            assert row["artifact"] == min(
                name for name, pin in all_pins.items() if pin["sha256"] == row["sha256"]
            )
with Counter("gemini-embedding-2") as c:
    pdf = fixtures / "two-pages.pdf"
    assert c.pdf_bytes(pdf.read_bytes()) == c.pdf_file(pdf)
    wav = fixtures / "silence.wav"
    assert c.wav_bytes(wav.read_bytes(), "input") == c.wav_file(wav, "input")

with CounterPool(os.environ.get("TOCOLO_TEST_CACHE", ".")) as pool:
    dated = "gpt-4o-2099-01-01"
    contract = {"source": "contract", "models": {"gpt-4o": {"input": 11}, dated: {"input": 19}}}
    with pool.open(dated) as c:
        assert c.cost({"input": 1}, prices=contract)["total_trillionths_usd"] == "19"
        local = {"kind": "local", "currency": "KRW", "prices": contract}
        assert c.currency_cost({"input": 1}, local)["total_trillionths"] == "19"
    rows = pool.compare_text([dated, "gpt-4o"], "Hello", prices=contract, sort_by_cost=True)
    assert [r.get("requested_model") for r in rows] == [None, dated]
    assert [r["cost_trillionths_usd"] for r in rows] == ["11", "19"]
    scalar = pool.open("gpt-4o", exact_text=True)
    if os.environ.get("TOCOLO_TEST_CACHE"):
        with pool.open("gemini-2.5-pro") as c:
            for case in json.loads((fixtures / "gemini_chat.json").read_bytes()):
                assert c.gemini_request(case["request"])["tokens"] == case["tokens"]
with scalar:
    parts = scalar.chunks("hello 東京 hello 🧪", 4)
    assert "".join(parts) == "hello 東京 hello 🧪"
    assert all(n <= 4 for n in scalar.text_batch(parts))

# Stage a close while the reader is being constructed. The metadata read
# and installing the reader must be one lease even when ctypes releases the GIL.
def _close_during_open():
    from time import monotonic, sleep
    from threading import Thread
    from unittest.mock import patch

    with Counter("gpt-4o") as seed:
        lib = seed._lib
        info = lib.tocolo_v2_counter_info
        clone = lib._clone_text
        target = Counter.__new__(Counter)
        closer = Thread(target=target.close)

        def checked_info(handle):
            assert target._lease._active == 1
            return info(handle)

        def delayed_clone(handle):
            if clone:
                for method, arg in (
                    (target.recount, "x"),
                    (target.count, {"op": "recount", "text": "x"}),
                ):
                    try:
                        method(arg)
                    except ValueError as error:
                        assert "closed" in str(error)
                    else:
                        raise AssertionError("used a second revision cache during open")
            reader = clone(handle) if clone else None
            closer.start()
            deadline = monotonic() + 5
            while not target._lease._closing:
                assert monotonic() < deadline
                sleep(0.001)
            return reader

        with patch.object(lib, "tocolo_v2_counter_info", checked_info), patch.object(lib, "_clone_text", delayed_clone):
            target.__init__("gpt-4o")
        closer.join(5)
        assert not closer.is_alive()
        try:
            target.text_tokens("after close")
        except ValueError as exc:
            assert "closed" in str(exc)
        else:
            raise AssertionError("a reader installed during close survived")


_close_during_open()

# Hold a read lease across close to deterministically exercise close-versus-call ordering.

leased = Counter("gpt-4o")
started, proceed, closing = Event(), Event(), Event()


def hold():
    with leased._lease:
        started.set()
        assert proceed.wait(10)


def close():
    closing.set()
    leased.close()


with ThreadPoolExecutor(2) as workers:
    reader = workers.submit(hold)
    assert started.wait(10)
    writer = workers.submit(close)
    assert closing.wait(10) and not writer.done()
    proceed.set()
    reader.result(timeout=10)
    writer.result(timeout=10)
try:
    leased.text("after close")
except ValueError:
    pass
else:
    raise AssertionError("closed counter accepted a call")

with Counter("claude-haiku-4-5-20251001") as haiku:
    for row in json.loads((fixtures / "anthropic_chat.json").read_bytes()):
        assert haiku.anthropic_messages(row["request"])["tokens"] == row["tokens"]

with Counter("gpt-4o", exact_text=True) as prof_c:
    assert prof_c.fits("hello world", 2) is True
    assert prof_c.fits("hello world", 1) is False
    prof = prof_c.profile_request(
        {
            "system": [{"type": "text", "text": "You are a helpful assistant."}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Explain Rust ownership."}]}
            ],
            "tools": [
                {
                    "name": "lookup_docs",
                    "description": "Search Rust documentation.",
                    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
                }
            ],
        }
    )
    assert prof["total"] > 0
    assert len(prof["sections"]) >= 3
    assert prof["top_contributors"][0]["tokens"] >= prof["top_contributors"][-1]["tokens"]
    assert prof["estimated_cost"] is not None
    assert prof_c.text_with_special("hello <|endoftext|> world", "allow_all")["tokens"] == 4
    assert prof_c.text_with_special("hello <|endoftext|> world", "ordinary_only")["tokens"] > 4
    samp = prof_c.estimate_sampled("hello world")
    assert samp["tokens"] == 2 and samp["lower_bound_95"] == 2 and samp["upper_bound_95"] == 2 and samp["exact_fallback"] is True
    # Numeric JSON integers in plan_batch_with_costs (U128Input)
    pb_int = prof_c.count({
        "op": "plan_batch_with_costs",
        "tokens": [10, 20],
        "costs_trillionths": [100, 200],
        "max_cost_trillionths": 500,
        "planner": {"max_tokens": 100, "max_items": 5},
        "order": "input",
    })
    assert len(pb_int) == 1 and pb_int[0]["cost_trillionths_usd"] == "300"
    f_samp = prof_c.estimate_file_sampled(fixtures.parents[1] / "README.md")
    assert f_samp["tokens"] > 100 and f_samp["lower_bound_95"] <= f_samp["tokens"] <= f_samp["upper_bound_95"]
    ctx_s = prof_c.check_context_sampled("hello world", 100)
    assert ctx_s["estimate"]["tokens"] == 2 and ctx_s["context"]["fits"] is True

import tocolo.cache as lc_cache
assert (
    lc_cache._artifact_download_url("Qwen/Qwen3-8B", {"revision": "abc123"})
    == "https://huggingface.co/Qwen/Qwen3-8B/resolve/abc123/tokenizer.json"
)
assert (
    lc_cache._artifact_download_url("custom/repo", {"url": "https://example.com/tok.json"})
    == "https://example.com/tok.json"
)
# Reject before narrowing a flag to the ABI byte (256 would become zero).
try:
    Counter("gpt-4o", exact_text=256)
    raise AssertionError("accepted a numeric flag")
except TypeError as exc:
    assert "exact_text" in str(exc)
pool_closed = CounterPool(tempfile.gettempdir())
pool_closed.close()
try:
    pool_closed.open("gpt-4o")
    raise AssertionError("expected closed pool error")
except ValueError as exc:
    assert "closed pool" in str(exc), f"unexpected error: {exc}"

# Wave A3 regressions: HTTPS redirect enforcement, staging file ignore, artifact bytes, pool compare.
import urllib.error
import urllib.request

_redir = lc_cache._SafeRedirectHandler()
_orig_req = urllib.request.Request(
    "https://huggingface.co/repo/resolve/rev/tokenizer.json",
    headers={"Authorization": "Bearer secret"},
)
try:
    _redir.redirect_request(_orig_req, None, 302, "Found", {}, "http://huggingface.co/downgraded")
    raise AssertionError("allowed HTTPS->HTTP redirect downgrade")
except urllib.error.URLError:
    pass
_cross = _redir.redirect_request(_orig_req, None, 302, "Found", {}, "https://cdn-lfs.huggingface.co/blob")
assert _cross is not None and not _cross.has_header("Authorization")

with tempfile.TemporaryDirectory() as staging_dir:
    (Path(staging_dir) / ".tocolo-tmp-active").write_bytes(b"in-flight")
    assert lc_cache.verify(staging_dir)["orphaned_count"] == 0
    assert lc_cache.prune(staging_dir)["removed_count"] == 0
    assert (Path(staging_dir) / ".tocolo-tmp-active").exists()

if os.environ.get("TOCOLO_TEST_CACHE"):
    _qwen_sha = all_pins["Qwen/Qwen3-8B"]["sha256"]
    _qwen_bytes = (Path(os.environ["TOCOLO_TEST_CACHE"]) / _qwen_sha).read_bytes()
    with Counter.from_artifact_bytes("Qwen/Qwen3-8B", _qwen_bytes) as art_c:
        assert art_c.text("hello world")["tokens"] == 2
        assert art_c.text("hello world")["quality"] == "exact"

# Wave A Marathon Audit regressions: bare str rejection, CLI --cache after subcommand, import_bundle.
for fn in (
    lambda: compare_text("gpt-4o", "hello"),
    lambda: compare_request("gpt-4o", {"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}),
):
    try:
        fn()
        raise AssertionError("expected TypeError for bare string models")
    except TypeError:
        pass
with tempfile.TemporaryDirectory() as cli_cache:
    assert lc_cache._main(["verify", "--cache", cli_cache]) == 0
    assert lc_cache._main(["--cache", cli_cache, "prune"]) == 0
    bad_bundle = Path(cli_cache) / "bad.lxcb"
    bad_bundle.write_bytes(b"LXCB0001" + (1).to_bytes(4, "little") + bytes([0xB0] * 64) + (0).to_bytes(8, "little"))
    try:
        lc_cache.import_bundle(bad_bundle, cli_cache)
        raise AssertionError("expected non-ASCII bundle digest rejection")
    except ValueError as exc:
        assert "non-ASCII" in str(exc)

# Security & Quality Audit Wave 1 & 2 regressions:
# 1. weakref.finalize disables atexit so interpreter shutdown never races live worker threads.
with Counter("gpt-4o") as c_fin:
    assert c_fin._lease.cleanup.atexit is False
    with c_fin.stream() as s_fin:
        assert s_fin._lease.cleanup.atexit is False
with CounterPool(tempfile.gettempdir()) as p_fin:
    assert p_fin._lease.cleanup.atexit is False

# Prune stale temporary files and empty digest directories, never nested content.
import time

_known_sha = next(iter(all_pins.values()))["sha256"]
with tempfile.TemporaryDirectory() as cache_dir2:
    cp = Path(cache_dir2)
    (cp / _known_sha).mkdir()
    (cp / _known_sha / "nested").write_bytes(b"payload")
    stale_tmp = cp / ".tocolo-tmp-stale"
    stale_tmp.write_bytes(b"old")
    old_ts = time.time() - 7200
    os.utime(stale_tmp, (old_ts, old_ts))
    fresh_tmp = cp / ".tocolo-tmp-fresh"
    fresh_tmp.write_bytes(b"new")
    v2 = lc_cache.verify(cp)
    assert v2["corrupt_count"] == 1, v2
    pr2 = lc_cache.prune(cp)
    assert pr2["removed_count"] == 1, pr2
    assert (cp / _known_sha / "nested").read_bytes() == b"payload"
    (cp / _known_sha / "nested").unlink()
    assert lc_cache.prune(cp)["removed_count"] == 1
    assert not (cp / _known_sha).exists()
    assert not stale_tmp.exists()
    assert fresh_tmp.exists()

# Deep Audit Wave 4 regressions: StreamCounter direct-init guard, bare str rejection, __all__.
import tocolo as _lc_mod

assert set(_lc_mod.__all__) >= {"Counter", "CounterPool", "StreamCounter", "models", "model_info", "artifacts", "compare_text", "compare_request"}
assert set(lc_cache.__all__) >= {"status", "install", "verify", "prune", "import_bundle"}
try:
    _lc_mod.StreamCounter()
    raise AssertionError("expected TypeError for direct StreamCounter()")
except TypeError:
    pass
with Counter("gpt-4o", exact_text=True) as _c_w4:
    for bad_call in (
        lambda: _c_w4.plan_batch("1234", max_tokens=100, max_items=10),
        lambda: _c_w4.plan_batch_with_costs([1, 2, 3, 4], "1000", 1000, max_tokens=100, max_items=10),
        lambda: _c_w4.plan_batch_with_costs("1234", [1, 2, 3, 4], 1000, max_tokens=100, max_items=10),
        lambda: _c_w4.count_requests_batch("nope"),
        lambda: _c_w4.trim_requests_batch("nope", max_tokens=100),
    ):
        try:
            bad_call()
            raise AssertionError("expected TypeError for bare string iterable")
        except TypeError:
            pass

# Audit regressions: hard sampled budget gate rejects localized Base64 attachment,
# provisional opt-in surfaces `provisional: True`, remote context fields fail offline.
import base64 as _b64
import random as _rand

_doc = (" classification" * 80_000)[:1_000_000]
_blob = _b64.b64encode(_rand.Random(41).randbytes(8192)).decode("ascii")
_doc = _doc[:10_000] + _blob + _doc[10_000 + len(_blob):]
with Counter("gpt-4o", exact_text=True) as _c_audit:
    _exact = _c_audit.text(_doc)["tokens"]
    assert _exact > 70_000
    _hard = _c_audit.check_context_sampled(_doc, limits={"context_window": 70_000})
    assert _hard["estimate"]["exact_fallback"] is True
    assert _hard["provisional"] is False
    assert _hard["context"]["fits"] is False
    # Opting in still allows the guard band to trigger a full count near the cutoff.
    _near = _c_audit.check_context_sampled(_doc, limits={"context_window": 70_000}, provisional=True)
    assert _near["provisional"] is False
    assert _near["estimate"]["exact_fallback"] is True
    assert _near["estimate"]["tokens"] == _exact and _near["context"]["fits"] is False
    _prov = _c_audit.check_context_sampled(_doc, limits={"context_window": 110_000}, provisional=True)
    assert _prov["provisional"] is True
    try:
        _c_audit.check_context_sampled(_doc, limits={"context_window": 110_000}, provisional="false")
        raise AssertionError("a string enabled provisional admission")
    except TypeError as exc:
        assert "provisional" in str(exc)
    assert _prov["estimate"]["exact_fallback"] is False and _prov["context"]["fits"] is True
    try:
        _c_audit.openai_responses({"input": "Continue.", "previous_response_id": "resp_123"})
        raise AssertionError("expected unsupported error for previous_response_id")
    except ValueError as _exc:
        assert "previous_response_id" in str(_exc)

# Shared cross-binding contract fixture (`tests/fixtures/binding_contract.json`).
for _tc in _contract["text_cases"]:
    with Counter(_tc["model"], exact_text=True) as _cc:
        _r = _cc.text(_tc["text"])
        assert _r["tokens"] == _tc["tokens"] and _r["quality"] == _tc["quality"] and _r["unit"] == _tc["unit"]
        assert _r == _cc.count({"op": "text", "text": _tc["text"]})
        assert _cc.estimate_sampled(_tc["text"])["tokens"] == _tc["tokens"]
for _vc in _contract["vision_cases"]:
    with Counter(_vc["model"]) as _cc:
        _r = _cc.image(_vc["width"], _vc["height"], _vc["detail"])
        assert _r["tokens"] == _vc["tokens"] and _r["unit"] == _vc["unit"]
for _ac in _contract["audio_cases"]:
    with Counter(_ac["model"]) as _cc:
        _r = _cc.audio(_ac["frames"], _ac["sample_rate"], _ac["direction"])
        assert _r["tokens"] == _ac["tokens"] and _r["unit"] == _ac["unit"]
for _cap in _contract["capabilities_cases"]:
    _mi = model_info(_cap["model"])
    _cobj = _mi["capabilities"]
    if "quality_with_cache" in _cap:
        assert _cobj["raw_text"]["quality_with_cache"] == _cap["quality_with_cache"]
    if "quality_without_cache" in _cap:
        assert _cobj["raw_text"]["quality_without_cache"] == _cap["quality_without_cache"]
    if "bundled_pricing" in _cap:
        assert _cobj["bundled_pricing"] is _cap["bundled_pricing"]
    if "has_limits" in _cap:
        assert _cobj["has_limits"] is _cap["has_limits"]
    if "vision_revision" in _cap:
        assert _cobj["vision"]["processor_revision"] == _cap["vision_revision"]
    if "audio_input_unit" in _cap:
        assert _cobj["audio"]["input"]["unit"] == _cap["audio_input_unit"]
for _sc in _contract["stream_feed_cases"]:
    with Counter(_sc["model"], exact_text=True) as _cc:
        with _cc.stream() as _st:
            for _chunk in _sc["chunks"]:
                _st.feed(_chunk)
            assert _st.tokens() == _sc["expected_tokens"]
            assert _st.stats()["unit"] == "tokens"
            assert _st.finish()["tokens"] == _sc["expected_tokens"]
        with _cc.stream() as _stb:
            for _chunk in _sc["chunks"]:
                _stb.feed_bytes(_chunk.encode())
            assert _stb.finish()["tokens"] == _sc["expected_tokens"]
for _rc in _contract["remote_context_cases"]:
    with Counter(_rc["model"], exact_text=True) as _cc:
        _res = _cc.openai_responses(_rc["request"], prior_tokens=_rc["prior_tokens"])
        assert _res["total"] >= _rc["min_total"]

# Wave 4 binary FFI fast-path parity & edge-case tests.
with Counter("gpt-4o", exact_text=True) as _w4:
    for _sample in ("", "hello world", "hello 世界 🚀\nsecond line.\n\nthird paragraph.", "a\0b"):
        assert _w4.fits(_sample, 100) is _w4.count({"op": "fits", "text": _sample, "budget": 100})
        assert _w4.fits(_sample, 1) is _w4.count({"op": "fits", "text": _sample, "budget": 1})
        assert _w4.truncate(_sample, 3) == _w4.count({"op": "truncate", "text": _sample, "budget": 3})
        assert _w4.token_spans(_sample) == [tuple(p) for p in _w4.count({"op": "token_spans", "text": _sample})]
        assert _w4.chunks(_sample, 3) == _w4.count({"op": "chunks", "text": _sample, "budget": 3})
        assert _w4.chunks(_sample, 1000) == _w4.count({"op": "chunks", "text": _sample, "budget": 1000})
        for _bnd in ("token", "line", "paragraph", "sentence"):
            assert _w4.chunk_with(_sample, max_tokens=4, overlap_tokens=1, boundary=_bnd) == _w4.count(
                {"op": "chunk_with", "text": _sample, "options": {"max_tokens": 4, "overlap_tokens": 1, "boundary": _bnd}}
            )
    _sp_text = "hello <|endoftext|> world"
    for _mode in ("default", "ordinary_only", "allow_all"):
        assert _w4.text_with_special(_sp_text, special=_mode) == _w4.count(
            {"op": "text_with_special", "text": _sp_text, "special": _mode}
        )
    with _w4.stream() as _ws:
        assert _ws.counters() == {"total_bytes": 0, "chunk_count": 0}
        _ws.feed("hello")
        _ws.feed(" 世界")
        assert _ws.counters() == {"total_bytes": len("hello 世界".encode("utf-8")), "chunk_count": 2}
        assert _ws.finish()["tokens"] == _w4.text("hello 世界")["tokens"]
assert compare_text(["gpt-4o", "claude-opus-5-5"], "hello 世界", sort_by_cost=True)[0]["tokens"] > 0
with CounterPool(tempfile.gettempdir()) as _wp:
    _pcmp = _wp.compare_text(["gpt-4o", "claude-opus-5-5"], "hello 世界", sort_by_cost=True)
    assert len(_pcmp) == 2 and all(r["tokens"] > 0 for r in _pcmp)


# User conversions must run outside a lease so a nested close() cannot deadlock.
class _ClosingPath:
    def __init__(self, owner):
        self.owner = owner

    def __fspath__(self):
        assert self.owner._lease._active == 0, "conversion inside native handle lease"
        self.owner.close()
        return tempfile.gettempdir()


class _ClosingLimits(dict):
    def __init__(self, owner):
        super().__init__(context_window=100)
        self.owner = owner

    def items(self):
        assert self.owner._lease._active == 0, "serialized limits inside native handle lease"
        self.owner.close()
        return super().items()


class _AlternateEncoding(str):
    def encode(self, *args, **kwargs):
        return b"other"


class _ClosingCounter(Counter):
    def __setattr__(self, name, value):
        if name == "_method":
            assert self._lease._active == 0, "attribute hook inside native handle lease"
            self.close()
        super().__setattr__(name, value)


class _Budget(int):
    def __lt__(self, other):
        raise AssertionError("range check used an overridden comparison")

    __ge__ = __lt__


def _single_owner():
    # Synchronize constructors just before the lease is allocated. Exercise
    # only the ownership claim here, without attempting two native opens.
    arrive = Barrier(2, timeout=5)

    class Owner(Counter):
        @property
        def _closed_error(self):
            arrive.wait()
            return "closed counter"

    instance = Owner.__new__(Owner)

    def claim(marker):
        try:
            instance._initialize(marker)
        except TypeError as exc:
            assert "reinitialize" in str(exc)
            return None
        return marker

    with ThreadPoolExecutor(max_workers=2) as executor:
        winners = [item for item in executor.map(claim, [object(), object()]) if item is not None]
    assert winners == [instance._lib]
    instance.close()


_single_owner()


# Close may win before the native pointer arrives, or once metadata is ready.
_early = Counter.__new__(Counter)
try:
    _early.__init__("gpt-4o", cache=_ClosingPath(_early))
    raise AssertionError("adopted a counter after close")
except ValueError as _exc:
    assert "closed counter" in str(_exc)
_late = _ClosingCounter("gpt-4o")
for _closed in (_early, _late):
    assert _closed._lease.pointer.value is None
    _closed.close()


for _action in ("open", "preload"):
    with CounterPool(tempfile.gettempdir()) as _pool:
        try:
            getattr(_pool, _action)("gpt-4o" if _action == "open" else ["gpt-4o"], exact_text=_InvalidFlag())
            raise AssertionError("accepted a non-boolean flag")
        except TypeError as _exc:
            assert "exact_text" in str(_exc)

def _closing_models(owner):
    assert owner._lease._active == 0, "iterated models inside native handle lease"
    owner.close()
    yield "gpt-4o"


with CounterPool(tempfile.gettempdir()) as _pool:
    try:
        _pool.preload(_closing_models(_pool))
        raise AssertionError("expected closed pool")
    except ValueError as _exc:
        assert "closed pool" in str(_exc)


with Counter(_AlternateEncoding("gpt-4o")) as _counter:
    _text = _AlternateEncoding("hello world")
    assert _counter.fits(_text, _Budget(2))
    for _budget in (_Budget(-1), _Budget(1 << 64), True):
        try:
            _counter.fits(_text, _budget)
            raise AssertionError("accepted invalid budget")
        except ValueError as _exc:
            assert "budget" in str(_exc)
    assert _counter.text(_text)["tokens"] == 2
    assert _counter.text_tokens(_text) == 2
    assert _counter.text_batch([_text]) == [2]
    with _counter.stream() as _stream:
        _stream.feed(_text)
        assert _stream.finish()["tokens"] == 2
        for _method in (
            _stream.push, _stream.feed, _counter.text, _counter.text_tokens, _counter.text_batch,
            _counter.estimate_sampled, _counter.check_context_sampled,
        ):
            try:
                _method([None] if _method == _counter.text_batch else None)
                raise AssertionError("expected a text argument type error")
            except TypeError:
                pass
    try:
        _counter.check_context_sampled("hello", provisional=_InvalidFlag())
        raise AssertionError("accepted a non-boolean flag")
    except TypeError as _exc:
        assert "provisional" in str(_exc)
    try:
        _counter.check_context_sampled("hello", limits=_ClosingLimits(_counter))
        raise AssertionError("expected closed counter")
    except ValueError as _exc:
        assert "closed counter" in str(_exc)


# A shallow copy used to share the address while maintaining a separate
# closed flag. Reject ownership transfers before any second object is usable.
with Counter("gpt-4o") as original, original.stream() as stream, CounterPool(tempfile.gettempdir()) as shared:
    for owner in (original, stream, shared):
        for duplicate in (copy.copy, copy.deepcopy, pickle.dumps):
            try:
                duplicate(owner)
            except TypeError as exc:
                assert "native handles" in str(exc)
            else:
                raise AssertionError("native handle copied")
    try:
        original.__init__("gpt-4o")
    except TypeError:
        pass
    else:
        raise AssertionError("reinitialized a live counter")
    try:
        original.text_tokens("\ud800")
    except UnicodeEncodeError:
        pass
    else:
        raise AssertionError("lone surrogate accepted")
    assert original.text_tokens("hello world") == 2
    assert stream.push("hello") == 1
    assert shared.len() == 0
for operation in (lambda: original.text_tokens(""), lambda: original.text_batch([])):
    try:
        operation()
    except ValueError as exc:
        assert "closed counter" in str(exc)
    else:
        raise AssertionError("closed counter accepted a call")


# Avoid silently loading a different library when upgrading an application
# which still selects the old C symbol prefix.
def _migration_controls():
    from unittest.mock import patch
    import tocolo

    with patch.dict(os.environ, {"LEXCOUNT_LIBRARY": "obsolete"}, clear=True):
        try:
            Counter("gpt-4o")
        except ValueError as exc:
            assert "TOCOLO_LIBRARY" in str(exc)
        else:
            raise AssertionError("stale native override was ignored")
    with patch.dict(os.environ, {"LEXCOUNT_ACCELERATOR": "0"}, clear=True), patch.object(tocolo, "_bundled") as load:
        tocolo._library()
        load.assert_called_once_with(False)
        os.environ["TOCOLO_ACCELERATOR"] = "1"
        tocolo._library()
        load.assert_called_with(True)


_migration_controls()
