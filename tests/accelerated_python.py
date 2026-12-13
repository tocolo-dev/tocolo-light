"""Exercise the installed accelerated wheel against its own unaccelerated C API."""

import base64
import gc
import os
import random
import tempfile
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

from tocolo import Counter, CounterPool, _accelerated


def rejected(kind, call, *args):
    try:
        call(*args)
    except kind as error:
        return str(error)
    raise AssertionError(f"expected {kind.__name__}")


class StringSubclass(str):
    def encode(self, *args, **kwargs):
        raise AssertionError("dispatched to an overridden encoder")


def compare_requests(fast, slow):
    image = Path(__file__).parent / "fixtures" / "square.png"
    png = base64.b64encode(image.read_bytes()).decode("ascii")
    content = [
        {"type": "input_text", "text": StringSubclass("분석해 주세요.\0🧪")},
        {"type": "input_image", "image_url": "data:image/png;base64," + png},
    ]
    body = {"input": [{"role": "user", "content": content}]}
    assert fast.openai_responses(body) == slow.openai_responses(body)
    cycle = []
    cycle.append(cycle)
    for kind, request in [
        (ValueError, {"op": "recount", "text": "x", "extra": 1}),
        (ValueError, {"op": "fits", "text": "", "budget": 2**64}),
        (ValueError, {"op": "text", "text": cycle}),
        (ValueError, {"op": "chat", "request": {"temperature": float("inf")}}),
        (ValueError, {"op": "text", "text": float("nan")}),
        (TypeError, {"op": "text", "text": b"abc"}),
        (UnicodeEncodeError, {"op": "text", "text": "\udfff"}),
    ]:
        assert rejected(kind, fast.count, request) == rejected(kind, slow.count, request)


def main():
    library = _accelerated.__file__
    rng = random.Random(32233)
    parts = [
        " ",
        "\r\n",
        "\0",
        "A\u0301",
        "漢",
        "🇯🇵",
        "한",
        "नमस्ते",
        "ب",
        "тест",
        "<|endoftext|>",
        "<|im_start|>",
        "\U0010ffff",
        "123",
        "\u200d",
        "👩🏽‍💻",
    ]
    rows = ["".join(rng.choices(parts, k=rng.randrange(80))) for _ in range(1024)]
    rows.extend([StringSubclass("a\0b"), ""])
    for model in ("gpt-4o", "text-embedding-3-small", "claude-opus-5-5"):
        with Counter(model, library=library) as slow, Counter(model) as fast:
            assert fast.accelerated and not slow.accelerated
            assert fast._lib._handle == slow._lib._handle
            for whole in ("한글 abc" * 10000, StringSubclass("hi")):
                assert fast.truncate(whole, 2**64 - 1) is whole
            if model == "gpt-4o":
                compare_requests(fast, slow)
            # Both entry points must use the same reader and revision cache.
            doc = "한글 abc é 🛝\n" * 2048
            with (
                patch.object(fast._lib, "tocolo_v2_count", side_effect=AssertionError),
                patch.object(fast._lib, "tocolo_v2_recount", side_effect=AssertionError),
            ):
                for edit in (doc, doc + "!", doc[:700] + "👩🏽‍💻" + doc[702:], "", doc):
                    assert fast.recount(edit) == slow.recount(edit) == fast.text(edit)
                    assert fast.count({"op": "recount", "text": edit}) == fast.text(edit)
            expected = slow.text_batch(rows)
            assert fast.text_batch(iter(rows)) == expected
            for s, n in zip(rows, expected):
                assert fast.text_tokens(s) == n
                assert fast.text(s) == slow.text(s)
                assert fast.text_with_special(s) == slow.count(
                    {"op": "text_with_special", "text": s, "special": "default"}
                )
                assert fast.fits(s, n) == slow.fits(s, n)
                assert fast.truncate(s, n // 2) == slow.truncate(s, n // 2)
            for client in (fast, slow):
                rejected(UnicodeEncodeError, client.text_tokens, "\udfff")
                rejected(UnicodeEncodeError, client.recount, "\udfff")
                rejected(TypeError, client.recount, b"a")
                rejected(UnicodeEncodeError, client.text_batch, ["a", "\udfff"])
                rejected(TypeError, client.text_tokens, b"a")
                rejected(TypeError, client.text_batch, "abc")
                rejected(TypeError, client.text_batch, [None])
                rejected(ValueError, client.fits, "abc", 2**64)
                rejected(ValueError, client.truncate, "abc", -1)
        for method, args in [
            (fast.count, ({"op": "text", "text": "x"},)),
            (fast.text_tokens, ("x",)),
            (fast.text_with_special, ("x",)),
            (fast.recount, ("x",)),
            (fast.fits, ("", 1)),
            (fast.truncate, ("abc", 0)),
            (fast.text_batch, ([],)),
        ]:
            rejected(ValueError, method, *args)

    with tempfile.TemporaryDirectory() as temp:
        with CounterPool(temp) as pool:
            pooled = pool.open("gpt-4o")
        with pooled:
            assert pooled.accelerated and pooled.text_tokens("hello world") == 2
        file = Path(temp) / "custom.tiktoken"
        file.write_bytes(b"aGVsbG8= 0\nIHdvcmxk 1\n")
        for factory, arg in [
            (Counter.from_tokenizer_file, file),
            (Counter.from_tokenizer_bytes, file.read_bytes()),
        ]:
            with factory("custom", "tiktoken", arg, pattern=r"\s*\S+") as custom:
                assert custom.accelerated and custom.text_tokens("hello world") == 2

    def reentrant(owner):
        yield "first"
        owner.close()
        yield "second"

    original = Counter("gpt-4o")
    reference = weakref.ref(original._lease.fast)
    rejected(ValueError, original.text_batch, reentrant(original))
    del original
    gc.collect()
    assert reference() is None, "private ctypes bridge retained a Python reference"

    with Counter("gpt-4o") as owner:
        class ClosingRequest(dict):
            def items(self):
                owner.close()
                return super().items()

        rejected(ValueError, owner.count, ClosingRequest(op="text", text="x"))

    def race(pool):
        counter = Counter("gpt-4o")
        start = Barrier(4)
        text = "한글 👨🏽‍💻 " * 500
        n = counter.text_tokens(text)

        def reader():
            start.wait()
            for _ in range(16):
                try:
                    assert counter.count({"op": "text", "text": text})["tokens"] == n
                    assert counter.text_tokens(text) == n
                    assert counter.recount(text)["tokens"] == n
                    assert counter.text_batch([text]) == [n]
                    assert counter.text_with_special(text)["tokens"] == n
                except ValueError as e:
                    assert "closed" in str(e)
                    return

        readers = [pool.submit(reader) for _ in range(3)]
        start.wait()
        counter.close()
        for task in readers:
            task.result(timeout=10)
        rejected(ValueError, counter.text_tokens, text)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in range(16):
            race(pool)

    try:
        import _interpreters
    except ImportError:
        pass
    else:
        worker = _interpreters.create()
        try:
            result = _interpreters.run_string(
                worker,
                "from tocolo import Counter\n"
                "with Counter('gpt-4o') as c: assert c.text_tokens('hello world') == 2",
            )
            assert result is None, result
        finally:
            _interpreters.destroy(worker)

    os.environ["TOCOLO_LIBRARY"] = library
    with Counter("gpt-4o") as custom_lib:
        assert not custom_lib.accelerated and custom_lib.text_tokens("hello") == 1
    del os.environ["TOCOLO_LIBRARY"]
    os.environ["TOCOLO_ACCELERATOR"] = "0"
    with Counter("gpt-4o") as fallback:
        assert not fallback.accelerated and fallback.text_tokens("hello") == 1
    print("Accelerated and direct clients agree on", 3 * len(rows), "input/model pairs")


if __name__ == "__main__":
    main()
