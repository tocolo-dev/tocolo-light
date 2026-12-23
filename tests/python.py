"""Run against a locally installed wheel with python -I."""

import ctypes
import gc
import json
import sys
import weakref
from collections import UserDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Model a host application that also binds the CPython API. Importing
# either wheel must leave the host's cached ctypes signature intact.
if sys.implementation.name == "cpython":
    host_utf8 = ctypes.pythonapi.PyUnicode_AsUTF8AndSize
    saved_signature = (host_utf8.argtypes, host_utf8.restype)
    host_utf8.argtypes = [ctypes.py_object, ctypes.POINTER(ctypes.c_ssize_t)]
    host_utf8.restype = ctypes.c_char_p

import tocolo_light as light

if sys.implementation.name == "cpython":
    assert light._utf8 is not host_utf8
    assert host_utf8.restype is ctypes.c_char_p
    assert host_utf8("host 🌍", None) == "host 🌍".encode()
    host_utf8.argtypes, host_utf8.restype = saved_signature
    assert light.tokens("host\0🌍") == light.tokens("host\0🌍".encode())


for line in Path(__file__).with_name("chat.tsv").read_text(encoding="utf-8").splitlines():
    model, mode, chat, tools, raw_payload = line.split("\t")
    payload = json.loads(raw_payload)
    counter = light.Estimator(model, mode)
    assert counter.chat_tokens(payload["messages"]) == int(chat)
    assert counter.tools_tokens(payload.get("tools", [])) == int(tools)


def check(row):
    model, mode, hexdata, n, family, tokens, scored, total = row.split("\t")
    text = (bytes.fromhex(hexdata) if hexdata != "-" else b"") * int(n)
    counter = light.V1Estimator(model, mode)
    result = counter.estimate(text.decode())
    assert result == counter.estimate(text) == light.estimate_v1(text, model, mode)
    assert result.tokens == int(tokens) == counter.tokens(text.decode())
    assert result.sampled_bytes == int(scored)
    assert result.total_bytes == int(total)
    assert result.sampled == (int(scored) < int(total))
    assert result.quality == "estimate" and result.method == "tocolo-light-v1"
    assert result.family == family and result.mode == mode


rows = (Path(__file__).parent / "contract.tsv").read_text().splitlines()
with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(check, rows * 5))

v3_rows = Path(__file__).with_name("contract-v3.tsv").read_text(encoding="ascii").splitlines()
assert len(v3_rows) == 100
for line in v3_rows:
    model, mode, part, n, family, *values = line.split("\t")
    tokens, scored, total, full, low, median, high, limit, cut, chat = map(int, values)
    raw = bytes.fromhex(part if part != "-" else "") * int(n)
    text = raw.decode()
    est = light.Estimator(model, mode)
    result = est.estimate(text)
    assert result == est.estimate(raw)
    assert (result.family, result.mode, result.method, result.quality) == (
        family, mode, "tocolo-light-v3", "estimate"
    )
    assert (result.tokens, result.sampled_bytes, result.total_bytes) == (tokens, scored, total)
    assert result.sampled == (scored < total)
    assert est.tokens_batch([text, raw]) == [tokens, tokens]
    assert est.stream().push(text) == est.prepare(raw).tokens() == full
    assert light.tokens_range(text, mode) == light.TokenRange(low, median, high)
    assert est.prefix_within_tokens(text, limit) == cut
    assert est.truncate(text, limit).encode() == raw[:cut]
    assert est.chat_tokens([{"role": "user", "content": text}]) == chat

for fn in [
    lambda: light.V1Estimator("unknown"),
    lambda: light.V1Estimator("o200k", "turbo"),
    lambda: light.estimate_v1(b"abc\xff"),
    lambda: light.estimate_v1("\ud800"),
    lambda: light.estimate_v1(None),
    lambda: light.V1Estimator(mode="tiny").tokens(b"a" * 32768 + b"\xff"),
    lambda: light.V1Estimator(mode="fast").tokens("a" * 32768 + "\udfff"),
    lambda: light.V1Estimator().tokens(bytearray(b"abc")),
    lambda: light.V1Estimator(None),
]:
    try:
        fn()
    except (ValueError, TypeError):
        pass
    else:
        raise AssertionError("Invalid v1 input accepted")

# This exercises the extension's long buffer and concurrent paths.
large = "é🌎with spaces\0" * 2048
full = light.Estimator(mode="full")
expected = full.tokens(large)
with ThreadPoolExecutor(max_workers=4) as pool:
    assert list(pool.map(full.tokens, [large, large.encode()] * 24)) == [expected] * 48

if len(sys.argv) > 1:
    assert sys.argv[1] in ("abi3", "portable")
    assert (light._accelerator is not None) == (sys.argv[1] == "abi3")
if light._accelerator is not None:
    for arguments in [
        (),
        (0, 0, "hello"),
        (255, 0, "", False),
        (0, 0, "", None),
        (1 << 120, 0, "test", True),
        (0, -1, "test", True),
    ]:
        try:
            light._accelerator.count(*arguments)
        except (TypeError, ValueError, OverflowError):
            pass
        else:
            raise AssertionError("Invalid native arguments accepted")

assert len(light.families()) == 26
assert light.estimate_v1("hello world").tokens == 2

# Exercise default promoted unified Estimator, shorthands, and loose fallback.
u_res = light.estimate("hello world from universal!")
assert (
    u_res.family == "universal"
    and u_res.mode == "selective"
    and u_res.method == "tocolo-light-v3"
)
assert (
    u_res.tokens
    == light.tokens("hello world from universal!")
    == light.Estimator().tokens("hello world from universal!")
)
assert light.Estimator("auto").family == "universal"
assert light.Estimator("gpt").family == "o200k"
assert light.Estimator("gemini").family == "gemini4"
assert light.Estimator.for_model("gpt-6-mini-2027").family == "o200k"
assert light.Estimator.for_model("claude-6-opus").family == "claude-modern"
assert light.Estimator.for_model("completely-unknown-2028").family == "universal"
assert light.Estimator("future-model", strict=False).family == "universal"
assert light.Stream().family == "universal"
assert light.Fragment("hello").family == "universal"
for mode in ("selective", "balanced", "fast", "full", "tiny"):
    v3 = light.Estimator("claude-modern", mode)
    r3 = v3.estimate("hello world from v3!")
    assert r3 == light.estimate("hello world from v3!", "claude-modern", mode)
    assert (
        r3.tokens
        == v3.tokens("hello world from v3!")
        == v3.tokens(b"hello world from v3!")
    )
    assert r3.method == "tocolo-light-v3" and r3.quality == "estimate"
    assert r3.family == "claude-modern" and r3.mode == mode and not r3.sampled
v3_glm = light.Estimator("glm5")
assert v3_glm.tokens("0" * 100) == 34 and v3_glm.tokens("7" * 100) == 67
assert v3_glm.tokens("1234567890" * 10) > 50
batch_inputs = ["hello world", b"fn main() {}", "中文測試 🚀", ""]
v3_o = light.Estimator("gpt-4o", "selective")
assert v3_o.tokens_batch(batch_inputs) == [v3_o.tokens(x) for x in batch_inputs]


class UnhashableText(str):
    __hash__ = None


class FoldedRole(str):
    def __hash__(self):
        return 1

    def __eq__(self, other):
        return True


for role_class in (UnhashableText, FoldedRole):
    plain = [("a", "hello"), ("several distinct role tokens", "world")]
    custom = [
        (role_class(role), [{"type": UnhashableText("text"), "text": body}])
        for role, body in plain
    ]
    assert v3_o.chat_estimate(custom) == v3_o.chat_estimate(plain)
    assert v3_o.fit_messages(iter(custom), 200) == v3_o.fit_messages(plain, 200)


def large_items():
    # One-shot document readers should release previous chunks by byte
    # volume, even when they never reach a full 256-item batch.
    first = UnhashableText("x " * 65536)
    ref = weakref.ref(first)
    yield first
    del first
    for _ in range(15):
        yield "x " * 65536
    gc.collect()
    assert ref() is None
    yield "end"


if sys.implementation.name == "cpython":
    docs = ["x " * 65536] * 16 + ["end"]
    assert v3_o.tokens_batch(large_items()) == [v3_o.tokens(x) for x in docs]
    assert light.tokens_range_batch(large_items()) == [light.tokens_range(x) for x in docs]
    assert v3_o.chat_tokens(("user", x) for x in large_items()) == v3_o.chat_tokens(
        [("user", x) for x in docs]
    )
    assert v3_o.tools_tokens({"name": "f", "description": x} for x in large_items()) == (
        v3_o.tools_tokens([{"name": "f", "description": x} for x in docs])
    )

assert light.tokens_batch(batch_inputs) == [light.tokens(x) for x in batch_inputs]
rng = light.tokens_range("hello world 中文測試 🚀")
assert 0 < rng.low <= rng.median <= rng.high and rng.median == light.tokens("hello world 中文測試 🚀")
assert light.tokens_range("") == light.TokenRange(0, 0, 0)
assert light.tokens_range(b"hello world") == light.tokens_range("hello world")
assert light.tokens_range_batch([]) == []
assert light.tokens_range_batch(batch_inputs) == [light.tokens_range(x) for x in batch_inputs]
many_py = [
    f"short #{i}" if i % 3 == 0 else ("中文🚀 " * 15 + str(i)) if i % 3 == 1 else ("word " * 140 + str(i))
    for i in range(300)
]
assert light.tokens_range_batch(many_py) == [light.tokens_range(x) for x in many_py]
assert light.tokens_range_batch(batch_inputs, "balanced") == [
    light.tokens_range(x, "balanced") for x in batch_inputs
]
# Exercise byte-by-byte UTF-8 push_bytes across 1-, 2-, 3-, and 4-byte codepoints!
utf8_sample = "Hello мир 中文 🚀!"
bs = light.Stream("gpt-4o")
raw_sample = utf8_sample.encode("utf-8")
for i in range(len(raw_sample)):
    bs.push_bytes(raw_sample[i : i + 1])
    if i == len(raw_sample) - 3:
        bs_copy = bs.copy()
        assert bs_copy.pending_bytes == bs.pending_bytes
assert bs.pending_bytes == 0
assert bs.finish() == light.Estimator("gpt-4o", "full").tokens(utf8_sample)
for i in range(len(raw_sample) - 2, len(raw_sample)):
    bs_copy.push_bytes(raw_sample[i : i + 1])
assert bs_copy.finish() == light.Estimator("gpt-4o", "full").tokens(utf8_sample)
trunc_bs = light.Stream("gpt-4o")
trunc_bs.push_bytes("🚀".encode("utf-8")[:2])
assert trunc_bs.pending_bytes == 2
try:
    trunc_bs.finish()
    raise AssertionError("incomplete UTF-8 finish accepted")
except ValueError:
    pass
try:
    trunc_bs.push("a")
    raise AssertionError("push during pending UTF-8 accepted")
except ValueError:
    pass
try:
    trunc_bs.push_bytes(b"\xff")
    raise AssertionError("invalid UTF-8 push_bytes accepted")
except ValueError:
    assert trunc_bs.pending_bytes == 2
assert v3_o.fits("hello world", 2) and not v3_o.fits("hello world", 1)
doc_py = "The quick brown fox jumps over 123 lazy dogs! 中文🚀\n" * 40
cut_py = v3_o.prefix_within_tokens(doc_py, 32)
assert 0 < cut_py < len(doc_py.encode())
trunc_py = v3_o.truncate(doc_py, 32)
assert light.Estimator("gpt-4o", "full").tokens(trunc_py) <= 32
assert v3_o.truncate(doc_py.encode(), 32) == trunc_py.encode()
pieces_py = list(v3_o.chunks(doc_py, 32))
assert "".join(pieces_py) == doc_py and len(pieces_py) >= 4
ov_py = list(v3_o.chunks("First paragraph here.\n\nSecond paragraph has more words to chunk cleanly.", 10, overlap_tokens=3, boundary="word"))
assert len(ov_py) >= 2 and ov_py[0].endswith((" ", "\n"))
assert v3_o.tools_tokens([{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object"}}}]) > 20
# Optional None fields in Pydantic/OpenAI tool schemas & huge >2^64 budgets must never crash or wrap!
assert v3_o.tools_tokens([{"name": "ping", "description": None, "parameters": None}]) > 0
assert v3_o.tools_tokens([{"name": None, "description": None}]) > 0
assert v3_o.prefix_within_tokens("hello", 2**100) == 5
assert v3_o.truncate("hello", 2**64) == "hello"
assert list(v3_o.chunks("hello world", 2**64, overlap_tokens=2**64)) == ["hello world"]
try:
    v3_o.resume("hello", 2**64 + 2)
    raise AssertionError("resume >2^64 should fail")
except ValueError:
    pass
# Re-entrant custom Mapping mutating messages list during chat_tokens / fit_messages must never crash!
from collections.abc import Mapping as _Mapping
class _MutatingMsg(_Mapping):
    def __init__(self, host, data):
        self._host = host
        self._data = data
    def __getitem__(self, k):
        return self._data[k]
    def __iter__(self):
        return iter(self._data)
    def __len__(self):
        return len(self._data)
    def get(self, k, default=None):
        if k == "content" and len(self._host) > 1:
            self._host.pop()
        return self._data.get(k, default)
_mut_chat = []
_mut_chat.append(_MutatingMsg(_mut_chat, {"role": "user", "content": "hi"}))
_mut_chat.append({"role": "user", "content": "gone"})
assert v3_o.chat_tokens(_mut_chat) > 0
fit_msgs = [
    {"role": "system", "content": "Be concise."},
    {"role": "user", "content": "Old message one with extra words."},
    {"role": "assistant", "content": "Old reply one with extra words."},
    {"role": "user", "content": "Latest question."},
]
plan_py = v3_o.fit_messages(fit_msgs, v3_o.chat_tokens([fit_msgs[0], fit_msgs[-1]]) + 1, keep_leading=1)
assert plan_py.dropped_count == 2 and plan_py.kept_count == 2 and plan_py.drop_start == 1 and plan_py.drop_end == 3
# Exercise handle-free Stream and associative Fragment monoid!
v3_full = light.Estimator("claude-modern", "full")
st = v3_full.stream()
st.push("You are a helpful ")
snap = st.copy()
st.push("assistant! 中文🚀")
assert st.tokens() == v3_full.tokens("You are a helpful assistant! 中文🚀")
assert snap.tokens() == v3_full.tokens("You are a helpful ")
rst = v3_full.resume("You are a helpful ", snap.tokens())
assert abs(rst.push("assistant! 中文🚀") - st.tokens()) <= 1
assert (
    abs(
        light.Stream.resume(
            "You are a helpful ", snap.tokens(), "claude-modern"
        ).push("assistant! 中文🚀")
        - st.tokens()
    )
    <= 1
)
assert (
    light.Stream.resume_for_model("hello ", 1, "unknown-future-model").family
    == "universal"
)
f_sys = v3_full.prepare("You are a helpful assistant.\n")
f_suf = v3_full.prepare("\nBe concise.")
assert f_sys.splice("Explain Rust.", f_suf) == v3_full.tokens(
    "You are a helpful assistant.\nExplain Rust.\nBe concise."
)
f_joined = f_sys.join(v3_full.prepare("Explain Rust."))
assert f_joined.tokens() == v3_full.tokens(
    "You are a helpful assistant.\nExplain Rust."
)
assert abs(f_joined.averaged_tokens() - f_joined.tokens()) <= 2
# Exercise chat message estimation and metadata-only media accounting.
msgs = [
    {"role": "system", "content": "Be concise."},
    {"role": "user", "content": "hello world", "name": "alice"},
]
chat_res = v3_o.chat_estimate(msgs)
assert chat_res.method == "tocolo-light-chat-v1" and chat_res.framing_tokens == 10
assert chat_res.tokens == v3_o.chat_tokens(msgs) and chat_res.message_count == 2
assert v3_o.chat_tokens([]) == 0
# Assistant tool-call messages with content=None & OpenAI/Anthropic multimodal content arrays
assert v3_o.chat_tokens([{"role": "assistant", "content": None}]) == v3_o.chat_tokens(
    [{"role": "assistant", "content": ""}]
)
mm_msgs = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "hello world"},
            {"type": "image_url", "image_url": {"url": "https://example.com/x.png"}},
        ],
    }
]
assert v3_o.chat_tokens(mm_msgs) == v3_o.chat_tokens(
    [{"role": "user", "content": "hello world"}]
)
assert v3_o.fit_messages(mm_msgs, 100, keep_leading=0).total_tokens == v3_o.chat_tokens(mm_msgs)
m_gpt = light.MediaEstimator("gpt-6-astra")
assert m_gpt.profile == "gpt-6" and m_gpt.image(2048, 2048, "high").image == 3000
m_4o = light.MediaEstimator("gpt-4o")
assert m_4o.profile == "gpt-4o" and m_4o.image(1024, 1024, "high").image == 765
assert light.MediaEstimator("gpt-5").image(1024, 1024, "auto").image == 630
assert light.MediaEstimator("o3").image(1024, 1024, "high").image == 675
m_gem = light.MediaEstimator("google/gemini-3-flash-preview")
vid = m_gem.video(320, 176, 10_000, "auto", True)
assert (vid.video, vid.audio, vid.total) == (660, 250, 910)
m_gemma = light.MediaEstimator("gemma-4-e2b-it")
aud = m_gemma.audio(480_001, 16_000)
assert aud.audio == 750 and aud.clipped_audio
for bad in [
    lambda: light.MediaEstimator("o200k"),
    lambda: m_gem.video(320, 176, 10_000, soundtrack="false"),  # type: ignore[arg-type]
    lambda: m_gem.video(320, 176, 10_000, soundtrack=1),  # type: ignore[arg-type]
    lambda: m_gpt.image(0, 60),
    lambda: light.Estimator("unknown"),
    lambda: light.Estimator("o200k", "turbo"),
    lambda: light.estimate(b"abc\xff"),
    lambda: v3_o.tokens_batch(["ok", b"\xff"]),
    lambda: light.tokens_range_batch(["ok", b"\xff"]),
    lambda: light.tokens_range_batch(["ok"], "turbo"),
    lambda: v3_o.prefix_within_tokens(b"\xff", 5),
    lambda: v3_o.fits("hello", -1),
    lambda: v3_o.resume("hello", 0),
    lambda: v3_o.resume("", 1),
    lambda: v3_o.resume(b"\xff", 1),
    lambda: f_sys.join(v3_o.prepare("wrong family")),
    lambda: list(v3_o.chunks("\ud800", 0)),
]:
    try:
        bad()
    except (ValueError, TypeError, UnicodeEncodeError):
        pass
    else:
        raise AssertionError("Invalid unified input accepted")

# Wave 4 regressions: generator input & dropped invalid turns parity between abi3 and portable
gen_plan = v3_o.fit_messages(
    ({"role": "user", "content": f"msg {i}"} for i in range(5)),
    200,
    keep_leading=1,
)
assert gen_plan.kept_count == 5 and gen_plan.dropped_count == 0
drop_bytes_plan = v3_o.fit_messages(
    [
        {"role": "system", "content": "hi"},
        {"role": "user", "content": b"\xff\xfe"},
        {"role": "user", "content": "word " * 50},
    ],
    60,
    keep_leading=1,
)
assert drop_bytes_plan.kept_leading == 1 and drop_bytes_plan.dropped_count == 2
drop_name_plan = v3_o.fit_messages(
    [
        {"role": "system", "content": "hi"},
        {"role": "user", "content": "old", "name": 12345},
        {"role": "user", "content": "word " * 50},
    ],
    60,
    keep_leading=1,
)
assert drop_name_plan.kept_leading == 1 and drop_name_plan.dropped_count == 2
if light._accelerator is not None:
    for neg_call in [
        lambda: light._accelerator.fit_messages_v3(0, 4, [{"role": "user", "content": "hi"}], -5, 1),
        lambda: light._accelerator.fit_messages_v3(0, 4, [{"role": "user", "content": "hi"}], 100, -(1 << 100)),
    ]:
        try:
            neg_call()
        except ValueError:
            pass
        else:
            raise AssertionError("Direct accelerator accepted negative fit_messages argument")

# Wave 7 regressions: tuple messages in abi3, non-mapping rejections, surrogate role,
# tools_tokens parameters=None fallback to input_schema, str/bytes subclasses, & multithreading.
import threading

tup_msgs = [("system", "Be concise."), ("user", "Hello!", "alice")]
dict_msgs = [
    {"role": "system", "content": "Be concise."},
    {"role": "user", "content": "Hello!", "name": "alice"},
]
assert v3_o.chat_tokens(tup_msgs) == v3_o.chat_tokens(dict_msgs)
assert v3_o.chat_estimate(tup_msgs) == v3_o.chat_estimate(dict_msgs)
assert v3_o.fit_messages(tup_msgs, 500) == v3_o.fit_messages(dict_msgs, 500)
for bad_msg_call in [
    lambda: v3_o.chat_tokens([["user", "hi"]]),
    lambda: v3_o.chat_tokens(["hello"]),
    lambda: v3_o.chat_tokens([{"role": "user", "content": [["text", "hi"]]}]),
    lambda: v3_o.chat_tokens([{"role": "user", "content": ["hi"]}]),
    lambda: v3_o.fit_messages([["user", "hi"]], 100),
    lambda: v3_o.fit_messages(["hello"], 100),
    lambda: v3_o.fit_messages([{"role": ["user"], "content": "hi"}], 100),
]:
    try:
        bad_msg_call()
    except TypeError:
        pass
    else:
        raise AssertionError("Non-mapping message or content block accepted")
for sur_call in [
    lambda: v3_o.chat_tokens([{"role": "\ud800", "content": "hi"}]),
    lambda: v3_o.fit_messages([{"role": "\ud800", "content": "hi"}], 100),
]:
    try:
        sur_call()
    except UnicodeEncodeError:
        pass
    else:
        raise AssertionError("Surrogate role did not raise UnicodeEncodeError")

schema_dict = {"type": "object", "properties": {"q": {"type": "string"}}}
assert v3_o.tools_tokens(
    [{"name": "search", "parameters": None, "input_schema": schema_dict}]
) == v3_o.tools_tokens([{"name": "search", "input_schema": schema_dict}])


class _FakeStr(str):
    def encode(self, *a, **k):
        return b"HACKED"

    def __len__(self):
        return 0

    def isascii(self):
        return True


class _FakeBytes(bytes):
    def __len__(self):
        return 0


_fs = _FakeStr("hello world 中文🚀")
_fb = _FakeBytes(b"hello world")
assert v3_o.tokens(_fs) == v3_o.tokens("hello world 中文🚀")
assert v3_o.fits(_fs, 1) is False
assert v3_o.tokens(_fb) == v3_o.tokens(b"hello world")
assert v3_o.tokens_batch([_fb]) == v3_o.tokens_batch([b"hello world"])
assert light.tokens_range_batch([_fb]) == light.tokens_range_batch([b"hello world"])

_big = "The quick brown fox jumps over 123 lazy dogs! 中文🚀\n" * 400
_big_b = _big.encode("utf-8")
_exp_full = light.Estimator("gpt-4o", "full").tokens(_big)
_exp_rng = light.tokens_range(_big)
_exp_chat = v3_o.chat_tokens([{"role": "user", "content": _big}])
_thread_errs: list[Exception] = []


def _mt_worker() -> None:
    try:
        ef = light.Estimator("gpt-4o", "full")
        for _ in range(12):
            assert ef.tokens(_big) == _exp_full
            assert ef.tokens(_big_b) == _exp_full
            assert ef.tokens_batch([_big, _big_b]) == [_exp_full, _exp_full]
            assert light.tokens_range(_big) == _exp_rng
            assert light.tokens_range_batch([_big, _big_b]) == [_exp_rng, _exp_rng]
            assert v3_o.chat_tokens([{"role": "user", "content": _big}]) == _exp_chat
            st = ef.stream()
            assert st.push(_big) == _exp_full
            assert ef.prepare(_big).tokens() == _exp_full
    except Exception as exc:
        _thread_errs.append(exc)


_threads = [threading.Thread(target=_mt_worker) for _ in range(4)]
for _t in _threads:
    _t.start()
for _t in _threads:
    _t.join()
assert not _thread_errs, f"Multithreaded worker errors: {_thread_errs}"

# A shared stream serializes native updates even if the backend drops the GIL.
# Identical inputs make the expected order independent of thread scheduling.
from copy import copy, deepcopy

_shared = v3_o.stream()
_gate = threading.Barrier(4)
_piece = _big * 4
_control = v3_o.stream()
_expected = [_control.push(_piece) for _ in range(16)]


def _shared_worker(i: int) -> list[int]:
    _gate.wait(timeout=60)
    result = []
    for _ in range(4):
        value = _shared.push(_piece) if i % 2 else _shared.push_bytes(_piece.encode())
        result.append(value)
        assert _shared.copy().tokens() in _expected
    return result


with ThreadPoolExecutor(max_workers=4) as _pool:
    _groups = list(_pool.map(_shared_worker, range(4)))
assert sorted(x for group in _groups for x in group) == sorted(_expected)
assert _shared.finish() == _expected[-1]
for _clone in (copy(_shared), deepcopy(_shared)):
    _clone.push(_piece)
    assert _shared.tokens() == _expected[-1]

# Wave 12 regressions: ChatEstimate.total_bytes with multimodal + bytes + non-ASCII,
# Stream.copy() with pending bytes & strided/sliced memoryview, Mapping subclasses.
from collections import UserDict
from types import MappingProxyType

_mm_msgs = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "中文🚀"},
            {"type": "image_url", "url": "https://example.invalid/x.png"},
            {"type": "input_text", "text": b"abc"},
        ],
        "name": "é",
    }
]
_ce = v3_o.chat_estimate(_mm_msgs)
assert _ce.total_bytes == len(b"user") + len("中文🚀".encode()) + 3 + len("é".encode())
assert v3_o.chat_tokens([MappingProxyType({"role": "user", "content": "hi"})]) == v3_o.chat_tokens(
    [{"role": "user", "content": "hi"}]
)
assert v3_o.chat_tokens([UserDict({"role": "user", "content": "hi"})]) == v3_o.chat_tokens(
    [{"role": "user", "content": "hi"}]
)
_st_mv = v3_o.stream()
_mv = memoryview(b"XXhello \xf0\x9f\x9a\x80YY")[2:-2]
_st_mv.push_bytes(_mv[:8])
assert _st_mv.pending_bytes == 2
_st_mv_cp = _st_mv.copy()
assert _st_mv_cp.pending_bytes == 2
_st_mv.push_bytes(_mv[8:])
assert _st_mv.finish() == light.Estimator("gpt-4o", "full").tokens("hello 🚀")
_st_mv_cp.push_bytes(_mv[8:])
assert _st_mv_cp.finish() == _st_mv.tokens()
_st_strided = v3_o.stream()
assert _st_strided.push_bytes(memoryview(b"hXeXlXlXo")[::2]) == light.Estimator("gpt-4o", "full").tokens("hello")

# Wave 21 regressions: unhashable content block type, strict=1 non-bool rejection on shorthands,
# str/bytes subclass safety in chunks() & push_bytes(), Fragment.join overflow & splice mismatch.
assert v3_o.chat_tokens(
    [{"role": "user", "content": [{"type": ["unhashable"], "text": "skip"}, {"type": "text", "text": "hello"}]}]
) == v3_o.chat_tokens([{"role": "user", "content": "hello"}])
for _bad_strict in [
    lambda: light.tokens("hi", strict=1),  # type: ignore[arg-type]
    lambda: light.estimate("hi", strict="yes"),  # type: ignore[arg-type]
    lambda: light.tokens_batch(["hi"], strict=1),  # type: ignore[arg-type]
]:
    try:
        _bad_strict()
    except TypeError:
        pass
    else:
        raise AssertionError("Non-bool strict accepted on universal shorthand")
assert list(v3_o.chunks(_FakeStr("hello world"), 2)) == list(v3_o.chunks("hello world", 2))
assert list(v3_o.chunks(_FakeStr("hello world 中文🚀"), 2)) == list(v3_o.chunks("hello world 中文🚀", 2))
assert v3_o.truncate(_FakeStr("hello world"), 1) == v3_o.truncate("hello world", 1)
assert v3_o.truncate(_FakeStr("hello world"), 100) == "hello world"
assert v3_o.truncate(_FakeBytes(b"hello world"), 1) == v3_o.truncate(b"hello world", 1)
assert v3_o.truncate(_FakeBytes(b"hello world"), 100) == b"hello world"
_st_fb = v3_o.stream()
assert _st_fb.push_bytes(_fb) == light.Estimator("gpt-4o", "full").tokens("hello world")
assert _st_fb.finish() == light.Estimator("gpt-4o", "full").tokens("hello world")
try:
    f_sys.splice("mid", v3_o.prepare("wrong family"))
    raise AssertionError("Cross-family Fragment.splice accepted")
except ValueError:
    pass
try:
    f_sys.splice("mid", "not a fragment")  # type: ignore[arg-type]
    raise AssertionError("Non-Fragment splice suffix accepted")
except TypeError:
    pass
try:
    _big_frag = v3_o.prepare("a ")
    for _ in range(70):
        _big_frag = _big_frag.join(_big_frag)
    raise AssertionError("Fragment.join overflow did not raise ValueError")
except ValueError:
    pass
if light._accelerator is not None:
    for _bool_call in [
        lambda: light._accelerator.prefix_v3(0, "hello", True),
        lambda: light._accelerator.overlap_v3(0, "hello", 0, 5, True, 0),
        lambda: light._accelerator.stream_resume(0, "hello", True),
        lambda: light._accelerator.fit_messages_v3(0, 4, [{"role": "user", "content": "hi"}], True, 1),
        lambda: light._accelerator.fit_messages_v3(0, 4, [{"role": "user", "content": "hi"}], 100, True),
    ]:
        try:
            _bool_call()
        except ValueError:
            pass
        else:
            raise AssertionError("Direct accelerator accepted bool as integer")

backend = "abi3" if light._accelerator else "portable"

# Reverse traversal must remember what a generator yielded, including nested
# content blocks. Reuse of an input object must not turn into repeated last turns.
def changing_turns(as_tuple):
    block = {"type": "text"}
    msg = {"role": "user", "content": [block]}
    for content in ("abc", "foo " * 80, "x"):
        block["text"] = content
        yield ("user", msg["content"]) if as_tuple else msg


for tuple_turns in [False, True]:
    expected = v3_o.chat_tokens(changing_turns(tuple_turns))
    result = v3_o.fit_messages(changing_turns(tuple_turns), 5_000, keep_leading=0)
    assert result.total_tokens == expected


class InterruptOnce(UserDict):
    calls = 0

    def get(self, key, *args):
        self.calls += 1
        if self.calls == 1:
            raise self.problem("stop")
        return super().get(key, *args)


for problem in [ValueError, KeyboardInterrupt]:
    custom = InterruptOnce({"role": "user", "content": "hello"})
    custom.problem = problem
    assert v3_o.fit_messages([custom, ("user", "large " * 200)], 25, keep_leading=0).kept_count == 0
    assert custom.calls == 0
    try:
        v3_o.fit_messages([custom], 100, keep_leading=0)
    except problem as exc:
        assert str(exc) == "stop"
    else:
        raise AssertionError("mapping exception swallowed")
    assert custom.calls == 1

if light._accelerator is not None:
    import gc
    import importlib

    original = light._accelerator
    key = original.__name__
    expected = original.chat_collect_v3(0, 4, fit_msgs, True)
    try:
        del sys.modules[key]
        second = importlib.import_module(key)
        assert second is not original
        assert second.chat_collect_v3(0, 4, fit_msgs, True) == expected
    finally:
        sys.modules[key] = light._accelerator = original
    del second
    gc.collect()
    assert original.chat_collect_v3(0, 4, fit_msgs, True) == expected

if sys.version_info >= (3, 14) and sys.implementation.name == "cpython":
    from concurrent import interpreters

    isolated = interpreters.create()
    try:
        isolated.exec("import tocolo_light as t; assert t.tokens('hello world') == 2")
    finally:
        isolated.close()

# Custom __eq__ objects and str subclasses cannot spoof defaults or enum options.
from unittest.mock import ANY as _ANY


class _LyingStr(str):
    def __eq__(self, _other):
        return True


class _SubStr(str):
    pass


for bad_model in (_ANY,):
    for fn in (light.tokens, light.estimate):
        try:
            fn("hello", model=bad_model)
            raise AssertionError(f"{fn.__name__} accepted non-str model")
        except TypeError:
            pass
    try:
        light.tokens_batch(["hello"], model=bad_model)
        raise AssertionError("tokens_batch accepted non-str model")
    except TypeError:
        pass

_eq_sample = "fn main() { println!(\"hello world 12345\"); } // test comment\n" * 20
assert light.tokens(_eq_sample, model=_LyingStr("gpt-4o")) == light.Estimator("gpt-4o").tokens(_eq_sample)
assert light.estimate(_eq_sample, model=_LyingStr("gpt-4o")).family == "o200k"
assert light.tokens_batch([_eq_sample], model=_LyingStr("gpt-4o")) == [light.Estimator("gpt-4o").tokens(_eq_sample)]
assert light.Estimator("universal", mode=_SubStr("full")).mode == "full"
assert light.V1Estimator("o200k", mode=_SubStr("fast")).mode == "fast"
assert light.MediaEstimator("gpt-4o").image(512, 512, detail=_SubStr("low")).total > 0

for bad_enum in (_ANY, _LyingStr("bogus")):
    for check in (
        lambda v=bad_enum: light.Estimator("universal", mode=v),
        lambda v=bad_enum: light.V1Estimator("o200k", mode=v),
        lambda v=bad_enum: light.tokens_range("hello", mode=v),
        lambda v=bad_enum: light.tokens_range_batch(["hello"], mode=v),
        lambda v=bad_enum: v3_o.prefix_within_tokens("hello world", 1, boundary=v),
        lambda v=bad_enum: list(v3_o.chunks("hello world", 1, boundary=v)),
        lambda v=bad_enum: light.MediaEstimator("gpt-4o").image(512, 512, detail=v),
        lambda v=bad_enum: light.MediaEstimator("gpt-4o").video(512, 512, 1000, detail=v),
    ):
        try:
            check()
            raise AssertionError("enum check accepted spoofed equality")
        except ValueError:
            pass

if light._accelerator is not None:
    for bad_known in (-1, 1 << 80):
        try:
            light._accelerator.stream_resume(0, "hello", bad_known)
            raise AssertionError("stream_resume accepted out-of-range known_tokens")
        except ValueError:
            pass

print(f"Python {sys.version.split()[0]} {backend} OK · {len(rows)} v1 and {len(v3_rows)} v3 vectors + unified checks")
