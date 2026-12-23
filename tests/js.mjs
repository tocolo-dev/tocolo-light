import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { runInNewContext } from "node:vm";
import * as esm from "tocolo-light";
import * as browser from "tocolo-light/browser";
import * as universal from "tocolo-light/universal";

const require = createRequire(import.meta.url);
const cjs = require("tocolo-light");
const universalCjs = require("tocolo-light/universal");
// Retry after a loader failure must repeat all initialization checks.
{
  const entry = require.resolve("tocolo-light/universal");
  const isolated = {
    module: { exports: {} }, __dirname: dirname(entry), require, Buffer, TextEncoder, TextDecoder,
    WebAssembly: {
      Module: class {},
      Instance: class { exports = { tocolo_light_v1_abi_version: () => 2 }; },
    },
  };
  runInNewContext(readFileSync(entry, "utf8"), isolated);
  const lib = isolated.module.exports;
  for (let i = 0; i < 2; ++i) assert.throws(() => lib.families(), /Incompatible Tocolo Light ABI/);
  isolated.WebAssembly = WebAssembly;
  assert.equal(lib.tokens("ok"), universalCjs.tokens("ok"));
}
// Node VM contexts and browser frames have distinct typed-array constructors.
{
  const foreign = runInNewContext("new Uint8Array([255, 104, 101, 108, 108, 111, 255]).subarray(1, 6)");
  const tagged = new Uint16Array([65]);
  Object.defineProperty(tagged, Symbol.toStringTag, { value: "Uint8Array" });
  for (const lib of [cjs, esm, browser, universal, universalCjs]) {
    const est = new lib.Estimator();
    assert.equal(est.tokens(foreign), est.tokens("hello"));
    assert.deepEqual(est.tokensBatch([foreign, "hello"]), est.tokensBatch(["hello", "hello"]));
    assert.equal(est.stream().pushBytes(foreign), est.stream().push("hello"));
    const msg = content => [{ role: "user", content }];
    assert.equal(est.chatTokens(msg(foreign)), est.chatTokens(msg("hello")));
    assert.deepEqual(est.fitMessages(msg(foreign), 20), est.fitMessages(msg("hello"), 20));
    if (lib.tokensRangeBatch) assert.deepEqual(lib.tokensRangeBatch([foreign]), [lib.tokensRange("hello")]);
    for (const invalid of [tagged, new DataView(new ArrayBuffer(2)), new Int8Array([65])])
      assert.throws(() => est.tokens(invalid), TypeError);
  }
}
const rows = readFileSync(process.argv[2], "utf8").trim().split("\n");
assert.ok(rows.length >= 64);
const current = readFileSync(join(dirname(process.argv[2]), "contract-v3.tsv"), "utf8").trim().split(/\r?\n/);
assert.equal(current.length, 100);
for (const row of current) {
  const [model, mode, hex, repeat, family, ...values] = row.split("\t");
  const [tokens, sampledBytes, totalBytes, full, low, median, high, limit, cut, chat] = values.map(Number);
  const text = (hex === "-" ? "" : Buffer.from(hex, "hex").toString("utf8")).repeat(+repeat);
  const bytes = Buffer.from(text);
  const libs = model === "universal" ? [cjs, esm, browser, universal, universalCjs] : [cjs, esm, browser];
  for (const lib of libs) {
    const est = new lib.Estimator(model, mode);
    assert.deepEqual(est.estimate(text), {tokens, quality: "estimate", method: "tocolo-light-v3",
      family, mode, sampledBytes, totalBytes, sampled: sampledBytes < totalBytes});
    assert.deepEqual(est.tokensBatch([text, bytes]), [tokens, tokens]);
    assert.equal(est.stream().push(text), full);
    assert.equal(est.prepare(bytes).tokens(), full);
    if (lib.tokensRange) assert.deepEqual(lib.tokensRange(text, mode), {low, median, high});
    assert.equal(est.prefixWithinTokens(text, limit), cut);
    assert.deepEqual(Buffer.from(est.truncate(text, limit)), bytes.subarray(0, cut));
    assert.equal(est.chatTokens([{role: "user", content: text}]), chat);
  }
}
const chatRows = readFileSync(join(dirname(process.argv[2]), "chat.tsv"), "utf8").trim().split("\n");
for (const row of chatRows) {
  const [model, mode, chat, tools, json] = row.split("\t");
  const data = JSON.parse(json);
  const libs = model === "universal" ? [cjs, esm, browser, universal, universalCjs] : [cjs, esm, browser];
  for (const lib of libs) {
    const est = new lib.Estimator(model, mode);
    assert.equal(est.chatTokens(data.messages), +chat);
    assert.equal(est.toolsTokens(data.tools ?? []), +tools);
  }
}
for (const lib of [cjs, esm, browser]) {
  for (const row of rows) {
    const [model, mode, hex, n, family, tokens, sampled, total] = row.split("\t");
    const text = (hex === "-" ? "" : Buffer.from(hex, "hex").toString("utf8")).repeat(+n);
    const c = new lib.V1Estimator(model, mode);
    const result = c.estimate(text);
    assert.deepEqual(result, {tokens:+tokens, quality:"estimate", method:"tocolo-light-v1",
      family, mode, sampledBytes:+sampled, totalBytes:+total, sampled:+sampled < +total});
    assert.deepEqual(result, c.estimate(Buffer.from(text)));
    assert.equal(c.tokens(text), +tokens);
    assert.equal(c.family, family);
    assert.equal(c.mode, mode);
  }
  assert.equal(lib.families().length, 26);
  assert.equal(lib.estimateV1("hello world").tokens, 2);
  assert.throws(() => new lib.V1Estimator(""), RangeError);
  assert.throws(() => new lib.V1Estimator("o200k", "turbo"), RangeError);
  assert.throws(() => lib.estimateV1(new Uint8Array([255])), TypeError);
  assert.throws(() => lib.estimateV1("\ud800"), TypeError);
  assert.throws(() => lib.estimateV1(4), TypeError);
  assert.equal(lib.estimateV1("123".repeat(1000000)).tokens, 1000000);
  assert.equal(lib.estimateV1("abc").totalBytes, 3);
}
for (const lib of [cjs, esm, browser]) {
  const uRes = lib.estimate("hello world from universal!");
  assert.equal(uRes.family, "universal");
  assert.equal(uRes.mode, "selective");
  assert.equal(uRes.method, "tocolo-light-v3");
  assert.equal(uRes.tokens, lib.tokens("hello world from universal!"));
  assert.equal(new lib.Estimator().family, "universal");
  assert.equal(new lib.Estimator("auto").family, "universal");
  assert.equal(new lib.Estimator("gpt").family, "o200k");
  assert.equal(new lib.Estimator("gemini").family, "gemini4");
  assert.equal(lib.Estimator.forModel("gpt-6-mini-2027").family, "o200k");
  assert.equal(lib.Estimator.forModel("future-unknown-2028").family, "universal");
  assert.equal(new lib.Estimator("future-model", "selective", { strict: false }).family, "universal");
  assert.equal(new lib.Stream().family, "universal");
  assert.equal(new lib.Fragment("hi").family, "universal");
  for (const mode of ["selective", "balanced", "fast", "full", "tiny"]) {
    const v3 = new lib.Estimator("claude-modern", mode);
    const res = v3.estimate("hello world");
    assert.equal(res.method, "tocolo-light-v3");
    assert.equal(res.family, "claude-modern");
    assert.equal(res.mode, mode);
    assert.equal(res.tokens, v3.tokens("hello world"));
    assert.equal(res.tokens, lib.estimate("hello world", "claude-modern", mode).tokens);
    assert.equal(res.sampled, false);
  }
  const glm = new lib.Estimator("glm5");
  assert.equal(glm.tokens("0".repeat(100)), 34);
  assert.equal(glm.tokens("7".repeat(100)), 67);
  const o = new lib.Estimator("gpt-4o", "selective");
  assert.deepEqual(o.tokensBatch([]), []);
  assert.deepEqual(o.tokensBatch(["hello world", Buffer.from("fn main() {}"), "中文🚀", ""]),
    [o.tokens("hello world"), o.tokens("fn main() {}"), o.tokens("中文🚀"), 0]);
  assert.deepEqual(lib.tokensBatch(["hello world", "中文🚀"]),
    [lib.tokens("hello world"), lib.tokens("中文🚀")]);
  // Multi-tile (>256 items) bit-exactness across short/medium/long + Unicode.
  const manyBatch = Array.from({ length: 300 }, (_, i) =>
    i % 3 === 0 ? `short #${i}` : i % 3 === 1 ? `中文🚀 item ${i} `.repeat(12) : "word ".repeat(140) + i
  );
  assert.deepEqual(o.tokensBatch(manyBatch), manyBatch.map((s) => o.tokens(s)));
  const shortNul = ["a", "b\0c", "中文🚀", "", "e", "f"];
  assert.deepEqual(o.tokensBatch(shortNul), shortNul.map((s) => o.tokens(s)));
  const shortAsc = ["one", "two", "three", "four", "five", ""];
  assert.deepEqual(o.tokensBatch(shortAsc), shortAsc.map((s) => o.tokens(s)));
  const shortUni = ["中文", "🚀✨", "café", "日本語", "ok", ""];
  assert.deepEqual(o.tokensBatch(shortUni), shortUni.map((s) => o.tokens(s)));
  assert.throws(() => o.tokensBatch(["ok", "\ud800"]), TypeError);
  assert.throws(() => o.tokensBatch(["ok", new Uint8Array([255])]), TypeError);
  assert.throws(() => o.tokensBatch(["ok", 42]), TypeError);
  const rng = lib.tokensRange("hello world 中文🚀");
  assert.ok(rng.low > 0 && rng.low <= rng.median && rng.median <= rng.high);
  assert.equal(rng.median, lib.tokens("hello world 中文🚀"));
  assert.deepEqual(lib.tokensRange(""), { low: 0, median: 0, high: 0 });
  assert.deepEqual(lib.tokensRangeBatch([]), []);
  assert.deepEqual(
    lib.tokensRangeBatch(["hello world", Buffer.from("fn main() {}"), "中文🚀", ""]),
    ["hello world", "fn main() {}", "中文🚀", ""].map((s) => lib.tokensRange(s)),
  );
  assert.deepEqual(
    lib.tokensRangeBatch(manyBatch),
    manyBatch.map((s) => lib.tokensRange(s)),
  );
  assert.deepEqual(
    lib.tokensRangeBatch(shortNul, "balanced"),
    shortNul.map((s) => lib.tokensRange(s, "balanced")),
  );
  assert.throws(() => lib.tokensRangeBatch(["ok", "\ud800"]), TypeError);
  assert.throws(() => lib.tokensRangeBatch(["ok", new Uint8Array([255])]), TypeError);
  assert.throws(() => lib.tokensRangeBatch(["ok"], "turbo"), RangeError);
  const byteSample = "Hello мир 中文 🚀!";
  const rawBytes = new TextEncoder().encode(byteSample);
  const bs = new lib.Stream("gpt-4o");
  let bsCopy;
  for (let i = 0; i < rawBytes.length; i++) {
    bs.pushBytes(rawBytes.subarray(i, i + 1));
    if (i === rawBytes.length - 3) bsCopy = bs.copy();
  }
  assert.equal(bs.pendingBytes, 0);
  const expectedByteTokens = new lib.Estimator("gpt-4o", "full").tokens(byteSample);
  assert.equal(bs.finish(), expectedByteTokens);
  for (let i = rawBytes.length - 2; i < rawBytes.length; i++) {
    bsCopy.pushBytes(rawBytes.subarray(i, i + 1));
  }
  assert.equal(bsCopy.finish(), expectedByteTokens);
  const badBs = new lib.Stream("gpt-4o");
  badBs.pushBytes(new TextEncoder().encode("🚀").subarray(0, 2));
  assert.equal(badBs.pendingBytes, 2);
  assert.throws(() => badBs.finish(), TypeError);
  assert.throws(() => badBs.push("a"), TypeError);
  assert.throws(() => badBs.pushBytes(new Uint8Array([0xff])), TypeError);
  assert.equal(badBs.pendingBytes, 2);
  assert.equal(o.fits("hello world", 2), true);
  assert.equal(o.fits("hello world", 1), false);
  assert.equal(o.fits("hello", 100), true);
  assert.throws(() => o.fits("\ud800", 100), TypeError);
  const doc = "The quick brown fox jumps over 123 lazy dogs! 中文🚀\n".repeat(30);
  const cut = o.prefixWithinTokens(doc, 32);
  assert.ok(cut > 0 && cut < Buffer.byteLength(doc));
  const trunc = o.truncate(doc, 32);
  assert.ok(new lib.Estimator("gpt-4o", "full").tokens(trunc) <= 32);
  const chunks = [...o.chunks(doc, 32)];
  assert.equal(chunks.join(""), doc);
  assert.ok(chunks.length >= 3);
  const ovChunks = [...o.chunks("First paragraph here.\n\nSecond paragraph has plenty of words to split cleanly.", 10, { overlapTokens: 3, boundary: "word" })];
  assert.ok(ovChunks.length >= 2);
  assert.ok(o.toolsTokens([{ type: "function", function: { name: "get_weather", description: "Get weather", parameters: { type: "object" } } }]) > 20);
  assert.ok(o.toolsTokens([{ name: "ping", description: null, parameters: () => {} }]) > 0);
  assert.throws(() => o.toolsTokens([{ name: 123 }]), TypeError);
  const fitList = [
    { role: "system", content: "Be concise." },
    { role: "user", content: "Old message one with extra words." },
    { role: "assistant", content: "Old reply one with extra words." },
    { role: "user", content: "Latest question." },
  ];
  const fit = o.fitMessages(fitList, o.chatTokens([fitList[0], fitList[3]]) + 1, 1);
  assert.equal(fit.droppedCount, 2);
  assert.equal(fit.keptCount, 2);
  const fullTokens = new lib.Estimator("gpt-4o", "full").tokens(doc);
  const st = o.stream();
  assert.equal(st.family, "o200k");
  assert.equal(st.tokens(), 0);
  const prefixTokens = st.push(doc.slice(0, 120));
  const cp = st.copy();
  st.push(Buffer.from(doc.slice(120)));
  assert.equal(st.tokens(), fullTokens);
  assert.equal(cp.push(doc.slice(120)), fullTokens);
  const rst = o.resume(doc.slice(0, 120), prefixTokens);
  assert.ok(Math.abs(rst.push(doc.slice(120)) - fullTokens) <= 1);
  assert.equal(lib.Stream.resumeForModel("hello ", 1, "unknown-future").family, "universal");
  assert.throws(() => o.resume("hello", 0), RangeError);
  assert.throws(() => o.resume("", 1), RangeError);
  assert.throws(() => o.resume(new Uint8Array([255]), 1), TypeError);
  const fa = o.prepare(doc.slice(0, 102));
  const fb = o.prepare(doc.slice(102, 306));
  const fc = new lib.Fragment(doc.slice(306), "gpt-4o");
  const joined = fa.join(fb).join(fc);
  assert.equal(joined.tokens(), fullTokens);
  assert.ok(Math.abs(joined.averagedTokens() - fullTokens) <= 2);
  assert.equal(fa.join(fb.join(fc)).tokens(), fullTokens);
  assert.equal(fa.splice(doc.slice(102, 306), fc), fullTokens);
  assert.throws(() => fa.join(new lib.Fragment("hi", "claude-modern")), RangeError);
  assert.throws(() => st.push(new Uint8Array([255])), TypeError);
  assert.throws(() => o.prepare("\ud800"), TypeError);
  assert.throws(() => new lib.Estimator("", "selective"), RangeError);
  assert.throws(() => new lib.Estimator("o200k", "turbo"), RangeError);
  assert.throws(() => lib.estimate(new Uint8Array([255])), TypeError);
  const chatEst = o.chatEstimate([
    { role: "system", content: "Be concise." },
    { role: "user", content: "hello world", name: "alice" },
  ]);
  assert.equal(chatEst.method, "tocolo-light-chat-v1");
  assert.equal(chatEst.framingTokens, 10);
  assert.equal(chatEst.tokens, o.chatTokens([
    { role: "system", content: "Be concise." },
    { role: "user", content: "hello world", name: "alice" },
  ]));
  assert.equal(o.chatTokens([]), 0);
  // OpenAI tool-call null content & multimodal content block arrays
  assert.equal(
    o.chatTokens([{ role: "assistant", content: null }]),
    o.chatTokens([{ role: "assistant", content: "" }]),
  );
  const mmMsgs = [
    {
      role: "user",
      content: [
        { type: "text", text: "hello world" },
        { type: "image_url", image_url: { url: "https://example.com/a.png" } },
      ],
    },
  ];
  assert.equal(o.chatTokens(mmMsgs), o.chatTokens([{ role: "user", content: "hello world" }]));
  assert.equal(o.fitMessages(mmMsgs, 100, 0).totalTokens, o.chatTokens(mmMsgs));
  // Stream.pushBytes preserves leading UTF-8 BOM even when chunk splits a trailing emoji
  const bomEmoji = new Uint8Array([0xef, 0xbb, 0xbf, 0xf0, 0x9f, 0x9a, 0x80]);
  const sWhole = new lib.Stream("o200k");
  const sSplit = new lib.Stream("o200k");
  sSplit.pushBytes(bomEmoji.subarray(0, 4));
  assert.equal(sSplit.pushBytes(bomEmoji.subarray(4)), sWhole.pushBytes(bomEmoji));
  // Reject non-safe integers (>= 2^53) instead of silently wrapping mod 2^64 in WASM
  assert.throws(() => o.prefixWithinTokens("hello world", 2 ** 64), RangeError);
  assert.throws(() => o.truncate("hello world", 2 ** 64), RangeError);
  const mGpt = new lib.MediaEstimator("gpt-6-astra");
  assert.equal(mGpt.profile, "gpt-6");
  assert.equal(mGpt.image(2048, 2048, "high").image, 3000);
  const mGem = new lib.MediaEstimator("google/gemini-3-flash-preview");
  assert.throws(() => mGem.audio(1e20, 16000), RangeError);
  const vid = mGem.video(320, 176, 10000, "auto", true);
  assert.equal(vid.video, 660);
  assert.equal(vid.audio, 250);
  assert.equal(vid.total, 910);
  const mGemma = new lib.MediaEstimator("gemma-4-e2b-it");
  const aud = mGemma.audio(480001, 16000);
  assert.equal(aud.audio, 750);
  assert.equal(aud.clippedAudio, true);
  assert.throws(() => new lib.MediaEstimator("o200k"), RangeError);
  // Wave 4 regressions: 4 KiB window-boundary lookahead parity for truncate() and chunks()
  const winDoc = "a".repeat(4096) + "\n\n" + "next paragraph ".repeat(100);
  for (const boundary of ["char", "word", "line", "paragraph"]) {
    const cut = o.prefixWithinTokens(winDoc, 511, boundary);
    const expected = Buffer.from(winDoc, "utf8").subarray(0, cut).toString("utf8");
    assert.equal(o.truncate(winDoc, 511, boundary), expected);
    const firstChunk = [...o.chunks(winDoc, 511, { boundary })][0];
    assert.equal(firstChunk, expected);
  }
  // Wave 4 regressions: fitMessages must not crash on invalid UTF-8 / bad name in dropped older turns
  const dropPlan = o.fitMessages([
    { role: "system", content: "hi" },
    { role: "user", content: new Uint8Array([0xff, 0xfe]) },
    { role: "user", content: "word ".repeat(50) },
  ], 60, 1);
  assert.equal(dropPlan.keptLeading, 1);
  assert.equal(dropPlan.droppedCount, 2);
  const dropNamePlan = o.fitMessages([
    { role: "system", content: "hi" },
    { role: "user", content: "old", name: 12345 },
    { role: "user", content: "word ".repeat(50) },
  ], 60, 1);
  assert.equal(dropNamePlan.keptLeading, 1);
  assert.equal(dropNamePlan.droppedCount, 2);
  // Wave 7 regressions: safe-integer media overflow, options validation, array tool.function
  assert.throws(() => mGem.audio(Number.MAX_SAFE_INTEGER, 1), RangeError);
  assert.equal(new lib.Estimator("gpt-4o", "selective", null).family, "o200k");
  assert.throws(() => new lib.Estimator("gpt-4o", "selective", 123), TypeError);
  assert.equal(
    o.toolsTokens([{ function: [1, 2, 3], name: "ok", description: "desc" }]),
    o.toolsTokens([{ name: "ok", description: "desc" }]),
  );
  // Wave 11 regression: CRLF (\r\n\r\n) paragraph boundary over 4 KiB lookahead window
  const crlfWinDoc = "a".repeat(4096) + "\r\n\r\n" + "next paragraph ".repeat(100);
  const crlfCut = o.prefixWithinTokens(crlfWinDoc, 515, "paragraph");
  const crlfExp = Buffer.from(crlfWinDoc, "utf8").subarray(0, crlfCut).toString("utf8");
  assert.equal(o.truncate(crlfWinDoc, 515, "paragraph"), crlfExp);
  assert.equal([...o.chunks(crlfWinDoc, 515, { boundary: "paragraph" })][0], crlfExp);
  // Wave 20 regressions: chunks non-object/array options rejected, SharedArrayBuffer pushBytes,
  // null-prototype chat/tool objects, non-zero byteOffset Uint8Array, null options fast path,
  // content part type:null parity, array message/tool/part rejection, Stream safe-int overflow
  assert.throws(() => [...o.chunks("hello world", 5, "word")], TypeError);
  assert.throws(() => [...o.chunks("hello world", 5, 123)], TypeError);
  assert.throws(() => [...o.chunks("hello world", 5, [])], TypeError);
  assert.throws(() => new lib.Estimator("gpt-4o", "selective", []), TypeError);
  assert.throws(() => o.chatTokens([["user", "hello"]]), TypeError);
  assert.throws(() => o.chatTokens([{ role: "user", content: [["text", "hello"]] }]), TypeError);
  assert.throws(() => o.toolsTokens([["fn"]]), TypeError);
  assert.throws(() => o.fitMessages([["user", "hello"]], 100, 1), TypeError);
  assert.equal(
    o.chatTokens([{ role: "user", content: [{ type: null, text: "hello world" }] }]),
    o.chatTokens([{ role: "user", content: "hello world" }]),
  );
  assert.equal(lib.tokens("hello world", "universal", "selective", null), lib.tokens("hello world"));
  const nullProtoMsg = Object.assign(Object.create(null), { role: "user", content: "hello world" });
  assert.equal(o.chatTokens([nullProtoMsg]), o.chatTokens([{ role: "user", content: "hello world" }]));
  const padded = new Uint8Array([0xff, ...Buffer.from("hello world", "utf8"), 0xff]);
  const sub = padded.subarray(1, 12);
  assert.equal(o.tokens(sub), 2);
  assert.equal(o.truncate(sub, 2).byteLength, 11);
  assert.throws(() => {
    let bigFrag = o.prepare("a ");
    for (let i = 0; i < 40; i++) bigFrag = bigFrag.join(bigFrag);
  }, RangeError);
  assert.throws(() => fa.splice("mid", new lib.Fragment("hi", "claude-modern")), RangeError);
  if (typeof SharedArrayBuffer === "function") {
    const sab = new SharedArrayBuffer(4);
    const sabView = new Uint8Array(sab);
    sabView.set([0xf0, 0x9f, 0x9a, 0x80]); // 🚀
    const sSab = new lib.Stream("o200k");
    sSab.pushBytes(sabView.subarray(0, 2));
    assert.equal(sSab.pushBytes(sabView.subarray(2)), new lib.Estimator("o200k", "full").tokens("🚀"));
    assert.equal(sSab.finish(), new lib.Estimator("o200k", "full").tokens("🚀"));
  }
}
// IO iterators can reuse both a message and a backing store across yields.
for (const lib of [cjs, esm, browser, universal, universalCjs]) {
  const est = new lib.Estimator();
  const values = ["a".repeat(96), "0".repeat(96)];
  class View extends Uint8Array {
    get byteLength() { return 0; }
  }
  const view = new View(Buffer.from("a🚀"));
  assert.deepEqual(est.estimate(view), est.estimate("a🚀"));
  assert.equal(est.stream().pushBytes(view), est.stream().push("a🚀"));
  function* refill() {
    const buf = Buffer.alloc(100).subarray(2, 98);
    for (const value of values) {
      buf.write(value);
      yield buf;
    }
    buf.fill(0xff); // The caller owns the buffer again.
  }
  assert.deepEqual(est.tokensBatch(refill()), values.map(v => est.tokens(v)));
  if (lib.tokensRangeBatch) {
    assert.deepEqual(lib.tokensRangeBatch(refill()), values.map(v => lib.tokensRange(v)));
  }
  function* messages() {
    const msg = {role: "user", content: [{type: "text"}]};
    for (const buf of refill()) {
      msg.content[0].text = buf;
      msg.name = buf;
      yield msg;
    }
  }
  const saved = values.map(value => ({role: "user", content: [{text: value}], name: value}));
  assert.deepEqual(est.chatEstimate(messages()), est.chatEstimate(saved));
  assert.deepEqual(est.fitMessages(messages(), 1000), est.fitMessages(saved, 1000));
  assert.throws(() => est.fitMessages({}, 100), TypeError);
  const huge = Buffer.from("long message ".repeat(100));
  for (const value of [huge, [{ type: "text", text: huge }]]) {
    let reads = 0;
    const message = {role: "user", get content() { return ++reads === 1 ? value : ""; }};
    const newest = {role: "user", content: "keep"};
    const plan = est.fitMessages([message, newest], 40, 0);
    assert.equal(reads, 1);
    assert.equal(plan.keptCount, 1);
    assert.equal(plan.totalTokens, est.chatTokens([newest]));
  }
  const image = {type: "image", get text() { throw new Error("irrelevant field"); }};
  const turns = [{role: "user", content: [image]}];
  assert.equal(est.fitMessages(turns.values(), 100).totalTokens, est.chatTokens(turns));
  let toolReads = 0;
  const tool = {name: "search", description: "Find a document", parameters: {q: "string"}};
  assert.equal(est.toolsTokens([{ get function() { return ++toolReads === 1 ? tool : null; }}]),
    est.toolsTokens([tool]));
  assert.equal(toolReads, 1);
  // Validate each tile before reading more of a large generator. Waiting
  // until the last item retains every document (or its serialized schema).
  function* fields(key) {
    yield {[key]: "\ud800"};
    for (let i = 0; i < 18; i++) yield {[key]: "a".repeat(65536)};
    throw new Error("consumed a generator past an invalid tile");
  }
  assert.throws(() => est.chatTokens(fields("content")), /surrogate/);
  assert.throws(() => est.chatEstimate(fields("name")), /surrogate/);
  assert.throws(() => est.toolsTokens(fields("description")), /surrogate/);
  const tools = Array.from({ length: 257 }, (_, i) => ({ name: "q" + i, description: "query" }));
  const { base } = est.toolOverhead();
  assert.equal(est.toolsTokens(tools.values()),
    base + tools.reduce((total, t) => total + est.toolsTokens([t]) - base, 0));
  const blocks = Array.from({ length: 513 }, (_, i) => ({ text: Buffer.from("a𝛀" + i) }));
  const multi = [{role: "user", content: blocks}];
  const expected = est.chatTokens([{role: "user"}]) + blocks.reduce((n, b) => n + est.tokens(b.text), 0);
  assert.equal(est.chatEstimate(multi).tokens, expected);
  assert.equal(est.fitMessages(multi, expected).totalTokens, expected);
  for (const split of [1, 2, 3]) {
    const stream = est.stream();
    const head = Buffer.from("a🚀").subarray(0, 1 + split);
    stream.pushBytes(head);
    head.fill(0);
    const checkpoint = stream.copy();
    for (const target of [stream, checkpoint]) {
      assert.equal(target.pendingBytes, split);
      target.pushBytes(Buffer.from("🚀").subarray(split));
      assert.equal(target.finish(), new lib.Estimator("universal", "full").tokens("a🚀"));
    }
  }
  assert.throws(() => new lib.Estimator("universal", "selective", {strict: "false"}), TypeError);
  assert.throws(() => new lib.MediaEstimator("gemini-3-flash-preview")
    .video(320, 176, 1000, "auto", "false"), TypeError);
}
// Bound input copies directly, independent of CPU speed. With no ASCII
// whitespace, retries used to copy the whole remaining document per chunk.
{
  const text = "文脈".repeat(4096);
  const est = new esm.Estimator();
  for (const boundary of ["word", "line", "paragraph"]) {
    const original = Uint8Array.prototype.set;
    let copied = 0, chunks;
    try {
      Uint8Array.prototype.set = function (source, offset) {
        copied += source.byteLength;
        return original.call(this, source, offset);
      };
      chunks = [...est.chunks(text, 32, {boundary})];
    } finally {
      Uint8Array.prototype.set = original;
    }
    assert.equal(chunks.join(""), text);
    assert.ok(copied < Buffer.byteLength(text) * 16, `${boundary}: copied ${copied} bytes`);
  }
}
// Verify sub-1 MiB edge universal-only build (both ESM and zero-WASM-bloat CJS!)
// matches full universal bit-for-bit across all modes & lengths!
for (const uLib of [universal, universalCjs]) {
  assert.deepEqual(uLib.families(), ["universal"]);
  for (const sample of [
    "",
    "hello world",
    "fn main() { println!(\"中文🚀\"); }",
    "The quick brown fox jumps over 123 lazy dogs! ".repeat(4), // 184 B (Balanced <=256 B vs Selective ShortTri32)
    "The quick brown fox jumps over 123 lazy dogs! ".repeat(9), // 414 B (ShortTri32)
    "The quick brown fox jumps over 123 lazy dogs! ".repeat(120), // 5.5 KiB (Pair2+Four64 sampled)
    "a".repeat(5000),
  ]) {
    for (const mode of ["tiny", "fast", "selective", "balanced", "full"]) {
      assert.equal(
        new uLib.Estimator("universal", mode).tokens(sample),
        new esm.Estimator("universal", mode).tokens(sample),
      );
    }
    assert.equal(
      new uLib.Fragment(sample).averagedTokens(),
      new esm.Fragment(sample).averagedTokens(),
    );
  }
  assert.equal(uLib.Estimator.forModel("gpt-6-2027").family, "universal");
  assert.equal(new uLib.MediaEstimator("gpt-6-astra").image(2048, 2048, "high").image, 3000);
  assert.equal(new uLib.MediaEstimator("gpt-4o").image(1024, 1024, "high").image, 765);
  assert.equal(
    new uLib.Estimator().chatTokens([{ role: "user", content: "hello world" }]),
    new esm.Estimator("universal").chatTokens([{ role: "user", content: "hello world" }]),
  );
}
console.log("Node ESM, CommonJS, browser, and sub-1 MiB universal (ESM + CJS) import OK ·", rows.length, "v1 and", current.length, "v3 vectors + unified/chat/media checks");
