import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import * as esm from "tocolo-light";
import * as browser from "tocolo-light/browser";

const cjs = createRequire(import.meta.url)("tocolo-light");
const rows = readFileSync(process.argv[2], "utf8").trim().split("\n");
assert.ok(rows.length >= 64);
for (const lib of [cjs, esm, browser]) {
  for (const row of rows) {
    const [model, mode, hex, n, family, tokens, sampled, total] = row.split("\t");
    const text = (hex === "-" ? "" : Buffer.from(hex, "hex").toString("utf8")).repeat(+n);
    const c = new lib.Estimator(model, mode);
    const result = c.estimate(text);
    assert.deepEqual(result, {tokens:+tokens, quality:"estimate", method:"tocolo-light-v1",
      family, mode, sampledBytes:+sampled,totalBytes:+total, sampled:+sampled < +total});
    assert.deepEqual(result, c.estimate(Buffer.from(text)));
    assert.equal(c.tokens(text), +tokens);
    assert.equal(c.family, family);
    assert.equal(c.mode, mode);
  }
  assert.equal(lib.families().length,26);
  assert.equal(lib.estimate("hello world").tokens,2);
  assert.throws(()=>new lib.Estimator(""),RangeError);
  assert.throws(()=>new lib.Estimator("o200k","turbo"),RangeError);
  assert.throws(()=>lib.estimate(new Uint8Array([255])),TypeError);
  assert.throws(()=>lib.estimate("\ud800"), TypeError);
  assert.throws(()=>lib.estimate(4),TypeError);
  assert.equal(lib.estimate("123".repeat(1000000)).tokens, 1000000);
  assert.equal(lib.estimate("abc").totalBytes,3);
}
for (const lib of [cjs, esm, browser]) {
  const uRes = lib.estimateV3("hello world from universal!");
  assert.equal(uRes.family, "universal");
  assert.equal(uRes.mode, "selective");
  assert.equal(uRes.method, "tocolo-light-v3");
  assert.equal(uRes.tokens, lib.tokensV3("hello world from universal!"));
  assert.equal(new lib.V3Estimator().family, "universal");
  assert.equal(new lib.V3Estimator("auto").family, "universal");
  assert.equal(new lib.V3Estimator("gpt").family, "o200k");
  assert.equal(new lib.V3Estimator("gemini").family, "gemini4");
  assert.equal(lib.V3Estimator.forModel("gpt-6-mini-2027").family, "o200k");
  assert.equal(lib.V3Estimator.forModel("future-unknown-2028").family, "universal");
  assert.equal(new lib.V3Estimator("future-model", "selective", { strict: false }).family, "universal");
  assert.equal(new lib.V3Stream().family, "universal");
  assert.equal(new lib.V3Fragment("hi").family, "universal");
  for (const mode of ["selective", "balanced", "fast", "full", "tiny"]) {
    const v3 = new lib.V3Estimator("claude-modern", mode);
    const res = v3.estimate("hello world");
    assert.equal(res.method, "tocolo-light-v3");
    assert.equal(res.family, "claude-modern");
    assert.equal(res.mode, mode);
    assert.equal(res.tokens, v3.tokens("hello world"));
    assert.equal(res.tokens, lib.estimateV3("hello world", "claude-modern", mode).tokens);
    assert.equal(res.sampled, false);
  }
  const glm = new lib.V3Estimator("glm5");
  assert.equal(glm.tokens("0".repeat(100)), 34);
  assert.equal(glm.tokens("7".repeat(100)), 67);
  const o = new lib.V3Estimator("gpt-4o", "selective");
  assert.deepEqual(o.tokensBatch(["hello world", Buffer.from("fn main() {}"), "中文🚀"]),
    [o.tokens("hello world"), o.tokens("fn main() {}"), o.tokens("中文🚀")]);
  assert.equal(o.fits("hello world", 2), true);
  assert.equal(o.fits("hello world", 1), false);
  assert.equal(o.fits("hello", 100), true);
  assert.throws(() => o.fits("\ud800", 100), TypeError);
  const doc = "The quick brown fox jumps over 123 lazy dogs! 中文🚀\n".repeat(30);
  const cut = o.prefixWithinTokens(doc, 32);
  assert.ok(cut > 0 && cut < Buffer.byteLength(doc));
  const trunc = o.truncate(doc, 32);
  assert.ok(new lib.V3Estimator("gpt-4o", "full").tokens(trunc) <= 32);
  const chunks = [...o.chunks(doc, 32)];
  assert.equal(chunks.join(""), doc);
  assert.ok(chunks.length >= 3);
  const fullTokens = new lib.V3Estimator("gpt-4o", "full").tokens(doc);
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
  assert.equal(lib.V3Stream.resumeForModel("hello ", 1, "unknown-future").family, "universal");
  assert.throws(() => o.resume("hello", 0), RangeError);
  assert.throws(() => o.resume("", 1), RangeError);
  assert.throws(() => o.resume(new Uint8Array([255]), 1), TypeError);
  const fa = o.prepare(doc.slice(0, 102));
  const fb = o.prepare(doc.slice(102, 306));
  const fc = new lib.V3Fragment(doc.slice(306), "gpt-4o");
  const joined = fa.join(fb).join(fc);
  assert.equal(joined.tokens(), fullTokens);
  assert.ok(Math.abs(joined.averagedTokens() - fullTokens) <= 2);
  assert.equal(fa.join(fb.join(fc)).tokens(), fullTokens);
  assert.equal(fa.splice(doc.slice(102, 306), fc), fullTokens);
  assert.throws(() => fa.join(new lib.V3Fragment("hi", "claude-modern")), RangeError);
  assert.throws(() => st.push(new Uint8Array([255])), TypeError);
  assert.throws(() => o.prepare("\ud800"), TypeError);
  assert.throws(() => new lib.V3Estimator("", "selective"), RangeError);
  assert.throws(() => new lib.V3Estimator("o200k", "turbo"), RangeError);
  assert.throws(() => lib.estimateV3(new Uint8Array([255])), TypeError);
}
console.log("Node ESM, CommonJS and browser import OK ·", rows.length, "v1 vectors + full v3 checks");
