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
console.log("Node ESM, CommonJS and browser import OK ·", rows.length, "vectors each");
