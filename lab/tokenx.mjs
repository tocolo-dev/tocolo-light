import { readFileSync as read, writeFileSync as write } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import assert from "node:assert/strict";
import { performance } from "node:perf_hooks";
import { execFileSync } from "node:child_process";
import { gzipSync } from "node:zlib";

const [, , dir, task, ...sets] = process.argv;
const { Estimator } = await import(pathToFileURL(resolve(dir, "light.mjs")));
const { estimateTokenCount } = await import(pathToFileURL(resolve(dir, "tokenx.mjs")));
const counters = {
  tokenx: estimateTokenCount,
  ...Object.fromEntries(["balanced", "fast", "full", "tiny"].map(mode => {
    const e = new Estimator("gpt-4o", mode);
    return [mode, text => e.tokens(text)];
  })),
  chars4: text => Math.ceil(Array.from(text).length / 4),
  length4: text => Math.ceil(text.length / 4),
};

const inputs = JSON.parse(read(resolve(dir, "data.json")));
for (const name of sets) {
  const path = file => resolve(dir, "..", name, file);
  const labels = read(path("labels.tsv"), "utf8").trim().split("\n");
  const groups = JSON.parse(read(path("groups.json")));
  const texts = read(path("texts.jsonl"), "utf8").trimEnd().split("\n");
  assert.equal(texts.length, labels.length);
  for (let i = 0; i < texts.length; ++i)
    inputs.push([name, groups[i][1], JSON.parse(texts[i]), Number(labels[i].split("\t")[0])]);
}
const names = Object.keys(counters);
const results = inputs.map(([set, name, text, y]) => ({set, name, y, bytes: Buffer.byteLength(text),
  ...Object.fromEntries(names.map(k => [k, counters[k](text)]))}));
assert.deepEqual(results.slice(0, 9).map(r => r.tokenx),
  [285,8551,3398,7155,11914,6815,8953,4479,4384]);
assert.deepEqual(results.slice(9, 12).map(r => Math.round(1000 * (r.tokenx - r.y) / r.y)),
  [-88,-18,-105]);
console.table(results.slice(0, 12));
write(resolve(dir, "predictions.json"), JSON.stringify(results));
for (const set of ["samples", "holdout", ...sets]) {
  const rows = results.filter(r => r.set === set);
  const sum = f => rows.reduce((s, r) => s + f(r), 0);
  console.log(set, rows.length, "WAPE, mean absolute % (positive references), wins vs TokenX");
  for (const k of names) {
    const err = r => Math.abs(r[k] - r.y);
    const wape = sum(err) / sum(r => r.y);
    const mape = sum(r => r.y ? err(r) / r.y : 0) / sum(r => +(r.y > 0));
    console.log(k, (wape*100).toFixed(2), (mape*100).toFixed(2),
      sum(r => +(err(r) < Math.abs(r.tokenx - r.y))));
  }
}

if (task === "bench") {
  let sink = 0;
  function time(fn, texts, n) {
    let sum = 0;
    const start = performance.now();
    for (let i = 0; i < n; i++) sum += fn(texts[i & (texts.length - 1)]);
    const elapsed = performance.now() - start;
    sink ^= sum;
    return elapsed;
  }
  function measure(fn, texts) {
    let n = 1;
    while (n < 2 ** 26 && time(fn, texts, n) < 5) n *= 2;
    const values = Array.from({length: 11}, () => time(fn, texts, n) * 1e6 / n);
    return values.sort((a,b) => a-b)[5];
  }
  const timings = [];
  const sizes = [64, 256, 1024, 4096, 16384, 65536];
  for (const size of sizes) {
    // Rotate chat, JSON, TypeScript and documentation. Flatten JS ropes before timing.
    const texts = Array.from({length: 32}, (_,i) => {
      const s = inputs[i % 4][2], start = (97 * i) % s.length;
      const text = s.repeat(Math.ceil(size / s.length) + 1).slice(start, start + size);
      return Buffer.from(text).toString("utf8");
    });
    const row = {units: size};
    for (const k of names.filter(k => k !== "chars4")) {
      row[k] = +measure(counters[k], texts).toFixed(2);
    }
    timings.push(row);
  }
  // Each timed pass scores every distinct English text exactly once in
  // dataset order. Keep the strings and label access out of the timing loop.
  const natural = inputs.filter(entry => entry[0] === "english").map(entry => entry[2]);
  const english = {count: natural.length};
  if (natural.length) {
    function pass(fn) {
      let sum = 0;
      const start = performance.now();
      for (let i = 0; i < natural.length; i++) sum += fn(natural[i]);
      const duration = performance.now() - start;
      sink ^= sum;
      return duration * 1e6 / natural.length;
    }
    for (const k of names.filter(k => k !== "chars4")) {
      for (let i = 0; i < 3; i++) pass(counters[k]);
      const runs = Array.from({length: 11}, () => pass(counters[k]));
      english[k] = +runs.sort((a,b) => a-b)[5].toFixed(2);
    }
  }
  const cold = {};
  const gzip = {};
  for (const name of ["light", "tokenx"]) {
    // A fresh process per trial. Start after Node itself has initialized.
    const code = [
      'const before=performance.now();',
      'const lib=await import(process.argv[1]);',
      'const counter=lib.Estimator ? new lib.Estimator("gpt-4o") : null;',
      'const count=counter ? counter.tokens("hello world") : lib.estimateTokenCount("hello world");',
      'if (count!==2) throw new Error("count");',
      'console.log(performance.now()-before);'
    ].join("");
    const url = pathToFileURL(resolve(dir,name + ".mjs")).href;
    const trials = Array.from({length: 11}, () => Number(execFileSync(
      process.execPath, ["--input-type=module", "-e", code, url], {encoding:"utf8"})));
    cold[name] = +trials.sort((a,b) => a-b)[5].toFixed(3);
    gzip[name] = gzipSync(read(resolve(dir, name + ".mjs")), {level: 9}).length;
    if (name === "light") gzip[name] += gzipSync(read(resolve(dir, "core.wasm")), {level: 9}).length;
  }
  write(resolve(dir,"timing.json"), JSON.stringify({version:process.version,timings,english,gzip,cold},null,2));
  console.table(timings);
  console.table(english);
  console.log("Gzipped ESM bytes", gzip, "checksum", sink);
}
