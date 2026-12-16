// Staged beside the three unpacked npm packages by tocolo_platforms.py.
import { pathToFileURL } from "node:url";
import { readFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
import { Counter } from "./regular/index.js";
import { Estimator } from "./light/node.js";
import { estimateTokenCount } from "./tokenx.mjs";

const regular = new Counter("gpt-4o");
const matched = { windowBytes: 64, minStrata: 16, maxStrata: 16 };
const modes = ["tiny", "fast", "balanced", "full"];
const light = modes.map(mode => new Estimator("gpt-4o", mode));
const operations = {
  length4: text => Math.ceil(text.length / 4),
  ...Object.fromEntries(modes.map((mode, i) => [mode, text => light[i].tokens(text)])),
  tokenx: estimateTokenCount,
  regular: text => regular.textTokens(text),
  sampled: text => regular.estimateSampled(text).tokens,
  sampled1024: text => regular.estimateSampled(text, matched).tokens,
};

function check(text) {
  const normal = regular.estimateSampled(text);
  const limited = regular.estimateSampled(text, matched);
  return [regular.textTokens(text), normal.tokens, normal.sampled_bytes,
    Number(normal.exact_fallback), limited.tokens, limited.sampled_bytes,
    Number(limited.exact_fallback), ...light.map(c => c.tokens(text)),
    estimateTokenCount(text), operations.length4(text)];
}

function run(texts, fn, n) {
  let sum = 0;
  const startCpu = process.cpuUsage();
  const start = performance.now();
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < texts.length; j++) sum += fn(texts[j]);
  }
  const elapsed = performance.now() - start;
  const cpu = process.cpuUsage(startCpu);
  if (!Number.isSafeInteger(sum) || sum <= 0) throw new Error("Invalid total");
  return { elapsed, cpu: (cpu.user + cpu.system) / 1000 };
}

function measure(texts, operations) {
  const times = {}, cpu = {}, repeats = {};
  const keys = Object.keys(operations);
  for (const k of keys) {
    let n = 1;
    while (run(texts, operations[k], n).elapsed < 3) n *= 2;
    run(texts, operations[k], n);
    times[k] = [];
    cpu[k] = [];
    repeats[k] = n;
  }
  for (let trial = 0; trial < 11; trial++) {
    for (let i = 0; i < keys.length; i++) {
      const k = keys[(trial + i) % keys.length];
      const n = repeats[k];
      const result = run(texts, operations[k], n);
      const scale = 1e6 / (n * texts.length);
      times[k].push(result.elapsed * scale);
      cpu[k].push(result.cpu * scale);
    }
  }
  return { times, cpu, repeats };
}

// A proxy or reconstruction can also be the regular model's default.
// Check the exact route, then time the plain integer API for both libraries.
function profiles(cache, modelsFile, english) {
  const { profiles } = JSON.parse(readFileSync(modelsFile, "utf8"));
  const texts = JSON.parse(readFileSync(english, "utf8"));
  for (const [key, { model, method, quality }] of Object.entries(profiles)) {
    const counter = new Counter(model, { cache: key === "qwen3-proxy" ? null : cache });
    try {
      const info = counter.text("hello world");
      if (info.method !== method || info.quality !== quality) throw new Error(key);
      const estimator = new Estimator(model);
      const pair = {
        tocolo: text => counter.textTokens(text),
        balanced: text => estimator.tokens(text),
      };
      const checks = texts.map(t => [pair.tocolo(t), pair.balanced(t)]);
      console.log(JSON.stringify({ key, checks, ...measure(texts, pair) }));
    } finally {
      counter.close();
    }
  }
}

async function peers(modulePath, matrixPath, ...inputs) {
  const { TokenEstimator } = await import(pathToFileURL(modulePath));
  const stock = new TokenEstimator();
  const trained = new TokenEstimator(JSON.parse(readFileSync(matrixPath, "utf8")));
  const id = "gpt-4o";
  if (!trained.has(id)) throw new Error("Missing calibration");
  const ops = {
    ...operations,
    stock: text => stock.estimate(id, text),
    fit: text => trained.estimate(id, text),
  };
  delete ops.sampled1024;
  for (const path of inputs) {
    const texts = JSON.parse(readFileSync(path, "utf8"));
    const counts = Object.fromEntries(Object.entries(ops).map(([k, fn]) => [
      k, texts.map(text => fn(text)),
    ]));
    console.log(JSON.stringify({ counts, ...measure(texts, ops) }));
  }
}

try {
  if (process.argv[2] === "--peers") {
    await peers(...process.argv.slice(3));
  } else if (process.argv[2] === "--profiles") {
    profiles(...process.argv.slice(3));
  } else {
    for (const path of process.argv.slice(2)) {
      const texts = JSON.parse(readFileSync(path, "utf8"));
      const checks = texts.map(check);
      console.log(JSON.stringify({ checks, ...measure(texts, operations) }));
    }
  }
} finally {
  regular.close();
}
