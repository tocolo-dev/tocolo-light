import assert from 'node:assert/strict';
import { readFileSync, writeFileSync, unlinkSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createRequire } from 'node:module';
import { pathToFileURL, fileURLToPath } from 'node:url';
// Resolve the installed package from the caller's clean consumer directory.
const require = createRequire(resolve('package.json'));
const { Counter, CounterPool, StreamCounter, models, modelInfo, artifacts, compareText, compareRequest } = await import(pathToFileURL(require.resolve('tocolo-native')));
const { cacheStatus, installTokenizer, verifyCache, pruneCache, importBundle } = await import(pathToFileURL(require.resolve('tocolo-native/cache')));
const c = new Counter('gpt-4o', { exactText: true });
assert.throws(() => c.rerankPair('query', 'document'), /rerank pair/);
assert.throws(() => c.rerankPair('query', '\udc00'), TypeError);
{
  const edits = ['hi', 'hi\0😀', 'hi\0👋', '東京', '', ''];
  for (const text of edits) {
    assert.equal(c.textTokens(text), c.text(text).tokens);
    assert.deepEqual(c.recount(text), c.text(text));
    assert.deepEqual(c.count({op: 'recount', text}), c.text(text));
  }
  assert.deepEqual(c.textBatch(edits.values()), edits.map(text => c.textTokens(text)));
  assert.throws(() => c.recount('\udc00'), TypeError);
  assert.throws(() => c.textBatch(['\ud800', '\udc00']), TypeError);
  class FramedBytes extends Uint8Array {
    get byteLength() { return 0; }
  }
  const shared = new Uint8Array(new SharedArrayBuffer(5));
  shared.set(Buffer.from('world'));
  const bytes = new FramedBytes(Buffer.from('!hello !')).subarray(1, 7);
  const stream = c.stream();
  try {
    assert.equal(stream.pushBytes(bytes), c.text('hello ').tokens);
    stream.feedBytes(shared);
    assert.equal(stream.counters().total_bytes, 11);
    assert.equal(stream.finish().tokens, c.text('hello world').tokens);
    assert.throws(() => stream.feedBytes(new Uint16Array(1)), /Uint8Array/);
  } finally {
    stream.close();
  }
}
for (const text of ['', 'hello world', 'a\0b', '🧪 فارسی']) {
  assert.deepEqual(c.text(text), c.count({op:'text', text}));
}
assert.equal(c.text('hello world').tokens, 2);
assert.equal(c.image(1024, 1024, 'high').tokens, 765);
c.close();
c.close();
assert.throws(() => c.text('closed'), /closed/);
assert.throws(() => c.rerankPair('', ''), /closed/);
assert.throws(() => new Counter('invented'), /unknown model/);
const claude = new Counter('claude-opus-5-5');
const profile = { model:'claude-opus-5-5', method:claude.text('').method, observed_tokens:5, proxy_tokens:2 };
assert.equal(claude.text('a', profile).tokens, 3);
claude.close();
const realtime = new Counter('gpt-realtime-2.1');
assert.equal(realtime.audio(24000, 24000, 'output').tokens, 20);
assert.throws(() => realtime.audio(Number.MAX_SAFE_INTEGER + 1, 24000, 'output'), RangeError);
assert.throws(() => realtime.audio(Number.MAX_SAFE_INTEGER, 1, 'output'), RangeError);
assert.equal(realtime.wavFile(fileURLToPath(new URL('./fixtures/silence.wav', import.meta.url)), 'input').tokens, 1);
realtime.close();
const catalog = JSON.parse(readFileSync(new URL('../data/models.json', import.meta.url), 'utf8'));
const fixture = name => fileURLToPath(new URL('./fixtures/' + name, import.meta.url));
const contract = JSON.parse(readFileSync(fixture('binding_contract.json'), 'utf8'));
if (process.env.TOCOLO_TEST_CACHE) {
  const { pairs, groups } = JSON.parse(readFileSync(fixture('rerank_pairs.json'), 'utf8'));
  for (const { models, counts, boundary } of groups) {
    const pair = new Counter(models[0][0], { cache: process.env.TOCOLO_TEST_CACHE, exactText: true });
    try {
      assert.equal(pairs.length, counts.length);
      for (const [i, [query, document]] of pairs.entries()) {
        const result = pair.rerankPair(query, document);
        assert.equal(result.tokens, counts[i]);
        assert.equal(result.quality, 'exact');
        assert.deepEqual(result, pair.count({ op: 'rerank_pair', query, document }));
      }
      const { query, fragment, repeats, window } = boundary;
      for (const offset of [-1, 0, 1]) {
        const document = fragment.repeat(repeats + offset);
        assert.equal(pair.rerankPair(query, document).tokens, window + offset);
      }
      assert.deepEqual(pair.recount(query), pair.text(query));
    } finally { pair.close(); }
  }
}
for (const {id, audio} of catalog.filter(m => m.audio)) {
  const model = new Counter(id);
  const caps = modelInfo(id).capabilities.audio;
  for (const [direction, rule] of Object.entries(audio)) {
    const expected = contract.one_second_audio[rule];
    const rate = caps[direction].required_sample_rate;
    assert.equal(rate ?? null, expected.required_sample_rate, id);
    const hz = rate ?? 16000;
    const count = model.audio(hz, hz, direction);
    assert.equal(count.tokens, expected.count, id);
    assert.equal(count.unit, caps[direction].unit, id);
  }
  model.close();
}
if (process.env.TOCOLO_TEST_CACHE) {
  const voxtral = new Counter('mistralai/Voxtral-4B-TTS-2603', {cache: process.env.TOCOLO_TEST_CACHE});
  assert.equal(voxtral.speechRequest('Hello', 'neutral_female').tokens, 224);
  voxtral.close();
  for (const [name, tokens, quality] of [
    ['zai-org/GLM-5.3-Flash', 13, 'exact'],
    ['deepseek-flash', 31, 'estimate'],
  ]) {
    const model = new Counter(name, { cache: process.env.TOCOLO_TEST_CACHE });
    const result = model.userMessage('a');
    assert.deepEqual([result.tokens, result.quality], [tokens, quality]);
    model.close();
  }
}
const qwen = new Counter('qwen3.8-max', { cache: process.env.TOCOLO_TEST_CACHE });
try {
  if (process.env.TOCOLO_TEST_CACHE) {
    assert.equal(qwen.userMessage('\x1c x\n').tokens, 53);
  } else {
    assert.throws(() => qwen.userMessage('x'), /install/);
  }
} finally {
  qwen.close();
}
const nemotron = new Counter('nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B');
try {
  assert.equal(nemotron.audio(1439, 16000, 'input').tokens, 1);
  assert.equal(nemotron.audio(1440, 16000, 'input').tokens, 2);
} finally {
  nemotron.close();
}
if (process.env.TOCOLO_TEST_CACHE) {
  const argon = new Counter('gemini-4-argon', { cache: process.env.TOCOLO_TEST_CACHE });
  try {
    assert.equal(argon.text('Hello world').tokens, 2);
    assert.equal(argon.userMessage('Hello world \n').tokens, 33);
  } finally {
    argon.close();
  }
}

const responses = new Counter('gpt-6.1-sol');
assert.equal(responses.userMessage('hello world').tokens, 8);
responses.close();
if (process.env.TOCOLO_TEST_CACHE) {
    const m4 = new Counter('MiniMax-M4', {cache: process.env.TOCOLO_TEST_CACHE});
    assert.equal(m4.userMessage('富士山の山頂にある神社の名前は?').tokens, 207);
    m4.close();
}
if (process.env.TOCOLO_TEST_CACHE) {
    const ergo = new Counter('Amazon-FMR/Ergo', {cache: process.env.TOCOLO_TEST_CACHE});
    assert.equal(ergo.userMessage('hello').tokens, 49);
    ergo.close();
}

const fable = new Counter('claude-fable-5-2');
const question = 'Explain the concept of recursion with a simple example.';
const message = fable.userMessage(question);
assert.equal(message.tokens, 24);
assert.equal(fable.userMessage(question, {model: 'claude-fable-5-2', method: message.method, observed_tokens: 25, proxy_tokens: 24}).tokens, 25);
fable.close();

const embedding = new Counter('gemini-embedding-2');
assert.equal(embedding.audio(88800, 24000, 'input').tokens, 93);
assert.equal(embedding.image(128, 128).tokens, 258);
embedding.close();
for (const [id, expected] of [
  ['CohereLabs/cohere-transcribe-03-2026', 1],
  ['google/gemma-4-E2B-it', 0],
  ['google/gemma-4-E4B-it', 0],
  ['google/gemma-4-12B-it', 1],
]) {
  const counter = new Counter(id);
  assert.equal(counter.audio(160, 16000, 'input').tokens, expected);
  counter.close();
}

const kimi = new Counter('moonshotai/Kimi-K3', {cache: process.env.TOCOLO_TEST_CACHE});
assert.equal(kimi.image(4096, 4096).tokens, 16641);
if (process.env.TOCOLO_TEST_CACHE) {
  assert.equal(kimi.userMessage('<think>').tokens, 91);
}
kimi.close();

if (process.env.TOCOLO_TEST_CACHE) {
  const cache = process.env.TOCOLO_TEST_CACHE;
  const canary = new Counter('nvidia/canary-qwen-2.5b', {cache, exactText: true});
  assert.equal(canary.text('<|audioplaceholder|>').tokens, 1);
  canary.close();
  const multi = new Counter('grok-4.20-multi-agent-0309', {cache});
  const estimate = multi.text(' whispering nebula stardust');
  assert.equal(estimate.tokens, 4);
  assert.equal(estimate.quality, 'estimate');
  assert.match(estimate.method, /^configured:grok_ascii_words_v1:/);
  multi.close();
}

assert.ok(models().some(m => m.id === 'gpt-4o'));
assert.equal(modelInfo('gpt-4o').limits.context_window,128000);
const chat = new Counter('gpt-4o');
const strings = ['', 'a\0b', '東京', '', 'hello world'];
assert.deepEqual(chat.textBatch(strings),strings.map(s => chat.text(s).tokens));
assert.deepEqual(chat.textBatch([]),[]);
const repeated = Array.from({length: 128}, (_, i) => strings[i % strings.length]);
assert.deepEqual(chat.textBatch(repeated.values()), repeated.map(s => chat.textTokens(s)));
assert.deepEqual(chat.textBatch(['hi', 'hi']), [1, 1]);
assert.throws(() => chat.textBatch({}));
assert.equal(chat.checkContext(128000,1).context_overflow,1);
assert.equal(chat.cost({input:1}).total_usd,'0.000002500000');
assert.deepEqual(chat.planBatch([3,1], {max_items:2,max_tokens:4}),[{items:[0,1],tokens:4}]);
const costBatches = chat.planBatchWithCosts([10, 10, 10], [600, 600, 400], 1000, { max_items: 10, max_tokens: 100 });
assert.equal(costBatches.length, 2);
assert.equal(costBatches[0].cost_trillionths_usd, '600');
assert.equal(costBatches[1].cost_trillionths_usd, '1000');
const wideLimit = (1n << 64n) + 1n;
assert.deepEqual(
  chat.planBatchWithCosts([1, 1], [wideLimit, 1n], wideLimit, { max_items: 2, max_tokens: 8 })
    .map(batch => batch.cost_trillionths_usd),
  [wideLimit.toString(), '1'],
);
assert.throws(() => chat.cost({ input: 1 }, {
  source: 'test', models: { 'gpt-4o': { input: 1, tiers: null } },
}), /expected a sequence/);
assert.throws(() => chat.planBatchWithCosts([10], [Number.MAX_SAFE_INTEGER + 1], 1000, { max_items: 10, max_tokens: 100 }), RangeError);
assert.throws(() => chat.planBatchWithCosts([10], [100], Number.MAX_SAFE_INTEGER + 1, { max_items: 10, max_tokens: 100 }), RangeError);
const stream = chat.stream();
assert.equal(stream.push('hello'), 1);
assert.equal(stream.push(' world'), 2);
assert.equal(stream.tokens(), 2);
assert.equal(stream.stats().chunk_count, 2);
assert.ok(stream.cost().total_usd.startsWith('0.'));
assert.ok(stream.cost(null).total_usd.startsWith('0.'));
assert.ok(stream.costWithInput(1000).total_usd.startsWith('0.'));
assert.equal(stream.finish().tokens, 2);
assert.throws(() => stream.finish(), /already finished/);
stream.reset();
assert.equal(stream.tokens(), 0);
stream.pushBytes(new Uint8Array([0xf0, 0x9f]));
assert.ok(stream.pushBytes(new Uint8Array([0x9a, 0x80])) >= 1);
assert.throws(() => stream.cost({ source: 'bad', models: { 'gpt-4o': { input: Number.NaN } } }), RangeError);
// Custom rates must retain integer precision in every billing entry point.
const imprecisePrices = { source: 'test', models: { 'gpt-4o': { input: Number.MAX_SAFE_INTEGER + 1 } } };
const simpleRequest = { messages: [{ role: 'user', content: [{ type: 'text', text: 'hello' }] }] };
const tier = { threshold: 1, input: Number.MAX_SAFE_INTEGER };
const options = { prices: { source: 'test', models: { 'gpt-4o': { input: 5, tiers: [tier] } } } };
assert.equal(compareText(['gpt-4o'], 'hello world', options)[0].cost_trillionths_usd, '18014398509481982');
tier.input++;
assert.throws(() => compareText(['gpt-4o'], 'hello world', options), /safe integer/);
const unsafeUsage = { input: Number.MAX_SAFE_INTEGER + 1 };
assert.throws(() => chat.cost(unsafeUsage), /safe integer/);
assert.throws(() => chat.cost({ input: Object(unsafeUsage.input) }), /safe integer/);
assert.throws(() => chat.cost({ input: 1 }, {
  source: 'test', models: { 'gpt-4o': { input: Object(NaN) } },
}), /finite/);
const rates = { source: 'fixture', models: { 'gpt-4o': { input: 100, batch_input: 30 } } };
for (const [batchPricing, expected] of [[false, '100'], [true, '30']]) {
  const [quote] = compareText(['gpt-4o'], 'hello', { prices: rates, batchPricing });
  assert.equal(quote.cost_trillionths_usd, expected);
}
for (const invalid of ['false', null, 0, 1, 2, -1, 256, NaN, ['false'], { batch: false }, Object(false)]) {
  for (const flag of ['batchPricing', 'onlyFitting', 'sortByCost', 'exactText']) {
    assert.throws(() => compareText(['gpt-4o'], 'hello', { prices: rates, [flag]: invalid }), TypeError);
  }
  assert.throws(() => new Counter('gpt-4o', { exactText: invalid }), /exactText must be a boolean/);
  assert.throws(() => chat.checkContextSampled('hello', 0, { provisional: invalid }), /provisional must be a boolean/);
}
assert.throws(() => chat.currencyCost({input: 1}, {kind: 'local', currency: 'KRW', prices: imprecisePrices}), /safe integer/);
assert.throws(() => chat.currencyCost(unsafeUsage, {kind: 'local', currency: 'KRW', prices: options.prices}), /safe integer/);
assert.throws(() => stream.cost(imprecisePrices), /safe integer/);
assert.throws(() => stream.costWithInput(1, imprecisePrices), /safe integer/);
assert.throws(() => chat.profileRequest(simpleRequest, imprecisePrices), /safe integer/);
assert.throws(() => compareText(['gpt-4o'], 'hello', {prices: imprecisePrices}), /safe integer/);
assert.throws(() => compareRequest(['gpt-4o'], simpleRequest, {prices: imprecisePrices}), /safe integer/);
assert.throws(() => chat.checkContextSampled('hello', 0, {
  limits: {context_window: Number.MAX_SAFE_INTEGER + 1},
}), /safe integer/);
assert.throws(() => chat.video(1.5), RangeError);
const unsafeCount = Number.MAX_SAFE_INTEGER + 1;
assert.throws(() => chat.count({ op: 'video', duration_ms: unsafeCount, width: 512, height: 512 }), RangeError);
assert.throws(() => chat.count({ op: 'trim_request', request: simpleRequest, options: { max_tokens: unsafeCount } }), RangeError);
assert.throws(() => chat.count({ op: 'openai_responses', request: { input: 'hi' }, prior_tokens: unsafeCount }), RangeError);
for (const part of [
  { type: 'video', duration_ms: unsafeCount, width: 512, height: 512 },
  { type: 'audio_frames', frames: unsafeCount, sample_rate: 24000 },
]) {
  const request = { messages: [{ role: 'user', content: [part] }] };
  assert.throws(() => chat.countRequest(request), RangeError);
  assert.throws(() => chat.countRequestsBatch([simpleRequest, request]), RangeError);
  assert.throws(() => compareRequest(['gpt-4o'], request), RangeError);
}
const example = { type: 'video', duration_ms: 0.5 };
assert.ok(chat.countRequest({
  ...simpleRequest, response_format: { type: 'json_schema', schema: { examples: [example] } },
}).breakdown.response_format > 0);
assert.equal(chat.video(2000, { fps: 0.5, width: 1024, height: 1024, detail: 'high' }).tokens, 765);
stream.close();
assert.throws(() => stream.tokens(), /closed/);
assert.equal(chat.pdfBytes(readFileSync(fixture('two-pages.pdf'))).pages, 2);
const trimmed = chat.trimRequest(
  {
    system: [{ type: 'text', text: 'Be brief.' }],
    messages: [
      { role: 'user', content: [{ type: 'text', text: 'Old turn with plenty of extra words to trim.' }] },
      { role: 'assistant', content: [{ type: 'text', text: 'Old reply with plenty of extra words too.' }] },
      { role: 'user', content: [{ type: 'text', text: 'Now?' }] },
    ],
  },
  { maxTokens: 30, reservedOutput: 5, strategy: 'drop_oldest' },
);
assert.ok(trimmed.count.total <= 25 && trimmed.dropped_messages >= 1);
const trimmedLargeSchema = chat.trimRequest(
  {
    messages: [{ role: 'user', content: [{ type: 'text', text: 'Hi' }] }],
    tools: [{ name: 'calc', parameters: { type: 'object', properties: { n: { type: 'number', maximum: 1e20 } } } }],
  },
  { maxTokens: 1000, reservedOutput: 0 },
);
assert.equal(trimmedLargeSchema.request.tools[0].parameters.properties.n.maximum, 1e20);
assert.throws(() => compareText('gpt-4o', 'hello'), TypeError);
const tiktokenBytes = Buffer.from('aGVsbG8= 0\nIHdvcmxk 1\n');
const customMem = Counter.fromTokenizerBytes('custom-node', 'tiktoken', tiktokenBytes, { pattern: '\\s*\\S+' });
assert.equal(customMem.text('hello world').tokens, 2);
customMem.close();
const { mkdirSync, mkdtempSync, rmSync } = await import('node:fs');
const tokDir = mkdtempSync(join(tmpdir(), 'tocolo-node-'));
const tmpTok = join(tokDir, 'custom.tiktoken');
writeFileSync(tmpTok, tiktokenBytes);
try {
  const customFile = Counter.fromTokenizerFile('custom-node-file', 'tiktoken', tmpTok, { pattern: '\\s*\\S+' });
  assert.equal(customFile.text('hello world').tokens, 2);
  customFile.close();
} finally {
  rmSync(tokDir, { recursive: true, force: true });
}
const astra = new Counter('gpt-6-astra');
assert.equal(astra.cost({ input: 300000, output: 10000 }).tier, 'long_context');
astra.close();

const allPins = artifacts();
assert.ok(allPins['Qwen/Qwen3-8B']);
const tmpCacheDir = mkdtempSync(join(tmpdir(), 'tocolo-node-cache-'));
try {
  assert.equal(cacheStatus('Qwen/Qwen3-8B', tmpCacheDir).verified, false);
  // Keep the installer offline. Even a rejected redirect must release its body.
  const originalFetch = globalThis.fetch;
  try {
    const calls = [];
    let cancelled = 0;
    globalThis.fetch = async (url, { headers, redirect }) => {
      calls.push([new URL(url).host, new Headers(headers).get('authorization'), redirect]);
      const location = calls.length === 1 ? 'https://example.invalid/cache' : 'http://example.invalid/reject';
      return new Response(new ReadableStream({ cancel() { cancelled++; } }), {
        status: 302, headers: { location },
      });
    };
    await assert.rejects(installTokenizer('Qwen/Qwen3-8B', tmpCacheDir, { token: 'fixture' }), /refusing non-HTTPS redirect/);
    assert.deepEqual(calls, [
      ['huggingface.co', 'Bearer fixture', 'manual'],
      ['example.invalid', null, 'manual'],
    ]);
    assert.equal(cancelled, 2);

    // Simulate the cache directory disappearing while the request is in flight.
    const transientDir = join(tmpCacheDir, 'transient');
    globalThis.fetch = async () => {
      rmSync(transientDir, { recursive: true });
      return new Response(new ReadableStream({ cancel() { cancelled++; } }));
    };
    await assert.rejects(installTokenizer('Qwen/Qwen3-8B', transientDir, { token: '' }), { code: 'ENOENT' });
    assert.equal(cancelled, 3);
  } finally {
    globalThis.fetch = originalFetch;
  }
  writeFileSync(join(tmpCacheDir, 'junk.tmp'), 'stray');
  assert.equal(verifyCache(tmpCacheDir).orphaned_count, 1);
  const oldArtifact = join(tmpCacheDir, 'a'.repeat(64));
  writeFileSync(oldArtifact, 'old');
  assert.throws(() => verifyCache(oldArtifact));
  assert.throws(() => pruneCache(oldArtifact));
  assert.throws(() => pruneCache(tmpCacheDir, { dryRun: null }), TypeError);
  const preview = pruneCache(tmpCacheDir, {dryRun: true});
  assert.deepEqual(preview.would_remove, [oldArtifact]);
  assert.equal(preview.removed_count, 0);
  assert.equal(readFileSync(oldArtifact, 'utf8'), 'old');
  assert.deepEqual(pruneCache(tmpCacheDir).removed, preview.would_remove);
  assert.equal(readFileSync(join(tmpCacheDir, 'junk.tmp'), 'utf8'), 'stray');
  const badBundle = join(tmpCacheDir, 'bad.lxcb');
  const badHdr = Buffer.alloc(12 + 72);
  badHdr.write('LXCB0001', 0, 'ascii');
  badHdr.writeUInt32LE(1, 8);
  badHdr.fill(0x80 | 0x30, 12, 12 + 64);
  badHdr.writeBigUInt64LE(0n, 12 + 64);
  writeFileSync(badBundle, badHdr);
  assert.throws(() => importBundle(badBundle, tmpCacheDir), /non-ASCII/);
  unlinkSync(badBundle);
  if (process.env.TOCOLO_TEST_CACHE) {
    const srcArt = join(process.env.TOCOLO_TEST_CACHE, allPins['Qwen/Qwen3-8B'].sha256);
    await installTokenizer('Qwen/Qwen3-8B', tmpCacheDir, { file: srcArt });
    assert.equal(cacheStatus('Qwen/Qwen3-8B', tmpCacheDir).verified, true);
    assert.equal(verifyCache(tmpCacheDir).verified_count, 1);
    const { chmodSync, readdirSync, rmdirSync } = await import('node:fs');
    // A read failure does not prove corruption. Root ignores mode bits.
    if (process.platform !== 'win32' && process.getuid() !== 0) {
      const file = join(tmpCacheDir, allPins['Qwen/Qwen3-8B'].sha256);
      chmodSync(file, 0);
      try { assert.throws(() => pruneCache(tmpCacheDir, { dryRun: true }), { code: 'EACCES' }); }
      finally { chmodSync(file, 0o600); }
    }
    // Check all destinations before moving the first file.
    const bundle = join(tmpCacheDir, 'models.lxcb');
    const entries = ['sentence-transformers/all-MiniLM-L6-v2', 'BAAI/bge-base-en-v1.5'].map(id => allPins[id].sha256);
    const chunks = [Buffer.from('LXCB0001'), Buffer.alloc(4)];
    chunks[1].writeUInt32LE(entries.length);
    for (const sha of entries) {
      const payload = readFileSync(join(process.env.TOCOLO_TEST_CACHE, sha));
      const length = Buffer.alloc(8);
      length.writeBigUInt64LE(BigInt(payload.length));
      chunks.push(Buffer.from(sha), length, payload);
    }
    writeFileSync(bundle, Buffer.concat(chunks));
    const [first, second] = entries.map(sha => join(tmpCacheDir, sha));
    writeFileSync(first, 'keep');
    mkdirSync(second);
    assert.throws(() => importBundle(bundle, tmpCacheDir), /cache destination/);
    assert.equal(readFileSync(first, 'utf8'), 'keep');
    assert.ok(!readdirSync(tmpCacheDir).some(name => name.startsWith('.tocolo-tmp-')));
    rmdirSync(second);
    const imported = importBundle(bundle, tmpCacheDir);
    assert.equal(imported.imported_count, entries.length);
    const names = Object.keys(allPins).sort();
    for (const { artifact, sha256 } of [...imported.imported, ...verifyCache(tmpCacheDir).verified]) {
      assert.equal(artifact, names.find(name => allPins[name].sha256 === sha256));
    }
  }
} finally {
  rmSync(tmpCacheDir, { recursive: true, force: true });
}
for (const item of JSON.parse(readFileSync(fixture('openai_chat.json')))) assert.equal(chat.chat(item.request).tokens,item.tokens);
const detailed = chat.chatDetailed({ temperature: 0.2, messages: [{ role: 'developer', content: 'Be brief.' }, { role: 'user', content: 'hi' }] });
assert.equal(detailed.total, Object.values(detailed.breakdown).reduce((a, b) => a + b, 0));
assert.ok(chat.openaiResponses({ instructions: 'Terse', input: 'hello world' }).total > 2);
assert.ok(chat.chunkWith('one two three four five six', { maxTokens: 3, overlapTokens: 1 }).every(c => c.tokens <= 3));
assert.equal(chat.video(2000, { fps: 1.0, width: 1024, height: 1024, detail: 'high' }).tokens, 1530);
assert.deepEqual(chat.imageBytes(readFileSync(fixture('square.png'))),chat.imageFile(fixture('square.png')));
chat.close();
const media = new Counter('gemini-embedding-2');
const embedContent = { content: { parts: [
  { text: 'hello' },
  { inlineData: { mimeType: 'image/png', data: readFileSync(fixture('square.png')).toString('base64') } },
] } };
const embedDetail = media.geminiRequestDetailed(embedContent);
assert.equal(embedDetail.breakdown.images, 258);
assert.equal(embedDetail.breakdown.framing, 0);
assert.equal(embedDetail.total, media.text('hello').tokens + 258);
assert.equal(media.geminiRequest(embedContent).tokens, embedDetail.total);
assert.throws(() => media.geminiRequest(embedContent, { cachedTokens: 0 }), /cached/);
assert.deepEqual(media.pdfBytes(readFileSync(fixture('two-pages.pdf'))),media.pdfFile(fixture('two-pages.pdf')));
assert.equal('pdf' in media, false);
assert.deepEqual(media.wavBytes(readFileSync(fixture('silence.wav')),'input'),media.wavFile(fixture('silence.wav'),'input'));
media.close();

const pool = new CounterPool(process.env.TOCOLO_TEST_CACHE ?? '.');
pool.preload(['gpt-4o'], { exactText: true });
assert.equal(pool.len(), 0);
assert.equal(pool.evict('gpt-4o'), false);
pool.clear();
const pooled = pool.open('gpt-4o',{exactText:true});
assert.deepEqual(pooled.tokenSpans('hello world'), [[0, 5], [5, 11]]);
assert.equal(pooled.fits('hello world', 2), true);
assert.equal(pooled.fits('hello world', 1), false);
const batchReqs = [
  { messages: [{ role: 'user', content: [{ type: 'text', text: 'hello '.repeat(20) }] }] },
  { messages: [{ role: 'user', content: [{ type: 'text', text: 'world '.repeat(20) }] }] },
];
const batchCounts = pooled.countRequestsBatch(batchReqs);
assert.equal(batchCounts.length, 2);
assert.ok(batchCounts.every(r => r.total > 10));
const batchTrimmed = pooled.trimRequestsBatch(batchReqs, { maxTokens: 15, reservedOutput: 2, truncateLast: true });
assert.equal(batchTrimmed.length, 2);
assert.ok(batchTrimmed.every(r => r.count.total <= 13));
const prof = pooled.profileRequest({
  system: [{ type: 'text', text: 'You are concise.' }],
  messages: [{ role: 'user', content: [{ type: 'text', text: 'Hello profile!' }] }],
  tools: [{ name: 'search', description: 'Search docs', parameters: { type: 'object', properties: { q: { type: 'string' } } } }],
});
assert.ok(prof.total > 0);
assert.ok(prof.sections.length >= 3);
assert.ok(typeof prof.sections[0].share_pct === 'number' && Number.isFinite(prof.sections[0].share_pct));
assert.ok(prof.top_contributors[0].tokens >= prof.top_contributors.at(-1).tokens);
assert.ok(prof.estimated_cost);
const cmpText = compareText(['gpt-4o', 'claude-opus-5-5'], 'Compare token counts', { outputTokens: 100, sortByCost: true });
assert.equal(cmpText.length, 2);
assert.ok(cmpText.every(r => r.tokens > 0));
const cmpReq = compareRequest(['gpt-4o', 'claude-opus-5-5'], { messages: [{ role: 'user', content: [{ type: 'text', text: 'hi' }] }] }, { onlyFitting: true });
assert.equal(cmpReq.length, 2);
const poolCmp = pool.compareText(['gpt-4o', 'claude-opus-5-5'], 'Pooled compare');
assert.equal(poolCmp.length, 2);
if (process.env.TOCOLO_TEST_CACHE) {
  const gem = pool.open('gemini-2.5-pro');
  for (const item of JSON.parse(readFileSync(fixture('gemini_chat.json')))) assert.equal(gem.geminiRequest(item.request).tokens,item.tokens);
  gem.close();
}
pool.close();
assert.throws(() => pool.open('gpt-4o'),/closed/);
assert.deepEqual(pooled.chunks('hello world',1),['hello',' world']);
assert.equal(pooled.textWithSpecial('hello <|endoftext|> world', 'allow_all').tokens, 4);
const samp = pooled.estimateSampled('hello world');
assert.equal(samp.tokens, 2);
assert.equal(samp.lower_bound_95, 2);
assert.equal(samp.upper_bound_95, 2);
const fSamp = pooled.estimateFileSampled(fileURLToPath(new URL('../README.md', import.meta.url)));
assert.ok(fSamp.tokens > 100 && fSamp.lower_bound_95 <= fSamp.tokens && fSamp.tokens <= fSamp.upper_bound_95);
assert.ok(typeof fSamp.relative_error_95 === 'number' && Number.isFinite(fSamp.relative_error_95));
assert.equal(pooled.checkContextSampled('hello world', 100).context.fits, true);
pooled.close();
assert.throws(() => pooled.textBatch([]), /closed/);

const haiku=new Counter('claude-haiku-4-5-20251001');
for(const row of JSON.parse(readFileSync(fixture('anthropic_chat.json')))) assert.equal(haiku.anthropicMessages(row.request).tokens,row.tokens);
haiku.close();

// Security & Quality Audit Wave 1 & 2 regressions:
// 1. textBatch must re-verify handle liveness after iterating user-supplied iterables (prevents UAF).
const reentrant = new Counter('gpt-4o');
const closingIter = {
  *[Symbol.iterator]() {
    yield 'hello';
    reentrant.close();
    yield 'world';
  },
};
assert.throws(() => reentrant.textBatch(closingIter), /closed/);

// 2. verifyCache / pruneCache handle known-SHA directories and stale (>1h) .tocolo-tmp-* files.
const { utimesSync, existsSync } = await import('node:fs');
const cacheDir2 = mkdtempSync(join(tmpdir(), 'tocolo-node-cache-'));
const firstSha = Object.values(allPins)[0].sha256;
mkdirSync(join(cacheDir2, firstSha), { recursive: true });
try {
  writeFileSync(join(cacheDir2, firstSha, 'nested'), 'x');
  const stale = join(cacheDir2, '.tocolo-tmp-stale');
  writeFileSync(stale, 'old');
  const twoHoursAgo = new Date(Date.now() - 7200 * 1000);
  utimesSync(stale, twoHoursAgo, twoHoursAgo);
  const fresh = join(cacheDir2, '.tocolo-tmp-fresh');
  writeFileSync(fresh, 'new');
  assert.equal(verifyCache(cacheDir2).corrupt_count, 1);
  assert.equal(pruneCache(cacheDir2).removed_count, 1);
  assert.equal(readFileSync(join(cacheDir2, firstSha, 'nested'), 'utf8'), 'x');
  unlinkSync(join(cacheDir2, firstSha, 'nested'));
  assert.equal(pruneCache(cacheDir2).removed_count, 1);
  assert.equal(existsSync(join(cacheDir2, firstSha)), false);
  assert.equal(existsSync(stale), false);
  assert.equal(existsSync(fresh), true);
} finally {
  rmSync(cacheDir2, { recursive: true, force: true });
}

// Deep Audit Wave 4 regressions: Symbol.dispose fallback, StreamCounter guard, bare str rejection, null options.
const disposeSym = typeof Symbol.dispose === 'symbol' ? Symbol.dispose : Symbol.for('Symbol.dispose');
assert.equal(typeof Counter.prototype[disposeSym], 'function');
assert.equal(typeof StreamCounter.prototype[disposeSym], 'function');
assert.equal(typeof CounterPool.prototype[disposeSym], 'function');
assert.throws(() => new StreamCounter(), TypeError);
assert.equal(compareText(['gpt-4o'], 'hello world', null)[0].tokens, 2);
const w4c = new Counter('gpt-4o', { exactText: true });
try {
  assert.throws(() => w4c.planBatch('1234', { max_tokens: 100, max_items: 10 }), TypeError);
  assert.throws(() => w4c.planBatchWithCosts([1, 2, 3, 4], '1000', 1000, { max_tokens: 100, max_items: 10 }), TypeError);
  assert.throws(() => w4c.planBatchWithCosts('1234', [1, 2, 3, 4], 1000, { max_tokens: 100, max_items: 10 }), TypeError);
  assert.throws(() => w4c.countRequestsBatch('nope'), TypeError);
  assert.throws(() => w4c.trimRequestsBatch('nope', { maxTokens: 100 }), TypeError);
  const hardGate = w4c.checkContextSampled('hello world', 0, { limits: { context_window: 10 } });
  assert.equal(hardGate.provisional, false);
  assert.equal(hardGate.context.fits, true);
} finally {
  w4c[disposeSym]();
}
assert.throws(() => w4c.text('after dispose'), /closed/);

// Shared cross-binding contract fixture (`tests/fixtures/binding_contract.json`).
for (const tc of contract.text_cases) {
  const cc = new Counter(tc.model, { exactText: true });
  try {
    const r = cc.text(tc.text);
    assert.equal(r.tokens, tc.tokens);
    assert.equal(r.quality, tc.quality);
    assert.equal(r.unit, tc.unit);
    assert.deepEqual(r, cc.count({ op: 'text', text: tc.text }));
    assert.equal(cc.estimateSampled(tc.text).tokens, tc.tokens);
  } finally { cc.close(); }
}
for (const vc of contract.vision_cases) {
  const cc = new Counter(vc.model);
  try {
    const r = cc.image(vc.width, vc.height, vc.detail);
    assert.equal(r.tokens, vc.tokens);
    assert.equal(r.unit, vc.unit);
  } finally { cc.close(); }
}
for (const ac of contract.audio_cases) {
  const cc = new Counter(ac.model);
  try {
    const r = cc.audio(ac.frames, ac.sample_rate, ac.direction);
    assert.equal(r.tokens, ac.tokens);
    assert.equal(r.unit, ac.unit);
  } finally { cc.close(); }
}
for (const cap of contract.capabilities_cases) {
  const cobj = modelInfo(cap.model).capabilities;
  if ('quality_with_cache' in cap) assert.equal(cobj.raw_text.quality_with_cache, cap.quality_with_cache);
  if ('quality_without_cache' in cap) assert.equal(cobj.raw_text.quality_without_cache, cap.quality_without_cache);
  if ('bundled_pricing' in cap) assert.equal(cobj.bundled_pricing, cap.bundled_pricing);
  if ('has_limits' in cap) assert.equal(cobj.has_limits, cap.has_limits);
  if ('vision_revision' in cap) assert.equal(cobj.vision.processor_revision, cap.vision_revision);
  if ('audio_input_unit' in cap) assert.equal(cobj.audio.input.unit, cap.audio_input_unit);
}
for (const sc of contract.stream_feed_cases) {
  const cc = new Counter(sc.model, { exactText: true });
  try {
    const st = cc.stream();
    try {
      for (const ch of sc.chunks) st.feed(ch);
      assert.equal(st.tokens(), sc.expected_tokens);
      assert.equal(st.stats().unit, 'tokens');
      assert.equal(st.finish().tokens, sc.expected_tokens);
    } finally { st.close(); }
    const stb = cc.stream();
    try {
      for (const ch of sc.chunks) stb.feedBytes(Buffer.from(ch));
      assert.equal(stb.finish().tokens, sc.expected_tokens);
    } finally { stb.close(); }
  } finally { cc.close(); }
}
for (const rc of contract.remote_context_cases) {
  const cc = new Counter(rc.model, { exactText: true });
  try {
    assert.throws(() => cc.openaiResponses(rc.request), /previous_response_id/);
    const res = cc.openaiResponses(rc.request, { priorTokens: rc.prior_tokens });
    assert.ok(res.total >= rc.min_total);
  } finally { cc.close(); }
}
// Wave 4 binary FFI fast-path parity & edge-case tests.
{
  const w4 = new Counter('gpt-4o', { exactText: true });
  try {
    for (const sample of ['', 'hello world', 'hello 世界 🚀\nsecond line.\n\nthird paragraph.', 'a\0b']) {
      assert.equal(w4.fits(sample, 100), w4.count({ op: 'fits', text: sample, budget: 100 }));
      assert.equal(w4.fits(sample, 1), w4.count({ op: 'fits', text: sample, budget: 1 }));
      assert.equal(w4.truncate(sample, 3), w4.count({ op: 'truncate', text: sample, budget: 3 }));
      assert.deepEqual(w4.tokenSpans(sample), w4.count({ op: 'token_spans', text: sample }));
      assert.deepEqual(w4.chunks(sample, 3), w4.count({ op: 'chunks', text: sample, budget: 3 }));
      assert.deepEqual(w4.chunks(sample, 1000), w4.count({ op: 'chunks', text: sample, budget: 1000 }));
      for (const boundary of ['token', 'line', 'paragraph', 'sentence']) {
        assert.deepEqual(
          w4.chunkWith(sample, { maxTokens: 4, overlapTokens: 1, boundary }),
          w4.count({ op: 'chunk_with', text: sample, options: { max_tokens: 4, overlap_tokens: 1, boundary } }),
        );
      }
    }
    const spText = 'hello <|endoftext|> world';
    for (const special of ['default', 'ordinary_only', 'allow_all']) {
      assert.deepEqual(
        w4.textWithSpecial(spText, special),
        w4.count({ op: 'text_with_special', text: spText, special }),
      );
    }
    const ws = w4.stream();
    try {
      assert.deepEqual(ws.counters(), { total_bytes: 0, chunk_count: 0 });
      ws.feed('hello');
      ws.feed(' 世界');
      assert.deepEqual(ws.counters(), { total_bytes: Buffer.byteLength('hello 世界', 'utf8'), chunk_count: 2 });
      assert.equal(ws.finish().tokens, w4.text('hello 世界').tokens);
    } finally {
      ws.close();
    }
  } finally {
    w4.close();
  }
  const cmpRaw = compareText(['gpt-4o', 'claude-opus-5-5'], 'hello 世界', { sortByCost: true });
  assert.equal(cmpRaw.length, 2);
  const wp = new CounterPool(tmpdir());
  try {
    const pcmp = wp.compareText(['gpt-4o', 'claude-opus-5-5'], 'hello 世界', { sortByCost: true });
    assert.equal(pcmp.length, 2);
    assert.ok(pcmp.every((r) => r.tokens > 0));
  } finally {
    wp.close();
  }
}
console.log('Node native binding passed');

// A legacy override must not silently select a different native library.
{
  const saved = { current: process.env.TOCOLO_LIBRARY, legacy: process.env.LEXCOUNT_LIBRARY };
  try {
    delete process.env.TOCOLO_LIBRARY;
    process.env.LEXCOUNT_LIBRARY = 'obsolete';
    assert.throws(() => new Counter('gpt-4o'), /TOCOLO_LIBRARY/);
  } finally {
    for (const [key, value] of [['TOCOLO_LIBRARY', saved.current], ['LEXCOUNT_LIBRARY', saved.legacy]]) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  }
}
