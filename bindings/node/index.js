import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { types } from 'node:util';
import koffi from 'koffi';
import { bindNative } from './abi.js';

const finalizer = new FinalizationRegistry(({ close, handle }) => close(handle));

const libraries = new Map();
const pooled = Symbol();
// Only split archives declare platform packages. A standalone archive
// never searches the application for a replacement native dependency.
function packagedLibrary(file) {
  const require = createRequire(import.meta.url);
  const { optionalDependencies, version } = require('./package.json');
  if (!optionalDependencies) return fileURLToPath(new URL('./native/' + file, import.meta.url));
  const { platform, arch } = process;
  const suffix = platform === 'linux' ? '-gnu' : '';
  const id = Object.keys(optionalDependencies).find(name => name.endsWith(`/native-${platform}-${arch}${suffix}`));
  if (!id || (platform === 'linux' && !process.report?.getReport()?.header?.glibcVersionRuntime)) {
    throw new Error(`No Tocolo package for ${platform}-${arch}. Set TOCOLO_LIBRARY to a compatible build.`);
  }
  try {
    const manifest = require.resolve(id + '/package.json');
    const pkg = require(manifest);
    if (pkg.name !== id || pkg.version !== version || optionalDependencies[id] !== version ||
        pkg.os?.length !== 1 || pkg.os[0] !== platform ||
        pkg.cpu?.length !== 1 || pkg.cpu[0] !== arch ||
        (platform === 'linux' && (pkg.libc?.length !== 1 || pkg.libc[0] !== 'glibc'))) {
      throw new Error('Platform or version mismatch');
    }
    return join(dirname(manifest), file);
  } catch (cause) {
    throw new Error(`Install ${id}@${version} with optional dependencies enabled or set TOCOLO_LIBRARY.`, { cause });
  }
}

let packaged;
function native(library = process.env.TOCOLO_LIBRARY) {
  if (!library && process.env.LEXCOUNT_LIBRARY) {
    throw new Error('Replace LEXCOUNT_LIBRARY with TOCOLO_LIBRARY pointing to a Tocolo build');
  }
  const file = { win32: 'tocolo.dll', darwin: 'libtocolo.dylib' }[process.platform] ?? 'libtocolo.so';
  library = library || (packaged ??= packagedLibrary(file));
  if (libraries.has(library)) return libraries.get(library);
  const api = bindNative(koffi.load(library));
  libraries.set(library, api);
  return api;
}

function safeNumber(v) {
  const n = Number(v);
  if (!Number.isSafeInteger(n)) {
    throw new RangeError('native result exceeds safe integer range');
  }
  return n;
}

function assertCString(value, name) {
  if (typeof value !== 'string' || value.includes('\0') || !value.isWellFormed()) {
    throw new TypeError(`${name} must be a well-formed NUL-free string`);
  }
}

function assertNonNegSafeInt(value, name) {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(`${name} must be a non-negative safe integer`);
  }
}

function booleanOption(value, name) {
  if (typeof value !== 'boolean') throw new TypeError(`${name} must be a boolean`);
  return value;
}

const MAX_U128 = (1n << 128n) - 1n;

function formatU128(value, name) {
  if (typeof value === 'bigint') {
    if (value < 0n || value > MAX_U128) {
      throw new RangeError(`${name} must be an integer in 0..=2^128-1`);
    }
    return value.toString();
  }
  if (typeof value === 'number') {
    if (!Number.isSafeInteger(value) || value < 0) {
      throw new RangeError(`${name} must be a non-negative safe integer, BigInt, or decimal string`);
    }
    return String(value);
  }
  if (typeof value === 'string') {
    if (!/^\d+$/.test(value) || BigInt(value) > MAX_U128) {
      throw new RangeError(`${name} must be a decimal integer in 0..=2^128-1`);
    }
    return value;
  }
  throw new RangeError(`${name} must be a non-negative safe integer, BigInt, or decimal string`);
}

function assertIterableNotString(value, name) {
  if (typeof value === 'string' || typeof value?.[Symbol.iterator] !== 'function') {
    throw new TypeError(`${name} must be an iterable (not a string)`);
  }
}

function modelList(models) {
  assertIterableNotString(models, 'models');
  const list = Array.from(models);
  for (const m of list) assertCString(m, 'model');
  return list;
}

function validateSafeCountInts(count) {
  if (!count || typeof count !== 'object') return;
  if (typeof count.total === 'number') safeNumber(count.total);
  if (typeof count.cached_input_tokens === 'number') safeNumber(count.cached_input_tokens);
  if (count.breakdown && typeof count.breakdown === 'object') {
    for (const v of Object.values(count.breakdown)) {
      if (typeof v === 'number') safeNumber(v);
    }
  }
}

function validateTrimResultInts(res) {
  if (!res || typeof res !== 'object') return;
  if (typeof res.dropped_messages === 'number') safeNumber(res.dropped_messages);
  validateSafeCountInts(res.count);
}

const integerArguments = new Set([
  'duration_ms', 'cached_tokens', 'prior_tokens', 'reserved_output',
  'max_tokens', 'window_bytes', 'min_strata', 'max_strata',
]);

// Only inspect the request tree on a suspect number. Tool examples can contain
// arbitrary objects with the same field names as a canonical media part.
function isContentPart(payload, part) {
  const includesPart = parts => Array.isArray(parts) && parts.includes(part);
  const contains = req => includesPart(req?.system) ||
    (Array.isArray(req?.messages) && req.messages.some(msg => includesPart(msg?.content)));
  return contains(payload.request) || (Array.isArray(payload.requests) && payload.requests.some(contains));
}

function stringifyChecked(value, integersOnly = false) {
  // Tool schemas and sampling options may contain arbitrary finite numbers.
  // Prices (including nested rate tiers) and limits require exact integers.
  let integerObjects;
  let options;
  return JSON.stringify(value, function (key, v) {
    // JSON.stringify normally unboxes Number objects *after* this callback,
    // allowing an unsafe integer or NaN to skip the checks below.
    if (v !== null && typeof v === 'object' && types.isNumberObject(v)) v = Number(v);
    if (this === value && key === 'options') options = v;
    const integerField = integersOnly || (this === value && (key === 'prices' || key === 'limits' || key === 'pricing' || key === 'usage'))
      || integerObjects?.has(this);
    if (integerField && !integersOnly && v !== null && typeof v === 'object') {
      (integerObjects ??= new WeakSet()).add(v);
    }
    if (typeof v === 'number') {
      if (!Number.isFinite(v)) throw new RangeError('numeric fields must be finite');
      if (!Number.isSafeInteger(v) && (
        integerField ||
        ((this === value || this === options) && integerArguments.has(key)) ||
        ((key === 'duration_ms' || key === 'frames') && isContentPart(value, this))
      )) {
        throw new RangeError('numeric request fields must be safe integers');
      }
    }
    if (typeof v === 'string' && !v.isWellFormed()) {
      throw new TypeError('string fields must be well-formed Unicode');
    }
    return v;
  });
}

const MAYBE_UNSAFE_NUMBER_RE = /\d{16}|[eE][+\d]/;

function read(api, pointer, { checkSafeInts = true } = {}) {
  if (!pointer) throw new Error('tocolo returned NULL');
  let result;
  try {
    const raw = koffi.decode(pointer, 'char', -1);
    // A plain JSON number exceeding Number.MAX_SAFE_INTEGER needs at least
    // 16 digits or an exponent. Skip V8's per-property reviver otherwise.
    result = checkSafeInts && MAYBE_UNSAFE_NUMBER_RE.test(raw)
      ? JSON.parse(raw, (_key, value) => {
          if (typeof value === 'number' && (Number.isInteger(value) ? !Number.isSafeInteger(value) : !Number.isFinite(value))) {
            throw new RangeError('native result exceeds safe integer range');
          }
          return value;
        })
      : JSON.parse(raw);
  }
  finally { api.free(pointer); }
  if (result && typeof result === 'object' && 'error' in result) throw new Error(result.error);
  return result;
}

// Count has just one numeric field. Check it directly, since tokenizer
// digests often contain exponent-like text such as "e7".
function readTextCount(api, pointer) {
  const result = read(api, pointer, { checkSafeInts: false });
  safeNumber(result.tokens);
  return result;
}

export function models({library} = {}) {
  const api = native(library);
  return read(api, api.models());
}
export function modelInfo(id, {library} = {}) {
  assertCString(id, 'model');
  const api = native(library);
  const result = read(api, api.modelInfo(id));
  if (!api.rerankPair) result.capabilities.rerank_pair = false;
  return result;
}
export function artifacts({library} = {}) {
  const api = native(library);
  return read(api, api.artifacts());
}
function buildComparePayload(models, extra, {
  cache,
  exactText = false,
  outputTokens = 0,
  cacheReadTokens = 0,
  batchPricing = false,
  prices,
  onlyFitting = false,
  sortByCost = false,
} = {}) {
  if (!Number.isSafeInteger(outputTokens) || outputTokens < 0) {
    throw new RangeError('outputTokens must be a non-negative safe integer');
  }
  if (!Number.isSafeInteger(cacheReadTokens) || cacheReadTokens < 0) {
    throw new RangeError('cacheReadTokens must be a non-negative safe integer');
  }
  const payload = {
    models: modelList(models),
    ...extra,
    exact_text: booleanOption(exactText, 'exactText'),
    output_tokens: outputTokens,
    cache_read_tokens: cacheReadTokens,
    batch_pricing: booleanOption(batchPricing, 'batchPricing'),
    only_fitting: booleanOption(onlyFitting, 'onlyFitting'),
    sort_by_cost: booleanOption(sortByCost, 'sortByCost'),
  };
  if (cache !== undefined && cache !== null) payload.cache = cache;
  if (prices !== undefined && prices !== null) payload.prices = prices;
  return stringifyChecked(payload);
}
export function compareText(models, text, options = {}) {
  const opts = options ?? {};
  const raw = encode(text);
  const api = native(opts.library);
  const payload = buildComparePayload(models, {}, opts);
  return read(api, api.compareText(raw, raw.length, payload));
}
export function compareRequest(models, request, options = {}) {
  const opts = options ?? {};
  const api = native(opts.library);
  const payload = buildComparePayload(models, { request }, opts);
  return read(api, api.compare(payload));
}
// Derive the length from the actual typed-array view. A subclass can shadow
// byteLength and its getter can execute arbitrary JS while a handle is live.
// Rust borrows immutable slices, so copy shared input before crossing the ABI.
const typedArray = Object.getPrototypeOf(Uint8Array.prototype);
const viewBuffer = Object.getOwnPropertyDescriptor(typedArray, 'buffer').get;
const viewByteLength = Object.getOwnPropertyDescriptor(typedArray, 'byteLength').get;
function nativeBytes(input) {
  if (!types.isUint8Array(input)) throw new TypeError('expected a Uint8Array');
  const bytes = types.isSharedArrayBuffer(viewBuffer.call(input)) ? new Uint8Array(input) : input;
  return [bytes, viewByteLength.call(bytes)];
}

function checkedText(text) {
  if (typeof text !== 'string' || !text.isWellFormed()) throw new TypeError('expected well-formed Unicode text');
  return text;
}

function encode(text) {
  return Buffer.from(checkedText(text));
}

export class CounterPool {
  #api;
  #handle;
  constructor(cache, {library} = {}) {
    assertCString(cache, 'cache');
    this.#api = native(library);
    const out = [null];
    const err = this.#api.poolNew(cache, out);
    if (err) read(this.#api, err);
    if (!out[0]) throw new Error('tocolo returned NULL pool handle');
    this.#handle = out[0];
    finalizer.register(this, {close: this.#api.poolClose, handle: this.#handle}, this);
  }
  #live() {
    if (!this.#handle) throw new Error('closed pool');
    return this.#handle;
  }
  open(model, {exactText = false} = {}) {
    assertCString(model, 'model');
    const out = [null];
    const err = this.#api.poolOpen(this.#live(), model, Number(booleanOption(exactText, 'exactText')), out);
    if (err) read(this.#api, err);
    if (!out[0]) throw new Error('tocolo returned NULL counter handle');
    return new Counter(model, {[pooled]: {api: this.#api, handle: out[0]}});
  }
  compareText(models, text, options = {}) {
    const raw = encode(text);
    const payload = buildComparePayload(models, {}, options ?? {});
    return read(this.#api, this.#api.poolCompareText(this.#live(), raw, raw.length, payload));
  }
  compareRequest(models, request, options = {}) {
    const payload = buildComparePayload(models, { request }, options ?? {});
    return read(this.#api, this.#api.poolCompare(this.#live(), payload));
  }
  len() {
    const out = [0];
    const err = this.#api.poolLen(this.#live(), out);
    if (err) read(this.#api, err);
    return safeNumber(out[0]);
  }
  preload(models, { exactText = false } = {}) {
    const payload = stringifyChecked(modelList(models));
    const err = this.#api.poolPreload(this.#live(), payload, Number(booleanOption(exactText, 'exactText')));
    if (err) read(this.#api, err);
  }
  evict(model) {
    assertCString(model, 'model');
    const out = [0];
    const err = this.#api.poolEvict(this.#live(), model, out);
    if (err) read(this.#api, err);
    return Boolean(out[0]);
  }
  clear() {
    const err = this.#api.poolClear(this.#live());
    if (err) read(this.#api, err);
  }
  close() {
    const handle = this.#handle;
    if (handle) {
      this.#handle = null;
      finalizer.unregister(this);
      this.#api.poolClose(handle);
    }
  }
}

export class StreamCounter {
  #api;
  #handle;
  constructor(init) {
    if (!init || typeof init !== 'object' || !init[pooled]) {
      throw new TypeError('use counter.stream() to create a StreamCounter');
    }
    const shared = init[pooled];
    if (!shared.handle) throw new Error('tocolo returned NULL stream handle');
    this.#api = shared.api;
    this.#handle = shared.handle;
    finalizer.register(this, { close: this.#api.streamClose, handle: this.#handle }, this);
  }
  #live() {
    if (!this.#handle) throw new Error('closed stream');
    return this.#handle;
  }
  push(delta) {
    const raw = encode(delta);
    const out = [0];
    const err = this.#api.streamPush(this.#live(), raw, raw.length, out);
    if (err) read(this.#api, err);
    return safeNumber(out[0]);
  }
  pushBytes(chunk) {
    const [bytes, size] = nativeBytes(chunk);
    const out = [0];
    const err = this.#api.streamPushBytes(this.#live(), bytes, size, out);
    if (err) read(this.#api, err);
    return safeNumber(out[0]);
  }
  feed(delta) {
    const raw = encode(delta);
    const err = this.#api.streamFeed(this.#live(), raw, raw.length);
    if (err) read(this.#api, err);
  }
  feedBytes(chunk) {
    const [bytes, size] = nativeBytes(chunk);
    const err = this.#api.streamFeedBytes(this.#live(), bytes, size);
    if (err) read(this.#api, err);
  }
  reset() {
    const err = this.#api.streamReset(this.#live());
    if (err) read(this.#api, err);
  }
  tokens() {
    const out = [0];
    const err = this.#api.streamTokens(this.#live(), out);
    if (err) read(this.#api, err);
    return safeNumber(out[0]);
  }
  counters() {
    const totalBytes = [0];
    const chunkCount = [0];
    const err = this.#api.streamCounters(this.#live(), totalBytes, chunkCount);
    if (err) read(this.#api, err);
    return { total_bytes: safeNumber(totalBytes[0]), chunk_count: safeNumber(chunkCount[0]) };
  }
  stats() {
    return read(this.#api, this.#api.streamStats(this.#live()));
  }
  cost(prices) {
    const json = prices == null ? null : stringifyChecked(prices, true);
    if (json !== null && typeof json !== 'string') throw new TypeError('prices must be JSON-serializable');
    return read(this.#api, this.#api.streamCost(this.#live(), json));
  }
  costWithInput(inputTokens, prices) {
    assertNonNegSafeInt(inputTokens, 'inputTokens');
    const json = prices == null ? null : stringifyChecked(prices, true);
    if (json !== null && typeof json !== 'string') throw new TypeError('prices must be JSON-serializable');
    return read(this.#api, this.#api.streamCostWithInput(this.#live(), inputTokens, json));
  }
  finish() {
    return read(this.#api, this.#api.streamFinish(this.#live()));
  }
  close() {
    const handle = this.#handle;
    if (handle) {
      this.#handle = null;
      finalizer.unregister(this);
      this.#api.streamClose(handle);
    }
  }
}

export class Counter {
  #handle;
  #api;
  #profile;
  constructor(model, { library, cache = null, exactText = false, [pooled]: shared } = {}) {
    assertCString(model, 'model');
    if (cache !== null) assertCString(cache, 'cache');
    this.#api = shared?.api ?? native(library);
    const out = [shared?.handle ?? null];
    const error = shared ? null : this.#api.open(model, cache, Number(booleanOption(exactText, 'exactText')), out);
    if (error) read(this.#api, error);
    if (!out[0]) throw new Error('tocolo returned NULL counter handle');
    this.#handle = out[0];
    finalizer.register(this, { close: this.#api.close, handle: this.#handle }, this);
    const meta = read(this.#api, this.#api.counterInfo(this.#handle));
    this.#profile = { quality: meta.quality, unit: meta.unit ?? 'tokens', method: meta.method };
  }
  static fromArtifactBytes(model, data, { exactText = false, library } = {}) {
    assertCString(model, 'model');
    const api = native(library);
    const [bytes, size] = nativeBytes(data);
    const out = [null];
    const err = api.openArtifact(model, bytes, size, Number(booleanOption(exactText, 'exactText')), out);
    if (err) read(api, err);
    if (!out[0]) throw new Error('tocolo returned NULL counter handle');
    return new Counter(model, { [pooled]: { api, handle: out[0] } });
  }
  static fromTokenizerBytes(name, format, data, { pattern = null, library } = {}) {
    assertCString(name, 'name');
    assertCString(format, 'format');
    if (pattern !== null) assertCString(pattern, 'pattern');
    const api = native(library);
    const [bytes, size] = nativeBytes(data);
    const out = [null];
    const err = api.openTokenizerBytes(name, format, pattern, bytes, size, out);
    if (err) read(api, err);
    if (!out[0]) throw new Error('tocolo returned NULL counter handle');
    return new Counter(name, { [pooled]: { api, handle: out[0] } });
  }
  static fromTokenizerFile(name, format, path, { pattern = null, library } = {}) {
    assertCString(name, 'name');
    assertCString(format, 'format');
    assertCString(path, 'path');
    if (pattern !== null) assertCString(pattern, 'pattern');
    const api = native(library);
    const out = [null];
    const err = api.openTokenizerFile(name, format, pattern, path, out);
    if (err) read(api, err);
    if (!out[0]) throw new Error('tocolo returned NULL counter handle');
    return new Counter(name, { [pooled]: { api, handle: out[0] } });
  }
  stream() {
    const out = [null];
    const err = this.#api.streamNew(this.#live(), out);
    if (err) read(this.#api, err);
    if (!out[0]) throw new Error('tocolo returned NULL stream handle');
    return new StreamCounter({ [pooled]: { api: this.#api, handle: out[0] } });
  }
  #live() {
    if (!this.#handle) throw new Error('closed counter');
    return this.#handle;
  }
  count(request) {
    if (!request || typeof request !== 'object' || Array.isArray(request)) {
      throw new TypeError('request must be a plain object');
    }
    if (request.op === 'audio' && (!Number.isSafeInteger(request.frames) || request.frames < 0)) {
      throw new RangeError('frames must be a nonnegative safe integer');
    }
    const structured =
      request.op === 'gemini_request' ||
      request.op === 'gemini_request_detailed' ||
      request.op === 'chat' ||
      request.op === 'chat_detailed' ||
      request.op === 'anthropic_messages' ||
      request.op === 'anthropic_messages_detailed' ||
      request.op === 'openai_responses' ||
      request.op === 'count_request' ||
      request.op === 'profile_request' ||
      request.op === 'count_requests_batch' ||
      request.op === 'trim_request' ||
      request.op === 'trim_requests_batch' ||
      request.op === 'estimate_sampled' ||
      request.op === 'estimate_file_sampled' ||
      request.op === 'check_context_sampled' ||
      request.op === 'video';
    const json = stringifyChecked(request, !structured);
    if (typeof json !== 'string') throw new TypeError('request must be JSON-serializable');
    const isTrim = request.op === 'trim_request' || request.op === 'trim_requests_batch';
    const result = read(this.#api, this.#api.count(this.#live(), json), { checkSafeInts: !isTrim });
    if (request.op === 'trim_request') {
      validateTrimResultInts(result);
    } else if (request.op === 'trim_requests_batch' && Array.isArray(result)) {
      for (const item of result) validateTrimResultInts(item);
    }
    return result;
  }
  text(text, calibration) {
    if (calibration !== undefined && calibration !== null) return this.count({ op: 'text', text, calibration });
    return { ...this.#profile, tokens: this.textTokens(text) };
  }
  textTokens(text) {
    const raw = encode(text);
    const out = [0];
    const error = this.#api.textTokens(this.#live(), raw, raw.length, out);
    if (error) read(this.#api, error);
    return safeNumber(out[0]);
  }
  recount(text) {
    if (!this.#api.recount) return this.text(text);
    const raw = encode(text);
    return readTextCount(this.#api, this.#api.recount(this.#live(), raw, raw.length));
  }
  rerankPair(query, document) {
    if (!this.#api.rerankPair) throw new Error('rerankPair requires a newer Tocolo native library');
    const q = encode(query);
    const d = encode(document);
    return readTextCount(this.#api, this.#api.rerankPair(this.#live(), q, q.length, d, d.length));
  }
  textBatch(texts) {
    this.#live();
    assertIterableNotString(texts, 'texts');
    // Snapshot user iterators before acquiring the handle. Pack the validated
    // strings into a single UTF-8 buffer without per-row Buffer allocations.
    const rows = Array.from(texts, checkedText);
    let size = 0;
    const ends = rows.map(row => (size += Buffer.byteLength(row)));
    const data = Buffer.allocUnsafe(size);
    let offset = 0;
    for (const row of rows) offset += data.write(row, offset);
    if (offset !== size) throw new Error('incomplete UTF-8 batch');
    const counts = new BigUint64Array(ends.length);
    const error = this.#api.textBatch(this.#live(), data, size, ends, ends.length, counts);
    if (error) read(this.#api, error);
    // The native call has consumed the offsets. Reuse that private array for
    // the checked numeric results instead of allocating a second JS array.
    for (let i = 0; i < counts.length; i++) ends[i] = safeNumber(counts[i]);
    return ends;
  }
  textWithSpecial(text, special = 'default') {
    const mode = special === 'default' ? 0 : special === 'ordinary_only' ? 1 : special === 'allow_all' ? 2 : -1;
    if (mode < 0) throw new Error(`invalid special mode: ${String(special)}`);
    const raw = encode(text);
    const out = [0];
    const err = this.#api.textTokensWithSpecial(this.#live(), raw, raw.length, mode, out);
    if (err) read(this.#api, err);
    const method = mode === 0
      ? this.#profile.method
      : (mode === 1 ? `ordinary:${this.#profile.method}` : `allow_special:${this.#profile.method}`);
    return { ...this.#profile, method, tokens: safeNumber(out[0]) };
  }
  estimateSampled(text, {
    maxRelativeError = 0.01,
    windowBytes = 1024,
    minStrata = 32,
    maxStrata = 1024,
    maxSampleFraction = 0.25,
  } = {}) {
    assertNonNegSafeInt(windowBytes, 'windowBytes');
    assertNonNegSafeInt(minStrata, 'minStrata');
    assertNonNegSafeInt(maxStrata, 'maxStrata');
    const raw = encode(text);
    const opts = stringifyChecked({
      max_relative_error: maxRelativeError,
      window_bytes: windowBytes,
      min_strata: minStrata,
      max_strata: maxStrata,
      max_sample_fraction: maxSampleFraction,
    });
    return read(this.#api, this.#api.estimateSampled(this.#live(), raw, raw.length, opts));
  }
  estimateFileSampled(path, {
    maxRelativeError = 0.01,
    windowBytes = 1024,
    minStrata = 32,
    maxStrata = 1024,
    maxSampleFraction = 0.25,
  } = {}) {
    assertNonNegSafeInt(windowBytes, 'windowBytes');
    assertNonNegSafeInt(minStrata, 'minStrata');
    assertNonNegSafeInt(maxStrata, 'maxStrata');
    return this.count({
      op: 'estimate_file_sampled',
      path,
      options: {
        max_relative_error: maxRelativeError,
        window_bytes: windowBytes,
        min_strata: minStrata,
        max_strata: maxStrata,
        max_sample_fraction: maxSampleFraction,
      },
    });
  }
  checkContextSampled(text, reservedOutput = 0, {
    limits,
    provisional = false,
    maxRelativeError = 0.01,
    windowBytes = 1024,
    minStrata = 32,
    maxStrata = 1024,
    maxSampleFraction = 0.25,
  } = {}) {
    assertNonNegSafeInt(reservedOutput, 'reservedOutput');
    const allowProvisional = booleanOption(provisional, 'provisional');
    assertNonNegSafeInt(windowBytes, 'windowBytes');
    assertNonNegSafeInt(minStrata, 'minStrata');
    assertNonNegSafeInt(maxStrata, 'maxStrata');
    const raw = encode(text);
    const opts = stringifyChecked({
      limits,
      options: {
        max_relative_error: maxRelativeError,
        window_bytes: windowBytes,
        min_strata: minStrata,
        max_strata: maxStrata,
        max_sample_fraction: maxSampleFraction,
      },
    });
    return read(
      this.#api,
      this.#api.checkContextSampled(this.#live(), raw, raw.length, reservedOutput, Number(allowProvisional), opts)
    );
  }
  fits(text, budget) {
    assertNonNegSafeInt(budget, 'budget');
    const raw = encode(text);
    const out = [0];
    const err = this.#api.fits(this.#live(), raw, raw.length, budget, out);
    if (err) read(this.#api, err);
    return Boolean(out[0]);
  }
  truncate(text, budget) {
    assertNonNegSafeInt(budget, 'budget');
    const raw = encode(text);
    const out = [0];
    const err = this.#api.truncateByteLen(this.#live(), raw, raw.length, budget, out);
    if (err) read(this.#api, err);
    const n = safeNumber(out[0]);
    if (n === raw.length) return text;
    if (n === 0) return '';
    return raw.subarray(0, n).toString('utf8');
  }
  chunks(text, budget) {
    assertNonNegSafeInt(budget, 'budget');
    const raw = encode(text);
    const endsPtr = [null];
    const countOut = [0];
    const err = this.#api.chunksEnds(this.#live(), raw, raw.length, budget, endsPtr, countOut);
    let ends;
    try {
      if (err) read(this.#api, err);
      const n = safeNumber(countOut[0]);
      if (n === 0) return [];
      ends = koffi.decode(endsPtr[0], 'uint64_t', n);
    } finally {
      if (endsPtr[0]) this.#api.freeU64Array(endsPtr[0]);
    }
    if (ends.length === 1 && safeNumber(ends[0]) === raw.length) return [text];
    const out = new Array(ends.length);
    let prev = 0;
    for (let i = 0; i < ends.length; i++) {
      const end = safeNumber(ends[i]);
      out[i] = raw.subarray(prev, end).toString('utf8');
      prev = end;
    }
    return out;
  }
  chunkWith(text, { maxTokens, overlapTokens = 0, boundary = 'token' }) {
    assertNonNegSafeInt(maxTokens, 'maxTokens');
    assertNonNegSafeInt(overlapTokens, 'overlapTokens');
    const bCode = boundary === 'token' ? 0 : boundary === 'line' ? 1 : boundary === 'paragraph' ? 2 : boundary === 'sentence' ? 3 : -1;
    if (bCode < 0) throw new Error(`invalid boundary: ${String(boundary)}`);
    const raw = encode(text);
    const triPtr = [null];
    const countOut = [0];
    const err = this.#api.chunkWithMeta(this.#live(), raw, raw.length, maxTokens, overlapTokens, bCode, triPtr, countOut);
    let vals;
    let n;
    try {
      if (err) read(this.#api, err);
      n = safeNumber(countOut[0]);
      if (n === 0) return [];
      vals = koffi.decode(triPtr[0], 'uint64_t', n * 3);
    } finally {
      if (triPtr[0]) this.#api.freeU64Array(triPtr[0]);
    }
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
      const s = safeNumber(vals[i * 3]);
      const e = safeNumber(vals[i * 3 + 1]);
      const t = safeNumber(vals[i * 3 + 2]);
      out[i] = {
        text: s === 0 && e === raw.length ? text : raw.subarray(s, e).toString('utf8'),
        start_byte: s,
        end_byte: e,
        tokens: t,
      };
    }
    return out;
  }
  anthropicMessages(request) { return this.count({op: 'anthropic_messages', request}); }
  anthropicMessagesDetailed(request) { return this.count({op: 'anthropic_messages_detailed', request}); }
  geminiRequest(request, { cachedTokens } = {}) {
    const payload = { op: 'gemini_request', request };
    if (cachedTokens !== undefined && cachedTokens !== null) {
      assertNonNegSafeInt(cachedTokens, 'cachedTokens');
      payload.cached_tokens = cachedTokens;
    }
    return this.count(payload);
  }
  geminiRequestDetailed(request, { cachedTokens } = {}) {
    const payload = { op: 'gemini_request_detailed', request };
    if (cachedTokens !== undefined && cachedTokens !== null) {
      assertNonNegSafeInt(cachedTokens, 'cachedTokens');
      payload.cached_tokens = cachedTokens;
    }
    return this.count(payload);
  }
  chat(request) { return this.count({op: 'chat', request}); }
  chatDetailed(request) { return this.count({op: 'chat_detailed', request}); }
  openaiResponses(request, { priorTokens } = {}) {
    const payload = { op: 'openai_responses', request };
    if (priorTokens !== undefined && priorTokens !== null) {
      assertNonNegSafeInt(priorTokens, 'priorTokens');
      payload.prior_tokens = priorTokens;
    }
    return this.count(payload);
  }
  countRequest(request) { return this.count({op: 'count_request', request}); }
  profileRequest(request, prices = null) { return this.count({op: 'profile_request', request, prices}); }
  countRequestsBatch(requests) {
    assertIterableNotString(requests, 'requests');
    return this.count({op: 'count_requests_batch', requests: Array.from(requests)});
  }
  tokenSpans(text) {
    const raw = encode(text);
    const pairsPtr = [null];
    const countOut = [0];
    const err = this.#api.tokenSpans(this.#live(), raw, raw.length, pairsPtr, countOut);
    let vals;
    let n;
    try {
      if (err) read(this.#api, err);
      n = safeNumber(countOut[0]);
      if (n === 0) return [];
      vals = koffi.decode(pairsPtr[0], 'uint64_t', n * 2);
    } finally {
      if (pairsPtr[0]) this.#api.freeU64Array(pairsPtr[0]);
    }
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
      out[i] = [safeNumber(vals[i * 2]), safeNumber(vals[i * 2 + 1])];
    }
    return out;
  }
  trimRequest(request, { maxTokens, reservedOutput = 0, strategy = 'drop_oldest', preserveToolPairs = true, truncateLast = false }) {
    assertNonNegSafeInt(maxTokens, 'maxTokens');
    assertNonNegSafeInt(reservedOutput, 'reservedOutput');
    return this.count({
      op: 'trim_request',
      request,
      options: {
        max_tokens: maxTokens,
        reserved_output: reservedOutput,
        strategy,
        preserve_tool_pairs: preserveToolPairs,
        truncate_last: truncateLast,
      },
    });
  }
  trimRequestsBatch(requests, { maxTokens, reservedOutput = 0, strategy = 'drop_oldest', preserveToolPairs = true, truncateLast = false }) {
    assertIterableNotString(requests, 'requests');
    assertNonNegSafeInt(maxTokens, 'maxTokens');
    assertNonNegSafeInt(reservedOutput, 'reservedOutput');
    return this.count({
      op: 'trim_requests_batch',
      requests: Array.from(requests),
      options: {
        max_tokens: maxTokens,
        reserved_output: reservedOutput,
        strategy,
        preserve_tool_pairs: preserveToolPairs,
        truncate_last: truncateLast,
      },
    });
  }
  checkContext(inputTokens, reservedOutput = 0, limits) {
    return this.count({op: 'check_context', input_tokens: inputTokens, reserved_output: reservedOutput, limits});
  }
  currencyCost(usage, pricing) { return this.count({op: 'currency_cost', usage, pricing}); }
  cost(usage, prices) { return this.count({op: 'cost', usage, prices}); }
  planBatch(tokens, planner, order = 'input') {
    assertIterableNotString(tokens, 'tokens');
    return this.count({op: 'plan_batch', tokens: Array.from(tokens), planner, order});
  }
  planBatchWithCosts(tokens, costsTrillionths, maxCostTrillionths, planner, order = 'input') {
    assertIterableNotString(tokens, 'tokens');
    assertIterableNotString(costsTrillionths, 'costsTrillionths');
    return this.count({
      op: 'plan_batch_with_costs',
      tokens: Array.from(tokens),
      costs_trillionths: Array.from(costsTrillionths, (v) => formatU128(v, 'costsTrillionths')),
      max_cost_trillionths: formatU128(maxCostTrillionths, 'maxCostTrillionths'),
      planner,
      order,
    });
  }
  #media(data, options) {
    const request = JSON.stringify(options);
    const [bytes, size] = nativeBytes(data);
    return read(this.#api, this.#api.media(this.#live(), bytes, size, request));
  }
  imageBytes(data, detail = 'auto') { return this.#media(data, {op: 'image', detail}); }
  audioBytes(data, direction, { allowResample = false } = {}) {
    return this.#media(data, {op: 'audio', direction, allow_resample: allowResample});
  }
  audioFile(path, direction, { allowResample = false } = {}) {
    return this.count({op: 'audio_file', path, direction, allow_resample: allowResample});
  }
  video(durationMs, { fps, width, height, detail = 'auto' } = {}) {
    assertNonNegSafeInt(durationMs, 'durationMs');
    if (width !== undefined && width !== null) assertNonNegSafeInt(width, 'width');
    if (height !== undefined && height !== null) assertNonNegSafeInt(height, 'height');
    return this.count({op: 'video', duration_ms: durationMs, fps, width, height, detail});
  }
  wavBytes(data, direction) { return this.#media(data, {op: 'wav', direction}); }
  pdfBytes(data) { return this.#media(data, {op: 'pdf'}); }
  imageFile(path, detail = 'auto') { return this.count({op: 'image_file', path, detail}); }
  userMessage(text, calibration) { return this.count({ op: 'user_message', text, calibration }); }
  speechRequest(text, voice) { return this.count({ op: 'speech_request', text, voice }); }
  image(width, height, detail = 'auto') { return this.count({ op: 'image', width, height, detail }); }
  audio(frames, sampleRate, direction, { allowResample = false } = {}) {
    return this.count({ op: 'audio', frames, sample_rate: sampleRate, direction, allow_resample: allowResample });
  }
  wavFile(path, direction) { return this.count({ op: 'wav_file', path, direction }); }
  pdfFile(path) { return this.count({ op: 'pdf_file', path }); }
  close() {
    const handle = this.#handle;
    if (handle) {
      this.#handle = null;
      finalizer.unregister(this);
      this.#api.close(handle);
    }
  }
}

const disposeSymbol = typeof Symbol.dispose === 'symbol' ? Symbol.dispose : Symbol.for('Symbol.dispose');
CounterPool.prototype[disposeSymbol] = CounterPool.prototype.close;
StreamCounter.prototype[disposeSymbol] = StreamCounter.prototype.close;
Counter.prototype[disposeSymbol] = Counter.prototype.close;
