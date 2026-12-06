import { fileURLToPath } from 'node:url';
import koffi from 'koffi';

const finalizer = new FinalizationRegistry(({ close, handle }) => close(handle));

const libraries = new Map();
const pooled = Symbol();
function native(library = process.env.LEXCOUNT_LIBRARY) {
  const file = { win32: 'lexcount.dll', darwin: 'liblexcount.dylib' }[process.platform] ?? 'liblexcount.so';
  library ??= fileURLToPath(new URL('./native/' + file, import.meta.url));
  if (libraries.has(library)) return libraries.get(library);
  const lib = koffi.load(library);
  const api = {
    open: lib.func('void *lexcount_v2_open(const char *id, const char *cache, uint8_t strict, _Out_ void **handle)'),
    counterInfo: lib.func('void *lexcount_v2_counter_info(const void *handle)'),
    poolNew: lib.func('void *lexcount_v2_pool_new(const char *cache, _Out_ void **out)'),
    poolOpen: lib.func('void *lexcount_v2_pool_open(const void *pool, const char *id, uint8_t strict, _Out_ void **out)'),
    poolClose: lib.func('void lexcount_v2_pool_close(void *pool)'),
    count: lib.func('void *lexcount_v2_count(const void *handle, const char *request)'),
    tokens: lib.func('void *lexcount_v2_text_tokens(const void *handle, const uint8_t *text, size_t size, _Out_ uint64_t *tokens)'),
    batch: lib.func('void *lexcount_v2_text_batch(const void *handle, const uint8_t *text, size_t size, const size_t *ends, size_t n, uint64_t *out)'),
    media: lib.func('void *lexcount_v2_media(const void *handle, const uint8_t *data, size_t size, const char *options)'),
    models: lib.func('void *lexcount_v2_models(void)'),
    info: lib.func('void *lexcount_v2_model_info(const char *id)'),
    close: lib.func('void lexcount_v2_close(void *handle)'),
    free: lib.func('void lexcount_v2_free(void *s)'),
  };
  libraries.set(library, api);
  return api;
}

function read(api, pointer) {
  let result;
  try {
    result = JSON.parse(koffi.decode(pointer, 'char', -1), (_key, value) => {
      if (typeof value === 'number' && !Number.isSafeInteger(value)) {
        throw new RangeError('native result exceeds safe integer range');
      }
      return value;
    });
  }
  finally { api.free(pointer); }
  if (result.error) throw new Error(result.error);
  return result;
}
export function models({library} = {}) {
  const api = native(library);
  return read(api, api.models());
}
export function modelInfo(id, {library} = {}) {
  if (id.includes('\0')) throw new Error('model must be NUL-free');
  const api = native(library);
  return read(api, api.info(id));
}
function encode(text) {
  if (typeof text !== 'string' || !text.isWellFormed()) throw new TypeError('expected well-formed Unicode text');
  return Buffer.from(text);
}

export class CounterPool {
  #api;
  #handle;
  constructor(cache, {library} = {}) {
    if (typeof cache !== 'string' || cache.includes('\0')) throw new Error('invalid cache path');
    this.#api = native(library);
    const out = [null];
    const err = this.#api.poolNew(cache, out);
    if (err) read(this.#api, err);
    this.#handle = out[0];
    finalizer.register(this, {close: this.#api.poolClose, handle: this.#handle}, this);
  }
  open(model, {exactText = false} = {}) {
    if (typeof model !== 'string' || model.includes('\0')) throw new Error('invalid model');
    if (!this.#handle) throw new Error('closed pool');
    const out = [null];
    const err = this.#api.poolOpen(this.#handle, model, Number(Boolean(exactText)), out);
    if (err) read(this.#api, err);
    return new Counter(model, {[pooled]: {api: this.#api, handle: out[0]}});
  }
  close() {
    if (this.#handle) {
      finalizer.unregister(this);
      this.#api.poolClose(this.#handle);
      this.#handle = null;
    }
  }
  [Symbol.dispose]() { this.close(); }
}

export class Counter {
  #handle;
  #api;
  #profile;
  constructor(model, { library, cache = null, exactText = false, [pooled]: shared } = {}) {
    if (model.includes('\0') || cache?.includes('\0')) throw new Error('model and cache must be NUL-free');
    this.#api = shared?.api ?? native(library);
    const out = [shared?.handle ?? null];
    const error = shared ? null : this.#api.open(model, cache, Number(exactText), out);
    if (error) read(this.#api, error);
    this.#handle = out[0];
    finalizer.register(this, { close: this.#api.close, handle: this.#handle }, this);
    const meta = read(this.#api, this.#api.counterInfo(this.#handle));
    this.#profile = { quality: meta.quality, method: meta.method };
  }
  #live() {
    if (!this.#handle) throw new Error('closed counter');
    return this.#handle;
  }
  count(request) {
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
      request.op === 'video';
    const json = JSON.stringify(request, (_key, value) => {
      if (typeof value === 'number' && !(structured ? Number.isFinite(value) : Number.isSafeInteger(value))) {
        throw new RangeError('numeric request fields must be safe integers');
      }
      return value;
    });
    const result = read(this.#api, this.#api.count(this.#live(), json));
    return result;
  }
  text(text, calibration) {
    if (calibration) return this.count({ op: 'text', text, calibration });
    const handle = this.#live();
    const raw = encode(text);
    const out = [0];
    const error = this.#api.tokens(handle, raw, raw.length, out);
    if (error) read(this.#api, error);
    return {...this.#profile, tokens: Number(out[0])};
  }
  textBatch(texts) {
    const handle = this.#live();
    if (typeof texts === 'string' || typeof texts?.[Symbol.iterator] !== 'function') throw new TypeError('expected an iterable of strings');
    const buffers = Array.from(texts, encode);
    const data = Buffer.concat(buffers);
    let size = 0;
    const ends = buffers.map(b => (size += b.length));
    const counts = new BigUint64Array(ends.length);
    const error = this.#api.batch(handle, data, size, ends, ends.length, counts);
    if (error) read(this.#api, error);
    return Array.from(counts, Number);
  }
  truncate(text, budget) { return this.count({op: 'truncate', text, budget}); }
  chunks(text, budget) { return this.count({op: 'chunks', text, budget}); }
  chunkWith(text, { maxTokens, overlapTokens = 0, boundary = 'token' }) {
    return this.count({
      op: 'chunk_with',
      text,
      options: { max_tokens: maxTokens, overlap_tokens: overlapTokens, boundary },
    });
  }
  anthropicMessages(request) { return this.count({op: 'anthropic_messages', request}); }
  anthropicMessagesDetailed(request) { return this.count({op: 'anthropic_messages_detailed', request}); }
  geminiRequest(request) { return this.count({op: 'gemini_request', request}); }
  geminiRequestDetailed(request) { return this.count({op: 'gemini_request_detailed', request}); }
  chat(request) { return this.count({op: 'chat', request}); }
  chatDetailed(request) { return this.count({op: 'chat_detailed', request}); }
  openaiResponses(request) { return this.count({op: 'openai_responses', request}); }
  countRequest(request) { return this.count({op: 'count_request', request}); }
  checkContext(inputTokens, reservedOutput = 0, limits) {
    return this.count({op: 'check_context', input_tokens: inputTokens, reserved_output: reservedOutput, limits});
  }
  cost(usage, prices) { return this.count({op: 'cost', usage, prices}); }
  planBatch(tokens, planner, order = 'input') { return this.count({op: 'plan_batch', tokens, planner, order}); }
  #media(data, options) {
    if (!(data instanceof Uint8Array)) throw new TypeError('expected a Uint8Array');
    const request = JSON.stringify(options);
    const size = data.byteLength;
    return read(this.#api, this.#api.media(this.#live(), data, size, request));
  }
  imageBytes(data, detail = 'auto') { return this.#media(data, {op: 'image', detail}); }
  audioBytes(data, direction, { allowResample = false } = {}) {
    return this.#media(data, {op: 'audio', direction, allow_resample: allowResample});
  }
  audioFile(path, direction, { allowResample = false } = {}) {
    return this.count({op: 'audio_file', path, direction, allow_resample: allowResample});
  }
  video(durationMs, { fps, width, height, detail = 'auto' } = {}) {
    return this.count({op: 'video', duration_ms: durationMs, fps, width, height, detail});
  }
  wavBytes(data, direction) { return this.#media(data, {op: 'wav', direction}); }
  pdfBytes(data) { return this.#media(data, {op: 'pdf'}); }
  imageFile(path, detail = 'auto') { return this.count({op: 'image_file', path, detail}); }
  [Symbol.dispose]() { this.close(); }
  userMessage(text, calibration) { return this.count({ op: 'user_message', text, calibration }); }
  speechRequest(text, voice) { return this.count({ op: 'speech_request', text, voice }); }
  image(width, height, detail = 'auto') { return this.count({ op: 'image', width, height, detail }); }
  audio(frames, sampleRate, direction, { allowResample = false } = {}) {
    return this.count({ op: 'audio', frames, sample_rate: sampleRate, direction, allow_resample: allowResample });
  }
  wavFile(path, direction) { return this.count({ op: 'wav_file', path, direction }); }
  pdfFile(path) { return this.count({ op: 'pdf_file', path }); }
  pdf(path) { return this.pdfFile(path); }
  close() {
    if (this.#handle) {
      finalizer.unregister(this);
      this.#api.close(this.#handle);
      this.#handle = null;
    }
  }
}
