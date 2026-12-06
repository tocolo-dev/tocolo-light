import { fileURLToPath } from 'node:url';
import koffi from 'koffi';

const finalizer = new FinalizationRegistry(({ close, handle }) => close(handle));

export class Counter {
  #handle;
  #count;
  #text;
  #close;
  #free;
  constructor(model, { library = process.env.LEXCOUNT_LIBRARY, cache = null, exactText = false } = {}) {
    const file = { win32: 'lexcount.dll', darwin: 'liblexcount.dylib' }[process.platform] ?? 'liblexcount.so';
    library ??= fileURLToPath(new URL('./native/' + file, import.meta.url));
    if (model.includes('\0') || cache?.includes('\0')) throw new Error('model and cache must be NUL-free');
    const lib = koffi.load(library);
    const open = lib.func('void *lexcount_v1_open(const char *id, const char *cache, uint8_t strict, _Out_ void **handle)');
    this.#text = lib.func('void *lexcount_v1_text(const void *handle, const uint8_t *text, size_t size)');
    this.#count = lib.func('void *lexcount_v1_count(const void *handle, const char *request)');
    this.#close = lib.func('void lexcount_v1_close(void *handle)');
    this.#free = lib.func('void lexcount_v1_free(void *s)');
    const out = [null];
    const error = open(model, cache, Number(exactText), out);
    if (error) this.#read(error);
    this.#handle = out[0];
    finalizer.register(this, { close: this.#close, handle: this.#handle }, this);
  }
  #read(pointer) {
    let result;
    try { result = JSON.parse(koffi.decode(pointer, 'char', -1)); }
    finally { this.#free(pointer); }
    if (result.error) throw new Error(result.error);
    return result;
  }
  count(request) {
    if (!this.#handle) throw new Error('closed counter');
    if (request.op === 'audio' && (!Number.isSafeInteger(request.frames) || request.frames < 0)) {
      throw new RangeError('frames must be a nonnegative safe integer');
    }
    const result = this.#read(this.#count(this.#handle, JSON.stringify(request)));
    if (request.op === 'audio' && !Number.isSafeInteger(result.tokens)) throw new RangeError('audio count exceeds safe integer range');
    return result;
  }
  text(text, calibration) {
    if (calibration) return this.count({ op: 'text', text, calibration });
    if (!this.#handle) throw new Error('closed counter');
    if (typeof text !== 'string' || !text.isWellFormed()) throw new TypeError('expected well-formed Unicode text');
    const raw = Buffer.from(text);
    return this.#read(this.#text(this.#handle, raw, raw.length));
  }
  userMessage(text, calibration) { return this.count({ op: 'user_message', text, calibration }); }
  speechRequest(text, voice) { return this.count({ op: 'speech_request', text, voice }); }
  image(width, height, detail = 'auto') { return this.count({ op: 'image', width, height, detail }); }
  audio(frames, sampleRate, direction) {
    return this.count({ op: 'audio', frames, sample_rate: sampleRate, direction });
  }
  wavFile(path, direction) { return this.count({ op: 'wav_file', path, direction }); }
  pdf(path) { return this.count({ op: 'pdf_file', path }); }
  close() {
    if (this.#handle) {
      finalizer.unregister(this);
      this.#close(this.#handle);
      this.#handle = null;
    }
  }
}
