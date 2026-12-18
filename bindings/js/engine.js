// Shared, synchronous estimator. Each distribution supplies moduleBytes().
const encoder = new TextEncoder();
const decoder = new TextDecoder();
const modes = Object.freeze(["balanced", "fast", "full", "tiny"]);
const v3Modes = Object.freeze(["balanced", "fast", "full", "tiny", "selective"]);
let wasm, scratch, bytes, view;

function init() {
  if (wasm) return;
  const binary = moduleBytes();
  wasm = new WebAssembly.Instance(new WebAssembly.Module(binary)).exports;
  if (wasm.tocolo_light_v1_abi_version() !== 1) throw new Error("Incompatible Tocolo Light ABI");
  scratch = wasm.__heap_base.value;
  reserve(128);
}

function reserve(size) {
  const end = scratch + 16 + size;
  if (end > 0x7fffffff) throw new RangeError("Input exceeds the WebAssembly address limit");
  const available = wasm.memory.buffer.byteLength;
  if (available < end) wasm.memory.grow(Math.ceil((end - available) / 65536));
  if (!bytes || bytes.buffer !== wasm.memory.buffer) {
    bytes = new Uint8Array(wasm.memory.buffer, scratch + 16);
    view = new DataView(wasm.memory.buffer, scratch, 16);
  }
}

function write(text) {
  if (typeof text === "string") {
    const valid = typeof text.isWellFormed === "function"
      ? text.isWellFormed() : !/[\uD800-\uDFFF]/u.test(text);
    if (!valid) throw new TypeError("Unpaired UTF-16 surrogate");
    reserve(text.length * 3);
    return encoder.encodeInto(text, bytes).written;
  }
  if (!(text instanceof Uint8Array)) throw new TypeError("Expected a string or Uint8Array");
  reserve(text.byteLength);
  bytes.set(text);
  return text.byteLength;
}

function familyName(id) {
  const ptr = wasm.tocolo_light_v1_family_name(id);
  if (!ptr) return null;
  const data = new Uint8Array(wasm.memory.buffer, ptr, 32);
  return decoder.decode(data.subarray(0, data.indexOf(0)));
}

function families() {
  init();
  const result = [];
  for (let i = 0; ; i++) {
    const name = familyName(i);
    if (name === null) return result;
    result.push(name);
  }
}

class Estimator {
  #id;
  #mode;
  #family;
  constructor(model = "o200k", mode = "balanced") {
    if (typeof model !== "string") throw new TypeError("Expected a model or family name");
    this.#mode = modes.indexOf(mode);
    if (this.#mode < 0) throw new RangeError("Expected balanced, fast, full or tiny");
    init();
    const length = write(model);
    this.#id = wasm.tocolo_light_v1_resolve(scratch + 16, length);
    bytes.fill(0, 0, length);
    if (this.#id < 0) throw new RangeError("Unknown Tocolo Light model or family");
    this.#family = familyName(this.#id);
  }
  get family() { return this.#family; }
  get mode() { return modes[this.#mode]; }
  #count(text, details) {
    const totalBytes = write(text);
    // TextEncoder guarantees UTF-8. Arbitrary bytes go through the checked API.
    const fn = typeof text === "string" ? wasm.tocolo_light_v1_estimate_valid_utf8
      : wasm.tocolo_light_v1_estimate;
    try {
      const code = fn(this.#id, this.#mode, scratch + 16, totalBytes, scratch);
      if (code) throw new TypeError("Expected valid UTF-8");
      // Wasm32 buffers and estimates fit into the low 32 bits.
      const tokens = view.getUint32(0, true);
      if (!details) return tokens;
      const sampledBytes = view.getUint32(8, true);
      return { tokens, quality: "estimate", method: "tocolo-light-v1",
        family: this.#family, mode: modes[this.#mode], sampledBytes, totalBytes,
        sampled: sampledBytes < totalBytes };
    } finally {
      bytes.fill(0, 0, totalBytes);
    }
  }
  estimate(text) { return this.#count(text, true); }
  tokens(text) { return this.#count(text, false); }
}

function estimate(text, model, mode) {
  return new Estimator(model, mode).estimate(text);
}

class V3Estimator {
  #id;
  #mode;
  #family;
  constructor(model = "o200k", mode = "selective") {
    if (typeof model !== "string") throw new TypeError("Expected a model or family name");
    this.#mode = v3Modes.indexOf(mode);
    if (this.#mode < 0) throw new RangeError("Expected selective, balanced, fast, full or tiny");
    init();
    if (typeof wasm.tocolo_light_v3_estimate !== "function") {
      throw new Error("WebAssembly module was built without v3 support");
    }
    const length = write(model);
    this.#id = wasm.tocolo_light_v1_resolve(scratch + 16, length);
    bytes.fill(0, 0, length);
    if (this.#id < 0) throw new RangeError("Unknown Tocolo Light model or family");
    this.#family = familyName(this.#id);
  }
  get family() { return this.#family; }
  get mode() { return v3Modes[this.#mode]; }
  #count(text, details) {
    const totalBytes = write(text);
    const fn = typeof text === "string" ? wasm.tocolo_light_v3_estimate_valid_utf8
      : wasm.tocolo_light_v3_estimate;
    try {
      const code = fn(this.#id, this.#mode, scratch + 16, totalBytes, scratch);
      if (code) throw new TypeError("Expected valid UTF-8");
      const tokens = view.getUint32(0, true);
      if (!details) return tokens;
      const sampledBytes = view.getUint32(8, true);
      return { tokens, quality: "estimate", method: "tocolo-light-v3",
        family: this.#family, mode: v3Modes[this.#mode], sampledBytes, totalBytes,
        sampled: sampledBytes < totalBytes };
    } finally {
      bytes.fill(0, 0, totalBytes);
    }
  }
  estimate(text) { return this.#count(text, true); }
  tokens(text) { return this.#count(text, false); }
  tokensBatch(texts) {
    const out = [];
    for (const item of texts) out.push(this.#count(item, false));
    return out;
  }
  fits(text, maxTokens) {
    if (!Number.isInteger(maxTokens) || maxTokens < 0)
      throw new RangeError("Expected a non-negative integer maxTokens");
    return this.#count(text, false) <= maxTokens;
  }
  prefixWithinTokens(text, maxTokens) {
    if (!Number.isInteger(maxTokens) || maxTokens < 0)
      throw new RangeError("Expected a non-negative integer maxTokens");
    const totalBytes = write(text);
    const fn = typeof text === "string"
      ? wasm.tocolo_light_v3_prefix_within_tokens_valid_utf8
      : wasm.tocolo_light_v3_prefix_within_tokens;
    try {
      const code = fn(this.#id, scratch + 16, totalBytes, BigInt(maxTokens), scratch);
      if (code) throw new TypeError("Expected valid UTF-8");
      return view.getUint32(0, true);
    } finally {
      bytes.fill(0, 0, totalBytes);
    }
  }
  truncate(text, maxTokens) {
    const cut = this.prefixWithinTokens(text, maxTokens);
    if (text instanceof Uint8Array) return text.subarray(0, cut);
    if (cut === 0) return "";
    const encoded = encoder.encode(text);
    return cut >= encoded.byteLength ? text : decoder.decode(encoded.subarray(0, cut));
  }
  *chunks(text, maxTokens) {
    if (typeof text !== "string") throw new TypeError("Expected a string");
    if (!Number.isInteger(maxTokens) || maxTokens < 0)
      throw new RangeError("Expected a non-negative integer maxTokens");
    if (maxTokens === 0 || text.length === 0) return;
    const encoded = encoder.encode(text);
    let pos = 0;
    while (pos < encoded.byteLength) {
      let cut = this.prefixWithinTokens(encoded.subarray(pos), maxTokens);
      if (cut === 0) {
        const lead = encoded[pos];
        cut = lead < 0x80 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
      }
      yield decoder.decode(encoded.subarray(pos, pos + cut));
      pos += cut;
    }
  }
}

function estimateV3(text, model, mode) {
  return new V3Estimator(model, mode).estimate(text);
}
