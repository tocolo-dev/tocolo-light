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

function profileName(id) {
  const fn = typeof wasm.tocolo_light_v3_profile_name === "function"
    ? wasm.tocolo_light_v3_profile_name : wasm.tocolo_light_v1_family_name;
  const ptr = fn(id);
  if (!ptr) return null;
  const data = new Uint8Array(wasm.memory.buffer, ptr, 32);
  return decoder.decode(data.subarray(0, data.indexOf(0)));
}

function isWellFormedString(text) {
  return typeof text.isWellFormed === "function"
    ? text.isWellFormed() : !/[\uD800-\uDFFF]/u.test(text);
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
  constructor(model = "universal", mode = "selective", options) {
    if (typeof model !== "string") throw new TypeError("Expected a model or family name");
    this.#mode = v3Modes.indexOf(mode);
    if (this.#mode < 0) throw new RangeError("Expected selective, balanced, fast, full or tiny");
    const strict = options === undefined ? true : options.strict !== false;
    init();
    if (typeof wasm.tocolo_light_v3_estimate !== "function") {
      throw new Error("WebAssembly module was built without v3 support");
    }
    const resolver = strict
      ? (typeof wasm.tocolo_light_v3_resolve === "function"
        ? wasm.tocolo_light_v3_resolve : wasm.tocolo_light_v1_resolve)
      : wasm.tocolo_light_v3_resolve_loose;
    if (typeof resolver !== "function") {
      throw new Error("WebAssembly module was built without loose v3 resolution");
    }
    const length = write(model);
    this.#id = resolver(scratch + 16, length);
    bytes.fill(0, 0, length);
    if (this.#id < 0) throw new RangeError("Unknown Tocolo Light model or family");
    this.#family = profileName(this.#id);
  }
  static forModel(model, mode = "selective") {
    return new V3Estimator(model, mode, { strict: false });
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
    if (typeof text === "string") {
      if (!isWellFormedString(text)) throw new TypeError("Unpaired UTF-16 surrogate");
      if (text.length * 3 <= maxTokens) return true;
    }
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
  stream() {
    return V3Stream._fromId(this.#id, this.#family);
  }
  resume(prefix, knownTokens) {
    return V3Stream._resumeId(this.#id, this.#family, prefix, knownTokens);
  }
  prepare(text) {
    return V3Fragment._prepare(this.#id, this.#family, text);
  }
}

const INTERNAL = Symbol();

function readU64() {
  return view.getUint32(0, true) + view.getUint32(4, true) * 4294967296;
}

class V3Stream {
  #state;
  #family;
  constructor(model = "universal", internalState, internalFamily) {
    if (model === INTERNAL) {
      this.#state = internalState;
      this.#family = internalFamily;
      return;
    }
    const est = new V3Estimator(model, "full");
    const s = est.stream();
    this.#state = s.#state;
    this.#family = s.#family;
  }
  static forModel(model) {
    return V3Estimator.forModel(model, "full").stream();
  }
  static resume(prefix, knownTokens, model = "universal", options) {
    return new V3Estimator(model, "full", options).resume(prefix, knownTokens);
  }
  static resumeForModel(prefix, knownTokens, model) {
    return V3Estimator.forModel(model, "full").resume(prefix, knownTokens);
  }
  static _resumeId(id, family, prefix, knownTokens) {
    if (typeof wasm.tocolo_light_v3_stream_resume !== "function") {
      throw new Error("WebAssembly module was built without v3 resume support");
    }
    if (!Number.isInteger(knownTokens) || knownTokens < 0) {
      throw new RangeError("Expected a non-negative integer knownTokens");
    }
    const totalBytes = write(prefix);
    const stateOff = (totalBytes + 7) & ~7;
    reserve(stateOff + 48);
    const fn = typeof prefix === "string"
      ? wasm.tocolo_light_v3_stream_resume_valid_utf8
      : wasm.tocolo_light_v3_stream_resume;
    let state;
    try {
      const code = fn(id, scratch + 16, totalBytes, BigInt(knownTokens), scratch + 16 + stateOff);
      if (code === -2) throw new TypeError("Expected valid UTF-8");
      if (code) throw new RangeError("Invalid prefix token count");
      state = new Uint8Array(bytes.subarray(stateOff, stateOff + 40));
    } finally {
      bytes.fill(0, 0, stateOff + 40);
    }
    return new V3Stream(INTERNAL, state, family);
  }
  static _fromId(id, family) {
    if (typeof wasm.tocolo_light_v3_stream_init !== "function") {
      throw new Error("WebAssembly module was built without v3 stream support");
    }
    reserve(64);
    let state;
    try {
      const code = wasm.tocolo_light_v3_stream_init(id, scratch + 16);
      if (code) throw new RangeError("Unknown Tocolo Light model or family");
      state = new Uint8Array(bytes.subarray(0, 40));
    } finally {
      bytes.fill(0, 0, 40);
    }
    return new V3Stream(INTERNAL, state, family);
  }
  get family() { return this.#family; }
  copy() {
    return new V3Stream(INTERNAL, new Uint8Array(this.#state), this.#family);
  }
  push(chunk) {
    const totalBytes = write(chunk);
    const stateOff = (totalBytes + 7) & ~7;
    reserve(stateOff + 48);
    bytes.set(this.#state, stateOff);
    const fn = typeof chunk === "string"
      ? wasm.tocolo_light_v3_stream_push_valid_utf8
      : wasm.tocolo_light_v3_stream_push;
    try {
      const code = fn(scratch + 16 + stateOff, scratch + 16, totalBytes, scratch);
      if (code === -2) throw new TypeError("Expected valid UTF-8");
      if (code) throw new RangeError("Stream overflow or invalid state");
      this.#state.set(bytes.subarray(stateOff, stateOff + 40));
      return readU64();
    } finally {
      bytes.fill(0, 0, stateOff + 40);
    }
  }
  tokens() {
    reserve(64);
    bytes.set(this.#state, 0);
    try {
      const code = wasm.tocolo_light_v3_stream_tokens(scratch + 16, scratch);
      if (code) throw new Error("Invalid v3 stream state");
      return readU64();
    } finally {
      bytes.fill(0, 0, 40);
    }
  }
}

class V3Fragment {
  #state;
  #id;
  #family;
  constructor(text, model = "universal", internalId, internalFamily) {
    if (text === INTERNAL) {
      this.#state = model;
      this.#id = internalId;
      this.#family = internalFamily;
      return;
    }
    const est = new V3Estimator(model, "full");
    const frag = est.prepare(text);
    this.#state = frag.#state;
    this.#id = frag.#id;
    this.#family = frag.#family;
  }
  static forModel(text, model) {
    return V3Estimator.forModel(model, "full").prepare(text);
  }
  static _prepare(id, family, text) {
    if (typeof wasm.tocolo_light_v3_fragment_prepare !== "function") {
      throw new Error("WebAssembly module was built without v3 fragment support");
    }
    const totalBytes = write(text);
    const stateOff = (totalBytes + 7) & ~7;
    reserve(stateOff + 64);
    const fn = typeof text === "string"
      ? wasm.tocolo_light_v3_fragment_prepare_valid_utf8
      : wasm.tocolo_light_v3_fragment_prepare;
    let state;
    try {
      const code = fn(id, scratch + 16, totalBytes, scratch + 16 + stateOff);
      if (code === -2) throw new TypeError("Expected valid UTF-8");
      if (code) throw new RangeError("Failed to prepare v3 fragment");
      state = new Uint8Array(bytes.subarray(stateOff, stateOff + 64));
    } finally {
      bytes.fill(0, 0, stateOff + 64);
    }
    return new V3Fragment(INTERNAL, state, id, family);
  }
  get family() { return this.#family; }
  join(other) {
    if (!(other instanceof V3Fragment)) throw new TypeError("Expected a V3Fragment");
    reserve(128);
    bytes.set(this.#state, 0);
    bytes.set(other.#state, 64);
    let state;
    try {
      const code = wasm.tocolo_light_v3_fragment_join(scratch + 16, scratch + 16 + 64, scratch + 16);
      if (code === -1) throw new RangeError("Cannot join V3Fragments from different families");
      if (code) throw new Error("Invalid v3 fragment state");
      state = new Uint8Array(bytes.subarray(0, 64));
    } finally {
      bytes.fill(0, 0, 128);
    }
    return new V3Fragment(INTERNAL, state, this.#id, this.#family);
  }
  splice(insert, suffix) {
    if (!(suffix instanceof V3Fragment)) throw new TypeError("Expected a V3Fragment");
    const mid = V3Fragment._prepare(this.#id, this.#family, insert);
    return this.join(mid).join(suffix).tokens();
  }
  tokens() {
    reserve(64);
    bytes.set(this.#state, 0);
    try {
      const code = wasm.tocolo_light_v3_fragment_tokens(scratch + 16, scratch);
      if (code) throw new Error("Invalid v3 fragment state");
      return readU64();
    } finally {
      bytes.fill(0, 0, 64);
    }
  }
  averagedTokens() {
    if (typeof wasm.tocolo_light_v3_fragment_averaged_tokens !== "function") {
      throw new Error("WebAssembly module was built without v3 averagedTokens support");
    }
    reserve(64);
    bytes.set(this.#state, 0);
    try {
      const code = wasm.tocolo_light_v3_fragment_averaged_tokens(scratch + 16, scratch);
      if (code) throw new Error("Invalid v3 fragment state");
      return readU64();
    } finally {
      bytes.fill(0, 0, 64);
    }
  }
}

let defaultV3;
function getDefaultV3() {
  if (!defaultV3) defaultV3 = new V3Estimator("universal", "selective");
  return defaultV3;
}

function estimateV3(text, model = "universal", mode = "selective", options) {
  if (model === "universal" && mode === "selective" && options === undefined) {
    return getDefaultV3().estimate(text);
  }
  return new V3Estimator(model, mode, options).estimate(text);
}

function tokensV3(text, model = "universal", mode = "selective", options) {
  if (model === "universal" && mode === "selective" && options === undefined) {
    return getDefaultV3().tokens(text);
  }
  return new V3Estimator(model, mode, options).tokens(text);
}
