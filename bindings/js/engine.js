// Shared, synchronous estimator. Each distribution supplies moduleBytes().
const encoder = new TextEncoder();
const decoder = new TextDecoder();
const v1Modes = Object.freeze(["balanced", "fast", "full", "tiny"]);
const modes = Object.freeze(["balanced", "fast", "full", "tiny", "selective"]);
const details = Object.freeze(["auto", "low", "medium", "high", "original"]);
const boundaries = Object.freeze(["char", "word", "line", "paragraph"]);
const hasNodeBuf = typeof Buffer === "function"
  && typeof Buffer.from === "function"
  && typeof Buffer.prototype.utf8Write === "function";
let wasm, scratch, bytes, view, u32, wasmBuf;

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
    const buf = wasm.memory.buffer;
    bytes = new Uint8Array(buf, scratch + 16);
    view = new DataView(buf, scratch, 16);
    const aligned = (scratch + 16 + 7) & ~7;
    u32 = new Uint32Array(buf, aligned, (buf.byteLength - aligned) >>> 2);
    wasmBuf = hasNodeBuf ? Buffer.from(buf, scratch + 16) : null;
  }
}

function encodeStringInto(text, offset) {
  if (!isWellFormedString(text)) throw new TypeError("Unpaired UTF-16 surrogate");
  if (wasmBuf) return wasmBuf.utf8Write(text, offset);
  return encoder.encodeInto(text, offset === 0 ? bytes : bytes.subarray(offset)).written;
}

function packTileInto(tile, n, ptrsIdx, lensIdx, dataOff, tileMaxBytes, allStrings) {
  let pos = dataOff;
  if (!wasmBuf && allStrings && n >= 4 && tileMaxBytes <= 49152) {
    let hasNul = false;
    for (let i = 0; i < n; i++) {
      if (tile[i].indexOf("\0") >= 0) {
        hasNul = true;
        break;
      }
    }
    if (!hasNul) {
      const joined = tile.join("\0");
      if (!isWellFormedString(joined)) throw new TypeError("Unpaired UTF-16 surrogate");
      const written = encoder.encodeInto(joined, bytes.subarray(dataOff)).written;
      if (written === joined.length) {
        let p = dataOff;
        for (let i = 0; i < n; i++) {
          const len = tile[i].length;
          u32[ptrsIdx + i] = scratch + 16 + p;
          u32[lensIdx + i] = len;
          p += len + 1;
        }
      } else {
        let p = dataOff;
        let start = dataOff;
        let idx = 0;
        const lim = dataOff + written;
        while (p < lim) {
          if (bytes[p] === 0) {
            u32[ptrsIdx + idx] = scratch + 16 + start;
            u32[lensIdx + idx] = p - start;
            idx++;
            start = p + 1;
          }
          p++;
        }
        u32[ptrsIdx + idx] = scratch + 16 + start;
        u32[lensIdx + idx] = lim - start;
      }
      return dataOff + written;
    }
  }
  for (let i = 0; i < n; i++) {
    const item = tile[i];
    u32[ptrsIdx + i] = scratch + 16 + pos;
    let written;
    if (typeof item === "string") {
      written = encodeStringInto(item, pos);
    } else {
      bytes.set(item, pos);
      written = item.byteLength;
    }
    u32[lensIdx + i] = written;
    pos += written;
  }
  return pos;
}

function write(text) {
  if (typeof text === "string") {
    reserve(text.length * 3);
    return encodeStringInto(text, 0);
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
  if (typeof wasm.tocolo_light_v1_family_name !== "function") return ["universal"];
  const result = [];
  for (let i = 0; ; i++) {
    const name = familyName(i);
    if (name === null) return result;
    result.push(name);
  }
}

class V1Estimator {
  #id;
  #mode;
  #family;
  constructor(model = "o200k", mode = "balanced") {
    if (typeof model !== "string") throw new TypeError("Expected a model or family name");
    this.#mode = v1Modes.indexOf(mode);
    if (this.#mode < 0) throw new RangeError("Expected balanced, fast, full or tiny");
    init();
    const length = write(model);
    this.#id = wasm.tocolo_light_v1_resolve(scratch + 16, length);
    bytes.fill(0, 0, length);
    if (this.#id < 0) throw new RangeError("Unknown Tocolo Light model or family");
    this.#family = familyName(this.#id);
  }
  get family() { return this.#family; }
  get mode() { return v1Modes[this.#mode]; }
  #count(text, details) {
    const totalBytes = write(text);
    const fn = typeof text === "string" ? wasm.tocolo_light_v1_estimate_valid_utf8
      : wasm.tocolo_light_v1_estimate;
    try {
      const code = fn(this.#id, this.#mode, scratch + 16, totalBytes, scratch);
      if (code) throw new TypeError("Expected valid UTF-8");
      const count = view.getUint32(0, true);
      if (!details) return count;
      const sampledBytes = view.getUint32(8, true);
      return { tokens: count, quality: "estimate", method: "tocolo-light-v1",
        family: this.#family, mode: v1Modes[this.#mode], sampledBytes, totalBytes,
        sampled: sampledBytes < totalBytes };
    } finally {
      bytes.fill(0, 0, totalBytes);
    }
  }
  estimate(text) { return this.#count(text, true); }
  tokens(text) { return this.#count(text, false); }
}

function estimateV1(text, model, mode) {
  return new V1Estimator(model, mode).estimate(text);
}

class Estimator {
  #id;
  #mode;
  #family;
  constructor(model = "universal", mode = "selective", options) {
    if (typeof model !== "string") throw new TypeError("Expected a model or family name");
    this.#mode = modes.indexOf(mode);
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
    return new Estimator(model, mode, { strict: false });
  }
  get family() { return this.#family; }
  get mode() { return modes[this.#mode]; }
  #count(text, details, modeCode = this.#mode) {
    const totalBytes = write(text);
    const fn = typeof text === "string" ? wasm.tocolo_light_v3_estimate_valid_utf8
      : wasm.tocolo_light_v3_estimate;
    try {
      const code = fn(this.#id, modeCode, scratch + 16, totalBytes, scratch);
      if (code) throw new TypeError("Expected valid UTF-8");
      const count = view.getUint32(0, true);
      if (!details) return count;
      const sampledBytes = view.getUint32(8, true);
      return { tokens: count, quality: "estimate", method: "tocolo-light-v3",
        family: this.#family, mode: modes[modeCode], sampledBytes, totalBytes,
        sampled: sampledBytes < totalBytes };
    } finally {
      bytes.fill(0, 0, totalBytes);
    }
  }
  estimate(text) { return this.#count(text, true); }
  tokens(text) { return this.#count(text, false); }
  tokensBatch(texts) {
    const out = [];
    const batchValid = wasm.tocolo_light_v3_tokens_batch_valid_utf8;
    const batchChecked = wasm.tocolo_light_v3_tokens_batch;
    if (typeof batchValid !== "function" || typeof batchChecked !== "function") {
      for (const item of texts) out.push(this.#count(item, false));
      return out;
    }
    const TILE = 256;
    const MAX_PAYLOAD = 1 << 20;
    const tile = [];
    let tileMaxBytes = 0;
    let allStrings = true;
    const flush = () => {
      const n = tile.length;
      if (n === 0) return;
      const baseOff = (8 - ((scratch + 16) & 7)) & 7;
      const baseAddr = scratch + 16 + baseOff;
      const ptrsIdx = n * 2;
      const lensIdx = n * 3;
      const dataOff = baseOff + n * 16;
      reserve(dataOff + tileMaxBytes + n);
      let pos = dataOff;
      try {
        pos = packTileInto(tile, n, ptrsIdx, lensIdx, dataOff, tileMaxBytes, allStrings);
        const fn = allStrings ? batchValid : batchChecked;
        const code = fn(
          this.#id,
          this.#mode,
          baseAddr + n * 8,
          baseAddr + n * 12,
          n,
          baseAddr,
        );
        if (code) throw new TypeError("Expected valid UTF-8");
        for (let i = 0; i < n; i++) {
          out.push(u32[i * 2] + u32[i * 2 + 1] * 4294967296);
        }
      } finally {
        bytes.fill(0, baseOff, pos);
        tile.length = 0;
        tileMaxBytes = 0;
        allStrings = true;
      }
    };
    for (const item of texts) {
      let maxBytes;
      let isStr;
      if (typeof item === "string") {
        maxBytes = item.length * 3;
        isStr = true;
      } else if (item instanceof Uint8Array) {
        maxBytes = item.byteLength;
        isStr = false;
      } else {
        flush();
        throw new TypeError("Expected a string or Uint8Array");
      }
      if (maxBytes > MAX_PAYLOAD) {
        flush();
        out.push(this.#count(item, false));
        continue;
      }
      if (tile.length === TILE || (tile.length > 0 && tileMaxBytes + maxBytes > MAX_PAYLOAD)) {
        flush();
      }
      tile.push(item);
      tileMaxBytes += maxBytes;
      if (!isStr) allStrings = false;
    }
    flush();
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
  prefixWithinTokens(text, maxTokens, boundary = "char") {
    if (!Number.isInteger(maxTokens) || maxTokens < 0)
      throw new RangeError("Expected a non-negative integer maxTokens");
    const b = boundaries.indexOf(boundary);
    if (b < 0) throw new RangeError("Expected char, word, line or paragraph");
    const totalBytes = write(text);
    const hasAt = typeof wasm.tocolo_light_v3_prefix_within_tokens_at === "function";
    try {
      let code;
      if (hasAt) {
        const fn = typeof text === "string"
          ? wasm.tocolo_light_v3_prefix_within_tokens_at_valid_utf8
          : wasm.tocolo_light_v3_prefix_within_tokens_at;
        code = fn(this.#id, scratch + 16, totalBytes, BigInt(maxTokens), b, scratch);
      } else {
        const fn = typeof text === "string"
          ? wasm.tocolo_light_v3_prefix_within_tokens_valid_utf8
          : wasm.tocolo_light_v3_prefix_within_tokens;
        code = fn(this.#id, scratch + 16, totalBytes, BigInt(maxTokens), scratch);
      }
      if (code) throw new TypeError("Expected valid UTF-8");
      return view.getUint32(0, true);
    } finally {
      bytes.fill(0, 0, totalBytes);
    }
  }
  truncate(text, maxTokens, boundary = "char") {
    const cut = this.prefixWithinTokens(text, maxTokens, boundary);
    if (text instanceof Uint8Array) return text.subarray(0, cut);
    if (cut === 0) return "";
    const encoded = encoder.encode(text);
    return cut >= encoded.byteLength ? text : decoder.decode(encoded.subarray(0, cut));
  }
  *chunks(text, maxTokens, options) {
    if (typeof text !== "string") throw new TypeError("Expected a string");
    if (!Number.isInteger(maxTokens) || maxTokens < 0)
      throw new RangeError("Expected a non-negative integer maxTokens");
    const overlapTokens = options?.overlapTokens ?? 0;
    const boundary = options?.boundary ?? "char";
    if (!Number.isInteger(overlapTokens) || overlapTokens < 0)
      throw new RangeError("Expected a non-negative integer overlapTokens");
    if (boundaries.indexOf(boundary) < 0)
      throw new RangeError("Expected char, word, line or paragraph");
    if (maxTokens === 0 || text.length === 0) return;
    const encoded = encoder.encode(text);
    const effOverlap = Math.min(overlapTokens, Math.max(0, maxTokens - 1));
    let pos = 0;
    while (pos < encoded.byteLength) {
      let cut = this.prefixWithinTokens(encoded.subarray(pos), maxTokens, boundary);
      if (cut === 0) {
        const lead = encoded[pos];
        cut = lead < 0x80 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
      }
      const chunkStr = decoder.decode(encoded.subarray(pos, pos + cut));
      yield chunkStr;
      if (pos + cut >= encoded.byteLength) break;
      if (effOverlap === 0) {
        pos += cut;
        continue;
      }
      const chars = Array.from(chunkStr);
      let lo = 1, hi = chars.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (this.#count(chars.slice(mid).join(""), false, 2) <= effOverlap) {
          hi = mid;
        } else {
          lo = mid + 1;
        }
      }
      let nextChar = hi;
      if (nextChar < chars.length && boundary !== "char" && !/\s/.test(chars[nextChar - 1])) {
        let ws = nextChar;
        while (ws < chars.length && !/\s/.test(chars[ws])) ws++;
        while (ws < chars.length && /\s/.test(chars[ws])) ws++;
        if (ws < chars.length) nextChar = ws;
      }
      const stepBytes = encoder.encode(chars.slice(0, Math.max(1, nextChar)).join("")).byteLength;
      pos += stepBytes;
    }
  }
  stream() {
    return Stream._fromId(this.#id, this.#family);
  }
  resume(prefix, knownTokens) {
    return Stream._resumeId(this.#id, this.#family, prefix, knownTokens);
  }
  prepare(text) {
    return Fragment._prepare(this.#id, this.#family, text);
  }
  chatOverhead() {
    if (typeof wasm.tocolo_light_v3_chat_overhead !== "function") {
      throw new Error("WebAssembly module was built without chat support");
    }
    reserve(32);
    const code = wasm.tocolo_light_v3_chat_overhead(this.#id, scratch);
    if (code) throw new Error("Invalid estimator profile");
    return {
      perMessage: view.getUint32(0, true),
      perName: view.getUint32(4, true),
      replyPrimer: view.getUint32(8, true),
    };
  }
  chatEstimate(messages) {
    const oh = this.chatOverhead();
    let textTokens = 0;
    let framingTokens = 0;
    let totalBytes = 0;
    let messageCount = 0;
    for (const msg of messages) {
      if (!msg || typeof msg !== "object") throw new TypeError("Expected message object");
      const role = msg.role ?? "";
      const content = msg.content ?? "";
      const name = msg.name;
      messageCount++;
      framingTokens += oh.perMessage;
      const rEst = this.#count(role, true);
      const cEst = this.#count(content, true);
      textTokens += rEst.tokens + cEst.tokens;
      totalBytes += rEst.totalBytes + cEst.totalBytes;
      if (name !== undefined && name !== null) {
        framingTokens += oh.perName;
        const nEst = this.#count(name, true);
        textTokens += nEst.tokens;
        totalBytes += nEst.totalBytes;
      }
    }
    if (messageCount > 0) framingTokens += oh.replyPrimer;
    return {
      tokens: textTokens + framingTokens,
      messageCount,
      framingTokens,
      totalBytes,
      family: this.#family,
      mode: modes[this.#mode],
      quality: "estimate",
      method: "tocolo-light-chat-v1",
    };
  }
  chatTokens(messages) {
    return this.chatEstimate(messages).tokens;
  }
  toolOverhead() {
    if (typeof wasm.tocolo_light_v3_tool_overhead !== "function") {
      return { base: 12, perTool: 8 };
    }
    reserve(32);
    const code = wasm.tocolo_light_v3_tool_overhead(this.#id, scratch);
    if (code) throw new Error("Invalid estimator profile");
    return { base: view.getUint32(0, true), perTool: view.getUint32(4, true) };
  }
  toolsTokens(tools) {
    const oh = this.toolOverhead();
    let total = 0, count = 0;
    for (const item of tools) {
      if (!item || typeof item !== "object") throw new TypeError("Expected tool object");
      const src = item.function && typeof item.function === "object" ? item.function : item;
      const name = src.name ?? "";
      const desc = src.description ?? "";
      const rawParams = src.parameters ?? src.input_schema ?? "";
      const params = typeof rawParams === "string" ? rawParams : JSON.stringify(rawParams);
      count++;
      total += oh.perTool + this.#count(name, false) + this.#count(desc, false) + this.#count(params, false);
    }
    if (count > 0) total += oh.base;
    return total;
  }
  fitMessages(messages, maxTokens, keepLeading = 1) {
    if (!Number.isInteger(maxTokens) || maxTokens < 0)
      throw new RangeError("Expected a non-negative integer maxTokens");
    if (!Number.isInteger(keepLeading) || keepLeading < 0)
      throw new RangeError("Expected a non-negative integer keepLeading");
    const list = Array.isArray(messages) ? messages : Array.from(messages);
    const n = list.length;
    if (n === 0) {
      return { keptLeading: 0, dropStart: 0, dropEnd: 0, droppedCount: 0, keptCount: 0, totalTokens: 0 };
    }
    const oh = this.chatOverhead();
    const costOf = (m) => {
      if (!m || typeof m !== "object") throw new TypeError("Expected message object");
      let c = oh.perMessage + this.#count(m.role ?? "", false) + this.#count(m.content ?? "", false);
      if (m.name !== undefined && m.name !== null) c += oh.perName + this.#count(m.name, false);
      return c;
    };
    const pinned = Math.min(keepLeading, n);
    let total = 0, keptLeading = 0;
    for (let i = 0; i < pinned; i++) {
      const c = costOf(list[i]);
      const nxt = keptLeading === 0 ? oh.replyPrimer + c : total + c;
      if (nxt > maxTokens) break;
      total = nxt;
      keptLeading++;
    }
    let dropEnd = n;
    if (keptLeading === pinned) {
      for (let i = n - 1; i >= pinned; i--) {
        const c = costOf(list[i]);
        const nxt = total === 0 ? oh.replyPrimer + c : total + c;
        if (nxt > maxTokens) break;
        total = nxt;
        dropEnd = i;
      }
    }
    const droppedCount = Math.max(0, dropEnd - keptLeading);
    return {
      keptLeading,
      dropStart: keptLeading,
      dropEnd,
      droppedCount,
      keptCount: n - droppedCount,
      totalTokens: total,
    };
  }
}

const INTERNAL = Symbol();

function readU64() {
  return view.getUint32(0, true) + view.getUint32(4, true) * 4294967296;
}

class Stream {
  #state;
  #family;
  #pending;
  constructor(model = "universal", internalState, internalFamily, internalPending) {
    if (model === INTERNAL) {
      this.#state = internalState;
      this.#family = internalFamily;
      this.#pending = internalPending ? new Uint8Array(internalPending) : new Uint8Array(0);
      return;
    }
    const est = new Estimator(model, "full");
    const s = est.stream();
    this.#state = s.#state;
    this.#family = s.#family;
    this.#pending = new Uint8Array(0);
  }
  static forModel(model) {
    return Estimator.forModel(model, "full").stream();
  }
  static resume(prefix, knownTokens, model = "universal", options) {
    return new Estimator(model, "full", options).resume(prefix, knownTokens);
  }
  static resumeForModel(prefix, knownTokens, model) {
    return Estimator.forModel(model, "full").resume(prefix, knownTokens);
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
    return new Stream(INTERNAL, state, family);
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
    return new Stream(INTERNAL, state, family);
  }
  get family() { return this.#family; }
  get pendingBytes() { return this.#pending.byteLength; }
  copy() {
    return new Stream(INTERNAL, new Uint8Array(this.#state), this.#family, this.#pending);
  }
  #pushComplete(chunk) {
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
  push(chunk) {
    if (this.#pending.byteLength > 0) {
      throw new TypeError("Cannot call push() while incomplete UTF-8 bytes are pending; use pushBytes()");
    }
    return this.#pushComplete(chunk);
  }
  pushBytes(chunk) {
    if (!(chunk instanceof Uint8Array)) throw new TypeError("Expected a Uint8Array");
    if (chunk.byteLength === 0) return this.tokens();
    let combined;
    if (this.#pending.byteLength > 0) {
      combined = new Uint8Array(this.#pending.byteLength + chunk.byteLength);
      combined.set(this.#pending, 0);
      combined.set(chunk, this.#pending.byteLength);
    } else {
      combined = chunk;
    }
    const dec = new TextDecoder("utf-8", { fatal: true });
    const decoded = dec.decode(combined, { stream: true });
    let nextPending = new Uint8Array(0);
    try {
      dec.decode();
    } catch {
      let start = combined.byteLength - 1;
      const floor = Math.max(0, combined.byteLength - 3);
      while (start > floor && (combined[start] & 0xc0) === 0x80) start--;
      nextPending = combined.slice(start);
    }
    const count = decoded.length > 0 ? this.#pushComplete(decoded) : this.tokens();
    this.#pending = nextPending;
    return count;
  }
  finish() {
    if (this.#pending.byteLength > 0) {
      throw new TypeError("Incomplete trailing UTF-8 sequence at end of stream");
    }
    return this.tokens();
  }
  tokens() {
    reserve(64);
    bytes.set(this.#state, 0);
    try {
      const code = wasm.tocolo_light_v3_stream_tokens(scratch + 16, scratch);
      if (code) throw new Error("Invalid stream state");
      return readU64();
    } finally {
      bytes.fill(0, 0, 40);
    }
  }
}

class Fragment {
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
    const est = new Estimator(model, "full");
    const frag = est.prepare(text);
    this.#state = frag.#state;
    this.#id = frag.#id;
    this.#family = frag.#family;
  }
  static forModel(text, model) {
    return Estimator.forModel(model, "full").prepare(text);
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
      if (code) throw new RangeError("Failed to prepare fragment");
      state = new Uint8Array(bytes.subarray(stateOff, stateOff + 64));
    } finally {
      bytes.fill(0, 0, stateOff + 64);
    }
    return new Fragment(INTERNAL, state, id, family);
  }
  get family() { return this.#family; }
  join(other) {
    if (!(other instanceof Fragment)) throw new TypeError("Expected a Fragment");
    reserve(128);
    bytes.set(this.#state, 0);
    bytes.set(other.#state, 64);
    let state;
    try {
      const code = wasm.tocolo_light_v3_fragment_join(scratch + 16, scratch + 16 + 64, scratch + 16);
      if (code === -1) throw new RangeError("Cannot join Fragments from different families");
      if (code) throw new Error("Invalid fragment state");
      state = new Uint8Array(bytes.subarray(0, 64));
    } finally {
      bytes.fill(0, 0, 128);
    }
    return new Fragment(INTERNAL, state, this.#id, this.#family);
  }
  splice(insert, suffix) {
    if (!(suffix instanceof Fragment)) throw new TypeError("Expected a Fragment");
    const mid = Fragment._prepare(this.#id, this.#family, insert);
    return this.join(mid).join(suffix).tokens();
  }
  tokens() {
    reserve(64);
    bytes.set(this.#state, 0);
    try {
      const code = wasm.tocolo_light_v3_fragment_tokens(scratch + 16, scratch);
      if (code) throw new Error("Invalid fragment state");
      return readU64();
    } finally {
      bytes.fill(0, 0, 64);
    }
  }
  averagedTokens() {
    if (typeof wasm.tocolo_light_v3_fragment_averaged_tokens !== "function") {
      throw new Error("WebAssembly module was built without averagedTokens support");
    }
    reserve(64);
    bytes.set(this.#state, 0);
    try {
      const code = wasm.tocolo_light_v3_fragment_averaged_tokens(scratch + 16, scratch);
      if (code) throw new Error("Invalid fragment state");
      return readU64();
    } finally {
      bytes.fill(0, 0, 64);
    }
  }
}

let defaultEstimator;
function getDefault() {
  if (!defaultEstimator) defaultEstimator = new Estimator("universal", "selective");
  return defaultEstimator;
}

function estimate(text, model = "universal", mode = "selective", options) {
  if (model === "universal" && mode === "selective" && options === undefined) {
    return getDefault().estimate(text);
  }
  return new Estimator(model, mode, options).estimate(text);
}

function tokens(text, model = "universal", mode = "selective", options) {
  if (model === "universal" && mode === "selective" && options === undefined) {
    return getDefault().tokens(text);
  }
  return new Estimator(model, mode, options).tokens(text);
}

function tokensBatch(texts, model = "universal", mode = "selective", options) {
  if (model === "universal" && mode === "selective" && options === undefined) {
    return getDefault().tokensBatch(texts);
  }
  return new Estimator(model, mode, options).tokensBatch(texts);
}

function tokensRange(text, mode = "selective") {
  const m = modes.indexOf(mode);
  if (m < 0) throw new RangeError("Expected selective, balanced, fast, full or tiny");
  init();
  if (typeof wasm.tocolo_light_v3_tokens_range !== "function") {
    throw new Error("WebAssembly module was built without tokensRange support");
  }
  const totalBytes = write(text);
  const outOff = (totalBytes + 7) & ~7;
  reserve(outOff + 32);
  const fn = typeof text === "string"
    ? wasm.tocolo_light_v3_tokens_range_valid_utf8
    : wasm.tocolo_light_v3_tokens_range;
  try {
    const code = fn(m, scratch + 16, totalBytes, scratch + 16 + outOff);
    if (code === -2) throw new TypeError("Expected valid UTF-8");
    if (code) throw new RangeError("Invalid Tocolo Light arguments");
    const rView = new DataView(wasm.memory.buffer, scratch + 16 + outOff, 24);
    return {
      low: rView.getUint32(0, true) + rView.getUint32(4, true) * 4294967296,
      median: rView.getUint32(8, true) + rView.getUint32(12, true) * 4294967296,
      high: rView.getUint32(16, true) + rView.getUint32(20, true) * 4294967296,
    };
  } finally {
    bytes.fill(0, 0, outOff + 24);
  }
}

function tokensRangeBatch(texts, mode = "selective") {
  const m = modes.indexOf(mode);
  if (m < 0) throw new RangeError("Expected selective, balanced, fast, full or tiny");
  init();
  const batchChecked = wasm.tocolo_light_v3_tokens_range_batch;
  const batchValid = wasm.tocolo_light_v3_tokens_range_batch_valid_utf8;
  const out = [];
  if (typeof batchChecked !== "function" || typeof batchValid !== "function") {
    for (const item of texts) out.push(tokensRange(item, mode));
    return out;
  }
  const TILE = 256;
  const MAX_PAYLOAD = 1 << 20;
  const tile = [];
  let tileMaxBytes = 0;
  let allStrings = true;
  const flush = () => {
    const n = tile.length;
    if (n === 0) return;
    const baseOff = (8 - ((scratch + 16) & 7)) & 7;
    const baseAddr = scratch + 16 + baseOff;
    const ptrsIdx = n * 6;
    const lensIdx = n * 7;
    const dataOff = baseOff + n * 32;
    reserve(dataOff + tileMaxBytes + n);
    let pos = dataOff;
    try {
      pos = packTileInto(tile, n, ptrsIdx, lensIdx, dataOff, tileMaxBytes, allStrings);
      const fn = allStrings ? batchValid : batchChecked;
      const code = fn(m, baseAddr + n * 24, baseAddr + n * 28, n, baseAddr);
      if (code) throw new TypeError("Expected valid UTF-8");
      for (let i = 0; i < n; i++) {
        const b = i * 6;
        out.push({
          low: u32[b] + u32[b + 1] * 4294967296,
          median: u32[b + 2] + u32[b + 3] * 4294967296,
          high: u32[b + 4] + u32[b + 5] * 4294967296,
        });
      }
    } finally {
      bytes.fill(0, baseOff, pos);
      tile.length = 0;
      tileMaxBytes = 0;
      allStrings = true;
    }
  };
  for (const item of texts) {
    let maxBytes;
    let isStr;
    if (typeof item === "string") {
      maxBytes = item.length * 3;
      isStr = true;
    } else if (item instanceof Uint8Array) {
      maxBytes = item.byteLength;
      isStr = false;
    } else {
      flush();
      throw new TypeError("Expected a string or Uint8Array");
    }
    if (maxBytes > MAX_PAYLOAD) {
      flush();
      out.push(tokensRange(item, mode));
      continue;
    }
    if (tile.length === TILE || (tile.length > 0 && tileMaxBytes + maxBytes > MAX_PAYLOAD)) {
      flush();
    }
    tile.push(item);
    tileMaxBytes += maxBytes;
    if (!isStr) allStrings = false;
  }
  flush();
  return out;
}

function mediaProfileName(id) {
  const ptr = wasm.tocolo_light_media_profile_name(id);
  if (!ptr) return null;
  const data = new Uint8Array(wasm.memory.buffer, ptr, 24);
  return decoder.decode(data.subarray(0, data.indexOf(0)));
}

function readMediaCounts(code) {
  if (code === -7) throw new RangeError("Media token count overflow");
  if (code !== 0) throw new RangeError("Unsupported or invalid media request");
  const mView = new DataView(wasm.memory.buffer, scratch + 16, 32);
  const image = mView.getUint32(0, true) + mView.getUint32(4, true) * 4294967296;
  const audio = mView.getUint32(8, true) + mView.getUint32(12, true) * 4294967296;
  const video = mView.getUint32(16, true) + mView.getUint32(20, true) * 4294967296;
  const clippedAudio = mView.getUint8(24) !== 0;
  return {
    image,
    audio,
    video,
    total: image + audio + video,
    clippedAudio,
    method: "tocolo-light-media-v1",
  };
}

class MediaEstimator {
  #id;
  #profile;
  constructor(model) {
    if (typeof model !== "string") throw new TypeError("Expected a model name");
    init();
    if (typeof wasm.tocolo_light_media_resolve !== "function") {
      throw new Error("WebAssembly module was built without media support");
    }
    const length = write(model);
    this.#id = wasm.tocolo_light_media_resolve(scratch + 16, length);
    bytes.fill(0, 0, length);
    if (this.#id < 0) throw new RangeError("Unsupported media model");
    this.#profile = mediaProfileName(this.#id);
  }
  get profile() { return this.#profile; }
  image(width, height, detail = "auto") {
    const d = details.indexOf(detail);
    if (d < 0) throw new RangeError("Expected auto, low, medium, high or original");
    if (!Number.isInteger(width) || !Number.isInteger(height) || width < 0 || height < 0 || width > 0xffffffff || height > 0xffffffff) {
      throw new RangeError("width and height must be u32 integers");
    }
    reserve(32);
    try {
      return readMediaCounts(wasm.tocolo_light_media_image(this.#id, width, height, d, scratch + 16));
    } finally {
      bytes.fill(0, 0, 32);
    }
  }
  audio(frames, rate) {
    if (!Number.isInteger(frames) || !Number.isInteger(rate) || frames < 0 || rate < 0 || rate > 0xffffffff) {
      throw new RangeError("frames and rate must be non-negative integers");
    }
    reserve(32);
    try {
      return readMediaCounts(wasm.tocolo_light_media_audio(this.#id, BigInt(frames), rate, scratch + 16));
    } finally {
      bytes.fill(0, 0, 32);
    }
  }
  video(width, height, millis, detail = "auto", soundtrack = false) {
    const d = details.indexOf(detail);
    if (d < 0) throw new RangeError("Expected auto, low, medium, high or original");
    if (!Number.isInteger(width) || !Number.isInteger(height) || !Number.isInteger(millis) || width < 0 || height < 0 || millis < 0 || width > 0xffffffff || height > 0xffffffff) {
      throw new RangeError("width, height, and millis must be non-negative integers");
    }
    reserve(32);
    try {
      return readMediaCounts(
        wasm.tocolo_light_media_video(this.#id, width, height, d, BigInt(millis), soundtrack ? 1 : 0, scratch + 16)
      );
    } finally {
      bytes.fill(0, 0, 32);
    }
  }
}
