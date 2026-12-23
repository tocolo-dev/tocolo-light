// Shared, synchronous estimator. Each distribution supplies moduleBytes().
const encoder = new TextEncoder();
// A leading U+FEFF belongs to the caller, including at an interior chunk boundary.
const decoder = new TextDecoder("utf-8", {ignoreBOM: true});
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
  scratch = (wasm.__heap_base.value + 7) & ~7;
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
  if (allStrings && n >= 4 && tileMaxBytes <= 98304) {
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
      const written = wasmBuf
        ? wasmBuf.utf8Write(joined, dataOff)
        : encoder.encodeInto(joined, bytes.subarray(dataOff)).written;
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

function isAsciiWs(c) {
  return c === 32 || (c >= 9 && c <= 13);
}

// A snapped word or line boundary may be far behind the raw cut. Only
// extend a window when the unsnapped search actually reached the edge.
// Looking for another delimiter can copy the entire suffix on every
// chunk of e.g. a Chinese document without ASCII spaces.
function needsWindowGrow(id, cut, written, bCode, maxTokens) {
  if (cut + 20 >= written) return true;
  if (bCode === 0 || cut === 0) return false;
  const last = bytes[cut - 1];
  if (last < 0x80 && !isAsciiWs(last)) return false;
  // In ordinary prose the very next separator already brackets the cut.
  // Limit this shortcut to a cache line. For ambiguous cases, ask the
  // same scorer for its character cut before copying any more input.
  if (bCode === 1) {
    const end = Math.min(cut + 64, written - 20);
    for (let i = cut; i < end; i++) {
      if (isAsciiWs(bytes[i])) return false;
    }
  }
  const code = wasm.tocolo_light_v3_prefix_within_tokens_valid_utf8(
    id, scratch + 16, written, BigInt(maxTokens), scratch);
  if (code) throw new TypeError("Expected valid UTF-8");
  return view.getUint32(0, true) + 20 >= written;
}

// Read the actual typed-array extent, even for a Buffer or Uint8Array subclass
// that shadows byteLength. Only pass bytes copied from the input to Wasm.
const byteLengthOf = Object.getOwnPropertyDescriptor(
  Object.getPrototypeOf(Uint8Array.prototype), "byteLength"
).get;

function write(text, extra = 0) {
  if (typeof text === "string") {
    reserve(text.length * 3 + extra);
    return encodeStringInto(text, 0);
  }
  if (!(text instanceof Uint8Array)) throw new TypeError("Expected a string or Uint8Array");
  const length = byteLengthOf.call(text);
  reserve(length + extra);
  bytes.set(text);
  return length;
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

const chatOverheadCache = new Map();
const toolOverheadCache = new Map();
const roleTokenCache = new Map();

// Iterators may refill and yield the same byte buffer on every step. Deferred
// work must own those bytes. A Buffer.slice() would still alias Node's pool.
function savedText(value) {
  return value instanceof Uint8Array ? new Uint8Array(value) : value;
}

function isTextPart(kind) {
  return kind === undefined || kind === null || kind === "text" || kind === "input_text" || kind === "output_text";
}

function savedPart(part) {
  if (!part || typeof part !== "object" || Array.isArray(part)) return part;
  const type = part.type;
  return isTextPart(type) ? {type, text: savedText(part.text)} : {type};
}

// fitMessages walks backwards. Only iterable inputs need materializing. Keep
// validation of individual messages lazy, including dropped earlier turns.
function savedMessage(msg) {
  if (!msg || typeof msg !== "object" || Array.isArray(msg)) return msg;
  const { role, content, name } = msg;
  return {
    role: savedText(role),
    name: savedText(name),
    content: Array.isArray(content) ? content.map(savedPart) : savedText(content),
  };
}

function pushContentParts(content, parts, needBytes) {
  if (content === undefined || content === null) return 0;
  if (typeof content === "string" || content instanceof Uint8Array) {
    parts.push(savedText(content));
    return needBytes ? utf8ByteLength(content) : 0;
  }
  if (Array.isArray(content)) {
    let addedBytes = 0;
    for (let i = 0; i < content.length; i++) {
      const part = content[i];
      if (!part || typeof part !== "object" || Array.isArray(part)) {
        throw new TypeError("Expected content block object");
      }
      if (!isTextPart(part.type)) continue;
      const txt = part.text;
      if (txt === undefined || txt === null) continue;
      if (typeof txt !== "string" && !(txt instanceof Uint8Array)) {
        throw new TypeError("Expected string or Uint8Array text in content block");
      }
      parts.push(savedText(txt));
      if (needBytes) addedBytes += utf8ByteLength(txt);
    }
    return addedBytes;
  }
  throw new TypeError("Expected string, Uint8Array, content array, or null for message content");
}

function utf8ByteLength(v) {
  if (v instanceof Uint8Array) return byteLengthOf.call(v);
  if (typeof v !== "string") throw new TypeError("Expected a string or Uint8Array");
  if (wasmBuf) return Buffer.byteLength(v, "utf8");
  return encoder.encode(v).byteLength;
}

class Estimator {
  #id;
  #mode;
  #family;
  constructor(model = "universal", mode = "selective", options) {
    if (typeof model !== "string") throw new TypeError("Expected a model or family name");
    this.#mode = modes.indexOf(mode);
    if (this.#mode < 0) throw new RangeError("Expected selective, balanced, fast, full or tiny");
    if (options !== undefined && options !== null && (typeof options !== "object" || Array.isArray(options))) {
      throw new TypeError("Expected an options object");
    }
    const strict = options?.strict;
    if (strict !== undefined && typeof strict !== "boolean") throw new TypeError("Expected a boolean strict option");
    init();
    if (typeof wasm.tocolo_light_v3_estimate !== "function") {
      throw new Error("WebAssembly module was built without v3 support");
    }
    const resolver = strict !== false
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
      const wipeCap = dataOff + tileMaxBytes + n;
      reserve(wipeCap);
      let wipeEnd = wipeCap;
      try {
        const pos = packTileInto(tile, n, ptrsIdx, lensIdx, dataOff, tileMaxBytes, allStrings);
        wipeEnd = pos;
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
        bytes.fill(0, baseOff, Math.min(bytes.length, wipeEnd));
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
        maxBytes = byteLengthOf.call(item);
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
      tile.push(isStr ? item : new Uint8Array(item));
      tileMaxBytes += maxBytes;
      if (!isStr) allStrings = false;
    }
    flush();
    return out;
  }
  fits(text, maxTokens) {
    if (!Number.isSafeInteger(maxTokens) || maxTokens < 0)
      throw new RangeError("Expected a non-negative safe integer maxTokens");
    if (typeof text === "string") {
      if (!isWellFormedString(text)) throw new TypeError("Unpaired UTF-16 surrogate");
      if (text.length * 3 <= maxTokens) return true;
    }
    return this.#count(text, false) <= maxTokens;
  }
  prefixWithinTokens(text, maxTokens, boundary = "char") {
    if (!Number.isSafeInteger(maxTokens) || maxTokens < 0)
      throw new RangeError("Expected a non-negative safe integer maxTokens");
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
    if (!Number.isSafeInteger(maxTokens) || maxTokens < 0)
      throw new RangeError("Expected a non-negative safe integer maxTokens");
    const bCode = boundaries.indexOf(boundary);
    if (bCode < 0) throw new RangeError("Expected char, word, line or paragraph");
    if (text instanceof Uint8Array) {
      const cut = this.prefixWithinTokens(text, maxTokens, boundary);
      return text.subarray(0, cut);
    }
    if (typeof text !== "string") throw new TypeError("Expected a string or Uint8Array");
    if (!isWellFormedString(text)) throw new TypeError("Unpaired UTF-16 surrogate");
    if (maxTokens === 0 || text.length === 0) return "";
    if (text.length * 3 <= maxTokens) return text;
    const hasAt = typeof wasm.tocolo_light_v3_prefix_within_tokens_at_valid_utf8 === "function";
    let winCap = Math.min(text.length, Math.max(maxTokens * 8, 4096));
    for (;;) {
      let winEnd = Math.min(text.length, winCap);
      if (winEnd < text.length) {
        const hi = text.charCodeAt(winEnd - 1);
        if (hi >= 0xd800 && hi <= 0xdbff) winEnd--;
      }
      const slice = winEnd === text.length ? text : text.slice(0, winEnd);
      reserve(slice.length * 3);
      const written = wasmBuf
        ? wasmBuf.utf8Write(slice, 0)
        : encoder.encodeInto(slice, bytes).written;
      let cut;
      try {
        const code = hasAt
          ? wasm.tocolo_light_v3_prefix_within_tokens_at_valid_utf8(
              this.#id, scratch + 16, written, BigInt(maxTokens), bCode, scratch)
          : wasm.tocolo_light_v3_prefix_within_tokens_valid_utf8(
              this.#id, scratch + 16, written, BigInt(maxTokens), scratch);
        if (code) throw new TypeError("Expected valid UTF-8");
        cut = view.getUint32(0, true);
        if (winEnd === text.length || !needsWindowGrow(this.#id, cut, written, bCode, maxTokens)) {
          if (cut === 0) return "";
          if (cut >= written && winEnd === text.length) return text;
          if (written === slice.length) return text.slice(0, cut);
          return wasmBuf
            ? wasmBuf.toString("utf8", 0, cut)
            : decoder.decode(bytes.subarray(0, cut));
        }
      } finally {
        bytes.fill(0, 0, written);
      }
      winCap = Math.min(text.length, winCap * 4);
    }
  }
  *chunks(text, maxTokens, options) {
    if (typeof text !== "string") throw new TypeError("Expected a string");
    if (!Number.isSafeInteger(maxTokens) || maxTokens < 0)
      throw new RangeError("Expected a non-negative safe integer maxTokens");
    if (options !== undefined && options !== null && (typeof options !== "object" || Array.isArray(options))) {
      throw new TypeError("Expected an options object");
    }
    const overlapTokens = options?.overlapTokens ?? 0;
    const boundary = options?.boundary ?? "char";
    if (!Number.isSafeInteger(overlapTokens) || overlapTokens < 0)
      throw new RangeError("Expected a non-negative safe integer overlapTokens");
    const bCode = boundaries.indexOf(boundary);
    if (bCode < 0)
      throw new RangeError("Expected char, word, line or paragraph");
    if (!isWellFormedString(text)) throw new TypeError("Unpaired UTF-16 surrogate");
    if (maxTokens === 0 || text.length === 0) return;
    const encoded = wasmBuf ? Buffer.from(text, "utf8") : encoder.encode(text);
    const totalBytes = encoded.byteLength;
    const isAscii = totalBytes === text.length;
    const effOverlap = Math.min(overlapTokens, Math.max(0, maxTokens - 1));
    const hasAt = typeof wasm.tocolo_light_v3_prefix_within_tokens_at_valid_utf8 === "function";
    const hasOverlap = typeof wasm.tocolo_light_v3_overlap_start_valid_utf8 === "function";
    let pos = 0;
    while (pos < totalBytes) {
      let winCap = Math.max(maxTokens * 8, 256);
      let chunkStr = "";
      let nextPos = totalBytes;
      for (;;) {
        let winLen = Math.min(totalBytes - pos, winCap);
        if (pos + winLen < totalBytes) {
          while (winLen > 0 && (encoded[pos + winLen] & 0xc0) === 0x80) winLen--;
          if (winLen === 0) {
            const lead = encoded[pos];
            winLen = lead < 0x80 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
          }
        }
        reserve(winLen);
        bytes.set(encoded.subarray(pos, pos + winLen), 0);
        let retry = false;
        try {
          const code = hasAt
            ? wasm.tocolo_light_v3_prefix_within_tokens_at_valid_utf8(
                this.#id, scratch + 16, winLen, BigInt(maxTokens), bCode, scratch)
            : wasm.tocolo_light_v3_prefix_within_tokens_valid_utf8(
                this.#id, scratch + 16, winLen, BigInt(maxTokens), scratch);
          if (code) throw new TypeError("Expected valid UTF-8");
          let cut = view.getUint32(0, true);
          if (pos + winLen < totalBytes && needsWindowGrow(this.#id, cut, winLen, bCode, maxTokens)) {
            retry = true;
          } else {
            if (cut === 0) {
              const lead = bytes[0];
              cut = lead < 0x80 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
            }
            chunkStr = isAscii
              ? text.slice(pos, pos + cut)
              : (wasmBuf ? wasmBuf.toString("utf8", 0, cut) : decoder.decode(bytes.subarray(0, cut)));
            if (pos + cut >= totalBytes) {
              nextPos = totalBytes;
            } else if (effOverlap === 0) {
              nextPos = pos + cut;
            } else if (hasOverlap) {
              const oCode = wasm.tocolo_light_v3_overlap_start_valid_utf8(
                this.#id, scratch + 16, cut, BigInt(effOverlap), bCode, scratch);
              if (oCode) throw new TypeError("Expected valid UTF-8");
              const lead0 = bytes[0];
              const minStep = lead0 < 0x80 ? 1 : lead0 < 0xe0 ? 2 : lead0 < 0xf0 ? 3 : 4;
              const rawStep = view.getUint32(0, true);
              nextPos = pos + Math.min(cut, Math.max(minStep, rawStep));
            } else {
              const lead0 = bytes[0];
              const minStep = lead0 < 0x80 ? 1 : lead0 < 0xe0 ? 2 : lead0 < 0xf0 ? 3 : 4;
              const floorB = (p) => {
                while (p > 0 && (bytes[p] & 0xc0) === 0x80) p--;
                return p;
              };
              const ceilB = (p) => {
                while (p < cut && (bytes[p] & 0xc0) === 0x80) p++;
                return p;
              };
              let lo = minStep;
              let hi = Math.max(minStep, ceilB(Math.max(0, cut - effOverlap)));
              let step = Math.max(32, effOverlap * 3);
              while (hi > lo) {
                const cand = Math.max(lo, floorB(Math.max(0, hi - step)));
                if (cand >= hi) break;
                wasm.tocolo_light_v3_estimate_valid_utf8(
                  this.#id, 2, scratch + 16 + cand, cut - cand, scratch);
                if (view.getUint32(0, true) <= effOverlap) {
                  hi = cand;
                  if (hi === lo) break;
                  step *= 2;
                } else {
                  lo = ceilB(cand + 1);
                  break;
                }
              }
              while (lo < hi) {
                const rawMid = (lo + hi) >>> 1;
                let mid = floorB(rawMid);
                if (mid < lo) mid = ceilB(rawMid);
                if (mid >= hi) break;
                wasm.tocolo_light_v3_estimate_valid_utf8(
                  this.#id, 2, scratch + 16 + mid, cut - mid, scratch);
                if (view.getUint32(0, true) <= effOverlap) {
                  hi = mid;
                } else {
                  lo = ceilB(mid + 1);
                }
              }
              let nextStart = hi;
              if (nextStart < cut && boundary !== "char") {
                let prevIsWs;
                if (bytes[nextStart - 1] < 0x80) {
                  prevIsWs = isAsciiWs(bytes[nextStart - 1]);
                } else {
                  const ps = floorB(nextStart - 1);
                  prevIsWs = /\s/.test(decoder.decode(bytes.subarray(ps, nextStart)));
                }
                if (!prevIsWs) {
                  let ws = nextStart;
                  let fellBack = false;
                  while (ws < cut) {
                    const c = bytes[ws];
                    if (c >= 0x80) { fellBack = true; break; }
                    if (isAsciiWs(c)) break;
                    ws++;
                  }
                  if (!fellBack) {
                    while (ws < cut) {
                      const c = bytes[ws];
                      if (c >= 0x80) { fellBack = true; break; }
                      if (!isAsciiWs(c)) break;
                      ws++;
                    }
                    if (!fellBack && ws < cut) nextStart = ws;
                  }
                  if (fellBack) {
                    const tailStr = decoder.decode(bytes.subarray(nextStart, cut));
                    const m = tailStr.match(/^\S*\s+/);
                    if (m && m[0].length < tailStr.length) {
                      nextStart += encoder.encode(m[0]).byteLength;
                    }
                  }
                }
              }
              nextPos = pos + Math.max(minStep, nextStart);
            }
          }
        } finally {
          bytes.fill(0, 0, winLen);
        }
        if (!retry) break;
        winCap *= 4;
      }
      pos = nextPos;
      yield chunkStr;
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
    let cached = chatOverheadCache.get(this.#id);
    if (cached) return { ...cached };
    if (typeof wasm.tocolo_light_v3_chat_overhead !== "function") {
      throw new Error("WebAssembly module was built without chat support");
    }
    reserve(32);
    const code = wasm.tocolo_light_v3_chat_overhead(this.#id, scratch);
    if (code) throw new Error("Invalid estimator profile");
    cached = {
      perMessage: view.getUint32(0, true),
      perName: view.getUint32(4, true),
      replyPrimer: view.getUint32(8, true),
    };
    chatOverheadCache.set(this.#id, cached);
    return { ...cached };
  }
  #roleCost(role) {
    if (typeof role === "string" && role.length <= 16) {
      const key = (this.#id << 4) | this.#mode;
      let map = roleTokenCache.get(key);
      if (!map) {
        map = new Map();
        roleTokenCache.set(key, map);
      }
      let rt = map.get(role);
      if (rt === undefined) {
        rt = this.#count(role, false);
        if (map.size < 32) map.set(role, rt);
      }
      return rt;
    }
    return this.#count(role, false);
  }
  #sumBatch(parts) {
    const len = parts.length;
    if (len === 0) return 0;
    const batchValid = wasm.tocolo_light_v3_tokens_batch_valid_utf8;
    const batchChecked = wasm.tocolo_light_v3_tokens_batch;
    if (typeof batchValid !== "function" || typeof batchChecked !== "function") {
      let sum = 0;
      for (let i = 0; i < len; i++) sum += this.#count(parts[i], false);
      return sum;
    }
    const TILE = 256;
    const MAX_PAYLOAD = 1 << 20;
    const tile = [];
    let tileMaxBytes = 0;
    let allStrings = true;
    let sum = 0;
    const flush = () => {
      const n = tile.length;
      if (n === 0) return;
      const baseOff = (8 - ((scratch + 16) & 7)) & 7;
      const baseAddr = scratch + 16 + baseOff;
      const ptrsIdx = n * 2;
      const lensIdx = n * 3;
      const dataOff = baseOff + n * 16;
      const wipeCap = dataOff + tileMaxBytes + n;
      reserve(wipeCap);
      let wipeEnd = wipeCap;
      try {
        const pos = packTileInto(tile, n, ptrsIdx, lensIdx, dataOff, tileMaxBytes, allStrings);
        wipeEnd = pos;
        const fn = allStrings ? batchValid : batchChecked;
        const code = fn(this.#id, this.#mode, baseAddr + n * 8, baseAddr + n * 12, n, baseAddr);
        if (code) throw new TypeError("Expected valid UTF-8");
        for (let i = 0; i < n; i++) sum += u32[i * 2] + u32[i * 2 + 1] * 4294967296;
      } finally {
        bytes.fill(0, baseOff, Math.min(bytes.length, wipeEnd));
        tile.length = 0;
        tileMaxBytes = 0;
        allStrings = true;
      }
    };
    for (let i = 0; i < len; i++) {
      const item = parts[i];
      let maxBytes;
      let isStr;
      if (typeof item === "string") {
        maxBytes = item.length * 3;
        isStr = true;
      } else if (item instanceof Uint8Array) {
        maxBytes = byteLengthOf.call(item);
        isStr = false;
      } else {
        flush();
        throw new TypeError("Expected a string or Uint8Array");
      }
      if (maxBytes > MAX_PAYLOAD) {
        flush();
        sum += this.#count(item, false);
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
    return sum;
  }
  #collectChat(messages, needBytes) {
    const oh = this.chatOverhead();
    const parts = [];
    let subtotal = 0;
    let framingTokens = 0;
    let totalBytes = 0;
    let messageCount = 0;
    for (const msg of messages) {
      if (!msg || typeof msg !== "object" || Array.isArray(msg)) throw new TypeError("Expected message object");
      const role = msg.role ?? "";
      const content = msg.content;
      const name = msg.name;
      messageCount++;
      framingTokens += oh.perMessage;
      if (typeof role === "string") {
        subtotal += this.#roleCost(role);
      } else {
        parts.push(savedText(role));
      }
      const contentBytes = pushContentParts(content, parts, needBytes);
      if (needBytes) {
        totalBytes += utf8ByteLength(role) + contentBytes;
      }
      if (name !== undefined && name !== null) {
        framingTokens += oh.perName;
        parts.push(savedText(name));
        if (needBytes) totalBytes += utf8ByteLength(name);
      }
      if (parts.length >= 256 || typeof content !== "string" || typeof role !== "string" ||
          name instanceof Uint8Array) {
        subtotal += this.#sumBatch(parts);
        parts.length = 0;
      }
    }
    if (messageCount > 0) framingTokens += oh.replyPrimer;
    const textTokens = subtotal + this.#sumBatch(parts);
    return { tokens: textTokens + framingTokens, messageCount, framingTokens, totalBytes };
  }
  chatEstimate(messages) {
    const r = this.#collectChat(messages, true);
    return {
      tokens: r.tokens,
      messageCount: r.messageCount,
      framingTokens: r.framingTokens,
      totalBytes: r.totalBytes,
      family: this.#family,
      mode: modes[this.#mode],
      quality: "estimate",
      method: "tocolo-light-chat-v1",
    };
  }
  chatTokens(messages) {
    return this.#collectChat(messages, false).tokens;
  }
  toolOverhead() {
    let cached = toolOverheadCache.get(this.#id);
    if (cached) return { ...cached };
    if (typeof wasm.tocolo_light_v3_tool_overhead !== "function") {
      return { base: 12, perTool: 8 };
    }
    reserve(32);
    const code = wasm.tocolo_light_v3_tool_overhead(this.#id, scratch);
    if (code) throw new Error("Invalid estimator profile");
    cached = { base: view.getUint32(0, true), perTool: view.getUint32(4, true) };
    toolOverheadCache.set(this.#id, cached);
    return { ...cached };
  }
  toolsTokens(tools) {
    const oh = this.toolOverhead();
    const parts = [];
    let count = 0;
    for (const item of tools) {
      if (!item || typeof item !== "object" || Array.isArray(item)) throw new TypeError("Expected tool object");
      const fn = item.function;
      const src = fn && typeof fn === "object" && !Array.isArray(fn) ? fn : item;
      const name = src.name ?? "";
      const desc = src.description ?? "";
      if (typeof name !== "string" || typeof desc !== "string") {
        throw new TypeError("Expected string tool name and description");
      }
      const rawParams = src.parameters ?? src.input_schema ?? "";
      const params = typeof rawParams === "string" ? rawParams : (JSON.stringify(rawParams) ?? "");
      count++;
      parts.push(name, desc, params);
    }
    if (count === 0) return 0;
    const counts = this.tokensBatch(parts);
    let total = oh.base + count * oh.perTool;
    for (let i = 0; i < counts.length; i++) total += counts[i];
    return total;
  }
  fitMessages(messages, maxTokens, keepLeading = 1) {
    if (!Number.isSafeInteger(maxTokens) || maxTokens < 0)
      throw new RangeError("Expected a non-negative safe integer maxTokens");
    if (!Number.isSafeInteger(keepLeading) || keepLeading < 0)
      throw new RangeError("Expected a non-negative safe integer keepLeading");
    let list = messages;
    if (!Array.isArray(list)) {
      list = [];
      // Array.from also accepts plain objects and can silently turn a bad
      // request into an empty history. Require an iterable like chatTokens.
      for (const message of messages) list.push(savedMessage(message));
    }
    const n = list.length;
    if (n === 0) {
      return { keptLeading: 0, dropStart: 0, dropEnd: 0, droppedCount: 0, keptCount: 0, totalTokens: 0 };
    }
    const oh = this.chatOverhead();
    const costOf = (m) => {
      if (!m || typeof m !== "object" || Array.isArray(m)) throw new TypeError("Expected message object");
      const role = m.role ?? "";
      const content = m.content;
      const name = m.name;
      let c = oh.perMessage + this.#roleCost(role);
      if (typeof content === "string" || content instanceof Uint8Array) {
        c += this.#count(content, false);
      } else if (content !== undefined && content !== null) {
        const tmp = [];
        pushContentParts(content, tmp, false);
        c += this.#sumBatch(tmp);
      }
      if (name !== undefined && name !== null) c += oh.perName + this.#count(name, false);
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
      let chunk = 32;
      let hi = n;
      let stopped = false;
      while (hi > pinned && !stopped) {
        const lo = Math.max(pinned, hi - chunk);
        const parts = [];
        const baseCosts = [];
        const partCounts = [];
        let slowIndex = -1, slowMessage;
        for (let i = hi - 1; i >= lo; i--) {
          const m = list[i];
          const p0 = parts.length;
          if (!m || typeof m !== "object" || Array.isArray(m)) {
            slowIndex = i;
            slowMessage = m;
            break;
          }
          const role = m.role ?? "";
          const content = m.content;
          const name = m.name;
          if (typeof role !== "string" || !isWellFormedString(role) ||
              (content != null && (typeof content !== "string" || !isWellFormedString(content))) ||
              (name != null && (typeof name !== "string" || !isWellFormedString(name)))) {
            // Do not re-read the array or its getters when switching from
            // batched strings to bytes or multipart messages.
            slowIndex = i;
            slowMessage = {role, content, name};
            break;
          }
          let base = oh.perMessage + this.#roleCost(role);
          if (content != null) parts.push(content);
          if (name != null) {
            base += oh.perName;
            parts.push(name);
          }
          partCounts.push(parts.length - p0);
          baseCosts.push(base);
        }
        const counts = parts.length > 0 ? this.tokensBatch(parts) : [];
        let pi = 0;
        for (let k = 0; k < baseCosts.length; k++) {
          let c = baseCosts[k];
          const pc = partCounts[k];
          for (let j = 0; j < pc; j++) c += counts[pi++];
          const nxt = total === 0 ? oh.replyPrimer + c : total + c;
          if (nxt > maxTokens) {
            stopped = true;
            break;
          }
          total = nxt;
          dropEnd = hi - 1 - k;
        }
        if (!stopped && slowIndex >= 0) {
          for (let idx = slowIndex; idx >= lo; idx--) {
            const c = costOf(idx === slowIndex ? slowMessage : list[idx]);
            const nxt = total === 0 ? oh.replyPrimer + c : total + c;
            if (nxt > maxTokens) {
              stopped = true;
              break;
            }
            total = nxt;
            dropEnd = idx;
          }
        }
        hi = lo;
        if (chunk < 64) chunk <<= 1;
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
  const hi = view.getUint32(4, true);
  if (hi >= 0x200000) throw new RangeError("Token count exceeds JS safe integer range");
  return view.getUint32(0, true) + hi * 4294967296;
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
    if (!Number.isSafeInteger(knownTokens) || knownTokens < 0) {
      throw new RangeError("Expected a non-negative safe integer knownTokens");
    }
    const totalBytes = write(prefix, 64);
    const stateOff = (totalBytes + 7) & ~7;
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
    const totalBytes = write(chunk, 64);
    const stateOff = (totalBytes + 7) & ~7;
    bytes.set(this.#state, stateOff);
    const fn = typeof chunk === "string"
      ? wasm.tocolo_light_v3_stream_push_valid_utf8
      : wasm.tocolo_light_v3_stream_push;
    try {
      const code = fn(scratch + 16 + stateOff, scratch + 16, totalBytes, scratch);
      if (code === -2) throw new TypeError("Expected valid UTF-8");
      if (code) throw new RangeError("Stream overflow or invalid state");
      const count = readU64();
      this.#state.set(bytes.subarray(stateOff, stateOff + 40));
      return count;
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
    const totalBytes = byteLengthOf.call(chunk);
    if (totalBytes === 0) return this.tokens();
    if (this.#pending.byteLength === 0) {
      reserve(totalBytes + 55);
      const stateOff = (totalBytes + 7) & ~7;
      bytes.set(chunk, 0);
      bytes.set(this.#state, stateOff);
      let code;
      try {
        code = wasm.tocolo_light_v3_stream_push(
          scratch + 16 + stateOff, scratch + 16, totalBytes, scratch);
        if (code === 0) {
          const count = readU64();
          this.#state.set(bytes.subarray(stateOff, stateOff + 40));
          return count;
        }
      } finally {
        bytes.fill(0, 0, stateOff + 40);
      }
      if (code !== -2) throw new RangeError("Stream overflow or invalid state");
    }
    let combined;
    if (this.#pending.byteLength > 0) {
      combined = new Uint8Array(this.#pending.byteLength + totalBytes);
      combined.set(this.#pending, 0);
      combined.set(chunk, this.#pending.byteLength);
    } else {
      combined = new Uint8Array(chunk);
    }
    const dec = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
    const decoded = dec.decode(combined, { stream: true });
    let nextPending = new Uint8Array(0);
    try {
      dec.decode();
    } catch {
      let start = combined.byteLength - 1;
      const floor = Math.max(0, combined.byteLength - 3);
      while (start > floor && (combined[start] & 0xc0) === 0x80) start--;
      // Keep at most three bytes, copied from the exact view the decoder saw.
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
    const totalBytes = write(text, 80);
    const stateOff = (totalBytes + 7) & ~7;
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
      if (code) throw new RangeError("Fragment overflow or invalid state");
      state = new Uint8Array(bytes.subarray(0, 64));
    } finally {
      bytes.fill(0, 0, 128);
    }
    return new Fragment(INTERNAL, state, this.#id, this.#family);
  }
  splice(insert, suffix) {
    if (!(suffix instanceof Fragment)) throw new TypeError("Expected a Fragment");
    if (this.#id !== suffix.#id) throw new RangeError("Cannot join Fragments from different families");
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
  if (model === "universal" && mode === "selective" && options == null) {
    return getDefault().estimate(text);
  }
  return new Estimator(model, mode, options).estimate(text);
}

function tokens(text, model = "universal", mode = "selective", options) {
  if (model === "universal" && mode === "selective" && options == null) {
    return getDefault().tokens(text);
  }
  return new Estimator(model, mode, options).tokens(text);
}

function tokensBatch(texts, model = "universal", mode = "selective", options) {
  if (model === "universal" && mode === "selective" && options == null) {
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
  const totalBytes = write(text, 48);
  const baseOff = (8 - ((scratch + 16) & 7)) & 7;
  const outOff = ((totalBytes + 7) & ~7) + baseOff;
  const fn = typeof text === "string"
    ? wasm.tocolo_light_v3_tokens_range_valid_utf8
    : wasm.tocolo_light_v3_tokens_range;
  try {
    const code = fn(m, scratch + 16, totalBytes, scratch + 16 + outOff);
    if (code === -2) throw new TypeError("Expected valid UTF-8");
    if (code) throw new RangeError("Invalid Tocolo Light arguments");
    const i = (outOff - baseOff) >>> 2;
    return {
      low: u32[i] + u32[i + 1] * 4294967296,
      median: u32[i + 2] + u32[i + 3] * 4294967296,
      high: u32[i + 4] + u32[i + 5] * 4294967296,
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
    const wipeCap = dataOff + tileMaxBytes + n;
    reserve(wipeCap);
    let wipeEnd = wipeCap;
    try {
      const pos = packTileInto(tile, n, ptrsIdx, lensIdx, dataOff, tileMaxBytes, allStrings);
      wipeEnd = pos;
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
      bytes.fill(0, baseOff, Math.min(bytes.length, wipeEnd));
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
      maxBytes = byteLengthOf.call(item);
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
    tile.push(isStr ? item : new Uint8Array(item));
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

function readMediaCounts(code, baseOff) {
  if (code === -7) throw new RangeError("Media token count overflow");
  if (code !== 0) throw new RangeError("Unsupported or invalid media request");
  const image = u32[0] + u32[1] * 4294967296;
  const audio = u32[2] + u32[3] * 4294967296;
  const video = u32[4] + u32[5] * 4294967296;
  const total = image + audio + video;
  if (
    u32[1] >= 0x200000 || u32[3] >= 0x200000 || u32[5] >= 0x200000 ||
    !Number.isSafeInteger(total)
  ) {
    throw new RangeError("Media token count overflow");
  }
  const clippedAudio = bytes[baseOff + 24] !== 0;
  return {
    image,
    audio,
    video,
    total,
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
    const baseOff = (8 - ((scratch + 16) & 7)) & 7;
    reserve(baseOff + 32);
    try {
      return readMediaCounts(wasm.tocolo_light_media_image(this.#id, width, height, d, scratch + 16 + baseOff), baseOff);
    } finally {
      bytes.fill(0, baseOff, baseOff + 32);
    }
  }
  audio(frames, rate) {
    if (!Number.isSafeInteger(frames) || !Number.isSafeInteger(rate) || frames < 0 || rate < 0 || rate > 0xffffffff) {
      throw new RangeError("frames and rate must be non-negative safe integers");
    }
    const baseOff = (8 - ((scratch + 16) & 7)) & 7;
    reserve(baseOff + 32);
    try {
      return readMediaCounts(wasm.tocolo_light_media_audio(this.#id, BigInt(frames), rate, scratch + 16 + baseOff), baseOff);
    } finally {
      bytes.fill(0, baseOff, baseOff + 32);
    }
  }
  video(width, height, millis, detail = "auto", soundtrack = false) {
    if (typeof soundtrack !== "boolean") throw new TypeError("Expected a boolean soundtrack flag");
    const d = details.indexOf(detail);
    if (d < 0) throw new RangeError("Expected auto, low, medium, high or original");
    if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || !Number.isSafeInteger(millis) || width < 0 || height < 0 || millis < 0 || width > 0xffffffff || height > 0xffffffff) {
      throw new RangeError("width, height, and millis must be non-negative safe integers");
    }
    const baseOff = (8 - ((scratch + 16) & 7)) & 7;
    reserve(baseOff + 32);
    try {
      return readMediaCounts(
        wasm.tocolo_light_media_video(this.#id, width, height, d, BigInt(millis), soundtrack ? 1 : 0, scratch + 16 + baseOff),
        baseOff
      );
    } finally {
      bytes.fill(0, baseOff, baseOff + 32);
    }
  }
}
