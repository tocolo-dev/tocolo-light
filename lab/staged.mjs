// Internal JS experiment for very long strings. The budget is in UTF-16
// code units, since the UTF-8 byte length is unavailable without a scan.
// Only checked() accepts an arbitrary string. The alternate timing path
// requires an already validated immutable string.
const encoder = new TextEncoder()
const FULL = 2
const LIMIT = 8192

function validate(s) {
  if (typeof s !== "string") throw new TypeError("Expected a string")
  const ok = typeof s.isWellFormed === "function" ?
    s.isWellFormed() : !/[\uD800-\uDFFF]/u.test(s)
  if (!ok) throw new TypeError("Unpaired UTF-16 surrogate")
}

// Match the deterministic phases in the Rust core. Each window remains
// in its own range. Never split a surrogate pair or expand into a neighbor.
function phase(i) {
  let x = Math.imul(i + 1, 0x9e3779b9)
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d)
  const y = Math.imul(x ^ (x >>> 15), 0x846ca68b)
  return (y >>> 16) / 65536
}

export function windowCounter(wasm, model, windows, width) {
  const budget = windows * width
  if (!Number.isSafeInteger(windows) || windows < 1 || windows > 64 ||
      !Number.isSafeInteger(width) || width < 4 || budget > LIMIT / 2) {
    throw new RangeError("Invalid window geometry")
  }
  if (wasm.tocolo_light_v1_abi_version() !== 1) throw new Error("Wasm ABI mismatch")
  const out = wasm.__heap_base.value
  const ptr = out + 16
  // A BMP scalar needs at most 3 bytes per code unit.
  const space = LIMIT * 3
  const end = ptr + space
  const grow = end - wasm.memory.buffer.byteLength
  if (grow > 0) wasm.memory.grow(Math.ceil(grow / 65536))
  const arena = new Uint8Array(wasm.memory.buffer, ptr, space)
  const view = new DataView(wasm.memory.buffer, out, 16)
  validate(model)
  const {read, written} = encoder.encodeInto(model, arena)
  const id = read === model.length ? wasm.tocolo_light_v1_resolve(ptr, written) : -1
  arena.fill(0, 0, written)
  if (id < 0) throw new RangeError("Unknown model")
  const phases = Float64Array.from({ length: windows }, (_, i) => (i + phase(i)) / windows)

  function encode(s, pos) {
    const dst = pos ? arena.subarray(pos) : arena
    const result = encoder.encodeInto(s, dst)
    if (result.read !== s.length) throw new RangeError("Truncated sample")
    return result.written
  }

  function evaluate(s, join, details) {
    const n = s.length
    let seen = 0
    let used = 0
    try {
      if (n <= LIMIT) {
        used = encode(s, 0)
        seen = n
      } else {
        const parts = join ? [] : null
        for (let i = 0; i < windows; ++i) {
          const start = i * width + Math.floor(phases[i] * (n - budget))
          const end = start + width
          const left = start + Number((s.charCodeAt(start) & 0xfc00) === 0xdc00)
          const right = end - Number((s.charCodeAt(end - 1) & 0xfc00) === 0xd800)
          const sub = s.slice(left, right)
          seen += sub.length
          if (join) parts.push(sub)
          else used += encode(sub, used)
        }
        if (join) used = encode(parts.join(""), 0)
      }
      // Full mode scores every transferred byte once. Its edge decisions
      // see the joins as real text. A staged estimate has different semantics
      // from an exact replay of the Rust sampler on the original bytes.
      const code = wasm.tocolo_light_v1_estimate_valid_utf8(id, FULL, ptr, used, out)
      if (code) throw new Error("Wasm count failed")
      const raw = view.getUint32(0, true)
      const tokens = n === seen ? raw : Math.max(1, Math.round(raw * n / seen))
      if (details) return { tokens, mode: "full", quality: "estimate",
        method: "staged-utf16", totalUnits: n, sampledUnits: seen,
        transferredBytes: used, sampled: seen < n }
      return tokens
    } finally {
      arena.fill(0, 0, used)
    }
  }

  return {
    checked(s) { validate(s); return evaluate(s, false, false) },
    joined(s) { validate(s); return evaluate(s, true, false) },
    details(s) { validate(s); return evaluate(s, false, true) },
    // The benchmark calls this only on strings checked at construction.
    prevalidated(s) { return evaluate(s, false, false) },
    zeroed() { return !arena.some(b => b !== 0) }
  }
}
