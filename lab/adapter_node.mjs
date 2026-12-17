// Private o200k Fast port and V2 Wasm timing controls. The port only accepts
// known-valid UTF-8. The existing byte adapter still validates every call.
import { readFileSync } from "node:fs"
import { createInterface } from "node:readline"
import { pathToFileURL } from "node:url"
import { dirname, join } from "node:path"

const [, , model, ...paths] = process.argv
const dir = dirname(process.argv[1])
// The Rust lab stages files separately from the tracked binding sources.
const root = join(dir, "../target/lab/boundary/adapters")
const { Estimator } = await import(pathToFileURL(join(root, "engine.mjs")))
const fast = new Estimator(model, "fast")
const balanced = new Estimator(model)
const inputs = paths.flatMap(file => JSON.parse(readFileSync(file, "utf8")))
const encoder = new TextEncoder()
const bytes = inputs.map(t => encoder.encode(t))
const scratch = new Uint8Array(bytes.reduce((mx,b) => Math.max(b.length, mx), 0))
const blob = Uint8Array.from(readFileSync(join(root, "o200k.bin")))
if (new Uint16Array(new Uint8Array([1,0]).buffer)[0] !== 1) throw Error("Little-endian host required")
const pair = new Int16Array(blob.buffer, 0, 65536)
const ctx = new Int8Array(blob.buffer, 131072, 131072)
const runs = new Int16Array(blob.buffer, 262144, 128)
const rates = blob.subarray(262400)
const phases = Uint32Array.from({ length: 32 }, (_, i) => {
  let x = Math.imul(i + 1, 0x9e3779b9)
  x = Math.imul(x ^ (x >>> 16), 0x7feb352d)
  return (i << 16) + (Math.imul(x ^ (x >>> 15), 0x846ca68b) >>> 16)
})

function left(n, i) {
  return i * 64 + 2 * Math.floor(Math.floor((n - 2048) / 2) * phases[i] / 2097152)
}

function special(b) {
  const n = b.length
  const a = b[0]
  const digit = a >= 48 && a <= 57 && b[n-1] >= 48 && b[n-1] <= 57
  if (a < 128 && !digit && (n < 2 || a !== b[n-1] || a !== b[1])) return 0
  const w = a < 128 ? 1 : a < 224 ? 2 : a < 240 ? 3 : 4
  if (n % w) return 0
  if (w > 1 && n > w) {
    for (let j = 0; j < w; ++j) {
      if (b[j] !== b[w+j] || b[j] !== b[n-w+j]) return 0
    }
  }
  function matches(start, end) {
    for (let j = start; j < end; ++j) {
      if (digit ? (b[j] < 48 || b[j] > 57) : b[j] !== b[j%w]) return false
    }
    return true
  }
  if (n <= 2048) {
    if (!matches(0, n)) return 0
  } else {
    if (w === 1 && (!matches(0, 3) || !matches(n-3, n))) return 0
    for (let i = 0; i < 32; i++) {
      const k = left(n, i)
      if (!matches(i === 0 ? k : k-2, k+64)) return 0
    }
  }
  if (w === 1) {
    const num = Math.trunc((runs[digit ? 48 : a] * 768 + 2048) / 4096)
    return Math.min(n, Math.max(1, Math.ceil(num * n / 768)))
  }
  let cp = a & (127 >> w)
  for (let j = 1; j < w; ++j) cp = (cp << 6) | (b[j] & 63)
  if (cp >= 65536 && (cp < 0x1f000 || cp >= 0x1fc00)) return 0
  const key = cp - 128 - (cp >= 0xe000 ? 2048 : 0) - (cp >= 0x1f000 ? 0xf000 : 0)
  return Math.min(n, Math.max(1, Math.ceil(rates[key] * (n / w) / 48)))
}

function adjustment(word) {
  return ctx[Math.imul(word, 0x9e3779b9) >>> 15] * 128
}

function windowSum(b, start, end) {
  let total = 0
  for (let j = start; j + 3 < end; j += 2) {
    const word = b[j] | (b[j+1]<<8) | (b[j+2]<<16) | (b[j+3]<<24)
    total += pair[word >>> 16] + adjustment(word)
  }
  return total
}

function fastBytes(b) {
  const n = b.length
  if (n === 0) return 0
  if (b[0] >= 128 || b[0] === b[n-1] || (b[0] >= 48 && b[0] <= 57)) {
    const value = special(b)
    if (value) return value
  }
  let x = (b[0] << 24) | 0xffffff
  let edge = pair[x >>> 16]
  if (n >= 2) {
    x = (x >>> 8) | (b[1] << 24)
    edge += pair[x >>> 16] + adjustment(x)
  }
  if (n >= 3) x = (b[n-1] << 24) | (b[n-2] << 16) | (b[n-3] << 8) | 255
  const y = (x >>> 8) | 0xff000000
  const z = (y >>> 8) | 0xff000000
  edge += pair[y >>> 16] + (n % 2 ? adjustment(y) + adjustment((z >>> 8) | 0xff000000) : adjustment(z))
  let sum = 0
  if (n <= 2048) sum = windowSum(b, 0, n)
  else {
    for (let i = 0; i < 32; ++i) {
      const k = left(n, i)
      sum += windowSum(b, i === 0 ? k : k-2, k+64)
    }
    sum = Math.trunc(sum * (Math.floor(n/2)-1) / 1023)
  }
  return Math.min(n, Math.max(1, Math.floor((edge+sum+2048)/4096)))
}

// A separate Wasm instance holds each immutable input once. This is an
// upper bound for applications that already own data in linear memory.
const mod = new WebAssembly.Module(readFileSync(join(root, "core.wasm")))
const wasm = new WebAssembly.Instance(mod).exports
const out = wasm.__heap_base.value
let top = out + 16
const offsets = bytes.map(b => {
  const offset = top
  top += b.length
  return { offset, length: b.length }
})
wasm.memory.grow(Math.max(0, Math.ceil((top - wasm.memory.buffer.byteLength) / 65536)))
const view = new DataView(wasm.memory.buffer, out, 16)
const arena = new Uint8Array(wasm.memory.buffer)
bytes.forEach((b, i) => arena.set(b, offsets[i].offset))
function resident({ offset, length }) {
  const status = wasm.tocolo_light_v1_estimate_valid_utf8(0, 1, offset, length, out)
  if (status) throw Error("Wasm status " + status)
  return view.getUint32(0, true)
}

function encode(s) {
  if (!s.isWellFormed()) throw Error("Invalid string")
  const {read, written} = encoder.encodeInto(s, scratch)
  if (read !== s.length) throw Error("Truncated UTF-8")
  return written
}
const methods = {
  bytes4: [bytes, b => Math.ceil(b.length / 4)],
  units4: [inputs, t => Math.ceil(t.length / 4)],
  fast: [inputs, s => fast.tokens(s)],
  balanced: [inputs, s => balanced.tokens(s)],
  fast_bytes: [bytes, b => fast.tokens(b)],
  resident_fast: [offsets, resident],
  encode_length: [inputs, s => Math.ceil(encode(s) / 4)],
  js_fast_bytes: [bytes, fastBytes],
  js_fast_text: [inputs, s => fastBytes(scratch.subarray(0, encode(s)))]
}
console.log(inputs.length)
for await (const line of createInterface({ input: process.stdin })) {
  const [key, number] = line.split(" ")
  const reps = Number(number)
  if (key === "verify") {
    for (let i = 0; i < inputs.length; i++) {
      const expected = fast.tokens(inputs[i])
      if (expected !== fastBytes(bytes[i]) || expected !== resident(offsets[i]) ||
          expected !== fast.tokens(bytes[i])) throw Error("Fast port mismatch at " + i)
    }
    console.log("true")
    continue
  }
  const [list, fn] = methods[key]
  if (reps === 0) {
    console.log(JSON.stringify(list.map(item => fn(item))))
    continue
  }
  let total = 0
  const start = process.hrtime.bigint()
  for (let n = 0; n < reps; n++) {
    for (let j = 0; j < list.length; j++) total += fn(list[j])
  }
  const elapsed = process.hrtime.bigint() - start
  if (!Number.isSafeInteger(total) || total <= 0) throw Error("Unobserved result")
  console.log(Number(elapsed))
}
