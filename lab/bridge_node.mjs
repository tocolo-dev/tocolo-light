// Compare full input staging to prevalidated UTF-8 already held in Wasm.
// No public adapter exposes the unchecked resident control.
import assert from "node:assert/strict"
import { readFileSync } from "node:fs"
import { createInterface } from "node:readline"

const [, , name, ...paths] = process.argv
const root = new URL("../target/lab/boundary/bridge/", import.meta.url)
const { Estimator, families } = await import(new URL("engine.mjs", root))
const fast = new Estimator(name, "fast")
const balanced = new Estimator(name)
const texts = paths.flatMap(p => JSON.parse(readFileSync(p, "utf8")))
const encoder = new TextEncoder()
const bytes = texts.map(s => encoder.encode(s))
const wasm = new WebAssembly.Instance(
  new WebAssembly.Module(readFileSync(new URL("core.wasm", root)))
).exports
const out = wasm.__heap_base.value
let top = out + 16
const positions = bytes.map(b => {
  const start = top
  top += b.length
  return [start, b.length]
})
if (top > 0x7fffffff) throw Error("Test inputs exceed the Wasm address limit")
const grow = top - wasm.memory.buffer.byteLength
if (grow > 0) wasm.memory.grow(Math.ceil(grow / 65536))
const arena = new Uint8Array(wasm.memory.buffer)
const view = new DataView(wasm.memory.buffer, out, 16)
bytes.forEach((b, i) => arena.set(b, positions[i][0]))

function resident(pos, mode) {
  const rc = wasm.tocolo_light_v1_estimate_valid_utf8(0, mode, pos[0], pos[1], out)
  if (rc) throw Error("Wasm error " + rc)
  return view.getUint32(0, true)
}

const funcs = {
  units4: [texts, s => Math.ceil(s.length / 4)],
  bytes4: [bytes, b => Math.ceil(b.byteLength / 4)],
  fast: [texts, s => fast.tokens(s)],
  balanced: [texts, s => balanced.tokens(s)],
  fast_bytes: [bytes, b => fast.tokens(b)],
  balanced_bytes: [bytes, b => balanced.tokens(b)],
  details_fast: [texts, s => fast.estimate(s).tokens],
  resident_fast: [positions, p => resident(p, 1)],
  resident_balanced: [positions, p => resident(p, 0)]
}

function verify() {
  assert.deepEqual(families(), ["o200k"])
  assert.throws(() => new Estimator("bogus"), RangeError)
  assert.throws(() => new Estimator("gpt-4"), RangeError)
  assert.throws(() => new Estimator(name, "full"), RangeError)
  assert.throws(() => fast.tokens("bad\ud800"), TypeError)
  const bad = new Uint8Array(8192)
  bad[5000] = 255
  assert.throws(() => fast.tokens(bad), TypeError)
  for (const model of [fast, balanced]) {
    for (let i = 0; i < texts.length; i++) {
      const a = model.estimate(texts[i])
      assert.deepEqual(a, model.estimate(bytes[i]))
      assert.equal(a.tokens, model.tokens(texts[i]))
      assert.equal(a.tokens, resident(positions[i], model === fast ? 1 : 0))
      assert.equal(a.family, "o200k")
      assert.equal(a.quality, "estimate")
      assert.equal(a.mode, model.mode)
      assert.equal(a.method, model === fast ? "light-preview-corrected" : "light-preview-six")
      assert.equal(a.totalBytes, bytes[i].byteLength)
      const cap = model === fast ? 2048 :
        a.totalBytes < 32768 ? 4096 : a.totalBytes < 131072 ? 8192 : 16384
      assert.equal(a.sampledBytes, Math.min(a.totalBytes, cap))
    }
  }
}

console.log(texts.length)
for await (const line of createInterface({ input: process.stdin })) {
  const [op, number] = line.split(" ")
  const reps = Number(number)
  if (op === "verify") {
    verify()
    console.log("true")
    continue
  }
  const [items, run] = funcs[op]
  if (!reps) {
    console.log(JSON.stringify(items.map(s => run(s))))
    continue
  }
  let total = 0
  const start = process.hrtime.bigint()
  for (let j = 0; j < reps; j++) {
    for (let i = 0; i < items.length; i++) total += run(items[i])
  }
  const elapsed = process.hrtime.bigint() - start
  if (!Number.isSafeInteger(total) || total <= 0) throw Error("Invalid output")
  console.log(Number(elapsed))
}
arena.fill(0, out, top)
