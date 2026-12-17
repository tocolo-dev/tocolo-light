// One Wasm instance for the new counters and one for the existing bindings.
// All strings are prepared once, as in the native benchmarks.
import { readFileSync } from "node:fs"
import { createInterface } from "node:readline"
import { pathToFileURL } from "node:url"
import { dirname, join } from "node:path"
import { windowCounter } from "./staged.mjs"

const [, , model, ...paths] = process.argv
const root = join(dirname(process.argv[1]), "../target/lab")
const dir = join(root, "boundary/adapters")
const { Estimator } = await import(pathToFileURL(join(dir, "engine.mjs")))
const { estimateTokenCount } = await import(pathToFileURL(join(root, "tokenx/tokenx.mjs")))
const module = new WebAssembly.Module(readFileSync(join(dir, "core.wasm")))
const wasm = new WebAssembly.Instance(module).exports
const inputs = paths.flatMap(file => JSON.parse(readFileSync(file, "utf8")))
for (const s of inputs) {
  if (!s.isWellFormed()) throw Error("Invalid benchmark string")
}
const fast = new Estimator(model, "fast")
const balanced = new Estimator(model)
const full = new Estimator(model, "full")
const units = [512, 1024, 2048, 4096]
const counters = units.map(n => windowCounter(wasm, model, n / 128, 128))
const methods = {
  units4: s => Math.ceil(s.length / 4),
  tokenx: s => estimateTokenCount(s),
  fast: s => fast.tokens(s),
  balanced: s => balanced.tokens(s),
  full: s => full.tokens(s),
  joined: s => counters[2].joined(s),
  prevalidated: s => counters[2].prevalidated(s),
}
for (const [i,n] of units.entries()) {
  methods["units" + n] = s => counters[i].checked(s)
  methods["details" + n] = s => counters[i].details(s)
}

function validate() {
  for (const counter of counters) {
    for (const pos of [0, 400, 19003]) {
      for (const code of ["\ud800", "\udfff"]) {
        const text = "x".repeat(pos) + code + "y".repeat(20500 - pos)
        let rejected = false
        try { counter.checked(text) } catch (e) { rejected = e instanceof TypeError }
        if (!rejected) throw Error("Validating only the sampled window is insufficient")
      }
    }
    for (const s of inputs) {
      const {tokens, totalUnits, sampledUnits, transferredBytes, sampled} = counter.details(s)
      if (sampled !== (s.length > 8192) || sampledUnits > totalUnits ||
          totalUnits !== s.length || transferredBytes > 3 * sampledUnits ||
          (s.length > 0 ? tokens < 1 : tokens !== 0) ||
          counter.checked(s) !== tokens || counter.joined(s) !== tokens ||
          counter.prevalidated(s) !== tokens || (!sampled && full.tokens(s) !== tokens)) {
        throw Error("Window consistency check failed")
      }
    }
    if (!counter.zeroed()) throw Error("Staging area not cleared")
  }
  let rejected = false
  try { windowCounter(wasm, "unknown/model", 8, 128) } catch (e) { rejected = e instanceof RangeError }
  if (!rejected) throw Error("Unknown model was accepted")
}

console.log(inputs.length)
for await (const line of createInterface({ input: process.stdin })) {
  const [op, count] = line.split(" ")
  if (op === "verify") {
    validate()
    console.log("true")
    continue
  }
  const fn = methods[op]
  const reps = Number(count)
  if (reps === 0) {
    console.log(JSON.stringify(inputs.map(s => fn(s))))
    continue
  }
  let result = 0
  const start = process.hrtime.bigint()
  for (let j = 0; j < reps; ++j) {
    for (let i = 0; i < inputs.length; ++i) result += fn(inputs[i])
  }
  const time = process.hrtime.bigint() - start
  if (!Number.isSafeInteger(result) || result <= 0) throw Error("Invalid timing result")
  console.log(Number(time))
}
