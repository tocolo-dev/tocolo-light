// TokenX runs in its own native JS environment, without a Rust/JS bridge.
import { readFileSync } from "node:fs"
import { performance } from "node:perf_hooks"
import { pathToFileURL } from "node:url"

const [, , modulePath, trials, ...files] = process.argv
const { estimateTokenCount } = await import(pathToFileURL(modulePath))
let sink = 0
function batch(texts, repeats) {
  let total = 0
  const start = performance.now()
  for (let n = 0; n < repeats; ++n) {
    for (const text of texts) total += estimateTokenCount(text)
  }
  const elapsed = performance.now() - start
  sink ^= total
  return elapsed
}

for (const file of files) {
  const texts = JSON.parse(readFileSync(file, "utf8"))
  const counts = texts.map(text => estimateTokenCount(text))
  const bytes = texts.reduce((n, text) => n + Buffer.byteLength(text), 0)
  let n = 1
  while (batch(texts, n) < 2) n *= 2
  batch(texts, n)
  const times = Array.from({ length: Number(trials) }, () =>
    batch(texts, n) * 1e6 / (n * texts.length))
  console.log(JSON.stringify({
    file, profile: "gpt-4o", method: "tokenx", bytes, sink,
    times: { tokenx: times }, counts: { tokenx: counts }, passes: [n],
  }))
}
