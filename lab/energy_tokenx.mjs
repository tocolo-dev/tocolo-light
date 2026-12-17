// Each input is already a JS string. Keep the accumulator observable.
import { readFileSync } from "node:fs"
import { createInterface } from "node:readline"
import { pathToFileURL } from "node:url"

const [, , peer, ...files] = process.argv
const { estimateTokenCount } = await import(pathToFileURL(peer))
const texts = files.flatMap(file => JSON.parse(readFileSync(file, "utf8")))

console.log(texts.length)
for await (const line of createInterface({ input: process.stdin })) {
  const [name, n] = line.split(" ")
  if (name !== "tokenx") throw new Error("Unknown operation")
  const reps = Number(n)
  if (reps === 0) {
    console.log(JSON.stringify(texts.map(s => estimateTokenCount(s))))
    continue
  }
  let total = 0
  const start = process.hrtime.bigint()
  for (let r = 0; r < reps; ++r) {
    for (const text of texts) total += estimateTokenCount(text)
  }
  const elapsed = process.hrtime.bigint() - start
  if (!Number.isSafeInteger(total) || total <= 0) throw new Error("Invalid total")
  console.log(Number(elapsed))
}
