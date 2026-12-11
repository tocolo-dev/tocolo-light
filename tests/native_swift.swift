import Foundation
import Lexcount

precondition(Lexcount.abiVersion == 2, "ABI version mismatch")
let models = try Lexcount.modelsJson()
precondition(models.contains("gpt-4o"), "missing gpt-4o in catalog")

let counter = try Counter(model: "gpt-4o", exactText: true)
let nHello = try counter.textTokens("hello world")
precondition(nHello == 2)
let helloJson = try counter.textJson("hello world")
precondition(helloJson.contains("\"tokens\":2"))
let nEmpty = try counter.textTokens("")
precondition(nEmpty == 0)

let batch = try counter.textBatch(["", "hello world", "こんにちは"])
precondition(batch.count == 3 && batch[0] == 0 && batch[1] == 2 && batch[2] > 0)

let fits = try counter.countJson(#"{"op":"fits","text":"hello world","budget":2}"#)
precondition(fits == "true")
let spans = try counter.countJson(#"{"op":"token_spans","text":"hello world"}"#)
precondition(spans == "[[0,5],[5,11]]")

let cmp = try Lexcount.compareJson(#"{"models":["gpt-4o","claude-opus-5-5"],"text":"hello"}"#)
precondition(cmp.contains("gpt-4o"))

let stream = try counter.stream()
let s1 = try stream.push("hello")
precondition(s1 == 1)
let s2 = try stream.push(" world")
precondition(s2 == 2)
let sTotal = try stream.tokens()
precondition(sTotal == 2)
let sCost = try stream.costJson()
precondition(sCost.contains("\"total_usd\""))
let sCostIn = try stream.costWithInputJson(inputTokens: 1000)
precondition(sCostIn.contains("\"total_usd\""))
let sFinish = try stream.finishJson()
precondition(sFinish.contains("\"tokens\":2"))
var caughtDoubleFinish = false
do {
    _ = try stream.finishJson()
} catch {
    caughtDoubleFinish = true
}
precondition(caughtDoubleFinish, "expected double finish error")
try stream.reset()
let sAfterReset = try stream.tokens()
precondition(sAfterReset == 0)
let emojiBytes: [UInt8] = [0xF0, 0x9F, 0x9A, 0x80]
_ = try stream.pushBytes(Data(emojiBytes[0..<2]))
let sEmoji = try stream.pushBytes(Data(emojiBytes[2..<4]))
precondition(sEmoji >= 1)

let custom = try Counter.fromTokenizerBytes(
    name: "custom-swift",
    format: "tiktoken",
    data: Data("aGVsbG8= 0\nIHdvcmxk 1\n".utf8),
    pattern: #"\s*\S+"#
)
let nCustom = try custom.textTokens("hello world")
precondition(nCustom == 2)

let pool = try CounterPool(cache: ".")
try pool.preloadJson(#"["gpt-4o"]"#, exactText: true)
let poolLen = try pool.len()
precondition(poolLen == 0)
let evicted = try pool.evict("gpt-4o")
precondition(evicted == false)
try pool.clear()
let pooled = try pool.open(model: "gpt-4o", exactText: true)
let nPooled = try pooled.textTokens("hello world")
precondition(nPooled == 2)
let emptyBatch = try pooled.textBatch([])
precondition(emptyBatch.isEmpty)
let poolCmp = try pool.compareJson(#"{"models":["gpt-4o","claude-opus-5-5"],"text":"hello"}"#)
precondition(poolCmp.contains("gpt-4o"))
let samp = try pooled.countJson(#"{"op":"estimate_sampled","text":"hello world"}"#)
precondition(samp.contains("\"tokens\":2"))
let directSamp = try pooled.estimateSampledJson("hello world")
precondition(directSamp.contains("\"tokens\":2"))
let directCtx = try pooled.checkContextSampledJson("hello world", reservedOutput: 0, provisional: false)
precondition(directCtx.contains("\"provisional\":false"))
let infoCaps = try Lexcount.modelInfoJson("gpt-4o")
precondition(infoCaps.contains("\"capabilities\""))
let lazyStream = try pooled.stream()
try lazyStream.feed("hello")
try lazyStream.feedBytes(Data(" world".utf8))
let lazyTok = try lazyStream.tokens()
precondition(lazyTok == 2)
let lazyStats = try lazyStream.statsJson()
precondition(lazyStats.contains("\"unit\":\"tokens\""))
let lazyFin = try lazyStream.finishJson()
precondition(lazyFin.contains("\"tokens\":2"))

// Concurrent read verification under RWLock + Sendable.
let group = DispatchGroup()
let q = DispatchQueue.global(qos: .userInitiated)
for _ in 0..<8 {
    group.enter()
    q.async {
        defer { group.leave() }
        let n = (try? pooled.textTokens("hello world")) ?? 0
        precondition(n == 2)
    }
}
group.wait()

var caughtUnknown = false
do {
    _ = try Counter(model: "nonexistent-swift-model", exactText: false)
} catch {
    caughtUnknown = true
}
precondition(caughtUnknown, "expected error for unknown model")

print("Swift native binding passed")
