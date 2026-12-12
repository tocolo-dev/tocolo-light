import Foundation
import Dispatch
import Lexcount
import Generated

typealias Operation = () throws -> UInt64

func measure(_ name: String, _ iterations: Int, _ methods: [(String, Operation)]) throws {
    let expected = try methods[0].1()
    for round in -2..<12 {
        for index in methods.indices {
            let (binding, call) = methods[(index + round + methods.count) % methods.count]
            var sum: UInt64 = 0
            let start = DispatchTime.now().uptimeNanoseconds
            for _ in 0..<iterations { sum &+= try call() }
            let elapsed = DispatchTime.now().uptimeNanoseconds - start
            precondition(sum == expected * UInt64(iterations))
            if round >= 0 {
                print("swift", name, binding, round, Double(elapsed) / Double(iterations))
            }
        }
    }
}

func checkAndMeasure() throws {
    let model = "gpt-4o"
    let direct = try Counter(model: model, exactText: true)
    let probe = try Probe(model: model)
    let texts = ["", "hello world", "안녕하세요", "a\0b", "今日は", "👨🏽‍💻", "e\u{301}", "<|endoftext|>"]
    let line = "def area(x): return x * x   한글 日本語 中文 👨🏽‍💻\n"
    let workloads = [("short", "hello world", 60_000),
                     ("medium", String(repeating: line, count: 64), 250),
                     ("long", String(repeating: line, count: 1024), 20)]
    let rows = Array(repeating: texts, count: 4).flatMap { $0 }
    let expected = try rows.map(direct.textTokens)
    precondition(expected[1] == 2)
    for text in texts + workloads.map({ $0.1 }) {
        let tokens = try direct.textTokens(text)
        let record = try probe.text(text: text)
        precondition(record.tokens == tokens && record.unit == "tokens")
        precondition(record.method == "o200k_base" && record.quality == "exact")
        let stringCount = try probe.textTokens(text: text)
        let byteCount = try probe.bytesTokens(data: Data(text.utf8))
        precondition(stringCount == tokens && byteCount == tokens)
    }
    let emptyDirect = try direct.textBatch([])
    let emptyGenerated = try probe.textBatch(texts: [])
    precondition(emptyDirect.isEmpty && emptyGenerated.isEmpty)
    DispatchQueue.concurrentPerform(iterations: 128) { _ in
        let a = try! direct.textBatch(rows)
        let b = try! probe.textBatch(texts: rows)
        precondition(a == expected && b == expected)
    }
    do {
        _ = try Probe(model: "invalid-model")
        fatalError("unknown model accepted")
    } catch {}
    do {
        _ = try Counter(model: "invalid-model", exactText: true)
        fatalError("unknown model accepted")
    } catch {}
    do {
        _ = try probe.bytesTokens(data: Data([0x80]))
        fatalError("malformed UTF-8 accepted")
    } catch {}
    for (name, text, n) in workloads {
        try measure(name, n, [
            ("direct", { try direct.textTokens(text) }),
            ("generated", { try probe.textTokens(text: text) }),
            ("borrowed", { try probe.bytesTokens(data: Data(text.utf8)) }),
        ])
    }
    try measure("batch", 6000, [
        ("direct", { try direct.textBatch(rows)[1] }),
        ("generated", { try probe.textBatch(texts: rows)[1] }),
    ])
}

try checkAndMeasure()
precondition(liveProbes() == 0)
