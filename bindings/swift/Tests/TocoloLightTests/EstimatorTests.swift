import Foundation
import TocoloLight
import XCTest

final class EstimatorTests: XCTestCase {
    private func input(_ fields: [String]) throws -> String {
        let hex = fields[2] == "-" ? "" : fields[2]
        var part: [UInt8] = []
        for i in stride(from: 0, to: hex.count, by: 2) {
            let pair = hex.dropFirst(i).prefix(2)
            part.append(try XCTUnwrap(UInt8(pair, radix: 16)))
        }
        return String(repeating: String(decoding: part, as: UTF8.self), count: try XCTUnwrap(Int(fields[3])))
    }

    func testContract() throws {
        let path = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().appendingPathComponent("../../../../tests/contract.tsv")
        let rows = try String(contentsOf: path, encoding: .utf8).split(separator: "\n")
        XCTAssertGreaterThanOrEqual(rows.count, 64)
        let modes: [String: V1Mode] = ["balanced": .balanced, "fast": .fast, "full": .full, "tiny": .tiny]
        for row in rows {
            let f = row.split(separator: "\t").map(String.init)
            let text = try input(f)
            let mode = try XCTUnwrap(modes[f[1]])
            let e = try V1Estimator(model: f[0], mode: mode)
            let v = try e.estimate(text)
            XCTAssertEqual(v.family, f[4])
            XCTAssertEqual(v.mode, mode)
            XCTAssertEqual(v.tokens, UInt64(f[5]))
            XCTAssertEqual(try e.tokens(text), v.tokens)
            XCTAssertEqual(v.sampledBytes, Int(f[6]))
            XCTAssertEqual(v.totalBytes, Int(f[7]))
            XCTAssertEqual(v.sampled, v.sampledBytes < v.totalBytes)
            XCTAssertEqual(v.quality, "estimate")
            XCTAssertEqual(v.method, "tocolo-light-v1")
        }
        XCTAssertThrowsError(try V1Estimator(model: "unknown"))
    }

    func testV3Contract() throws {
        let path = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().appendingPathComponent("../../../../tests/contract-v3.tsv")
        let rows = try String(contentsOf: path, encoding: .utf8).split(whereSeparator: \.isNewline)
        XCTAssertEqual(rows.count, 100)
        let modes: [String: Mode] = ["balanced": .balanced, "fast": .fast, "full": .full,
                                     "tiny": .tiny, "selective": .selective]
        for row in rows {
            let f = row.split(separator: "\t").map(String.init)
            let text = try input(f)
            let mode = try XCTUnwrap(modes[f[1]])
            let est = try Estimator(model: f[0], mode: mode)
            let value = try est.estimate(text)
            XCTAssertEqual(value.family, f[4])
            XCTAssertEqual(value.mode, mode)
            XCTAssertEqual(value.tokens, UInt64(f[5]))
            XCTAssertEqual(value.sampledBytes, Int(f[6]))
            XCTAssertEqual(value.totalBytes, Int(f[7]))
            XCTAssertEqual(try est.tokensBatch([text]), [value.tokens])
            var stream = est.stream()
            XCTAssertEqual(try stream.push(text), UInt64(f[8]))
            let spread = try tokensRange(text, mode: mode)
            XCTAssertEqual(spread.low, UInt64(f[9]))
            XCTAssertEqual(spread.median, UInt64(f[10]))
            XCTAssertEqual(spread.high, UInt64(f[11]))
            let limit = try XCTUnwrap(UInt64(f[12]))
            XCTAssertEqual(try est.prefixWithinTokens(text, maxTokens: limit), Int(f[13]))
            XCTAssertEqual(try est.chatTokens([Message(role: "user", content: text)]), UInt64(f[14]))
        }
    }

    func testRolesPreserveOriginalUTF8() throws {
        let est = try Estimator(model: "gpt-4o")
        let first = "é", second = "e\u{301}"
        XCTAssertEqual(first, second)
        XCTAssertFalse(first.utf8.elementsEqual(second.utf8))
        let overhead = est.chatOverhead()
        let expected = try est.tokens(first) + est.tokens(second)
            + UInt64(2 * overhead.perMessage + overhead.replyPrimer)
        for roles in [[first, second], [second, first]] {
            let turns = roles.map { Message(role: $0, content: "") }
            XCTAssertEqual(try est.chatTokens(turns), expected)
            XCTAssertEqual(try est.fitMessages(turns, maxTokens: expected).totalTokens, expected)
            XCTAssertEqual(try est.fitMessages(turns, maxTokens: expected - 1).keptCount, 1)
        }
    }

    func testRequestFieldTotals() throws {
        let est = try Estimator(model: "gpt-4o")
        let chat = est.chatOverhead(), tool = est.toolOverhead()
        var messages: [Message] = [], tools: [Tool] = []
        var chatTotal = UInt64(chat.replyPrimer), toolTotal = UInt64(tool.base)
        let examples = ["", "a\u{0}b", "e\u{301}", String(repeating: "文", count: 1400)]
        for i in 0..<513 {
            let role = String(i), content = examples[i % examples.count]
            let name = i.isMultiple(of: 2) ? "agent" : nil
            messages.append(Message(role: role, content: content, name: name))
            tools.append(Tool(name: role, description: content, parametersJSON: "{}"))
            let fields = try est.tokens(role) + est.tokens(content)
            chatTotal += UInt64(chat.perMessage) + fields
            if let name {
                chatTotal += UInt64(chat.perName) + (try est.tokens(name))
            }
            toolTotal += UInt64(tool.perTool) + fields + (try est.tokens("{}"))
        }
        XCTAssertEqual(try est.chatTokens(messages), chatTotal)
        XCTAssertEqual(try est.toolsTokens(tools), toolTotal)
        XCTAssertEqual(try est.fitMessages(messages, maxTokens: chatTotal).keptCount, messages.count)
    }

    func testUnified() throws {
        for mode in [Mode.selective, .balanced, .fast, .full, .tiny] {
            let e = try Estimator(model: "claude-modern", mode: mode)
            let v = try e.estimate("hello world from Swift!")
            XCTAssertEqual(v.family, "claude-modern")
            XCTAssertEqual(v.method, "tocolo-light-v3")
            XCTAssertEqual(v.mode, mode)
            XCTAssertGreaterThan(v.tokens, 0)
            XCTAssertFalse(v.sampled)
        }
        let o = try Estimator(model: "gpt-4o")
        let doc = String(repeating: "The quick brown fox jumps over 123 lazy dogs! 中文🚀\n", count: 20)
        let trunc = try o.truncate(doc, maxTokens: 32)
        XCTAssertGreaterThan(trunc.utf8.count, 0)
        XCTAssertLessThan(trunc.utf8.count, doc.utf8.count)
        XCTAssertTrue(try o.fits("hello world", maxTokens: 2))
        XCTAssertFalse(try o.fits("hello world", maxTokens: 1))
        let fullCount = try Estimator(model: "gpt-4o", mode: .full).tokens(doc)
        let splitIdx = doc.index(doc.startIndex, offsetBy: 80)
        var st = o.stream()
        let prefixTok = try st.push(String(doc[..<splitIdx]))
        var cp = st
        XCTAssertEqual(try st.push(String(doc[splitIdx...])), fullCount)
        XCTAssertEqual(try cp.push(String(doc[splitIdx...])), fullCount)
        var rst = try o.resume(String(doc[..<splitIdx]), knownTokens: prefixTok)
        let rtok = try rst.push(String(doc[splitIdx...]))
        XCTAssertLessThanOrEqual(abs(Int64(rtok) - Int64(fullCount)), 1)
        XCTAssertThrowsError(try o.resume("hello", knownTokens: 0))
        let fa = try o.prepare(String(doc[..<splitIdx]))
        let fb = try o.prepare(String(doc[splitIdx...]))
        let joined = try fa.join(fb)
        XCTAssertEqual(try joined.tokens(), fullCount)
        let avg = try joined.averagedTokens()
        XCTAssertLessThanOrEqual(abs(Int64(avg) - Int64(fullCount)), 2)
        let other = try Fragment("hi", model: "claude-modern")
        XCTAssertThrowsError(try fa.join(other))
        XCTAssertThrowsError(try Estimator(model: "unknown"))
        let u = try Estimator()
        XCTAssertEqual(u.family, "universal")
        XCTAssertGreaterThanOrEqual(try u.tokens("hello world"), 2)
        XCTAssertEqual(try Estimator(model: "gpt").family, "o200k")
        XCTAssertEqual(try Estimator.forModel("gpt-6-2027").family, "o200k")
        XCTAssertEqual(try Estimator.forModel("future-unknown").family, "universal")
        let chatTok = try o.chatTokens([
            Message(role: "system", content: "Be concise."),
            Message(role: "user", content: "hello world", name: "alice"),
        ])
        XCTAssertGreaterThan(chatTok, 10)
        XCTAssertEqual(try o.chatTokens([]), 0)
        let mGpt = try MediaEstimator(model: "gpt-6-astra")
        XCTAssertEqual(mGpt.profile, "gpt-6")
        XCTAssertEqual(try mGpt.image(width: 2048, height: 2048, detail: .high).image, 3000)
        let m4o = try MediaEstimator(model: "gpt-4o")
        XCTAssertEqual(m4o.profile, "gpt-4o")
        XCTAssertEqual(try m4o.image(width: 1024, height: 1024, detail: .high).image, 765)
        let toh = o.toolOverhead()
        XCTAssertEqual(toh, ToolOverhead(base: 12, perTool: 8))
        XCTAssertEqual(try o.toolsTokens([]), 0)
        XCTAssertGreaterThan(
            try o.toolsTokens([Tool(name: "get_weather", description: "Get weather", parametersJSON: "{\"type\":\"object\"}")]),
            20)
        let fitMsgs = [
            Message(role: "system", content: "Be concise."),
            Message(role: "user", content: "Old message one with extra words."),
            Message(role: "assistant", content: "Old reply one with extra words."),
            Message(role: "user", content: "Latest question."),
        ]
        let pairBudget = try o.chatTokens([fitMsgs[0], fitMsgs[3]]) + 1
        let fp = try o.fitMessages(fitMsgs, maxTokens: pairBudget, keepLeading: 1)
        XCTAssertEqual(fp.keptLeading, 1)
        XCTAssertEqual(fp.droppedCount, 2)
        XCTAssertEqual(fp.keptCount, 2)
        let mGem = try MediaEstimator(model: "google/gemini-3-flash-preview")
        let vid = try mGem.video(width: 320, height: 176, millis: 10_000, detail: .auto, soundtrack: true)
        XCTAssertEqual(vid.total, 910)
        XCTAssertThrowsError(try MediaEstimator(model: "o200k"))
        let rng = try tokensRange("hello world 中文🚀")
        XCTAssertGreaterThan(rng.low, 0)
        XCTAssertLessThanOrEqual(rng.low, rng.median)
        XCTAssertLessThanOrEqual(rng.median, rng.high)
        let wt = try o.truncate("alpha beta gamma delta epsilon", maxTokens: 3, boundary: .word)
        XCTAssertFalse(wt.isEmpty)
        let cks = try o.chunks("one two three four five six seven eight nine ten", maxTokens: 4, boundary: .word)
        XCTAssertGreaterThanOrEqual(cks.count, 2)
        let ovCks = try o.chunks("one two three four five six seven eight nine ten", maxTokens: 4, overlapTokens: 2, boundary: .word)
        XCTAssertGreaterThan(ovCks.count, cks.count)
        XCTAssertEqual(try o.tokensBatch([]), [])
        let batch = try o.tokensBatch(["hello", "world", ""])
        XCTAssertEqual(batch.count, 3)
        XCTAssertGreaterThan(batch[0], 0)
        XCTAssertEqual(batch[2], 0)
        let many = (0..<300).map { i -> String in
            if i % 3 == 0 { return "short #\(i)" }
            if i % 3 == 1 { return String(repeating: "中文🚀 ", count: 12) + "\(i)" }
            return String(repeating: "word ", count: 140) + "\(i)"
        }
        let manyOut = try o.tokensBatch(many)
        XCTAssertEqual(manyOut.count, many.count)
        for (i, s) in many.enumerated() {
            XCTAssertEqual(manyOut[i], try o.tokens(s))
        }
        XCTAssertEqual(try tokensRangeBatch([]), [])
        let rngMany = try tokensRangeBatch(many)
        XCTAssertEqual(rngMany.count, many.count)
        for (i, s) in many.enumerated() {
            XCTAssertEqual(rngMany[i], try tokensRange(s))
        }
        XCTAssertThrowsError(try o.fitMessages(fitMsgs, maxTokens: 100, keepLeading: -1))
        // Wave 16: Fragment.splice, CRLF paragraph chunks, tight emoji budget, resume edge prefixes, media overflow
        XCTAssertEqual(try fa.splice("", suffix: fb), fullCount)
        XCTAssertEqual(try fa.splice(" [mid] ", suffix: fb), try Estimator(model: "gpt-4o", mode: .full).tokens(String(doc[..<splitIdx]) + " [mid] " + String(doc[splitIdx...])))
        XCTAssertThrowsError(try fa.splice("mid", suffix: other))
        let crlf = "First paragraph with several words here.\r\n\r\nSecond paragraph also has some text.\r\n\r\nThird paragraph ends here."
        let crlfChunks = try o.chunks(crlf, maxTokens: 12, boundary: .paragraph)
        XCTAssertEqual(crlfChunks.count, 3)
        XCTAssertEqual(crlfChunks.joined(), crlf)
        XCTAssertEqual(try o.prefixWithinTokens(crlf, maxTokens: 12, boundary: .paragraph), try o.truncate(crlf, maxTokens: 12, boundary: .paragraph).utf8.count)
        XCTAssertEqual(try o.chunks(crlf, maxTokens: 0), [])
        let emojiChunks = try o.chunks("🚀😀🎉中文", maxTokens: 1, boundary: .char)
        XCTAssertEqual(emojiChunks.joined(), "🚀😀🎉中文")
        for pfx in ["", "a", "abc"] {
            let fullEst = try Estimator(model: "gpt-4o", mode: .full)
            var s = try fullEst.resume(pfx, knownTokens: try fullEst.tokens(pfx))
            XCTAssertGreaterThan(try s.push("def ghi\r\n\r\n🚀"), 0)
        }
        XCTAssertThrowsError(try mGem.audio(frames: UInt64.max, rate: 1))
        // Wave 24: Fragment.join length overflow throws LightError.overflow
        do {
            var big = try o.prepare("a ")
            for _ in 0..<70 { big = try big.join(big) }
            XCTFail("Expected LightError.overflow from Fragment.join")
        } catch LightError.overflow {
            // expected
        }
    }
}
