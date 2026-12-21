import Foundation
import TocoloLight
import XCTest

final class EstimatorTests: XCTestCase {
    func testContract() throws {
        let path = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().appendingPathComponent("../../../../tests/contract.tsv")
        let rows = try String(contentsOf: path, encoding: .utf8).split(separator: "\n")
        XCTAssertGreaterThanOrEqual(rows.count, 64)
        let modes: [String: Mode] = ["balanced": .balanced, "fast": .fast, "full": .full, "tiny": .tiny]
        for row in rows {
            let f = row.split(separator: "\t").map(String.init)
            let hex = f[2] == "-" ? "" : f[2]
            var part: [UInt8] = []
            for i in stride(from: 0, to: hex.count, by: 2) {
                let pair = hex.dropFirst(i).prefix(2)
                part.append(try XCTUnwrap(UInt8(pair, radix: 16)))
            }
            let text = String(repeating: String(decoding: part, as: UTF8.self), count: Int(f[3])!)
            let mode = try XCTUnwrap(modes[f[1]])
            let e = try Estimator(model: f[0], mode: mode)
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
        XCTAssertThrowsError(try Estimator(model: "unknown"))
    }

    func testV3() throws {
        for mode in [V3Mode.selective, .balanced, .fast, .full, .tiny] {
            let e = try V3Estimator(model: "claude-modern", mode: mode)
            let v = try e.estimate("hello world from Swift v3!")
            XCTAssertEqual(v.family, "claude-modern")
            XCTAssertEqual(v.method, "tocolo-light-v3")
            XCTAssertEqual(v.mode, mode)
            XCTAssertGreaterThan(v.tokens, 0)
            XCTAssertFalse(v.sampled)
        }
        let o = try V3Estimator(model: "gpt-4o")
        let doc = String(repeating: "The quick brown fox jumps over 123 lazy dogs! 中文🚀\n", count: 20)
        let trunc = try o.truncate(doc, maxTokens: 32)
        XCTAssertGreaterThan(trunc.utf8.count, 0)
        XCTAssertLessThan(trunc.utf8.count, doc.utf8.count)
        XCTAssertTrue(try o.fits("hello world", maxTokens: 2))
        XCTAssertFalse(try o.fits("hello world", maxTokens: 1))
        let fullCount = try V3Estimator(model: "gpt-4o", mode: .full).tokens(doc)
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
        let other = try V3Fragment("hi", model: "claude-modern")
        XCTAssertThrowsError(try fa.join(other))
        XCTAssertThrowsError(try V3Estimator(model: "unknown"))
        let u = try V3Estimator()
        XCTAssertEqual(u.family, "universal")
        XCTAssertGreaterThanOrEqual(try u.tokens("hello world"), 2)
        XCTAssertEqual(try V3Estimator(model: "gpt").family, "o200k")
        XCTAssertEqual(try V3Estimator.forModel("gpt-6-2027").family, "o200k")
        XCTAssertEqual(try V3Estimator.forModel("future-unknown").family, "universal")
    }
}
