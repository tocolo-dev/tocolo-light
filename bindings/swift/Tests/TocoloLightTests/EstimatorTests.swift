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
}
