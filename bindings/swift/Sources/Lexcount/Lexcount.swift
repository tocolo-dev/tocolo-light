import CLexcount
import Foundation

public struct LexcountError: Error, LocalizedError, CustomStringConvertible {
    public let message: String
    public var description: String { message }
    public var errorDescription: String? { message }
    public init(_ message: String) { self.message = message }
}

private func takeOwned(_ raw: UnsafeMutablePointer<CChar>?) throws -> String {
    guard let raw else { throw LexcountError("lexcount returned NULL") }
    defer { lexcount_v2_free(raw) }
    return String(cString: raw)
}

private func takeJsonOrThrow(_ raw: UnsafeMutablePointer<CChar>?) throws -> String {
    let out = try takeOwned(raw)
    if out.hasPrefix("{\"error\":") {
        throw LexcountError(out)
    }
    return out
}

private func checkStatus(_ err: UnsafeMutablePointer<CChar>?) throws {
    if let err {
        throw LexcountError(try takeOwned(err))
    }
}

private func checkNul(_ s: String, _ name: String) throws {
    if s.utf8.contains(0) {
        throw LexcountError("\(name) must not contain NUL bytes")
    }
}

public enum Lexcount {
    public static var abiVersion: UInt32 { lexcount_v2_abi_version() }
    public static func modelsJson() throws -> String { try takeJsonOrThrow(lexcount_v2_models()) }
    public static func artifactsJson() throws -> String { try takeJsonOrThrow(lexcount_v2_artifacts()) }
    public static func modelInfoJson(_ id: String) throws -> String {
        try checkNul(id, "model")
        return try id.withCString { try takeJsonOrThrow(lexcount_v2_model_info($0)) }
    }
    public static func compareJson(_ optionsJson: String) throws -> String {
        try checkNul(optionsJson, "optionsJson")
        return try optionsJson.withCString { try takeJsonOrThrow(lexcount_v2_compare($0)) }
    }
}

public final class StreamCounter {
    private let lock = NSLock()
    private var handle: OpaquePointer?

    fileprivate init(handle: OpaquePointer) { self.handle = handle }
    deinit { close() }

    public func close() {
        lock.lock()
        let h = handle
        handle = nil
        lock.unlock()
        if let h {
            lexcount_v2_stream_close(h)
        }
    }

    private func withHandle<T>(_ body: (OpaquePointer) throws -> T) throws -> T {
        try withExtendedLifetime(self) {
            lock.lock()
            defer { lock.unlock() }
            guard let h = handle else { throw LexcountError("closed stream") }
            return try body(h)
        }
    }

    public func push(_ delta: String) throws -> UInt64 {
        let utf8 = Array(delta.utf8)
        return try withHandle { h in
            var out: UInt64 = 0
            try utf8.withUnsafeBufferPointer { buf in
                try checkStatus(lexcount_v2_stream_push(h, buf.baseAddress, buf.count, &out))
            }
            return out
        }
    }

    public func tokens() throws -> UInt64 {
        try withHandle { h in
            var out: UInt64 = 0
            try checkStatus(lexcount_v2_stream_tokens(h, &out))
            return out
        }
    }

    public func statsJson() throws -> String {
        try withHandle { h in try takeJsonOrThrow(lexcount_v2_stream_stats(h)) }
    }

    public func finishJson() throws -> String {
        try withHandle { h in try takeJsonOrThrow(lexcount_v2_stream_finish(h)) }
    }
}

public final class Counter {
    private let lock = NSLock()
    private var handle: OpaquePointer?

    public init(model: String, cache: String? = nil, exactText: Bool = false) throws {
        try checkNul(model, "model")
        if let cache { try checkNul(cache, "cache") }
        var raw: OpaquePointer?
        try model.withCString { m in
            if let cache {
                try cache.withCString { c in
                    try checkStatus(lexcount_v2_open(m, c, exactText ? 1 : 0, &raw))
                }
            } else {
                try checkStatus(lexcount_v2_open(m, nil, exactText ? 1 : 0, &raw))
            }
        }
        guard let opened = raw else { throw LexcountError("failed to open counter") }
        self.handle = opened
    }

    fileprivate init(handle: OpaquePointer) { self.handle = handle }
    deinit { close() }

    public func close() {
        lock.lock()
        let h = handle
        handle = nil
        lock.unlock()
        if let h {
            lexcount_v2_close(h)
        }
    }

    private func withHandle<T>(_ body: (OpaquePointer) throws -> T) throws -> T {
        try withExtendedLifetime(self) {
            lock.lock()
            defer { lock.unlock() }
            guard let h = handle else { throw LexcountError("closed counter") }
            return try body(h)
        }
    }

    public func infoJson() throws -> String {
        try withHandle { h in try takeJsonOrThrow(lexcount_v2_counter_info(h)) }
    }

    public func textTokens(_ text: String) throws -> UInt64 {
        let utf8 = Array(text.utf8)
        return try withHandle { h in
            var out: UInt64 = 0
            try utf8.withUnsafeBufferPointer { buf in
                try checkStatus(lexcount_v2_text_tokens(h, buf.baseAddress, buf.count, &out))
            }
            return out
        }
    }

    public func textBatch(_ texts: [String]) throws -> [UInt64] {
        var joined: [UInt8] = []
        var ends: [Int] = []
        ends.reserveCapacity(texts.count)
        for s in texts {
            joined.append(contentsOf: s.utf8)
            ends.append(joined.count)
        }
        return try withHandle { h in
            if texts.isEmpty { return [] }
            var out = Array(repeating: UInt64(0), count: texts.count)
            try joined.withUnsafeBufferPointer { dataBuf in
                try ends.withUnsafeBufferPointer { endsBuf in
                    try out.withUnsafeMutableBufferPointer { outBuf in
                        try checkStatus(lexcount_v2_text_batch(
                            h, dataBuf.baseAddress, dataBuf.count, endsBuf.baseAddress, endsBuf.count, outBuf.baseAddress
                        ))
                    }
                }
            }
            return out
        }
    }

    public func countJson(_ requestJson: String) throws -> String {
        try checkNul(requestJson, "requestJson")
        return try withHandle { h in
            try requestJson.withCString { try takeJsonOrThrow(lexcount_v2_count(h, $0)) }
        }
    }

    public func stream() throws -> StreamCounter {
        try withHandle { h in
            var raw: OpaquePointer?
            try checkStatus(lexcount_v2_stream_new(h, &raw))
            guard let opened = raw else { throw LexcountError("failed to create stream") }
            return StreamCounter(handle: opened)
        }
    }
}

public final class CounterPool {
    private let lock = NSLock()
    private var handle: OpaquePointer?

    public init(cache: String) throws {
        try checkNul(cache, "cache")
        var raw: OpaquePointer?
        try cache.withCString { try checkStatus(lexcount_v2_pool_new($0, &raw)) }
        guard let opened = raw else { throw LexcountError("failed to open pool") }
        self.handle = opened
    }

    deinit { close() }

    public func close() {
        lock.lock()
        let h = handle
        handle = nil
        lock.unlock()
        if let h {
            lexcount_v2_pool_close(h)
        }
    }

    public func open(model: String, exactText: Bool = false) throws -> Counter {
        try checkNul(model, "model")
        return try withExtendedLifetime(self) {
            lock.lock()
            defer { lock.unlock() }
            guard let h = handle else { throw LexcountError("closed pool") }
            var raw: OpaquePointer?
            try model.withCString {
                try checkStatus(lexcount_v2_pool_open(h, $0, exactText ? 1 : 0, &raw))
            }
            guard let opened = raw else { throw LexcountError("failed to open pooled counter") }
            return Counter(handle: opened)
        }
    }
}
