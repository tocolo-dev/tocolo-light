import CLexcount
import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#elseif canImport(Musl)
import Musl
#endif

public struct LexcountError: Error, LocalizedError, CustomStringConvertible, Sendable {
    public let message: String
    public var description: String { message }
    public var errorDescription: String? { message }
    public init(_ message: String) { self.message = message }
}

private final class RWLock {
    private let lock: UnsafeMutablePointer<pthread_rwlock_t>

    init() throws {
        let ptr = UnsafeMutablePointer<pthread_rwlock_t>.allocate(capacity: 1)
        let rc = pthread_rwlock_init(ptr, nil)
        if rc != 0 {
            ptr.deallocate()
            throw LexcountError("pthread_rwlock_init failed with status \(rc)")
        }
        lock = ptr
    }

    deinit {
        pthread_rwlock_destroy(lock)
        lock.deallocate()
    }

    func read<T>(_ body: () throws -> T) rethrows -> T {
        let rc = pthread_rwlock_rdlock(lock)
        precondition(rc == 0, "pthread_rwlock_rdlock failed with status \(rc)")
        defer {
            let urc = pthread_rwlock_unlock(lock)
            precondition(urc == 0, "pthread_rwlock_unlock failed with status \(urc)")
        }
        return try body()
    }

    func write<T>(_ body: () throws -> T) rethrows -> T {
        let rc = pthread_rwlock_wrlock(lock)
        precondition(rc == 0, "pthread_rwlock_wrlock failed with status \(rc)")
        defer {
            let urc = pthread_rwlock_unlock(lock)
            precondition(urc == 0, "pthread_rwlock_unlock failed with status \(urc)")
        }
        return try body()
    }
}

private func takeOwned(_ raw: UnsafeMutablePointer<CChar>?) throws -> String {
    guard let raw else { throw LexcountError("lexcount returned NULL") }
    defer { lexcount_v2_free(raw) }
    return String(cString: raw)
}

private func extractErrorMessage(_ raw: String) -> String {
    if let data = raw.data(using: .utf8),
       let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
       let msg = obj["error"] as? String {
        return msg
    }
    return raw
}

private func takeJsonOrThrow(_ raw: UnsafeMutablePointer<CChar>?) throws -> String {
    let out = try takeOwned(raw)
    if out.hasPrefix("{\"error\":") {
        throw LexcountError(extractErrorMessage(out))
    }
    return out
}

private func checkStatus(_ err: UnsafeMutablePointer<CChar>?) throws {
    if let err {
        throw LexcountError(extractErrorMessage(try takeOwned(err)))
    }
}

private func checkNul(_ s: String, _ name: String) throws {
    if s.utf8.contains(0) {
        throw LexcountError("\(name) must not contain NUL bytes")
    }
}

private func ensureAbi() throws {
    let ver = lexcount_v2_abi_version()
    if ver != 2 {
        throw LexcountError("incompatible Lexcount native library ABI version \(ver) (expected 2)")
    }
}

public enum Lexcount {
    public static var abiVersion: UInt32 { lexcount_v2_abi_version() }
    public static func modelsJson() throws -> String {
        try ensureAbi()
        return try takeJsonOrThrow(lexcount_v2_models())
    }
    public static func artifactsJson() throws -> String {
        try ensureAbi()
        return try takeJsonOrThrow(lexcount_v2_artifacts())
    }
    public static func modelInfoJson(_ id: String) throws -> String {
        try ensureAbi()
        try checkNul(id, "model")
        return try id.withCString { try takeJsonOrThrow(lexcount_v2_model_info($0)) }
    }
    public static func compareJson(_ optionsJson: String) throws -> String {
        try ensureAbi()
        try checkNul(optionsJson, "optionsJson")
        return try optionsJson.withCString { try takeJsonOrThrow(lexcount_v2_compare($0)) }
    }
}

public final class StreamCounter: @unchecked Sendable {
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
        var copy = delta
        return try withHandle { h in
            var out: UInt64 = 0
            try copy.withUTF8 { buf in
                try checkStatus(lexcount_v2_stream_push(h, buf.baseAddress, buf.count, &out))
            }
            return out
        }
    }

    public func pushBytes(_ data: Data) throws -> UInt64 {
        try withHandle { h in
            var out: UInt64 = 0
            try data.withUnsafeBytes { buf in
                let ptr = buf.count == 0 ? nil : buf.baseAddress
                try checkStatus(lexcount_swift_stream_push_bytes(h, ptr, buf.count, &out))
            }
            return out
        }
    }

    public func feed(_ delta: String) throws {
        var copy = delta
        try withHandle { h in
            try copy.withUTF8 { buf in
                try checkStatus(lexcount_v2_stream_feed(h, buf.baseAddress, buf.count))
            }
        }
    }

    public func feedBytes(_ data: Data) throws {
        try withHandle { h in
            try data.withUnsafeBytes { buf in
                let ptr = buf.count == 0 ? nil : buf.baseAddress
                try checkStatus(lexcount_swift_stream_feed_bytes(h, ptr, buf.count))
            }
        }
    }

    public func reset() throws {
        try withHandle { h in
            try checkStatus(lexcount_v2_stream_reset(h))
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

    public func costJson(pricesJson: String? = nil) throws -> String {
        if let pricesJson { try checkNul(pricesJson, "pricesJson") }
        return try withHandle { h in
            if let pricesJson {
                return try pricesJson.withCString { try takeJsonOrThrow(lexcount_v2_stream_cost(h, $0)) }
            }
            return try takeJsonOrThrow(lexcount_v2_stream_cost(h, nil))
        }
    }

    public func costWithInputJson(inputTokens: UInt64, pricesJson: String? = nil) throws -> String {
        if let pricesJson { try checkNul(pricesJson, "pricesJson") }
        return try withHandle { h in
            if let pricesJson {
                return try pricesJson.withCString {
                    try takeJsonOrThrow(lexcount_v2_stream_cost_with_input(h, inputTokens, $0))
                }
            }
            return try takeJsonOrThrow(lexcount_v2_stream_cost_with_input(h, inputTokens, nil))
        }
    }

    public func finishJson() throws -> String {
        try withHandle { h in try takeJsonOrThrow(lexcount_v2_stream_finish(h)) }
    }
}

public final class Counter: @unchecked Sendable {
    private let lock: RWLock
    private var handle: OpaquePointer?

    public init(model: String, cache: String? = nil, exactText: Bool = false) throws {
        try ensureAbi()
        try checkNul(model, "model")
        if let cache { try checkNul(cache, "cache") }
        self.lock = try RWLock()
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

    public static func fromArtifactBytes(model: String, data: Data, exactText: Bool = false) throws -> Counter {
        try ensureAbi()
        try checkNul(model, "model")
        let lock = try RWLock()
        var raw: OpaquePointer?
        try model.withCString { m in
            try data.withUnsafeBytes { buf in
                let ptr = buf.count == 0 ? nil : buf.baseAddress
                try checkStatus(lexcount_swift_open_artifact(m, ptr, buf.count, exactText ? 1 : 0, &raw))
            }
        }
        guard let opened = raw else { throw LexcountError("failed to open artifact counter") }
        return Counter(lock: lock, handle: opened)
    }

    public static func fromTokenizerBytes(
        name: String,
        format: String,
        data: Data,
        pattern: String? = nil
    ) throws -> Counter {
        try ensureAbi()
        try checkNul(name, "name")
        try checkNul(format, "format")
        if let pattern { try checkNul(pattern, "pattern") }
        let lock = try RWLock()
        var raw: OpaquePointer?
        try name.withCString { n in
            try format.withCString { f in
                try data.withUnsafeBytes { buf in
                    let ptr = buf.count == 0 ? nil : buf.baseAddress
                    if let pattern {
                        try pattern.withCString { p in
                            try checkStatus(lexcount_swift_open_tokenizer_bytes(n, f, p, ptr, buf.count, &raw))
                        }
                    } else {
                        try checkStatus(lexcount_swift_open_tokenizer_bytes(n, f, nil, ptr, buf.count, &raw))
                    }
                }
            }
        }
        guard let opened = raw else { throw LexcountError("failed to open custom tokenizer") }
        return Counter(lock: lock, handle: opened)
    }

    public static func fromTokenizerFile(
        name: String,
        format: String,
        path: String,
        pattern: String? = nil
    ) throws -> Counter {
        try ensureAbi()
        try checkNul(name, "name")
        try checkNul(format, "format")
        try checkNul(path, "path")
        if let pattern { try checkNul(pattern, "pattern") }
        let lock = try RWLock()
        var raw: OpaquePointer?
        try name.withCString { n in
            try format.withCString { f in
                try path.withCString { pathPtr in
                    if let pattern {
                        try pattern.withCString { p in
                            try checkStatus(lexcount_v2_open_tokenizer_file(n, f, p, pathPtr, &raw))
                        }
                    } else {
                        try checkStatus(lexcount_v2_open_tokenizer_file(n, f, nil, pathPtr, &raw))
                    }
                }
            }
        }
        guard let opened = raw else { throw LexcountError("failed to open custom tokenizer file") }
        return Counter(lock: lock, handle: opened)
    }

    fileprivate init(lock: RWLock, handle: OpaquePointer) {
        self.lock = lock
        self.handle = handle
    }
    deinit { close() }

    public func close() {
        let h: OpaquePointer? = lock.write {
            let old = handle
            handle = nil
            return old
        }
        if let h {
            lexcount_v2_close(h)
        }
    }

    private func withHandle<T>(_ body: (OpaquePointer) throws -> T) throws -> T {
        try withExtendedLifetime(self) {
            try lock.read {
                guard let h = handle else { throw LexcountError("closed counter") }
                return try body(h)
            }
        }
    }

    public func infoJson() throws -> String {
        try withHandle { h in try takeJsonOrThrow(lexcount_v2_counter_info(h)) }
    }

    public func textTokens(_ text: String) throws -> UInt64 {
        var copy = text
        return try withHandle { h in
            var out: UInt64 = 0
            try copy.withUTF8 { buf in
                try checkStatus(lexcount_v2_text_tokens(h, buf.baseAddress, buf.count, &out))
            }
            return out
        }
    }

    public func textJson(_ text: String) throws -> String {
        var copy = text
        return try withHandle { h in
            try copy.withUTF8 { buf in
                try takeJsonOrThrow(lexcount_v2_text(h, buf.baseAddress, buf.count))
            }
        }
    }

    public func estimateSampledJson(_ text: String, optionsJson: String? = nil) throws -> String {
        if let optionsJson { try checkNul(optionsJson, "optionsJson") }
        var copy = text
        return try withHandle { h in
            try copy.withUTF8 { buf in
                if let optionsJson {
                    return try optionsJson.withCString { opt in
                        try takeJsonOrThrow(lexcount_v2_estimate_sampled(h, buf.baseAddress, buf.count, opt))
                    }
                }
                return try takeJsonOrThrow(lexcount_v2_estimate_sampled(h, buf.baseAddress, buf.count, nil))
            }
        }
    }

    public func checkContextSampledJson(
        _ text: String,
        reservedOutput: UInt64 = 0,
        provisional: Bool = false,
        optionsJson: String? = nil
    ) throws -> String {
        if let optionsJson { try checkNul(optionsJson, "optionsJson") }
        var copy = text
        return try withHandle { h in
            try copy.withUTF8 { buf in
                if let optionsJson {
                    return try optionsJson.withCString { opt in
                        try takeJsonOrThrow(lexcount_v2_check_context_sampled(
                            h, buf.baseAddress, buf.count, reservedOutput, provisional ? 1 : 0, opt
                        ))
                    }
                }
                return try takeJsonOrThrow(lexcount_v2_check_context_sampled(
                    h, buf.baseAddress, buf.count, reservedOutput, provisional ? 1 : 0, nil
                ))
            }
        }
    }

    public func textBatch(_ texts: [String]) throws -> [UInt64] {
        var total = 0
        for s in texts {
            total += s.utf8.count
        }
        var joined: [UInt8] = []
        joined.reserveCapacity(total)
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

    public func mediaJson(data: Data, optionsJson: String) throws -> String {
        try checkNul(optionsJson, "optionsJson")
        return try withHandle { h in
            try optionsJson.withCString { opt in
                try data.withUnsafeBytes { buf in
                    let ptr = buf.count == 0 ? nil : buf.baseAddress
                    return try takeJsonOrThrow(lexcount_swift_media(h, ptr, buf.count, opt))
                }
            }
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

public final class CounterPool: @unchecked Sendable {
    private let lock: RWLock
    private var handle: OpaquePointer?

    public init(cache: String) throws {
        try ensureAbi()
        try checkNul(cache, "cache")
        self.lock = try RWLock()
        var raw: OpaquePointer?
        try cache.withCString { try checkStatus(lexcount_v2_pool_new($0, &raw)) }
        guard let opened = raw else { throw LexcountError("failed to open pool") }
        self.handle = opened
    }

    deinit { close() }

    public func close() {
        let h: OpaquePointer? = lock.write {
            let old = handle
            handle = nil
            return old
        }
        if let h {
            lexcount_v2_pool_close(h)
        }
    }

    private func withHandle<T>(_ body: (OpaquePointer) throws -> T) throws -> T {
        try withExtendedLifetime(self) {
            try lock.read {
                guard let h = handle else { throw LexcountError("closed pool") }
                return try body(h)
            }
        }
    }

    public func open(model: String, exactText: Bool = false) throws -> Counter {
        try checkNul(model, "model")
        let counterLock = try RWLock()
        return try withHandle { h in
            var raw: OpaquePointer?
            try model.withCString {
                try checkStatus(lexcount_v2_pool_open(h, $0, exactText ? 1 : 0, &raw))
            }
            guard let opened = raw else { throw LexcountError("failed to open pooled counter") }
            return Counter(lock: counterLock, handle: opened)
        }
    }

    public func len() throws -> Int {
        try withHandle { h in
            var out: Int = 0
            try checkStatus(lexcount_v2_pool_len(h, &out))
            return out
        }
    }

    public func preloadJson(_ modelsJson: String, exactText: Bool = false) throws {
        try checkNul(modelsJson, "modelsJson")
        try withHandle { h in
            try modelsJson.withCString {
                try checkStatus(lexcount_v2_pool_preload(h, $0, exactText ? 1 : 0))
            }
        }
    }

    public func evict(_ model: String) throws -> Bool {
        try checkNul(model, "model")
        return try withHandle { h in
            var evicted: UInt8 = 0
            try model.withCString {
                try checkStatus(lexcount_v2_pool_evict(h, $0, &evicted))
            }
            return evicted != 0
        }
    }

    public func clear() throws {
        try withHandle { h in
            try checkStatus(lexcount_v2_pool_clear(h))
        }
    }

    public func compareJson(_ optionsJson: String) throws -> String {
        try checkNul(optionsJson, "optionsJson")
        return try withHandle { h in
            try optionsJson.withCString { try takeJsonOrThrow(lexcount_v2_pool_compare(h, $0)) }
        }
    }
}
