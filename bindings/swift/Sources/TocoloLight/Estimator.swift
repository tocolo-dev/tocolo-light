import CTocoloLight

public enum Mode: Int32, Sendable {
    case balanced = 0
    case fast = 1
    case full = 2
    case tiny = 3
}

public enum LightError: Error {
    case unknownModel
    case incompatibleLibrary
    case familyMismatch
    case invalidPrefixCount
}

public struct Estimate: Sendable {
    public let tokens: UInt64
    public let sampledBytes: Int
    public let totalBytes: Int
    public let family: String
    public let mode: Mode
    public let quality = "estimate"
    public let method = "tocolo-light-v1"
    public var sampled: Bool { sampledBytes < totalBytes }
}

/// Reusable estimator for raw text. All modes are approximate.
public struct Estimator: Sendable {
    private let id: Int32
    public let family: String
    public let mode: Mode

    public init(model: String = "o200k", mode: Mode = .balanced) throws {
        guard tocolo_light_v1_abi_version() == 1 else { throw LightError.incompatibleLibrary }
        var model = model
        let resolved = model.withUTF8 { tocolo_light_v1_resolve($0.baseAddress, $0.count) }
        guard resolved >= 0, let name = tocolo_light_v1_family_name(resolved) else {
            throw LightError.unknownModel
        }
        id = resolved
        self.mode = mode
        family = String(cString: name)
    }

    public func estimate(_ text: String) throws -> Estimate {
        var text = text
        return try text.withUTF8 { bytes in
            var result = tocolo_light_result()
            // String.withUTF8 guarantees validity and keeps the buffer alive.
            let status = tocolo_light_v1_estimate_valid_utf8(
                id, mode.rawValue, bytes.baseAddress, bytes.count, &result)
            guard status == 0 else { throw LightError.incompatibleLibrary }
            return Estimate(
                tokens: result.tokens, sampledBytes: Int(result.sampled_bytes),
                totalBytes: bytes.count, family: family, mode: mode)
        }
    }

    public func tokens(_ text: String) throws -> UInt64 {
        try estimate(text).tokens
    }
}

public enum V3Mode: Int32, Sendable {
    case balanced = 0
    case fast = 1
    case full = 2
    case tiny = 3
    case selective = 4
}

public struct V3Estimate: Sendable {
    public let tokens: UInt64
    public let sampledBytes: Int
    public let totalBytes: Int
    public let family: String
    public let mode: V3Mode
    public let quality = "estimate"
    public let method = "tocolo-light-v3"
    public var sampled: Bool { sampledBytes < totalBytes }
}

/// Unified all-26 (+ universal) v3 estimator (defaults to universal and .selective).
public struct V3Estimator: Sendable {
    private let id: Int32
    public let family: String
    public let mode: V3Mode

    public init(model: String = "universal", mode: V3Mode = .selective, strict: Bool = true) throws {
        guard tocolo_light_v1_abi_version() == 1 else { throw LightError.incompatibleLibrary }
        var model = model
        let resolved = model.withUTF8 { bytes in
            strict ? tocolo_light_v3_resolve(bytes.baseAddress, bytes.count)
                   : tocolo_light_v3_resolve_loose(bytes.baseAddress, bytes.count)
        }
        guard resolved >= 0, let name = tocolo_light_v3_profile_name(resolved) else {
            throw LightError.unknownModel
        }
        id = resolved
        self.mode = mode
        family = String(cString: name)
    }

    public static func forModel(_ model: String, mode: V3Mode = .selective) throws -> V3Estimator {
        try V3Estimator(model: model, mode: mode, strict: false)
    }

    public func estimate(_ text: String) throws -> V3Estimate {
        var text = text
        return try text.withUTF8 { bytes in
            var result = tocolo_light_result()
            let status = tocolo_light_v3_estimate_valid_utf8(
                id, mode.rawValue, bytes.baseAddress, bytes.count, &result)
            guard status == 0 else { throw LightError.incompatibleLibrary }
            return V3Estimate(
                tokens: result.tokens, sampledBytes: Int(result.sampled_bytes),
                totalBytes: bytes.count, family: family, mode: mode)
        }
    }

    public func tokens(_ text: String) throws -> UInt64 {
        try estimate(text).tokens
    }

    public func fits(_ text: String, maxTokens: UInt64) throws -> Bool {
        if UInt64(text.utf8.count) <= maxTokens { return true }
        return try tokens(text) <= maxTokens
    }

    public func prefixWithinTokens(_ text: String, maxTokens: UInt64) throws -> Int {
        var text = text
        return try text.withUTF8 { bytes in
            var cut: UInt64 = 0
            let status = tocolo_light_v3_prefix_within_tokens_valid_utf8(
                id, bytes.baseAddress, bytes.count, maxTokens, &cut)
            guard status == 0 else { throw LightError.incompatibleLibrary }
            return Int(cut)
        }
    }

    public func truncate(_ text: String, maxTokens: UInt64) throws -> String {
        let cut = try prefixWithinTokens(text, maxTokens: maxTokens)
        if cut >= text.utf8.count { return text }
        let idx = text.utf8.index(text.utf8.startIndex, offsetBy: cut)
        return String(text[..<idx])
    }

    public func stream() -> V3Stream {
        V3Stream(id: id, family: family)
    }

    public func resume(_ prefix: String, knownTokens: UInt64) throws -> V3Stream {
        try V3Stream(id: id, family: family, prefix: prefix, knownTokens: knownTokens)
    }

    public func prepare(_ text: String) throws -> V3Fragment {
        try V3Fragment(id: id, family: family, text: text)
    }
}

/// 40-byte stack-allocated streaming v3 counter matching `.full` bit-for-bit.
/// Value copy gives an instant checkpoint.
public struct V3Stream: Sendable {
    private var state = tocolo_light_v3_stream()
    public let family: String

    fileprivate init(id: Int32, family: String) {
        self.family = family
        _ = tocolo_light_v3_stream_init(id, &state)
    }

    fileprivate init(id: Int32, family: String, prefix: String, knownTokens: UInt64) throws {
        self.family = family
        var prefix = prefix
        try prefix.withUTF8 { bytes in
            let status = tocolo_light_v3_stream_resume_valid_utf8(
                id, bytes.baseAddress, bytes.count, knownTokens, &state)
            guard status == 0 else { throw LightError.invalidPrefixCount }
        }
    }

    public init(model: String = "universal", strict: Bool = true) throws {
        let est = try V3Estimator(model: model, mode: .full, strict: strict)
        self = est.stream()
    }

    public static func resume(
        _ prefix: String, knownTokens: UInt64, model: String = "universal", strict: Bool = true
    ) throws -> V3Stream {
        let est = try V3Estimator(model: model, mode: .full, strict: strict)
        return try est.resume(prefix, knownTokens: knownTokens)
    }

    @discardableResult
    public mutating func push(_ chunk: String) throws -> UInt64 {
        var chunk = chunk
        return try chunk.withUTF8 { bytes in
            var out: UInt64 = 0
            let status = tocolo_light_v3_stream_push_valid_utf8(
                &state, bytes.baseAddress, bytes.count, &out)
            guard status == 0 else { throw LightError.incompatibleLibrary }
            return out
        }
    }

    public func tokens() throws -> UInt64 {
        var copy = state
        var out: UInt64 = 0
        guard tocolo_light_v3_stream_tokens(&copy, &out) == 0 else {
            throw LightError.incompatibleLibrary
        }
        return out
    }
}

/// 64-byte stack-allocated associative v3 fragment monoid for O(1) prompt splicing.
public struct V3Fragment: Sendable {
    private var state = tocolo_light_v3_fragment()
    private let id: Int32
    public let family: String

    fileprivate init(id: Int32, family: String, text: String) throws {
        self.id = id
        self.family = family
        var text = text
        try text.withUTF8 { bytes in
            let status = tocolo_light_v3_fragment_prepare_valid_utf8(
                id, bytes.baseAddress, bytes.count, &state)
            guard status == 0 else { throw LightError.incompatibleLibrary }
        }
    }

    private init(id: Int32, family: String, state: tocolo_light_v3_fragment) {
        self.id = id
        self.family = family
        self.state = state
    }

    public init(_ text: String, model: String = "universal", strict: Bool = true) throws {
        let est = try V3Estimator(model: model, mode: .full, strict: strict)
        self = try est.prepare(text)
    }

    public func join(_ other: V3Fragment) throws -> V3Fragment {
        var left = state
        var right = other.state
        var out = tocolo_light_v3_fragment()
        let status = tocolo_light_v3_fragment_join(&left, &right, &out)
        if status == -1 { throw LightError.familyMismatch }
        guard status == 0 else { throw LightError.incompatibleLibrary }
        return V3Fragment(id: id, family: family, state: out)
    }

    public func splice(_ insert: String, suffix: V3Fragment) throws -> UInt64 {
        let mid = try V3Fragment(id: id, family: family, text: insert)
        return try join(mid).join(suffix).tokens()
    }

    public func tokens() throws -> UInt64 {
        var copy = state
        var out: UInt64 = 0
        guard tocolo_light_v3_fragment_tokens(&copy, &out) == 0 else {
            throw LightError.incompatibleLibrary
        }
        return out
    }

    public func averagedTokens() throws -> UInt64 {
        var copy = state
        var out: UInt64 = 0
        guard tocolo_light_v3_fragment_averaged_tokens(&copy, &out) == 0 else {
            throw LightError.incompatibleLibrary
        }
        return out
    }
}
