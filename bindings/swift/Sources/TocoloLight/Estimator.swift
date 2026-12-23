import CTocoloLight

@inline(__always)
private func saturatingAdd(_ a: UInt64, _ b: UInt64) -> UInt64 {
    let (sum, overflow) = a.addingReportingOverflow(b)
    return overflow ? UInt64.max : sum
}

public enum Mode: Int32, Sendable {
    case balanced = 0
    case fast = 1
    case full = 2
    case tiny = 3
    case selective = 4
}

public enum LightError: Error {
    case unknownModel
    case incompatibleLibrary
    case familyMismatch
    case invalidPrefixCount
    case unsupportedMedia
    case invalidMedia
    case overflow
    case invalidArgument
}

public struct Message: Sendable {
    public let role: String
    public let content: String
    public let name: String?

    public init(role: String, content: String, name: String? = nil) {
        self.role = role
        self.content = content
        self.name = name
    }
}

public struct ToolOverhead: Equatable, Sendable {
    public let base: UInt32
    public let perTool: UInt32

    public init(base: UInt32, perTool: UInt32) {
        self.base = base
        self.perTool = perTool
    }
}

public struct Tool: Sendable {
    public let name: String
    public let description: String
    public let parametersJSON: String

    public init(name: String, description: String = "", parametersJSON: String = "") {
        self.name = name
        self.description = description
        self.parametersJSON = parametersJSON
    }
}

public struct FitPlan: Equatable, Sendable {
    public let keptLeading: Int
    public let dropStart: Int
    public let dropEnd: Int
    public let droppedCount: Int
    public let keptCount: Int
    public let totalTokens: UInt64

    public init(
        keptLeading: Int, dropStart: Int, dropEnd: Int,
        droppedCount: Int, keptCount: Int, totalTokens: UInt64
    ) {
        self.keptLeading = keptLeading
        self.dropStart = dropStart
        self.dropEnd = dropEnd
        self.droppedCount = droppedCount
        self.keptCount = keptCount
        self.totalTokens = totalTokens
    }
}

public enum SplitBoundary: Int32, Sendable {
    case char = 0
    case word = 1
    case line = 2
    case paragraph = 3
}

public struct TokenRange: Equatable, Sendable {
    public let low: UInt64
    public let median: UInt64
    public let high: UInt64
}

public func tokensRange(_ text: String, mode: Mode = .selective) throws -> TokenRange {
    guard tocolo_light_v1_abi_version() == 1 else { throw LightError.incompatibleLibrary }
    var text = text
    return try text.withUTF8 { bytes in
        var out = tocolo_light_token_range()
        let status = tocolo_light_v3_tokens_range_valid_utf8(
            mode.rawValue, bytes.baseAddress, bytes.count, &out)
        guard status == 0 else { throw LightError.incompatibleLibrary }
        return TokenRange(low: out.low, median: out.median, high: out.high)
    }
}

public func tokensRangeBatch(_ texts: [String], mode: Mode = .selective) throws -> [TokenRange] {
    guard tocolo_light_v1_abi_version() == 1 else { throw LightError.incompatibleLibrary }
    if texts.isEmpty { return [] }
    let tileCap = 256
    let maxCopy = 4096
    let maxBytes = 64 * 1024
    var out: [TokenRange] = []
    out.reserveCapacity(texts.count)
    var buf: [UInt8] = []
    buf.reserveCapacity(8192)
    var offsets: [Int] = []
    offsets.reserveCapacity(tileCap)
    var lens: [Int] = []
    lens.reserveCapacity(tileCap)
    var ptrs: [UnsafePointer<UInt8>?] = Array(repeating: nil, count: tileCap)
    var rawOut: [tocolo_light_token_range] = Array(repeating: tocolo_light_token_range(), count: tileCap)

    func flush() throws {
        let n = lens.count
        if n == 0 { return }
        let status: Int32 = buf.withUnsafeBufferPointer { bb in
            if let base = bb.baseAddress {
                for i in 0..<n {
                    ptrs[i] = lens[i] == 0 ? nil : base.advanced(by: offsets[i])
                }
            } else {
                for i in 0..<n { ptrs[i] = nil }
            }
            return tocolo_light_v3_tokens_range_batch_valid_utf8(
                mode.rawValue, &ptrs, &lens, n, &rawOut)
        }
        buf.removeAll(keepingCapacity: true)
        offsets.removeAll(keepingCapacity: true)
        lens.removeAll(keepingCapacity: true)
        guard status == 0 else { throw LightError.incompatibleLibrary }
        for i in 0..<n {
            out.append(TokenRange(low: rawOut[i].low, median: rawOut[i].median, high: rawOut[i].high))
        }
    }

    for text in texts {
        let byteLen = text.utf8.count
        if byteLen > maxCopy {
            try flush()
            out.append(try tokensRange(text, mode: mode))
            continue
        }
        if lens.count == tileCap || (!lens.isEmpty && buf.count + byteLen > maxBytes) {
            try flush()
        }
        offsets.append(buf.count)
        lens.append(byteLen)
        if byteLen > 0 {
            var s = text
            s.withUTF8 { bytes in buf.append(contentsOf: bytes) }
        }
    }
    try flush()
    return out
}

public struct ChatOverhead: Sendable, Equatable {
    public let perMessage: UInt32
    public let perName: UInt32
    public let replyPrimer: UInt32
}

public struct Estimate: Sendable {
    public let tokens: UInt64
    public let sampledBytes: Int
    public let totalBytes: Int
    public let family: String
    public let mode: Mode
    public let quality = "estimate"
    public let method = "tocolo-light-v3"
    public var sampled: Bool { sampledBytes < totalBytes }
}

/// Unified all-26 (+ universal) raw-text estimator (defaults to universal and .selective).
public struct Estimator: Sendable {
    private let id: Int32
    public let family: String
    public let mode: Mode

    public init(model: String = "universal", mode: Mode = .selective, strict: Bool = true) throws {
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

    public static func forModel(_ model: String, mode: Mode = .selective) throws -> Estimator {
        try Estimator(model: model, mode: mode, strict: false)
    }

    public func estimate(_ text: String) throws -> Estimate {
        var text = text
        return try text.withUTF8 { bytes in
            var result = tocolo_light_result()
            let status = tocolo_light_v3_estimate_valid_utf8(
                id, mode.rawValue, bytes.baseAddress, bytes.count, &result)
            guard status == 0 else { throw LightError.incompatibleLibrary }
            return Estimate(
                tokens: result.tokens, sampledBytes: Int(result.sampled_bytes),
                totalBytes: bytes.count, family: family, mode: mode)
        }
    }

    public func tokens(_ text: String) throws -> UInt64 {
        var text = text
        return try text.withUTF8 { bytes in
            var result = tocolo_light_result()
            let status = tocolo_light_v3_estimate_valid_utf8(
                id, mode.rawValue, bytes.baseAddress, bytes.count, &result)
            guard status == 0 else { throw LightError.incompatibleLibrary }
            return result.tokens
        }
    }

    public func fits(_ text: String, maxTokens: UInt64) throws -> Bool {
        if UInt64(text.utf8.count) <= maxTokens { return true }
        return try tokens(text) <= maxTokens
    }

    public func tokensBatch(_ texts: [String]) throws -> [UInt64] {
        if texts.isEmpty { return [] }
        // Direct zero-copy per-string C calls beat copy-packing in Swift (~1.5x faster
        // on mixed batches) because Swift's direct C FFI overhead is only ~1–2 ns.
        var out: [UInt64] = []
        out.reserveCapacity(texts.count)
        var result = tocolo_light_result()
        for text in texts {
            var s = text
            let status: Int32 = s.withUTF8 { bytes in
                tocolo_light_v3_estimate_valid_utf8(
                    id, mode.rawValue, bytes.baseAddress, bytes.count, &result)
            }
            guard status == 0 else { throw LightError.incompatibleLibrary }
            out.append(result.tokens)
        }
        return out
    }

    public func prefixWithinTokens(
        _ text: String, maxTokens: UInt64, boundary: SplitBoundary = .char
    ) throws -> Int {
        var text = text
        return try text.withUTF8 { bytes in
            var cut: UInt64 = 0
            let status = tocolo_light_v3_prefix_within_tokens_at_valid_utf8(
                id, bytes.baseAddress, bytes.count, maxTokens, boundary.rawValue, &cut)
            guard status == 0 else { throw LightError.incompatibleLibrary }
            return Int(cut)
        }
    }

    public func truncate(
        _ text: String, maxTokens: UInt64, boundary: SplitBoundary = .char
    ) throws -> String {
        let cut = try prefixWithinTokens(text, maxTokens: maxTokens, boundary: boundary)
        if cut >= text.utf8.count { return text }
        let idx = text.utf8.index(text.utf8.startIndex, offsetBy: cut)
        return String(text[..<idx])
    }

    public func chunks(
        _ text: String, maxTokens: UInt64, overlapTokens: UInt64 = 0, boundary: SplitBoundary = .char
    ) throws -> [String] {
        if maxTokens == 0 || text.isEmpty { return [] }
        let effOverlap = min(overlapTokens, maxTokens - 1)
        var copy = text
        return try copy.withUTF8 { bytes in
            guard let base = bytes.baseAddress else { return [] }
            let total = bytes.count
            var out: [String] = []
            var pos = 0
            while pos < total {
                let remLen = total - pos
                var rawCut: UInt64 = 0
                let status = tocolo_light_v3_prefix_within_tokens_at_valid_utf8(
                    id, base + pos, remLen, maxTokens, boundary.rawValue, &rawCut)
                guard status == 0 else { throw LightError.incompatibleLibrary }
                var cut = Int(rawCut)
                if cut == 0 {
                    let lead = bytes[pos]
                    cut = lead < 0x80 ? 1 : (lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4))
                    if cut > remLen { cut = remLen }
                }
                out.append(String(decoding: UnsafeBufferPointer(start: base + pos, count: cut), as: UTF8.self))
                if pos + cut >= total { break }
                var step = cut
                if effOverlap > 0 {
                    var rawStep: UInt64 = 0
                    let st2 = tocolo_light_v3_overlap_start_valid_utf8(
                        id, base + pos, cut, effOverlap, boundary.rawValue, &rawStep)
                    guard st2 == 0 else { throw LightError.incompatibleLibrary }
                    step = Int(rawStep)
                    if step == 0 {
                        let lead = bytes[pos]
                        step = lead < 0x80 ? 1 : (lead < 0xe0 ? 2 : (lead < 0xf0 ? 3 : 4))
                    }
                    if step > cut { step = cut }
                }
                pos += step
            }
            return out
        }
    }

    public func stream() -> Stream {
        Stream(id: id, family: family)
    }

    public func resume(_ prefix: String, knownTokens: UInt64) throws -> Stream {
        try Stream(id: id, family: family, prefix: prefix, knownTokens: knownTokens)
    }

    public func prepare(_ text: String) throws -> Fragment {
        try Fragment(id: id, family: family, text: text)
    }

    public func chatOverhead() -> ChatOverhead {
        var oh = tocolo_light_chat_overhead()
        _ = tocolo_light_v3_chat_overhead(id, &oh)
        return ChatOverhead(perMessage: oh.per_message, perName: oh.per_name, replyPrimer: oh.reply_primer)
    }

    private func roleTokens(_ role: String, cache: inout [String: UInt64]) throws -> UInt64 {
        // String equality uses Unicode canonical equivalence. The estimator
        // counts the original UTF-8 bytes, so only cache short ASCII roles.
        guard role.utf8.count <= 32, role.utf8.allSatisfy({ $0 < 128 }) else {
            return try tokens(role)
        }
        if let cached = cache[role] { return cached }
        let count = try tokens(role)
        if cache.count < 32 { cache[role] = count }
        return count
    }

    public func chatTokens(_ messages: [Message]) throws -> UInt64 {
        if messages.isEmpty { return 0 }
        let oh = chatOverhead()
        var roleCache: [String: UInt64] = [:]
        roleCache.reserveCapacity(4)
        var parts: [String] = []
        parts.reserveCapacity(messages.count)
        var total: UInt64 = UInt64(oh.replyPrimer)
        for msg in messages {
            let rt = try roleTokens(msg.role, cache: &roleCache)
            total = saturatingAdd(total, saturatingAdd(UInt64(oh.perMessage), rt))
            parts.append(msg.content)
            if let name = msg.name {
                total = saturatingAdd(total, UInt64(oh.perName))
                parts.append(name)
            }
        }
        for c in try tokensBatch(parts) {
            total = saturatingAdd(total, c)
        }
        return total
    }

    public func toolOverhead() -> ToolOverhead {
        var oh = tocolo_light_tool_overhead()
        _ = tocolo_light_v3_tool_overhead(id, &oh)
        return ToolOverhead(base: oh.base, perTool: oh.per_tool)
    }

    public func toolsTokens(_ tools: [Tool]) throws -> UInt64 {
        if tools.isEmpty { return 0 }
        let oh = toolOverhead()
        var parts: [String] = []
        parts.reserveCapacity(tools.count * 3)
        var total: UInt64 = UInt64(oh.base)
        for tool in tools {
            total = saturatingAdd(total, UInt64(oh.perTool))
            parts.append(tool.name)
            parts.append(tool.description)
            parts.append(tool.parametersJSON)
        }
        for c in try tokensBatch(parts) {
            total = saturatingAdd(total, c)
        }
        return total
    }

    public func fitMessages(_ messages: [Message], maxTokens: UInt64, keepLeading: Int = 1) throws -> FitPlan {
        guard keepLeading >= 0 else { throw LightError.invalidArgument }
        let n = messages.count
        if n == 0 {
            return FitPlan(
                keptLeading: 0, dropStart: 0, dropEnd: 0,
                droppedCount: 0, keptCount: 0, totalTokens: 0)
        }
        let oh = chatOverhead()
        var roleCache: [String: UInt64] = [:]
        roleCache.reserveCapacity(4)
        func msgCost(_ msg: Message) throws -> UInt64 {
            let rt = try roleTokens(msg.role, cache: &roleCache)
            var c = saturatingAdd(saturatingAdd(UInt64(oh.perMessage), rt), try tokens(msg.content))
            if let name = msg.name {
                c = saturatingAdd(c, saturatingAdd(UInt64(oh.perName), try tokens(name)))
            }
            return c
        }
        let pinned = min(max(keepLeading, 0), n)
        let primer = UInt64(oh.replyPrimer)
        var total: UInt64 = 0
        var keptLeading = 0
        for i in 0..<pinned {
            let cost = try msgCost(messages[i])
            let base = keptLeading == 0 ? primer : total
            let (next, overflow) = base.addingReportingOverflow(cost)
            if overflow || next > maxTokens { break }
            total = next
            keptLeading += 1
        }
        var dropEnd = n
        if keptLeading == pinned {
            var idx = n
            while idx > pinned {
                idx -= 1
                let cost = try msgCost(messages[idx])
                let base = total == 0 ? primer : total
                let (next, overflow) = base.addingReportingOverflow(cost)
                if overflow || next > maxTokens { break }
                total = next
                dropEnd = idx
            }
        }
        let dropStart = keptLeading
        let dropped = dropEnd - dropStart
        return FitPlan(
            keptLeading: keptLeading, dropStart: dropStart, dropEnd: dropEnd,
            droppedCount: dropped, keptCount: n - dropped, totalTokens: total)
    }
}

/// 40-byte stack-allocated streaming counter matching `.full` bit-for-bit.
/// Value copy gives an instant checkpoint.
public struct Stream: Sendable {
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
        let est = try Estimator(model: model, mode: .full, strict: strict)
        self = est.stream()
    }

    public static func resume(
        _ prefix: String, knownTokens: UInt64, model: String = "universal", strict: Bool = true
    ) throws -> Stream {
        let est = try Estimator(model: model, mode: .full, strict: strict)
        return try est.resume(prefix, knownTokens: knownTokens)
    }

    @discardableResult
    public mutating func push(_ chunk: String) throws -> UInt64 {
        var chunk = chunk
        return try chunk.withUTF8 { bytes in
            var out: UInt64 = 0
            let status = tocolo_light_v3_stream_push_valid_utf8(
                &state, bytes.baseAddress, bytes.count, &out)
            if status == Int32(TOCOLO_LIGHT_INVALID_BUFFER) { throw LightError.overflow }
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

/// 64-byte stack-allocated associative fragment monoid for O(1) prompt splicing.
public struct Fragment: Sendable {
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
        let est = try Estimator(model: model, mode: .full, strict: strict)
        self = try est.prepare(text)
    }

    public func join(_ other: Fragment) throws -> Fragment {
        var left = state
        var right = other.state
        var out = tocolo_light_v3_fragment()
        let status = tocolo_light_v3_fragment_join(&left, &right, &out)
        if status == Int32(TOCOLO_LIGHT_UNKNOWN_FAMILY) { throw LightError.familyMismatch }
        if status == Int32(TOCOLO_LIGHT_INVALID_BUFFER) { throw LightError.overflow }
        guard status == 0 else { throw LightError.incompatibleLibrary }
        return Fragment(id: id, family: family, state: out)
    }

    public func splice(_ insert: String, suffix: Fragment) throws -> UInt64 {
        guard id == suffix.id else { throw LightError.familyMismatch }
        let mid = try Fragment(id: id, family: family, text: insert)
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

public enum V1Mode: Int32, Sendable {
    case balanced = 0
    case fast = 1
    case full = 2
    case tiny = 3
}

public struct V1Estimate: Sendable {
    public let tokens: UInt64
    public let sampledBytes: Int
    public let totalBytes: Int
    public let family: String
    public let mode: V1Mode
    public let quality = "estimate"
    public let method = "tocolo-light-v1"
    public var sampled: Bool { sampledBytes < totalBytes }
}

/// Legacy first-generation (tocolo-light-v1) estimator.
public struct V1Estimator: Sendable {
    private let id: Int32
    public let family: String
    public let mode: V1Mode

    public init(model: String = "o200k", mode: V1Mode = .balanced) throws {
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

    public func estimate(_ text: String) throws -> V1Estimate {
        var text = text
        return try text.withUTF8 { bytes in
            var result = tocolo_light_result()
            let status = tocolo_light_v1_estimate_valid_utf8(
                id, mode.rawValue, bytes.baseAddress, bytes.count, &result)
            guard status == 0 else { throw LightError.incompatibleLibrary }
            return V1Estimate(
                tokens: result.tokens, sampledBytes: Int(result.sampled_bytes),
                totalBytes: bytes.count, family: family, mode: mode)
        }
    }

    public func tokens(_ text: String) throws -> UInt64 {
        try estimate(text).tokens
    }
}

public enum Detail: Int32, Sendable {
    case auto = 0
    case low = 1
    case medium = 2
    case high = 3
    case original = 4
}

public struct MediaCounts: Sendable, Equatable {
    public let image: UInt64
    public let audio: UInt64
    public let video: UInt64
    public let clippedAudio: Bool
    public var total: UInt64 { saturatingAdd(saturatingAdd(image, audio), video) }
}

/// Zero-allocation metadata-only multimodal token estimator.
public struct MediaEstimator: Sendable {
    private let id: Int32
    public let profile: String

    public init(model: String) throws {
        guard tocolo_light_v1_abi_version() == 1 else { throw LightError.incompatibleLibrary }
        var model = model
        let resolved = model.withUTF8 { tocolo_light_media_resolve($0.baseAddress, $0.count) }
        guard resolved >= 0, let name = tocolo_light_media_profile_name(resolved) else {
            throw LightError.unsupportedMedia
        }
        id = resolved
        profile = String(cString: name)
    }

    private func map(_ status: Int32, _ out: tocolo_light_media_counts) throws -> MediaCounts {
        if status == Int32(TOCOLO_LIGHT_MEDIA_OVERFLOW) { throw LightError.overflow }
        if status == Int32(TOCOLO_LIGHT_MEDIA_INVALID) { throw LightError.invalidMedia }
        guard status == 0 else { throw LightError.unsupportedMedia }
        return MediaCounts(
            image: out.image, audio: out.audio, video: out.video,
            clippedAudio: out.clipped_audio != 0)
    }

    public func image(width: UInt32, height: UInt32, detail: Detail = .auto) throws -> MediaCounts {
        var out = tocolo_light_media_counts()
        let status = tocolo_light_media_image(id, width, height, detail.rawValue, &out)
        return try map(status, out)
    }

    public func audio(frames: UInt64, rate: UInt32) throws -> MediaCounts {
        var out = tocolo_light_media_counts()
        let status = tocolo_light_media_audio(id, frames, rate, &out)
        return try map(status, out)
    }

    public func video(
        width: UInt32, height: UInt32, millis: UInt64,
        detail: Detail = .auto, soundtrack: Bool = false
    ) throws -> MediaCounts {
        var out = tocolo_light_media_counts()
        let status = tocolo_light_media_video(
            id, width, height, detail.rawValue, millis, soundtrack ? 1 : 0, &out)
        return try map(status, out)
    }
}
