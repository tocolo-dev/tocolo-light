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
