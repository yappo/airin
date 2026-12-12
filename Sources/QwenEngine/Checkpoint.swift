import Darwin
import Foundation
import Metal
import CryptoKit

public struct EngineError: LocalizedError, CustomStringConvertible {
    public let description: String
    public init(_ description: String) { self.description = description }
    public var errorDescription: String? { description }
}

struct TensorSpec: Decodable {
    let dtype: String
    let shape: [Int]
    let data_offsets: [Int]
}

// Read-only file mapping, released after the final Metal buffer and reader let go.
final class MappedShard: @unchecked Sendable {
    let base: UnsafeMutableRawPointer
    let size: Int
    let start: Int
    let specs: [String: TensorSpec]

    init(_ url: URL) throws {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else { throw EngineError("Missing shard: \(url.lastPathComponent)") }
        defer { close(fd) }
        var st = stat()
        guard fstat(fd, &st) == 0, st.st_size >= 8,
              let ptr = mmap(nil, Int(st.st_size), PROT_READ, MAP_SHARED, fd, 0),
              ptr != MAP_FAILED else { throw EngineError("Cannot map \(url.path)") }
        let bytes = Int(st.st_size)
        do {
            let n = ptr.loadUnaligned(as: UInt64.self).littleEndian
            guard n > 0, n <= UInt64(min(bytes - 8, 100_000_000)) else {
                throw EngineError("Invalid safetensors header length in \(url.lastPathComponent)")
            }
            let header = Data(bytes: ptr + 8, count: Int(n))
            let object = try JSONDecoder().decode(Header.self, from: header)
            start = Int(n) + 8
            for (name, spec) in object.specs {
                let widths = ["U32": 4, "BF16": 2, "I64": 8, "F32": 4, "F16": 2, "I32": 4]
                guard var count = widths[spec.dtype], spec.data_offsets.count == 2 else {
                    throw EngineError("Unsupported tensor \(name): \(spec.dtype)")
                }
                for d in spec.shape {
                    let (next, overflow) = count.multipliedReportingOverflow(by: d)
                    guard d >= 0, !overflow else { throw EngineError("Invalid shape: \(name)") }
                    count = next
                }
                let lo = spec.data_offsets[0], hi = spec.data_offsets[1]
                guard lo >= 0, hi >= lo, hi <= bytes - start, hi - lo == count else {
                    throw EngineError("Invalid safetensors bounds: \(name)")
                }
            }
            specs = object.specs
        } catch {
            munmap(ptr, bytes)
            throw error
        }
        base = ptr
        size = bytes
    }
    deinit { munmap(base, size) }

    private struct Header: Decodable {
        let specs: [String: TensorSpec]
        private struct Key: CodingKey {
            let stringValue: String
            init?(stringValue: String) { self.stringValue = stringValue }
            var intValue: Int? { nil }
            init?(intValue: Int) { return nil }
        }
        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: Key.self)
            var values: [String: TensorSpec] = [:]
            for key in container.allKeys where key.stringValue != "__metadata__" {
                values[key.stringValue] = try container.decode(TensorSpec.self, forKey: key)
            }
            specs = values
        }
    }
}

struct Tensor {
    let shard: MappedShard
    let spec: TensorSpec
    var address: UnsafeMutableRawPointer { shard.base + shard.start + spec.data_offsets[0] }
    var byteCount: Int { spec.data_offsets[1] - spec.data_offsets[0] }
}

struct Quantization { let bits: Int; let group: Int }

struct ModelManifest: Decodable {
    struct File: Decodable {
        let name: String
        let bytes: Int
        let sha256: String?
        let git_blob: String?
    }
    let revision: String
    let files: [File]

    static func bundled() throws -> Self {
        guard let url = Bundle.module.url(forResource:"model-manifest",withExtension:"json") else {
            throw EngineError("The application is missing its model manifest")
        }
        return try JSONDecoder().decode(Self.self,from:Data(contentsOf:url))
    }

    /// Packaging verifies every shard's SHA-256. At launch verify the
    /// inference configuration and vocabulary, then check each shard's size
    /// without forcing 35 GB of weights into the file cache.
    func checkForInference(in directory: URL) throws {
        let metadata: Set<String> = ["config.json", "tokenizer_config.json", "tiktoken.model", "model.safetensors.index.json"]
        for entry in files where metadata.contains(entry.name) || entry.name.hasSuffix(".safetensors") {
            let url = directory.appendingPathComponent(entry.name).resolvingSymlinksInPath()
            let info = try url.resourceValues(forKeys:[.fileSizeKey])
            guard info.fileSize == entry.bytes else { throw EngineError("Incomplete model file: " + entry.name) }
            guard metadata.contains(entry.name) else { continue }
            let data = try Data(contentsOf:url)
            let matches: Bool
            if let expected = entry.git_blob {
                var hash = Insecure.SHA1()
                hash.update(data:Data("blob \(data.count)\0".utf8))
                hash.update(data:data)
                matches = hash.finalize().map { String(format:"%02x",$0) }.joined() == expected
            } else {
                matches = SHA256.hash(data:data).map { String(format:"%02x",$0) }.joined() == entry.sha256
            }
            guard matches else { throw EngineError("The selected model differs from revision \(revision): \(entry.name)") }
        }
    }
}

func roundedBF16(_ x: Float) -> Float {
    let bits = x.bitPattern
    return Float(bitPattern: (bits &+ 0x7fff &+ ((bits >> 16) & 1)) & 0xffff0000)
}

final class Checkpoint {
    let directory: URL
    let index: [String: String]
    let maximumPositions: Int?
    private let config: [String: Any]
    private var shards: [String: MappedShard] = [:]
    private var resolved: [String: Tensor] = [:]

    init(_ directory: URL) throws {
        self.directory = directory
        struct Index: Decodable { let weight_map: [String: String] }
        index = try JSONDecoder().decode(Index.self, from: Data(contentsOf: directory.appendingPathComponent("model.safetensors.index.json"))).weight_map
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let text = json["text_config"] as? [String: Any],
              json["model_type"] as? String == "qwen4_moe",
              text["hidden_size"] as? Int == 2048, text["num_hidden_layers"] as? Int == 40,
              let quant = json["quantization"] as? [String: Any] else {
            throw EngineError("Expected Qwen4-35B-A3B oQ4e-mtp")
        }
        config = quant
        maximumPositions = text["max_position_embeddings"] as? Int
    }
    // Estimate the weights needed for a long, fully mapped conversation.
    // The vision tower is unused. Both embedding tables are read a row
    // at a time on the CPU. The runtime guard also checks actual allocations.
    func mappedTextBytes() throws -> Int {
        var bytes = 0
        for name in index.keys {
            guard name.hasPrefix("language_model.") || name.hasPrefix("mtp."),
                  !name.hasPrefix(QwenDecoder.root + ".embed_tokens."),
                  !name.hasPrefix(QwenDecoder.ple + ".ple_embedding.") else { continue }
            let size = try tensor(name).byteCount
            let (next, overflow) = bytes.addingReportingOverflow(size)
            guard !overflow else { throw EngineError("Text weight size overflow") }
            bytes = next
        }
        return bytes
    }

    func tensor(_ name: String) throws -> Tensor {
        if let tensor = resolved[name] { return tensor }
        guard let file = index[name], URL(fileURLWithPath: file).lastPathComponent == file else { throw EngineError("Missing tensor \(name)") }
        let shard: MappedShard
        if let cached = shards[file] { shard = cached }
        else { shard = try MappedShard(directory.appendingPathComponent(file)); shards[file] = shard }
        guard let spec = shard.specs[name] else { throw EngineError("Index mismatch: \(name)") }
        let tensor = Tensor(shard: shard, spec: spec)
        resolved[name] = tensor
        return tensor
    }
    func quantization(_ name: String) throws -> Quantization {
        let q = config[name] as? [String: Any] ?? config
        guard q["mode"] as? String == "affine", let bits = q["bits"] as? Int,
              [4, 6, 8].contains(bits), let group = q["group_size"] as? Int, [32,64,128].contains(group) else {
            throw EngineError("Unsupported quantization: \(name)")
        }
        return Quantization(bits: bits, group: group)
    }
    func vector(_ name: String) throws -> [Int64] {
        let t = try tensor(name)
        guard t.spec.dtype == "I64", t.spec.shape.count == 1 else { throw EngineError("Expected I64 vector: \(name)") }
        return (0..<t.spec.shape[0]).map { t.address.loadUnaligned(fromByteOffset: $0 * 8, as: Int64.self) }
    }
    func row(_ name: String, _ row: Int) throws -> [Float] {
        let w = try tensor(name + ".weight"), s = try tensor(name + ".scales"), b = try tensor(name + ".biases")
        let q = try quantization(name)
        guard w.spec.dtype == "U32", s.spec.dtype == "BF16", b.spec.dtype == "BF16",
              w.spec.shape.count == 2, s.spec.shape.count == 2, s.spec.shape == b.spec.shape,
              w.spec.shape[0] == s.spec.shape[0], row >= 0, row < w.spec.shape[0],
              w.spec.shape[1] * 32 == s.spec.shape[1] * q.group * q.bits else { throw EngineError("Invalid row in \(name)") }
        let bytes = w.address + row * w.spec.shape[1] * 4
        let count = s.spec.shape[1] * q.group
        return (0..<count).map { col in
            let bit = col * q.bits
            let off = bit / 8, shift = bit % 8
            var word = Int(bytes.load(fromByteOffset: off, as: UInt8.self))
            if shift + q.bits > 8 { word |= Int(bytes.load(fromByteOffset: off + 1, as: UInt8.self)) << 8 }
            let x = (word >> shift) & ((1 << q.bits) - 1)
            let offset = (row * s.spec.shape[1] + col / q.group) * 2
            func bf(_ t: Tensor) -> Float { Float(bitPattern: UInt32(t.address.loadUnaligned(fromByteOffset: offset, as: UInt16.self)) << 16) }
            return roundedBF16(Float(x) * bf(s) + bf(b))
        }
    }
}

