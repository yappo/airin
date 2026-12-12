import Foundation

struct NGramHash {
    let multipliers: [Int64]
    let sizes: [Int64]
    let offsets: [Int64]

    init(_ weights: Checkpoint) throws {
        let layer = QwenDecoder.ple + ".ple_embedding."
        multipliers = try weights.vector(layer + "layer_multipliers")
        sizes = try weights.vector(layer + "ngram_heads_vocab_sizes")
        offsets = try weights.vector(layer + "ngram_heads_offsets")
        guard multipliers.count == 3, sizes.count == 16, offsets.count == 16,
              sizes.allSatisfy({ $0 > 0 }), offsets.allSatisfy({ $0 >= 0 }) else { throw EngineError("Invalid PLE hash constants") }
    }

    func rows(token: Int, previous: [Int]) -> [Int] {
        let eos = 248044
        let bigram = (Int64(token) &* multipliers[0]) ^ (Int64(previous[1]) &* multipliers[1])
        let trigram = bigram ^ (Int64(previous[1] == eos ? eos : previous[0]) &* multipliers[2])
        return sizes.indices.map { head in
            let hash = head < 8 ? bigram : trigram
            return Int(offsets[head] + ((hash % sizes[head] + sizes[head]) % sizes[head]))
        }
    }
}

/// The checkpoint keeps the packed weight, scale and bias of each n-gram
/// in separate regions of a large file. Resolve their metadata once, on
/// the decoder thread. Workers only read immutable, file-backed tensors.
struct NGramEmbedding: Sendable {
    private struct Table: Sendable {
        let weight, scales, biases: Tensor
        let count: Int

        init(_ checkpoint: Checkpoint, _ name: String) throws {
            weight = try checkpoint.tensor(name + ".weight")
            scales = try checkpoint.tensor(name + ".scales")
            biases = try checkpoint.tensor(name + ".biases")
            let q = try checkpoint.quantization(name)
            count = weight.spec.shape.first ?? 0
            guard q.bits == 4, q.group == 32, count > 0,
                  weight.spec.dtype == "U32", weight.spec.shape == [count,16],
                  scales.spec.dtype == "BF16", scales.spec.shape == [count,4],
                  biases.spec.dtype == "BF16", biases.spec.shape == [count,4] else {
                throw EngineError("Invalid packed n-gram table: " + name)
            }
        }

        func read(_ row: Int, multiplier: Float, into target: UnsafeMutablePointer<Float>) {
            let packed = weight.address + row * 64
            let scale = scales.address + row * 8, bias = biases.address + row * 8
            for group in 0..<4 {
                let a = Float(bitPattern: UInt32(scale.loadUnaligned(fromByteOffset: group * 2, as: UInt16.self)) << 16)
                let b = Float(bitPattern: UInt32(bias.loadUnaligned(fromByteOffset: group * 2, as: UInt16.self)) << 16)
                for word in group*4..<group*4+4 {
                    var u = packed.loadUnaligned(fromByteOffset: word * 4, as: UInt32.self)
                    for i in 0..<8 {
                        // Match Checkpoint.row and the separate PLE multiplication.
                        let value = roundedBF16(Float(u & 15) * a + b)
                        target[word * 8 + i] = roundedBF16(value * multiplier)
                        u >>= 4
                    }
                }
            }
        }
    }

    private let hash: NGramHash
    private let multiplier: Float
    private let tables: [Table]
    private let stride: Int

    init(_ weights: Checkpoint) throws {
        let prefix = QwenDecoder.ple + ".ple_embedding.ngram_embedding."
        hash = try NGramHash(weights)
        let scale = try weights.tensor(prefix + "weight_scale")
        guard scale.spec.dtype == "BF16", scale.spec.shape == [1] else { throw EngineError("Invalid PLE weight scale") }
        multiplier = Float(bitPattern: UInt32(scale.address.loadUnaligned(as: UInt16.self)) << 16)
        let shards = prefix + "shards."
        let n = weights.index.keys.filter { $0.hasPrefix(shards) && $0.hasSuffix(".weight") }.count
        let list = try (0..<n).map { try Table(weights, shards + String($0)) }
        guard let width = list.first?.count, let tail = list.last?.count, tail <= width,
              list.dropLast().allSatisfy({ $0.count == width }) else {
            throw EngineError("Inconsistent n-gram table lengths")
        }
        let total = width * (n - 1) + tail
        for i in hash.sizes.indices {
            guard hash.offsets[i] < total, hash.sizes[i] <= total - Int(hash.offsets[i]) else {
                throw EngineError("N-gram hash exceeds the embedding table")
            }
        }
        tables = list
        stride = width
    }

    // Each worker owns a different 128-float region. The decoder joins the
    // whole job before submitting any command that reads the destination.
    private struct Destination: @unchecked Sendable {
        let buffer: Slice
    }

    func read(_ tokens: ArraySlice<Int>, previous: [Int], into output: Slice, overlap: Bool) -> DispatchWorkItem? {
        precondition(output.buffer.length - output.offset >= tokens.count * 2048 * MemoryLayout<Float>.stride)
        let destination = Destination(buffer: output)
        let work = DispatchWorkItem {
            var history = previous, indices = [Int]()
            indices.reserveCapacity(tokens.count * 16)
            for token in tokens {
                indices += hash.rows(token: token, previous: history)
                history = [history[1],token]
            }
            let rows = indices
            DispatchQueue.concurrentPerform(iterations: rows.count) { i in
                let row = rows[i]
                let target = destination.buffer.pointer.assumingMemoryBound(to: Float.self) + i * 128
                tables[row / stride].read(row % stride, multiplier: multiplier, into: target)
            }
        }
        if overlap {
            DispatchQueue.global(qos: .userInitiated).async(execute: work)
            return work
        }
        work.perform()
        return nil
    }
}

