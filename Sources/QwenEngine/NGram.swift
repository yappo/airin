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

