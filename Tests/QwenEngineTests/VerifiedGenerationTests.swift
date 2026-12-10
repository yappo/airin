import Foundation
import Testing
@testable import QwenEngine

@Test func bundledDraftSuccessorsContainDistinctOrdinaryTokenIDs() {
    let rows = NativeDraft.swiftSuccessors
    #expect(rows.count == 4096)
    #expect(rows.keys.allSatisfy { (0..<248044).contains($0) })
    #expect(rows.values.allSatisfy {
        !$0.isEmpty && $0.count <= NativeDraft.maxSuccessors && Set($0).count == $0.count
    })
}

@Test func vocabularyScanPreservesFiniteScoresAndTokenOrder() {
    let special: [Float] = [.nan, .infinity, -.infinity, -0.0, 0.0, 1, 1, 3, 2]
    let values = (0..<156).map { special[($0 * 7 + $0 / 13) % special.count] }
    for start in 0..<16 {
        for count in [0, 1, 15, 16, 17, 20, 31, 32, 33, 128] {
            let slice = values[start..<start+count]
            let expected = slice.enumerated().filter { $0.element.isFinite }.sorted {
                $0.element == $1.element ? $0.offset < $1.offset : $0.element > $1.element
            }.prefix(20)
            let actual = CodingAgent.topCandidates(slice)
            #expect(actual.map { $0.0 } == expected.map(\.offset))
            #expect(actual.map { $0.1.bitPattern } == expected.map { $0.element.bitPattern })
        }
    }
}

@Test func tokenNoiseIsIndependentOfDraftRanks() {
    #expect(RaceSampler.word(0,key:0) == 0xca00a0459843d731)
    var counts = [0,0,0]
    for key in UInt64(0)..<10_000 {
        let chosen = RaceSampler.draw([0,1,2],[1,2,7],count:3,key:key)
        counts[chosen] += 1
        #expect(chosen == RaceSampler.draw([2,0,1],[7,1,2],count:3,key:key))
    }
    for (actual,expected) in zip(counts,[1000,2000,7000]) {
        #expect(abs(actual-expected) < 160)
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"] != nil))
func discardedDraftLeavesTheNextTargetDistributionIntact() throws {
    let path = try #require(ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"])
    let model = try QwenDecoder(directory:URL(fileURLWithPath:path),contextLength:8192,expertWeightMode:.mapped)
    let prefix = [9707,11,1917,17,101,5,71,83,13]
    let block = [42,1,80,17,31,97,2,0]
    for accepted in [1,3,7,8] {
        model.reset()
        _ = try model.prefill(prefix[...],logits:false)
        for id in block.prefix(accepted) { _ = try model.step(id,logits:false) }
        let reference = try model.step(54)
        model.reset()
        _ = try model.prefill(prefix[...],logits:false)
        try model.beginVerification(length:block.count)
        _ = try model.prefillChunk(block[...],logits:true,allScores:true)
        try model.commitVerification(Array(block.prefix(accepted)),of:block.count)
        let recovered = try model.step(54)
        let same = reference.withUnsafeBytes { a in recovered.withUnsafeBytes { b in
            a.elementsEqual(b)
        }}
        #expect(same)
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"] != nil))
func repeatedDraftRejectionsAcrossConvolutionWrapsPreserveScores() throws {
    let path = try #require(ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"])
    let model = try QwenDecoder(directory: URL(fileURLWithPath: path), contextLength: 8192, expertWeightMode: .mapped)
    let prefix = Array(101...120)
    // The early partial commits accumulate enough accepted positions to
    // exhaust the update log. Also exercise a full commit between rejections.
    let acceptedCounts = [1, 2, 7, 3, 1, 8, 4, 1, 7]
    let accepted = acceptedCounts.enumerated().map { turn, count in
        (0..<count).map { 200 + turn * 13 + $0 }
    }
    _ = try model.prefill(prefix[...], logits: false)
    var expected = [[Float]]()
    for tokens in accepted {
        expected.append(try model.prefill(tokens[...]))
    }
    let continuation = try model.step(91)

    model.reset()
    _ = try model.prefill(prefix[...], logits: false)
    for (turn, tokens) in accepted.enumerated() {
        let proposals = tokens + (tokens.count..<8).map { 900 + turn * 8 + $0 }
        try model.beginVerification(length: proposals.count)
        let scores = try model.prefillChunk(proposals[...], logits: true, allScores: true)
        let vocabulary = expected[turn].count
        let lastAccepted = (tokens.count - 1) * vocabulary
        let actual = Array(scores[lastAccepted..<lastAccepted + vocabulary])
        #expect(actual.withUnsafeBytes { a in expected[turn].withUnsafeBytes { a.elementsEqual($0) } })
        try model.commitVerification(tokens, of: proposals.count)
    }
    let following = try model.step(91)
    #expect(following.withUnsafeBytes { a in continuation.withUnsafeBytes { a.elementsEqual($0) } })

    try model.beginVerification(length: 3)
    _ = try model.prefillChunk([92, 93, 94][...], logits: false)
    try model.commitVerification([92], of: 3)
    model.reset()
    _ = try model.prefill(prefix[...], logits: false)
    let restarted = try model.prefill(accepted[0][...])
    #expect(restarted.withUnsafeBytes { a in expected[0].withUnsafeBytes { a.elementsEqual($0) } })
}
