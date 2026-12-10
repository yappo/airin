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
