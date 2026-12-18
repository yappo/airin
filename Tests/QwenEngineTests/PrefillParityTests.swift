import Foundation
import Testing
@testable import QwenEngine

// Run with the pinned local checkpoint. Reuse one mapping so the test also
// exercises the normal reset behavior on a 32 GB Mac.
@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"] != nil))
func layerMajorPrefillMatchesSequentialLogitsAndNextToken() throws {
    let path = try #require(ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"])
    let model = try QwenDecoder(directory: URL(fileURLWithPath:path), contextLength:8192, expertWeightMode:.mapped)
    let prefix = [9707,11,1917,0,17,101,248046,5,71,83,13,42,1,80,17,31,97,2,0,
                  54,13,11,17,211,3,4,291,79,1,31,97,83,2,9,9707,42,1]
    // Exercise an unaligned slice crossing a full prompt block, an odd
    // tail with only one valid panel in its final tile, and a scalar step.
    let tokens = prefix + (0..<69).map { ($0 * 21371 + 859) % 248320 }
    let chunks = [0..<3,3..<22,22..<30,30..<36,36..<105,105..<106]
    var expected = [[Float]]()
    for (i,id) in tokens.enumerated() {
        let boundary = chunks.contains { $0.upperBound == i+1 }
        let scores = try model.step(id,logits:boundary)
        if boundary { expected.append(scores) }
    }
    model.reset()
    for (i,range) in chunks.enumerated() {
        let actual = try model.prefill(tokens[range],logits:true)
        let equal = expected[i].withUnsafeBytes { a in actual.withUnsafeBytes { b in
            a.count == b.count && memcmp(a.baseAddress!,b.baseAddress!,a.count) == 0
        }}
        #expect(equal)
    }
    if model.prefillWidth == 64 {
        // The 64-token reference uses the four-position vocabulary kernel.
        // Compare every score for partial prompt tiles and for each width
        // that uses the eight-position vocabulary kernel during verification.
        model.reset()
        let full = try model.prefillChunk(tokens[1..<65],logits:true,allScores:true)
        #expect(full.count == 64 * 248320)
        for parts in [[1..<18,18..<38,38..<65], [1..<6,6..<12,12..<19,19..<27,27..<65]] {
            model.reset()
            for part in parts {
                let other = try model.prefillChunk(tokens[part],logits:true,allScores:true)
                let start = (part.lowerBound - 1) * 248320
                let same = full.withUnsafeBytes { a in other.withUnsafeBytes { b in
                    b.count == part.count * 248320 * 4 &&
                        memcmp(a.baseAddress!.advanced(by:start * 4),b.baseAddress!,b.count) == 0
                }}
                #expect(same, "Vocabulary mismatch in positions \(part)")
            }
        }
    }
    let invalidTail = Array(repeating: 11, count: model.prefillWidth) + [-1]
    #expect(throws: EngineError.self) { _ = try model.prefill(invalidTail[...], logits:false) }
    #expect(throws: EngineError.self) { _ = try model.step(11, logits:false) }
    model.reset()
    let restarted = try model.prefill(tokens[chunks[0]])
    #expect(restarted == expected[0])
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"] != nil))
func promptAttentionMatchesSequentialAcrossSparseBoundary() throws {
    let path = try #require(ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"])
    let graph = try MetalGraph(Checkpoint(URL(fileURLWithPath:path)), expertWeightMode:.mapped)
    let start = 2046, tokens = graph.promptWidth, capacity = start + tokens
    let serial = try AttentionState(graph:graph,contextLength:capacity)
    let batched = try AttentionState(graph:graph,contextLength:capacity)
    // Both executions start with the same nonzero prefix, including the
    // two-token unfinished index block at positions 2044 and 2045.
    for cache in [serial.keys,serial.values,serial.blockKeys] {
        let words = cache.pointer.assumingMemoryBound(to:UInt16.self)
        for i in 0..<(cache.buffer.length/2) {
            words[i] = UInt16(Float((i*23+i/7)%101-50).bitPattern >> 16)
        }
    }
    serial.sum.pointer.assumingMemoryBound(to:Float.self).initialize(repeating:0.125,count:128)
    let caches = [(serial.keys,batched.keys),(serial.values,batched.values),
                  (serial.blockKeys,batched.blockKeys),(serial.sum,batched.sum)]
    for (a,b) in caches { memcpy(b.pointer,a.pointer,a.buffer.length) }
    let x = try graph.allocate(tokens*2048)
    for i in 0..<(tokens*2048) {
        x.pointer.assumingMemoryBound(to:Float.self)[i] = Float((i*17+i/3)%79-39)/19
    }
    let name = QwenDecoder.root + ".layers.3.self_attn"
    let reference = try graph.allocate(tokens*2048)
    for t in 0..<tokens {
        try graph.begin()
        let y = try serial.apply(x.advanced(t*2048*4),name:name,graph:graph,position:start+t)
        try graph.finish()
        memcpy(reference.pointer.advanced(by:t*2048*4),y.pointer,2048*4)
    }
    try graph.begin()
    let y = try batched.apply(x,name:name,graph:graph,position:start,tokens:tokens)
    try graph.finish()
    #expect(memcmp(y.pointer,reference.pointer,tokens*2048*4) == 0)
    for (a,b) in caches { #expect(memcmp(a.pointer,b.pointer,a.buffer.length) == 0) }
}
