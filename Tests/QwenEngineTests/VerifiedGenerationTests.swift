import Foundation
import Testing
@testable import QwenEngine

@Test func mappedGenerationUsesVerificationUnlessOverridden() throws {
    #expect(try AgentGeneration.selected(nil,expertWeights:"mapped",environmentMode:nil) == .verified)
    for mode in ["selected", "hybrid"] {
        #expect(try AgentGeneration.selected(nil,expertWeights:mode,environmentMode:nil) == .standard)
        #expect(throws: EngineError.self) {
            try AgentGeneration.selected(nil,expertWeights:mode,environmentMode:"verified")
        }
    }
    #expect(try AgentGeneration.selected(nil,expertWeights:"mapped",environmentMode:"standard") == .standard)
    #expect(try AgentGeneration.selected(.standard,expertWeights:"mapped",environmentMode:"verified") == .standard)
    #expect(try AgentGeneration.selected(.verified,expertWeights:"mapped",environmentMode:"standard") == .verified)
    #expect(throws: EngineError.self) {
        try AgentGeneration.selected(nil,expertWeights:"mapped",environmentMode:"unknown")
    }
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

@Test func draftConfidenceUsesTheSameDrawAndRunnerUp() {
    let ids = [217, 13, 8823, 42, 8]
    let weights = [1.0, 0.9, 0.35, 0.1, 0.02]
    for key in UInt64(0)..<100 {
        for n in 1...ids.count {
            var arrivals = [(Int,Double)]()
            for j in 0..<n {
                let word = RaceSampler.word(UInt64(ids[j]),key:key)
                let uniform = (Double(word >> 12) + 0.5) * 0x1p-52
                arrivals.append((j, -log(uniform) / weights[j]))
            }
            arrivals.sort { $0.1 < $1.1 }
            let race = RaceSampler.race(ids,weights,count:n,key:key)
            #expect(race.index == arrivals[0].0)
            #expect(race.first == arrivals[0].1)
            #expect(race.second == (n > 1 ? arrivals[1].1 : .infinity))
            #expect(RaceSampler.draw(ids,weights,count:n,key:key) == ids[arrivals[0].0])
        }
    }
}

@Test func draftOnlyReusesLongMatchesInTheCommittedHistory() {
    var history = HistoryDraft()
    let sequence = Array(1...10)
    #expect(history.continuePrefix(sequence,limit:7).isEmpty)
    for id in sequence + [11,12,13] { history.append(id) }
    #expect(history.continuePrefix(Array(sequence.dropFirst()),limit:7).isEmpty)
    #expect(history.continuePrefix(sequence,limit:0).isEmpty)
    #expect(history.continuePrefix(sequence,limit:7) == [11,12,13])
    for id in sequence + [21,22] + Array(sequence.prefix(8)) { history.append(id) }
    #expect(history.continuePrefix([9,10],limit:1) == [21])
    #expect(history.continuePrefix([9,10],limit:7) == [21,22,1,2,3,4,5])
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"] != nil))
func verifiedProposalsPreserveTargetDrawsAndContinuation() throws {
    let path = try #require(ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"])
    let agent = try CodingAgent(modelDirectory: URL(fileURLWithPath: path), contextLength: 8192, expertWeightMode: .mapped)
    let decoder = agent.decoder
    let prompt = try agent.tokenizer.chatPrompt("Write a Python function that lists all primes up to n.")
    let seed = SamplingGenerator(state: 207196387)

    // Use the target's sampler in both paths. Only the second path can look ahead.
    var reference = seed
    var expectedScores = try decoder.prefill(prompt[...])
    var expected = [Int]()
    for _ in 0..<64 {
        let id = try agent.sample(expectedScores[...], using: &reference, verified: true)
        expected.append(id)
        expectedScores = try decoder.step(id)
    }

    decoder.reset()
    let verifier = try VerifiedGeneration(decoder: decoder, stopIDs: [])
    var scores = [Float]()
    for start in stride(from: 0, to: prompt.count, by: decoder.prefillWidth) {
        let end = min(prompt.count, start + decoder.prefillWidth)
        let chunk = prompt[start..<end]
        scores = try decoder.prefill(chunk, logits: end == prompt.count)
        try verifier.observe(chunk)
    }
    var generator = seed
    var output = [Int]()
    var multipleProposals = false
    while output.count < expected.count {
        let anchor = try agent.sample(scores[...], using: &generator, verified: true, remember: verifier.draft)
        let remaining = expected.count - output.count
        let round = try verifier.advance(anchor: anchor, limit: remaining, generator: &generator) {
            try agent.sample($0, using: &$1, verified: true, remember: verifier.draft)
        }
        try #require((1...remaining).contains(round.tokens.count))
        multipleProposals = multipleProposals || round.proposed >= 2
        output += round.tokens
        scores = round.scores
    }
    #expect(multipleProposals)
    #expect(output == expected)
    #expect(generator.state == reference.state)
    #expect(scores.withUnsafeBytes { a in expectedScores.withUnsafeBytes { a.elementsEqual($0) } })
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
        let vocabulary = expected[turn].count
        let lastAccepted = (tokens.count - 1) * vocabulary
        let actual = try model.withVerificationScores(proposals[...]) { scores in
            #expect(scores.count == proposals.count * vocabulary)
            return Array(scores[lastAccepted..<lastAccepted + vocabulary])
        }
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

    // A throwing consumer leaves a partially evaluated block. The caller
    // must reset before reading any subsequent scores.
    #expect(throws: CancellationError.self) {
        try model.withVerificationScores([10,11][...]) { _ in throw CancellationError() }
    }
    #expect(throws: EngineError.self) { try model.step(12) }
    model.reset()
    _ = try model.prefill(prefix[...], logits:false)
    let retried = try model.prefill(accepted[0][...])
    #expect(retried.withUnsafeBytes { a in expected[0].withUnsafeBytes { a.elementsEqual($0) } })
}
