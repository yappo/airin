import Foundation
import Metal

/// One sequential decoding session for the pinned Qwen4 text backbone.
public final class QwenDecoder {
    public static let defaultContextLength = 32768
    public static let contextChoices = [8192,16384,32768]
    public static func contextChoices(for mode: ExpertWeightMode) -> [Int] {
        mode == .hybrid ? contextChoices : contextChoices + [65536]
    }
    public static func selectedContextLength(_ value: String?, expertWeightMode: ExpertWeightMode? = nil) throws -> Int {
        guard let value else { return defaultContextLength }
        let mode = try expertWeightMode ?? ExpertWeightMode.configured()
        let choices = contextChoices(for:mode)
        guard let n = Int(value), choices.contains(n) else {
            throw EngineError("Available context sizes for \(mode.rawValue): \(choices.map(String.init).joined(separator:", "))")
        }
        return n
    }
    let graph: MetalGraph
    let weights: Checkpoint
    let streams: Slice
    let pleInput: Slice
    private var pleHistory: Slice
    private let ngram: NGramEmbedding
    private var previous = [248044,248044]
    private var position = 0
    public private(set) var contextLength: Int
    let modelRevision: String
    /// Routed CPU staging still consumes the router result one token at a time.
    public let prefillWidth: Int
    public var remainingTokens: Int { contextLength - position }
    public var gpuName: String { graph.device.name }
    public var metalAllocatedBytes: Int { graph.device.currentAllocatedSize }
    public var expertWeightMode: String { graph.expertWeightMode.rawValue }
    public var recommendedWorkingSetBytes: UInt64 { graph.device.recommendedMaxWorkingSetSize }
    private var layers: [State]
    private var tape: BranchTape?
    private static let verificationWidth = 8
    private var historyExtension: Int { tape == nil ? 0 : Self.verificationWidth }
    var targetStageProfiler: MetalStageProfiler?
    private var recording = false
    private var invalid = false
    private var memoryGuard: ContextMemoryGuard?

    private enum State {
        case recurrent(conv: Slice, matrix: Slice)
        case attention(AttentionState)
    }

    public convenience init(directory: URL, contextLength: Int = QwenDecoder.defaultContextLength,
                            expertWeightMode: ExpertWeightMode? = nil) throws {
        let mode = try expertWeightMode ?? ExpertWeightMode.configured()
        let maximum = Self.contextChoices(for:mode).last!
        guard (1...maximum).contains(contextLength) else { throw EngineError("Context length exceeds the range for \(mode.rawValue)") }
        var limits: ContextMemoryGuard?
        if contextLength > Self.defaultContextLength {
            guard let device = MTLCreateSystemDefaultDevice() else { throw EngineError("Metal device unavailable") }
            limits = try ContextMemoryGuard.start(on:device, additional:attentionCacheBytes(contextLength))
        }
        try self.init(directory: directory, capacity: contextLength, expertWeightMode: mode)
        if limits != nil {
            // Caches are already allocated. The first prompt will also bind
            // the main and draft projections, which aren't Metal buffers yet.
            let pending = mode == .mapped ? try weights.mappedTextBytes() : 0
            try limits?.check(graph.device, additional:pending)
        }
        memoryGuard = limits
    }

    // The attended positions and model math are identical at all capacities.
    // Validation can probe larger allocations under its own memory monitor.
    convenience init(directory: URL, capacity contextLength: Int, expertWeightMode: ExpertWeightMode? = nil) throws {
        guard contextLength > 0 else { throw EngineError("Unsupported decoder capacity") }
        let manifest = try ModelManifest.bundled()
        try manifest.checkForInference(in:directory)
        let checkpoint = try Checkpoint(directory)
        try self.init(graph: MetalGraph(checkpoint, expertWeightMode:expertWeightMode), revision: manifest.revision, capacity: contextLength)
    }

    // Reuse mapped weights and pipelines between serial capacity measurements.
    init(graph g: MetalGraph, revision: String, capacity contextLength: Int) throws {
        guard contextLength > 0, let limit = g.checkpoint.maximumPositions, contextLength <= limit else {
            throw EngineError("Context length exceeds the checkpoint's position range")
        }
        modelRevision = revision
        self.contextLength = contextLength
        weights = g.checkpoint
        graph = g
        prefillWidth = g.promptWidth
        streams = try g.allocate(prefillWidth * 8192)
        pleInput = try g.allocate(prefillWidth * 2048)
        pleHistory = try g.allocate(8192 * 9)
        ngram = try NGramEmbedding(weights)
        layers = try (0..<40).map { n in
            if n % 4 == 3 { return .attention(try AttentionState(graph:g,contextLength:contextLength)) }
            return .recurrent(conv: try g.allocate(8192*3), matrix: try g.allocate(32*128*128))
        }
        reset()
    }

    static let root = "language_model.model"
    static let ple = root + ".layers.1.ple"

    func beginAgentRequest() throws {
        // A fresh decoder already tracks swap from before cache allocation.
        if memoryGuard != nil && (position > 0 || invalid) {
            memoryGuard = try ContextMemoryGuard.start(on:graph.device)
        }
    }

    // Capacity diagnostics use the caches actually allocated by this session.
    func visitAttentionStates(_ body: (Int, AttentionState) throws -> Void) rethrows {
        for (index, layer) in layers.enumerated() {
            if case let .attention(state) = layer { try body(index, state) }
        }
    }

    // The validation runner grows an uninterrupted real prompt one layer at a time.
    // Only populated rows move. Recurrent state and rotary positions stay in place.
    func growValidationContext(to length: Int, beforeAllocation: (Int) throws -> Void,
                               check: () throws -> Void) throws {
        guard !invalid, contextLength > 2048, length > contextLength, let limit = weights.maximumPositions, length <= limit else {
            throw EngineError("Invalid context growth")
        }
        for index in layers.indices {
            try autoreleasepool {
                guard case let .attention(old) = layers[index] else { return }
                try beforeAllocation(attentionCacheBytes(length) / 10)
                let new = try AttentionState(graph: graph, contextLength: length)
                let elementBytes = AttentionState.cacheElementBytes
                for (source, destination, bytes) in [(old.keys,new.keys,position*512*elementBytes),
                    (old.values,new.values,position*512*elementBytes), (old.blockKeys,new.blockKeys,position/4*128*elementBytes),
                    (old.sum,new.sum,128*4)] {
                    var offset = 0
                    while offset < bytes {
                        try check()
                        let size = min(1 << 20, bytes - offset)
                        destination.pointer.advanced(by:offset).copyMemory(from:source.pointer.advanced(by:offset),byteCount:size)
                        offset += size
                    }
                }
                layers[index] = .attention(new)
            }
        }
        contextLength = length
    }

    public func reset() {
        graph.discard()
        tape?.pending = 0
        position = 0
        previous = [248044,248044]
        invalid = false
        recording = false
        for layer in layers {
            if case let .recurrent(_, matrix) = layer {
                memset(matrix.pointer, 0, matrix.buffer.length)
            }
        }
    }

    private func prepare(_ token: Int, streams: Slice) throws {
        guard (0..<248320).contains(token) else { throw EngineError("Invalid token ID") }
        let row = try weights.row(Self.root + ".embed_tokens", token)
        guard row.count == 2048 else { throw EngineError("Invalid embedding width") }
        row.withUnsafeBytes { source in
            for h in 0..<4 { streams.pointer.advanced(by: h*8192).copyMemory(from: source.baseAddress!, byteCount: 8192) }
        }
    }

    private func injectPLE(streams: Slice, pleInput: Slice, position: Int, tokens: Int = 1) throws {
        let g = graph, name = Self.ple, count = tokens * 8192
        let input = try g.preparePanel(pleInput,columns:2048,tokens:tokens)
        let projectedKey = try g.linear(name + ".key_proj", input, tokens:tokens)
        let key = try g.norm(projectedKey, weight:name + ".norm_key", groups:4, width:2048, shared:false, tokens:tokens)
        let value = try g.linear(name + ".value_proj", input, tokens:tokens)
        let query = try g.norm(streams, weight:name + ".norm_query", groups:4, width:2048, shared:false, tokens:tokens)
        let gated = try g.temporary(count)
        try g.dispatch("ple_gate", [query,key,value,gated], [], tokens*128)
        let normalized = try g.norm(gated, weight:name + ".norm_conv", groups:4, width:2048, shared:false, tokens:tokens)
        let conv = try g.temporary(count)
        try g.dispatch("convolution", [normalized,g.weight(name+".conv1d.weight"),pleHistory,conv], [8192,3,position,tokens,9+historyExtension], 8192)
        let sum = try g.element(3,gated,conv,count:count)
        _ = try g.element(3,streams,sum,count:count,into:streams)
    }

    // Exercise the same SSD row lookup and dilated convolution as decoding,
    // with token embeddings as reproducible incoming residual streams.
    func embeddingTrace(_ tokens: [Int]) throws -> [[Float]] {
        reset()
        var snapshots = [[Float]]()
        for token in tokens {
            try prepare(token, streams:streams)
            _ = ngram.read([token][...], previous:previous, into:pleInput, overlap:false)
            try graph.begin()
            try injectPLE(streams:streams, pleInput:pleInput, position:position)
            try graph.finish()
            for (slice,count) in [(pleInput,2048),(streams,8192)] {
                snapshots.append(Array(UnsafeBufferPointer(start:slice.pointer.assumingMemoryBound(to:Float.self),count:count)))
            }
            previous = [previous[1],token]
            position += 1
        }
        return snapshots
    }

    /// Appends one token to this session. Only project the vocabulary when the caller needs logits.
    public func step(_ token: Int, logits: Bool = true, capture: ((Int,[Float]) throws -> Void)? = nil) throws -> [Float] {
        try autoreleasepool {
            guard !invalid, remainingTokens > 0 else { throw EngineError("Reset required or context exhausted") }
            if position.isMultiple(of:8) { try memoryGuard?.check(graph.device) }
            return try process([token][...], logits:logits, capture:capture) { Array($0) }
        }
    }

    /// Consume known input in bounded chunks. Only the last input position
    /// projects the vocabulary when the caller needs its prediction.
    public func prefill(_ input: ArraySlice<Int>, logits: Bool = true) throws -> [Float] {
        guard !invalid, !input.isEmpty, input.count <= remainingTokens else {
            throw EngineError("Invalid prompt or exhausted context")
        }
        let initialPosition = position
        do {
            var scores = [Float]()
            for start in stride(from:input.startIndex, to:input.endIndex, by:prefillWidth) {
                let end = min(start + prefillWidth,input.endIndex)
                scores = try prefillChunk(input[start..<end], logits:logits && end == input.endIndex)
            }
            return scores
        } catch {
            // A later chunk can fail after an earlier one updated the caches.
            // Replaying the prompt now requires a fresh session state.
            if position != initialPosition { invalid = true }
            throw error
        }
    }

    func prefillChunk(_ tokens: ArraySlice<Int>, logits: Bool, allScores: Bool = false) throws -> [Float] {
        if tokens.count == 1 { return try step(tokens[tokens.startIndex], logits:logits) }
        return try autoreleasepool {
            try memoryGuard?.check(graph.device)
            return try process(tokens, logits:logits, capture:nil, allScores:allScores) { Array($0) }
        }
    }

    /// The caller may inspect the completed Metal buffer until the closure
    /// returns. Starting another graph operation reuses this scratch memory.
    func withVerificationScores(_ tokens: ArraySlice<Int>,
                                _ read: (UnsafeBufferPointer<Float>) throws -> [Float]) throws -> [Float] {
        try autoreleasepool {
            try memoryGuard?.check(graph.device)
            try beginVerification(length:tokens.count)
            return try process(tokens, logits:true, capture:nil, allScores:true, read:read)
        }
    }

    private func process(_ input: ArraySlice<Int>, logits: Bool, capture: ((Int,[Float]) throws -> Void)?,
                         allScores: Bool = false,
                         read: (UnsafeBufferPointer<Float>) throws -> [Float]) throws -> [Float] {
        guard !input.isEmpty, input.count <= prefillWidth, input.count <= remainingTokens,
              input.allSatisfy({ (0..<248320).contains($0) }) else {
            throw EngineError("Invalid token ID or batch size")
        }
        let overlap = graph.expertWeightMode == .mapped && capture == nil && targetStageProfiler == nil
        var reading = ngram.read(input, previous:previous, into:pleInput, overlap:overlap)
        // On an encoding error the caller may immediately reset and reuse pleInput.
        defer { reading?.wait() }
        var history = previous
        for (slot, token) in input.enumerated() {
            try prepare(token, streams:streams.advanced(slot*8192*4))
            history = [history[1],token]
        }
        let tokens = input.count
        let pending = tape?.pending ?? 0
        targetStageProfiler?.beginBatch(width: tokens)
        graph.activeStageProfiler = targetStageProfiler
        defer { graph.activeStageProfiler = nil }
        try graph.begin(verification: recording)
        invalid = true
        defer { if invalid { graph.discard() } }
        for (i,state) in layers.enumerated() {
            // Only the second layer needs the n-gram data. Run the first
            // layer while the CPU reads those rows and encodes the rest.
            if i == 1, overlap {
                try graph.submitPrefix()
            } else if i == 6, overlap, recording {
                // The command containing layer 1 may only start once its
                // input rows are ready. Keep the GPU busy with layers 1–5
                // while the CPU encodes the rest of this verification.
                reading?.wait()
                reading = nil
                try graph.submitPrefix()
            }
            graph.resetScratch()
            let name = Self.root + ".layers." + String(i)
            if i == 1 {
                try injectPLE(streams:streams, pleInput:pleInput, position:position, tokens:tokens)
                graph.resetScratch()
            }
            let (x, gate) = try graph.mix(name+".attn_hyper_connection", streams:streams, tokens:tokens)
            let value: Slice
            switch state {
            case let .recurrent(history,matrix):
                value = try graph.recurrent(x,name+".linear_attn",history,matrix,position:position,tokens:tokens,
                                            historySlots:3+historyExtension,tape:recording || pending > 0 ? tape?.delta[i] : nil,
                                            pending:pending,recording:recording,foldBase:recording && tape?.foldBase == true)
            case let .attention(state): value = try state.apply(x,name:name+".self_attn",graph:graph,position:position,tokens:tokens,sums:recording ? tape?.pool[i] : nil)
            }
            try graph.dispatch("inject_streams",[streams,value,gate!,streams],[],tokens*8192)
            let (y, second) = try graph.mix(name+".mlp_hyper_connection", streams:streams, tokens:tokens)
            let mlp = try graph.feedForward(y,name+".mlp",layer:i,tokens:tokens).output
            try graph.dispatch("inject_streams",[streams,mlp,second!,streams],[],tokens*8192)
            if let capture {
                try graph.finish()
                try capture(i,Array(UnsafeBufferPointer(start:streams.pointer.assumingMemoryBound(to:Float.self),count:8192)))
                try graph.begin()
            }
        }
        graph.resetScratch()
        let result: Slice?
        if logits {
            let (x,_) = try graph.mix(Self.root+".hyper_connection_mixer",streams:allScores ? streams : streams.advanced((tokens-1)*8192*4),final:true,tokens:allScores ? tokens : 1)
            result = try graph.linear("language_model.lm_head",x,tokens:allScores ? tokens : 1)
        } else { result = nil }
        reading?.wait()
        reading = nil
        try graph.finish()
        if !recording { tape?.pending = 0 }
        position += tokens
        previous = history
        let scores: [Float]
        if let result {
            let pointer = result.pointer.assumingMemoryBound(to: Float.self)
            scores = try read(UnsafeBufferPointer(start:pointer, count:248320 * (allScores ? tokens : 1)))
        } else {
            scores = []
        }
        invalid = false
        return scores
    }
}


final class DeltaTape {
    var updates: Slice
    var nextUpdates: Slice

    init(_ g: MetalGraph, updateCapacity: Int) throws {
        // Per position: the per-head keys and decays and per-row update scalars.
        let floats = updateCapacity * (2048 + 32 + 4096)
        updates = try g.allocate(floats)
        nextUpdates = try g.allocate(floats)
    }
}

private final class BranchTape {
    static let updateCapacity = 12
    // Accepted positions not yet folded into the base matrices.
    var pending = 0
    var foldBase = false
    var delta = [Int:DeltaTape]()
    var pool = [Int:Slice]()
    var start = 0, previous = [Int]()
    init(_ g: MetalGraph, _ width: Int) throws {
        for i in 0..<40 {
            if i%4==3 { pool[i] = try g.allocate(width*128) }
            else { delta[i] = try DeltaTape(g, updateCapacity: Self.updateCapacity) }
        }
    }
}
extension QwenDecoder {
    // Keep the preceding convolution window and a whole speculative block in
    // distinct slots. On rejection the new position selects the accepted history.
    private func allocateVerificationState() throws {
        func extend(_ history: Slice, slots: Int) throws -> Slice {
            let capacity = slots + Self.verificationWidth
            let result = try graph.allocate(capacity * 8192)
            let stride = 8192 * MemoryLayout<Float>.stride
            for time in max(0, position - slots)..<position {
                memcpy(result.pointer.advanced(by: time % capacity * stride),
                       history.pointer.advanced(by: time % slots * stride), stride)
            }
            return result
        }
        let expandedPLE = try extend(pleHistory, slots: 9)
        let expandedLayers = try layers.map { layer -> State in
            guard case let .recurrent(history, matrix) = layer else { return layer }
            return .recurrent(conv: try extend(history, slots: 3), matrix: matrix)
        }
        let allocatedTape = try BranchTape(graph, Self.verificationWidth)
        pleHistory = expandedPLE
        layers = expandedLayers
        tape = allocatedTape
    }

    func beginVerification(length: Int) throws {
        guard !invalid else { throw EngineError("Reset required before verification") }
        guard !recording, (1...min(Self.verificationWidth, prefillWidth)).contains(length), length <= remainingTokens else {
            throw EngineError("Verification block exceeds decoder capacity")
        }
        if tape == nil { try allocateVerificationState() }
        let t = tape!
        // Fold only the already accepted prefix while its matrix is in registers.
        // Separate banks let different GPU groups read the old log concurrently.
        t.foldBase = t.pending + length > BranchTape.updateCapacity
        t.start = position; t.previous = previous
        recording = true
    }
    func commitVerification(_ accepted: [Int], of length: Int) throws {
        guard let t=tape, recording, !accepted.isEmpty, accepted.count<=length,
              length<=Self.verificationWidth, position==t.start+length else { throw EngineError("Invalid verification commit") }
        recording = false
        if t.foldBase {
            for log in t.delta.values { swap(&log.updates, &log.nextUpdates) }
            t.pending = 0
        }
        let n = accepted.count
        t.pending += n
        if n == length { return }
        for (i,layer) in layers.enumerated() {
            if case let .attention(a) = layer {
                memcpy(a.sum.pointer,t.pool[i]!.pointer.advanced(by:(n-1)*512),512)
            }
        }
        position = t.start+n
        previous = Array((t.previous+accepted).suffix(2))
    }
}

extension QwenDecoder {
    func promptRegions(count: Int, draft: NativeDraft) -> [(Slice,Int)] {
        var regions = [(Slice,Int)]()
        func history(_ ring: Slice, window: Int) {
            // Verification may have enlarged the ring since the first prompt.
            // Serialize only the live window in chronological order.
            let stride = 8192 * MemoryLayout<Float>.stride
            for time in (count - window)..<count {
                regions.append((ring.advanced(time % (window + historyExtension) * stride), stride))
            }
        }
        history(pleHistory, window:9)
        for layer in layers {
            switch layer {
            case let .recurrent(conv, matrix):
                history(conv, window:3)
                regions.append((matrix, 32 * 128 * 128 * MemoryLayout<Float>.stride))
            case let .attention(state):
                regions += state.promptRegions(count:count)
            }
        }
        regions += draft.promptRegions(count:count)
        return regions
    }

    func resumeToolPrefix(_ tokens: [Int]) {
        position = tokens.count
        previous = Array(tokens.suffix(2))
    }
}
