import Foundation
import Metal

/// One sequential decoding session for the pinned Qwen4 text backbone.
public final class QwenDecoder {
    public static let defaultContextLength = 32768
    public static let contextChoices = [8192,16384,32768]
    public static func contextChoices(for mode: ExpertWeightMode) -> [Int] {
        mode == .selected ? contextChoices + [65536] : contextChoices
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
    let pleHistory: Slice
    private let ngram: NGramHash
    private let shardRows: Int
    private let pleScale: Float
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
        try limits?.check(graph.device)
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
        prefillWidth = g.expertWeightMode == .mapped ? 16 : 1
        streams = try g.allocate(prefillWidth * 8192)
        pleInput = try g.allocate(prefillWidth * 2048)
        pleHistory = try g.allocate(8192 * 9)
        let layer = Self.ple + ".ple_embedding."
        ngram = try NGramHash(weights)
        let scale = try weights.tensor(layer + "ngram_embedding.weight_scale")
        guard scale.spec.dtype == "BF16", scale.spec.shape == [1] else { throw EngineError("Invalid PLE weight scale") }
        pleScale = Float(bitPattern: UInt32(scale.address.loadUnaligned(as: UInt16.self)) << 16)
        shardRows = try weights.tensor(layer + "ngram_embedding.shards.0.weight").spec.shape[0]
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

    private func prepare(_ token: Int, previous: [Int], streams: Slice, pleInput: Slice) throws {
        guard (0..<248320).contains(token) else { throw EngineError("Invalid token ID") }
        let row = try weights.row(Self.root + ".embed_tokens", token)
        guard row.count == 2048 else { throw EngineError("Invalid embedding width") }
        row.withUnsafeBytes { source in
            for h in 0..<4 { streams.pointer.advanced(by: h*8192).copyMemory(from: source.baseAddress!, byteCount: 8192) }
        }
        let prefix = Self.ple + ".ple_embedding.ngram_embedding.shards."
        for (head,global) in ngram.rows(token:token,previous:previous).enumerated() {
            let values = try weights.row(prefix + String(global / shardRows), global % shardRows).map { roundedBF16($0 * pleScale) }
            guard values.count == 128 else { throw EngineError("Invalid PLE width") }
            values.withUnsafeBytes { pleInput.pointer.advanced(by: head*512).copyMemory(from: $0.baseAddress!, byteCount: 512) }
        }
    }

    private func injectPLE(streams: Slice, pleInput: Slice, position: Int, tokens: Int = 1, record: Slice? = nil) throws {
        let g = graph, name = Self.ple, count = tokens * 8192
        let projectedKey = try g.linear(name + ".key_proj", pleInput, tokens:tokens)
        let key = try g.norm(projectedKey, weight:name + ".norm_key", groups:4, width:2048, shared:false, tokens:tokens)
        let value = try g.linear(name + ".value_proj", pleInput, tokens:tokens)
        let query = try g.norm(streams, weight:name + ".norm_query", groups:4, width:2048, shared:false, tokens:tokens)
        let gated = try g.temporary(count)
        try g.dispatch("ple_gate", [query,key,value,gated], [], tokens*128)
        let normalized = try g.norm(gated, weight:name + ".norm_conv", groups:4, width:2048, shared:false, tokens:tokens)
        if let record { try g.dispatch("copy_floats", [normalized,record], [], count) }
        let conv = try g.temporary(count)
        try g.dispatch("convolution", [normalized,g.weight(name+".conv1d.weight"),pleHistory,conv], [8192,3,position,tokens], 8192)
        let sum = try g.element(3,gated,conv,count:count)
        _ = try g.element(3,streams,sum,count:count,into:streams)
    }

    // Exercise the same SSD row lookup and dilated convolution as decoding,
    // with token embeddings as reproducible incoming residual streams.
    func embeddingTrace(_ tokens: [Int]) throws -> [[Float]] {
        reset()
        var snapshots = [[Float]]()
        for token in tokens {
            try prepare(token, previous:previous, streams:streams, pleInput:pleInput)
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
            try prepare(token, previous:previous, streams:streams, pleInput:pleInput)
            let scores = try forward(tokens:1, logits:logits, capture:capture)
            previous = [previous[1],token]
            return scores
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
            var history = previous
            for (slot, token) in tokens.enumerated() {
                try prepare(token, previous:history, streams:streams.advanced(slot*8192*4),
                            pleInput:pleInput.advanced(slot*2048*4))
                history = [history[1],token]
            }
            let scores = try forward(tokens:tokens.count, logits:logits, capture:nil, allScores:allScores)
            previous = history
            return scores
        }
    }

    private func forward(tokens: Int, logits: Bool, capture: ((Int,[Float]) throws -> Void)?, allScores: Bool = false) throws -> [Float] {
        targetStageProfiler?.beginBatch(width: tokens)
        graph.activeStageProfiler = targetStageProfiler
        defer { graph.activeStageProfiler = nil }
        try graph.begin()
        invalid = true
        for (i,state) in layers.enumerated() {
            graph.resetScratch()
            let name = Self.root + ".layers." + String(i)
            if i == 1 {
                try injectPLE(streams:streams, pleInput:pleInput, position:position, tokens:tokens,
                              record:recording ? tape?.pleRaw : nil)
                graph.resetScratch()
            }
            let (x, gate) = try graph.mix(name+".attn_hyper_connection", streams:streams, tokens:tokens)
            let value: Slice
            switch state {
            case let .recurrent(history,matrix): value = try graph.recurrent(x,name+".linear_attn",history,matrix,position:position,tokens:tokens,tape:recording ? tape?.delta[i] : nil)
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
        try graph.finish()
        position += tokens
        invalid = false
        if let result { return Array(UnsafeBufferPointer(start: result.pointer.assumingMemoryBound(to: Float.self),count:248320*(allScores ? tokens : 1))) }
        return []
    }
}


final class DeltaTape {
    let raw, qkv, coefficients, oldConv: Slice
    var spare: Slice
    init(_ g: MetalGraph, _ width: Int) throws {
        raw = try g.allocate(width*8192)
        qkv = try g.allocate(width*8192)
        coefficients = try g.allocate(width*64)
        oldConv = try g.allocate(3*8192)
        spare = try g.allocate(32*128*128)
    }
}

private final class BranchTape {
    let pleRaw, oldPLE: Slice
    var delta = [Int:DeltaTape]()
    var pool = [Int:Slice]()
    var start = 0, previous = [Int]()
    init(_ g: MetalGraph, _ width: Int) throws {
        pleRaw = try g.allocate(8192*width)
        oldPLE = try g.allocate(8192*9)
        for i in 0..<40 {
            if i%4==3 { pool[i] = try g.allocate(width*128) }
            else { delta[i] = try DeltaTape(g,width) }
        }
    }
}
extension QwenDecoder {
    func beginVerification(length: Int) throws {
        guard !recording, (1...min(8, prefillWidth)).contains(length), length <= remainingTokens else {
            throw EngineError("Verification block exceeds decoder capacity")
        }
        if tape == nil { tape = try BranchTape(graph,8) }
        let t = tape!
        t.start = position; t.previous = previous
        memcpy(t.oldPLE.pointer,pleHistory.pointer,8192*9*4)
        for (i,layer) in layers.enumerated() {
            if case let .recurrent(conv,_) = layer { memcpy(t.delta[i]!.oldConv.pointer,conv.pointer,8192*3*4) }
        }
        recording = true
    }
    func commitVerification(_ accepted: [Int], of length: Int) throws {
        guard let t=tape, recording, !accepted.isEmpty, accepted.count<=length,
              length<=8, position==t.start+length else { throw EngineError("Invalid verification commit") }
        recording = false
        if accepted.count==length {
            for (i,layer) in layers.enumerated() {
                guard case let .recurrent(conv,matrix) = layer else { continue }
                let d = t.delta[i]!
                layers[i] = .recurrent(conv:conv,matrix:d.spare)
                d.spare = matrix
            }
            return
        }
        // No weight needs to be read again. Old recurrent matrices are still
        // intact. Only replay the normalized vectors of the accepted prefix.
        invalid = true
        let n = accepted.count
        func recoverRing(_ ring: Slice, _ before: Slice, _ raw: Slice, size: Int) {
            let bytes = 8192*4
            memcpy(ring.pointer,before.pointer,size*bytes)
            for k in 0..<n {
                memcpy(ring.pointer.advanced(by:(t.start+k)%size*bytes),raw.pointer.advanced(by:k*bytes),bytes)
            }
        }
        recoverRing(pleHistory,t.oldPLE,t.pleRaw,size:9)
        try graph.begin()
        let discarded = try graph.temporary(n*4096)
        for (i,layer) in layers.enumerated() {
            switch layer {
            case let .attention(a):
                memcpy(a.sum.pointer,t.pool[i]!.pointer.advanced(by:(n-1)*512),512)
            case let .recurrent(conv,matrix):
                let d=t.delta[i]!
                recoverRing(conv,d.oldConv,d.raw,size:3)
                try graph.dispatch("delta_step",[d.qkv,d.coefficients,matrix,discarded,matrix],[n],4096*32)
            }
        }
        try graph.finish()
        position = t.start+n
        previous = Array((t.previous+accepted).suffix(2))
        invalid = false
        recording = false
    }
}
