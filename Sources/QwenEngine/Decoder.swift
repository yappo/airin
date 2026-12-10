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

    private func injectPLE(streams: Slice, pleInput: Slice, position: Int) throws {
        let g=graph, name=Self.ple
        let key = try g.norm(g.linear(name + ".key_proj",pleInput),weight:name + ".norm_key",groups:4,width:2048,shared:false)
        let value = try g.linear(name + ".value_proj",pleInput)
        let query = try g.norm(streams,weight:name + ".norm_query",groups:4,width:2048,shared:false)
        let gated = try g.temporary(8192)
        try g.dispatch("ple_gate",[query,key,value,gated],[],128)
        let normalized = try g.norm(gated,weight:name + ".norm_conv",groups:4,width:2048,shared:false)
        let conv = try g.temporary(8192)
        try g.dispatch("convolution",[normalized,g.weight(name+".conv1d.weight"),pleHistory,conv],[8192,3,position,1],8192)
        let sum = try g.element(3,gated,conv,count:8192)
        _ = try g.element(3,streams,sum,count:8192,into:streams)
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

    private func prefillChunk(_ tokens: ArraySlice<Int>, logits: Bool) throws -> [Float] {
        if tokens.count == 1 { return try step(tokens[tokens.startIndex], logits:logits) }
        return try autoreleasepool {
            try memoryGuard?.check(graph.device)
            var history = previous
            for (slot, token) in tokens.enumerated() {
                try prepare(token, previous:history, streams:streams.advanced(slot*8192*4),
                            pleInput:pleInput.advanced(slot*2048*4))
                history = [history[1],token]
            }
            let scores = try forward(tokens:tokens.count, logits:logits, capture:nil)
            previous = history
            return scores
        }
    }

    private func forward(tokens: Int, logits: Bool, capture: ((Int,[Float]) throws -> Void)?) throws -> [Float] {
        try graph.begin()
        invalid = true
        for (i,state) in layers.enumerated() {
            graph.resetScratch()
            let name = Self.root + ".layers." + String(i)
            if i == 1 {
                for t in 0..<tokens {
                    graph.resetScratch()
                    try injectPLE(streams:streams.advanced(t*8192*4), pleInput:pleInput.advanced(t*2048*4),
                                  position:position+t)
                }
                graph.resetScratch()
            }
            let (x, gate) = try graph.mix(name+".attn_hyper_connection", streams:streams, tokens:tokens)
            let value: Slice
            switch state {
            case let .recurrent(history,matrix): value = try graph.recurrent(x,name+".linear_attn",history,matrix,position:position,tokens:tokens)
            case let .attention(state): value = try state.apply(x,name:name+".self_attn",graph:graph,position:position,tokens:tokens)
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
            let (x,_) = try graph.mix(Self.root+".hyper_connection_mixer",streams:streams.advanced((tokens-1)*8192*4),final:true)
            result = try graph.linear("language_model.lm_head",x)
        } else { result = nil }
        try graph.finish()
        position += tokens
        invalid = false
        if let result { return Array(UnsafeBufferPointer(start: result.pointer.assumingMemoryBound(to: Float.self),count:248320)) }
        return []
    }
}

