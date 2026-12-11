import Foundation
import Metal

struct Slice {
    let buffer: MTLBuffer
    let offset: Int
    var fileBacked = false
    func advanced(_ bytes: Int) -> Self { Self(buffer: buffer, offset: offset + bytes) }
    var pointer: UnsafeMutableRawPointer { buffer.contents() + offset }
}

enum ProjectionOutput: Int {
    case activation, streamActivation, unrounded, injectionGate
}

public enum ExpertWeightMode: String, Sendable {
    case mapped, selected, hybrid

    static func configured() throws -> Self {
        let setting = ProcessInfo.processInfo.environment["QWEN_EXPERT_WEIGHTS"] ?? "mapped"
        guard let mode = Self(rawValue:setting) else { throw EngineError("Choose mapped, selected or hybrid expert weights") }
        return mode
    }
}

struct ExpertRoute {
    let indices: Slice
    let selected: [Int]?
    var ordered: Slice? = nil
}

final class MetalGraph {
    let device: MTLDevice
    let checkpoint: Checkpoint
    let expertWeightMode: ExpertWeightMode
    let queue: MTLCommandQueue
    private let library: MTLLibrary
    private let activationPrecision: MTLFunctionConstantValues
    private static let baseScratchBytes = 24 * 1024 * 1024
    private let scratch: MTLBuffer
    private var used = 0
    private var weights: [String: Slice] = [:]
    private var expertBuffers: [String: Slice] = [:]
    private struct Matrix {
        let rank: Int
        let rows: Int
        let columns: Int
        let quantization: Quantization?
        let weights: [String]
        // Staged experts depend on this token's route. Only fixed mappings live here.
        var mapped: [Slice]?
    }
    private var matrices: [String: Matrix] = [:]
    private var tiledVocabulary: Slice?
    private var checkedVocabularyLayout = false
    private var pipelines: [String: MTLComputePipelineState] = [:]
    var activeStageProfiler: MetalStageProfiler?
    private var command: MTLCommandBuffer?
    private var encoder: MTLComputeCommandEncoder?

    init(_ checkpoint: Checkpoint, roundActivations: Bool = true, expertWeightMode: ExpertWeightMode? = nil) throws {
        self.expertWeightMode = try expertWeightMode ?? ExpertWeightMode.configured()
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
              let scratch = device.makeBuffer(length: Self.baseScratchBytes, options: .storageModeShared),
              let url = Bundle.module.url(forResource: "Qwen", withExtension: "metal", subdirectory: "Shaders") else {
            throw EngineError("Metal device, queue, or shader resources unavailable")
        }
        self.device = device; self.queue = queue; self.scratch = scratch; self.checkpoint = checkpoint
        var bf16 = roundActivations
        activationPrecision = MTLFunctionConstantValues()
        activationPrecision.setConstantValue(&bf16, type:.bool, index:0)
        if let compiled = Bundle.main.url(forResource: "Qwen", withExtension: "metallib") {
            library = try device.makeLibrary(URL: compiled)
            return
        }
        let source = try String(contentsOf: url, encoding: .utf8)
        let options = MTLCompileOptions()
        options.mathMode = .safe
        library = try device.makeLibrary(source: source, options: options)
    }

    // Successful command buffers are submitted serially by this graph.
    let measuresDecodeGPU = ProcessInfo.processInfo.environment["QWEN_MEASURE_GPU"] == "1"
    private(set) var commandGPUSeconds: Double = 0
    private(set) var missingGPUIntervals = 0

    func begin() throws {
        guard command == nil, let cmd = queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
            throw EngineError("Cannot begin GPU work")
        }
        command = cmd; encoder = enc
        resetScratch()
    }
    deinit { encoder?.endEncoding() }
    func finish() throws {
        guard let command, let encoder else { throw EngineError("No active GPU work") }
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        self.command = nil; self.encoder = nil
        if let error = command.error { throw error }
        guard command.status == .completed else { throw EngineError("Incomplete GPU work") }
        try activeStageProfiler?.resolveCompletedCommand()
        if measuresDecodeGPU {
            let start = command.gpuStartTime, end = command.gpuEndTime
            if start > 0 && end >= start { commandGPUSeconds += end - start }
            else { missingGPUIntervals += 1 }
        }
    }
    func resetScratch() { used = 0 }

    /// The closure may only read existing inputs and write disjoint new projections.
    /// Ending this encoder orders those writes before the next serial consumer.
    func independentProjections<Result>(enabled: Bool, _ encode: () throws -> Result) throws -> Result {
        guard enabled, activeStageProfiler == nil else { return try encode() }
        guard let command, let current = encoder else { throw EngineError("No active GPU work") }
        current.endEncoding()
        encoder = command.makeComputeCommandEncoder(dispatchType: .concurrent)
        guard let parallel = encoder else { throw EngineError("Cannot begin independent projections") }
        let result: Result
        do {
            result = try encode()
        } catch {
            discard()
            throw error
        }
        parallel.endEncoding()
        encoder = command.makeComputeCommandEncoder()
        guard encoder != nil else { throw EngineError("Cannot resume serial GPU work") }
        return result
    }

    func expertRoute(_ indices: Slice, layer: Int, tokens: Int = 1) throws -> ExpertRoute {
        guard expertWeightMode == .selected || (expertWeightMode == .hybrid && layer % 4 == 3) else {
            if tokens > 1 {
                let slots = tokens * 8
                let ordered = try temporary(slots * 4)
                try dispatch("order_experts", [indices,ordered], [slots], slots)
                return ExpertRoute(indices:indices,selected:nil,ordered:ordered)
            }
            return ExpertRoute(indices:indices,selected:nil)
        }
        // Finish the router and previous projections before the CPU reads its
        // decisions or reuses a staging buffer. Existing activations stay live.
        let boundary = used
        try finish()
        try begin()
        used = boundary
        let experts = UnsafeBufferPointer(start:indices.pointer.assumingMemoryBound(to:UInt32.self),count:8).map(Int.init)
        return ExpertRoute(indices:indices,selected:experts)
    }

    private func projectionWeight(_ name: String, route: ExpertRoute?) throws -> Slice {
        guard let selected = route?.selected else { return try weight(name) }
        let tensor = try checkpoint.tensor(name)
        guard let planes = tensor.spec.shape.first, planes > 0,
              selected.allSatisfy({ (0..<planes).contains($0) }) else { throw EngineError("Invalid routed expert in \(name)") }
        let stride = tensor.byteCount / planes, bytes = stride * selected.count
        // The gate, up and down projections share one command and need distinct
        // storage for their weights, scales and biases. Reuse it across layers.
        let key = name.split(separator:".").suffix(2).joined(separator:".")
        if expertBuffers[key].map({ $0.buffer.length < bytes }) ?? true {
            expertBuffers[key] = try allocate((bytes + 3) / 4)
        }
        guard let buffer = expertBuffers[key] else { throw EngineError("Missing expert staging buffer") }
        for (slot, expert) in selected.enumerated() {
            buffer.pointer.advanced(by:slot * stride).copyMemory(from:tensor.address.advanced(by:expert * stride),byteCount:stride)
        }
        return buffer
    }
    func discard() {
        encoder?.endEncoding()
        encoder = nil
        command = nil
        resetScratch()
    }
    func temporary(_ floats: Int) throws -> Slice {
        let bytes = floats * MemoryLayout<Float>.stride
        guard bytes > 0, used + bytes <= scratch.length else { throw EngineError("Temporary GPU memory exhausted") }
        let result = Slice(buffer: scratch, offset: used)
        used += (bytes + 63) & ~63
        return result
    }
    func allocate(_ floats: Int) throws -> Slice {
        try allocateBytes(floats * MemoryLayout<Float>.stride)
    }
    func allocateBytes(_ bytes: Int) throws -> Slice {
        guard let buffer = device.makeBuffer(length: bytes, options: .storageModeShared) else {
            throw EngineError("Cannot allocate \(bytes) bytes on \(device.name)")
        }
        return Slice(buffer: buffer, offset: 0)
    }
    func weight(_ name: String) throws -> Slice {
        if let result = weights[name] { return result }
        let t = try checkpoint.tensor(name)
        let page = Int(getpagesize()), ptr = Int(bitPattern: t.address)
        let inset = ptr % page, count = (t.byteCount + inset + page - 1) / page * page
        let shard = t.shard
        guard let buffer = device.makeBuffer(bytesNoCopy: t.address - inset, length: count,
                                              options: .storageModeShared,
                                              deallocator: { _,_ in withExtendedLifetime(shard) {} }) else {
            throw EngineError("Cannot map \(name) to Metal")
        }
        let slice = Slice(buffer: buffer, offset: inset, fileBacked: true)
        weights[name] = slice
        return slice
    }
    func dispatch(_ name: String, _ buffers: [Slice], _ params: [Int], _ threads: Int) throws {
        if let activeStageProfiler, let command {
            try activeStageProfiler.selectStage(name, parameters: params, command: command, encoder: &encoder)
        }
        guard let encoder, threads > 0 else { throw EngineError("Invalid dispatch: \(name)") }
        let pipeline: MTLComputePipelineState
        if let cached = pipelines[name] { pipeline = cached }
        else {
            let function = try library.makeFunction(name:name, constantValues:activationPrecision)
            pipeline = try device.makeComputePipelineState(function: function)
            pipelines[name] = pipeline
        }
        encoder.setComputePipelineState(pipeline)
        let requiresOffsets = name == "affine_mv" || name == "affine_mv_four" || name == "affine_prompt"
            || name == "draft_rows" || name == "canonical_pair_down" || name == "canonical_pair_gate"
            || name == "stream_projection_8192" || name == "grouped_expert_down" || name == "grouped_expert_gate"
        withUnsafeTemporaryAllocation(of: UInt32.self, capacity: params.count + buffers.count) { words in
            var appendOffsets = requiresOffsets
            for (index, value) in params.enumerated() { words[index] = UInt32(value) }
            for (index, slice) in buffers.enumerated() {
                let inset = slice.fileBacked ? slice.offset % 16 : 0
                appendOffsets = appendOffsets || slice.fileBacked
                words[params.count + index] = UInt32(inset)
                encoder.setBuffer(slice.buffer, offset: slice.offset - inset, index: index)
            }
            let count = params.count + (appendOffsets ? buffers.count : 0)
            if count > 0 { encoder.setBytes(words.baseAddress!, length: count * 4, index: buffers.count) }
        }
        encoder.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(128, pipeline.maxTotalThreadsPerThreadgroup, threads), height: 1, depth: 1))
    }
    private func matrix(_ name: String, mapped: Bool) throws -> Matrix {
        if let cached = matrices[name], !mapped || cached.mapped != nil { return cached }
        let weightName = name + ".weight"
        let t = try checkpoint.tensor(weightName), shape = t.spec.shape
        guard (2...3).contains(shape.count) else { throw EngineError("Invalid matrix rank: " + name) }
        let rows = shape[shape.count - 2]
        var matrix: Matrix
        if t.spec.dtype == "BF16", shape.count == 2 {
            matrix = Matrix(rank: 2, rows: rows, columns: shape.last!, quantization: nil, weights: [weightName])
        } else {
            let q = try checkpoint.quantization(name)
            let cols = shape.last! * 32 / q.bits
            let scaleName = name + ".scales", biasName = name + ".biases"
            let s = try checkpoint.tensor(scaleName), b = try checkpoint.tensor(biasName)
            guard t.spec.dtype == "U32", s.spec.dtype == "BF16", b.spec.dtype == "BF16",
                  s.spec.shape == b.spec.shape, s.spec.shape.dropLast() == shape.dropLast(),
                  s.spec.shape.last.map({ $0 * q.group }) == cols else { throw EngineError("Invalid packed matrix " + name) }
            matrix = Matrix(rank: shape.count, rows: rows, columns: cols, quantization: q,
                            weights: [weightName, scaleName, biasName])
        }
        if mapped { matrix.mapped = try matrix.weights.map(weight) }
        matrices[name] = matrix
        return matrix
    }

    /// Bind one representation for both full target scores and MTP row lookups.
    private func vocabularyTiles() throws -> Slice? {
        if checkedVocabularyLayout { return tiledVocabulary }
        if expertWeightMode == .mapped {
            let name = "language_model.lm_head"
            let head = try matrix(name, mapped: false)
            if head.rank == 2, head.rows == 248320, head.columns == 2048,
               head.quantization?.bits == 6, head.quantization?.group == 64,
               let storage = device.makeBuffer(length: head.rows / 2 * (head.columns / 256) * 416,
                                               options: .storageModeShared) {
                let source = try head.weights.map(checkpoint.tensor)
                let tiles = Slice(buffer: storage, offset: 0)
                packVocabulary(weights: source[0].address, scales: source[1].address,
                               biases: source[2].address, into: tiles.pointer, rows: head.rows, columns: head.columns)
                tiledVocabulary = tiles
            }
        }
        checkedVocabularyLayout = true
        return tiledVocabulary
    }

    func linear(_ name: String, _ input: Slice, route: ExpertRoute? = nil, perExpert: Bool = false,
                output: ProjectionOutput = .activation, tokens: Int = 1) throws -> Slice {
        if name == "language_model.lm_head", route == nil, let tiles = try vocabularyTiles() {
            let rows = 248320, columns = 2048
            let out = try temporary(rows * tokens)
            try dispatch("vocabulary_projection", [tiles, input, out], [rows, columns, tokens, output.rawValue],
                         rows / 2 * ((tokens + 3) / 4) * 32)
            return out
        }
        let matrix = try matrix(name, mapped: route?.selected == nil)
        guard matrix.rank == (route == nil ? 2 : 3) else { throw EngineError("Invalid matrix rank: " + name) }
        if let selected = route?.selected, selected.count != 8 {
            throw EngineError("A routed projection requires eight selected experts")
        }
        let rows = matrix.rows, cols = matrix.columns, slots = route == nil ? 1 : 8
        let out = try temporary(rows * slots * tokens)
        let weights: [Slice]
        if route?.selected == nil, let mapped = matrix.mapped { weights = mapped }
        else { weights = try matrix.weights.map { try projectionWeight($0, route: route) } }
        if route == nil, cols == 8192, (rows == 256 && tokens == 1) || (rows == 4 && tokens > 1),
           matrix.quantization?.bits == 8, matrix.quantization?.group == 64 {
            try dispatch("stream_projection_8192", weights + [input, out],
                         [output.rawValue, rows], rows * tokens * 128)
        } else if let q = matrix.quantization, tokens > 1, route == nil {
            try dispatch("affine_prompt", [weights[0], weights[1], weights[2], input, out],
                         [rows,cols,q.bits,q.group,tokens,output.rawValue], ((rows+1)/2) * ((tokens+3)/4) * 32)
        } else if let q = matrix.quantization {
            let routing = route == nil ? 0 : (route?.selected == nil ? 1 : 2)
            // An expert down projection has one input per slot. The eight
            // gate/up slots of a prompt position share that token's input.
            let inputLayout = perExpert ? 1 : (tokens > 1 ? 2 : 0)
            let tiled = rows >= 128 && rows.isMultiple(of: 4) && cols.isMultiple(of: 8)
            let paired = tiled && perExpert && q.bits == 4 && q.group == 64 ? route?.ordered : nil
            let kernel: String
            if paired != nil {
                kernel = rows == 2048 && cols == 512 ? "grouped_expert_down" : "canonical_pair_down"
            } else {
                kernel = tiled ? "affine_mv_four" : "affine_mv"
            }
            try dispatch(kernel, [weights[0], weights[1], weights[2], input, out, paired ?? route?.indices ?? input],
                         [rows,cols,q.bits,q.group,routing,inputLayout,output.rawValue], rows * tokens * slots * (tiled ? 8 : 32))
        } else {
            try dispatch("dense_bf_mv", [weights[0],input,out], [cols,output.rawValue,rows], rows * tokens * 32)
        }
        return out
    }
    // The proposer may inspect a subset of the vocabulary. Target logits always
    // use the complete existing projection and sampling rules.
    func draftVocabulary(_ hidden: Slice, ids: Slice, count: Int) throws -> Slice {
        guard count > 0 else { throw EngineError("Invalid draft vocabulary projection") }
        if let tiles = try vocabularyTiles() {
            let out = try temporary(count)
            try dispatch("vocabulary_candidates", [tiles, hidden, ids, out], [2048], count * 32)
            return out
        }
        let head = try matrix("language_model.lm_head",mapped:true)
        guard let w=head.mapped, let q=head.quantization, head.rank==2 else {
            throw EngineError("Invalid draft vocabulary projection")
        }
        let out = try temporary(count)
        try dispatch("draft_rows",[w[0],w[1],w[2],hidden,ids,out],
                     [head.columns,q.bits,q.group],count*32)
        return out
    }

    func gatedExpert(_ name: String, _ input: Slice, route: ExpertRoute? = nil, tokens: Int) throws -> Slice {
        let gateName = name + ".gate_proj", upName = name + ".up_proj"
        let mapped = route?.selected == nil
        let gate = try matrix(gateName, mapped:mapped), up = try matrix(upName, mapped:mapped)
        let slots = route == nil ? 1 : 8
        guard gate.rank == (route == nil ? 2 : 3), up.rank == gate.rank,
              gate.rows == up.rows, gate.columns == up.columns else { throw EngineError("Incompatible expert projections: " + name) }
        let count = tokens * slots * gate.rows
        if mapped, route != nil || tokens == 1, gate.rows.isMultiple(of:2),
           let q = gate.quantization, q.bits == 4 || q.bits == 8,
           q.bits == up.quantization?.bits, q.group == up.quantization?.group,
           let g = gate.mapped, let u = up.mapped {
            let out = try temporary(count)
            let paired = q.bits == 4 && q.group == 64 ? route?.ordered : nil
            let kernel: String
            if paired != nil {
                kernel = gate.rows == 512 && gate.columns == 2048 ? "grouped_expert_gate" : "canonical_pair_gate"
            } else {
                kernel = "gated_experts"
            }
            try dispatch(kernel,
                         [g[0],g[1],g[2],u[0],u[1],u[2],input,paired ?? route?.indices ?? input,out],
                         [gate.rows,gate.columns,q.bits,q.group,route == nil ? 0 : 1], count*16)
            return out
        }
        let gates = try linear(gateName,input,route:route,tokens:tokens)
        let values = try linear(upName,input,route:route,tokens:tokens)
        return try element(1,gates,values,count:count)
    }

    func norm(_ input: Slice, weight name: String, groups: Int, width: Int, shared: Bool, fold: Bool = true, tokens: Int = 1) throws -> Slice {
        let output = try temporary(tokens * groups * width)
        try dispatch("norm", [input,weight(name + ".weight"),output], [width,shared ? 0 : 1,fold ? 1 : 0, groups], tokens * groups * 32)
        return output
    }
    func element(_ op: Int, _ a: Slice, _ b: Slice, count: Int, into existing: Slice? = nil) throws -> Slice {
        let dest = try existing ?? temporary(count)
        try dispatch("elementwise", [a,b,dest], [op], count)
        return dest
    }
}


