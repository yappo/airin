import Foundation
import Metal

struct Slice {
    let buffer: MTLBuffer
    let offset: Int
    var fileBacked = false
    // Optional read-only view of four BF16 activations in the current
    // scratch arena. A subslice never inherits a panel for the whole input.
    var panel: (offset: Int, columns: Int, tokens: Int)?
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
    private let roundsActivations: Bool
    private let useConcurrentMix: Bool
    private static let widePromptTokens = 64

    // Each threadgroup computes 32 output rows for up to eight tokens.
    // The narrow kernel handles four stripes per SIMD group instead of two.
    private enum MatrixProjection: String {
        case dense = "affine_q8_matrix"
        case narrow = "affine_q8_narrow"
        case vocabulary = "vocabulary_matrix"

        var groupSize: Int { self == .narrow ? 256 : 512 }

        func threads(rows: Int, tokens: Int) -> Int {
            rows / 32 * ((tokens + 7) / 8) * groupSize
        }

        func validate(_ params: [Int], count: Int) throws {
            let tokenIndex = self == .vocabulary ? 2 : 4
            let minimum = self == .vocabulary ? 5 : 6
            guard params.count == tokenIndex + 2, params[0] > 0, params[0].isMultiple(of:32),
                  params[1] > 0, params[1].isMultiple(of:256),
                  (minimum...widePromptTokens).contains(params[tokenIndex]),
                  count == threads(rows:params[0],tokens:params[tokenIndex]) else {
                throw EngineError("Invalid matrix projection shape")
            }
            if self != .vocabulary {
                // All stripes of a SIMD group share a single quantization group.
                guard params[2] == 8, params[3] >= (self == .narrow ? 32 : 16),
                      params[3].nonzeroBitCount == 1, params[1].isMultiple(of:params[3]) else {
                    throw EngineError("Invalid matrix quantization")
                }
            }
        }
    }
    private static let baseScratchBytes = 24 * 1024 * 1024
    // Includes space to compare all 64 vocabulary rows in diagnostics.
    private static let wideScratchBytes = 80 * 1024 * 1024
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
    private enum DispatchOrder { case serial, barriers, independent }
    private var dispatchOrder = DispatchOrder.serial
    private var submitted = [MTLCommandBuffer]()

    init(_ checkpoint: Checkpoint, roundActivations: Bool = true, expertWeightMode: ExpertWeightMode? = nil) throws {
        self.expertWeightMode = try expertWeightMode ?? ExpertWeightMode.configured()
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue(),
              let url = Bundle.module.url(forResource: "Qwen", withExtension: "metal", subdirectory: "Shaders") else {
            throw EngineError("Metal device, queue, or shader resources unavailable")
        }
        let wide = roundActivations && self.expertWeightMode == .mapped && device.name == "Apple M4"
        useConcurrentMix = wide
        let large = wide ? device.makeBuffer(length: Self.wideScratchBytes, options: .storageModeShared) : nil
        guard let scratch = large ?? device.makeBuffer(length: Self.baseScratchBytes, options: .storageModeShared) else {
            throw EngineError("Cannot allocate Metal scratch space")
        }
        self.device = device; self.queue = queue; self.scratch = scratch; self.checkpoint = checkpoint
        roundsActivations = roundActivations
        var bf16 = roundActivations
        activationPrecision = MTLFunctionConstantValues()
        activationPrecision.setConstantValue(&bf16, type:.bool, index:0)
        if let compiled = Bundle.main.url(forResource: "Qwen", withExtension: "metallib"),
           let binary = try? device.makeLibrary(URL: compiled) {
            library = binary
        } else {
            let source = try String(contentsOf: url, encoding: .utf8)
            let options = MTLCompileOptions()
            options.mathMode = .safe
            if large != nil, let optimized = try? device.makeLibrary(source:source, options:options) {
                library = optimized
            } else {
                // A compiler without matrix fragment access can still use all
                // the ordinary projection kernels.
                options.preprocessorMacros = ["QWEN_DISABLE_MATRIX": NSNumber(value:1)]
                library = try device.makeLibrary(source:source, options:options)
            }
        }
        if large != nil, let pipeline = try? checkedMatrixProjection() {
            pipelines[MatrixProjection.dense.rawValue] = pipeline
            // Optional specializations use the same checked fragment layout.
            // Leave the original projections available if either is unsupported.
            for kernel in [MatrixProjection.narrow, .vocabulary] {
                let name = kernel.rawValue
                if let function = try? library.makeFunction(name:name,constantValues:activationPrecision),
                   let extra = try? device.makeComputePipelineState(function:function),
                   extra.threadExecutionWidth == 32, extra.maxTotalThreadsPerThreadgroup >= kernel.groupSize {
                    pipelines[name] = extra
                }
            }
        }
    }

    var usesMatrixProjection: Bool { pipelines[MatrixProjection.dense.rawValue] != nil }
    var usesNarrowProjection: Bool { pipelines[MatrixProjection.narrow.rawValue] != nil }
    var usesVocabularyMatrix: Bool { pipelines[MatrixProjection.vocabulary.rawValue] != nil }
    var promptWidth: Int {
        guard expertWeightMode == .mapped else { return 1 }
        return usesMatrixProjection ? Self.widePromptTokens : 16
    }

    // A GPU or compiler with a different lane layout must keep the scalar
    // implementation. Also check how simd_sum combines the FP32 lanes.
    private func checkedMatrixProjection() throws -> MTLComputePipelineState? {
        guard device.maxThreadgroupMemoryLength >= 16384,
              let probe = library.makeFunction(name:"check_matrix_layout") else { return nil }
        let check = try device.makeComputePipelineState(function:probe)
        let inputBytes = 64 * MemoryLayout<UInt16>.stride
        let outputBytes = 65 * MemoryLayout<Float>.stride
        guard check.threadExecutionWidth == 32, check.maxTotalThreadsPerThreadgroup >= 32,
              let buf = device.makeBuffer(length:inputBytes + outputBytes,options:.storageModeShared),
              let cmd = queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else { return nil }
        enc.setComputePipelineState(check)
        enc.setBuffer(buf,offset:0,index:0)
        enc.setBuffer(buf,offset:inputBytes,index:1)
        enc.dispatchThreadgroups(MTLSize(width:1,height:1,depth:1),
                                 threadsPerThreadgroup:MTLSize(width:32,height:1,depth:1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        guard cmd.status == .completed else { return nil }
        let input = buf.contents().assumingMemoryBound(to:UInt16.self)
        let output = buf.contents().advanced(by:inputBytes).assumingMemoryBound(to:Float.self)
        for i in 0..<64 {
            guard input[i] == UInt16(Float(i).bitPattern >> 16), output[i] == Float(i) else { return nil }
        }
        guard output[64] == 1 else { return nil }
        let function = try library.makeFunction(name:MatrixProjection.dense.rawValue,constantValues:activationPrecision)
        let pipeline = try device.makeComputePipelineState(function:function)
        guard pipeline.threadExecutionWidth == 32, pipeline.maxTotalThreadsPerThreadgroup >= MatrixProjection.dense.groupSize else { return nil }
        return pipeline
    }

    // Successful command buffers are submitted serially by this graph.
    let measuresDecodeGPU = ProcessInfo.processInfo.environment["QWEN_MEASURE_GPU"] == "1"
    private(set) var commandGPUSeconds: Double = 0
    private(set) var missingGPUIntervals = 0

    func begin(verification: Bool = false) throws {
        // On the M4 each verification uses hundreds of short, independent
        // projection groups. Keep one encoder per command buffer and order
        // all dependent accesses to the shared scratch buffer explicitly.
        let concurrent = verification && useConcurrentMix && activeStageProfiler == nil
        guard command == nil, let cmd = queue.makeCommandBuffer(),
              let enc = cmd.makeComputeCommandEncoder(dispatchType: concurrent ? .concurrent : .serial) else {
            throw EngineError("Cannot begin GPU work")
        }
        command = cmd; encoder = enc
        dispatchOrder = concurrent ? .barriers : .serial
        resetScratch()
    }
    deinit { discard() }

    // The streams and scratch buffer use tracked resources on one queue.
    // Let the GPU start the first layers while Swift encodes the rest.
    func submitPrefix() throws {
        guard activeStageProfiler == nil, dispatchOrder != .independent,
              let command, let encoder else { throw EngineError("Invalid GPU prefix") }
        encoder.endEncoding()
        command.commit()
        submitted.append(command)
        self.command = nil
        self.encoder = nil
        try begin(verification: dispatchOrder == .barriers)
    }

    func finish() throws {
        guard dispatchOrder != .independent, let command, let encoder else { throw EngineError("No active GPU work") }
        encoder.endEncoding()
        command.commit()
        submitted.append(command)
        defer { submitted.removeAll(keepingCapacity:true) }
        for buffer in submitted { buffer.waitUntilCompleted() }
        self.command = nil
        self.encoder = nil
        dispatchOrder = .serial
        for buffer in submitted {
            if let error = buffer.error { throw error }
            guard buffer.status == .completed else { throw EngineError("Incomplete GPU work") }
        }
        try activeStageProfiler?.resolveCompletedCommand()
        if measuresDecodeGPU {
            // Measure the union of command intervals. Leave idle gaps out
            // of GPU time, while decode wall time still includes them.
            var previousEnd = 0.0
            for buffer in submitted.sorted(by: { $0.gpuStartTime < $1.gpuStartTime }) {
                let start = buffer.gpuStartTime, end = buffer.gpuEndTime
                guard start > 0, end >= start else { missingGPUIntervals += 1; continue }
                commandGPUSeconds += max(0, end - max(start,previousEnd))
                previousEnd = max(previousEnd,end)
            }
        }
    }
    func resetScratch() { used = 0 }

    /// Call immediately after producing BF16 activations, before any
    /// independent projection encoders. A panel lives as long as that input.
    func preparePanel(_ input: Slice, columns: Int, tokens: Int) throws -> Slice {
        guard tokens >= 4, tokens <= promptWidth, roundsActivations, columns.isMultiple(of:256) else { return input }
        let octets = columns / 8 * ((tokens + 3) / 4)
        let tile = try temporary(octets * 5 * 4)
        try dispatch("prepare_bf_panel", [input, tile], [columns,tokens], octets)
        var result = input
        result.panel = (tile.offset, columns, tokens)
        return result
    }

    /// The closure may only read existing inputs and write disjoint new projections.
    /// The next consumer waits for all writes in this group.
    func independentProjections<Result>(enabled: Bool, _ encode: () throws -> Result) throws -> Result {
        guard enabled, activeStageProfiler == nil else { return try encode() }
        guard let command, let current = encoder else { throw EngineError("No active GPU work") }
        guard dispatchOrder != .independent else { throw EngineError("Nested independent projections") }
        let previous = dispatchOrder
        if previous == .serial {
            current.endEncoding()
            encoder = command.makeComputeCommandEncoder(dispatchType: .concurrent)
        }
        guard let parallel = encoder else { throw EngineError("Cannot begin independent projections") }
        dispatchOrder = .independent
        let result: Result
        do {
            result = try encode()
        } catch {
            discard()
            throw error
        }
        dispatchOrder = previous
        if previous == .barriers {
            parallel.memoryBarrier(scope: .buffers)
        } else {
            parallel.endEncoding()
            encoder = command.makeComputeCommandEncoder()
            guard encoder != nil else { throw EngineError("Cannot resume serial GPU work") }
        }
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
        dispatchOrder = .serial
        // A failed encode must not leave writes racing the next reset.
        for buffer in submitted { buffer.waitUntilCompleted() }
        submitted.removeAll(keepingCapacity:true)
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
        let matrix = MatrixProjection(rawValue:name)
        let pipeline: MTLComputePipelineState
        if let cached = pipelines[name] { pipeline = cached }
        else {
            guard matrix == nil else { throw EngineError("Matrix layout not verified") }
            let function = try library.makeFunction(name:name, constantValues:activationPrecision)
            pipeline = try device.makeComputePipelineState(function: function)
            pipelines[name] = pipeline
        }
        try matrix?.validate(params,count:threads)
        encoder.setComputePipelineState(pipeline)
        let requiresOffsets = name == "affine_mv" || name == "affine_mv_four" || name == "affine_prompt"
            || name == "affine_q8_2" || name == "affine_q8_3" || name == "affine_q8_4" || name == "affine_q8_tiles"
            || matrix == .dense || matrix == .narrow
            || name == "router_tiles" || name == "draft_rows" || name == "canonical_pair_down" || name == "canonical_pair_gate"
            || name == "stream_projection_8192" || name == "grouped_expert_down"
            || name == "grouped_expert_gate" || name == "prepared_expert_gate"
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
        let group: Int
        if name == "index_select_packed" {
            guard params.count == 2, (512...Int(UInt16.max)).contains(params[0]), params[1] > 2048,
                  threads.isMultiple(of:256), (params[1] + threads/256 - 1)/4 <= params[0],
                  pipeline.threadExecutionWidth == 32, pipeline.maxTotalThreadsPerThreadgroup >= 256 else {
                throw EngineError("Invalid block selection shape")
            }
            group = 256
        } else {
            group = matrix?.groupSize ?? min(128, pipeline.maxTotalThreadsPerThreadgroup, threads)
        }
        encoder.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: group, height: 1, depth: 1))
        if dispatchOrder == .barriers { encoder.memoryBarrier(scope: .buffers) }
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
            let kernel: String, source: Slice
            if let panel = input.panel, panel.columns == columns, panel.tokens == tokens {
                source = Slice(buffer:scratch, offset:panel.offset)
                // A verification wider than four positions can score both
                // panels with one read of the existing packed Q6 weights.
                if (5...8).contains(tokens), usesVocabularyMatrix {
                    let projection = MatrixProjection.vocabulary
                    try dispatch(projection.rawValue, [tiles,source,out], [rows,columns,tokens,output.rawValue],
                                 projection.threads(rows:rows,tokens:tokens))
                    return out
                }
                kernel = "vocabulary_panel"
            } else {
                kernel = "vocabulary_projection"
                source = input
            }
            try dispatch(kernel, [tiles, source, out], [rows, columns, tokens, output.rawValue],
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
            let kernel: String
            let source: Slice
            // The two 32-row recurrent projections also reuse weights across positions.
            let smallProjection = rows == 32 && cols == 2048 && q.group == 64 && usesMatrixProjection
            let pairedRows = q.bits == 8 && (rows >= 128 || smallProjection) && rows.isMultiple(of:2)
            if pairedRows, cols.isMultiple(of:256),
               tokens == 2 || tokens == 3 {
                kernel = tokens == 2 ? "affine_q8_2" : "affine_q8_3"
                source = input
            } else if pairedRows,
                      let panel = input.panel, panel.columns == cols, panel.tokens == tokens {
                source = Slice(buffer:scratch, offset:panel.offset)
                // Large projections can amortize the transpose for a single
                // nearly full 8-position tile. Keep 9...12 on four-wide tiles.
                let matrixWidth = (6...8).contains(tokens) || (13...Self.widePromptTokens).contains(tokens)
                let large = rows >= 512 || cols > 2048
                if matrixWidth, large, rows.isMultiple(of:32),
                   q.group >= 16, q.group.nonzeroBitCount == 1,
                   usesMatrixProjection {
                    let projection: MatrixProjection = cols == 256 && q.group >= 32 && usesNarrowProjection
                        ? .narrow : .dense
                    try dispatch(projection.rawValue, [weights[0],weights[1],weights[2],source,out],
                                 [rows,cols,q.bits,q.group,tokens,output.rawValue],
                                 projection.threads(rows:rows,tokens:tokens))
                    return out
                }
                kernel = tokens == 4 ? "affine_q8_4" : "affine_q8_tiles"
            } else {
                kernel = "affine_prompt"
                source = input
            }
            let count = ((rows + 1) / 2) * ((tokens + 3) / 4) * 32
            try dispatch(kernel, [weights[0], weights[1], weights[2], source, out],
                         [rows,cols,q.bits,q.group,tokens,output.rawValue], count)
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
        } else if cols == 2048, rows == 256, tokens > 4, usesMatrixProjection {
            try dispatch("router_tiles", [weights[0],input,out], [cols,output.rawValue,rows,tokens],
                         rows * 32 * ((tokens + 3) / 4))
        } else if cols == 2048, rows == 256, (1...4).contains(tokens) {
            try dispatch("router_\(tokens)", [weights[0],input,out], [cols,output.rawValue,rows], rows * 32)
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

    func parallelMix(_ tokens: Int) -> Bool {
        useConcurrentMix && (2...8).contains(tokens)
    }

    /// The router and the shared expert always read the same mixed stream.
    /// Only the routed experts depend on the router's selection.
    func sharedProjections(_ name: String, _ input: Slice, tokens: Int) throws
        -> (router: Slice, scalar: Slice, activated: Slice) {
        let shared = name + ".shared_expert"
        let gateName = shared + ".gate_proj", upName = shared + ".up_proj"
        let gate = try matrix(gateName,mapped:true), up = try matrix(upName,mapped:true)
        guard gate.rank == 2, up.rank == 2, gate.rows == up.rows, gate.columns == up.columns else {
            throw EngineError("Incompatible expert projections: " + shared)
        }
        let (router, gates, values, scalar) = try independentProjections(enabled:true) {
            (try linear(name+".gate",input,tokens:tokens),
             try linear(gateName,input,tokens:tokens),
             try linear(upName,input,tokens:tokens),
             try linear(name+".shared_expert_gate",input,tokens:tokens))
        }
        let hidden = try element(1,gates,values,count:tokens * gate.rows)
        return (router,scalar,try preparePanel(hidden,columns:gate.rows,tokens:tokens))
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
            var source = input
            let kernel: String
            if paired == nil {
                kernel = "gated_experts"
            } else if gate.rows != 512 || gate.columns != 2048 {
                kernel = "canonical_pair_gate"
            } else if let panel = input.panel, panel.columns == gate.columns, panel.tokens == tokens {
                // Only inputs already rounded to BF16 can have a dense panel.
                source = try temporary(tokens * (gate.columns / 256) * 160)
                try dispatch("prepare_expert_gate", [input,source], [], tokens*gate.columns/8)
                kernel = "prepared_expert_gate"
            } else {
                kernel = "grouped_expert_gate"
            }
            try dispatch(kernel,
                         [g[0],g[1],g[2],u[0],u[1],u[2],source,paired ?? route?.indices ?? input,out],
                         [gate.rows,gate.columns,q.bits,q.group,route == nil ? 0 : 1], count*16)
            return out
        }
        let gates = try linear(gateName,input,route:route,tokens:tokens)
        let values = try linear(upName,input,route:route,tokens:tokens)
        let result = try element(1,gates,values,count:count)
        return try route == nil ? preparePanel(result,columns:gate.rows,tokens:tokens) : result
    }

    func norm(_ input: Slice, weight name: String, groups: Int, width: Int, shared: Bool, fold: Bool = true, tokens: Int = 1) throws -> Slice {
        let count = tokens * groups
        let output = try temporary(count * width)
        let weights = try weight(name + ".weight")
        let params = [width, shared ? 0 : 1, fold ? 1 : 0, groups]
        if width == 2048, tokens <= 3 {
            // A handful of streams would otherwise leave most of the GPU
            // idle. Parallelize the scaling over all 2048 channels.
            let inverse = try temporary(count)
            try dispatch("stream_factors", [input,inverse], [], count * 32)
            try dispatch("apply_stream_factors", [input,weights,output,inverse], params, count * width)
        } else if width == 2048 {
            try dispatch("stream_norm", [input,weights,output], params, count * 128)
        } else {
            try dispatch("norm", [input,weights,output], params, count * 32)
        }
        return output
    }
    func element(_ op: Int, _ a: Slice, _ b: Slice, count: Int, into existing: Slice? = nil) throws -> Slice {
        let dest = try existing ?? temporary(count)
        try dispatch("elementwise", [a,b,dest], [op], count)
        return dest
    }
}


