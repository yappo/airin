import Foundation
import Metal
import Testing
@testable import QwenEngine

func withSmallGraph(expertWeightMode: ExpertWeightMode? = nil, _ run: (MetalGraph) throws -> Void) throws {
    let fm = FileManager.default, root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at:root,withIntermediateDirectories:false)
    defer { try? fm.removeItem(at:root) }
    try Data(#"{"weight_map":{}}"#.utf8).write(to:root.appendingPathComponent("model.safetensors.index.json"))
    try Data(#"{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":40},"quantization":{}}"#.utf8).write(to:root.appendingPathComponent("config.json"))
    try run(MetalGraph(Checkpoint(root), expertWeightMode: expertWeightMode))
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil)) func sparseAttentionCutoffUsesMLXTieOrder() throws {
    try withSmallGraph { graph in
        for count in [512,513,637,1024,16384] {
            let scores = try graph.allocate(count), blocks = try graph.allocate(512)
            let values = (0..<count).map { Float(($0 / 5) % 13) }
            values.withUnsafeBytes { scores.pointer.copyMemory(from:$0.baseAddress!,byteCount:$0.count) }
            try graph.begin()
            try graph.dispatch("index_select",[scores,blocks],[count,count*4],128)
            try graph.finish()
            let actual = Array(UnsafeBufferPointer(start:blocks.pointer.assumingMemoryBound(to:UInt32.self),count:512)).map(Int.init)
            let expected = values.indices.sorted { (values[$0],$0) > (values[$1],$1) }.prefix(512).sorted()
            #expect(actual == expected)
        }
    }
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil)) func finishedMetalCommandsReleaseReplacedCache() throws {
    try withSmallGraph { graph in
        var state = try AttentionState(graph:graph, contextLength:512)
        for length in [768, 1024, 1280] {
            weak let previous: MTLBuffer? = state.keys.buffer
            try autoreleasepool {
                try graph.begin()
                try graph.dispatch("copy_floats",[state.values,state.keys],[],512)
                try graph.finish()
            }
            try autoreleasepool { state = try AttentionState(graph:graph,contextLength:length) }
            #expect(previous == nil)
        }
    }
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil)) func compactSoftmaxPreservesDenseLaneRounding() throws {
    try withSmallGraph { graph in
        // At length 16,387 all selected block indices have the same residue modulo eight.
        for n in [2049,2050,2051,16387,32768,65535] {
            let width = 2048 + n % 4
            let selected = (0..<512).map { UInt32($0 * (n/4) / 512) }
            let positions = selected.flatMap { b in (0..<4).map { Int(b)*4 + $0 } } + Array((n-n%4)..<n)
            let ids = try graph.allocate(512), dense = try graph.allocate(16*n), compact = try graph.allocate(16*width)
            selected.withUnsafeBytes { ids.pointer.copyMemory(from:$0.baseAddress!,byteCount:$0.count) }
            let a = dense.pointer.assumingMemoryBound(to:Float.self), b = compact.pointer.assumingMemoryBound(to:Float.self)
            a.initialize(repeating:-.infinity,count:16*n)
            for head in 0..<16 {
                for (slot,t) in positions.enumerated() {
                    let value = Float((t * 37 + head * 11) % 241 - 120) / 17
                    a[head*n+t] = value
                    b[head*width+slot] = value
                }
            }
            try graph.begin()
            try graph.dispatch("softmax_rows",[dense],[n,n],16*32)
            try graph.dispatch("sparse_softmax_rows",[compact,ids],[width,n],16*128)
            try graph.finish()
            let equal = (0..<16).allSatisfy { head in
                positions.enumerated().allSatisfy { slot,t in a[head*n+t].bitPattern == b[head*width+slot].bitPattern }
            }
            #expect(equal)
        }
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_ATTENTION_PARITY_CHECKPOINT"] != nil))
func committedHistoryPreservesFutureAttentionExactly() throws {
    let url = URL(fileURLWithPath:try #require(ProcessInfo.processInfo.environment["QWEN_ATTENTION_PARITY_CHECKPOINT"]))
    let graph = try MetalGraph(Checkpoint(url))
    let name = QwenDecoder.root + ".layers.3.self_attn"
    let input = try graph.allocate(16*2048)
    let ptr = input.pointer.assumingMemoryBound(to:Float.self)
    for i in 0..<16*2048 { ptr[i] = Float((i*19)%229-114)/128 }
    for capacity in [128,2080] {
        let full = try AttentionState(graph:graph,contextLength:capacity)
        let partial = try AttentionState(graph:graph,contextLength:capacity)
        for state in [full, partial] {
            for x in [state.keys,state.values,state.blockKeys,state.sum] { memset(x.pointer,0,x.buffer.length) }
        }
        var position = capacity > 2048 ? 2037 : 0
        for width in [1,3,8,16] {
            try graph.begin()
            _ = try full.apply(input,name:name,graph:graph,position:position,tokens:width)
            try graph.finish()
            try graph.begin()
            try partial.observe(input,name:name,graph:graph,position:position,tokens:width)
            try graph.finish()
            position += width
            for (a,b) in [(full.keys,partial.keys),(full.values,partial.values),(full.sum,partial.sum),(full.blockKeys,partial.blockKeys)] {
                #expect(memcmp(a.pointer,b.pointer,a.buffer.length)==0)
            }
        }
        func next(_ state: AttentionState) throws -> Data {
            try graph.begin()
            let output = try state.apply(input,name:name,graph:graph,position:position)
            try graph.finish()
            return Data(bytes:output.pointer,count:2048*4)
        }
        #expect(try next(full)==next(partial))
    }
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
func submittedLayersCompleteBeforeReuseOrReset() throws {
    try withSmallGraph { graph in
        let n = 16384
        let x = try graph.allocate(n), y = try graph.allocate(n), z = try graph.allocate(n)
        memset(x.pointer, 23, n * 4)
        try graph.begin()
        try graph.dispatch("copy_floats", [x,y], [], n)
        try graph.submitPrefix()
        try graph.dispatch("copy_floats", [y,z], [], n)
        try graph.finish()
        #expect(memcmp(x.pointer, z.pointer, n * 4) == 0)

        memset(y.pointer, 0, n * 4)
        try graph.begin()
        try graph.dispatch("copy_floats", [x,y], [], n)
        try graph.submitPrefix()
        try graph.dispatch("copy_floats", [y,z], [], n)
        graph.discard()
        #expect(memcmp(x.pointer, y.pointer, n * 4) == 0)
        try graph.begin()
        try graph.dispatch("copy_floats", [y,z], [], n)
        try graph.finish()
        #expect(memcmp(x.pointer, z.pointer, n * 4) == 0)
    }
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice()?.name == "Apple M4"))
func packedSelectionKeepsTiedBlocksInTimeOrderAndUsesEachQueryLength() throws {
    try withSmallGraph { g in
        // At 2049...2051 all complete blocks must be returned. In later
        // rows put large scores in the unavailable columns to expose leaks.
        for first in [2049, 2052, 4129, 32761, 65529, 262133] {
            let rows = 8, pitch = (first + rows - 1) / 4
            let scores = try g.allocate(pitch * rows)
            let blocks = try g.allocate(512 * rows)
            let data = scores.pointer.assumingMemoryBound(to:Float.self)
            var expected = [UInt32]()
            for t in 0..<rows {
                let count = (first + t) / 4
                let start = data.advanced(by:t * pitch)
                for i in 0..<pitch {
                    if i >= count { start[i] = .infinity }
                    else {
                        switch t % 4 {
                        case 0: start[i] = 0
                        case 1: start[i] = Float(bitPattern:0x3f80_0000 + UInt32(i * 117 % 53))
                        case 2: start[i] = Float((i * 29) % 1997)
                        default: start[i] = Float(i < 512 ? 100 : 0)
                        }
                    }
                }
                let selection = (0..<count).sorted { (start[$0],$0) > (start[$1],$1) }.prefix(512)
                expected += selection.sorted().map(UInt32.init)
            }
            try g.begin()
            try g.dispatch("index_select_packed",[scores,blocks],[pitch,first],rows * 256)
            try g.finish()
            let actual = UnsafeBufferPointer(start:blocks.pointer.assumingMemoryBound(to:UInt32.self),count:512 * rows)
            #expect(actual.elementsEqual(expected))
        }
        let one = try g.allocate(1)
        for args in [[65536,262144],[511,2049],[512,2052],[512,2048]] {
            try g.begin()
            #expect(throws:EngineError.self) { try g.dispatch("index_select_packed",[one,one],args,256) }
            g.discard()
        }
    }
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice()?.name == "Apple M4"))
func verificationOrdersIndependentWritesAcrossScratchReuseAndPrefixSubmission() throws {
    try withSmallGraph(expertWeightMode: .mapped) { g in
        try #require(g.parallelMix(2))
        let count = 32768
        let input = try g.allocate(count), one = try g.allocate(count), two = try g.allocate(count)
        let state = try g.allocate(count)
        let x = input.pointer.assumingMemoryBound(to: Float.self)
        for i in 0..<count {
            x[i] = Float(i % 4)
            one.pointer.assumingMemoryBound(to: Float.self)[i] = 1
            two.pointer.assumingMemoryBound(to: Float.self)[i] = 2
        }
        for verification in [false, true, true, false] {
            try g.begin(verification: verification)
            try g.dispatch("copy_floats", [input,state], [], count)
            for i in 0..<5 {
                if i == 2 { try g.submitPrefix() }
                g.resetScratch()
                let (left, right) = try g.independentProjections(enabled: true) {
                    (try g.element(3,state,one,count:count), try g.element(3,state,two,count:count))
                }
                _ = try g.element(3,left,right,count:count,into:state)
            }
            try g.finish()
            // Five applications of (x + 1) + (x + 2), all exact in BF16.
            let result = state.pointer.assumingMemoryBound(to: Float.self)
            #expect((0..<count).allSatisfy { result[$0] == 32 * x[$0] + 93 })
        }

        // A failed group must not leave an unordered encoder for the next request.
        try g.begin(verification: true)
        try g.dispatch("copy_floats", [one,state], [], count)
        try g.submitPrefix()
        #expect(throws: EngineError.self) {
            try g.independentProjections(enabled: true) { () throws -> Void in
                try g.dispatch("copy_floats", [two,state], [], count)
                throw EngineError("Interrupted verification")
            }
        }
        #expect(memcmp(one.pointer,state.pointer,count * MemoryLayout<Float>.stride) == 0)
        try g.begin(verification: true)
        try g.dispatch("copy_floats", [input,state], [], count)
        try g.finish()
        #expect(memcmp(input.pointer,state.pointer,count * MemoryLayout<Float>.stride) == 0)
    }
}
