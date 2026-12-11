import Foundation
import Metal
import Testing
@testable import QwenEngine

func withSmallGraph(_ run: (MetalGraph) throws -> Void) throws {
    let fm = FileManager.default, root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try fm.createDirectory(at:root,withIntermediateDirectories:false)
    defer { try? fm.removeItem(at:root) }
    try Data(#"{"weight_map":{}}"#.utf8).write(to:root.appendingPathComponent("model.safetensors.index.json"))
    try Data(#"{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":40},"quantization":{}}"#.utf8).write(to:root.appendingPathComponent("config.json"))
    try run(MetalGraph(Checkpoint(root)))
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil)) func sparseAttentionCutoffUsesMLXTieOrder() throws {
    try withSmallGraph { graph in
        for count in [512,513,637,1024,16384] {
            let scores = try graph.allocate(count), blocks = try graph.allocate(512)
            let values = (0..<count).map { Float(($0 / 5) % 13) }
            values.withUnsafeBytes { scores.pointer.copyMemory(from:$0.baseAddress!,byteCount:$0.count) }
            try graph.begin()
            try graph.dispatch("index_select",[scores,blocks],[count],128)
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
            try graph.dispatch("softmax_rows",[dense],[n],16*32)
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
