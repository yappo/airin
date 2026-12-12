import Foundation
import Metal
import Testing
@testable import QwenEngine

@Test func contextChoicesFollowExpertMemoryMode() throws {
    for mode in [ExpertWeightMode.mapped, .selected, .hybrid] {
        #expect(try QwenDecoder.selectedContextLength(nil,expertWeightMode:mode) == 32768)
        #expect(throws: EngineError.self) {
            try QwenDecoder.selectedContextLength("131072",expertWeightMode:mode)
        }
    }
    #expect(try QwenDecoder.selectedContextLength("65536",expertWeightMode:.selected) == 65536)
    #expect(try QwenDecoder.selectedContextLength("65536",expertWeightMode:.mapped) == 65536)
    #expect(throws: EngineError.self) {
        try QwenDecoder.selectedContextLength("65536",expertWeightMode:.hybrid)
    }
}

// The manifest fixes the tensor sizes for this checkpoint. Exercise the
// public initializer with the same reservation that a 64K request uses.
@Test(.enabled(if: ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"] != nil))
func mappedLongContextReservesPinnedTextWeights() throws {
    let path = try #require(ProcessInfo.processInfo.environment["QWEN_PREFILL_PARITY_MODEL"])
    let directory = URL(fileURLWithPath: path)
    let decoder = try QwenDecoder(directory: directory, contextLength: 65536, expertWeightMode: .mapped)
    #expect(decoder.remainingTokens == 65536)
    #expect(try decoder.weights.mappedTextBytes() == 20_981_246_848)
}

// All elements of a plane have the expert ID as their 4-bit quantized value.
// A nonsequential route checks both plane ordering and per-expert inputs.
@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
func selectedPlanesPreserveRouterOrderAndScratch() throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at:root,withIntermediateDirectories:false)
    defer { try? FileManager.default.removeItem(at:root) }
    let name = "layer.switch_mlp.gate_proj"
    var body = Data(), header = [String:Any](), index = [String:String]()
    func add(_ projection: String, _ suffix: String, dtype: String, shape: [Int], bytes: Data) {
        let key = "layer.switch_mlp." + projection + "." + suffix
        header[key] = ["dtype":dtype,"shape":shape,"data_offsets":[body.count,body.count + bytes.count]]
        index[key] = "fixture.safetensors"
        body.append(bytes)
    }
    var packed = Data()
    for expert in 0..<16 { packed.append(Data(repeating:UInt8(expert * 17),count:16)) }
    let scales = [UInt16](repeating:0x3f80,count:16)
    for projection in ["gate_proj","up_proj","down_proj"] {
        add(projection,"weight",dtype:"U32",shape:[16,1,4],bytes:packed)
        add(projection,"scales",dtype:"BF16",shape:[16,1,1],bytes:scales.withUnsafeBytes { Data($0) })
        add(projection,"biases",dtype:"BF16",shape:[16,1,1],bytes:Data(repeating:0,count:32))
    }
    let metadata = try JSONSerialization.data(withJSONObject:header)
    var size = UInt64(metadata.count).littleEndian
    try (withUnsafeBytes(of:&size) { Data($0) } + metadata + body).write(to:root.appendingPathComponent("fixture.safetensors"))
    try JSONSerialization.data(withJSONObject:["weight_map":index]).write(to:root.appendingPathComponent("model.safetensors.index.json"))
    try Data(#"{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":40},"quantization":{"mode":"affine","bits":4,"group_size":32}}"#.utf8)
        .write(to:root.appendingPathComponent("config.json"))
    for (mode,layer) in [(ExpertWeightMode.selected,0), (.hybrid,0), (.hybrid,3)] {
        let graph = try MetalGraph(Checkpoint(root),expertWeightMode:mode)
        for route in [[9,0,15,4,5,12,1,3],[13,8,6,2,10,14,7,5],[5,7,14,10,2,6,8,13]] {
            try graph.begin()
            let input = try graph.temporary(8 * 32), ids = try graph.temporary(8)
            for slot in route.indices {
                ids.pointer.assumingMemoryBound(to:UInt32.self)[slot] = UInt32(route[slot])
                for i in 0..<32 { input.pointer.assumingMemoryBound(to:Float.self)[slot*32+i] = Float(slot+1) }
            }
            let projectionRoute = try graph.expertRoute(ids,layer:layer)
            #expect((projectionRoute.selected != nil) == (mode == .selected || layer == 3))
            let result = try graph.linear(name,input,route:projectionRoute,perExpert:true)
            try graph.finish()
            let actual = Array(UnsafeBufferPointer(start:result.pointer.assumingMemoryBound(to:Float.self),count:8))
            let expected = route.enumerated().map { roundedBF16(Float(32 * ($0.offset+1) * $0.element)) }
            #expect(actual == expected)
        }
    }
}
