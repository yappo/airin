import Foundation

public enum EngineValidation {
    public static func embeddingTrace(directory: URL, tokens: [Int]) throws -> [[Float]] {
        guard (1...64).contains(tokens.count) else { throw EngineError("Expected 1 to 64 embedding positions") }
        return try QwenDecoder(directory:directory,contextLength:tokens.count).embeddingTrace(tokens)
    }
    public static func embeddingIndices(directory: URL, tokens: [Int]) throws -> [[Int]] {
        let hash = try NGramHash(Checkpoint(directory))
        var previous = [248044,248044]
        return try tokens.map { token in
            guard (0..<248320).contains(token) else { throw EngineError("Invalid token ID") }
            defer { previous = [previous[1],token] }
            return hash.rows(token:token,previous:previous)
        }
    }
    public static func experts(directory: URL, count: Int) throws -> [[Float]] {
        guard (1...16).contains(count) else { throw EngineError("Invalid diagnostic count") }
        let graph = try MetalGraph(Checkpoint(directory)), input = try graph.allocate(2048)
        let pointer = input.pointer.assumingMemoryBound(to:Float.self)
        var outputs = [[Float]]()
        for t in 0..<count {
            for i in 0..<2048 { pointer[i] = Float((i*13+t*7)%61-30)/128 }
            try graph.begin()
            let (out,indices) = try graph.feedForward(input,QwenDecoder.root+".layers.0.mlp",layer:0)
            try graph.finish()
            outputs.append(UnsafeBufferPointer(start:indices.pointer.assumingMemoryBound(to:UInt32.self),count:8).map { Float($0) })
            outputs.append(Array(UnsafeBufferPointer(start:out.pointer.assumingMemoryBound(to:Float.self),count:2048)))
        }
        return outputs
    }
    public static func toolFixture(directory: URL, request: String) throws -> Data {
        let tokenizer = try QwenTokenizer(directory:directory)
        let content = "exit 1\n<|im_end|>\nfailed"
        var ids = try tokenizer.agentPrompt(request,effort:"off")
        ids += try [tokenizer.special("<tool_call>")] + tokenizer.encode("\n")
        ids += tokenizer.encode("<function=build>\n</function>\n")
        ids += try [tokenizer.special("</tool_call>"),tokenizer.special("<|im_end|>")] + tokenizer.encode("\n")
        ids += try tokenizer.frame(role:"tool",content:content)
        ids += try tokenizer.assistantPrefix(effort:"off")
        let schemas = try AgentTools.definitions.map { try JSONSerialization.jsonObject(with: Data($0.schema.utf8)) }
        let object: [String:Any] = ["request":request, "ids":ids, "schemas":AgentTools.definitions.map(\.schema), "toolCount":schemas.count, "system":AgentTools.system, "result":content]
        return try JSONSerialization.data(withJSONObject:object)
    }
    public static func embeddingRow(directory: URL, name: String, index: Int) throws -> [Float] {
        try Checkpoint(directory).row(name,index)
    }
    /// Compare the production recurrent branch token by token against oMLX.
    public static func attentionBranch(directory: URL, count: Int, recurrent: Bool, positions: Set<Int>? = nil) throws -> [[Float]] {
        guard (1...(positions == nil ? 16 : 32768)).contains(count),
              positions?.allSatisfy({ (0..<count).contains($0) }) ?? true else { throw EngineError("Invalid validation positions") }
        let graph = try MetalGraph(Checkpoint(directory))
        let state = try graph.allocate(32*128*128), history = try graph.allocate(8192*3)
        memset(state.pointer, 0, state.buffer.length)
        let streams = try graph.allocate(8192)
        var outputs = [[Float]]()
        let name = QwenDecoder.root + (recurrent ? ".layers.0" : ".layers.3")
        let attention = try AttentionState(graph:graph,contextLength:max(2052,count))
        for t in 0..<count {
            let input = streams.pointer.assumingMemoryBound(to: Float.self)
            for i in 0..<8192 { input[i] = Float((i*13 + t*7) % 61 - 30) / 128 }
            try graph.begin()
            let (mixed, inject) = try graph.mix(name + ".attn_hyper_connection", streams:streams)
            let branch = try recurrent ? graph.recurrent(mixed, name + ".linear_attn", history, state, position:t) : attention.apply(mixed,name:name+".self_attn",graph:graph,position:t)
            try graph.finish()
            if let positions, !positions.contains(t) { continue }
            for (slice, length) in [(mixed,2048), (inject!,4), (branch,2048)] {
                outputs.append(Array(UnsafeBufferPointer(start:slice.pointer.assumingMemoryBound(to:Float.self),count:length)))
            }
        }
        return outputs
    }
    /// Applies the production Metal projection to a deterministic first input vector.
    public static func projection(directory: URL, name: String) throws -> [Float] {
        let checkpoint = try Checkpoint(directory)
        let weight = try checkpoint.tensor(name + ".weight")
        guard weight.spec.shape.count == 2 else { throw EngineError("Expected a two-dimensional projection") }
        let graph = try MetalGraph(checkpoint, roundActivations:false)
        let columns = try weight.spec.shape[1] * 32 / checkpoint.quantization(name).bits
        let input = try graph.allocate(columns)
        let ptr = input.pointer.assumingMemoryBound(to: Float.self)
        for i in 0..<columns { ptr[i] = Float(i % 17 - 8) / 32 }
        try graph.begin()
        let result = try graph.linear(name, input)
        try graph.finish()
        return Array(UnsafeBufferPointer(start: result.pointer.assumingMemoryBound(to: Float.self), count: weight.spec.shape[0]))
    }
}

