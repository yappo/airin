import Foundation

struct AttentionState {
    static let cacheElementBytes = MemoryLayout<UInt16>.stride
    let keys: Slice
    let values: Slice
    let sum: Slice
    let blockKeys: Slice
    let contextLength: Int

    init(graph: MetalGraph, contextLength: Int) throws {
        self.contextLength = contextLength
        keys = try graph.allocateBytes(contextLength * 512 * Self.cacheElementBytes)
        values = try graph.allocateBytes(contextLength * 512 * Self.cacheElementBytes)
        sum = try graph.allocate(128)
        blockKeys = try graph.allocateBytes(max(1,contextLength/4) * 128 * Self.cacheElementBytes)
    }

    func apply(_ x: Slice, name: String, graph g: MetalGraph, position: Int, tokens: Int = 1, sums: Slice? = nil) throws -> Slice {
        let usesIndexer = contextLength > 2048
        let (queries, keys, values, index) = try g.independentProjections(enabled: usesIndexer && (2...8).contains(tokens)) {
            (try g.linear(name+".q_proj",x,tokens:tokens),
             try g.linear(name+".k_proj",x,tokens:tokens),
             try g.linear(name+".v_proj",x,tokens:tokens),
             usesIndexer ? try g.linear(name+".indexer.index_qk_proj",x,tokens:tokens) : nil)
        }
        let outputs = try g.temporary(tokens*4096)
        for t in 0..<tokens {
            try attend(queries.advanced(t*8192*4), key:keys.advanced(t*512*4), value:values.advanced(t*512*4),
                       index:index?.advanced(t*640*4), into:outputs.advanced(t*4096*4),
                       name:name, graph:g, position:position+t)
            if let sums { try g.dispatch("copy_floats",[sum,sums.advanced(t*128*4)],[],128) }
        }
        return try g.linear(name+".o_proj",outputs,tokens:tokens)
    }

    /// Advance only the state a future attention query can read.
    func observe(_ x: Slice, name: String, graph g: MetalGraph, position: Int, tokens: Int) throws {
        let usesIndexer = contextLength > 2048
        let (keys, values, index) = try g.independentProjections(enabled:usesIndexer && (2...8).contains(tokens)) {
            (try g.linear(name+".k_proj",x,tokens:tokens),
             try g.linear(name+".v_proj",x,tokens:tokens),
             usesIndexer ? try g.linear(name+".indexer.index_qk_proj",x,tokens:tokens) : nil)
        }
        for t in 0..<tokens {
            try store(key:keys.advanced(t*512*4),value:values.advanced(t*512*4),
                      index:index?.advanced(t*640*4),name:name,graph:g,position:position+t)
        }
    }

    private func store(key: Slice, value: Slice, index: Slice?, name: String,
                       graph g: MetalGraph, position: Int) throws {
        let k = try g.norm(key,weight:name+".k_norm",groups:2,width:256,shared:true)
        let offset = position * 512 * Self.cacheElementBytes
        try g.dispatch("rope_cache",[k,keys.advanced(offset)],[256,position],512)
        try g.dispatch("store_values",[value,values.advanced(offset)],[],512)
        if let index {
            let avg = try g.temporary(128)
            try g.dispatch("index_pool",[index.advanced(512*4),sum,avg],[position],128)
            if (position+1).isMultiple(of:4) {
                let norm = try g.norm(avg,weight:name+".indexer.k_layernorm",groups:1,width:128,shared:true)
                try g.dispatch("rope_cache",[norm,blockKeys.advanced((position/4)*128*Self.cacheElementBytes)],[128,position-3],128)
            }
        }
    }

    private func attend(_ packed: Slice, key: Slice, value: Slice, index projection: Slice?, into out: Slice,
                        name: String, graph g: MetalGraph, position: Int) throws {
        let n = position + 1
        let query = try g.temporary(4096), gate = try g.temporary(4096)
        try g.dispatch("split_query",[packed,query,gate],[],4096)
        let q = try g.norm(query,weight:name+".q_norm",groups:16,width:256,shared:true)
        let rotated = try g.temporary(4096)
        try g.dispatch("rope",[q,rotated],[256,position],4096)
        try store(key:key,value:value,index:projection,name:name,graph:g,position:position)
        let width = n > 2048 ? 2048 + n % 4 : n
        let scores = try g.temporary(16 * width)
        var blocks = scores
        if let projection, n > 2048 {
            let norm = try g.norm(projection,weight:name+".indexer.q_layernorm",groups:4,width:128,shared:true)
            let qr = try g.temporary(512), blockScores = try g.temporary(n/4)
            blocks = try g.temporary(512)
            try g.dispatch("rope",[norm,qr],[128,position],512)
            try g.dispatch("index_scores",[qr,blockKeys,blockScores],[],(n/4)*32)
            try g.dispatch("index_select",[blockScores,blocks],[n/4],128)
        }
        try g.dispatch("score_keys",[rotated,keys,scores,blocks],[width,n],4*width*32)
        if n > 2048 {
            try g.dispatch("sparse_softmax_rows",[scores,blocks],[width,n],16*128)
        } else {
            try g.dispatch("softmax_rows",[scores],[width],16*32)
        }
        try g.dispatch("attend",[scores,values,gate,out,blocks],[width,n],4096)
    }
}
