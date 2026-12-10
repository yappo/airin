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

    func apply(_ x: Slice, name: String, graph g: MetalGraph, position: Int) throws -> Slice {
        let n = position + 1
        let packed = try g.linear(name+".q_proj",x)
        let query = try g.temporary(4096), gate = try g.temporary(4096)
        try g.dispatch("split_query",[packed,query,gate],[],4096)
        let q = try g.norm(query,weight:name+".q_norm",groups:16,width:256,shared:true)
        let k = try g.norm(g.linear(name+".k_proj",x),weight:name+".k_norm",groups:2,width:256,shared:true)
        let v = try g.linear(name+".v_proj",x)
        let rotated = try g.temporary(4096)
        try g.dispatch("rope",[q,rotated],[256,position],4096)
        let offset = position * 512 * Self.cacheElementBytes
        try g.dispatch("rope_cache",[k,keys.advanced(offset)],[256,position],512)
        try g.dispatch("store_values",[v,values.advanced(offset)],[],512)
        let width = n > 2048 ? 2048 + n % 4 : n
        let scores = try g.temporary(16 * width), out = try g.temporary(4096)
        var blocks = scores
        if contextLength > 2048 {
            let index = name + ".indexer"
            let projection = try g.linear(index+".index_qk_proj",x)
            let avg = try g.temporary(128)
            try g.dispatch("index_pool",[projection.advanced(512*4),sum,avg],[position],128)
            if n % 4 == 0 {
                let norm = try g.norm(avg,weight:index+".k_layernorm",groups:1,width:128,shared:true)
                try g.dispatch("rope_cache",[norm,blockKeys.advanced((n/4-1)*128*Self.cacheElementBytes)],[128,n-4],128)
            }
            if n > 2048 {
                let norm = try g.norm(projection,weight:index+".q_layernorm",groups:4,width:128,shared:true)
                let qr = try g.temporary(512), blockScores = try g.temporary(n/4)
                blocks = try g.temporary(512)
                try g.dispatch("rope",[norm,qr],[128,position],512)
                try g.dispatch("index_scores",[qr,blockKeys,blockScores],[],(n/4)*32)
                try g.dispatch("index_select",[blockScores,blocks],[n/4],128)
            }
        }
        try g.dispatch("score_keys",[rotated,keys,scores,blocks],[width,n],16*width*32)
        if n > 2048 {
            try g.dispatch("sparse_softmax_rows",[scores,blocks],[width,n],16*32)
        } else {
            try g.dispatch("softmax_rows",[scores],[width],16*32)
        }
        try g.dispatch("attend",[scores,values,gate,out,blocks],[width,n],4096)
        return try g.linear(name+".o_proj",out)
    }
}
