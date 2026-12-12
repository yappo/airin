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
        let (queries, k, v, index) = try g.independentProjections(enabled: usesIndexer && (2...8).contains(tokens)) {
            (try g.linear(name+".q_proj",x,tokens:tokens),
             try g.linear(name+".k_proj",x,tokens:tokens),
             try g.linear(name+".v_proj",x,tokens:tokens),
             usesIndexer ? try g.linear(name+".indexer.index_qk_proj",x,tokens:tokens) : nil)
        }
        let query = try g.temporary(tokens*4096), gate = try g.temporary(tokens*4096)
        try g.dispatch("split_query",[queries,query,gate],[],tokens*4096)
        let q = try g.norm(query,weight:name+".q_norm",groups:16,width:256,shared:true,tokens:tokens)
        let rotated = try g.temporary(tokens*4096)
        try g.dispatch("rope_queries",[q,rotated],[256,position,4096,1],tokens*4096)
        let dense = min(tokens, max(0, 2048 - position))
        let sparse = tokens - dense
        let indexQueries = try sparse > 0 ? g.temporary(sparse*512) : nil
        try store(key:k,value:v,index:index,name:name,graph:g,position:position,tokens:tokens,
                  sums:sums,indexQueries:indexQueries,skipQueries:dense)

        // Each row is padded to a common capacity. Its visible keys end at
        // position + t, even though all rows in the chunk have been stored.
        let pitch = sparse == 0 ? position + tokens : 2051
        let scores = try g.temporary(tokens * 16 * pitch)
        let blocks = try g.temporary(tokens * 512)
        let sparseBlocks = blocks.advanced(dense * 512 * 4)
        if let indexQueries {
            let norm = try g.norm(indexQueries,weight:name+".indexer.q_layernorm",groups:4,width:128,shared:true,tokens:sparse)
            let qr = try g.temporary(sparse*512)
            let stride = (position + tokens) / 4
            let blockScores = try g.temporary(sparse * stride)
            let first = position + dense
            try g.dispatch("rope",[norm,qr],[128,first,512,1],sparse*512)
            try g.dispatch("index_scores",[qr,blockKeys,blockScores],[stride,first+1],sparse*stride*32)
            let packed = g.usesMatrixProjection && stride <= Int(UInt16.max)
            try g.dispatch(packed ? "index_select_packed" : "index_select",
                           [blockScores,sparseBlocks],[stride,first+1],sparse * (packed ? 256 : 128))
        }
        let layout = [pitch,position+1]
        try g.dispatch("score_keys",[rotated,keys,scores,blocks],layout,tokens*2*((pitch+1)/2)*32)
        if dense > 0 {
            try g.dispatch("softmax_rows",[scores],layout,dense*16*32)
        }
        if sparse > 0 {
            try g.dispatch("sparse_softmax_rows",[scores.advanced(dense*16*pitch*4),sparseBlocks],
                           [pitch,position+dense+1],sparse*16*128)
        }
        let outputs = try g.temporary(tokens*4096)
        // A single KV head feeds eight query heads. For short batches split
        // the work further to keep enough independent threads in flight.
        let heads = tokens <= 4 ? 2 : 8
        try g.dispatch(heads == 2 ? "attend_2" : "attend_8",
                       [scores,values,gate,outputs,blocks],layout,tokens*4096/heads)
        return try g.linear(name+".o_proj",g.preparePanel(outputs,columns:4096,tokens:tokens),tokens:tokens)
    }

    /// Advance only the state a future attention query can read.
    func observe(_ x: Slice, name: String, graph g: MetalGraph, position: Int, tokens: Int) throws {
        let usesIndexer = contextLength > 2048
        let (keys, values, index) = try g.independentProjections(enabled:usesIndexer && (2...8).contains(tokens)) {
            (try g.linear(name+".k_proj",x,tokens:tokens),
             try g.linear(name+".v_proj",x,tokens:tokens),
             usesIndexer ? try g.linear(name+".indexer.index_qk_proj",x,tokens:tokens) : nil)
        }
        try store(key:keys,value:values,index:index,name:name,graph:g,position:position,tokens:tokens)
    }

    private func store(key: Slice, value: Slice, index: Slice?, name: String, graph g: MetalGraph,
                       position: Int, tokens: Int, sums: Slice? = nil,
                       indexQueries: Slice? = nil, skipQueries: Int = 0) throws {
        let k = try g.norm(key,weight:name+".k_norm",groups:2,width:256,shared:true,tokens:tokens)
        let offset = position * 512 * Self.cacheElementBytes
        try g.dispatch("rope_cache",[k,keys.advanced(offset)],[256,position,512,1],tokens*512)
        try g.dispatch("store_values",[value,values.advanced(offset)],[],tokens*512)
        guard let index else { return }
        let first = position / 4, complete = (position + tokens) / 4 - first
        let averages = try g.temporary(max(1,complete)*128)
        try g.dispatch("index_pool",[index,sum,averages,sums ?? sum,indexQueries ?? averages],
                       [position,tokens,sums == nil ? 0 : 1,indexQueries == nil ? tokens : skipQueries],128)
        if complete > 0 {
            let norm = try g.norm(averages,weight:name+".indexer.k_layernorm",groups:1,width:128,shared:true,tokens:complete)
            try g.dispatch("rope_cache",[norm,blockKeys.advanced(first*128*Self.cacheElementBytes)],
                           [128,first*4,128,4],complete*128)
        }
    }
}
