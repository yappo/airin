import Foundation

extension MetalGraph {
    func mix(_ name: String, streams: Slice, final: Bool = false, tokens: Int = 1) throws -> (Slice, Slice?) {
        let g = self
        let normalized = try g.norm(streams, weight: name + ".hc_norm", groups: 4, width: 2048, shared: false, tokens: tokens)
        let activated = try g.linear(name + ".input_mix_weight_down", normalized, output:.streamActivation, tokens:tokens)
        let up = try g.linear(name + ".input_mix_weight_up", activated, output:.unrounded, tokens:tokens)
        let mixed = try g.temporary(tokens*2048)
        try g.dispatch("mix_streams", [normalized,up,mixed], [], tokens*2048)
        let injection = final ? nil : try g.linear(name + ".block_inject_weight", normalized, output:.injectionGate, tokens:tokens)
        return (mixed,injection)
    }

    func recurrent(_ x: Slice, _ name: String, _ history: Slice, _ matrix: Slice, position: Int, tokens: Int = 1,
                   historySlots: Int = 3, tape: DeltaTape? = nil, pending: Int = 0, recording: Bool = false, foldBase: Bool = false) throws -> Slice {
        let g = self
        let (packed, gate, a, b) = try g.independentProjections(enabled: (2...8).contains(tokens)) {
            (try g.linear(name+".in_proj_qkv",x,tokens:tokens),
             try g.linear(name+".in_proj_z",x,tokens:tokens),
             try g.linear(name+".in_proj_a",x,tokens:tokens),
             try g.linear(name+".in_proj_b",x,tokens:tokens))
        }
        let qkv = try g.temporary(tokens*8192)
        try g.dispatch("convolution",[packed,g.weight(name+".conv1d.weight"),history,qkv],[8192,1,position,tokens,historySlots],8192)
        let coefficients = try g.temporary(tokens*32*2)
        try g.dispatch("prepare_delta",[qkv,a,b,g.weight(name+".A_log"),g.weight(name+".dt_bias"),coefficients],[],tokens*32*32)
        let result = try g.temporary(tokens*4096)
        if let tape {
            let destination = foldBase ? tape.nextUpdates : tape.updates
            try g.dispatch("verified_delta_step", [qkv,coefficients,matrix,result,tape.updates,destination],
                           [tokens,pending,recording ? 1 : 0,foldBase ? 1 : 0],4096*32)
        } else {
            try g.dispatch("delta_step",[qkv,coefficients,matrix,result,matrix],[tokens],4096*32)
        }
        let normalized = try g.norm(result,weight:name+".norm",groups:32,width:128,shared:true,fold:false,tokens:tokens)
        return try g.linear(name+".out_proj",g.element(2,normalized,gate,count:tokens*4096),tokens:tokens)
    }
}
