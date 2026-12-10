import Foundation

extension MetalGraph {
    func mix(_ name: String, streams: Slice, final: Bool = false) throws -> (Slice, Slice?) {
        let g = self
        let normalized = try g.norm(streams, weight: name + ".hc_norm", groups: 4, width: 2048, shared: false)
        let activated = try g.linear(name + ".input_mix_weight_down", normalized, output:.streamActivation)
        let up = try g.linear(name + ".input_mix_weight_up", activated, output:.unrounded)
        let mixed = try g.temporary(2048)
        try g.dispatch("mix_streams", [normalized,up,mixed], [], 2048)
        let injection = final ? nil : try g.linear(name + ".block_inject_weight", normalized, output:.injectionGate)
        return (mixed,injection)
    }

    func recurrent(_ x: Slice, _ name: String, _ history: Slice, _ matrix: Slice, position: Int) throws -> Slice {
        let g = self
        let packed = try g.linear(name+".in_proj_qkv",x)
        let gate = try g.linear(name+".in_proj_z",x)
        let a = try g.linear(name+".in_proj_a",x), b = try g.linear(name+".in_proj_b",x)
        let qkv = try g.temporary(8192)
        try g.dispatch("convolution",[packed,g.weight(name+".conv1d.weight"),history,qkv],[8192,1,position],8192)
        try g.dispatch("normalize_delta_keys",[qkv],[],32*32)
        let result = try g.temporary(4096)
        try g.dispatch("delta_step",[qkv,a,b,g.weight(name+".A_log"),g.weight(name+".dt_bias"),matrix,result],[],4096*32)
        let normalized = try g.norm(result,weight:name+".norm",groups:32,width:128,shared:true,fold:false)
        return try g.linear(name+".out_proj",g.element(2,normalized,gate,count:4096))
    }
}
