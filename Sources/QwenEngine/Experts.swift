import Foundation

extension MetalGraph {
    func feedForward(_ x: Slice, _ name: String, layer: Int) throws -> (output: Slice, indices: Slice) {
        let g=self
        let router = try g.linear(name+".gate",x), indices = try g.temporary(8), probabilities = try g.temporary(8)
        try g.dispatch("select_experts",[router,indices,probabilities],[],32)
        let route = try g.expertRoute(indices,layer:layer)
        let gates = try g.linear(name+".switch_mlp.gate_proj",x,route:route)
        let up = try g.linear(name+".switch_mlp.up_proj",x,route:route)
        let routed = try g.linear(name+".switch_mlp.down_proj",g.element(1,gates,up,count:4096),route:route,perExpert:true)
        let sharedGate = try g.linear(name+".shared_expert.gate_proj",x)
        let sharedUp = try g.linear(name+".shared_expert.up_proj",x)
        let shared = try g.linear(name+".shared_expert.down_proj",g.element(1,sharedGate,sharedUp,count:512))
        let scalar = try g.linear(name+".shared_expert_gate",x), output = try g.temporary(2048)
        try g.dispatch("combine_experts",[routed,probabilities,shared,scalar,output],[],2048)
        return (output,indices)
    }

}
