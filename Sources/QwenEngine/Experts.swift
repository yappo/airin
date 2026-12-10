import Foundation

extension MetalGraph {
    func feedForward(_ x: Slice, _ name: String, layer: Int, tokens: Int = 1) throws -> (output: Slice, indices: Slice) {
        let g=self
        let router = try g.linear(name+".gate",x,tokens:tokens), indices = try g.temporary(tokens*8), probabilities = try g.temporary(tokens*8)
        try g.dispatch("select_experts",[router,indices,probabilities],[],tokens*32)
        let route = try g.expertRoute(indices,layer:layer,tokens:tokens)
        let expert = name + ".switch_mlp", sharedExpert = name + ".shared_expert"
        let activated = try g.gatedExpert(expert,x,route:route,tokens:tokens)
        let routed = try g.linear(expert+".down_proj",activated,route:route,perExpert:true,tokens:tokens)
        let shared = try g.linear(sharedExpert+".down_proj",g.gatedExpert(sharedExpert,x,tokens:tokens),tokens:tokens)
        let scalar = try g.linear(name+".shared_expert_gate",x,tokens:tokens), output = try g.temporary(tokens*2048)
        try g.dispatch("combine_experts",[routed,probabilities,shared,scalar,output],[],tokens*2048)
        return (output,indices)
    }

}
