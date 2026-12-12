import Foundation

extension MetalGraph {
    func feedForward(_ x: Slice, _ name: String, layer: Int, tokens: Int = 1) throws -> (output: Slice, indices: Slice) {
        let expert = name + ".switch_mlp", sharedExpert = name + ".shared_expert"
        let indices = try temporary(tokens*8), probabilities = try temporary(tokens*8)
        func select(_ router: Slice) throws {
            try dispatch("select_experts",[router,indices,probabilities],[],tokens*32)
        }
        let early: (shared: Slice, scalar: Slice)?
        if parallelMix(tokens) {
            let projections = try sharedProjections(name,x,tokens:tokens)
            let shared = try independentProjections(enabled:true) {
                try select(projections.router)
                return try linear(sharedExpert+".down_proj",projections.activated,tokens:tokens)
            }
            early = (shared,projections.scalar)
        } else {
            try select(linear(name+".gate",x,tokens:tokens))
            early = nil
        }
        let route = try expertRoute(indices,layer:layer,tokens:tokens)
        let activated = try gatedExpert(expert,x,route:route,tokens:tokens)
        let routed = try linear(expert+".down_proj",activated,route:route,perExpert:true,tokens:tokens)
        let shared = try early?.shared ?? linear(sharedExpert+".down_proj",gatedExpert(sharedExpert,x,tokens:tokens),tokens:tokens)
        let scalar = try early?.scalar ?? linear(name+".shared_expert_gate",x,tokens:tokens)
        let output = try temporary(tokens*2048)
        try dispatch("combine_experts",[routed,probabilities,shared,scalar,output],[],tokens*2048)
        return (output,indices)
    }

}
