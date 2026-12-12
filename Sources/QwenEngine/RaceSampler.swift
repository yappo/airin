import Foundation

// A separate random field for every sampled output position, indexed by
// vocabulary ID so the drafter and target remain coupled when ranks differ.
enum RaceSampler {
    static func word(_ id: UInt64, key: UInt64) -> UInt64 {
        // Philox2x64-10. Counter (token ID, 0), request-position key.
        var a = id, b: UInt64 = 0, k = key
        for _ in 0..<10 {
            let product = UInt64(0xD2B74407B1CE6E93).multipliedFullWidth(by:a)
            a = product.high ^ k ^ b
            b = product.low
            k &+= 0x9E3779B97F4A7C15
        }
        return a
    }
    static func draw(_ ids: [Int], _ weights: [Double], count: Int, key: UInt64) -> Int {
        ids[race(ids,weights,count:count,key:key).index]
    }

    // The gap to the runner-up lets the draft stop when a small change in
    // scores could flip the winner. The target only uses the winning index.
    static func race(_ ids: [Int], _ weights: [Double], count: Int, key: UInt64)
        -> (index: Int, first: Double, second: Double) {
        var first = Double.infinity, second = Double.infinity, winner = 0
        for j in 0..<count {
            let uniform = (Double(word(UInt64(ids[j]),key:key) >> 12) + 0.5) * 0x1p-52
            let arrival = -log(uniform) / weights[j]
            if arrival < first {
                second = first
                first = arrival
                winner = j
            } else if arrival < second {
                second = arrival
            }
        }
        return (winner, first, second)
    }
}
