import Foundation
import Metal
import Testing
@testable import QwenEngine

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
func tiledProjectionMatchesSingleRowsForUnalignedWeights() throws {
    try withSmallGraph { graph in
        let rows = 128, columns = 512, planes = 8
        func bytes(_ size: Int, inset: Int, salt: Int) throws -> Slice {
            let b = try graph.allocateBytes(size + 32)
            let raw = b.pointer.assumingMemoryBound(to: UInt8.self)
            for i in 0..<size { raw[inset+i] = UInt8(truncatingIfNeeded: i * 43 + i / 7 + salt) }
            return Slice(buffer: b.buffer, offset: inset, fileBacked: true)
        }
        let x = try graph.allocate(planes * columns), ids = try graph.allocate(planes)
        for i in 0..<(planes * columns) {
            x.pointer.assumingMemoryBound(to: Float.self)[i] = Float(i * 71 % 237 - 118) / 19
        }
        for i in 0..<planes { ids.pointer.assumingMemoryBound(to: UInt32.self)[i] = UInt32((3*i+5)%8) }
        for bits in [4,6,8] {
            for inset in [0,5,10,15] {
                let group = [32,64,128][inset % 3]
                let w = try bytes(planes * rows * columns * bits / 8, inset: inset, salt: bits)
                let count = planes * rows * columns / group
                let s = try bytes(count * 2, inset: (inset+3)%16, salt: 0)
                let b = try bytes(count * 2, inset: (inset+9)%16, salt: 0)
                for i in 0..<count {
                    for (slice, value) in [(s, Float((i%5)+1)/8), (b, -Float((i%13)+1)/4)] {
                        let bf = UInt16(value.bitPattern >> 16)
                        let ptr = slice.pointer.assumingMemoryBound(to: UInt8.self) + 2*i
                        ptr[0] = UInt8(truncatingIfNeeded: bf)
                        ptr[1] = UInt8(bf >> 8)
                    }
                }
                for (routing, perExpert) in [(0,0),(1,0),(1,1),(2,1)] {
                    let outputs = rows * (routing == 0 ? 1 : planes)
                    let a = try graph.allocate(outputs), tiled = try graph.allocate(outputs)
                    let args = [rows, columns, bits, group, routing, perExpert, ProjectionOutput.unrounded.rawValue]
                    try graph.begin()
                    try graph.dispatch("affine_mv",[w,s,b,x,a,ids],args,outputs*32)
                    try graph.dispatch("affine_mv_four",[w,s,b,x,tiled,ids],args,outputs*8)
                    try graph.finish()
                    #expect(memcmp(a.pointer,tiled.pointer,outputs*4) == 0)
                }
            }
        }
    }
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
func groupedAttentionAddressesEveryHeadAndSparseTail() throws {
    try withSmallGraph { graph in
        for n in [7, 2048, 4100, 4101, 4102, 4103] {
            let width = n <= 2048 ? n : 2048 + n%4
            let blocks = try graph.allocate(512)
            let indices = blocks.pointer.assumingMemoryBound(to: UInt32.self)
            for i in 0..<512 { indices[i] = UInt32(i*2+1) }
            let positions = (0..<width).map { slot in
                if n <= 2048 { return slot }
                if slot < 2048 { return Int(indices[slot/4])*4+slot%4 }
                return n-n%4+slot-2048
            }
            let q = try graph.allocate(4096), kv = try graph.allocateBytes(n*512*2)
            let scores = try graph.allocate(16*width), out = try graph.allocate(4096), gate = try graph.allocate(4096)
            memset(gate.pointer,0,4096*4)
            // Small integral inputs make the reference dot product exact in FP32.
            func kvValue(_ t: Int, _ head: Int, _ col: Int) -> Float {
                Float((t % 7 + 3*head + col % 3) % 9 - 4)
            }
            let values = kv.pointer.assumingMemoryBound(to: UInt16.self)
            for t in 0..<n {
                for i in 0..<512 { values[t*512+i] = UInt16(kvValue(t,i/256,i%256).bitPattern >> 16) }
            }
            let queries = q.pointer.assumingMemoryBound(to: Float.self)
            memset(q.pointer,0,4096*4)
            for h in 0..<16 { queries[h*256+h] = Float(h+1) }
            try graph.begin()
            try graph.dispatch("score_keys",[q,kv,scores,blocks],[width,n],4*width*32)
            try graph.dispatch("attend",[scores,kv,gate,out,blocks],[width,n],4096)
            try graph.finish()
            let result = scores.pointer.assumingMemoryBound(to: Float.self)
            let output = out.pointer.assumingMemoryBound(to: Float.self)
            for h in 0..<16 {
                let expected = positions.map { Float(h+1)*kvValue($0,h/8,h)/16 }
                #expect(Array(UnsafeBufferPointer(start: result+h*width,count: width)) == expected)
                // KV columns repeat every three positions, including the final SIMD lane.
                for col in [0,1,2,255] {
                    var sum: Float = 0
                    for (i,t) in positions.enumerated() { sum += expected[i]*kvValue(t,h/8,col) }
                    #expect(output[h*256+col] == roundedBF16(roundedBF16(sum)*0.5))
                }
            }
        }
    }
}
