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
                let mode = ProjectionOutput.unrounded.rawValue
                for (tokens, outputRows) in [(2,rows), (3,rows), (5,rows), (5,5), (6,rows), (7,rows), (8,rows)] {
                    let batched = try graph.allocate(outputRows*tokens), reference = try graph.allocate(outputRows*tokens)
                    try graph.begin()
                    try graph.dispatch("affine_prompt", [w,s,b,x,batched],
                                       [outputRows,columns,bits,group,tokens,mode], ((outputRows+1)/2)*((tokens+3)/4)*32)
                    for t in 0..<tokens {
                        try graph.dispatch("affine_mv", [w,s,b,x.advanced(t*columns*4),reference.advanced(t*outputRows*4),ids],
                                           [outputRows,columns,bits,group,0,0,mode], outputRows*32)
                    }
                    try graph.finish()
                    #expect(memcmp(batched.pointer,reference.pointer,tokens*outputRows*4) == 0)
                }
                if bits == 4 || bits == 8 {
                    // Distinct packed weights and metadata offsets for gate and up.
                    // Each prompt token selects eight experts in a different order.
                    let positions = 3, slots = 8, size = positions*slots*rows
                    let route = try graph.allocate(positions*slots)
                    let next = try bytes(w.buffer.length, inset:(inset+7)%16, salt:bits+5)
                    let gate = try graph.allocate(size), up = try graph.allocate(size)
                    let product = try graph.allocate(size), fused = try graph.allocate(size)
                    for i in 0..<(positions*slots) {
                        route.pointer.assumingMemoryBound(to:UInt32.self)[i] = UInt32((3*i+i/slots)%planes)
                    }
                    let args = [rows,columns,bits,group,1,2,ProjectionOutput.activation.rawValue]
                    try graph.begin()
                    try graph.dispatch("affine_mv_four",[w,s,b,x,gate,route],args,size*8)
                    try graph.dispatch("affine_mv_four",[next,b,s,x,up,route],args,size*8)
                    try graph.dispatch("elementwise",[gate,up,product],[1],size)
                    try graph.dispatch("gated_experts",[w,s,b,next,b,s,x,route,fused],
                                       [rows,columns,bits,group,1],size*16)
                    try graph.finish()
                    #expect(memcmp(product.pointer,fused.pointer,size*4) == 0)
                    if bits == 4 && group == 64 {
                        let slotsTotal = positions * slots
                        let routedInputs = try graph.allocate(slotsTotal * columns)
                        for i in 0..<(slotsTotal * columns) {
                            routedInputs.pointer.assumingMemoryBound(to:Float.self)[i] = Float(i * 13 % 199 - 99) / 7
                        }
                        let ordered = try graph.allocate(slotsTotal * 4)
                        let down = try graph.allocate(size), pairedDown = try graph.allocate(size)
                        let downArgs = [rows,columns,bits,group,1,1,ProjectionOutput.unrounded.rawValue]
                        try graph.begin()
                        try graph.dispatch("order_experts", [route,ordered], [slotsTotal], slotsTotal)
                        try graph.dispatch("canonical_pair_gate", [w,s,b,next,b,s,x,ordered,product],
                                           [rows,columns,bits,group,1], size*16)
                        try graph.dispatch("affine_mv_four", [w,s,b,routedInputs,down,route], downArgs, size*8)
                        try graph.dispatch("canonical_pair_down", [w,s,b,routedInputs,pairedDown,ordered], downArgs, size*8)
                        try graph.finish()
                        #expect(memcmp(fused.pointer,product.pointer,size*4) == 0)
                        #expect(memcmp(down.pointer,pairedDown.pointer,size*4) == 0)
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

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
func specializedProjectionsMatchCanonicalRows() throws {
    try withSmallGraph { graph in
        func packedBytes(_ count: Int, inset: Int, seed: UInt8) throws -> Slice {
            let slice = try graph.allocateBytes(count + 32)
            let result = Slice(buffer: slice.buffer, offset: inset, fileBacked: true)
            let bytes = result.pointer.assumingMemoryBound(to: UInt8.self)
            for i in 0..<count { bytes[i] = seed &+ UInt8(truncatingIfNeeded: i &* 79 + i / 17) }
            return result
        }
        func metadata(_ count: Int, inset: Int, bias: Bool) throws -> Slice {
            let slice = try graph.allocateBytes(count * 2 + 32)
            let result = Slice(buffer: slice.buffer, offset: inset, fileBacked: true)
            for i in 0..<count {
                let value = Float(i % 11 + 1) * (bias ? -0.25 : 0.125)
                let bf = UInt16(value.bitPattern >> 16)
                result.pointer.storeBytes(of: bf.littleEndian, toByteOffset: 2*i, as: UInt16.self)
            }
            return result
        }
        func input(_ count: Int) throws -> Slice {
            let x = try graph.allocate(count)
            for i in 0..<count {
                x.pointer.assumingMemoryBound(to: Float.self)[i] = Float((i * 97) % 773 - 385) / 127
            }
            return x
        }

        let rows = 256, cols = 8192
        let w = try packedBytes(rows * cols, inset: 7, seed: 57)
        let s = try metadata(rows * cols / 64, inset: 13, bias: false)
        let b = try metadata(rows * cols / 64, inset: 3, bias: true)
        let x = try input(cols), reference = try graph.allocate(rows), actual = try graph.allocate(rows)
        let streamMode = ProjectionOutput.unrounded.rawValue
        try graph.begin()
        try graph.dispatch("affine_mv_four", [w,s,b,x,reference,x], [rows,cols,8,64,0,0,streamMode], rows*8)
        try graph.dispatch("stream_projection_8192", [w,s,b,x,actual], [streamMode,rows], rows*128)
        try graph.finish()
        #expect(memcmp(reference.pointer, actual.pointer, rows*4) == 0)

        let narrowRows = 4, prompt = try input(16 * cols)
        for mode in [ProjectionOutput.injectionGate.rawValue, streamMode] {
            for width in [2, 3, 4, 5, 8, 16] {
                let count = width * narrowRows
                try graph.begin()
                try graph.dispatch("affine_prompt", [w,s,b,prompt,reference], [narrowRows,cols,8,64,width,mode],
                                   narrowRows/2 * ((width+3)/4) * 32)
                try graph.dispatch("stream_projection_8192", [w,s,b,prompt,actual], [mode,narrowRows], count*128)
                try graph.finish()
                #expect(memcmp(reference.pointer, actual.pointer, count*4) == 0)
            }
        }

        // Sliding expert IDs produce runs of 1, 2, 3, 4, and 5 slots.
        let experts = 12, tokens = 5, slots = tokens*8
        let ids = try graph.allocate(slots), order = try graph.allocate(slots*4)
        for i in 0..<slots {
            ids.pointer.assumingMemoryBound(to: UInt32.self)[i] = UInt32(i/8 + i%8)
        }
        for gated in [true, false] {
            let rows = gated ? 512 : 2048, cols = gated ? 2048 : 512
            let count = experts * rows * cols
            let w = try packedBytes(count/2, inset: 5, seed: 17)
            let s = try metadata(count/64, inset: 9, bias: false)
            let b = try metadata(count/64, inset: 3, bias: true)
            let values = try input((gated ? tokens : slots) * cols)
            let countOut = rows * slots
            let reference = try graph.allocate(countOut), actual = try graph.allocate(countOut)
            try graph.begin()
            try graph.dispatch("order_experts", [ids,order], [slots], slots)
            if gated {
                let up = try packedBytes(count/2, inset: 10, seed: 83)
                let params = [rows,cols,4,64,1]
                try graph.dispatch("canonical_pair_gate", [w,s,b,up,b,s,values,order,reference], params, countOut*16)
                try graph.dispatch("grouped_expert_gate", [w,s,b,up,b,s,values,order,actual], params, countOut*16)
            } else {
                let params = [rows,cols,4,64,1,1,ProjectionOutput.unrounded.rawValue]
                try graph.dispatch("canonical_pair_down", [w,s,b,values,reference,order], params, countOut*8)
                try graph.dispatch("grouped_expert_down", [w,s,b,values,actual,order], params, countOut*8)
            }
            try graph.finish()
            #expect(memcmp(reference.pointer, actual.pointer, countOut*4) == 0)
        }
    }
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
func packedVocabularyPreservesFullScoresAndDraftRows() throws {
    try withSmallGraph { graph in
        let rows = 18, columns = 512, width = 8
        let inputs = try graph.allocate(width * columns)
        let ids = try graph.allocate(5)
        let candidates: [UInt32] = [17, 2, 0, 15, 2]
        for (i, id) in candidates.enumerated() { ids.pointer.assumingMemoryBound(to: UInt32.self)[i] = id }
        for i in 0..<width * columns {
            inputs.pointer.assumingMemoryBound(to: Float.self)[i] = Float(i * 71 % 237 - 118) / 19
        }
        for inset in [0, 3] {
            let size = rows * columns * 6 / 8, count = rows * columns / 64
            let bytes = try graph.allocateBytes(size + 16)
            let scales = try graph.allocateBytes(count * 2 + 16), biases = try graph.allocateBytes(count * 2 + 16)
            let w = Slice(buffer: bytes.buffer, offset: inset, fileBacked: true)
            let s = Slice(buffer: scales.buffer, offset: inset + 1, fileBacked: true)
            let b = Slice(buffer: biases.buffer, offset: inset + 2, fileBacked: true)
            for i in 0..<size { w.pointer.storeBytes(of: UInt8(truncatingIfNeeded: i * 43 + i / 7), toByteOffset: i, as: UInt8.self) }
            for i in 0..<count {
                var scale = UInt16(truncatingIfNeeded: (Float(i % 7 + 1) / 256).bitPattern >> 16)
                var bias = UInt16(truncatingIfNeeded: (Float(i % 11 - 5) / 32).bitPattern >> 16)
                memcpy(s.pointer + i * 2, &scale, 2)
                memcpy(b.pointer + i * 2, &bias, 2)
            }
            let tiles = try graph.allocateBytes(rows / 2 * (columns / 256) * 416)
            packVocabulary(weights: w.pointer, scales: s.pointer, biases: b.pointer, into: tiles.pointer,
                           rows: rows, columns: columns)
            let baseline = try graph.allocate(rows * width), result = try graph.allocate(rows * width)
            for n in 1...width {
                try graph.begin()
                try graph.dispatch("vocabulary_projection", [tiles, inputs, result], [rows, columns, n, 2],
                                   rows / 2 * ((n + 3) / 4) * 32)
                for t in 0..<n {
                    try graph.dispatch("affine_mv", [w, s, b, inputs.advanced(t * columns * 4), baseline.advanced(t * rows * 4), ids],
                                       [rows, columns, 6, 64, 0, 0, 2], rows * 32)
                }
                try graph.finish()
                #expect(memcmp(baseline.pointer, result.pointer, n * rows * 4) == 0)
            }
            try graph.begin()
            try graph.dispatch("vocabulary_candidates", [tiles, inputs, ids, result], [columns], candidates.count * 32)
            try graph.dispatch("draft_rows", [w, s, b, inputs, ids, baseline], [columns, 6, 64], candidates.count * 32)
            try graph.finish()
            #expect(memcmp(baseline.pointer, result.pointer, candidates.count * 4) == 0)
        }
    }
}
