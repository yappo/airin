import Foundation
import Metal
import Testing
@testable import QwenEngine

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil), arguments: [256, 512])
func tiledProjectionMatchesSingleRowsForUnalignedWeights(columns: Int) throws {
    try withSmallGraph { graph in
        if ProcessInfo.processInfo.environment["QWEN_REQUIRE_MATRIX_PROJECTION"] == "1" {
            try #require(graph.usesMatrixProjection)
            #expect(graph.promptWidth == 64)
            #expect(graph.usesNarrowProjection)
            #expect(graph.usesVocabularyMatrix)
        }
        // Full precision has no BF16 input panel. The fallback must not
        // dispatch a kernel that requires one, even on an M4.
        let fallback = try MetalGraph(graph.checkpoint,roundActivations:false,expertWeightMode:.mapped)
        #expect(!fallback.usesMatrixProjection)
        #expect(fallback.promptWidth == 16)
        #expect(!fallback.parallelMix(4))
        try fallback.begin()
        #expect(throws: EngineError.self) { try fallback.dispatch("affine_q8_matrix",[],[],512) }
        #expect(throws: EngineError.self) { try fallback.dispatch("affine_q8_narrow",[],[],256) }
        #expect(throws: EngineError.self) { try fallback.dispatch("vocabulary_matrix",[],[],512) }
        fallback.discard()
        try graph.begin()
        if graph.usesNarrowProjection {
            #expect(throws: EngineError.self) {
                try graph.dispatch("affine_q8_narrow",[],[32,256,8,16,8,0],256)
            }
            #expect(throws: EngineError.self) {
                try graph.dispatch("affine_q8_narrow",[],[32,256,8,64,8,0],512)
            }
        }
        if graph.usesVocabularyMatrix {
            #expect(throws: EngineError.self) {
                try graph.dispatch("vocabulary_matrix",[],[33,256,8,0],512)
            }
        }
        graph.discard()
        let rows = 128, planes = 8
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
                if bits == 8 {
                    let widths = Array(2...16) + (graph.usesMatrixProjection ? [17,20,24,31,32,37,60,63,64] : [])
                    let inputs = try graph.allocate(64*columns)
                    for i in 0..<(64*columns) {
                        let v = Float(i * 71 % 237 - 118) / 19
                        inputs.pointer.assumingMemoryBound(to: Float.self)[i] = roundedBF16(v)
                    }
                    for n in widths {
                        let tiles = (n+3)/4
                        let panel = try graph.allocate(columns/8*5*4*tiles)
                        let result = try graph.allocate(rows*4*tiles), reference = try graph.allocate(rows*n)
                        memset(result.pointer,0xff,rows*4*tiles*4)
                        let params = [rows,columns,bits,group,n,mode]
                        try graph.begin()
                        try graph.dispatch("affine_prompt",[w,s,b,inputs,reference],params,rows*16*tiles)
                        if n >= 4 {
                            try graph.dispatch("prepare_bf_panel",[inputs,panel],[columns,n],columns/8*tiles)
                        }
                        let kernel = n > 4 ? "affine_q8_tiles" : "affine_q8_\(n)"
                        try graph.dispatch(kernel,[w,s,b,n >= 4 ? panel : inputs,result],params,rows*16*tiles)
                        try graph.finish()
                        #expect(memcmp(reference.pointer,result.pointer,rows*n*4) == 0)
                        let tail = UnsafeBufferPointer(start:result.pointer.assumingMemoryBound(to:UInt32.self) + rows*n,
                                                       count:rows*(4*tiles-n))
                        #expect(tail.allSatisfy { $0 == UInt32.max })
                        if n >= 6, graph.usesMatrixProjection {
                            memset(result.pointer,0xff,rows*4*tiles*4)
                            try graph.begin()
                            try graph.dispatch("affine_q8_matrix",[w,s,b,panel,result],params,rows/32 * ((n+7)/8) * 512)
                            try graph.finish()
                            #expect(memcmp(reference.pointer,result.pointer,rows*n*4) == 0)
                            #expect(tail.allSatisfy { $0 == UInt32.max })
                        }
                        if n >= 6, group >= 32, graph.usesNarrowProjection {
                            memset(result.pointer,0xff,rows*4*tiles*4)
                            try graph.begin()
                            try graph.dispatch("affine_q8_narrow",[w,s,b,panel,result],params,rows/32 * ((n+7)/8) * 256)
                            try graph.finish()
                            #expect(memcmp(reference.pointer,result.pointer,rows*n*4) == 0)
                            #expect(tail.allSatisfy { $0 == UInt32.max })
                        }
                    }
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
func routerAndStreamKernelsPreserveReductionOrder() throws {
    try withSmallGraph { graph in
        let width = 2048, rows = 256, maxCount = 16 * 4 * width
        let x = try graph.allocate(maxCount)
        let actual = try graph.allocate(maxCount), expected = try graph.allocate(maxCount)
        let factors = try graph.allocate(16 * 4)
        let storage = try graph.allocateBytes(rows * width * 2 + 16)
        var rng = SamplingGenerator(state:76213)
        for i in 0..<maxCount {
            x.pointer.assumingMemoryBound(to:Float.self)[i] = Float(Int(rng.next() % 8191) - 4095) / 997
        }
        for inset in [0, 7, 14] {
            let w = Slice(buffer:storage.buffer,offset:inset,fileBacked:true)
            for i in 0..<(rows * width) {
                let v = Float(Int(rng.next() % 257) - 128) / 127
                let ptr = w.pointer.assumingMemoryBound(to:UInt8.self) + i*2
                ptr[0] = UInt8(truncatingIfNeeded:v.bitPattern >> 16)
                ptr[1] = UInt8(truncatingIfNeeded:v.bitPattern >> 24)
            }
            for n in [1,2,3,4,5,6,7,8,13,15,16,17,63,64] {
                let params = [width,ProjectionOutput.unrounded.rawValue,rows]
                memset(actual.pointer.advanced(by:rows*n*4),0xff,rows*4)
                try graph.begin()
                try graph.dispatch("dense_bf_mv",[w,x,expected],params,rows*n*32)
                if n <= 4 {
                    try graph.dispatch("router_\(n)",[w,x,actual],params,rows*32)
                } else {
                    try graph.dispatch("router_tiles",[w,x,actual],params+[n],rows*32*((n+3)/4))
                }
                try graph.finish()
                #expect(memcmp(expected.pointer,actual.pointer,rows*n*4) == 0)
                let end = actual.pointer.assumingMemoryBound(to:UInt32.self) + rows*n
                #expect(UnsafeBufferPointer(start:end,count:rows).allSatisfy { $0 == UInt32.max })
            }
            for (groups, distinct, fold) in [(4,1,1), (1,0,1), (4,0,0)] {
                for n in [1,2,3,4,8,16] {
                    let heads = n * groups, params = [width,distinct,fold,groups]
                    try graph.begin()
                    try graph.dispatch("norm",[x,w,expected],params,heads*32)
                    if n <= 3 {
                        try graph.dispatch("stream_factors",[x,factors],[],heads*32)
                        try graph.dispatch("apply_stream_factors",[x,w,actual,factors],params,heads*width)
                    } else {
                        try graph.dispatch("stream_norm",[x,w,actual],params,heads*128)
                    }
                    try graph.finish()
                    #expect(memcmp(expected.pointer,actual.pointer,heads*width*4) == 0)
                }
            }
        }
    }
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
func groupedAttentionAddressesEveryHeadAndSparseTail() throws {
    try withSmallGraph { graph in
        for n in [1, 7, 13, 2048, 4100, 4101, 4102, 4103] {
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
            let pitch = n <= 2048 ? width : 2051
            let packed = try graph.allocate(4096), scores = try graph.allocate(16*pitch)
            let out = try graph.allocate(4096), wide = try graph.allocate(4096), gate = try graph.allocate(4096)
            memset(gate.pointer,0,4096*4)
            memset(scores.pointer,0xff,16*pitch*4)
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
            // At position zero RoPE is the identity, including when packing queries.
            try graph.dispatch("rope_queries",[q,packed],[256,0,4096,1],4096)
            try graph.dispatch("score_keys",[packed,kv,scores,blocks],[pitch,n],2*((pitch+1)/2)*32)
            try graph.dispatch("attend_2",[scores,kv,gate,out,blocks],[pitch,n],4096/2)
            try graph.dispatch("attend_8",[scores,kv,gate,wide,blocks],[pitch,n],4096/8)
            try graph.finish()
            #expect(memcmp(out.pointer,wide.pointer,4096*4) == 0)
            let result = scores.pointer.assumingMemoryBound(to: Float.self)
            let output = out.pointer.assumingMemoryBound(to: Float.self)
            for h in 0..<16 {
                let expected = positions.map { Float(h+1)*kvValue($0,h/8,h)/16 }
                #expect(Array(UnsafeBufferPointer(start: result+h*pitch,count: width)) == expected)
                for slot in width..<pitch { #expect(result[h*pitch+slot].bitPattern == UInt32.max) }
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
                try graph.finish()
                #expect(memcmp(reference.pointer, actual.pointer, countOut*4) == 0)

                let input = values.pointer.assumingMemoryBound(to: Float.self)
                for i in 0..<(tokens*cols) { input[i] = roundedBF16(input[i]) }
                let prepared = try graph.allocate(tokens * (cols / 256) * 160)
                memset(actual.pointer,0xff,countOut*4)
                try graph.begin()
                try graph.dispatch("canonical_pair_gate", [w,s,b,up,b,s,values,order,reference], params, countOut*16)
                try graph.dispatch("prepare_expert_gate", [values,prepared], [], tokens*cols/8)
                try graph.dispatch("prepared_expert_gate", [w,s,b,up,b,s,prepared,order,actual], params, countOut*16)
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

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil), arguments: [18, 64])
func packedVocabularyPreservesFullScoresAndDraftRows(rows: Int) throws {
    try withSmallGraph { graph in
        let columns = 512, width = 16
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
            let rounded = try graph.allocate(width * columns)
            for i in 0..<(width * columns) {
                let value = inputs.pointer.assumingMemoryBound(to:Float.self)[i]
                rounded.pointer.assumingMemoryBound(to:Float.self)[i] = roundedBF16(value)
            }
            for n in 4...width {
                let groups = (n+3)/4, params = [rows,columns,n,ProjectionOutput.unrounded.rawValue]
                memset(result.pointer,0xff,rows*width*4)
                let panel = try graph.allocate(columns/8*5*4*groups)
                try graph.begin()
                try graph.dispatch("prepare_bf_panel",[rounded,panel],[columns,n],columns/8*groups)
                try graph.dispatch("vocabulary_projection",[tiles,rounded,baseline],params,rows/2*groups*32)
                try graph.dispatch("vocabulary_panel",[tiles,panel,result],params,rows/2*groups*32)
                try graph.finish()
                #expect(memcmp(baseline.pointer,result.pointer,n*rows*4) == 0)
                let tail = UnsafeBufferPointer(start:result.pointer.assumingMemoryBound(to:UInt32.self) + n*rows,
                                               count:(width-n)*rows)
                #expect(tail.allSatisfy { $0 == UInt32.max })
                if n >= 5, rows.isMultiple(of:32), graph.usesVocabularyMatrix {
                    memset(result.pointer,0xff,rows*width*4)
                    try graph.begin()
                    try graph.dispatch("vocabulary_matrix",[tiles,panel,result],params,rows/32*((n+7)/8)*512)
                    try graph.finish()
                    #expect(memcmp(baseline.pointer,result.pointer,n*rows*4) == 0)
                    #expect(tail.allSatisfy { $0 == UInt32.max })
                }
            }
            try graph.begin()
            try graph.dispatch("vocabulary_candidates", [tiles, inputs, ids, result], [columns], candidates.count * 32)
            try graph.dispatch("draft_rows", [w, s, b, inputs, ids, baseline], [columns, 6, 64], candidates.count * 32)
            try graph.finish()
            #expect(memcmp(baseline.pointer, result.pointer, candidates.count * 4) == 0)
        }
    }
}
