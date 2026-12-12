import Foundation
import Metal
import Testing
@testable import QwenEngine

// Two small, differently sized shards exercise both lookup boundaries.
private func withNGramFixture(lastOffset: Int64 = 45, test: (Checkpoint) throws -> Void) throws {
    let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at:root, withIntermediateDirectories:false)
    defer { try? FileManager.default.removeItem(at:root) }
    let prefix = QwenDecoder.ple + ".ple_embedding."
    var body = Data(), header = [String:Any](), index = [String:String]()
    func add<T>(_ suffix: String, _ dtype: String, _ shape: [Int], _ values: [T]) {
        let bytes = values.withUnsafeBytes { Data($0) }
        let name = prefix + suffix
        index[name] = "fixture.safetensors"
        header[name] = ["dtype":dtype,"shape":shape,"data_offsets":[body.count,body.count + bytes.count]]
        body.append(bytes)
    }
    add("layer_multipliers", "I64", [3], [Int64(599),317,3017])
    add("ngram_heads_vocab_sizes", "I64", [16], [Int64](repeating:3, count:16))
    add("ngram_heads_offsets", "I64", [16], (0..<15).map { Int64(3 * $0) } + [lastOffset])
    add("ngram_embedding.weight_scale", "BF16", [1], [UInt16(0x3f67)])
    for (i,rows) in [29,19].enumerated() {
        let table = "ngram_embedding.shards.\(i)."
        let packed = (0..<rows*16).map { UInt32($0 + i) &* 0x9e3779b9 }
        add(table + "weight", "U32", [rows,16], packed)
        add(table + "scales", "BF16", [rows,4], (0..<rows*4).map { UInt16(0x3c87 + $0) })
        add(table + "biases", "BF16", [rows,4], (0..<rows*4).map { UInt16(0xbd33 + $0) })
    }
    var metadata = try JSONSerialization.data(withJSONObject:header)
    if metadata.count.isMultiple(of:2) { metadata.append(32) } // unaligned tensor offsets
    var size = UInt64(metadata.count).littleEndian
    let contents = withUnsafeBytes(of:&size) { Data($0) } + metadata + body
    try contents.write(to:root.appendingPathComponent("fixture.safetensors"))
    try JSONSerialization.data(withJSONObject:["weight_map":index])
        .write(to:root.appendingPathComponent("model.safetensors.index.json"))
    try Data(#"{"model_type":"qwen4_moe","text_config":{"hidden_size":2048,"num_hidden_layers":40},"quantization":{"mode":"affine","bits":4,"group_size":32}}"#.utf8)
        .write(to:root.appendingPathComponent("config.json"))
    try test(Checkpoint(root))
}

@Test func nGramHistoryUsesTheMostRecentTokenForTheEndBoundary() throws {
    try withNGramFixture { checkpoint in
        let hash = try NGramHash(checkpoint)
        // The fixture gives each head three rows. Use independent known
        // answers so the lookup and its test cannot share a wrong hash.
        // With tokens 100, 200, 300 the two hashes are 150108 and 446680.
        let ordinary = hash.rows(token:300, previous:[100,200])
        #expect(ordinary == [0,3,6,9,12,15,18,21, 25,28,31,34,37,40,43,46])
        // Changing only the older token affects heads 8...15.
        let older = hash.rows(token:300, previous:[103,200])
        #expect(older == [0,3,6,9,12,15,18,21, 24,27,30,33,36,39,42,45])
        // Changing the immediate predecessor can affect both groups.
        let recent = hash.rows(token:300, previous:[100,202])
        #expect(recent == [2,5,8,11,14,17,20,23, 24,27,30,33,36,39,42,45])
        // Only the immediate end token masks the older history. Without
        // masking, the first example would select row 25 for head 8.
        let boundary = hash.rows(token:300, previous:[100,248044])
        #expect(boundary == [1,4,7,10,13,16,19,22, 24,27,30,33,36,39,42,45])
        #expect(hash.rows(token:300, previous:[999,248044]) == boundary)
        #expect(hash.rows(token:300, previous:[248044,200]) == older)
    }
}

@Test func refusesNGramHeadsExtendingPastLastRow() throws {
    try withNGramFixture(lastOffset:46) { checkpoint in
        #expect(throws: EngineError.self) { try NGramEmbedding(checkpoint) }
    }
}

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil))
func parallelNGramRowsMatchReferenceIncludingBothRoundingSteps() throws {
    try withNGramFixture { checkpoint in
        let device = try #require(MTLCreateSystemDefaultDevice())
        let buffer = try #require(device.makeBuffer(length:16*2048*4+32, options:.storageModeShared))
        let output = Slice(buffer:buffer, offset:16)
        let reader = try NGramEmbedding(checkpoint)
        let hash = try NGramHash(checkpoint)
        let ids = [0,17,902,248044,248044,1,248319,2,0,1,12,18,27,123,48,19,719]
        for count in [1,3,4,8,16] {
            let tokens = ids[1...count]
            let prior = [248044,87]
            var history = prior, expected = [Float]()
            for token in tokens {
                for row in hash.rows(token:token, previous:history) {
                    let table = QwenDecoder.ple + ".ple_embedding.ngram_embedding.shards.\(row/29)"
                    let values = try checkpoint.row(table,row % 29)
                    expected += values.map { roundedBF16($0 * Float(bitPattern:0x3f670000)) }
                }
                history = [history[1],token]
            }
            for overlap in [true,false] {
                memset(buffer.contents(),0x5a,buffer.length)
                let job = reader.read(tokens, previous:prior, into:output, overlap:overlap)
                job?.wait()
                #expect((job != nil) == overlap)
                let equal = expected.withUnsafeBytes { memcmp(output.pointer,$0.baseAddress!,$0.count) == 0 }
                #expect(equal)
                #expect(buffer.contents().load(fromByteOffset:15,as:UInt8.self) == 0x5a)
                #expect(output.pointer.load(fromByteOffset:expected.count*4,as:UInt8.self) == 0x5a)
            }
        }
    }
}
