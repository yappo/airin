import Foundation

/// Only the fixed tool definitions and the built-in system instructions may
/// enter this cache. Never on disk. A short personal lookup must not evict
/// the substantially longer project instructions when switching workspaces.
struct ToolPrefix {
    enum Scope { case project, chat }

    let tokens: [Int]
    private let contents: [Data]

    init(tokens: [Int], decoder: QwenDecoder, verifier: VerifiedGeneration) throws {
        guard decoder.contextLength > 2048, tokens.count >= 16,
              decoder.contextLength - decoder.remainingTokens == tokens.count else {
            throw EngineError("Tool prefix position mismatch")
        }
        self.tokens = tokens
        contents = decoder.promptRegions(count:tokens.count, draft:verifier.draft).map { buffer, bytes in
            Data(bytes:buffer.pointer,count:bytes)
        }
    }

    func restore(decoder: QwenDecoder, verifier: VerifiedGeneration) throws {
        guard decoder.remainingTokens == decoder.contextLength, tokens.count < decoder.contextLength else {
            throw EngineError("Expected a reset decoder with room for the prompt")
        }
        let regions = decoder.promptRegions(count:tokens.count, draft:verifier.draft)
        guard regions.count == contents.count else { throw EngineError("Tool prefix state mismatch") }
        for ((buffer, bytes), data) in zip(regions, contents) {
            guard data.count == bytes else { throw EngineError("Tool prefix cache size changed") }
            data.withUnsafeBytes { buffer.pointer.copyMemory(from:$0.baseAddress!,byteCount:bytes) }
        }
        decoder.resumeToolPrefix(tokens)
        verifier.resumeToolPrefix(tokens)
    }
}

extension AttentionState {
    func promptRegions(count: Int) -> [(Slice,Int)] {
        let bytes = count * 512 * Self.cacheElementBytes
        return [(keys,bytes), (values,bytes), (blockKeys,count / 4 * 128 * Self.cacheElementBytes), (sum,128 * 4)]
    }
}
