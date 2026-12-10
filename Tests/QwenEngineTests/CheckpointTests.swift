import Foundation
import Testing
@testable import QwenEngine

@Test func refusesTruncatedShard() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: url) }
    try Data([9,0,0,0,0,0,0,0,123]).write(to:url)
    #expect(throws: EngineError.self) { try MappedShard(url) }
}

