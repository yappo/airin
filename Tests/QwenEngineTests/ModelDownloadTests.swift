import CryptoKit
import Foundation
import Testing
@testable import QwenEngine

private func downloadDirectory() throws -> URL {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
    return url
}

private func testManifest(_ data: Data) -> ModelManifest {
    let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    return ModelManifest(model: "test/example", revision: "rev", files: [
        .init(name: "tiny.safetensors", bytes: data.count, sha256: digest, git_blob: nil)
    ])
}

private func reply(_ request: URLRequest, contentRange: String? = nil) throws -> HTTPURLResponse {
    let url = try #require(request.url)
    return try #require(HTTPURLResponse(url: url, statusCode: contentRange == nil ? 200 : 206,
                                        httpVersion: nil, headerFields: contentRange.map { ["Content-Range": $0] }))
}

@Test func modelDownloadResumesAtTheLastWrittenByte() async throws {
    let root = try downloadDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let block = 16 << 20
    let bytes = Data(repeating: 7, count: block) + Data([1, 2, 3])
    let manifest = testManifest(bytes)
    let final = root.appendingPathComponent("tiny.safetensors")
    await #expect(throws: CancellationError.self) {
        try await manifest.download(into: root, progress: { _ in }) { request in
            if request.value(forHTTPHeaderField: "Range") != "bytes=0-\(block - 1)" { throw CancellationError() }
            #expect(request.url?.path == "/test/example/resolve/rev/tiny.safetensors")
            return (bytes.prefix(block), try reply(request, contentRange: "bytes 0-\(block - 1)/\(bytes.count)"))
        }
    }
    #expect(!FileManager.default.fileExists(atPath: final.path))
    try await manifest.download(into: root, progress: { _ in }) { request in
        #expect(request.value(forHTTPHeaderField: "Range") == "bytes=\(block)-\(block + 2)")
        return (Data([1, 2, 3]), try reply(request, contentRange: "bytes \(block)-\(block + 2)/\(bytes.count)"))
    }
    #expect(try Data(contentsOf: final) == bytes)
    try manifest.verify(in: root) { _ in }
    #expect(try FileManager.default.contentsOfDirectory(atPath: root.path) == ["tiny.safetensors"])
}

@Test func modelDownloadChecksRangeAndDigestBeforePublishing() async throws {
    let root = try downloadDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let bytes = Data("valid".utf8)
    let manifest = testManifest(bytes)
    let final = root.appendingPathComponent("tiny.safetensors")
    await #expect(throws: EngineError.self) {
        try await manifest.download(into: root, progress: { _ in }) { request in
            (bytes, try reply(request, contentRange: "bytes 1-5/6"))
        }
    }
    await #expect(throws: EngineError.self) {
        try await manifest.download(into: root, progress: { _ in }) { request in
            (Data("error".utf8), try reply(request))
        }
    }
    #expect(!FileManager.default.fileExists(atPath: final.path))
    try await manifest.download(into: root, progress: { _ in }) { request in
        #expect(request.value(forHTTPHeaderField: "Range") == "bytes=0-4")
        return (bytes, try reply(request))
    }
    #expect(try Data(contentsOf: final) == bytes)
}

@Test func modelDownloadLeavesExistingFilesAndSnapshotLinksIntact() async throws {
    let root = try downloadDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let manifest = testManifest(Data("valid".utf8))
    let final = root.appendingPathComponent("tiny.safetensors")
    let blob = root.appendingPathComponent("blob")
    try Data("valid".utf8).write(to: blob)
    try FileManager.default.createSymbolicLink(at: final, withDestinationURL: blob)
    let noFetch: ModelManifest.Fetch = { _ in
        Issue.record("Existing files must be checked locally")
        throw CancellationError()
    }
    try manifest.verify(in: root) { _ in }
    try await manifest.download(into: root, progress: { _ in }, fetch: noFetch)
    try Data("other".utf8).write(to: blob)
    #expect(throws: EngineError.self) { try manifest.verify(in: root) { _ in } }
    await #expect(throws: EngineError.self) {
        try await manifest.download(into: root, progress: { _ in }, fetch: noFetch)
    }
    #expect(try final.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == true)
    #expect(try Data(contentsOf: blob) == Data("other".utf8))
}

@Test func modelDownloadRejectsLinkedPartialFiles() async throws {
    let root = try downloadDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let manifest = testManifest(Data("valid".utf8))
    let partial = root.appendingPathComponent(".airin-rev-tiny.safetensors.partial")
    let original = root.appendingPathComponent("keep")
    try Data("unrelated".utf8).write(to: original)
    for symbolic in [true, false] {
        if symbolic { try FileManager.default.createSymbolicLink(at: partial, withDestinationURL: original) }
        else { try FileManager.default.linkItem(at: original, to: partial) }
        await #expect(throws: EngineError.self) {
            try await manifest.download(into: root, progress: { _ in }) { _ in throw CancellationError() }
        }
        #expect(try Data(contentsOf: original) == Data("unrelated".utf8))
        try FileManager.default.removeItem(at: partial)
    }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_TEST_DOWNLOAD"] == "1"))
func modelDownloadFromHuggingFace() async throws {
    let root = try downloadDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let source = try ModelManifest.bundled()
    // Exercise both the Git and LFS endpoints. Never fetch the 35 GB of weights here.
    let small = source.files.filter { ["config.json", "tiktoken.model"].contains($0.name) }
    try #require(small.count == 2 && small.allSatisfy { $0.bytes <= 5_000_000 })
    let manifest = ModelManifest(model: source.model, revision: source.revision, files: small)
    try await manifest.download(into: root) { _ in }
    try manifest.verify(in: root) { _ in }
}

@Test(.enabled(if: ProcessInfo.processInfo.environment["AIRIN_TEST_DOWNLOAD"] == "1" &&
                   ProcessInfo.processInfo.environment["AIRIN_TEST_MODEL"] != nil))
func modelDownloadResumesAnActualWeightRange() async throws {
    let root = try downloadDirectory()
    defer { try? FileManager.default.removeItem(at: root) }
    let source = try ModelManifest.bundled()
    let file = try #require(source.files.first(where: { $0.name.hasSuffix(".safetensors") }))
    let model = try #require(ProcessInfo.processInfo.environment["AIRIN_TEST_MODEL"])
    let original = URL(fileURLWithPath: model).appendingPathComponent(file.name).resolvingSymlinksInPath()
    let partial = root.appendingPathComponent(".airin-\(source.revision)-\(file.name).partial")
    // The temporary APFS clone shares the original data. Only fetch the final 1 MiB.
    try #require(clonefile(original.path, partial.path, 0) == 0)
    let handle = try FileHandle(forWritingTo: partial)
    let prefix = file.bytes - (1 << 20)
    try handle.truncate(atOffset: UInt64(prefix))
    try handle.close()
    let manifest = ModelManifest(model: source.model, revision: source.revision, files: [file])
    try await manifest.download(into: root) { progress in
        #expect(progress.completed >= prefix)
    }
    #expect(try file.matches(root.appendingPathComponent(file.name)))
    try file.checkSize(original)
}
