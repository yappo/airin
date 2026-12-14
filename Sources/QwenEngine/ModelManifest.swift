import CryptoKit
import Foundation

/// The application ships this inventory. The model itself lives outside the app.
package struct ModelManifest: Decodable, Sendable {
    struct File: Decodable, Sendable {
        let name: String
        let bytes: Int
        let sha256: String?
        let git_blob: String?

        var required: Bool {
            name.hasSuffix(".safetensors") || [
                "config.json", "model.safetensors.index.json", "tokenizer_config.json", "tiktoken.model"
            ].contains(name)
        }

        func checkSize(_ url: URL) throws {
            let path = url.resolvingSymlinksInPath()
            guard let info = try? path.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]),
                  info.isRegularFile == true, info.fileSize == bytes else {
                throw EngineError("Missing or incomplete model file: \(name)")
            }
        }

        func matches(_ url: URL, progress: (Int) -> Void = { _ in }) throws -> Bool {
            try checkSize(url)
            let handle = try FileHandle(forReadingFrom: url)
            defer { try? handle.close() }
            func digest<H: HashFunction>(_ hash: inout H) throws -> String {
                var count = 0
                while count < bytes {
                    try Task.checkCancellation()
                    guard let data = try handle.read(upToCount: min(8 << 20, bytes - count)), !data.isEmpty else {
                        throw EngineError("Incomplete model file: \(name)")
                    }
                    hash.update(data: data)
                    count += data.count
                    progress(count)
                }
                return hash.finalize().map { String(format: "%02x", $0) }.joined()
            }
            if let expected = sha256 {
                var hash = SHA256()
                return try digest(&hash) == expected
            }
            var hash = Insecure.SHA1()
            hash.update(data: Data("blob \(bytes)\0".utf8))
            return try digest(&hash) == git_blob
        }
    }

    let model: String
    let revision: String
    let files: [File]

    package var folderName: String { (model as NSString).lastPathComponent }
    package var totalBytes: Int { files.reduce(0) { $0 + $1.bytes } }

    package static func bundled() throws -> Self {
        guard let url = Bundle.module.url(forResource: "model-manifest", withExtension: "json") else {
            throw EngineError("The application is missing its model manifest.")
        }
        return try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
    }

    // Check metadata and shard sizes when loading. Full hashing on every launch
    // would pull 35 GB of weights into the file cache before the first request.
    package func checkForInference(in directory: URL) throws {
        for entry in files where entry.required {
            let url = directory.appendingPathComponent(entry.name)
            if entry.name.hasSuffix(".safetensors") {
                try entry.checkSize(url)
            } else if try !entry.matches(url) {
                throw mismatch(entry)
            }
        }
    }

    func mismatch(_ file: File) -> EngineError {
        EngineError("\(file.name) does not match \(folderName) at revision \(revision.prefix(12)).")
    }

    package struct Progress: Sendable {
        package let file: String
        package let completed: Int
        package let total: Int
        package let verifying: Bool
    }

    /// Read the existing folder in place, including Hugging Face snapshot links.
    /// No network requests, conversion, or writes to the user's model.
    package func verify(in directory: URL, progress: @Sendable (Progress) -> Void) throws {
        let required = files.filter(\.required)
        for file in required { try file.checkSize(directory.appendingPathComponent(file.name)) }
        let total = required.reduce(0) { $0 + $1.bytes }
        var completed = 0
        for file in required {
            let matches = try file.matches(directory.appendingPathComponent(file.name)) { count in
                progress(Progress(file: file.name, completed: completed + count, total: total, verifying: true))
            }
            guard matches else { throw mismatch(file) }
            completed += file.bytes
        }
    }
}
