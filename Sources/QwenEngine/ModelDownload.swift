import Darwin
import Foundation

extension ModelManifest {
    typealias Fetch = @Sendable (URLRequest) async throws -> (Data, HTTPURLResponse)

    package func download(into directory: URL, progress: @Sendable (Progress) -> Void) async throws {
        let config = URLSessionConfiguration.ephemeral
        config.httpShouldSetCookies = false
        config.urlCredentialStorage = nil
        config.urlCache = nil
        config.timeoutIntervalForRequest = 120
        let session = URLSession(configuration: config)
        defer { session.invalidateAndCancel() }
        try await download(into: directory, progress: progress) { request in
            let (temp, response) = try await session.download(for: request, delegate: ModelTransferLimit())
            defer { try? FileManager.default.removeItem(at: temp) }
            guard let http = response as? HTTPURLResponse,
                  http.url?.scheme == "https",
                  let size = try temp.resourceValues(forKeys: [.fileSizeKey]).fileSize,
                  size <= ModelTransferLimit.bytes else {
                throw EngineError("Unexpected response from Hugging Face.")
            }
            return (try Data(contentsOf: temp), http)
        }
    }

    func download(into directory: URL, progress: @Sendable (Progress) -> Void, fetch: Fetch) async throws {
        let manager = FileManager.default
        try manager.createDirectory(at: directory, withIntermediateDirectories: true)
        guard try directory.resourceValues(forKeys: [.isSymbolicLinkKey]).isSymbolicLink == false else {
            throw EngineError("Choose a download folder that is not a symbolic link.")
        }

        var needed = 0
        for file in files {
            let destination = directory.appendingPathComponent(file.name)
            if manager.fileExists(atPath: destination.path) {
                try file.checkSize(destination)
            } else {
                let size = (try? partial(file, in: directory).resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                needed += max(0, file.bytes - size)
            }
        }
        if needed > 0, let space = try? directory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey]),
           let available = space.volumeAvailableCapacityForImportantUsage, available < needed {
            let size = ByteCountFormatter.string(fromByteCount: Int64(needed), countStyle: .file)
            throw EngineError("This download needs \(size) of free space. Choose a different disk or free up space and retry.")
        }

        var completed = 0
        for file in files {
            try Task.checkCancellation()
            let destination = directory.appendingPathComponent(file.name)
            if manager.fileExists(atPath: destination.path) {
                let matches = try file.matches(destination) { bytes in
                    progress(Progress(file: file.name, completed: completed + bytes, total: totalBytes, verifying: true))
                }
                guard matches else { throw mismatch(file) }
            } else {
                try await transfer(file, to: destination, completed: completed, progress: progress, fetch: fetch)
            }
            completed += file.bytes
        }
    }

    private func partial(_ file: File, in directory: URL) -> URL {
        directory.appendingPathComponent(".airin-\(revision)-\(file.name).partial")
    }

    private func transfer(_ file: File, to destination: URL, completed: Int,
                          progress: @Sendable (Progress) -> Void, fetch: Fetch) async throws {
        // The partial file is a contiguous prefix. Resume at its actual length
        // even if the app quit before the last write finished.
        let temporary = partial(file, in: destination.deletingLastPathComponent())
        let fd = open(temporary.path, O_CREAT | O_RDWR | O_NOFOLLOW | O_EXLOCK | O_NONBLOCK, 0o600)
        guard fd >= 0 else { throw EngineError("Cannot open the partial download for \(file.name). Check that it is writable and not in use.") }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        defer { try? handle.close() }
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_nlink == 1 else {
            throw EngineError("Invalid partial download for \(file.name). Choose a different folder.")
        }
        if info.st_size > file.bytes { try handle.truncate(atOffset: 0) }
        var offset = Int(try handle.seekToEnd())
        while offset < file.bytes {
            try Task.checkCancellation()
            progress(Progress(file: file.name, completed: completed + offset, total: totalBytes, verifying: false))
            let end = min(offset + ModelTransferLimit.bytes, file.bytes)
            let data = try await readRange(offset..<end, file: file, fetch: fetch)
            try Task.checkCancellation()
            try handle.write(contentsOf: data)
            offset = end
        }
        try handle.synchronize()
        progress(Progress(file: file.name, completed: completed + offset, total: totalBytes, verifying: true))
        guard try file.matches(temporary) else {
            try handle.truncate(atOffset: 0)
            throw EngineError("Verification failed for \(file.name). Resume the download to retry this file.")
        }
        try Task.checkCancellation()
        // Never replace an existing file, even if it appeared during download.
        guard renamex_np(temporary.path, destination.path, UInt32(RENAME_EXCL)) == 0 else {
            throw EngineError("Could not save \(file.name). Check the destination and try again.")
        }
    }

    private func readRange(_ range: Range<Int>, file: File, fetch: Fetch) async throws -> Data {
        let bounds = "\(range.lowerBound)-\(range.upperBound - 1)"
        let path = "https://huggingface.co/\(model)/resolve/\(revision)/\(file.name)?bytes=\(bounds)"
        guard let url = URL(string: path) else { throw EngineError("Invalid model download URL.") }
        var request = URLRequest(url: url)
        request.setValue("bytes=\(bounds)", forHTTPHeaderField: "Range")
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        for attempt in 0...3 {
            try Task.checkCancellation()
            do {
                let (data, response) = try await fetch(request)
                if [408, 429].contains(response.statusCode) || response.statusCode >= 500 {
                    throw URLError(.resourceUnavailable)
                }
                let validRange = response.statusCode == 206 &&
                    response.value(forHTTPHeaderField: "Content-Range") == "bytes \(bounds)/\(file.bytes)"
                let whole = response.statusCode == 200 && range == 0..<file.bytes
                guard (validRange || whole) && data.count == range.count else {
                    throw EngineError("Unexpected response for \(file.name) (HTTP \(response.statusCode)). Try again later.")
                }
                return data
            } catch is URLError {
                try Task.checkCancellation()
                if attempt < 3 { try await Task.sleep(for: .seconds(1 << attempt)) }
            }
        }
        throw EngineError("Could not download \(file.name) from Hugging Face. Check your connection and resume the download.")
    }
}

private final class ModelTransferLimit: NSObject, URLSessionDownloadDelegate {
    static let bytes = 16 << 20

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didFinishDownloadingTo location: URL) {}

    func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask,
                    didWriteData bytesWritten: Int64, totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        if totalBytesWritten > Self.bytes || totalBytesExpectedToWrite > Self.bytes { downloadTask.cancel() }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
                    completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
        completionHandler(request.url?.scheme == "https" ? request : nil)
    }
}
