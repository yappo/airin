import CryptoKit
import Darwin
import Foundation

/// Use the same exclusions for discovery, direct access and the inputs of
/// child processes. A sandbox cannot protect a secret already copied into it.
package enum WorkspacePaths {
    static let maximumSnapshotBytes: Int64 = 1 << 30
    static let privateDirectories: Set<String> = [
        ".git", ".qwen-agent", ".ssh", ".aws", ".gnupg", ".azure", ".kube", ".docker"
    ]

    // POSIX splits at every slash byte. Swift Character boundaries can
    // combine a slash with the first scalar of the next directory name.
    package static func components(_ name: String) -> [String] {
        name.utf8.split(separator: 47, omittingEmptySubsequences: false).map { String(decoding: $0, as: UTF8.self) }
    }

    static func excluded(_ part: String) -> Bool {
        let key = part.lowercased()
        if key == ".env" || (key.hasPrefix(".env.") && ![".env.example", ".env.sample", ".env.template"].contains(key)) {
            return true
        }
        if privateDirectories.contains(key) || [
            ".netrc", ".npmrc", ".pypirc", ".git-credentials", ".envrc", "credentials.json",
            "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519", ".models", ".runs", ".reference-venv",
            ".build", "deriveddata"].contains(key) { return true }
        return [".key", ".pem", ".p12", ".pfx", ".keychain", ".keychain-db"].contains { key.hasSuffix($0) }
    }

    package static func valid(_ part: String) -> Bool {
        !part.isEmpty && part != "." && part != ".." && !part.utf8.contains(47) &&
        !part.unicodeScalars.contains { CharacterSet.controlCharacters.contains($0) || $0.properties.isBidiControl }
    }

    package static func validate(_ name: String) throws {
        let parts = components(name)
        guard name.utf8.count < PATH_MAX, parts.count <= 64,
              parts.allSatisfy({ valid($0) && !excluded($0) }) else {
            throw EngineError("Expected a relative file path outside private files, build caches and agent or Git metadata")
        }
    }

    static func projectDirectory(_ root: URL) throws -> URL {
        guard root.isFileURL, let resolved = realpath(root.path, nil) else {
            throw EngineError("Select an existing workspace directory")
        }
        defer { free(resolved) }
        let directory = URL(fileURLWithPath: String(cString: resolved), isDirectory: true)
        let home = FileManager.default.homeDirectoryForCurrentUser.resolvingSymlinksInPath().path
        guard directory.path != "/", home != directory.path, !home.hasPrefix(directory.path + "/"),
              !WorkspacePaths.components(directory.path).contains(where: { WorkspacePaths.privateDirectories.contains($0.lowercased()) })
        else { throw EngineError("Select a project directory outside private or session data") }
        return directory
    }

    static func isConfiguration(_ name: String) -> Bool {
        components(name).contains { part in
            part.utf8.first == 46 || ["agents.md", "agents.override.md", "claude.md", "head", "config", "hooks", "objects", "refs"].contains(part.lowercased())
        }
    }

    // Resolve link targets lexically. Never allow a path that could step
    // outside the selected tree, even if subsequent components step back in.
    static func linkTarget(_ target: String, at name: String, check: (String) throws -> Void = { _ in }) throws -> String {
        try validate(name)
        guard !target.isEmpty, target.utf8.first != 47, target.utf8.count < PATH_MAX else {
            throw EngineError("Expected a relative link target")
        }
        let from = Array(components(name).dropLast())
        var to = from
        for component in components(target) where !component.isEmpty {
            if component == "." { continue }
            if component == ".." {
                guard to.popLast() != nil else { throw EngineError("The link target is outside the workspace") }
            } else {
                to.append(component)
                let path = to.joined(separator: "/")
                try validate(path)
                try check(path)
            }
        }
        let shared = zip(from, to).prefix { $0.utf8.elementsEqual($1.utf8) }.count
        let relative = (Array(repeating: "..", count: from.count - shared) + Array(to.dropFirst(shared))).joined(separator: "/")
        return relative.isEmpty ? "." : "./" + relative
    }
}

/// Anchor each operation to the selected directory. Do not follow a link
/// substituted in any parent while a prompt is on screen, or open a FIFO.
struct WorkspaceFiles {
    let url: URL
    private let handle: FileHandle
    private var fd: Int32 { handle.fileDescriptor }

    init(_ directory: URL) throws {
        url = directory
        let descriptor = open(directory.path, O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW_ANY)
        guard descriptor >= 0 else { throw EngineError("Cannot open a local directory without links") }
        handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
    }

    func checkIdentity() throws {
        var current = stat(), selected = stat()
        guard lstat(url.path, &current) == 0, fstat(fd, &selected) == 0,
              current.st_ino == selected.st_ino, current.st_dev == selected.st_dev else {
            throw EngineError("Directory changed during the operation")
        }
    }

    private func parent(_ name: String, create: Bool) throws -> (FileHandle, String) {
        try checkIdentity()
        var parts = WorkspacePaths.components(name)
        guard parts.allSatisfy(WorkspacePaths.valid), let leaf = parts.popLast() else { throw EngineError("Invalid path") }
        var directory = handle
        for part in parts {
            let next = try withExtendedLifetime(directory) { parent in
                let base = parent.fileDescriptor
                if create, mkdirat(base, part, 0o755) != 0, errno != EEXIST { throw EngineError("Cannot create directory") }
                return openat(base, part, O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW)
            }
            guard next >= 0 else { throw EngineError("Expected a directory without links") }
            directory = FileHandle(fileDescriptor: next, closeOnDealloc: true)
        }
        return (directory, leaf)
    }

    // Discovery uses the same open directory as reads. In particular, enumerating
    // a symlink at an intermediate skill root would expose unrelated filenames.
    func entries(limit: Int) throws -> [String] {
        try checkIdentity()
        let copy = openat(fd, ".", O_RDONLY | O_CLOEXEC | O_DIRECTORY)
        guard copy >= 0 else { throw EngineError("Cannot open directory for discovery") }
        guard let stream = fdopendir(copy) else {
            close(copy)
            throw EngineError("Cannot list directory")
        }
        defer { closedir(stream) }
        var names: [String] = []
        while true {
            errno = 0
            guard let entry = readdir(stream) else {
                guard errno == 0 else { throw EngineError("Cannot read directory") }
                break
            }
            let count = Int(entry.pointee.d_namlen)
            let name = withUnsafeBytes(of: entry.pointee.d_name) { String(bytes: $0.prefix(count), encoding: .utf8) }
            guard let name, WorkspacePaths.valid(name), !WorkspacePaths.excluded(name) else { continue }
            guard names.count < limit else { throw EngineError("Too many skill entries") }
            names.append(name)
        }
        try checkIdentity()
        return names.sorted()
    }

    func entryType(_ name: String) throws -> mode_t? {
        try checkIdentity()
        guard WorkspacePaths.components(name).allSatisfy(WorkspacePaths.valid) else { throw EngineError("Invalid path") }
        var info = stat()
        if fstatat(fd, name, &info, AT_SYMLINK_NOFOLLOW_ANY) == 0 { return info.st_mode & S_IFMT }
        if errno == ENOENT { return nil }
        if errno == ELOOP { return S_IFLNK }
        throw EngineError("Cannot check file type")
    }

    func exists(_ name: String) throws -> Bool {
        try checkIdentity()
        guard WorkspacePaths.components(name).allSatisfy(WorkspacePaths.valid) else { throw EngineError("Invalid path") }
        var info = stat()
        if fstatat(fd, name, &info, AT_SYMLINK_NOFOLLOW_ANY) == 0 { return true }
        if errno == ENOENT { return false }
        throw EngineError("Cannot access this path without following links")
    }

    func file(_ name: String, flags: Int32 = O_RDONLY) throws -> (FileHandle, stat) {
        try checkIdentity()
        guard WorkspacePaths.components(name).allSatisfy(WorkspacePaths.valid) else { throw EngineError("Invalid path") }
        let descriptor = openat(fd, name, flags | O_CLOEXEC | O_NONBLOCK | O_NOFOLLOW_ANY, 0o600)
        guard descriptor >= 0 else { throw EngineError("Cannot open \(name) without following links") }
        let file = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        var info = stat()
        guard fstat(descriptor, &info) == 0, info.st_mode & S_IFMT == S_IFREG, info.st_nlink == 1 else {
            throw EngineError("Expected a regular file without additional links")
        }
        return (file, info)
    }

    func read(_ name: String, limit: Int = 1 << 20, tail: Bool = false) throws -> Data {
        let (input, info) = try file(name)
        defer { try? input.close() }
        if info.st_size > limit {
            guard tail else { throw EngineError("File is too large to read") }
            try input.seek(toOffset: UInt64(info.st_size) - UInt64(limit))
        }
        let data = try input.read(upToCount: limit + 1) ?? Data()
        guard data.count <= limit else { throw EngineError("File grew during the read") }
        return data
    }

    func text(_ name: String, limit: Int = 1 << 20) throws -> String {
        let data = try read(name, limit: limit)
        guard !data.contains(0), let value = String(data: data, encoding: .utf8) else {
            throw EngineError("Expected a UTF-8 text file")
        }
        return value
    }

    func mkdir(_ name: String, parents: Bool, mode: mode_t = 0o755) throws {
        let (directory, leaf) = try parent(name, create: parents)
        defer { withExtendedLifetime(directory) {} }
        if mkdirat(directory.fileDescriptor, leaf, mode) != 0 {
            guard parents, errno == EEXIST else { throw EngineError("Cannot create directory") }
            _ = try parent(name + "/check", create: false)
        }
    }

    func createLink(_ name: String, to target: String, parents: Bool = false) throws {
        let (directory, leaf) = try parent(name, create: parents)
        defer { withExtendedLifetime(directory) {} }
        guard symlinkat(target, directory.fileDescriptor, leaf) == 0 else { throw EngineError("Cannot create link") }
    }

    /// Write a complete sibling and publish it in one rename. In particular
    /// a file that appeared while waiting for approval is never overwritten.
    func write(_ name: String, data: Data, replacing expected: Data? = nil, mode: mode_t = 0o600) throws {
        let (directory, leaf) = try parent(name, create: expected == nil)
        defer { withExtendedLifetime(directory) {} }
        let base = directory.fileDescriptor
        let temp = ".qwen-write-" + UUID().uuidString
        let descriptor = openat(base, temp, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard descriptor >= 0 else { throw EngineError("Cannot create temporary file") }
        let output = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        var published = false
        defer { if !published { unlinkat(base, temp, 0) } }
        try output.write(contentsOf: data)
        var permissions = mode
        if let expected {
            let current = try read(name, limit: expected.count)
            guard current == expected else { throw EngineError("File changed during the operation. Read it again.") }
            var old = stat()
            guard fstatat(base, leaf, &old, AT_SYMLINK_NOFOLLOW) == 0, old.st_nlink == 1,
                  old.st_mode & S_IFMT == S_IFREG else { throw EngineError("File changed during the operation") }
            permissions = old.st_mode & 0o777
        }
        guard fchmod(descriptor, permissions) == 0 else { throw EngineError("Cannot set file permissions") }
        try output.close()
        let flags = expected == nil ? UInt32(RENAME_EXCL) : 0
        guard renameatx_np(base, temp, base, leaf, flags) == 0 else { throw EngineError("Cannot safely save \(name)") }
        published = true
    }

    func move(_ name: String, to target: WorkspaceFiles, as destination: String, expected: Data) throws {
        let (source, leaf) = try parent(name, create: false)
        // Check before creating any destination directories, and again at publication.
        guard try read(name) == expected else { throw EngineError("File changed during the operation. Read it again.") }
        let (output, newName) = try target.parent(destination, create: true)
        defer { withExtendedLifetime((source, output)) {} }
        guard try read(name) == expected else { throw EngineError("File changed during the operation. Read it again.") }
        guard renameatx_np(source.fileDescriptor, leaf, output.fileDescriptor, newName, UInt32(RENAME_EXCL)) == 0 else {
            throw EngineError("Cannot move this file without replacing the destination")
        }
    }

    func digest(_ name: String, includeMode: Bool, copyingTo target: URL? = nil,
                budget: FileBudget? = nil, stop: StopToken? = nil) throws -> Data {
        let (input, info) = try file(name)
        defer { try? input.close() }
        try budget?.check(info.st_size)
        var hash = SHA256()
        let mode = info.st_mode & 0o777
        if includeMode { hash.update(data: Data([UInt8(mode >> 8), UInt8(truncatingIfNeeded: mode)])) }
        var output: FileHandle?
        if let target {
            let descriptor = open(target.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW_ANY | O_CLOEXEC, mode)
            guard descriptor >= 0 else { throw EngineError("Cannot create isolated project file: " + String(cString: strerror(errno))) }
            output = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
            guard fchmod(descriptor, mode) == 0 else { throw EngineError("Cannot copy file mode") }
        }
        defer { try? output?.close() }
        while let bytes = try input.read(upToCount: 1 << 20), !bytes.isEmpty {
            try stop?.check()
            try budget?.consume(bytes.count)
            hash.update(data: bytes)
            try output?.write(contentsOf: bytes)
        }
        return Data(hash.finalize())
    }
}

/// Count bytes actually read as well as the size reported before reading.
/// A file can grow while it is being copied.
final class FileBudget {
    private var remaining: Int64

    init(bytes: Int64 = WorkspacePaths.maximumSnapshotBytes) { remaining = bytes }

    func check(_ length: Int64) throws {
        guard length >= 0, length <= remaining else {
            throw EngineError("The isolated project or build exceeds 1 GiB. Select a smaller project directory.")
        }
    }

    func consume(_ bytes: Int) throws {
        try check(Int64(bytes))
        remaining -= Int64(bytes)
    }
}
