import CryptoKit
import Darwin
import Foundation

enum ProjectCommand {
    static let searchPath = [
        "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin",
        "/Applications/Xcode.app/Contents/Developer/usr/bin",
        "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"
    ]

    private static func executable(_ url: URL) -> Bool {
        var info = stat()
        return stat(url.path, &info) == 0 && info.st_mode & S_IFMT == S_IFREG && FileManager.default.isExecutableFile(atPath: url.path)
    }

    static func executable(_ name: String, in project: URL) throws -> URL {
        guard !name.isEmpty, !name.utf8.contains(0) else { throw EngineError("Expected a project command") }
        if name.utf8.contains(47) {
            let url = name.utf8.first == 47 ? URL(fileURLWithPath: name) : project.appendingPathComponent(name)
            guard let path = realpath(url.path, nil) else { throw EngineError("Project executable not found") }
            defer { free(path) }
            // Both paths must use the same representation of /private/var.
            guard let root = realpath(project.path, nil) else { throw EngineError("Project directory is unavailable") }
            defer { free(root) }
            let base = String(cString: root) + "/"
            guard String(cString: path).utf8.starts(with: base.utf8), executable(url)
            else { throw EngineError("Use an installed command name or an executable inside the built project") }
            return url
        }
        return try installed(name)
    }

    // Report a local alternative only for run_program on the verified build.
    // A bare name must never select a file supplied by the project.
    static func validateRunner(_ name: String, in build: URL) throws {
        do { _ = try executable(name, in: build) }
        catch let error as EngineError {
            guard WorkspacePaths.valid(name), !WorkspacePaths.excluded(name), name.utf8.count < 256,
                  name.allSatisfy({ $0.isLetter || $0.isNumber || "+-_.".contains($0) }),
                  (try? executable("./" + name, in: build)) != nil else { throw error }
            throw EngineError("\(error.description). To run the executable in this project, retry with run_program.command=\"./\(name)\". Keep the same arguments, input and expected output.")
        }
    }

    static func installed(_ name: String) throws -> URL {
        guard WorkspacePaths.valid(name) else { throw EngineError("Expected an installed command name") }
        for dir in searchPath {
            let url = URL(fileURLWithPath:dir).appendingPathComponent(name)
            // Multi-call drivers select their mode using the invoked executable name.
            if executable(url) { return url }
        }
        if let hint = versionHint(name) { throw EngineError(hint) }
        throw EngineError("Installed command not found: " + name)
    }

    // An unknown program might interpret "--version" as a file or action.
    // Keep discovery of arbitrary names separate from actually invoking tools.
    static func isVersionQuery(_ name: String, _ argv: [String]) -> Bool {
        if name == "go" { return argv == ["version"] }
        return argv == ["--version"] && [
            "swift", "swiftc", "clang", "clang++", "gcc", "g++", "cc", "c++", "make", "cmake",
            "python", "python3", "node", "perl", "ruby", "rustc", "cargo", "php", "zig", "deno", "bun"
        ].contains(name)
    }

    // The host's mandatory sandbox stays in effect for the manifest,
    // compiler and build products. Do not silently change a requested build.
    static let swiftPackageOptions = [
        "--disable-sandbox", "--build-system", "native", "--cache-path", ".cache",
        "--config-path", ".config", "--security-path", ".security"
    ]

    static func buildHint(_ command: String, arguments: [String], output: String) -> String? {
        guard command == "swift", arguments.first == "build",
              output.contains("sandbox_apply: Operation not permitted") || output.contains("error: permissionDenied"),
              !arguments.starts(with: ["build"] + swiftPackageOptions) else { return nil }
        return """
        SwiftPM cannot nest another sandbox here. The host sandbox remains mandatory for all subprocesses. \
        For a local package try swift build \(swiftPackageOptions.joined(separator: " ")) with any needed build options. \
        For a standalone CLI you can compile its source files directly.
        """
    }

    // Only suggest commands from the same fixed directories used by build.
    // Never substitute a different program on the caller's behalf.
    static func versionHint(_ name: String, directories: [String] = searchPath) -> String? {
        guard !name.isEmpty, name.utf8.count < 255, name.allSatisfy({
            $0.isASCII && ($0.isLetter || $0.isNumber || "+-_.".contains($0))
        }), name.first?.isLetter == true else { return nil }
        func present(_ label: String) -> Bool {
            let fm = FileManager.default
            return directories.contains { root in
                let path = root + "/" + label
                var directory: ObjCBool = false
                return fm.fileExists(atPath:path, isDirectory:&directory)
                    && !directory.boolValue && fm.isExecutableFile(atPath:path)
            }
        }
        guard !present(name) else { return nil }
        let versions = (1...9).map { name + String($0) }.filter(present)
        guard !versions.isEmpty else { return nil }
        return "No installed command named " + name + ". Found " + versions.joined(separator:", ") + "."
    }

    /// Include modes and link targets. For a reused test directory check
    /// every path in the original build, leaving room for new test data.
    static func fingerprint(_ directory: URL, original: URL? = nil, fixtureLinks: [String: String] = [:],
                            stop: StopToken? = nil) throws -> Data {
        let fm = FileManager.default
        let files = try WorkspaceFiles(directory)
        let paths = try fm.subpathsOfDirectory(atPath:directory.path).sorted()
        guard paths.count <= 100_000 else { throw EngineError("Too many files in the build output") }
        let built = try original.map { Set(try fm.subpathsOfDirectory(atPath: $0.path)) }
        let budget = FileBudget()
        var hash = SHA256()
        for path in paths {
            try stop?.check()
            let item = directory.appendingPathComponent(path)
            let attributes = try fm.attributesOfItem(atPath:item.path)
            let type = attributes[.type] as? FileAttributeType
            let mode = attributes[.posixPermissions] as? NSNumber
            if let built, !built.contains(path) {
                if type == .typeSymbolicLink, let target = fixtureLinks[path],
                   try fm.destinationOfSymbolicLink(atPath: item.path).utf8.elementsEqual(target.utf8) {
                    continue
                }
                // Do not follow or import links and special files produced
                // by a previous test when retaining its data.
                guard type == .typeDirectory || type == .typeRegular else {
                    throw EngineError("Unexpected link or special file in the test output")
                }
                if type == .typeRegular {
                    let (file, info) = try files.file(path)
                    try file.close()
                    try budget.consume(Int(info.st_size))
                }
                continue
            }
            hash.update(data:Data((path + "\0" + String(mode?.intValue ?? 0) + "\0").utf8))
            switch type {
            case .typeDirectory: hash.update(data:Data([0]))
            case .typeRegular:
                hash.update(data:Data([1]))
                hash.update(data: try files.digest(path, includeMode: false, budget: budget, stop: stop))
            case .typeSymbolicLink:
                hash.update(data:Data([2]))
                hash.update(data:Data((try fm.destinationOfSymbolicLink(atPath:item.path) + "\0").utf8))
            default: throw EngineError("Unsupported file in build output: " + path)
            }
        }
        return Data(hash.finalize())
    }

    // Both compilers and tests operate on a copy. The agent's journal and the user's
    // personal directories are outside the tool's readable and writable roots.
    static let policy = """
    (deny default)
    (import "system.sb")
    (deny network* file-write*)
    (allow sysctl-read file-read-metadata process-fork)
    (allow file-read* file-map-executable process-exec
      (subpath "/System") (subpath "/usr/bin") (subpath "/bin") (subpath "/usr/lib")
      (subpath "/usr/share") (subpath "/usr/libexec") (subpath "/Library/Apple") (subpath "/Library/Developer")
      (subpath "/Applications/Xcode.app/Contents") (subpath "/opt/homebrew/Cellar")
      (subpath "/opt/homebrew/opt") (subpath "/opt/homebrew/bin") (subpath "/opt/homebrew/lib")
      (subpath "/usr/local/Cellar") (subpath "/usr/local/opt") (subpath "/usr/local/bin") (subpath "/usr/local/lib")
      (subpath (param "PROJECT")) (subpath (param "TEMP")) (literal (param "EXE")))
    (allow file-read* (literal "/Library/Preferences/com.apple.dt.Xcode.plist"))
    (allow file-read* (literal "/opt/homebrew/etc/openssl@3/openssl.cnf") (literal "/usr/local/etc/openssl@3/openssl.cnf") (literal "/private/etc/ssl/openssl.cnf"))
    (allow file-read* (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random") (literal "/dev/zero")
      (literal "/private/var/db/timezone/zoneinfo.default") (subpath "/private/var/db/timezone"))
    (allow file-write* (subpath (param "PROJECT")) (subpath (param "TEMP")) (literal "/dev/null"))
    """
}
