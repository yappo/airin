import CryptoKit
import Foundation

enum ProjectCommand {
    static let searchPath = [
        "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin",
        "/Applications/Xcode.app/Contents/Developer/usr/bin",
        "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"
    ]

    static func executable(_ name: String, in project: URL) throws -> URL {
        guard !name.isEmpty, !name.utf8.contains(0) else { throw EngineError("Expected a project command") }
        let files = FileManager.default
        if name.contains("/") {
            let url = (name.hasPrefix("/") ? URL(fileURLWithPath:name) : project.appendingPathComponent(name)).standardizedFileURL
            guard url.resolvingSymlinksInPath().path.hasPrefix(project.resolvingSymlinksInPath().path + "/"), files.isExecutableFile(atPath:url.path)
            else { throw EngineError("Use an installed command name or an executable inside the built project") }
            return url
        }
        for dir in searchPath {
            let url = URL(fileURLWithPath:dir).appendingPathComponent(name)
            // Multi-call drivers select their mode using the invoked executable name.
            if files.isExecutableFile(atPath:url.path) { return url }
        }
        throw EngineError("Installed command not found: " + name)
    }

    /// Include modes and link targets so a verified test never runs a different artifact.
    static func fingerprint(_ directory: URL) throws -> Data {
        let fm = FileManager.default
        let paths = try fm.subpathsOfDirectory(atPath:directory.path).sorted()
        var hash = SHA256()
        for path in paths {
            let item = directory.appendingPathComponent(path)
            let attributes = try fm.attributesOfItem(atPath:item.path)
            let type = attributes[.type] as? FileAttributeType
            let mode = attributes[.posixPermissions] as? NSNumber
            hash.update(data:Data((path + "\0" + String(mode?.intValue ?? 0) + "\0").utf8))
            switch type {
            case .typeDirectory: hash.update(data:Data([0]))
            case .typeRegular:
                hash.update(data:Data([1]))
                let file = try FileHandle(forReadingFrom:item)
                defer { try? file.close() }
                var content = SHA256()
                while let bytes = try file.read(upToCount:1_048_576), !bytes.isEmpty { content.update(data:bytes) }
                hash.update(data:Data(content.finalize()))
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
    (allow sysctl-read mach-lookup file-read-metadata process-fork)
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
