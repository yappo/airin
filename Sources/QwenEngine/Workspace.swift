import CryptoKit
import Darwin
import Foundation

public final class StopToken: @unchecked Sendable {
    private let lock = NSLock()
    private var stopped = false
    private var instructions = [String]()
    public init() {}
    public func cancel() { lock.withLock { stopped = true } }
    public var isCancelled: Bool { lock.withLock { stopped } }
    public func addInstruction(_ text: String) {
        guard !text.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty else { return }
        lock.withLock { instructions.append(text) }
    }
    var hasInstructions: Bool { lock.withLock { !instructions.isEmpty } }
    func takeInstructions() -> [String] {
        lock.withLock { let pending = instructions; instructions.removeAll(); return pending }
    }
    func check() throws { if isCancelled { throw CancellationError() } }
}

struct ToolCall: Equatable {
    let name: String
    let arguments: [String: String]
    var summary: String {
        if let path = arguments["path"] { return name + " " + path }
        if name == "run_program" || name == "run_command" || (name == "build" && arguments["command"] != nil) {
            return name + (arguments["command"].map { " " + $0 } ?? "") + " " + (arguments["arguments"] ?? "[]") +
                (arguments["line_ending"].map { " line_ending=" + $0 } ?? "") +
                (arguments["expected_exit"].map { " expected_exit=" + $0 } ?? "") +
                (arguments["stdin"].flatMap { $0.isEmpty ? nil : " stdin=" + String($0.prefix(180)) } ?? "")
        }
        return name
    }
}

public struct AgentEvent: Codable, Sendable {
    public let operation: String
    public let message: String
    public let success: Bool
    public var artifact: String? = nil
    public var callID: String? = nil
    public var arguments: [String:String]? = nil
    public var logs: [String:String]? = nil
    // Older journals have no timestamp and remain readable on resume.
    public var timestamp: TimeInterval? = Date().timeIntervalSince1970
}

extension AgentEvent {
    public init(operation: String, message: String, success: Bool) {
        self.init(operation: operation, message: message, success: success, artifact: nil)
    }
}

struct ProcessResult {
    let status: Int32
    let output: String
    let logs: [String:String]
    var artifact: String? = nil
}

final class CodingWorkspace {
    let root: URL
    let state: URL
    let temp: URL
    let stop: StopToken
    private let manager = FileManager.default
    private var builtSources: [String: Data]?
    private var projectImage: URL?
    private(set) var lastProjectRunner: String?
    var hasBuiltChanges: Bool { builtSources?.keys.contains(where: changed.contains) == true }
    private var verifiedBinary: Data?
    private var swiftToolchain: (compiler: URL, sdk: URL)?
    private var observed = [String: Data]()
    private let lockFile: Int32
    let resuming: Bool
    private(set) var lastRunPassed = false
    private(set) var changed = Set<String>()

    init(root: URL, stop: StopToken, resume: Bool = false) throws {
        self.root = root.standardizedFileURL.resolvingSymlinksInPath()
        self.stop = stop
        guard try self.root.resourceValues(forKeys: [.isDirectoryKey]).isDirectory == true else {
            throw EngineError("Select an existing workspace directory")
        }
        state = self.root.appendingPathComponent(".qwen-agent", isDirectory: true)
        guard (try? manager.destinationOfSymbolicLink(atPath: state.path)) == nil else { throw EngineError("Invalid session directory") }
        resuming = resume
        if resume {
            guard manager.fileExists(atPath: state.appendingPathComponent("request.txt").path) else { throw EngineError("No existing session to resume") }
        } else {
            guard !manager.fileExists(atPath: state.path) else { throw EngineError("Use resume to continue the existing session") }
            try manager.createDirectory(at: state, withIntermediateDirectories: false)
        }
        temp = manager.temporaryDirectory.appendingPathComponent("qwen-" + UUID().uuidString).resolvingSymlinksInPath()
        try manager.createDirectory(at: temp, withIntermediateDirectories: false)
        let fd = open(state.appendingPathComponent("session.lock").path, O_CREAT | O_RDWR | O_NOFOLLOW, 0o600)
        guard fd >= 0 else { throw EngineError("Cannot open session lock") }
        guard flock(fd, LOCK_EX | LOCK_NB) == 0 else { close(fd); throw EngineError("Another agent is using this workspace") }
        lockFile = fd
    }
    deinit { close(lockFile); try? manager.removeItem(at: temp) }

    func sessionRequest(_ request: String) throws -> String {
        let file = state.appendingPathComponent("request.txt")
        if !resuming {
            try Data(request.utf8).write(to:file, options:.withoutOverwriting)
            return request
        }
        if !request.isEmpty { try appendInstruction(request) }
        return try recoveryRequest()
    }
    func appendInstruction(_ request: String) throws {
        let file = state.appendingPathComponent("instructions.txt")
        let previous = (try? String(contentsOf:file,encoding:.utf8)) ?? ""
        try Data((previous + "\n" + request).utf8).write(to:file, options:.atomic)
        lastRunPassed = false
    }
    func recoveryRequest() throws -> String {
        let original = try String(contentsOf:state.appendingPathComponent("request.txt"), encoding:.utf8)
        let instructions = (try? String(contentsOf:state.appendingPathComponent("instructions.txt"),encoding:.utf8)) ?? ""
        let journal = state.appendingPathComponent("events.jsonl")
        let history = (try? String(contentsOf:journal,encoding:.utf8)) ?? ""
        var recent = [String]()
        var runs = [String:ToolCall]()
        struct Input: Hashable { let command: String?; let arguments: [String]; let stdin: Data }
        var failures = [(Input,String)]()
        for line in history.split(separator:"\n") {
            guard let event = try? JSONDecoder().decode(AgentEvent.self,from:Data(line.utf8)) else { continue }
            recent.append(event.operation + " " + String(event.message.suffix(900)))
            if event.operation == "instruction" { failures.removeAll() }
            if event.operation == "start", let id = event.callID, let args = event.arguments,
               event.message == "run_program" || event.message.hasPrefix("run_program ") {
                runs[id] = ToolCall(name:"run_program",arguments:args)
            } else if let id = event.callID, let call = runs.removeValue(forKey:id), event.operation == "run_program" {
                let args = call.arguments
                if let argv = try? JSONDecoder().decode([String].self,from:Data((args["arguments"] ?? "[]").utf8)),
                   let input = try? AgentTools.standardInput(args["stdin"] ?? "",lineEnding:args["line_ending"] ?? "as_is") {
                    let key = Input(command:args["command"],arguments:argv,stdin:Data(input.utf8))
                    failures.removeAll { $0.0 == key }
                    if !event.success {
                        failures.append((key,call.summary + " -> " + String(event.message.prefix(320))))
                    }
                }
            }
            if ["write_file","edit_file"].contains(event.operation), event.success, event.message.hasPrefix("Wrote ") {
                changed.insert(String(event.message.dropFirst(6)))
            }
        }
        let verification: String
        if try verified() {
            verification = lastRunPassed
                ? "The current sources were built and successfully run. Reuse completed checks. Finish if the user requirements are covered."
                : "The current sources are already built. Inspect the last run and verify outstanding cases."
        } else { verification = "Rebuild and verify the current files." }
        let openChecks = failures.isEmpty ? "" : "\nProgram checks whose latest run did not match its expected exit. Inspect the relevant source and rerun the failing case after a fix. If an error exit is intentional, specify its expected status.\n" + failures.suffix(4).map { $0.1 }.joined(separator:"\n")
        return original + (instructions.isEmpty ? "" : "\nAdditional user instructions:\n" + instructions) + "\n\nContinue the current session. Inspect current files before editing. Check existing effects before repeating an unfinished tool call. " + verification + "\nFiles:\n" + (try files()).joined(separator:"\n") + "\nRecent journal entries:\n" + String(recent.suffix(20).joined(separator:"\n").suffix(5500)) + openChecks
    }

    private static func isControlPath(_ component: String) -> Bool {
        [".qwen-agent",".git"].contains(component.lowercased())
    }

    func path(_ name: String) throws -> URL {
        let parts = name.split(separator: "/", omittingEmptySubsequences: false)
        guard !name.isEmpty, !name.utf8.contains(0),
              parts.allSatisfy({ !$0.isEmpty && $0 != "." && $0 != ".." && !Self.isControlPath(String($0)) }) else {
            throw EngineError("Expected a relative workspace path outside agent and Git metadata")
        }
        var url = root
        for part in parts {
            url.appendPathComponent(String(part))
            if (try? manager.destinationOfSymbolicLink(atPath: url.path)) != nil {
                throw EngineError("Symbolic links are excluded from the workspace")
            }
        }
        return url
    }
    func projectInstructions() throws -> String {
        let url = try path("AGENTS.md")
        return manager.fileExists(atPath:url.path) ? try read("AGENTS.md") : ""
    }
    func recordConfiguration(model: URL, revision: String, effort: String, contextLength: Int, expertWeightMode: String, seed: UInt64, generation: AgentGeneration = .standard) throws {
        let config = try Data(contentsOf:model.appendingPathComponent("config.json"))
        let metadata: [String:Any] = [
            "model_directory":model.standardizedFileURL.path,
            "target_revision":revision,
            "expert_weight_mode":expertWeightMode, "kv_element_bytes":AttentionState.cacheElementBytes,
            "config_sha256":SHA256.hash(data:config).map { String(format:"%02x",$0) }.joined(),
            "system":AgentTools.system, "project_instructions":try projectInstructions(),
            "tool_schemas":try AgentTools.definitions.map { try JSONSerialization.jsonObject(with:Data($0.schema.utf8)) },
            "effort":effort, "temperature":1, "top_k":20, "top_p":0.95, "context_tokens":contextLength,
            "sampler_seed":String(seed), "generation_mode":generation.rawValue,
            "sampler":generation == .verified ? "philox-gumbel-v1" : "rank-cdf-v1"
        ]
        let data = try JSONSerialization.data(withJSONObject:metadata,options:[.sortedKeys,.prettyPrinted])
        try data.write(to:state.appendingPathComponent("configuration-"+UUID().uuidString+".json"),options:.withoutOverwriting)
    }

    func files() throws -> [String] {
        var failure: Error?
        let keys: Set<URLResourceKey> = [.isRegularFileKey,.isSymbolicLinkKey,.isDirectoryKey]
        guard let iterator = manager.enumerator(at: root, includingPropertiesForKeys: Array(keys),
            options: [], errorHandler: { _, error in failure = error; return false }) else {
            throw EngineError("Cannot enumerate workspace")
        }
        var result = [String]()
        for case let url as URL in iterator {
            let props = try url.resourceValues(forKeys: keys)
            // FileManager does not descend through symlinks. Calling
            // skipDescendants() on a leaf can skip the next directory instead.
            if props.isSymbolicLink == true { continue }
            if Self.isControlPath(url.lastPathComponent) {
                if props.isDirectory == true { iterator.skipDescendants() }
                continue
            }
            if props.isRegularFile == true {
                let normalized = url.standardizedFileURL.resolvingSymlinksInPath().path
                guard normalized.hasPrefix(root.path + "/") else { throw EngineError("Unexpected enumerated path") }
                result.append(String(normalized.dropFirst(root.path.count + 1)))
            }
        }
        if let failure { throw failure }
        return result.sorted()
    }

    @discardableResult
    func write(_ name: String, content: String) throws -> String {
        let target = try path(name)
        try manager.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
        let data = Data(content.utf8)
        guard data.count <= 1_048_576 else { throw EngineError("Source file exceeds 1 MiB") }
        var old: String?
        if manager.fileExists(atPath: target.path) {
            let previous = try Data(contentsOf:target)
            guard observed[name] == Data(SHA256.hash(data:previous)) else { throw EngineError("Read the current " + name + " before replacing it") }
            old = String(decoding:previous,as:UTF8.self)
        }
        let patch = UUID().uuidString + ".patch"
        try Data(Self.diff(name:name,old:old,new:content).utf8).write(to:state.appendingPathComponent(patch),options:.withoutOverwriting)
        try data.write(to: target, options: .atomic)
        observed[name] = Data(SHA256.hash(data:data))
        changed.insert(name)
        lastRunPassed = false
        return patch
    }
    private static func diff(name: String, old: String?, new: String) -> String {
        func lines(_ text: String) -> [String] {
            if text.isEmpty { return [] }
            var result = text.components(separatedBy:"\n")
            if text.hasSuffix("\n") { result.removeLast() }
            else { result[result.count-1] += "\n\\ No newline at end of file" }
            return result
        }
        let before = lines(old ?? ""), after = lines(new)
        var begin = 0, suffix = 0
        while begin < min(before.count,after.count), before[begin] == after[begin] { begin += 1 }
        if begin == before.count && begin == after.count { return "" }
        while suffix < min(before.count,after.count)-begin, before[before.count-suffix-1] == after[after.count-suffix-1] { suffix += 1 }
        let left = before[begin..<(before.count-suffix)], right = after[begin..<(after.count-suffix)]
        let header = "--- " + (old == nil ? "/dev/null" : "a/" + name) + "\n+++ b/" + name + "\n"
        let position = "@@ -\(left.isEmpty ? begin : begin+1),\(left.count) +\(right.isEmpty ? begin : begin+1),\(right.count) @@\n"
        return header + position + left.map { "-" + $0 + "\n" }.joined() + right.map { "+" + $0 + "\n" }.joined()
    }
    func read(_ name: String) throws -> String {
        let target = try path(name)
        let props = try target.resourceValues(forKeys: [.isRegularFileKey,.fileSizeKey])
        guard props.isRegularFile == true, (props.fileSize ?? Int.max) <= 1_048_576 else {
            throw EngineError("Expected a text file of at most 1 MiB")
        }
        let data = try Data(contentsOf:target)
        guard let text = String(data:data,encoding:.utf8) else { throw EngineError("Expected a UTF-8 file") }
        observed[name] = Data(SHA256.hash(data:data))
        return text
    }
    func edit(_ name: String, old: String, new: String) throws -> String {
        guard !old.isEmpty, observed[name] != nil else { throw EngineError("Read the file and provide a nonempty matching passage") }
        let current = try String(contentsOf:path(name),encoding:.utf8)
        guard let match = current.range(of:old,options:.literal),
              current.range(of:old,options:[.literal,.backwards]) == match else { throw EngineError("The passage must occur exactly once") }
        return try write(name,content:current.replacingCharacters(in:match,with:new))
    }
    private func sourceDigests(all: Bool = false) throws -> [String: Data] {
        var digests = [String: Data]()
        for file in try files() where all || file.hasSuffix(".swift") {
            let url = try path(file)
            var hash = SHA256()
            if all {
                let attributes = try manager.attributesOfItem(atPath:url.path)
                guard let mode = attributes[.posixPermissions] as? NSNumber else { throw EngineError("Cannot read workspace file permissions") }
                hash.update(data:Data([UInt8(truncatingIfNeeded:mode.intValue >> 8), UInt8(truncatingIfNeeded:mode.intValue)]))
            }
            let handle = try FileHandle(forReadingFrom:url)
            defer { try? handle.close() }
            while let bytes = try handle.read(upToCount:1_048_576), !bytes.isEmpty { hash.update(data:bytes) }
            digests[file] = Data(hash.finalize())
        }
        return digests
    }
    var binary: URL { state.appendingPathComponent("program") }
    private func toolchain() throws -> (compiler: URL, sdk: URL) {
        if let swiftToolchain { return swiftToolchain }
        // Xcode's selector maintains its own system cache. Resolve two fixed
        // paths before entering the compiler's writable temporary directory.
        func lookup(_ arguments: [String]) throws -> URL {
            let process = Process(), output = Pipe()
            process.executableURL = URL(fileURLWithPath:"/usr/bin/xcrun")
            process.arguments = ["--sdk","macosx"] + arguments
            process.currentDirectoryURL = URL(fileURLWithPath:"/")
            process.standardOutput = output
            process.standardError = output
            try process.run()
            let bytes = output.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            let path = String(decoding:bytes,as:UTF8.self).trimmingCharacters(in:.whitespacesAndNewlines)
            guard process.terminationStatus == 0, path.hasPrefix("/"), !path.contains("\n") else {
                throw EngineError("Cannot locate the Xcode toolchain: " + path)
            }
            return URL(fileURLWithPath:path)
        }
        let selected = try (compiler:lookup(["--find","swiftc"]),sdk:lookup(["--show-sdk-path"]))
        swiftToolchain = selected
        return selected
    }

    func build() throws -> ProcessResult {
        try stop.check()
        lastRunPassed = false
        builtSources = nil
        projectImage = nil
        lastProjectRunner = nil
        verifiedBinary = nil
        let sources = try sourceDigests()
        guard !sources.isEmpty else { throw EngineError("Supply the project build command and arguments. The no-argument build compiles Swift sources.") }
        let candidate = temp.appendingPathComponent("build-" + UUID().uuidString)
        let args = try sources.keys.sorted().map { try path($0).path }
        let tools = try toolchain()
        let options = ["-sdk",tools.sdk.path,"-tools-directory",tools.compiler.deletingLastPathComponent().path,
                       "-module-cache-path",temp.appendingPathComponent("modules").path,"-o",candidate.path]
        let result = try process(tools.compiler.path, options + args, input:"", compiling:true)
        if result.status == 0 {
            guard try sources == sourceDigests() else { throw EngineError("Source files changed during compilation") }
            let data = try Data(contentsOf: candidate)
            try data.write(to: binary, options: .atomic)
            try manager.setAttributes([.posixPermissions: 0o755], ofItemAtPath: binary.path)
            verifiedBinary = Data(SHA256.hash(data: data))
            builtSources = sources
        }
        return result
    }
    func buildProject(_ command: String, arguments: [String]) throws -> ProcessResult {
        try stop.check()
        lastRunPassed = false
        builtSources = nil
        verifiedBinary = nil
        projectImage = nil
        lastProjectRunner = nil
        let sources = try sourceDigests(all:true)
        guard !sources.isEmpty else { throw EngineError("Build needs workspace files") }
        let stage = temp.appendingPathComponent("project-" + UUID().uuidString)
        try manager.createDirectory(at:stage,withIntermediateDirectories:false)
        defer { try? manager.removeItem(at:stage) }
        for name in sources.keys {
            let destination = stage.appendingPathComponent(name)
            try manager.createDirectory(at:destination.deletingLastPathComponent(),withIntermediateDirectories:true)
            try manager.copyItem(at:path(name),to:destination)
        }
        var result = try projectProcess(command,arguments,directory:stage,input:"",compiling:true)
        if result.status == 0 {
            guard try sources == sourceDigests(all:true) else { throw EngineError("Workspace changed during the build") }
            let image = state.appendingPathComponent("build-" + UUID().uuidString)
            let fingerprint = try ProjectCommand.fingerprint(stage)
            try manager.moveItem(at:stage,to:image)
            verifiedBinary = fingerprint
            result.artifact = image.lastPathComponent
            projectImage = image
            builtSources = sources
        }
        return result
    }

    private func projectProcess(_ name: String, _ arguments: [String], directory: URL,
                                input: String, compiling: Bool) throws -> ProcessResult {
        let executable = try ProjectCommand.executable(name,in:directory)
        return try process(executable.path,arguments,input:input,compiling:compiling,projectDirectory:directory)
    }

    func verified() throws -> Bool {
        if let projectImage, let builtSources, let verifiedBinary {
            return try manager.fileExists(atPath:projectImage.path) && builtSources == sourceDigests(all:true) && verifiedBinary == ProjectCommand.fingerprint(projectImage)
        }
        guard let verifiedBinary, let builtSources else { return false }
        return try builtSources == sourceDigests() && verifiedBinary == Data(SHA256.hash(data: Data(contentsOf: binary)))
    }
    func run(_ args: [String], stdin: String, expectedExit: Int32 = 0, command: String? = nil) throws -> ProcessResult {
        let alreadyRanSuccessfully = lastRunPassed
        lastRunPassed = false
        guard try verified() else { throw EngineError("Build the current source files before running") }
        let result: ProcessResult
        if let image = projectImage {
            guard let command = command ?? lastProjectRunner else { throw EngineError("Supply the built executable or interpreter in run_program.command") }
            let copy = temp.appendingPathComponent("run-" + UUID().uuidString)
            try manager.copyItem(at:image,to:copy)
            defer { try? manager.removeItem(at:copy) }
            result = try projectProcess(command, args, directory:copy, input:stdin, compiling:false)
            if result.status == expectedExit { lastProjectRunner = command }
        } else {
            guard command == nil else { throw EngineError("Omit command to run the built Swift executable") }
            result = try process(binary.path, args, input: stdin, compiling: false)
        }
        lastRunPassed = result.status == expectedExit && (result.status == 0 || alreadyRanSuccessfully)
        return result
    }
    func utility(_ name: String, arguments: [String], input: String) throws -> ProcessResult {
        if name == "ln" {
            guard arguments.count == 3, arguments[0] == "-s", !arguments[1].isEmpty,
                  !arguments[1].hasPrefix("/"), !arguments[1].utf8.contains(0) else {
                throw EngineError("Use ln -s TARGET LINK with relative paths inside the workspace")
            }
            let link = try path(arguments[2]), parent = link.deletingLastPathComponent()
            let candidate = URL(fileURLWithPath:arguments[1], relativeTo:parent).standardizedFileURL
            guard candidate.path == root.path || candidate.path.hasPrefix(root.path + "/") else {
                throw EngineError("The link target is outside the workspace")
            }
            let checked = candidate.path == root.path ? root : try path(String(candidate.path.dropFirst(root.path.count + 1)))
            let from = parent.pathComponents, to = checked.pathComponents
            let shared = zip(from,to).prefix(while: { $0 == $1 }).count
            let relative = (Array(repeating:"..",count:from.count-shared) + Array(to.dropFirst(shared))).joined(separator:"/")
            // Pass a freshly constructed relative target, including when the caller used "..".
            return try process("/bin/ln",["-s",relative.isEmpty ? "." : "./" + relative,link.path],input:"",compiling:false)
        }
        let commands = ["mkdir":"/bin/mkdir","ls":"/bin/ls","cat":"/bin/cat","sort":"/usr/bin/sort",
                        "wc":"/usr/bin/wc","cmp":"/usr/bin/cmp","diff":"/usr/bin/diff","test":"/bin/test"]
        guard let cmd = commands[name] else {
            var message = "run_command only supports workspace utilities. For project tests, first compile or syntax-check the current sources with build, then use run_program."
            if let hint = ProjectCommand.versionHint(name) { message += " " + hint }
            throw EngineError(message)
        }
        return try process(cmd,arguments,input:input,compiling:false)
    }
    func record(_ event: AgentEvent) throws {
        let url = state.appendingPathComponent("events.jsonl")
        if !manager.fileExists(atPath: url.path) { try Data().write(to: url, options: .withoutOverwriting) }
        let out = try FileHandle(forWritingTo: url)
        defer { try? out.close() }
        try out.seekToEnd()
        try out.write(contentsOf: JSONEncoder().encode(event) + [10])
    }

    private func process(_ command: String, _ args: [String], input: String, compiling: Bool, projectDirectory: URL? = nil) throws -> ProcessResult {
        try stop.check()
        let id = UUID().uuidString
        let privateTemp = !compiling || projectDirectory != nil
        let processTemp = !privateTemp ? temp : temp.deletingLastPathComponent().appendingPathComponent("qwen-run-" + id)
        if privateTemp { try manager.createDirectory(at:processTemp,withIntermediateDirectories:false) }
        defer { if privateTemp { try? manager.removeItem(at:processTemp) } }
        let inputURL = processTemp.appendingPathComponent(id + ".in")
        try Data(input.utf8).write(to: inputURL)
        func logHandle(_ suffix: String) throws -> FileHandle {
            let fd = open(processTemp.appendingPathComponent(id + suffix).path,O_CREAT | O_EXCL | O_NOFOLLOW | O_RDWR,0o600)
            guard fd >= 0 else { throw EngineError("Cannot create process log") }
            return FileHandle(fileDescriptor:fd,closeOnDealloc:true)
        }
        let stdout = try logHandle(".out"), stderr = try logHandle(".err"), stdin = try FileHandle(forReadingFrom:inputURL)
        defer { try? stdout.close(); try? stderr.close(); try? stdin.close() }
        // Compiler and generated executable have different file access. The latter can
        // update fixtures, but cannot modify the build, its journal or executable.
        let compilerPolicy = """
        (allow default)
        (deny network*)
        (deny file-read-data (subpath (param "USERHOME")))
        (allow file-read-data (subpath (param "ROOT")) (subpath (param "TEMP")))
        (deny file-write*)
        (allow file-write* (subpath (param "TEMP")) (literal "/dev/null"))
        """
        let programPolicy = """
        (deny default)
        (import "system.sb")
        (deny network* file-write*)
        (allow process-exec (literal (param "EXE")))
        (allow file-read-metadata sysctl-read mach-lookup)
        (allow file-read* (subpath "/System") (subpath "/usr/lib") (subpath "/Library/Apple") (literal "/dev/null") (literal "/dev/urandom") (subpath (param "ROOT")) (subpath (param "TEMP")))
        (allow file-write* (subpath (param "ROOT")) (subpath (param "TEMP")) (literal "/dev/null"))
        (deny file-read* file-write* (subpath (param "STATE")) (subpath (param "GIT")))
        (allow file-read* file-map-executable (literal (param "EXE")))
        """
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/sandbox-exec")
        func canonical(_ url: URL) -> String {
            if let name = realpath(url.path, nil) { defer { free(name) }; return String(cString:name) }
            return url.path
        }
        p.arguments = ["-D","ROOT=" + canonical(root),"-D","TEMP=" + canonical(processTemp),"-D","STATE=" + canonical(state),
                       "-D","GIT=" + canonical(root.appendingPathComponent(".git")),
                       "-D","EXE=" + canonical(URL(fileURLWithPath:command)),"-D","USERHOME=" + canonical(manager.homeDirectoryForCurrentUser),
                       "-D","PROJECT=" + canonical(projectDirectory ?? root),
                       "-p","(version 1)\n" + (projectDirectory != nil ? ProjectCommand.policy : (compiling ? compilerPolicy : programPolicy)),command] + args
        p.currentDirectoryURL = projectDirectory ?? root
        // Foundation uses Darwin's per-user temporary directory for atomic saves.
        // TMPDIR alone does not redirect its item-replacement directories.
        p.environment = ["PATH":"/usr/bin:/bin","HOME":processTemp.path,"TMPDIR":processTemp.path,"LC_CTYPE":"UTF-8",
                         "DIRHELPER_USER_DIR_SUFFIX":processTemp.lastPathComponent,
                         "CLANG_MODULE_CACHE_PATH":temp.appendingPathComponent("modules").path]
        if projectDirectory != nil {
            p.environment?["PATH"] = ProjectCommand.searchPath.joined(separator:":")
            if let sdk = try? toolchain().sdk.path { p.environment?["SDKROOT"] = sdk }
            p.environment?["CLANG_MODULE_CACHE_PATH"] = processTemp.appendingPathComponent("modules").path
            p.environment?["GOCACHE"] = processTemp.appendingPathComponent("go-cache").path
            p.environment?["GOPROXY"] = "off"
            p.environment?["GOTOOLCHAIN"] = "local"
            p.environment?["PYTHONDONTWRITEBYTECODE"] = "1"
        }
        p.standardInput = stdin; p.standardOutput = stdout; p.standardError = stderr
        try p.run()
        let deadline = ContinuousClock.now.advanced(by: .seconds(compiling ? 120 : 20))
        var failure: String?
        func size(_ handle: FileHandle) -> Int64 {
            var statbuf = stat()
            return fstat(handle.fileDescriptor,&statbuf) == 0 ? statbuf.st_size : 0
        }
        let limit = 4_194_304
        while p.isRunning {
            if stop.isCancelled || ContinuousClock.now >= deadline || size(stdout)+size(stderr) > limit {
                let pid = p.processIdentifier
                if getpgid(pid) == pid { kill(-pid, SIGKILL) } else { kill(pid, SIGKILL) }
                failure = stop.isCancelled ? "Cancelled" : "Process exceeded its time or output limit"
                break
            }
            Thread.sleep(forTimeInterval: 0.04)
        }
        p.waitUntilExit()
        if size(stdout)+size(stderr) > limit { failure = "Process exceeded its output limit" }
        func capture(_ handle: FileHandle, log: String) throws -> String {
            try handle.seek(toOffset:0)
            let data = try handle.read(upToCount:limit) ?? Data()
            try data.write(to:state.appendingPathComponent(log),options:.withoutOverwriting)
            return String(decoding:data.count > 12000 ? Data(data.prefix(6000)) + Data("\n…\n".utf8) + Data(data.suffix(6000)) : data,as:UTF8.self)
        }
        let outName = id + ".stdout.log", errName = id + ".stderr.log"
        let out = try capture(stdout,log:outName), err = try capture(stderr,log:errName)
        try stop.check()
        let output = [failure,out.isEmpty ? nil : out,err.isEmpty ? nil : "stderr:\n" + err].compactMap { $0 }.joined(separator:"\n")
        return ProcessResult(status:failure == nil ? p.terminationStatus : -1,output:output,logs:["stdout":outName,"stderr":errName])
    }
}

