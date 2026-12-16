import Foundation

/// The script itself is a file in the selected skill, never a shell command.
struct SkillScript {
    let interpreter: String
    let path: String
    let files: [String]

    init(_ args: [String: String]) throws {
        guard let path = args["path"], path.hasPrefix("scripts/"),
              let interpreter = ["py":"python3", "sh":"sh", "bash":"bash", "zsh":"zsh", "pl":"perl",
                                 "rb":"ruby", "js":"node", "mjs":"node", "swift":"swift"][(path as NSString).pathExtension]
        else { throw EngineError("Choose a supported script under scripts/.") }
        guard let extras = try? JSONDecoder().decode([String].self, from: Data((args["files"] ?? "[]").utf8)),
              extras.count <= 64 else { throw EngineError("files must be a JSON array of up to 64 relative paths") }
        self.path = path
        self.interpreter = interpreter
        files = [path] + extras
        guard Set(files).count == files.count else { throw EngineError("Duplicate skill file") }
        for name in files { try WorkspacePaths.validate(name) }
    }
}

extension AgentTools {
    private static let skillKey = [("skill","Skill id from the list.")]
    static let skillDefinitions = [
        Definition(name: "load_skill", description: "Load a relevant skill's full instructions before acting. Send this call alone.", parameters: skillKey),
        Definition(name: "read_skill_resource", description: "Read a selected skill's UTF-8 reference or script by relative path.",
                   parameters: skillKey + [("path","e.g. references/cases.md"), ("start_line","First line from 1."), ("end_line","Last line.")],
                   optional: ["start_line","end_line"]),
        Definition(name: "copy_skill_asset", description: "Create a new workspace file from assets/ or the last successful script's outputs/.",
                   parameters: skillKey + [("path","Relative asset or output path."), ("destination","New workspace path.")]),
        Definition(name: "run_skill_script", description: "Run a selected skill script on an offline workspace copy. Retrieve generated files from outputs/ separately. Does not count as build or test.",
                   parameters: skillKey + [("path","scripts/ file (.py .sh .bash .zsh .pl .rb .js .mjs .swift)."),
                      ("arguments","JSON array of strings."), ("stdin","Standard input."), ("files","JSON array of extra relative skill files needed.")],
                   optional: ["arguments","stdin","files"])
    ]

    static func executeSkill(_ call: ToolCall, key: String, argv: [String], in workspace: CodingWorkspace,
                             guidance: GuidanceSession, modelOnly: (String) -> Void) throws -> AgentEvent {
        let args = call.arguments
        if call.name == "load_skill" { return try guidance.load(key, modelOnly: modelOnly) }
        let selected = try guidance.selected(key)
        let id = selected.entry.info.id
        let path = args["path"]!
        var details = ["skill": id, "path": path, "run": guidance.runID]
        switch call.name {
        case "read_skill_resource":
            let data = try selected.files.text(path)
            let range = try lines(data, args: args)
            details["revision"] = guidanceDigest(Data(data.utf8))
            modelOnly(range)
            return AgentEvent(operation: call.name, message: "\(id) / \(path) (\(range.utf8.count) bytes)",
                              success: true, arguments: details)
        case "copy_skill_asset":
            let name = args["destination"]!
            let data = try workspace.skillAsset(path, from: selected)
            let hash = guidanceDigest(data)
            details["revision"] = hash
            details["destination"] = name
            let type = !data.contains(0) && String(data: data, encoding: .utf8) != nil ? "UTF-8" : "Binary"
            let receipt = "\(id) / \(path) → \(name)\n\(type) (\(data.count) bytes)\nSHA-256 \(hash)"
            guard try !workspace.sources.exists(name) else { throw EngineError("Destination already exists") }
            try workspace.authorize(workspace.protectedPath(name) ? .protectedChange : .create,
                                    tool: call.name, title: workspace.access.text("Copy this asset to a new file?", "この素材を新しいファイルにコピーしますか？"), details: receipt)
            guard try workspace.skillAsset(path, from: selected) == data else { throw EngineError("Asset changed during approval") }
            let patch = try workspace.recordPatch(receipt + "\n")
            try workspace.willExecute()
            try workspace.sources.write(name, data: data, mode: 0o644)
            workspace.markChange(name, old: nil)
            return AgentEvent(operation: call.name, message: "Wrote \(name)\n" + receipt, success: true,
                              artifact: patch, arguments: details, permission: workspace.permission)
        case "run_skill_script":
            let script = try SkillScript(args)
            let (result, digest) = try workspace.runSkill(script, from: selected, arguments: argv, input: args["stdin"] ?? "")
            details["revision"] = digest
            let status = "\(id) / \(path) exit \(result.status)"
            modelOnly(status + "\n" + result.output)
            return AgentEvent(operation: call.name, message: status, success: result.status == 0,
                              arguments: details, permission: workspace.permission)
        default: throw EngineError("Unknown skill tool")
        }
    }
}

extension CodingWorkspace {
    func skillAsset(_ path: String, from selected: GuidanceSession.Active) throws -> Data {
        try WorkspacePaths.validate(path)
        if path.hasPrefix("outputs/"), let output = skillOutputs[selected.entry.info.id] {
            return try output.read(String(path.dropFirst("outputs/".count)), limit: 16 << 20)
        }
        guard path.hasPrefix("assets/") else { throw EngineError("No generated output available") }
        return try selected.files.read(path, limit: 16 << 20)
    }
}
