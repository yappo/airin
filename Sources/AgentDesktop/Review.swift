import AppKit
import SwiftUI

struct ReviewSelection: Identifiable {
    let directory: URL
    let activity: Activity
    var sessionID: UUID? = nil
    var id: UUID { activity.id }

    enum Page: String, Hashable {
        case patch = "Diff"
        case result = "Result"
        case stdout = "Standard output"
        case stderr = "Standard error"
    }

    var pages: [Page] {
        if activity.patch != nil { return [.patch] }
        var pages = [Page.result]
        if activity.result?.logs?["stdout"] != nil { pages.append(.stdout) }
        if activity.result?.logs?["stderr"] != nil { pages.append(.stderr) }
        return pages
    }

    func name(for page: Page) -> String? {
        switch page {
        case .patch: activity.patch
        case .result: nil
        case .stdout: activity.result?.logs?["stdout"]
        case .stderr: activity.result?.logs?["stderr"]
        }
    }
}

struct ReviewPanel: View {
    let directory: URL
    let project: ProjectRecord
    @Binding var selection: ReviewSelection?
    @State private var error: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text("Changes & Runs").font(.headline).padding(16)
            Divider()
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    let files = project.files
                    Text("Changed Files  \(files.count)").font(.callout.bold()).foregroundStyle(.secondary)
                    if files.isEmpty {
                        Text("Changes appear after Airin writes a file.").foregroundStyle(.secondary)
                    }
                    ForEach(files) { file in
                        VStack(alignment: .leading, spacing: 5) {
                            entry(file.latest, title: file.id, icon: "doc.text")
                            if !file.earlier.isEmpty {
                                DisclosureGroup("Earlier Changes  \(file.earlier.count)") {
                                    ForEach(file.earlier) { edit in
                                        entry(edit, title: file.id, icon: "clock")
                                            .padding(.top, 6)
                                    }
                                }.font(.callout).padding(.leading, 20)
                            }
                        }
                    }
                    Divider().padding(.vertical, 4)
                    Text("Builds & Runs  \(project.checks.count)").font(.callout.bold()).foregroundStyle(.secondary)
                    if project.checks.isEmpty {
                        Text("No runs yet.").foregroundStyle(.secondary)
                    }
                    ForEach(project.checks.reversed()) { item in
                        entry(item, title: item.title + "  " + item.detail, icon: nil)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading).padding(16)
            }
            Divider()
            VStack(alignment: .leading, spacing: 10) {
                if let product = project.checks.last(where: { $0.product != nil })?.product {
                    Button(product == "program" ? "Show Executable" : "Show Build Folder", systemImage: "shippingbox") {
                        do {
                            let url = try SessionFiles(directory: directory, sessionID: project.sessionID).url(product, folder: product != "program")
                            NSWorkspace.shared.activateFileViewerSelecting([url])
                        } catch { self.error = error.localizedDescription }
                    }
                }
                Button("Open Run Log", systemImage: "folder") {
                    let state = SessionFiles(directory: directory, sessionID: project.sessionID).state
                    if !SessionFiles(directory: directory, sessionID: project.sessionID).validDirectory ||
                        !NSWorkspace.shared.open(state) { error = "Could not open the run log." }
                }.disabled(!project.canResume)
                if let error { Text(error).foregroundStyle(.red) }
            }.padding(16).buttonStyle(.link)
        }
    }

    private func entry(_ item: Activity, title: String, icon: String?) -> some View {
        Button {
            selection = ReviewSelection(directory: directory, activity: item, sessionID: project.sessionID)
        } label: {
            HStack(spacing: 9) {
                if let icon { Image(systemName: icon).foregroundStyle(Color.accentColor) }
                else { OutcomeIcon(activity: item) }
                VStack(alignment: .leading, spacing: 2) {
                    Text(verbatim: title).lineLimit(1).truncationMode(.middle)
                    HStack(spacing: 5) {
                        Text(icon == nil ? item.outcome : item.title)
                        if let time = item.result?.timestamp {
                            Text(Date(timeIntervalSince1970: time), format: .dateTime.hour().minute().second())
                        }
                    }.font(.caption).foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
                Image(systemName: "chevron.right").font(.caption2).foregroundStyle(.secondary)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain).disabled(item.result == nil).help(title)
    }
}

struct ReviewView: View {
    let selection: ReviewSelection
    @Environment(\.dismiss) private var dismiss
    @State private var page: ReviewSelection.Page
    @State private var content = ""
    @State private var truncated = false
    @State private var error: String?
    @State private var wrap = true
    @State private var sourceError: String?
    @Environment(\.colorScheme) private var scheme

    init(selection: ReviewSelection) {
        self.selection = selection
        _page = State(initialValue: selection.pages[0])
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text(selection.activity.path ?? selection.activity.title)
                    .font(.headline).lineLimit(1).truncationMode(.middle)
                Spacer()
                if let backup = selection.activity.result?.backup, page == .patch, selection.activity.operation == "delete_file" {
                    Button("Show Backup") {
                        do {
                            let file = try SessionFiles(directory: selection.directory, sessionID: selection.sessionID).url(backup)
                            NSWorkspace.shared.activateFileViewerSelecting([file])
                            sourceError = nil
                        } catch { sourceError = error.localizedDescription }
                    }.help("Reveal the original file in Finder")
                } else if let path = selection.activity.path, page == .patch {
                    Button("Show Source") {
                        do {
                            let file = try SessionFiles(directory: selection.directory, sessionID: selection.sessionID).source(path)
                            NSWorkspace.shared.activateFileViewerSelecting([file])
                            sourceError = nil
                        } catch { sourceError = error.localizedDescription }
                    }.help("Reveal the project file in Finder")
                }
                if let name = selection.name(for: page), error == nil {
                    Button(page == .patch ? "Show Diff" : "Show in Finder") {
                        do {
                            let url = try SessionFiles(directory: selection.directory, sessionID: selection.sessionID).url(name)
                            NSWorkspace.shared.activateFileViewerSelecting([url])
                        } catch { self.error = error.localizedDescription }
                    }.help("Reveal the run log in Finder")
                }
                Toggle("Wrap Lines", systemImage: "text.append", isOn: $wrap)
                    .toggleStyle(.button).labelStyle(.iconOnly).help("Wrap long lines")
                CopyButton(text: content).disabled(content.isEmpty)
                Button("Close") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            if let sourceError { Text(sourceError).foregroundStyle(.red) }
            if selection.pages.count > 1 {
                Picker("Contents", selection: $page) {
                    ForEach(selection.pages, id: \.self) { page in Text(page.rawValue).tag(page) }
                }.labelsHidden().pickerStyle(.segmented)
            } else { Text(page.rawValue).foregroundStyle(.secondary) }
            Divider()
            ScrollView(wrap ? .vertical : [.horizontal, .vertical]) {
                if let error { Text(error).foregroundStyle(.red).textSelection(.enabled) }
                else if content.isEmpty { Text("(No output)").foregroundStyle(.secondary) }
                else {
                    Group {
                        if page == .patch { Text(patch(content)) }
                        else { Text(verbatim: content) }
                    }
                    .font(.system(.body, design: .monospaced)).lineSpacing(3).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .defaultScrollAnchor(.topLeading)
            .id(page).frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            if truncated { Text("Showing the first 64 KiB. Open the file in Finder to see the rest.").foregroundStyle(.secondary) }
        }.padding(20).frame(minWidth: 620, idealWidth: 800, minHeight: 420, idealHeight: 540)
            .task(id: page) { await load() }
    }

    private func load() async {
        content = ""
        error = nil
        truncated = false
        if let name = selection.name(for: page) {
            let files = SessionFiles(directory: selection.directory, sessionID: selection.sessionID)
            do {
                let data = try await Task.detached { try files.read(name, limit: 65536) }.value
                guard !Task.isCancelled else { return }
                content = data.text
                truncated = data.truncated
            } catch { if !Task.isCancelled { self.error = error.localizedDescription } }
        } else {
            content = [selection.activity.start?.message, selection.activity.result?.message, selection.activity.result?.comparison]
                .compactMap { $0 }.joined(separator: "\n\n")
        }
    }

    private func patch(_ text: String) -> AttributedString {
        var output = AttributedString()
        for (index, line) in text.components(separatedBy: "\n").enumerated() {
            var part = AttributedString((index == 0 ? "" : "\n") + line)
            if index < 2 || line.hasPrefix("@@") { part.foregroundColor = .secondary }
            else if line.hasPrefix("+") {
                part.foregroundColor = scheme == .dark ? .mint : Color(red: 0.03, green: 0.42, blue: 0.20)
            } else if line.hasPrefix("-") {
                part.foregroundColor = scheme == .dark ? .pink : Color(red: 0.73, green: 0.13, blue: 0.17)
            }
            output += part
        }
        return output
    }
}
