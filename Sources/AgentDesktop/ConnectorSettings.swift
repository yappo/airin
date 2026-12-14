import AgentConnectors
import AppKit
import QwenEngine
import SwiftUI

struct ConnectorMenu: View {
    let session: Session

    var body: some View {
        let current = session.chat?.connector
        Menu {
            Button { session.selectConnector(nil) } label: {
                Label("No Connector", systemImage: current == nil ? "checkmark" : "lock")
            }
            if !session.connectors.isEmpty {
                Divider()
                ForEach(session.connectors) { profile in
                    Button { session.selectConnector(profile) } label: {
                        Label(profile.label, systemImage: current == profile ? "checkmark" : "link")
                    }
                }
            }
            Divider()
            Button("Manage Connectors…", systemImage: "slider.horizontal.3") {
                session.refreshConnectors()
                session.showConnectors = true
            }
        } label: {
            Label(current?.label ?? "No Connector", systemImage: current == nil ? "lock" : "link")
                .lineLimit(1).truncationMode(.middle)
        }
        .menuStyle(.borderlessButton).controlSize(.regular).disabled(session.busy)
        .frame(maxWidth: 230, alignment: .leading)
        .help(current.map { "\($0.label) \($0.endpoint.display)" } ?? "Choose a connection or add an MCP connector")
        .accessibilityLabel("Chat connector: " + (current?.label ?? "No Connector"))
    }
}

struct ConnectorSettings: View {
    let session: Session
    @Environment(\.dismiss) private var dismiss
    @State private var editing = false
    @State private var previous: ConnectorProfile?
    @State private var removal: ConnectorProfile?
    @State private var error: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            if editing {
                ConnectorEditor(session: session, previous: previous, cancel: { editing = false }, finish: { dismiss() })
            } else {
                HStack {
                    Text("Connectors").font(.title2.bold())
                    Spacer()
                    Button("Add…", systemImage: "plus") { edit(nil) }.buttonStyle(.borderedProminent)
                }
                Text("Choose a connector for this chat. Review the destination and arguments before each read.")
                    .foregroundStyle(.secondary)
                if session.connectors.isEmpty {
                    ContentUnavailableView {
                        Label("No connectors", systemImage: "link")
                    } description: {
                        Text("Add a trusted MCP server and select the tools you want to use for reading.")
                    }
                } else {
                    List(session.connectors) { item in
                        HStack(spacing: 10) {
                            Image(systemName: item.endpoint.kind == .http ? "network" : "terminal")
                                .font(.title2).foregroundStyle(.tint).frame(width: 38)
                            VStack(alignment: .leading, spacing: 5) {
                                Text(verbatim: item.label).font(.headline)
                                Text(verbatim: item.endpoint.display).font(.callout).foregroundStyle(.secondary)
                                    .lineLimit(1).truncationMode(.middle).help(item.endpoint.display)
                                Text("Read tools: \(item.grants.count)").font(.caption)
                                    .help(item.grants.keys.sorted().joined(separator: "\n"))
                            }
                            Spacer()
                            Button(session.chat?.connector == item ? "In Use" : "Select") {
                                session.selectConnector(item)
                                dismiss()
                            }.disabled(session.chat?.connector == item)
                            Menu {
                                Button("Review Settings…") { edit(item) }
                                Button("Remove…", role: .destructive) { removal = item }
                            } label: {
                                Label("Connection Settings", systemImage: "ellipsis.circle")
                            }.labelStyle(.iconOnly).menuStyle(.borderlessButton).fixedSize()
                        }.padding(.vertical, 6)
                    }.listStyle(.inset(alternatesRowBackgrounds: true)).buttonStyle(.bordered)
                }
                if let error { Text(error).foregroundStyle(.red) }
                HStack {
                    Button("Disconnect") {
                        session.selectConnector(nil)
                        dismiss()
                    }.disabled(session.chat?.connector == nil)
                    Spacer()
                    Button("Close") { dismiss() }.keyboardShortcut(.cancelAction)
                }
            }
        }
        .padding(22).frame(width: 590, height: 532)
        .alert("Remove this connector?", isPresented: Binding(get: { removal != nil },
                  set: { if !$0 { removal = nil } }), presenting: removal) { profile in
            Button("Delete", role: .destructive) {
                do { try session.connectorStore.remove(profile); session.refreshConnectors() }
                catch { self.error = error.localizedDescription }
            }
            Button("Cancel", role: .cancel) {}
        } message: { profile in
            Text("This disconnects \(profile.label) from chat. Previous answers and permissions on the service remain intact.")
        }
    }

    private func edit(_ item: ConnectorProfile?) {
        error = nil
        previous = item
        editing = true
    }
}

struct ConnectorEditor: View {
    let session: Session
    let previous: ConnectorProfile?
    let cancel: () -> Void
    let finish: () -> Void
    @State private var name = ""
    @State private var account = ""
    @State private var kind = ConnectorEndpoint.Kind.http
    @State private var address = ""
    @State private var arguments = ""
    @State private var bearer = false
    @State private var token = ""
    @State private var listing: [ConnectorOperation]?
    @State private var selection = Set<String>()
    @State private var query = ""
    @State private var error: String?
    @State private var task: Task<Void, Never>?
    @State private var confirmLaunch = false

    private var endpoint: ConnectorEndpoint {
        ConnectorEndpoint(kind: kind, address: address,
                          arguments: kind == .stdio && !arguments.isEmpty ? arguments.components(separatedBy: "\n") : [],
                          bearer: kind == .http && bearer)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(listing == nil ? "MCP Server Settings" : "Select Read Tools").font(.title2.bold())
            if let listing { operations(listing) } else { form.disabled(task != nil) }
            if let error { Text(error).foregroundStyle(.red).textSelection(.enabled).fixedSize(horizontal: false, vertical: true) }
            HStack {
                if task != nil {
                    ProgressView().controlSize(.small)
                    Text("Loading tools…").foregroundStyle(.secondary)
                    Spacer()
                    Button("Stop") { task?.cancel() }.keyboardShortcut(.cancelAction)
                } else {
                    Button("Cancel", action: cancel).keyboardShortcut(.cancelAction)
                    Spacer()
                    if listing == nil {
                        Button(kind == .stdio ? "Review Launch…" : "Connect and List Tools") {
                            if kind == .stdio { confirmLaunch = true } else { inspect() }
                        }.buttonStyle(.borderedProminent).disabled(name.isEmpty || address.isEmpty || (endpoint.bearer && token.isEmpty))
                    } else {
                        Button("Back") { listing = nil; selection = []; query = ""; error = nil }
                        Button("Save and Use in Chat", action: save).buttonStyle(.borderedProminent).disabled(selection.isEmpty)
                    }
                }
            }
        }
        .onAppear {
            guard let previous else { return }
            name = previous.name
            account = previous.account
            kind = previous.endpoint.kind
            address = previous.endpoint.address
            arguments = previous.endpoint.arguments.joined(separator: "\n")
            bearer = previous.endpoint.bearer
        }
        .onDisappear { task?.cancel() }
        .interactiveDismissDisabled(task != nil)
        .alert("Start this program?", isPresented: $confirmLaunch) {
            Button("Cancel", role: .cancel) {}
            Button("Start and List Tools") { inspect() }
        } message: {
            Text("This program runs with your permissions. It can read and write files and use the network. Start it only if you trust it.\n\n" + AgentInteraction.display(endpoint.display))
        }
    }

    private var form: some View {
        Form {
            Section {
                TextField("Name", text: $name, prompt: Text("Calendar"))
                TextField("Account label", text: $account, prompt: Text("Work (optional)"))
            }
            Section {
                Picker("Connection", selection: Binding(get: { kind }, set: {
                    if kind != $0 { kind = $0; address = ""; arguments = ""; bearer = false; token = "" }
                })) {
                    Text("HTTP").tag(ConnectorEndpoint.Kind.http)
                    Text("Standard I/O").tag(ConnectorEndpoint.Kind.stdio)
                }.pickerStyle(.segmented)
                if kind == .http {
                    TextField("URL", text: $address, prompt: Text("https://example.org/mcp"))
                        .onChange(of: address) { token = "" }
                    Toggle("Use bearer token", isOn: $bearer)
                        .onChange(of: bearer) { token = "" }
                    if bearer { SecureField("Token", text: $token, prompt: Text("Kept in memory only")) }
                } else {
                    TextField("Executable", text: $address, prompt: Text("Absolute path"))
                    TextField("Arguments", text: $arguments, prompt: Text("One per line, without quotes"), axis: .vertical).lineLimit(2...5)
                }
            } footer: {
                Text(kind == .http
                     ? "Use HTTPS or a local loopback address. Keep secrets out of URLs. Airin does not save the token."
                     : "Airin starts the program to list its tools and saves the path and arguments. Keep secrets out of both.")
            }
        }.formStyle(.grouped).scrollContentBackground(.hidden)
    }

    private func operations(_ tools: [ConnectorOperation]) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(verbatim: endpoint.display).font(.callout.monospaced()).lineLimit(2)
                .truncationMode(.middle).help(endpoint.display)
            Text("The server supplies these descriptions. Select only tools you have verified are read-only.")
                .foregroundStyle(.secondary)
            TextField("Filter by name or description", text: $query).textFieldStyle(.roundedBorder)
            List(tools.filter { query.isEmpty || $0.name.localizedCaseInsensitiveContains(query)
                    || $0.summary.localizedCaseInsensitiveContains(query) }) { item in
                HStack(alignment: .top) {
                    Toggle(item.name, isOn: Binding(get: { selection.contains(item.name) }, set: { value in
                        if value { selection.insert(item.name) } else { selection.remove(item.name) }
                    })).labelsHidden().disabled(item.unavailableReason != nil)
                    VStack(alignment: .leading, spacing: 4) {
                        Text(verbatim: item.name).font(.headline.monospaced()).textSelection(.enabled)
                        Text(verbatim: AgentInteraction.display(String(item.summary.prefix(500)))).font(.callout)
                        if let message = item.unavailableReason {
                            Text(message).foregroundStyle(.secondary).font(.caption)
                        } else if item.readOnlyHint != true {
                            Text("No read-only declaration").foregroundStyle(.orange).font(.caption)
                        }
                        DisclosureGroup("Argument schema") {
                            Text(verbatim: AgentInteraction.display(item.schema)).font(.caption.monospaced()).textSelection(.enabled)
                        }
                    }
                }.padding(.vertical, 5)
            }.listStyle(.inset(alternatesRowBackgrounds: true))
            Text("\(selection.count) of \(tools.count) selected").foregroundStyle(.secondary)
        }
    }

    private func inspect() {
        do { try ConnectorProfile.validateLabel(name: name, account: account) }
        catch { self.error = error.localizedDescription; return }
        let target = endpoint, secret = endpoint.bearer ? token : nil
        error = nil
        task = Task {
            defer { task = nil }
            do {
                let tools = try await ConnectorSession.inspect(target, token: secret)
                try Task.checkCancellation()
                guard !tools.isEmpty else { throw ConnectorError("No tools available.") }
                listing = tools
            } catch is CancellationError { self.error = "Connection stopped." }
            catch { self.error = error.localizedDescription }
        }
    }

    private func save() {
        guard let listing else { return }
        do {
            let profile = try ConnectorProfile(name: name, account: account, endpoint: endpoint, reviewed: listing, reads: selection)
            try session.connectorStore.save(profile, replacing: previous)
            session.refreshConnectors()
            session.selectConnector(profile, token: token)
            finish()
        } catch { self.error = error.localizedDescription }
    }
}
