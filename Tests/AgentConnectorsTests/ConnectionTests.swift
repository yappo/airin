import Foundation
import Testing
@testable import AgentConnectors

private let fixture = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
    .appendingPathComponent("Fixtures/mcp_calendar.py").path

private struct Server {
    let process = Process()
    private let exited = DispatchSemaphore(value: 0)
    let record = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let base: String

    init() throws {
        let pipe = Pipe()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        process.arguments = ["-B", fixture, "--http", "--record", record.path]
        process.standardOutput = pipe
        // Register before launch. Waiting on the calling thread's run loop
        // after the short-lived child has exited can miss its notification.
        process.terminationHandler = { [exited] _ in exited.signal() }
        try process.run()
        let data = pipe.fileHandleForReading.availableData
        guard let port = Int(String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)) else {
            if process.isRunning { process.terminate() }
            throw ConnectorError("テストサーバーを開始できません。")
        }
        base = "http://127.0.0.1:\(port)/"
    }

    func stop() {
        if process.isRunning { process.terminate() }
        if exited.wait(timeout: .now() + .seconds(5)) == .timedOut {
            if process.isRunning { process.interrupt() }
            Issue.record("Local HTTP fixture did not report termination within five seconds")
        }
        try? FileManager.default.removeItem(at: record)
    }

    var trace: String { (try? String(contentsOf: record, encoding: .utf8)) ?? "" }
}

private func exercise(_ endpoint: ConnectorEndpoint, token: String? = nil) async throws -> ConnectorEvidence {
    let listing = try await ConnectorSession.inspect(endpoint, token: token)
    let read = try #require(listing.first { $0.name == "list_events" })
    #expect(read.unavailableReason == nil)
    let write = try #require(listing.first { $0.name == "add_event" })
    #expect(write.unavailableReason != nil)
    #expect(throws: ConnectorError.schema) { try write.prepare("{}") }
    let profile = try ConnectorProfile(name: "カレンダー", account: "テスト", endpoint: endpoint, grants: [read.name: read.fingerprint])
    let session = try ConnectorSession(endpoint: endpoint, token: token)
    do {
        let tools = try await session.available(for: profile)
        #expect(tools.map(\.name) == ["list_events"])
        let input = try read.prepare(#"{"date":"2031-04-21","limit":5,"includeCancelled":false}"#)
        let evidence = try await session.read(input, for: profile) { true }
        await session.close()
        return evidence
    } catch {
        await session.close()
        throw error
    }
}

@Test func stdioAndLegacyConnections() async throws {
    for mode in ["stdio", "legacy", "pages"] {
        let endpoint = ConnectorEndpoint(kind: .stdio, address: "/usr/bin/python3",
                                         arguments: ["-B", fixture, "--mode", mode])
        let result = try await exercise(endpoint)
        #expect(result.text.contains("図書館"))
        #expect(!result.partial)
    }
}

@Test func loopbackJSONStreamingAuthAndPagination() async throws {
    let server = try Server()
    defer { server.stop() }
    for mode in ["normal", "auth", "sse", "legacy", "pages", "empty", "partial"] {
        let auth = mode == "auth"
        let endpoint = ConnectorEndpoint(kind: .http, address: server.base + mode, bearer: auth)
        let result = try await exercise(endpoint, token: auth ? "fixture-token" : nil)
        #expect(result.text.contains("09:25") == (mode != "empty"))
        #expect(result.partial == (mode == "partial"))
    }
    #expect(server.trace.components(separatedBy: "tools/call").count == 8)
    #expect(server.trace.contains("2031-04-21"))
}

@Test func failedDiscoveryAndChangedDefinitionsCannotCall() async throws {
    let server = try Server()
    defer { server.stop() }
    for mode in ["cycle", "changed", "auth", "redirect", "forward"] {
        let endpoint = ConnectorEndpoint(kind: .http, address: server.base + mode)
        await #expect(throws: ConnectorError.self, "unexpected success for \(mode)") { try await exercise(endpoint) }
    }
    #expect(!server.trace.contains("tools/call"))
    #expect(!server.trace.contains("bad-redirect"))
    let endpoint = ConnectorEndpoint(kind: .http, address: server.base + "error")
    do {
        _ = try await exercise(endpoint)
        Issue.record("Unexpected tool success")
    } catch {
        #expect(!error.localizedDescription.contains("FORBIDDEN-DIAGNOSTIC"))
        #expect(error.localizedDescription.contains("Could not read"))
    }
}

@Test func serverAtHostRootWithoutAnExplicitPath() async throws {
    let server = try Server()
    defer { server.stop() }
    let endpoint = ConnectorEndpoint(kind: .http, address: String(server.base.dropLast()))
    let evidence = try await exercise(endpoint)
    #expect(evidence.text.contains("09:25"))
}

@Test func expiredTokensLargeResponsesAndReflectedSecretsNeverBecomeEvidence() async throws {
    let server = try Server()
    defer { server.stop() }
    for mode in ["expired", "echo", "large"] {
        let endpoint = ConnectorEndpoint(kind: .http, address: server.base + mode, bearer: true)
        do {
            _ = try await exercise(endpoint, token: "fixture-token")
            Issue.record("An unsafe response was accepted")
        } catch let error as ConnectorError {
            #expect(!error.message.contains("fixture-token"))
            if mode == "expired" { #expect(error == .auth) }
            if mode == "echo" { #expect(error == .result) }
        }
    }
    #expect(server.trace.components(separatedBy: "expired-call").count == 2)
}

@Test func revokingBeforeDispatchPreventsCalls() async throws {
    let server = try Server()
    defer { server.stop() }
    let endpoint = ConnectorEndpoint(kind: .http, address: server.base + "normal")
    let tools = try await ConnectorSession.inspect(endpoint)
    let profile = try ConnectorProfile(name: "予定", account: "テスト", endpoint: endpoint,
                                       reviewed: tools, reads: ["list_events"])
    let session = try ConnectorSession(endpoint: endpoint)
    let operation = try #require(try await session.available(for: profile).first)
    let input = try operation.prepare(#"{"date":"2031-04-21"}"#)
    await #expect(throws: ConnectorError.changed) {
        try await session.read(input, for: profile) { false }
    }
    await session.close()
    #expect(!server.trace.contains("tools/call"))
}

@Test func identicalURLUsesOnlyTheCurrentCredentialAndNoCookies() async throws {
    let server = try Server()
    defer { server.stop() }
    let endpoint = ConnectorEndpoint(kind: .http, address: server.base + "accounts", bearer: true)
    let work = try await exercise(endpoint, token: "work-token")
    #expect(work.text.contains("図書館"))
    let home = try await exercise(endpoint, token: "home-token")
    #expect(!home.text.contains("図書館"))
    await #expect(throws: ConnectorError.auth) { try await exercise(endpoint, token: "unrecognized-token") }
    #expect(server.trace.components(separatedBy: "tools/call").count - 1 == 2)
}

@Test func stopWhileServerIsSilent() async throws {
    let server = try Server()
    defer { server.stop() }
    let endpoints = [
        ConnectorEndpoint(kind: .stdio, address: "/usr/bin/python3", arguments: ["-B", fixture, "--mode", "stall"]),
        ConnectorEndpoint(kind: .http, address: server.base + "stall"),
    ]
    for endpoint in endpoints {
        let start = ContinuousClock.now
        await #expect(throws: CancellationError.self) {
            try await ConnectorSession.inspect(endpoint) { start.duration(to: .now) >= .milliseconds(300) }
        }
        #expect(start.duration(to: .now) < .seconds(4))
    }
}
