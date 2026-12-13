// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "NewCodingAgent",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "QwenEngine", targets: ["QwenEngine"]),
        .executable(name: "qwen-agent", targets: ["AgentCLI"]),
        .executable(name: "LocalCodingAgent", targets: ["AgentDesktop"]),
        .executable(name: "qwen-resident", targets: ["ResidentBenchmark"]),
    ],
    dependencies: [
        .package(url: "https://github.com/jpsim/Yams.git", exact: "6.3.0"),
        .package(url: "https://github.com/dduan/TOMLDecoder.git", exact: "0.4.5"),
        .package(url: "https://github.com/modelcontextprotocol/swift-sdk.git", exact: "1.0.0-rc.1"),
        .package(url: "https://github.com/ajevans99/swift-json-schema.git", exact: "0.14.0"),
        .package(url: "https://github.com/apple/swift-log.git", from: "1.5.0"),
        .package(url: "https://github.com/scinfu/SwiftSoup.git", exact: "2.15.0"),
    ],
    targets: [
        .target(name: "AgentConnectors", dependencies: [
            .product(name: "MCP", package: "swift-sdk"),
            .product(name: "Logging", package: "swift-log"),
            .product(name: "JSONSchema", package: "swift-json-schema"),
        ]),
        .target(name: "CWebTransport", linkerSettings: [.linkedLibrary("curl")]),
        .target(name: "QwenEngine", dependencies: ["Yams", "TOMLDecoder", "AgentConnectors", "CWebTransport", "SwiftSoup"],
                resources: [.copy("Shaders"), .copy("model-manifest.json")]),
        .executableTarget(name: "AgentCLI", dependencies: ["QwenEngine", "AgentConnectors"]),
        .executableTarget(name: "AgentDesktop", dependencies: ["QwenEngine", "AgentConnectors"]),
        .executableTarget(name: "ResidentBenchmark", dependencies: ["QwenEngine"], path: "Scripts/Resident"),
        .testTarget(name: "AgentConnectorsTests", dependencies: ["AgentConnectors", .product(name: "MCP", package: "swift-sdk")]),
        .testTarget(name: "AgentCLITests", dependencies: ["AgentCLI", "QwenEngine"]),
        .testTarget(name: "AgentDesktopTests", dependencies: ["AgentDesktop", "QwenEngine", "AgentConnectors"]),
        .testTarget(name: "QwenEngineTests", dependencies: ["QwenEngine", "CWebTransport", "AgentConnectors", .product(name: "MCP", package: "swift-sdk")]),
    ]
)

