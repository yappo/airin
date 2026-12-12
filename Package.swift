// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "NewCodingAgent",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "QwenEngine", targets: ["QwenEngine"]),
        .executable(name: "qwen-agent", targets: ["AgentCLI"]),
        .executable(name: "LocalCodingAgent", targets: ["AgentDesktop"]),
    ],
    targets: [
        .target(name: "QwenEngine", resources: [.copy("Shaders"), .copy("model-manifest.json")]),
        .executableTarget(name: "AgentCLI", dependencies: ["QwenEngine"]),
        .executableTarget(name: "AgentDesktop", dependencies: ["QwenEngine"]),
        .testTarget(name: "AgentCLITests", dependencies: ["AgentCLI", "QwenEngine"]),
        .testTarget(name: "AgentDesktopTests", dependencies: ["AgentDesktop", "QwenEngine"]),
        .testTarget(name: "QwenEngineTests", dependencies: ["QwenEngine"]),
    ]
)

