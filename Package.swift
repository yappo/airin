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
    dependencies: [
        .package(url: "https://github.com/jpsim/Yams.git", exact: "6.3.0"),
        .package(url: "https://github.com/dduan/TOMLDecoder.git", exact: "0.4.5"),
    ],
    targets: [
        .target(name: "QwenEngine", dependencies: ["Yams", "TOMLDecoder"],
                resources: [.copy("Shaders"), .copy("model-manifest.json")]),
        .executableTarget(name: "AgentCLI", dependencies: ["QwenEngine"]),
        .executableTarget(name: "AgentDesktop", dependencies: ["QwenEngine"]),
        .testTarget(name: "AgentCLITests", dependencies: ["AgentCLI", "QwenEngine"]),
        .testTarget(name: "AgentDesktopTests", dependencies: ["AgentDesktop", "QwenEngine"]),
        .testTarget(name: "QwenEngineTests", dependencies: ["QwenEngine"]),
    ]
)

