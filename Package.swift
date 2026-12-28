// swift-tools-version: 6.2
import Foundation
import PackageDescription

let env = ProcessInfo.processInfo.environment
let enableAll = env["HEYLOOK_ENABLE_ALL_PACKAGES"] == "1"
let enableNativeMLX: Bool = {
    if env["HEYLOOK_DISABLE_NATIVE_MLX"] == "1" || env["HEYLOOK_ENABLE_NATIVE_MLX"] == "0" {
        return false
    }
    return true
}()
let enableCoreAI = enableAll || env["HEYLOOK_ENABLE_COREAI"] == "1"

// Default practice: track and compile bleeding-edge upstream `main` branches from source
// (`HEYLOOK_LATEST_SOURCE=1` by default). Set `HEYLOOK_LATEST_SOURCE=0` or
// `HEYLOOK_PINNED_PACKAGES=1` (`./scripts/build_native.sh --pinned ...`) only when
// bisecting against last-verified fallback revisions.
let useLatestSource: Bool = {
    if env["HEYLOOK_PINNED_PACKAGES"] == "1" || env["HEYLOOK_LATEST_SOURCE"] == "0" {
        return false
    }
    return true
}()
let pinnedMLXSwiftRevision = env["HEYLOOK_MLX_SWIFT_REV"]
    ?? "7dae91036c469b3df4ea454856925aca57076dd8"
let pinnedMLXSwiftLMRevision = env["HEYLOOK_MLX_SWIFT_LM_REV"]
    ?? "e1862000dc1abe22317b907bf56ca84e1d23ee01"
let pinnedCoreAIRevision = env["HEYLOOK_COREAI_REV"]
    ?? "946080521be64c390ab669dcd1ccccd8dc49ea47"

var packageDependencies: [Package.Dependency] = []
var coreDependencies: [Target.Dependency] = []
var embeddingsDependencies: [Target.Dependency] = ["HeylookCore"]
var enginesDependencies: [Target.Dependency] = ["HeylookCore", "HeylookEmbeddings"]
let serverDependencies: [Target.Dependency] = ["HeylookCore", "HeylookEmbeddings", "HeylookEngines"]

if enableNativeMLX {
    if useLatestSource {
        packageDependencies.append(contentsOf: [
            .package(
                url: "https://github.com/ml-explore/mlx-swift",
                branch: "main"
            ),
            .package(
                url: "https://github.com/ml-explore/mlx-swift-lm",
                branch: "main"
            ),
            .package(
                url: "https://github.com/huggingface/swift-transformers",
                branch: "main"
            ),
        ])
    } else {
        packageDependencies.append(contentsOf: [
            .package(
                url: "https://github.com/ml-explore/mlx-swift",
                revision: pinnedMLXSwiftRevision
            ),
            .package(
                url: "https://github.com/ml-explore/mlx-swift-lm",
                revision: pinnedMLXSwiftLMRevision
            ),
            .package(
                url: "https://github.com/huggingface/swift-transformers",
                .upToNextMajor(from: "1.1.0")
            ),
        ])
    }
    coreDependencies.append(
        .product(name: "Transformers", package: "swift-transformers")
    )
    let sharedMLXProducts: [Target.Dependency] = [
        .product(name: "MLX", package: "mlx-swift"),
        .product(name: "MLXLMCommon", package: "mlx-swift-lm"),
        .product(name: "MLXLLM", package: "mlx-swift-lm"),
        .product(name: "MLXVLM", package: "mlx-swift-lm"),
        .product(name: "Transformers", package: "swift-transformers"),
    ]
    embeddingsDependencies.append(contentsOf: sharedMLXProducts)
    embeddingsDependencies.append(
        .product(name: "MLXEmbedders", package: "mlx-swift-lm")
    )
    enginesDependencies.append(contentsOf: sharedMLXProducts)
    enginesDependencies.append(
        .product(name: "MLXGuidedGeneration", package: "mlx-swift-lm")
    )
}

if enableCoreAI {
    if useLatestSource {
        packageDependencies.append(
            .package(
                url: "https://github.com/apple/coreai-models",
                branch: "main"
            )
        )
    } else {
        packageDependencies.append(
            .package(
                url: "https://github.com/apple/coreai-models",
                revision: pinnedCoreAIRevision
            )
        )
    }
    enginesDependencies.append(contentsOf: [
        .product(name: "CoreAILM", package: "coreai-models"),
        .product(name: "CoreAISpeech", package: "coreai-models"),
    ])
}

let package = Package(
    name: "heylookitsanllm-macos",
    platforms: [
        .macOS("27.2"),
        .iOS("27.2"),
    ],
    products: [
        .library(name: "HeylookCore", targets: ["HeylookCore"]),
        .library(name: "HeylookEmbeddings", targets: ["HeylookEmbeddings"]),
        .library(name: "HeylookEngines", targets: ["HeylookEngines"]),
        .library(name: "HeylookServer", targets: ["HeylookServer"]),
        .library(name: "HeylookUI", targets: ["HeylookUI"]),
        .executable(name: "heylook-app", targets: ["HeylookApp"]),
        .executable(name: "heylook-cli", targets: ["HeylookCLI"]),
    ],
    dependencies: packageDependencies,
    targets: [
        .target(
            name: "HeylookCore",
            dependencies: coreDependencies,
            linkerSettings: [
                .linkedLibrary("sqlite3"),
                .linkedFramework("Accelerate"),
            ]
        ),
        .target(
            name: "HeylookEmbeddings",
            dependencies: embeddingsDependencies,
            linkerSettings: [
                .linkedLibrary("sqlite3"),
                .linkedFramework("Accelerate"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("CoreML"),
                .linkedFramework("ImageIO"),
                .linkedFramework("PDFKit"),
                .linkedFramework("CoreServices", .when(platforms: [.macOS])),
            ]
        ),
        .target(
            name: "HeylookEngines",
            dependencies: enginesDependencies,
            linkerSettings: [
                .linkedFramework("Accelerate"),
                .linkedFramework("AVFoundation"),
                .linkedFramework("CoreML"),
                .linkedFramework("Metal"),
                .linkedFramework("Speech"),
            ]
        ),
        .target(
            name: "HeylookServer",
            dependencies: serverDependencies,
            linkerSettings: [
                .linkedFramework("Network"),
            ]
        ),
        .target(
            name: "HeylookUI",
            dependencies: [
                "HeylookCore",
                "HeylookEmbeddings",
                "HeylookEngines",
                "HeylookServer",
            ],
            linkerSettings: [
                .linkedFramework("SwiftUI"),
                .linkedFramework("AVKit"),
                .linkedFramework("UniformTypeIdentifiers"),
                .linkedFramework("AppKit", .when(platforms: [.macOS])),
            ]
        ),
        .executableTarget(
            name: "HeylookApp",
            dependencies: [
                "HeylookCore",
                "HeylookEmbeddings",
                "HeylookEngines",
                "HeylookServer",
                "HeylookUI",
            ]
        ),
        .executableTarget(
            name: "HeylookCLI",
            dependencies: [
                "HeylookCore",
                "HeylookEmbeddings",
                "HeylookEngines",
                "HeylookServer",
            ]
        ),
        .testTarget(
            name: "HeylookTests",
            dependencies: [
                "HeylookCore",
                "HeylookEmbeddings",
                "HeylookEngines",
                "HeylookServer",
                "HeylookUI",
            ]
        ),
    ],
    swiftLanguageModes: [.v6]
)
