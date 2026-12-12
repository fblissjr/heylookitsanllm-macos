import Accelerate
import CoreGraphics
import CoreML
import Foundation
import ImageIO

/// Compute device target for an individual `EmbeddingGemma 2` tower, inspired by
/// Argmax Playground / WhisperKit's per-encoder `ModelComputeOptions`.
public enum TowerComputeUnit: String, Codable, CaseIterable, Sendable {
    case mlxGPU = "mlx_gpu"
    case cpuAndNeuralEngine = "ane"
    case cpuAndGPU = "coreml_gpu"
    case cpuOnly = "cpu"

    public var label: String {
        switch self {
        case .mlxGPU: return "MLX GPU (Metal)"
        case .cpuAndNeuralEngine: return "Neural Engine (ANE)"
        case .cpuAndGPU: return "CoreML GPU"
        case .cpuOnly: return "CPU Only"
        }
    }

    public var shortBadge: String {
        switch self {
        case .mlxGPU: return "MLX GPU"
        case .cpuAndNeuralEngine: return "ANE"
        case .cpuAndGPU: return "CoreML GPU"
        case .cpuOnly: return "CPU"
        }
    }

    public var systemImage: String {
        switch self {
        case .mlxGPU, .cpuAndGPU: return "gpu"
        case .cpuAndNeuralEngine: return "brain.head.profile"
        case .cpuOnly: return "cpu"
        }
    }

    public var mlComputeUnits: MLComputeUnits {
        switch self {
        case .cpuAndNeuralEngine: return .cpuAndNeuralEngine
        case .cpuAndGPU, .mlxGPU: return .cpuAndGPU
        case .cpuOnly: return .cpuOnly
        }
    }
}

/// Individual sub-models inside multimodal `EmbeddingGemma 2` (`744.1M` total parameters)
/// that can be independently routed to ANE, GPU, or CPU.
public enum EmbeddingComponent: String, Codable, CaseIterable, Sendable, Identifiable {
    case visionEncoder = "vision_tower"
    case audioEncoder = "audio_tower"
    case textBackbone = "language_model"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .visionEncoder: return "Vision Encoder"
        case .audioEncoder: return "Audio Encoder"
        case .textBackbone: return "Text & Fusion Backbone"
        }
    }

    public var systemImage: String {
        switch self {
        case .visionEncoder: return "eye"
        case .audioEncoder: return "waveform"
        case .textBackbone: return "text.word.spacing"
        }
    }

    public var architectureSummary: String {
        switch self {
        case .visionEncoder:
            return "Gemma4Vision 16L · d=768 · <=280/140 soft tokens"
        case .audioEncoder:
            return "Gemma4Audio Conformer 12L · d=1024 · 30s (750 tokens)"
        case .textBackbone:
            return "Gemma4Text 24L + PLE · d=512 -> 768d Matryoshka"
        }
    }

    public var parameterMillions: Double {
        switch self {
        case .visionEncoder: return 167.7
        case .audioEncoder: return 305.4
        case .textBackbone: return 271.0
        }
    }

    public var estimatedMemoryMB: Int {
        switch self {
        case .visionEncoder: return 335
        case .audioEncoder: return 611
        case .textBackbone: return 542
        }
    }

    public var coreMLBundleName: String {
        switch self {
        case .visionEncoder: return "EmbeddingGemma2VisionANE"
        case .audioEncoder: return "EmbeddingGemma2AudioANE"
        case .textBackbone: return "EmbeddingGemma2TextANE"
        }
    }
}

/// High-level preset for `ModelComputeOptions`.
public enum ComputePreset: String, Codable, CaseIterable, Sendable {
    case allMLXGPU = "all_mlx_gpu"
    case hybridANETowers = "hybrid_ane_towers"
    case allNeuralEngine = "all_ane"
    case custom = "custom"

    public var label: String {
        switch self {
        case .allMLXGPU: return "All MLX GPU (Default)"
        case .hybridANETowers: return "Hybrid (ANE Media + GPU Fusion)"
        case .allNeuralEngine: return "100% Neural Engine (All ANE)"
        case .custom: return "Custom Per-Tower Split"
        }
    }
}

/// Per-component compute assignment for `EmbeddingGemma 2`, modeled after Argmax Playground / WhisperKit.
public struct ModelComputeOptions: Codable, Sendable, Equatable, Hashable {
    public var visionEncoder: TowerComputeUnit
    public var audioEncoder: TowerComputeUnit
    public var textBackbone: TowerComputeUnit

    public init(
        visionEncoder: TowerComputeUnit = .mlxGPU,
        audioEncoder: TowerComputeUnit = .mlxGPU,
        textBackbone: TowerComputeUnit = .mlxGPU
    ) {
        self.visionEncoder = visionEncoder
        self.audioEncoder = audioEncoder
        self.textBackbone = textBackbone
    }

    public static let allMLXGPU = ModelComputeOptions(
        visionEncoder: .mlxGPU,
        audioEncoder: .mlxGPU,
        textBackbone: .mlxGPU
    )

    /// Offloads the heavy Vision (`167.7M`) and Audio (`305.4M`) encoders to the Apple Neural Engine
    /// while keeping the 24-layer dynamic-sequence multimodal fusion backbone (`271.0M`) on MLX GPU.
    public static let hybridANETowers = ModelComputeOptions(
        visionEncoder: .cpuAndNeuralEngine,
        audioEncoder: .cpuAndNeuralEngine,
        textBackbone: .mlxGPU
    )

    /// Routes all three towers (`744.1M` params) to CoreML `.cpuAndNeuralEngine` using enumerated
    /// shape buckets and FP16 pre-scaled RMSNorm (`alpha = 1/16`) for zero-GPU wired memory inference.
    public static let allNeuralEngine = ModelComputeOptions(
        visionEncoder: .cpuAndNeuralEngine,
        audioEncoder: .cpuAndNeuralEngine,
        textBackbone: .cpuAndNeuralEngine
    )

    public var preset: ComputePreset {
        if self == .allMLXGPU { return .allMLXGPU }
        if self == .hybridANETowers { return .hybridANETowers }
        if self == .allNeuralEngine { return .allNeuralEngine }
        return .custom
    }

    public subscript(component: EmbeddingComponent) -> TowerComputeUnit {
        get {
            switch component {
            case .visionEncoder: return visionEncoder
            case .audioEncoder: return audioEncoder
            case .textBackbone: return textBackbone
            }
        }
        set {
            switch component {
            case .visionEncoder: visionEncoder = newValue
            case .audioEncoder: audioEncoder = newValue
            case .textBackbone: textBackbone = newValue
            }
        }
    }

    public var usesANE: Bool {
        visionEncoder == .cpuAndNeuralEngine
            || audioEncoder == .cpuAndNeuralEngine
            || textBackbone == .cpuAndNeuralEngine
    }

    public var isFullANE: Bool {
        visionEncoder == .cpuAndNeuralEngine
            && audioEncoder == .cpuAndNeuralEngine
            && textBackbone == .cpuAndNeuralEngine
    }

    /// Memory breakdown (in MB) across ANE, GPU, and CPU according to the selected tower assignment.
    public var memorySplitMB: (aneMB: Int, gpuMB: Int, cpuMB: Int) {
        var ane = 0
        var gpu = 0
        var cpu = 0
        for comp in EmbeddingComponent.allCases {
            let mb = comp.estimatedMemoryMB
            switch self[comp] {
            case .cpuAndNeuralEngine: ane += mb
            case .mlxGPU, .cpuAndGPU: gpu += mb
            case .cpuOnly: cpu += mb
            }
        }
        return (ane, gpu, cpu)
    }

    public var shortSummaryBadge: String {
        if isFullANE {
            return "100% ANE (Vision · Audio · Text)"
        }
        return "V:\(visionEncoder.shortBadge) · A:\(audioEncoder.shortBadge) · T:\(textBackbone.shortBadge)"
    }
}

/// Inspects CoreML `.mlmodelc` / `.mlpackage` ANE bundles for `EmbeddingGemma 2` and reports
/// operation residency across Neural Engine, GPU, and CPU via `MLComputePlan`.
public enum ANETowerInspector {
    public struct ComponentComputeReport: Sendable, Equatable, Identifiable {
        public var id: String { component.id }
        public let component: EmbeddingComponent
        public let assignedUnit: TowerComputeUnit
        public let bundleURL: URL?
        public let isCompiledBundlePresent: Bool
        public let aneOperationCount: Int
        public let gpuOperationCount: Int
        public let cpuOperationCount: Int

        public init(
            component: EmbeddingComponent,
            assignedUnit: TowerComputeUnit,
            bundleURL: URL?,
            isCompiledBundlePresent: Bool,
            aneOperationCount: Int,
            gpuOperationCount: Int,
            cpuOperationCount: Int
        ) {
            self.component = component
            self.assignedUnit = assignedUnit
            self.bundleURL = bundleURL
            self.isCompiledBundlePresent = isCompiledBundlePresent
            self.aneOperationCount = aneOperationCount
            self.gpuOperationCount = gpuOperationCount
            self.cpuOperationCount = cpuOperationCount
        }

        public var totalOperations: Int {
            aneOperationCount + gpuOperationCount + cpuOperationCount
        }

        public var aneResidencyFraction: Double {
            guard totalOperations > 0 else { return 0 }
            return Double(aneOperationCount) / Double(totalOperations)
        }
    }

    /// Verifies that a `.mlmodelc` or `.mlpackage` bundle exists AND its inner payload file
    /// (`coremldata.bin` or `Manifest.json`) can actually be opened for reading, preventing
    /// CoreML's C++ `IArchive` reader from throwing an uncaught `std::ios_base::failure` abort.
    public static func isReadableCoreMLBundle(at url: URL) -> Bool {
        let sentinel = url.pathExtension.lowercased() == "mlpackage"
            ? url.appendingPathComponent("Manifest.json")
            : url.appendingPathComponent("coremldata.bin")
        guard let handle = try? FileHandle(forReadingFrom: sentinel) else {
            return false
        }
        try? handle.close()
        return true
    }

    /// Locates `.mlmodelc` or `.mlpackage` for a given `EmbeddingComponent` inside `checkpointDirectory`
    /// (or its `coreml/` or `ane/` subdirectory).
    public static func locateBundle(
        for component: EmbeddingComponent,
        in checkpointDirectory: URL = NativeMLXEmbeddingGemma2.defaultCheckpointURL
    ) -> URL? {
        let baseName = component.coreMLBundleName
        let candidateDirs = [
            checkpointDirectory,
            checkpointDirectory.appendingPathComponent("coreml", isDirectory: true),
            checkpointDirectory.appendingPathComponent("ane", isDirectory: true),
        ]
        for dir in candidateDirs {
            for ext in ["mlmodelc", "mlpackage"] {
                let url = dir.appendingPathComponent("\(baseName).\(ext)")
                if isReadableCoreMLBundle(at: url) {
                    return url
                }
            }
        }
        return nil
    }

    /// Derives canonical `EmbeddingGemma 2` vision soft-token tiers (`70, 140, 280, 560, 1120`)
    /// supported by a compiled `EmbeddingGemma2VisionANE.mlmodelc` bundle from its `metadata.json`.
    public static func visionTokenBuckets(
        in checkpointDirectory: URL = NativeMLXEmbeddingGemma2.defaultCheckpointURL
    ) -> [Int] {
        guard let bundleURL = locateBundle(for: .visionEncoder, in: checkpointDirectory) else {
            return []
        }
        let metaURL = bundleURL.appendingPathComponent("metadata.json")
        guard let data = try? Data(contentsOf: metaURL),
              let parsed = try? JSONSerialization.jsonObject(with: data)
        else {
            return [140, 280]
        }
        let entries: [[String: Any]]
        if let arr = parsed as? [[String: Any]] {
            entries = arr
        } else if let dict = parsed as? [String: Any] {
            entries = [dict]
        } else {
            return [140, 280]
        }
        var shapes: [[Int]] = []
        for entry in entries {
            guard let inputs = entry["inputSchema"] as? [[String: Any]] else { continue }
            for inp in inputs where (inp["name"] as? String) == "pixels" {
                if let enumStr = inp["enumeratedShapes"] as? String,
                   let enumData = enumStr.data(using: .utf8),
                   let parsedShapes = try? JSONSerialization.jsonObject(with: enumData) as? [[Any]] {
                    for s in parsedShapes where s.count >= 4 {
                        if let h = (s[2] as? NSNumber)?.intValue,
                           let w = (s[3] as? NSNumber)?.intValue,
                           h > 0, w > 0 {
                            shapes.append([h, w])
                        }
                    }
                } else if let shapeStr = inp["shape"] as? String,
                          let shapeData = shapeStr.data(using: .utf8),
                          let s = try? JSONSerialization.jsonObject(with: shapeData) as? [Any],
                          s.count >= 4,
                          let h = (s[2] as? NSNumber)?.intValue,
                          let w = (s[3] as? NSNumber)?.intValue,
                          h > 0, w > 0 {
                    shapes.append([h, w])
                }
            }
        }
        guard !shapes.isEmpty else { return [140, 280] }
        let canonical = EmbeddingRequestLimits.gemma2VisionTokens
        var tiers = Set<Int>()
        for hw in shapes {
            let tokens = (hw[0] / 48) * (hw[1] / 48)
            if let tier = canonical.first(where: { $0 >= tokens }) {
                tiers.insert(tier)
            }
        }
        return tiers.isEmpty ? [140, 280] : tiers.sorted()
    }

    /// Reads the exact supported `packed_input` sequence lengths from a compiled
    /// Parses Multi-Function MLProgram sequence-length functions (`functions: [{name, inputSchema}]`)
    /// from `EmbeddingGemma2TextANE.mlmodelc/metadata.json`, returning `[seqLen: functionName]`.
    /// Returns `[:]` for legacy single-function bundles.
    public static func textSequenceFunctionMap(
        in checkpointDirectory: URL = NativeMLXEmbeddingGemma2.defaultCheckpointURL
    ) -> [Int: String] {
        guard let bundleURL = locateBundle(for: .textBackbone, in: checkpointDirectory) else {
            return [:]
        }
        let metaURL = bundleURL.appendingPathComponent("metadata.json")
        guard let data = try? Data(contentsOf: metaURL),
              let parsed = try? JSONSerialization.jsonObject(with: data)
        else {
            return [:]
        }
        let entries: [[String: Any]]
        if let arr = parsed as? [[String: Any]] {
            entries = arr
        } else if let dict = parsed as? [String: Any] {
            entries = [dict]
        } else {
            return [:]
        }
        var map: [Int: String] = [:]
        for entry in entries {
            guard let fns = entry["functions"] as? [[String: Any]] else { continue }
            for fn in fns {
                guard let fnName = fn["name"] as? String,
                      let inputs = fn["inputSchema"] as? [[String: Any]]
                else { continue }
                for inp in inputs where (inp["name"] as? String) == "packed_input" {
                    if let shapeStr = inp["shape"] as? String,
                       let shapeData = shapeStr.data(using: .utf8),
                       let shape = try? JSONSerialization.jsonObject(with: shapeData) as? [Any],
                       shape.count >= 2,
                       let n = (shape[1] as? NSNumber)?.intValue, n > 0 {
                        map[n] = fnName
                    }
                }
            }
        }
        return map
    }

    /// Reads the compiled text sequence length bucket(s) from
    /// `EmbeddingGemma2TextANE.mlmodelc/metadata.json` (Multi-Function `functions`,
    /// `enumeratedShapes`, or fixed `shape`), falling back to
    /// `ANECoreMLRuntime.supportedTextSequenceBuckets` when unavailable.
    public static func textSequenceBuckets(
        in checkpointDirectory: URL = NativeMLXEmbeddingGemma2.defaultCheckpointURL
    ) -> [Int] {
        let fnMap = textSequenceFunctionMap(in: checkpointDirectory)
        if !fnMap.isEmpty {
            return fnMap.keys.sorted()
        }
        guard let bundleURL = locateBundle(for: .textBackbone, in: checkpointDirectory) else {
            return ANECoreMLRuntime.supportedTextSequenceBuckets
        }
        let metaURL = bundleURL.appendingPathComponent("metadata.json")
        guard let data = try? Data(contentsOf: metaURL),
              let parsed = try? JSONSerialization.jsonObject(with: data)
        else {
            return ANECoreMLRuntime.supportedTextSequenceBuckets
        }
        let entries: [[String: Any]]
        if let arr = parsed as? [[String: Any]] {
            entries = arr
        } else if let dict = parsed as? [String: Any] {
            entries = [dict]
        } else {
            return ANECoreMLRuntime.supportedTextSequenceBuckets
        }
        for entry in entries {
            guard let inputs = entry["inputSchema"] as? [[String: Any]] else { continue }
            for inp in inputs where (inp["name"] as? String) == "packed_input" {
                var lengths = Set<Int>()
                if let enumStr = inp["enumeratedShapes"] as? String,
                   let enumData = enumStr.data(using: .utf8),
                   let shapes = try? JSONSerialization.jsonObject(with: enumData) as? [[Any]] {
                    for s in shapes where s.count >= 2 {
                        if let n = (s[1] as? NSNumber)?.intValue, n > 0 {
                            lengths.insert(n)
                        }
                    }
                }
                if lengths.isEmpty,
                   let shapeStr = inp["shape"] as? String,
                   let shapeData = shapeStr.data(using: .utf8),
                   let shape = try? JSONSerialization.jsonObject(with: shapeData) as? [Any],
                   shape.count >= 2,
                   let n = (shape[1] as? NSNumber)?.intValue, n > 0 {
                    lengths.insert(n)
                }
                if !lengths.isEmpty {
                    return lengths.sorted()
                }
            }
        }
        return ANECoreMLRuntime.supportedTextSequenceBuckets
    }

    /// Synchronously checks which CoreML ANE tower bundles exist on disk for `checkpointDirectory`.
    public static func statusSnapshot(
        options: ModelComputeOptions,
        checkpointDirectory: URL = NativeMLXEmbeddingGemma2.defaultCheckpointURL
    ) -> [ComponentComputeReport] {
        EmbeddingComponent.allCases.map { comp in
            let bundle = locateBundle(for: comp, in: checkpointDirectory)
            return ComponentComputeReport(
                component: comp,
                assignedUnit: options[comp],
                bundleURL: bundle,
                isCompiledBundlePresent: bundle != nil,
                aneOperationCount: 0,
                gpuOperationCount: 0,
                cpuOperationCount: 0
            )
        }
    }

    /// Inspects all three towers asynchronously using `MLComputePlan`.
    public static func inspect(
        checkpointDirectory: URL = NativeMLXEmbeddingGemma2.defaultCheckpointURL,
        options: ModelComputeOptions = .allNeuralEngine
    ) async -> [ComponentComputeReport] {
        var reports = [ComponentComputeReport]()
        for comp in EmbeddingComponent.allCases {
            if let report = try? await inspectComputePlan(
                for: comp,
                assignedUnit: options[comp],
                in: checkpointDirectory
            ) {
                reports.append(report)
            } else {
                let bundle = locateBundle(for: comp, in: checkpointDirectory)
                reports.append(
                    ComponentComputeReport(
                        component: comp,
                        assignedUnit: options[comp],
                        bundleURL: bundle,
                        isCompiledBundlePresent: bundle != nil,
                        aneOperationCount: 0,
                        gpuOperationCount: 0,
                        cpuOperationCount: 0
                    )
                )
            }
        }
        return reports
    }

    /// Uses `MLComputePlan` to inspect the hardware device assignment of every operation
    /// in a compiled `.mlmodelc` bundle.
    public static func inspectComputePlan(
        for component: EmbeddingComponent,
        assignedUnit: TowerComputeUnit = .cpuAndNeuralEngine,
        in checkpointDirectory: URL = NativeMLXEmbeddingGemma2.defaultCheckpointURL
    ) async throws -> ComponentComputeReport {
        guard let bundleURL = locateBundle(for: component, in: checkpointDirectory) else {
            return ComponentComputeReport(
                component: component,
                assignedUnit: assignedUnit,
                bundleURL: nil,
                isCompiledBundlePresent: false,
                aneOperationCount: 0,
                gpuOperationCount: 0,
                cpuOperationCount: 0
            )
        }

        let compiledURL: URL
        if bundleURL.pathExtension == "mlpackage" {
            compiledURL = try await MLModel.compileModel(at: bundleURL)
        } else {
            compiledURL = bundleURL
        }

        let config = MLModelConfiguration()
        config.computeUnits = assignedUnit.mlComputeUnits
        let plan = try await MLComputePlan.load(contentsOf: compiledURL, configuration: config)

        var aneOps = 0
        var gpuOps = 0
        var cpuOps = 0

        if case let .program(program) = plan.modelStructure {
            for (_, function) in program.functions {
                for op in function.block.operations {
                    if let usage = plan.deviceUsage(for: op) {
                        switch usage.preferred {
                        case .neuralEngine:
                            aneOps += 1
                        case .gpu:
                            gpuOps += 1
                        case .cpu:
                            cpuOps += 1
                        @unknown default:
                            cpuOps += 1
                        }
                    }
                }
            }
        }

        return ComponentComputeReport(
            component: component,
            assignedUnit: assignedUnit,
            bundleURL: compiledURL,
            isCompiledBundlePresent: true,
            aneOperationCount: aneOps,
            gpuOperationCount: gpuOps,
            cpuOperationCount: cpuOps
        )
    }
}

/// Executes exported CoreML `.mlmodelc` / `.mlpackage` towers (`VisionEncoder`, `AudioEncoder`,
/// `TextBackbone`) on the user-selected `TowerComputeUnit` (`.cpuAndNeuralEngine`, `.cpuAndGPU`,
/// or `.cpuOnly`), enabling both Hybrid (ANE media + MLX GPU fusion) and 100% ANE execution.
public actor ANECoreMLRuntime {
    public static let supportedVisionBuckets: Set<[Int]> = [
        // Compact (<=140 soft-token tier)
        [384, 720],
        [480, 672],
        [528, 528],
        [672, 480],
        [720, 384],
        // Large (<=280 soft-token tier)
        [576, 1056],
        [672, 960],
        [768, 768],
        [960, 672],
        [1056, 576],
    ]
    public static let supportedTextSequenceBuckets: [Int] = [64, 320, 512, 768, 1024]
    public static let audioMelFrames: Int = 2999
    public static let audioMelBins: Int = 128
    public static let audioFrameLength: Int = 320        // 20 ms at 16 kHz (Gemma4AudioFeatureExtractor)
    public static let audioHopLength: Int = 160          // 10 ms at 16 kHz
    public static let audioMaxSamples: Int = 480_000     // 30 s at 16 kHz
    public static let audioSSCPStrideSamples: Int = 640  // 40 ms (160 hop * 4x SSCP conv stride)
    public static let hiddenSize: Int = 512
    public static let embeddingScale: Float = 22.625 // Float(sqrt(512.0)) rounded to BF16

    private let checkpointDirectory: URL
    private var loadedModels: [String: MLModel] = [:]
    private var mappedTokenTable: Data?
    private var cachedTextFunctionMap: [Int: String]?

    public init(checkpointDirectory: URL = NativeMLXEmbeddingGemma2.defaultCheckpointURL) {
        self.checkpointDirectory = checkpointDirectory
    }

    /// Evicts all loaded `MLModel` tower instances and unmaps `embed_tokens_fp16.bin`.
    public func unload() {
        loadedModels.removeAll()
        mappedTokenTable = nil
        cachedTextFunctionMap = nil
    }

    public var loadedModelCount: Int {
        loadedModels.count
    }

    private func textFunctionMap() -> [Int: String] {
        if let cachedTextFunctionMap { return cachedTextFunctionMap }
        let resolved = ANETowerInspector.textSequenceFunctionMap(in: checkpointDirectory)
        cachedTextFunctionMap = resolved
        return resolved
    }

    private func model(
        for component: EmbeddingComponent,
        unit: TowerComputeUnit,
        functionName: String? = nil
    ) async throws -> MLModel? {
        guard unit != .mlxGPU else { return nil }
        let cacheKey = "\(component.rawValue):\(unit.rawValue):\(functionName ?? "main")"
        if let existing = loadedModels[cacheKey] {
            return existing
        }
        guard let bundleURL = ANETowerInspector.locateBundle(for: component, in: checkpointDirectory) else {
            return nil
        }
        let compiledURL: URL
        if bundleURL.pathExtension == "mlpackage" {
            compiledURL = try await MLModel.compileModel(at: bundleURL)
        } else {
            compiledURL = bundleURL
        }
        let config = MLModelConfiguration()
        config.computeUnits = unit.mlComputeUnits
        if let functionName {
            config.functionName = functionName
        }
        let loaded = try MLModel(contentsOf: compiledURL, configuration: config)
        loadedModels[cacheKey] = loaded
        return loaded
    }

    private func tokenEmbeddingTable() -> Data? {
        if let mappedTokenTable { return mappedTokenTable }
        let candidates = [
            checkpointDirectory.appendingPathComponent("coreml/embed_tokens_fp16.bin"),
            checkpointDirectory.appendingPathComponent("ane/embed_tokens_fp16.bin"),
            checkpointDirectory.appendingPathComponent("embed_tokens_fp16.bin"),
        ]
        for url in candidates where FileManager.default.fileExists(atPath: url.path) {
            if let data = try? Data(contentsOf: url, options: .mappedIfSafe) {
                self.mappedTokenTable = data
                return data
            }
        }
        return nil
    }

    /// Runs `EmbeddingGemma2VisionANE` on `[1, 3, height, width]` pixels in `[0, 1]`.
    /// Returns flattened `[softTokenCount * 512]` floats and `softTokenCount`, or `nil` if the
    /// bundle is absent or `(height, width)` is outside the enumerated ANE buckets.
    public func encodeVision(
        pixels: [Float],
        height: Int,
        width: Int,
        unit: TowerComputeUnit
    ) async throws -> (softTokens: [Float], tokenCount: Int)? {
        guard Self.supportedVisionBuckets.contains([height, width]),
              pixels.count == 3 * height * width,
              let visionModel = try await model(for: .visionEncoder, unit: unit)
        else {
            return nil
        }
        let shape: [NSNumber] = [1, 3, NSNumber(value: height), NSNumber(value: width)]
        let expectedType = visionModel.modelDescription.inputDescriptionsByName["pixels"]?
            .multiArrayConstraint?.dataType ?? .float32
        let inputArray: MLMultiArray
        if expectedType == .float16 {
            inputArray = try MLMultiArray(shape: shape, dataType: .float16)
            let dstPtr = inputArray.dataPointer.bindMemory(to: Float16.self, capacity: pixels.count)
            pixels.withUnsafeBufferPointer { src in
                guard let base = src.baseAddress else { return }
                for i in 0..<pixels.count {
                    dstPtr[i] = Float16(base[i])
                }
            }
        } else {
            inputArray = try MLMultiArray(shape: shape, dataType: .float32)
            let dstPtr = inputArray.dataPointer.bindMemory(to: Float.self, capacity: pixels.count)
            pixels.withUnsafeBufferPointer { src in
                guard let base = src.baseAddress else { return }
                dstPtr.update(from: base, count: pixels.count)
            }
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: ["pixels": inputArray])
        let outFeatures = try Self.runSyncPrediction(model: visionModel, provider: provider)
        guard let outArray = outFeatures.featureValue(for: "soft_tokens")?.multiArrayValue else {
            return nil
        }
        let floats = Self.extractFloatArray(from: outArray)
        guard !floats.isEmpty, floats.allSatisfy(\.isFinite) else {
            throw EmbeddingEngineError.invalidResponse(
                status: 500,
                detail: "CoreML ANE vision tower produced non-finite soft tokens."
            )
        }
        let tokenCount = floats.count / Self.hiddenSize
        return (floats, tokenCount)
    }

    /// Selects the closest aspect-preserving `(height, width)` bucket in `supportedVisionBuckets`
    /// and decodes upright sRGB `[1, 3, height, width]` pixels in `[0, 1]` (applying EXIF orientation).
    /// When `visionTokens` is explicitly supplied (`140` or `280`), forces that bucket tier instead of
    /// inferring compact vs. large from source pixel dimensions.
    public static func prepareImagePixels(
        from imageURL: URL,
        forVideoBudget: Bool = false,
        visionTokens: Int? = nil
    ) -> (pixels: [Float], height: Int, width: Int)? {
        guard let src = CGImageSourceCreateWithURL(imageURL as CFURL, nil) else {
            return nil
        }
        let forceCompact = (visionTokens == 140)
        let forceLarge = (visionTokens == 280)
        let maxEdge = (forceCompact || (forVideoBudget && !forceLarge)) ? 720 : 1056
        let thumbOptions: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxEdge,
        ]
        if let oriented = CGImageSourceCreateThumbnailAtIndex(src, 0, thumbOptions as CFDictionary) {
            return prepareImagePixels(from: oriented, forVideoBudget: forVideoBudget, visionTokens: visionTokens)
        }
        guard let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            return nil
        }
        return prepareImagePixels(from: cgImage, forVideoBudget: forVideoBudget, visionTokens: visionTokens)
    }

    public static func prepareImagePixels(
        from cgImage: CGImage,
        forVideoBudget: Bool = false,
        visionTokens: Int? = nil
    ) -> (pixels: [Float], height: Int, width: Int)? {
        let srcW = max(1, cgImage.width)
        let srcH = max(1, cgImage.height)
        let aspect = Double(srcW) / Double(srcH)

        // When `visionTokens` is explicitly passed (`140` or `280`), honor it verbatim; otherwise
        // avoid upscaling compact images (<=720px & <=140-token pixel budget) into 280-token buckets.
        let useCompactBucket: Bool
        if let visionTokens {
            useCompactBucket = visionTokens <= 140
        } else {
            useCompactBucket = forVideoBudget || (max(srcW, srcH) <= 720 && (srcW * srcH) <= 480 * 672)
        }
        let (targetH, targetW): (Int, Int)
        if useCompactBucket {
            if aspect >= 1.62 {
                (targetH, targetW) = (384, 720)
            } else if aspect > 1.15 {
                (targetH, targetW) = (480, 672)
            } else if aspect <= 0.617 {
                (targetH, targetW) = (720, 384)
            } else if aspect < 0.87 {
                (targetH, targetW) = (672, 480)
            } else {
                (targetH, targetW) = (528, 528)
            }
        } else {
            if aspect >= 1.62 {
                (targetH, targetW) = (576, 1056)
            } else if aspect > 1.15 {
                (targetH, targetW) = (672, 960)
            } else if aspect <= 0.617 {
                (targetH, targetW) = (1056, 576)
            } else if aspect < 0.87 {
                (targetH, targetW) = (960, 672)
            } else {
                (targetH, targetW) = (768, 768)
            }
        }

        return rasterizeCHW(cgImage: cgImage, targetHeight: targetH, targetWidth: targetW)
    }

    /// Computes EmbeddingGemma 2 aspect-preserving `(height, width)` aligned to `patchSize * poolingKernelSize` (48 px)
    /// for GPU vision paths supporting arbitrary `vision_tokens` budgets (`70, 140, 280, 560, 1120`).
    public static func aspectPreservingTargetSize(
        width: Int,
        height: Int,
        maxSoftTokens: Int = 280,
        patchSize: Int = 16,
        poolingKernelSize: Int = 3
    ) -> (height: Int, width: Int) {
        let clampedBudget = max(1, maxSoftTokens)
        let sideMultiple = max(1, patchSize * poolingKernelSize)
        let kernelArea = poolingKernelSize * poolingKernelSize
        let maxPatches = clampedBudget * kernelArea
        let targetPixels = Double(maxPatches * patchSize * patchSize)
        let h = Double(max(1, height))
        let w = Double(max(1, width))
        let factor = (targetPixels / max(h * w, 1.0)).squareRoot()
        var targetH = Int((factor * h / Double(sideMultiple)).rounded(.down))
        var targetW = Int((factor * w / Double(sideMultiple)).rounded(.down))
        if targetH == 0 {
            targetH = 1
            targetW = max(1, min(Int((w / max(h, 1.0)).rounded(.down)), clampedBudget))
        } else if targetW == 0 {
            targetW = 1
            targetH = max(1, min(Int((h / max(w, 1.0)).rounded(.down)), clampedBudget))
        }
        return (targetH * sideMultiple, targetW * sideMultiple)
    }

    /// Decodes upright sRGB `[1, 3, height, width]` pixels in `[0, 1]` using aspect-preserving 48 px geometry
    /// for MLX GPU vision encoding (no ANE fixed-bucket aspect distortion).
    public static func prepareAspectPreservingImagePixels(
        from imageURL: URL,
        maxSoftTokens: Int = 280
    ) -> (pixels: [Float], height: Int, width: Int)? {
        guard let src = CGImageSourceCreateWithURL(imageURL as CFURL, nil) else {
            return nil
        }
        let maxEdge = max(672, Int((Double(maxSoftTokens) * 48.0 * 48.0).squareRoot().rounded(.up)) * 2)
        let thumbOptions: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxEdge,
        ]
        if let oriented = CGImageSourceCreateThumbnailAtIndex(src, 0, thumbOptions as CFDictionary) {
            return prepareAspectPreservingImagePixels(from: oriented, maxSoftTokens: maxSoftTokens)
        }
        guard let cgImage = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
            return nil
        }
        return prepareAspectPreservingImagePixels(from: cgImage, maxSoftTokens: maxSoftTokens)
    }

    public static func prepareAspectPreservingImagePixels(
        from cgImage: CGImage,
        maxSoftTokens: Int = 280
    ) -> (pixels: [Float], height: Int, width: Int)? {
        let (targetH, targetW) = aspectPreservingTargetSize(
            width: cgImage.width,
            height: cgImage.height,
            maxSoftTokens: maxSoftTokens
        )
        return rasterizeCHW(cgImage: cgImage, targetHeight: targetH, targetWidth: targetW)
    }

    private static func rasterizeCHW(
        cgImage: CGImage,
        targetHeight: Int,
        targetWidth: Int
    ) -> (pixels: [Float], height: Int, width: Int) {
        var rgba = [UInt8](repeating: 0, count: targetWidth * targetHeight * 4)
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        rgba.withUnsafeMutableBytes { rawPtr in
            guard let base = rawPtr.baseAddress,
                  let ctx = CGContext(
                      data: base,
                      width: targetWidth,
                      height: targetHeight,
                      bitsPerComponent: 8,
                      bytesPerRow: targetWidth * 4,
                      space: colorSpace,
                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
                  )
            else { return }
            ctx.interpolationQuality = .high
            ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: targetWidth, height: targetHeight))
        }

        let planeSize = targetHeight * targetWidth
        var chw = [Float](repeating: 0, count: 3 * planeSize)
        let inv255: Float = 1.0 / 255.0
        for i in 0..<planeSize {
            chw[i] = Float(rgba[i * 4 + 0]) * inv255
            chw[planeSize + i] = Float(rgba[i * 4 + 1]) * inv255
            chw[2 * planeSize + i] = Float(rgba[i * 4 + 2]) * inv255
        }
        return (chw, targetHeight, targetWidth)
    }

    /// Zero-pads 16 kHz mono PCM tail to a multiple of `audioSSCPStrideSamples` (`640` samples = `40 ms`),
    /// capped at `audioMaxSamples` (`30 s`). Returns `nil` when input is empty or contains non-finite samples.
    public static func padPCMForSSCP(_ pcmSamples: [Float]) -> [Float]? {
        guard !pcmSamples.isEmpty, pcmSamples.allSatisfy(\.isFinite) else { return nil }
        let count = min(pcmSamples.count, audioMaxSamples)
        guard count > 0 else { return nil }
        let rem = count % audioSSCPStrideSamples
        if rem == 0 {
            return count == pcmSamples.count ? pcmSamples : Array(pcmSamples.prefix(count))
        }
        let padCount = audioSSCPStrideSamples - rem
        let paddedCount = min(audioMaxSamples, count + padCount)
        var out = [Float](repeating: 0, count: paddedCount)
        pcmSamples.withUnsafeBufferPointer { src in
            guard let base = src.baseAddress else { return }
            out.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress?.update(from: base, count: count)
            }
        }
        return out
    }

    /// Exact mel frame count matching `Gemma4AudioFeatureExtractor` (semicausal left pad `frameLength / 2 = 160`,
    /// unfold width `frameLength + 1 = 321`, hop `160`), capped at `audioMelFrames` (`2999`).
    public static func audioMelFrameCount(forSampleCount sampleCount: Int, padToSSCPStride: Bool = false) -> Int {
        guard sampleCount > 0 else { return 0 }
        var count = min(sampleCount, audioMaxSamples)
        if padToSSCPStride {
            let rem = count % audioSSCPStrideSamples
            if rem != 0 {
                count = min(audioMaxSamples, count + (audioSSCPStrideSamples - rem))
            }
        }
        let padLeft = audioFrameLength / 2
        let paddedLen = count + padLeft
        let unfoldSize = audioFrameLength + 1
        guard paddedLen >= unfoldSize else { return 0 }
        return min(audioMelFrames, 1 + (paddedLen - unfoldSize) / audioHopLength)
    }

    /// Exact subsampled audio soft-token count after the 2x stride-2 SSCP convolutions (`<= 750`).
    public static func audioTokenCount(forMelFrameCount frameCount: Int) -> Int {
        guard frameCount > 0 else { return 0 }
        let copyFrames = min(frameCount, audioMelFrames)
        let afterConv0 = (copyFrames + 1) / 2
        return min(750, max(1, (afterConv0 + 1) / 2))
    }

    /// Computes `[frameCount, 128]` 16 kHz HTK log-mel spectrogram features matching `Gemma4AudioFeatureExtractor`
    /// (`frame_length = 320`, `hop_length = 160`, `fft_length = 512`, `160`-sample semicausal left pad,
    /// `frame_length + 1` unfold count, `preemphasis = 0.0`, periodic Hann window, magnitude `|STFT|`,
    /// `0..8000 Hz` HTK triangular mel filterbank, `log(mel + 1e-3)`), capped at `30 s` (`480,000` samples -> `2,999` frames).
    public static func computeAudioLogMel(
        pcmSamples: [Float],
        padToSSCPStride: Bool = false
    ) -> (features: [Float], frameCount: Int)? {
        guard !pcmSamples.isEmpty, pcmSamples.allSatisfy(\.isFinite) else { return nil }

        let waveform: [Float]
        if padToSSCPStride {
            guard let padded = padPCMForSSCP(pcmSamples) else { return nil }
            waveform = padded
        } else {
            let count = min(pcmSamples.count, audioMaxSamples)
            waveform = count == pcmSamples.count ? pcmSamples : Array(pcmSamples.prefix(count))
        }

        let frameLength = audioFrameLength   // 320
        let hopLength = audioHopLength       // 160
        let fftLength = 512
        let specBins = fftLength / 2 + 1     // 257
        let melBins = Self.audioMelBins      // 128
        let padLeft = frameLength / 2        // 160 (semicausal time padding)
        let unfoldSize = frameLength + 1     // 321 (matches upstream _unfold(..., size=frame_length+1))

        let paddedLen = padLeft + waveform.count
        guard paddedLen >= unfoldSize else { return nil }
        let frameCount = min(Self.audioMelFrames, 1 + (paddedLen - unfoldSize) / hopLength)
        guard frameCount > 0 else { return nil }

        var paddedWaveform = [Float](repeating: 0, count: paddedLen)
        waveform.withUnsafeBufferPointer { src in
            guard let base = src.baseAddress else { return }
            paddedWaveform.withUnsafeMutableBufferPointer { dst in
                dst.baseAddress?.advanced(by: padLeft).update(from: base, count: waveform.count)
            }
        }

        // Periodic Hann window of length 320: w[n] = 0.5 - 0.5 * cos(2*pi*n / frameLength)
        var window = [Float](repeating: 0, count: frameLength)
        let twoPiOverN = 2.0 * Double.pi / Double(frameLength)
        for i in 0..<frameLength {
            window[i] = Float(0.5 - 0.5 * cos(twoPiOverN * Double(i)))
        }

        // HTK mel filterbank [specBins=257, melBins=128] over 0..8000 Hz (norm=None, mel_scale="htk")
        func hzToMel(_ f: Double) -> Double { 2595.0 * log10(1.0 + f / 700.0) }
        func melToHz(_ m: Double) -> Double { 700.0 * (pow(10.0, m / 2595.0) - 1.0) }
        let melMin = hzToMel(0.0)
        let melMax = hzToMel(8000.0)
        let edges = (0...(melBins + 1)).map { i -> Double in
            melToHz(melMin + (melMax - melMin) * Double(i) / Double(melBins + 1))
        }
        let binFreqs = (0..<specBins).map { k in Double(k) * 16_000.0 / Double(fftLength) }

        var filters = [Float](repeating: 0, count: specBins * melBins)
        for m in 0..<melBins {
            let fLeft = edges[m]
            let fCenter = edges[m + 1]
            let fRight = edges[m + 2]
            let risingDenom = max(fCenter - fLeft, 1e-10)
            let fallingDenom = max(fRight - fCenter, 1e-10)
            for k in 0..<specBins {
                let f = binFreqs[k]
                let rising = (f - fLeft) / risingDenom
                let falling = (fRight - f) / fallingDenom
                let weight = max(0.0, min(rising, falling))
                filters[k * melBins + m] = Float(weight)
            }
        }

        guard let fftSetup = vDSP_create_fftsetupD(vDSP_Length(9), FFTRadix(kFFTRadix2)) else {
            return nil
        }
        defer { vDSP_destroy_fftsetupD(fftSetup) }

        var magnitudeSpec = [Float](repeating: 0, count: frameCount * specBins)
        var realPart = [Double](repeating: 0, count: fftLength / 2)
        var imagPart = [Double](repeating: 0, count: fftLength / 2)
        var paddedFrame = [Double](repeating: 0, count: fftLength)

        for frameIdx in 0..<frameCount {
            let start = frameIdx * hopLength
            // preemphasis == 0.0 -> slice frames_to_process[..., :-1] (length = frameLength)
            for i in 0..<frameLength {
                paddedFrame[i] = Double(paddedWaveform[start + i] * window[i])
            }
            for i in frameLength..<fftLength {
                paddedFrame[i] = 0
            }

            realPart.withUnsafeMutableBufferPointer { rBuf in
                imagPart.withUnsafeMutableBufferPointer { iBuf in
                    var split = DSPDoubleSplitComplex(realp: rBuf.baseAddress!, imagp: iBuf.baseAddress!)
                    paddedFrame.withUnsafeBufferPointer { fBuf in
                        fBuf.baseAddress!.withMemoryRebound(to: DSPDoubleComplex.self, capacity: fftLength / 2) { cPtr in
                            vDSP_ctozD(cPtr, 2, &split, 1, vDSP_Length(fftLength / 2))
                        }
                    }
                    vDSP_fft_zripD(fftSetup, &split, 1, vDSP_Length(9), FFTDirection(kFFTDirection_Forward))
                    // vDSP_fft_zripD returns 2 * rfft(x), so magnitude |rfft(x)| scales by 0.5.
                    let rowBase = frameIdx * specBins
                    magnitudeSpec[rowBase + 0] = Float(abs(rBuf[0]) * 0.5)
                    magnitudeSpec[rowBase + fftLength / 2] = Float(abs(iBuf[0]) * 0.5)
                    for k in 1..<(fftLength / 2) {
                        magnitudeSpec[rowBase + k] = Float(hypot(rBuf[k], iBuf[k]) * 0.5)
                    }
                }
            }
        }

        var melOut = [Float](repeating: 0, count: frameCount * melBins)
        vDSP_mmul(
            magnitudeSpec, 1,
            filters, 1,
            &melOut, 1,
            vDSP_Length(frameCount),
            vDSP_Length(melBins),
            vDSP_Length(specBins)
        )
        let melFloor: Double = 1e-3
        for i in 0..<melOut.count {
            melOut[i] = Float(log(max(0.0, Double(melOut[i])) + melFloor))
        }
        return (melOut, frameCount)
    }

    /// Convenience 2D row view (`[[Float]]` of `[frameCount][128]`) over `computeAudioLogMel(pcmSamples:)`.
    public static func computeAudioLogMel(
        samples: [Float],
        sampleRate: Int = 16_000,
        nMels: Int = 128,
        padToSSCPStride: Bool = false
    ) -> [[Float]] {
        guard let res = computeAudioLogMel(pcmSamples: samples, padToSSCPStride: padToSSCPStride) else { return [] }
        return (0..<res.frameCount).map { row in
            let offset = row * Self.audioMelBins
            return Array(res.features[offset..<(offset + Self.audioMelBins)])
        }
    }

    /// Runs `EmbeddingGemma2AudioANE` on `[frameCount, 128]` log-mel features (padded/capped to `2999` frames).
    public func encodeAudio(
        melFeatures: [Float],
        frameCount: Int,
        unit: TowerComputeUnit
    ) async throws -> (softTokens: [Float], tokenCount: Int)? {
        guard frameCount > 0,
              melFeatures.count == frameCount * Self.audioMelBins,
              let audioModel = try await model(for: .audioEncoder, unit: unit)
        else {
            return nil
        }
        let shape: [NSNumber] = [1, NSNumber(value: Self.audioMelFrames), NSNumber(value: Self.audioMelBins)]
        let inputArray = try MLMultiArray(shape: shape, dataType: .float32)
        let totalFloats = Self.audioMelFrames * Self.audioMelBins
        let dstPtr = inputArray.dataPointer.bindMemory(to: Float.self, capacity: totalFloats)
        dstPtr.initialize(repeating: 0, count: totalFloats)
        let copyFrames = min(frameCount, Self.audioMelFrames)
        let copyCount = copyFrames * Self.audioMelBins
        melFeatures.withUnsafeBufferPointer { src in
            guard let base = src.baseAddress else { return }
            dstPtr.update(from: base, count: copyCount)
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: ["mel_features": inputArray])
        let outFeatures = try Self.runSyncPrediction(model: audioModel, provider: provider)
        guard let outArray = outFeatures.featureValue(for: "soft_tokens")?.multiArrayValue else {
            return nil
        }
        let allFloats = Self.extractFloatArray(from: outArray)
        let validTokens = Self.audioTokenCount(forMelFrameCount: copyFrames)
        let sliced = Array(allFloats.prefix(validTokens * Self.hiddenSize))
        guard !sliced.isEmpty, sliced.allSatisfy(\.isFinite) else {
            throw EmbeddingEngineError.invalidResponse(
                status: 500,
                detail: "CoreML ANE audio tower produced non-finite soft tokens."
            )
        }
        return (sliced, validTokens)
    }

    /// Runs `EmbeddingGemma2TextANE` on `tokenIDs` (splicing in any `softTokens` at `softTokenIDs`),
    /// returning the L2-normalized embedding truncated to `dimensions`.
    public func encodeTextAndFuse(
        tokenIDs: [Int],
        softTokens: [Float]? = nil,
        softTokenIDs: Set<Int> = [258880, 258884, 258881],
        unit: TowerComputeUnit,
        dimensions: Int = Matryoshka.gemma2NativeDimensions
    ) async throws -> [Float]? {
        guard !tokenIDs.isEmpty,
              let tokData = tokenEmbeddingTable()
        else {
            return nil
        }

        let textModel: MLModel
        let bucketLen: Int
        let fnMap = textFunctionMap()
        if !fnMap.isEmpty {
            let sortedBuckets = fnMap.keys.sorted()
            guard let chosenBucket = sortedBuckets.first(where: { tokenIDs.count <= $0 }),
                  let fnName = fnMap[chosenBucket],
                  let loaded = try await model(for: .textBackbone, unit: unit, functionName: fnName)
            else {
                return nil
            }
            bucketLen = chosenBucket
            textModel = loaded
        } else {
            guard let loaded = try await model(for: .textBackbone, unit: unit) else {
                return nil
            }
            textModel = loaded

            // Derive supported sequence lengths directly from the loaded MLModel description
            // so fixed-shape (e.g. [1, 512, 513]) and enumerated-shape bundles both match exactly.
            let allowedBuckets: [Int]
            if let constraint = textModel.modelDescription.inputDescriptionsByName["packed_input"]?.multiArrayConstraint {
                switch constraint.shapeConstraint.type {
                case .enumerated:
                    let parsed = constraint.shapeConstraint.enumeratedShapes
                        .compactMap { $0.count >= 2 ? $0[1].intValue : nil }
                        .filter { $0 > 0 }
                    allowedBuckets = parsed.isEmpty ? Self.supportedTextSequenceBuckets : Array(Set(parsed)).sorted()
                case .range:
                    if constraint.shapeConstraint.sizeRangeForDimension.count >= 2 {
                        let r = constraint.shapeConstraint.sizeRangeForDimension[1].rangeValue
                        let lo = max(1, r.location)
                        let hi = r.length > 0 ? (r.location + r.length - 1) : (Self.supportedTextSequenceBuckets.max() ?? 1024)
                        let target = min(hi, max(lo, tokenIDs.count))
                        allowedBuckets = [target]
                    } else {
                        allowedBuckets = Self.supportedTextSequenceBuckets
                    }
                default:
                    if constraint.shape.count >= 2, constraint.shape[1].intValue > 0 {
                        allowedBuckets = [constraint.shape[1].intValue]
                    } else {
                        allowedBuckets = Self.supportedTextSequenceBuckets
                    }
                }
            } else {
                allowedBuckets = Self.supportedTextSequenceBuckets
            }

            guard let chosenBucket = allowedBuckets.first(where: { tokenIDs.count <= $0 }) else {
                return nil
            }
            bucketLen = chosenBucket
        }

        let packedWidth = Self.hiddenSize + 1 // 512 embeds + 1 attention_mask
        let packedShape: [NSNumber] = [1, NSNumber(value: bucketLen), NSNumber(value: packedWidth)]
        let packedArray = try MLMultiArray(shape: packedShape, dataType: .float32)

        let totalPackedFloats = bucketLen * packedWidth
        let packedPtr = packedArray.dataPointer.bindMemory(to: Float.self, capacity: totalPackedFloats)
        packedPtr.initialize(repeating: 0, count: totalPackedFloats)

        let rowBytes = Self.hiddenSize * MemoryLayout<UInt16>.size
        var softCursor = 0
        let totalSoftRows = (softTokens?.count ?? 0) / Self.hiddenSize

        tokData.withUnsafeBytes { rawTokBuffer in
            guard let fp16Base = rawTokBuffer.baseAddress?.assumingMemoryBound(to: Float16.self) else {
                return
            }
            let maxVocab = rawTokBuffer.count / rowBytes
            for (pos, tokID) in tokenIDs.enumerated() {
                let dstRow = packedPtr.advanced(by: pos * packedWidth)
                dstRow[Self.hiddenSize] = 1.0 // attention_mask = 1.0
                if softTokenIDs.contains(tokID), let softTokens, softCursor < totalSoftRows {
                    let srcOffset = softCursor * Self.hiddenSize
                    for d in 0..<Self.hiddenSize {
                        dstRow[d] = softTokens[srcOffset + d]
                    }
                    softCursor += 1
                } else if tokID >= 0 && tokID < maxVocab {
                    let srcRow = fp16Base.advanced(by: tokID * Self.hiddenSize)
                    for d in 0..<Self.hiddenSize {
                        dstRow[d] = Float(srcRow[d]) * Self.embeddingScale
                    }
                }
            }
        }

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "packed_input": packedArray
        ])
        let outFeatures = try Self.runSyncPrediction(model: textModel, provider: provider)
        guard let outArray = outFeatures.featureValue(for: "embedding")?.multiArrayValue else {
            return nil
        }
        let rawVec = Self.extractFloatArray(from: outArray)
        return try Matryoshka.validatedProject(rawVec, dimensions: dimensions)
    }

    nonisolated private static func runSyncPrediction(
        model: MLModel,
        provider: MLDictionaryFeatureProvider
    ) throws -> any MLFeatureProvider {
        try model.prediction(from: provider)
    }

    private static func extractFloatArray(from multiArray: MLMultiArray) -> [Float] {
        let count = multiArray.count
        guard count > 0 else { return [] }
        switch multiArray.dataType {
        case .float32:
            let ptr = multiArray.dataPointer.bindMemory(to: Float.self, capacity: count)
            return Array(UnsafeBufferPointer(start: ptr, count: count))
        case .float16:
            let ptr = multiArray.dataPointer.bindMemory(to: Float16.self, capacity: count)
            var out = [Float](repeating: 0, count: count)
            for i in 0..<count {
                out[i] = Float(ptr[i])
            }
            return out
        default:
            return (0..<count).map { multiArray[$0].floatValue }
        }
    }
}
