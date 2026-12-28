import CryptoKit
import Foundation
import HeylookCore
import HeylookEmbeddings

#if canImport(CoreImage)
import CoreImage
#endif

#if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM)
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Tokenizers
#endif

#if canImport(MLXVLM)
import MLXVLM
#endif

#if canImport(MLXGuidedGeneration)
import MLXGuidedGeneration
#endif

/// Tier 1 Provider: In-process MLX Swift (`mlx-swift` + `mlx-swift-lm`) with multi-branch `APCSnapshotCache`,
/// bounded LRU `VisionFeatureCache`, lossless Leviathan MTP rejection sampling (`Gemma4Specialization`),
/// GPU closing-thinking token injection, `chat_template.heylook.jinja` VLM/LLM parity, `response_format`
/// validation, and live processor `planImages` / `renderPromptPreview`.
public actor MLXSwiftProvider: InferenceProvider {
    public struct KVCacheSessionState: Sendable, Equatable {
        public var activeTurnCount: Int
        public var cachedTokenCount: Int
        public var sliceTruncations: Int
        public var speculativeDrafterPath: String?
        public var speculativeMode: String?
        public var isHybridNonTrimmable: Bool

        public init(
            activeTurnCount: Int = 0,
            cachedTokenCount: Int = 0,
            sliceTruncations: Int = 0,
            speculativeDrafterPath: String? = nil,
            speculativeMode: String? = nil,
            isHybridNonTrimmable: Bool = false
        ) {
            self.activeTurnCount = activeTurnCount
            self.cachedTokenCount = cachedTokenCount
            self.sliceTruncations = sliceTruncations
            self.speculativeDrafterPath = speculativeDrafterPath
            self.speculativeMode = speculativeMode
            self.isHybridNonTrimmable = isHybridNonTrimmable
        }
    }

    public nonisolated let modelID: String
    public nonisolated let providerKind: EngineProviderKind = .mlx
    private let tokenCounter: (@Sendable (String) -> Int)?
    private var templateInfo: ModelTemplateInfo
    private var descriptionState: EngineDescription
    private var kvSession = KVCacheSessionState()
    private var unloadCount: Int = 0
    private var lastContextUsed: Int?
    private var checkpointSignature: CheckpointSignature
    private var specialization: any ModelSpecialization
    private var isDiffusionCheckpoint: Bool = false

    #if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(Tokenizers)
    private final class MLXRuntimeBox: @unchecked Sendable {
        private let lock = NSLock()
        let apcCache = APCSnapshotCache()
        let visionCache = VisionFeatureCache()
        var mtpDrafter: (any MTPDrafterModel)?
        var draftLanguageModel: (any LanguageModel)?
        var didAttemptDrafterLoad: Bool = false
        #if canImport(MLXGuidedGeneration)
        var grammarTokenizer: GrammarTokenizer?
        var closingBias: MLXArray?
        var whitespaceBias: MLXArray?
        var whitespaceTokenIDs: Set<Int> = []
        var constraintTemplates: [String: GrammarConstraint] = [:]
        var constraintOrder: [String] = []
        let maxConstraintTemplates: Int = 16
        #endif

        #if canImport(MLX)
        private static let hardwareCacheLimitToken: Void = {
            let workingSetGB = RAMFitCalculator.liveMemorySnapshot().workingSetGB
            if workingSetGB >= 64.0 {
                MLX.Memory.cacheLimit = 32 * 1024 * 1024 * 1024
            } else if workingSetGB >= 16.0 {
                MLX.Memory.cacheLimit = 4 * 1024 * 1024 * 1024
            } else {
                MLX.Memory.cacheLimit = 512 * 1024 * 1024
            }
        }()

        static func configureHardwareBufferCacheLimitIfNeeded() {
            _ = hardwareCacheLimitToken
        }
        #endif

        func withLock<T>(_ body: () throws -> T) rethrows -> T {
            lock.lock()
            defer { lock.unlock() }
            return try body()
        }
    }
    private var loadedContainer: ModelContainer?
    private var loadedTokenizer: (any MLXLMCommon.Tokenizer)?
    private let runtimeBox = MLXRuntimeBox()
    #endif

    private var effectiveTokenCounter: (@Sendable (String) -> Int)? {
        if let tokenCounter {
            return tokenCounter
        }
        #if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(Tokenizers)
        if let tok = loadedTokenizer {
            return { text in
                max(1, tok.encode(text: text).count)
            }
        }
        #endif
        return nil
    }

    public init(
        description: EngineDescription,
        tokenCounter: (@Sendable (String) -> Int)? = nil
    ) {
        self.modelID = description.modelID
        self.descriptionState = description
        self.tokenCounter = tokenCounter

        let dirURL = URL(fileURLWithPath: description.modelPath)
        self.templateInfo = ModelTemplateInfo.inspect(
            modelDirectory: dirURL,
            modelID: description.modelID
        )
        let sidecar = HeylookConfig.loadSidecar(in: dirURL)
        let discoveredDrafter = HeylookConfig.discoverDrafter(
            in: dirURL,
            provider: .mlx,
            sidecar: sidecar
        )
        let drafterURL = discoveredDrafter.draftModelPath.map { URL(fileURLWithPath: $0) }
        let sig = CheckpointSignature.inspect(modelDirectoryOrFile: dirURL, drafterDirectory: drafterURL)
        self.checkpointSignature = sig
        self.specialization = ModelSpecializationRegistry.resolve(for: sig)
        self.isDiffusionCheckpoint = Self.detectDiffusionCheckpoint(in: dirURL)

        if discoveredDrafter.draftModelPath != nil || discoveredDrafter.specType != nil {
            self.kvSession = KVCacheSessionState(
                speculativeDrafterPath: discoveredDrafter.draftModelPath,
                speculativeMode: discoveredDrafter.specType ?? "draft-mtp",
                isHybridNonTrimmable: sig.isHybridRecurrentOrSWA
            )
        } else {
            self.kvSession = KVCacheSessionState(
                isHybridNonTrimmable: sig.isHybridRecurrentOrSWA
            )
        }
    }

    public func describe() async -> EngineDescription {
        descriptionState
    }

    public func isPrefixCacheWarm() -> Bool {
        #if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(Tokenizers)
        return !runtimeBox.apcCache.isEmpty
        #else
        return false
        #endif
    }

    public func kvSessionState() -> KVCacheSessionState {
        kvSession
    }

    public func totalUnloadCount() -> Int {
        unloadCount
    }

    public func observedContractState() async -> ObservedContractState {
        let hasLiveSpec: Bool
        #if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(Tokenizers)
        hasLiveSpec = runtimeBox.withLock {
            runtimeBox.mtpDrafter != nil || runtimeBox.draftLanguageModel != nil
        }
        #else
        hasLiveSpec = false
        #endif
        let runningCtx = descriptionState.isLoaded ? descriptionState.contextSize.value : nil
        return ObservedContractState(
            runningContextLength: runningCtx,
            loadedTemplateText: nil,
            runtimeCaps: nil,
            speculativeInForce: descriptionState.isLoaded ? hasLiveSpec : nil,
            isPrefixCacheWarm: isPrefixCacheWarm(),
            contextUsed: lastContextUsed
        )
    }

    private static func mistralConsolidatedCheckpointError(modelID: String, dirURL: URL) -> ProviderExecutionError? {
        let fm = FileManager.default
        let hasHFConfig = fm.fileExists(atPath: dirURL.appendingPathComponent("config.json").path)
        let hasParams = fm.fileExists(atPath: dirURL.appendingPathComponent("params.json").path)
        let hasTekken = fm.fileExists(atPath: dirURL.appendingPathComponent("tekken.json").path)
        guard !hasHFConfig && (hasParams || hasTekken) else { return nil }
        return .runtimeUnavailable(
            modelID: modelID,
            detail: "Mistral consolidated checkpoint layout (params.json / tekken.json) is not yet supported by upstream mlx-swift-lm; serve via Python heylookitsanllm (RemoteHeylookProvider) or convert to HuggingFace config.json + tokenizer.json."
        )
    }

    public func preload() async throws {
        let dirURL = URL(fileURLWithPath: descriptionState.modelPath)
        if let err = Self.mistralConsolidatedCheckpointError(modelID: modelID, dirURL: dirURL) {
            throw err
        }
        #if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(Tokenizers)
        if Self.hasSafetensorsWeights(at: descriptionState.modelPath) {
            _ = try await ensureContainerLoaded()
            return
        }
        #endif
        if Self.hasSafetensorsWeights(at: descriptionState.modelPath) {
            throw ProviderExecutionError.runtimeUnavailable(
                modelID: modelID,
                detail: "MLX Swift runtime is not linked in this build; build with ./scripts/build_native.sh"
            )
        }
        throw ProviderExecutionError.checkpointNotFound(
            modelID: modelID,
            path: descriptionState.modelPath
        )
    }

    public func clearCache() async -> Bool {
        kvSession.activeTurnCount = 0
        kvSession.cachedTokenCount = 0
        kvSession.sliceTruncations = 0
        lastContextUsed = nil
        #if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(Tokenizers)
        let hadMLXState = loadedContainer != nil
            || !runtimeBox.apcCache.isEmpty
            || runtimeBox.withLock { runtimeBox.mtpDrafter != nil || runtimeBox.draftLanguageModel != nil }
        runtimeBox.apcCache.reset()
        runtimeBox.visionCache.clear()
        if hadMLXState {
            MLX.Memory.clearCache()
        }
        #endif
        return true
    }

    public func unload() async {
        unloadCount += 1
        _ = await clearCache()
        descriptionState.isLoaded = false
        #if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(Tokenizers)
        loadedContainer = nil
        loadedTokenizer = nil
        runtimeBox.withLock {
            runtimeBox.mtpDrafter = nil
            runtimeBox.draftLanguageModel = nil
            runtimeBox.didAttemptDrafterLoad = false
            #if canImport(MLXGuidedGeneration)
            runtimeBox.grammarTokenizer = nil
            runtimeBox.closingBias = nil
            runtimeBox.whitespaceBias = nil
            runtimeBox.whitespaceTokenIDs = []
            runtimeBox.constraintTemplates.removeAll()
            runtimeBox.constraintOrder.removeAll()
            #endif
        }
        #endif
    }

    public func renderPromptPreview(request: MessagesRequest) async throws -> PromptPreviewResult {
        let dirURL = URL(fileURLWithPath: descriptionState.modelPath)
        if let err = Self.mistralConsolidatedCheckpointError(modelID: modelID, dirURL: dirURL) {
            throw err
        }
        let sidecar = HeylookConfig.loadSidecar(in: dirURL)
        let enableThinking = ModelSpecializationRegistry.resolveThinkingEnabled(
            requestThinking: request.thinking,
            sidecarThinking: sidecar?.supportsThinking,
            modelCapable: descriptionState.supportsThinking.value
        )
        let isContinuation = Self.resolveContinuationFlag(for: request)
        let previewThinkingDepth: String?
        if let explicitReqDepth = request.thinkingDepth, !explicitReqDepth.isEmpty {
            previewThinkingDepth = explicitReqDepth
        } else if !enableThinking, let offDepth = templateInfo.thinkingControls.depthOffValues.first {
            previewThinkingDepth = offDepth
        } else {
            previewThinkingDepth = nil
        }
        let rendered = try HeylookConfig.renderPromptDetailed(
            in: dirURL,
            system: request.system,
            turns: request.messages,
            thinkingEnabled: enableThinking,
            thinkingDepth: previewThinkingDepth,
            continuation: isContinuation,
            modelSupportsVision: descriptionState.supportsVision.value,
            modelSupportsAudio: descriptionState.supportsAudio.value
        )
        #if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(Tokenizers)
        if let tok = loadedTokenizer {
            let ids = tok.encode(text: rendered.prompt, addSpecialTokens: false)
            return PromptPreviewResult(
                prompt: rendered.prompt,
                tokenCount: ids.count,
                tokens: ids,
                templateSource: rendered.source,
                chatTemplateCaps: nil
            )
        }
        #endif
        return PromptPreviewResult(
            prompt: rendered.prompt,
            tokenCount: nil,
            tokens: nil,
            templateSource: rendered.source,
            chatTemplateCaps: nil
        )
    }

    public func planImages(sizes: [[Int]]) async throws -> ImagePlanResult {
        try ModelSpecializationRegistry.validateImagePlanSizes(sizes)
        guard descriptionState.supportsVision.value else {
            throw ProviderExecutionError.invalidRequest(
                detail: "\(modelID) is served as text; it takes no images"
            )
        }
        #if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(Tokenizers) && canImport(CoreImage)
        let container = try await ensureContainerLoaded()
        let dirURL = URL(fileURLWithPath: descriptionState.modelPath)
        let sidecar = HeylookConfig.loadSidecar(in: dirURL)
        let maxImgTokens = sidecar?.imageMaxTokens
        let visionGeom = specialization.visionGeometry(for: checkpointSignature)

        let rows: [ImagePlanRow] = try await container.perform { context in
            let textInput = UserInput(chat: [.user("x")])
            let baseTokens = try await context.processor.prepare(input: textInput).text.tokens.size
            var out: [ImagePlanRow] = []
            out.reserveCapacity(sizes.count)
            for pair in sizes {
                let w = pair[0]
                let h = pair[1]
                let synthetic = Self.makeSyntheticCIImage(width: w, height: h)
                let resized = Self.resizeCIImageIfNeeded(
                    synthetic,
                    maxTokens: maxImgTokens,
                    alignmentMultiplePx: visionGeom?.alignmentMultiplePx ?? 28
                )
                let imgInput = UserInput(chat: [.user("x", images: [.ciImage(resized)])])
                let prepared = try await context.processor.prepare(input: imgInput)
                let totalTokens = prepared.text.tokens.size
                let targetDims: [Int]?
                if let frame = prepared.image?.frames?.first {
                    targetDims = [frame.w, frame.h]
                } else if let pixels = prepared.image?.pixels, pixels.ndim >= 4 {
                    targetDims = [pixels.dim(-1), pixels.dim(-2)]
                } else {
                    targetDims = [Int(resized.extent.width.rounded()), Int(resized.extent.height.rounded())]
                }
                out.append(ImagePlanRow(size: [w, h], tokens: max(0, totalTokens - baseTokens), target: targetDims))
            }
            return out
        }
        return ImagePlanResult(
            engine: "mlx",
            images: rows,
            source: "live processor"
        )
        #else
        throw ProviderExecutionError.runtimeUnavailable(
            modelID: modelID,
            detail: "MLX Vision runtime is unavailable in this build."
        )
        #endif
    }

    public func generate(
        requestID: String,
        request: MessagesRequest,
        effectiveSampling: SamplerSettings,
        registry: RequestRegistry
    ) -> AsyncThrowingStream<GenerationChunk, Error> {
        let dirURL = URL(fileURLWithPath: descriptionState.modelPath)
        if let err = Self.mistralConsolidatedCheckpointError(modelID: modelID, dirURL: dirURL) {
            return AsyncThrowingStream { $0.finish(throwing: err) }
        }
        self.templateInfo = ModelTemplateInfo.inspect(modelDirectory: dirURL, modelID: modelID)
        let sidecar = HeylookConfig.loadSidecar(in: dirURL)

        let hasAudioAttachment = request.messages.contains {
            $0.attachments.contains { $0.kind == "audio" }
        }
        if hasAudioAttachment && !descriptionState.supportsAudio.value {
            let err = ProviderExecutionError.invalidRequest(
                detail: "Model '\(modelID)' is served by the MLX provider and does not support audio input."
            )
            return AsyncThrowingStream { $0.finish(throwing: err) }
        }
        let hasImageAttachment = request.messages.contains {
            $0.attachments.contains { $0.kind == "image" }
        }
        if hasImageAttachment && !descriptionState.supportsVision.value {
            let err = ProviderExecutionError.invalidRequest(
                detail: "Model '\(modelID)' is text-only and cannot process image attachments."
            )
            return AsyncThrowingStream { $0.finish(throwing: err) }
        }

        // Non-user image roles guard (matching mlx_provider.py)
        if hasImageAttachment {
            let badRoles = request.messages.filter { turn in
                turn.role.lowercased() != "user" && turn.attachments.contains { $0.kind == "image" }
            }.map(\.role)
            if !badRoles.isEmpty {
                let err = ProviderExecutionError.invalidRequest(
                    detail: "MLX provider places images only on user turns (unsupported on role(s): \(Set(badRoles).sorted().joined(separator: ", ")))."
                )
                return AsyncThrowingStream { $0.finish(throwing: err) }
            }
        }

        let isContinuation = Self.resolveContinuationFlag(for: request)
        if isContinuation && isDiffusionCheckpoint {
            let err = ProviderExecutionError.invalidRequest(
                detail: "continue_final_message is not supported on diffusion models."
            )
            return AsyncThrowingStream { $0.finish(throwing: err) }
        }

        // Honor response_format rejections (400): Harmony / channel-hop / diffusion / continuation
        let structuredSchemaJSON: String?
        do {
            structuredSchemaJSON = try Self.resolveStructuredSchemaJSON(for: request.responseFormat)
        } catch {
            return AsyncThrowingStream { $0.finish(throwing: error) }
        }
        if structuredSchemaJSON != nil {
            if isDiffusionCheckpoint {
                let err = ProviderExecutionError.invalidRequest(
                    detail: "response_format is not supported for diffusion models."
                )
                return AsyncThrowingStream { $0.finish(throwing: err) }
            }
            if templateInfo.reasoningFormat == .harmonyChannel
                || templateInfo.reasoningFormat == .recipientChannel
                || templateInfo.reasoningFormat == .messageFrame {
                let err = ProviderExecutionError.invalidRequest(
                    detail: "response_format is not supported for channel-hop models ('\(templateInfo.reasoningFormat.wireIdentifier)')."
                )
                return AsyncThrowingStream { $0.finish(throwing: err) }
            }
            if isContinuation {
                let err = ProviderExecutionError.invalidRequest(
                    detail: "response_format cannot be combined with a continuation request."
                )
                return AsyncThrowingStream { $0.finish(throwing: err) }
            }
            if templateInfo.thinkingControls.supportsThinking && !templateInfo.thinkingControls.canDisableThinking {
                let err = ProviderExecutionError.invalidRequest(
                    detail: "response_format cannot be used with a chat template whose thinking block cannot be disabled."
                )
                return AsyncThrowingStream { $0.finish(throwing: err) }
            }
        }

        let placement = descriptionState.computePlacement.value
        let cacheReport = CacheReport(
            promptTokens: 0,
            cachedTokens: 0,
            processedTokens: 0,
            outcome: .miss,
            cause: "cold"
        )

        let rawEnableThinking = ModelSpecializationRegistry.resolveThinkingEnabled(
            requestThinking: effectiveSampling.thinking ?? request.thinking,
            sidecarThinking: sidecar?.supportsThinking,
            modelCapable: descriptionState.supportsThinking.value
        )
        let enableThinking = (structuredSchemaJSON != nil) ? false : rawEnableThinking
        let resolvedStops = effectiveSampling.stopSequences ?? request.stopSequences ?? []

        #if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(Tokenizers)
        if Self.hasSafetensorsWeights(at: descriptionState.modelPath) {
            return generateWithMLXContainer(
                requestID: requestID,
                request: request,
                effectiveSampling: effectiveSampling,
                cacheReport: cacheReport,
                enableThinking: enableThinking,
                isContinuation: isContinuation,
                structuredSchemaJSON: structuredSchemaJSON,
                stopSequences: resolvedStops,
                placement: placement,
                registry: registry
            )
        }
        #endif

        let missingError: ProviderExecutionError = Self.hasSafetensorsWeights(at: descriptionState.modelPath)
            ? .runtimeUnavailable(
                modelID: modelID,
                detail: "MLX Swift runtime is not linked in this build; build with ./scripts/build_native.sh"
            )
            : .checkpointNotFound(
                modelID: modelID,
                path: descriptionState.modelPath
            )
        return AsyncThrowingStream { continuation in
            continuation.finish(throwing: missingError)
        }
    }

    /// Resolves a `ResponseFormat` into a UTF-8 JSON Schema string for `MLXGuidedGeneration`,
    /// returning `nil` for absent or `"text"` formats and throwing `invalidRequest` on invalid specs.
    public static func resolveStructuredSchemaJSON(for responseFormat: ResponseFormat?) throws -> String? {
        guard let rf = responseFormat, rf.type != "text" else {
            return nil
        }
        switch rf.type {
        case "json_object":
            if case .object = rf.schema, let schema = rf.schema {
                let data = try JSONSerialization.data(withJSONObject: schema.toFoundationObject(), options: [.sortedKeys])
                return String(data: data, encoding: .utf8) ?? #"{"type":"object"}"#
            }
            return #"{"type":"object"}"#
        case "json_schema":
            guard let schema = rf.jsonSchema?.schema, case .object = schema else {
                throw ProviderExecutionError.invalidRequest(
                    detail: #"response_format type "json_schema" needs non-null json_schema.schema"#
                )
            }
            let data = try JSONSerialization.data(withJSONObject: schema.toFoundationObject(), options: [.sortedKeys])
            guard let text = String(data: data, encoding: .utf8) else {
                throw ProviderExecutionError.invalidRequest(
                    detail: #"response_format json_schema.schema could not be encoded as UTF-8 JSON"#
                )
            }
            return text
        default:
            throw ProviderExecutionError.invalidRequest(
                detail: "Unsupported response_format.type '\(rf.type)'"
            )
        }
    }

    private static func resolveContinuationFlag(for request: MessagesRequest) -> Bool {
        if let meta = request.metadata?["continue_final_message"]?.lowercased() {
            return meta == "true" || meta == "1" || meta == "yes"
        }
        return request.messages.last?.role.lowercased() == "assistant"
    }

    private static func resolveStartsInThinking(
        request: MessagesRequest,
        enableThinking: Bool,
        isContinuation: Bool,
        templateInfo: ModelTemplateInfo
    ) -> Bool {
        guard enableThinking else { return false }
        if isContinuation, let last = request.messages.last {
            let hasThinking = !(last.thinking?.isEmpty ?? true)
            let emptyContent = last.content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            if hasThinking && emptyContent {
                return true
            }
            if last.role.lowercased() == "user" {
                return false
            }
        }
        return templateInfo.reasoningFormat.prefillsThinking
    }

    private static func detectDiffusionCheckpoint(in dirURL: URL) -> Bool {
        guard let data = try? Data(contentsOf: dirURL.appendingPathComponent("config.json")),
              let raw = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let mt = (raw["model_type"] as? String)?.lowercased() else {
            return false
        }
        return mt.contains("diffusion") || mt.contains("llada") || mt.contains("dream")
    }

    private func recordAssistantTurn(_ reply: String, usedTokens: Int? = nil) {
        if let usedTokens {
            lastContextUsed = usedTokens
        }
    }

    private static func hasSafetensorsWeights(at path: String) -> Bool {
        let url = URL(fileURLWithPath: path)
        guard let items = try? FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: nil) else {
            return false
        }
        return items.contains { $0.pathExtension.lowercased() == "safetensors" }
    }

    #if canImport(CoreImage)
    private static func makeSyntheticCIImage(width: Int, height: Int) -> CIImage {
        CIImage(color: CIColor(red: 0.5, green: 0.5, blue: 0.5, alpha: 1.0))
            .cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
    }

    /// Resizes `image` with Lanczos scaling when pixel count exceeds `maxTokens * (alignmentMultiplePx)^2`,
    /// defaulting to `28px` (14 * 2) for Qwen or `48px` (16 * 3) from `Gemma4Specialization`.
    public static func resizeCIImageIfNeeded(
        _ image: CIImage,
        maxTokens: Int?,
        patchSize: Int = 14,
        spatialMerge: Int = 2
    ) -> CIImage {
        resizeCIImageIfNeeded(image, maxTokens: maxTokens, alignmentMultiplePx: max(1, patchSize * spatialMerge))
    }

    public static func resizeCIImageIfNeeded(
        _ image: CIImage,
        maxTokens: Int?,
        alignmentMultiplePx: Int
    ) -> CIImage {
        guard let maxTokens, maxTokens > 0 else { return image }
        let width = image.extent.width
        let height = image.extent.height
        guard width > 0 && height > 0 else { return image }
        let cellSide = Double(max(1, alignmentMultiplePx))
        let maxPixels = Double(maxTokens) * cellSide * cellSide
        let currentPixels = Double(width * height)
        guard currentPixels > maxPixels else { return image }
        let scale = (maxPixels / currentPixels).squareRoot()
        guard scale > 0.01 && scale < 0.999 else { return image }
        if let filter = CIFilter(name: "CILanczosScaleTransform") {
            filter.setValue(image, forKey: kCIInputImageKey)
            filter.setValue(scale, forKey: kCIInputScaleKey)
            filter.setValue(1.0, forKey: kCIInputAspectRatioKey)
            if let out = filter.outputImage {
                return out
            }
        }
        return image.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
    }
    #endif

    #if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(Tokenizers)
    /// Slices `LMInput.Text` along its sequence dimension for both 1D `[T]` text inputs
    /// and 2D `[1, T]` VLM processor outputs so Turn 2 APC hits never collapse axis 0.
    static func slicePromptText(_ text: LMInput.Text, from offset: Int) -> LMInput.Text {
        guard offset > 0 else { return text }
        if text.tokens.ndim == 2 {
            let slicedTokens = text.tokens[0..., offset...]
            let slicedMask = text.mask.map { $0.ndim >= 2 ? $0[0..., offset...] : $0[offset...] }
            return LMInput.Text(tokens: slicedTokens, mask: slicedMask)
        }
        return text[offset...]
    }

    /// Computes the sequence offset across mixed KV and recurrent caches.
    /// `MambaCache` (and other `ArraysCache` subclasses) do not track sequence position in `.offset`
    /// (it stays `0`), so taking `.min()` across all layers would zero out hybrid APC snapshots.
    internal static func sequenceCacheOffset(_ caches: [any KVCache]) -> Int {
        let kvOffsets = caches.compactMap { cache -> Int? in
            if cache is ArraysCache { return nil }
            return cache.offset
        }
        if let minKV = kvOffsets.min() {
            return minKV
        }
        return caches.map(\.offset).max() ?? 0
    }

    private func updateObservedKVState(cachedTokens: Int, sliceTruncated: Bool, isHybrid: Bool) {
        kvSession.cachedTokenCount = cachedTokens
        if sliceTruncated {
            kvSession.sliceTruncations += 1
        }
        kvSession.isHybridNonTrimmable = isHybrid
    }

    private func ensureContainerLoaded() async throws -> ModelContainer {
        if let loadedContainer {
            return loadedContainer
        }
        let dirURL = URL(fileURLWithPath: descriptionState.modelPath)
        if let err = Self.mistralConsolidatedCheckpointError(modelID: modelID, dirURL: dirURL) {
            throw err
        }
        MLXRuntimeBox.configureHardwareBufferCacheLimitIfNeeded()
        let loader: any TokenizerLoader = HeylookTransformersTokenizerLoader()
        let modelConfig = ModelConfiguration(
            directory: dirURL,
            extraEOSTokens: [],
            eosTokenIds: Set(self.templateInfo.eosTokenIDs),
            reasoningConfig: nil
        )
        let resolvedConfig = modelConfig.resolved(
            modelDirectory: dirURL,
            tokenizerDirectory: dirURL
        )
        let container: ModelContainer
        #if canImport(MLXVLM)
        if descriptionState.supportsVision.value {
            do {
                let ctx = try await VLMModelFactory.shared._load(
                    configuration: resolvedConfig,
                    tokenizerLoader: loader
                )
                container = VLMModelFactory.shared._wrap(ctx)
            } catch {
                let ctx = try await LLMModelFactory.shared._load(
                    configuration: resolvedConfig,
                    tokenizerLoader: loader
                )
                container = LLMModelFactory.shared._wrap(ctx)
                descriptionState.supportsVision = ProvenanceField(
                    value: false,
                    provenance: .observed,
                    effect: .reload
                )
            }
        } else {
            let ctx = try await LLMModelFactory.shared._load(
                configuration: resolvedConfig,
                tokenizerLoader: loader
            )
            container = LLMModelFactory.shared._wrap(ctx)
        }
        #else
        let ctx = try await LLMModelFactory.shared._load(
            configuration: resolvedConfig,
            tokenizerLoader: loader
        )
        container = LLMModelFactory.shared._wrap(ctx)
        #endif
        loadedContainer = container
        loadedTokenizer = await container.tokenizer
        descriptionState.isLoaded = true
        await ensureSpeculativeDrafterLoadedIfAvailable(loader: loader)
        return container
    }

    private func ensureSpeculativeDrafterLoadedIfAvailable(loader: any TokenizerLoader) async {
        let shouldAttempt = runtimeBox.withLock {
            if runtimeBox.didAttemptDrafterLoad { return false }
            runtimeBox.didAttemptDrafterLoad = true
            return true
        }
        guard shouldAttempt else { return }
        guard let drafterPath = kvSession.speculativeDrafterPath,
              !drafterPath.isEmpty,
              Self.hasSafetensorsWeights(at: drafterPath)
        else { return }

        let drafterDir = URL(fileURLWithPath: drafterPath)
        let drafterCfg = ModelConfiguration(directory: drafterDir)
            .resolved(modelDirectory: drafterDir, tokenizerDirectory: drafterDir)
        let mode = kvSession.speculativeMode ?? "draft-mtp"

        if mode == "draft-mtp" {
            if descriptionState.supportsVision.value,
               let vlmMTP = try? await MTPDrafterModelFactory.visionLanguage._load(
                   configuration: drafterCfg,
                   tokenizerLoader: loader
               ) {
                runtimeBox.withLock { runtimeBox.mtpDrafter = vlmMTP.model }
                return
            }
            if let llmMTP = try? await MTPDrafterModelFactory.shared._load(
                configuration: drafterCfg,
                tokenizerLoader: loader
            ) {
                runtimeBox.withLock { runtimeBox.mtpDrafter = llmMTP.model }
                return
            }
        }
        if drafterDir.standardizedFileURL.path != URL(fileURLWithPath: descriptionState.modelPath).standardizedFileURL.path,
           let draftCtx = try? await LLMModelFactory.shared._load(
               configuration: drafterCfg,
               tokenizerLoader: loader
           ) {
            runtimeBox.withLock { runtimeBox.draftLanguageModel = draftCtx.model }
            if kvSession.speculativeMode == nil {
                kvSession.speculativeMode = "draft-model"
            }
        }
    }

    private func generateWithMLXContainer(
        requestID: String,
        request: MessagesRequest,
        effectiveSampling: SamplerSettings,
        cacheReport: CacheReport,
        enableThinking: Bool,
        isContinuation: Bool,
        structuredSchemaJSON: String?,
        stopSequences: [String],
        placement: ComputePlacement,
        registry: RequestRegistry
    ) -> AsyncThrowingStream<GenerationChunk, Error> {
        let activeTemplate = self.templateInfo
        let box = self.runtimeBox
        let sig = self.checkpointSignature
        let spec = self.specialization
        let modelDirURL = URL(fileURLWithPath: self.descriptionState.modelPath)
        let startsInThinking = Self.resolveStartsInThinking(
            request: request,
            enableThinking: enableThinking,
            isContinuation: isContinuation,
            templateInfo: activeTemplate
        )

        return StreamingPipeline.transformEventStream(
            requestID: requestID,
            cacheReport: cacheReport,
            defaultSpeculativeReport: nil,
            startsInThinking: startsInThinking,
            reasoningFormat: activeTemplate.reasoningFormat,
            thinkingEnabled: enableThinking,
            strippableSpecialTokens: Array(activeTemplate.strippableSpecialTokens),
            stopSequences: stopSequences,
            maxTokens: effectiveSampling.maxTokens,
            thinkingBudget: effectiveSampling.thinkingBudget,
            computePlacement: placement,
            registry: registry,
            onComplete: { [weak self] reply in
                await self?.recordAssistantTurn(reply)
            }
        ) { [weak self] eventCont in
            guard let self else { return }
            let container = try await self.ensureContainerLoaded()
            let sidecar = HeylookConfig.loadSidecar(in: modelDirURL)
            let maxImgTokens = sidecar?.imageMaxTokens
            let visionGeom = spec.visionGeometry(for: sig)
            let alignmentPx = visionGeom?.alignmentMultiplePx ?? 28

            var genParamsDraft = GenerateParameters(
                maxTokens: effectiveSampling.maxTokens ?? SamplerCascade.defaultMaxTokens,
                temperature: Float(effectiveSampling.temperature ?? SamplerCascade.fallbackTemperature),
                topP: Float(effectiveSampling.topP ?? SamplerCascade.fallbackTopP)
            )
            genParamsDraft.topK = effectiveSampling.topK ?? 0
            genParamsDraft.minP = Float(effectiveSampling.minP ?? 0)
            if let seed = effectiveSampling.seed {
                genParamsDraft.seed = UInt64(bitPattern: Int64(seed))
            }
            if let repPen = effectiveSampling.repetitionPenalty {
                genParamsDraft.repetitionPenalty = Float(repPen)
            }
            genParamsDraft.repetitionContextSize = effectiveSampling.repetitionContextSize ?? 64
            if let presPen = effectiveSampling.presencePenalty {
                genParamsDraft.presencePenalty = Float(presPen)
            }
            let liveMem = RAMFitCalculator.liveMemorySnapshot()
            if let step = sidecar?.prefillStepSize, step > 0 {
                genParamsDraft.prefill.stepSize = step
            } else if liveMem.workingSetGB >= 64.0 {
                genParamsDraft.prefill.stepSize = 2048
            }
            if let kvBits = sidecar?.kvBits, (kvBits == 4 || kvBits == 8) {
                genParamsDraft.kvBits = kvBits
            }
            if case .int(let explicitMaxKV) = sidecar?.extraConfig["max_kv_size"], explicitMaxKV > 0 {
                genParamsDraft.maxKVSize = explicitMaxKV
            }
            genParamsDraft.prefill.progress = { processed, total in
                eventCont.yield(.progress(processed: processed, total: total))
            }
            let genParams = genParamsDraft
            let kvConfigKey = "kv\(genParams.kvBits ?? 0)_max\(genParams.maxKVSize ?? 0)"
            let configuredBlockSize = max(2, sidecar?.draftBlockSize ?? 4)
            let configuredCtxLimit: Int?
            if let sidecarCtx = sidecar?.ctxSize {
                configuredCtxLimit = sidecarCtx
            } else {
                let descCtx = await self.descriptionState.contextSize
                configuredCtxLimit = (descCtx.provenance == .configured) ? descCtx.value : nil
            }

            let resolvedThinkingDepth: String?
            if let explicitReqDepth = request.thinkingDepth, !explicitReqDepth.isEmpty {
                resolvedThinkingDepth = explicitReqDepth
            } else if !enableThinking, let offDepth = activeTemplate.thinkingControls.depthOffValues.first {
                resolvedThinkingDepth = offDepth
            } else {
                resolvedThinkingDepth = effectiveSampling.thinkingDepth
            }
            let rendered = try HeylookConfig.renderPromptDetailed(
                in: modelDirURL,
                system: request.system,
                turns: request.messages,
                thinkingEnabled: enableThinking,
                thinkingDepth: resolvedThinkingDepth,
                continuation: isContinuation,
                modelSupportsVision: await self.descriptionState.supportsVision.value,
                modelSupportsAudio: await self.descriptionState.supportsAudio.value
            )

            struct PreparedMLXImagePayload: Sendable {
                let turnIndex: Int
                let data: Data
                let cacheKey: String
            }

            var imagePayloads: [PreparedMLXImagePayload] = []
            var imageSaltKeys: [String] = []
            #if canImport(CoreImage)
            let geomKey = "max\(maxImgTokens ?? 0)_align\(alignmentPx)"
            for (turnIdx, m) in request.messages.enumerated() {
                for part in m.parts {
                    if case .media(let att) = part, att.kind == "image",
                       let imgData = Data(base64Encoded: att.dataBase64) {
                        let key = VisionFeatureCache.cacheKey(imageData: imgData, geometryKey: geomKey)
                        imageSaltKeys.append(key)
                        imagePayloads.append(PreparedMLXImagePayload(turnIndex: turnIdx, data: imgData, cacheKey: key))
                    }
                }
            }
            #endif
            let mediaSalt = VisionFeatureCache.mediaSalt(forKeys: imageSaltKeys)
            let immutableImagePayloads = imagePayloads

            let specModeLabel = await self.kvSessionState().speculativeMode ?? "draft-mtp"
            let specDrafterID = await self.kvSessionState().speculativeDrafterPath
                .map { URL(fileURLWithPath: $0).lastPathComponent }
                ?? self.modelID
            let stopIDs = Set(activeTemplate.eosTokenIDs)
            let policy = spec.apcCheckpointPolicy(for: sig)

            struct ContainerRunSummary: Sendable {
                let reusedTokens: Int
                let didTrim: Bool
                let isHybrid: Bool
                let fullSequenceCount: Int
            }

            let summary: ContainerRunSummary = try await container.perform { context in
                MLX.Memory.peakMemory = 0

                var resolvedCIImages: [UserInput.Image] = []
                var resolvedImagesByTurn: [Int: [UserInput.Image]] = [:]
                #if canImport(CoreImage)
                for payload in immutableImagePayloads {
                    let img: UserInput.Image?
                    if let cached = box.visionCache.get(key: payload.cacheKey) {
                        img = .ciImage(cached.resizedImage)
                    } else if let rawCI = CIImage(data: payload.data) {
                        let resized = Self.resizeCIImageIfNeeded(
                            rawCI,
                            maxTokens: maxImgTokens,
                            alignmentMultiplePx: alignmentPx
                        )
                        box.visionCache.insert(
                            key: payload.cacheKey,
                            resizedImage: resized,
                            width: Int(resized.extent.width.rounded()),
                            height: Int(resized.extent.height.rounded())
                        )
                        img = .ciImage(resized)
                    } else {
                        img = nil
                    }
                    if let img {
                        resolvedCIImages.append(img)
                        resolvedImagesByTurn[payload.turnIndex, default: []].append(img)
                    }
                }
                #endif

                let prefillStart = Date.timeIntervalSinceReferenceDate
                let lmInput: LMInput
                if resolvedCIImages.isEmpty {
                    let tokens = context.tokenizer.encode(text: rendered.prompt, addSpecialTokens: false)
                    lmInput = LMInput(tokens: MLXArray(tokens).expandedDimensions(axis: 0))
                } else {
                    #if canImport(MLXVLM)
                    let preTokens = context.tokenizer.encode(text: rendered.prompt, addSpecialTokens: false)
                    if let customProc = try? await Self.buildOverriddenVLMProcessor(
                        in: modelDirURL,
                        tokenizer: PreRenderedVLMTokenizerProxy(base: context.tokenizer, preRenderedTokens: preTokens)
                    ) {
                        let userIn = UserInput(chat: [.user(rendered.prompt, images: resolvedCIImages)])
                        lmInput = try await customProc.prepare(input: userIn)
                    } else {
                        var chatMessages: [Chat.Message] = []
                        if let sys = request.system, !sys.isEmpty {
                            chatMessages.append(.system(sys))
                        }
                        for (turnIdx, m) in request.messages.enumerated() {
                            switch m.role.lowercased() {
                            case "assistant": chatMessages.append(.assistant(m.content))
                            case "system": chatMessages.append(.system(m.content))
                            default:
                                let turnImgs = resolvedImagesByTurn[turnIdx] ?? []
                                var segs: [String] = []
                                for part in m.parts {
                                    if case .text(let t) = part, !t.isEmpty { segs.append(t) }
                                }
                                let merged = segs.isEmpty ? m.content : segs.joined(separator: "\n")
                                chatMessages.append(.user(merged, images: turnImgs))
                            }
                        }
                        lmInput = try await context.processor.prepare(
                            input: UserInput(chat: chatMessages)
                        )
                    }
                    #else
                    let tokens = context.tokenizer.encode(text: rendered.prompt, addSpecialTokens: false)
                    lmInput = LMInput(tokens: MLXArray(tokens).expandedDimensions(axis: 0))
                    #endif
                }

                let promptTokenIDs = lmInput.text.tokens.asArray(Int.self)
                let totalPromptTokens = promptTokenIDs.count

                if let maxCtx = configuredCtxLimit, maxCtx > 0, totalPromptTokens > maxCtx {
                    throw ProviderExecutionError.invalidRequest(
                        detail: "Prompt length (\(totalPromptTokens) tokens) exceeds configured ctx_size (\(maxCtx))."
                    )
                }

                // Structured output (`response_format`: json_object / json_schema) via MLXGuidedGeneration.
                // Forces thinking off and bypasses speculative drafting / APC to guarantee grammar validity.
                if let schemaJSON = structuredSchemaJSON {
                    #if canImport(MLXGuidedGeneration)
                    let grammarTokenizer: GrammarTokenizer
                    let closingBias: MLXArray
                    let whitespaceBias: MLXArray
                    let whitespaceTokenIDs: Set<Int>
                    do {
                        if let cached = box.withLock({ () -> (GrammarTokenizer, MLXArray, MLXArray, Set<Int>)? in
                            guard let t = box.grammarTokenizer,
                                  let c = box.closingBias,
                                  let w = box.whitespaceBias else { return nil }
                            return (t, c, w, box.whitespaceTokenIDs)
                        }) {
                            grammarTokenizer = cached.0
                            closingBias = cached.1
                            whitespaceBias = cached.2
                            whitespaceTokenIDs = cached.3
                        } else {
                            let vocab = TokenizerVocabExtractor.extractForGrammar(from: context.tokenizer)
                            let builtTok = try GrammarTokenizer(
                                vocab: vocab.vocab,
                                vocabType: vocab.vocabType,
                                eosTokenId: Int32(context.tokenizer.eosTokenId ?? 0)
                            )
                            let builtClose = ClosingTokenBias.compute(
                                tokenizer: context.tokenizer,
                                eosTokenId: context.tokenizer.eosTokenId
                            )
                            let (builtWS, builtWSIDs) = WhitespaceTokenBias.compute(tokenizer: context.tokenizer)
                            box.withLock {
                                box.grammarTokenizer = builtTok
                                box.closingBias = builtClose
                                box.whitespaceBias = builtWS
                                box.whitespaceTokenIDs = builtWSIDs
                            }
                            grammarTokenizer = builtTok
                            closingBias = builtClose
                            whitespaceBias = builtWS
                            whitespaceTokenIDs = builtWSIDs
                        }
                    } catch {
                        throw ProviderExecutionError.invalidRequest(
                            detail: "Failed to initialize grammar tokenizer for response_format: \(error)"
                        )
                    }

                    let constraint: GrammarConstraint
                    do {
                        if let template = box.withLock({ () -> GrammarConstraint? in
                            guard let t = box.constraintTemplates[schemaJSON] else { return nil }
                            box.constraintOrder.removeAll { $0 == schemaJSON }
                            box.constraintOrder.append(schemaJSON)
                            return t
                        }) {
                            constraint = try template.freshMatcher()
                        } else {
                            let template = try GrammarConstraint(
                                tokenizer: grammarTokenizer,
                                jsonSchema: schemaJSON,
                                fastForward: true,
                                hostTokenizer: context.tokenizer
                            )
                            box.withLock {
                                box.constraintTemplates[schemaJSON] = template
                                box.constraintOrder.append(schemaJSON)
                                while box.constraintOrder.count > box.maxConstraintTemplates {
                                    let evicted = box.constraintOrder.removeFirst()
                                    box.constraintTemplates.removeValue(forKey: evicted)
                                }
                            }
                            constraint = try template.freshMatcher()
                        }
                    } catch let gErr as GrammarError {
                        switch gErr {
                        case .invalidJSONSchema(let msg), .constraintCompilationFailed(let msg):
                            throw ProviderExecutionError.invalidRequest(detail: "Invalid response_format schema: \(msg)")
                        default:
                            throw ProviderExecutionError.invalidRequest(detail: "response_format grammar error: \(gErr)")
                        }
                    }

                    let maxToks = genParams.maxTokens ?? SamplerCascade.defaultMaxTokens
                    let structuralReserve = CompletionReserve.estimate(
                        schemaJSON: schemaJSON,
                        tokenizer: context.tokenizer
                    )
                    let completionReserve = Swift.max(structuralReserve * 3, maxToks / 4)
                    let hardReserve = Swift.min(maxToks / 2, structuralReserve * 8)

                    let prefillDuration = max(1e-4, Date.timeIntervalSinceReferenceDate - prefillStart)
                    let prefillTPS = Double(max(1, totalPromptTokens)) / prefillDuration
                    eventCont.yield(
                        .cacheDetail(
                            promptTokens: totalPromptTokens,
                            cachedTokens: 0,
                            outcome: .miss,
                            cause: "structured_output"
                        )
                    )
                    eventCont.yield(
                        .telemetry(
                            promptTokens: totalPromptTokens,
                            cachedTokens: 0,
                            promptTPS: prefillTPS
                        )
                    )

                    let decodeStart = Date.timeIntervalSinceReferenceDate
                    var emittedCount = 0
                    do {
                        emittedCount = try GuidedGenerationLoop.run(
                            input: lmInput,
                            context: context,
                            constraint: constraint,
                            maxTokens: maxToks,
                            vocabSize: grammarTokenizer.vocabSize,
                            completionReserve: completionReserve,
                            hardReserve: hardReserve,
                            closingBias: closingBias,
                            whitespaceBias: whitespaceBias,
                            whitespaceTokenIDs: whitespaceTokenIDs,
                            logitProcessor: genParams.processor(),
                            logitSampler: genParams.sampler(),
                            prefill: genParams.prefill
                        ) { piece in
                            if !piece.isEmpty {
                                eventCont.yield(.rawToken(piece))
                            }
                            return !Task.isCancelled
                        }
                    } catch GuidedGenerationError.incompleteOutput {
                        emittedCount = maxToks
                    } catch let gErr as GrammarError {
                        throw ProviderExecutionError.runtimeUnavailable(
                            modelID: self.modelID,
                            detail: "Guided generation error: \(gErr)"
                        )
                    }
                    try Task.checkCancellation()
                    let decodeDur = max(1e-4, Date.timeIntervalSinceReferenceDate - decodeStart)
                    let genTPS = Double(emittedCount) / decodeDur
                    eventCont.yield(
                        .telemetry(
                            promptTokens: totalPromptTokens,
                            cachedTokens: 0,
                            promptTPS: prefillTPS,
                            generationTPS: genTPS,
                            speculativeReport: nil
                        )
                    )
                    return ContainerRunSummary(
                        reusedTokens: 0,
                        didTrim: false,
                        isHybrid: sig.isHybridRecurrentOrSWA,
                        fullSequenceCount: totalPromptTokens + emittedCount
                    )
                    #else
                    throw ProviderExecutionError.invalidRequest(
                        detail: "response_format requires MLXGuidedGeneration, which is not linked in this build."
                    )
                    #endif
                }

                let probeHybrid = sig.isHybridRecurrentOrSWA
                let lmHasMedia = (lmInput.image != nil || lmInput.video != nil || lmInput.audio != nil)
                let apcMatch = box.apcCache.match(
                    promptTokenIDs: promptTokenIDs,
                    mediaSalt: mediaSalt,
                    kvConfigKey: kvConfigKey,
                    isHybridOrSWA: probeHybrid,
                    allowsMediaPrefixMatch: context.model is any PreparedInputSplitting
                )

                let activeCaches: [any KVCache]
                let effInput: LMInput
                let reusedTokens: Int
                let effectiveAPCState: LMOutput.State?
                if let matchedCaches = apcMatch.caches, apcMatch.reusedPrefixTokens > 0 {
                    if lmHasMedia {
                        if let splitter = context.model as? any PreparedInputSplitting,
                           let split = splitter.splitPreparedInput(lmInput, droppingFirst: apcMatch.reusedPrefixTokens) {
                            activeCaches = matchedCaches
                            effInput = split
                            reusedTokens = apcMatch.reusedPrefixTokens
                            effectiveAPCState = apcMatch.state
                        } else {
                            activeCaches = try context.model.newCache(parameters: genParams)
                            effInput = lmInput
                            reusedTokens = 0
                            effectiveAPCState = nil
                        }
                    } else {
                        activeCaches = matchedCaches
                        effInput = LMInput(text: Self.slicePromptText(lmInput.text, from: apcMatch.reusedPrefixTokens))
                        reusedTokens = apcMatch.reusedPrefixTokens
                        effectiveAPCState = apcMatch.state
                    }
                } else {
                    activeCaches = try context.model.newCache(parameters: genParams)
                    effInput = lmInput
                    reusedTokens = 0
                    effectiveAPCState = nil
                }
                let isHybrid = !activeCaches.allSatisfy(\.isTrimmable)

                // Compose ThinkingControlLogitProcessor via GenerationComponents (penalties + thinking + suppress tokens).
                let thinkingDelims = ThinkingControlLogitProcessor.encodeDelimiters(
                    for: activeTemplate.reasoningFormat,
                    tokenizer: context.tokenizer
                )
                let thinkingBudget = effectiveSampling.thinkingBudget
                let components = GenerationComponents().appendingLogitProcessor {
                    ThinkingControlLogitProcessor(
                        base: nil,
                        requestID: requestID,
                        openTokenIDs: thinkingDelims.open,
                        closeTokenIDs: thinkingDelims.close,
                        thinkingEnabled: enableThinking,
                        startsInThinking: startsInThinking,
                        thinkingBudget: thinkingBudget
                    )
                }

                let hasMediaInEffInput = (effInput.image != nil || effInput.video != nil || effInput.audio != nil)
                let allowMMMTP = spec.allowsMTPAfterMultimodalPrefill(sig)
                let (liveMTP, liveDraftLM) = box.withLock {
                    (box.mtpDrafter, box.draftLanguageModel)
                }
                let withinDraftContext = sig.draftMaxContext.map { totalPromptTokens < $0 } ?? true
                let iterator: any TokenIteratorProtocol
                if let diffusionModel = context.model as? any BlockDiffusionLanguageModel {
                    iterator = try BlockDiffusionTokenIterator(
                        input: effInput,
                        model: diffusionModel,
                        cache: activeCaches,
                        parameters: genParams,
                        components: components
                    )
                } else if (!hasMediaInEffInput || allowMMMTP),
                          effectiveAPCState == nil,
                          withinDraftContext,
                          let mtp = liveMTP,
                          mtp.isCompatible(with: context.model),
                          let mtpIt = try? MTPSpeculativeTokenIterator(
                              input: effInput,
                              mainModel: context.model,
                              drafter: mtp,
                              mainCache: activeCaches,
                              parameters: genParams,
                              blockSize: configuredBlockSize,
                              components: components
                          ) {
                    iterator = mtpIt
                } else if !hasMediaInEffInput,
                          reusedTokens == 0,
                          let draftLM = liveDraftLM,
                          let specIt = try? SpeculativeTokenIterator(
                              input: effInput,
                              mainModel: context.model,
                              draftModel: draftLM,
                              mainCache: activeCaches,
                              mainState: effectiveAPCState,
                              parameters: genParams,
                              numDraftTokens: max(1, configuredBlockSize - 1),
                              components: components
                          ) {
                    iterator = specIt
                } else {
                    iterator = try TokenIterator(
                        input: effInput,
                        model: context.model,
                        cache: activeCaches,
                        state: effectiveAPCState,
                        parameters: genParams,
                        components: components
                    )
                }

                let persistentState = iterator.state
                let preLoopOffset = Self.sequenceCacheOffset(activeCaches)
                let processedPromptTokens = max(1, totalPromptTokens - reusedTokens)
                let prefillDuration = max(1e-4, Date.timeIntervalSinceReferenceDate - prefillStart)
                let prefillTPS = Double(processedPromptTokens) / prefillDuration

                eventCont.yield(
                    .cacheDetail(
                        promptTokens: totalPromptTokens,
                        cachedTokens: reusedTokens,
                        outcome: reusedTokens > 0 ? .reused : .miss,
                        cause: reusedTokens > 0 ? nil : (apcMatch.missCause ?? "cold")
                    )
                )
                eventCont.yield(
                    .telemetry(
                        promptTokens: totalPromptTokens,
                        cachedTokens: reusedTokens,
                        promptTPS: prefillTPS
                    )
                )

                // Snapshot the prefilled prompt boundary before decode mutates the tail, preserving M-RoPE/model state.
                if policy.snapshottingAtTurnAndSystemBoundaries,
                   preLoopOffset > 0,
                   preLoopOffset <= promptTokenIDs.count {
                    box.apcCache.recordSnapshot(
                        tokenIDs: Array(promptTokenIDs.prefix(preLoopOffset)),
                        mediaSalt: mediaSalt,
                        kvConfigKey: kvConfigKey,
                        caches: activeCaches,
                        state: persistentState,
                        isHybridOrSWA: isHybrid
                    )
                }

                let eosID = context.tokenizer.eosTokenId
                let unknownID = context.tokenizer.unknownTokenId
                var detokenizer = context.tokenizer.makeStreamingDetokenizer()
                var emittedTokenIDs: [Int] = []
                var terminalSteppedTokenID: Int?
                var completionInfo: GenerateCompletionInfo?
                var recordedDeferredBoundary = false
                let decodeWallStart = Date.timeIntervalSinceReferenceDate
                var firstTokenWall: TimeInterval?

                let (tokenStream, genTask) = generateTokenTask(
                    promptTokenCount: effInput.text.tokens.size,
                    modelConfiguration: context.configuration,
                    tokenizer: context.tokenizer,
                    iterator: iterator
                )

                for await item in tokenStream {
                    if Task.isCancelled || registry.state(for: requestID).isAborted {
                        genTask.cancel()
                        break
                    }
                    switch item {
                    case .token(let token):
                        if let unknownID, token == unknownID {
                            genTask.cancel()
                            break
                        }
                        if token == eosID || stopIDs.contains(token) {
                            terminalSteppedTokenID = token
                            genTask.cancel()
                            break
                        }
                        if firstTokenWall == nil {
                            firstTokenWall = Date.timeIntervalSinceReferenceDate
                        }
                        emittedTokenIDs.append(token)
                        if policy.snapshottingAtTurnAndSystemBoundaries,
                           !recordedDeferredBoundary,
                           emittedTokenIDs.count == 1,
                           preLoopOffset == promptTokenIDs.count + 1 {
                            recordedDeferredBoundary = true
                            box.apcCache.recordSnapshot(
                                tokenIDs: promptTokenIDs + [token],
                                mediaSalt: mediaSalt,
                                kvConfigKey: kvConfigKey,
                                caches: activeCaches,
                                state: persistentState,
                                isHybridOrSWA: isHybrid
                            )
                        }
                        detokenizer.append(token: token)
                        if let piece = detokenizer.next(), !piece.isEmpty {
                            eventCont.yield(.rawToken(piece))
                        }
                        if let limit = genParams.maxTokens, limit > 0, emittedTokenIDs.count >= limit {
                            genTask.cancel()
                            break
                        }
                    case .info(let info):
                        completionInfo = info
                    }
                }
                // Wait for generateLoopTask to invoke finalizeGeneration() and synchronize stream before reading caches.
                await genTask.value
                try Task.checkCancellation()

                if let flushPiece = detokenizer.finish(), !flushPiece.isEmpty {
                    eventCont.yield(.rawToken(flushPiece))
                }

                // Record exact post-generation token sequence reconciled with actual cache offsets (zero re-encode or stop-token drift)
                let fullSequenceIDs = promptTokenIDs + emittedTokenIDs
                var finalOffset = Self.sequenceCacheOffset(activeCaches)
                if finalOffset > fullSequenceIDs.count {
                    let excess = finalOffset - fullSequenceIDs.count
                    if activeCaches.allSatisfy(\.isTrimmable),
                       (activeCaches.map(\.maxTrimCount).min() ?? 0) >= excess {
                        let trimmed = trimPromptCache(activeCaches, numTokens: excess)
                        finalOffset = max(0, finalOffset - trimmed)
                    }
                }
                let apcRecordedIDs: [Int]?
                if finalOffset <= fullSequenceIDs.count {
                    apcRecordedIDs = Array(fullSequenceIDs.prefix(finalOffset))
                } else if finalOffset == fullSequenceIDs.count + 1,
                          let steppedStop = terminalSteppedTokenID {
                    apcRecordedIDs = fullSequenceIDs + [steppedStop]
                } else {
                    apcRecordedIDs = nil
                }
                if let apcRecordedIDs, apcRecordedIDs.count == finalOffset {
                    box.apcCache.recordSnapshot(
                        tokenIDs: apcRecordedIDs,
                        mediaSalt: mediaSalt,
                        kvConfigKey: kvConfigKey,
                        caches: activeCaches,
                        state: persistentState,
                        isHybridOrSWA: isHybrid
                    )
                }

                let postFirstTokenDur = completionInfo?.generateTime
                    ?? firstTokenWall.map { Date.timeIntervalSinceReferenceDate - $0 }
                    ?? max(0.0, Date.timeIntervalSinceReferenceDate - decodeWallStart)
                let genTPS = StreamingPipeline.computeDecodeTokensPerSecond(
                    generatedTokens: emittedTokenIDs.count,
                    postFirstTokenSeconds: postFirstTokenDur
                )
                let specReport: SpeculativeReport?
                if let specTel = completionInfo?.speculativeDecodingTelemetry, specTel.draftTokenCount > 0 {
                    specReport = SpeculativeReport(
                        drafterID: specDrafterID,
                        mode: specModeLabel,
                        draftedTokens: specTel.draftTokenCount,
                        acceptedTokens: specTel.acceptedDraftTokenCount,
                        emittedTokens: max(emittedTokenIDs.count, specTel.emittedTokenCount)
                    )
                } else {
                    specReport = nil
                }
                eventCont.yield(
                    .telemetry(
                        promptTokens: totalPromptTokens,
                        cachedTokens: reusedTokens,
                        promptTPS: prefillTPS,
                        generationTPS: genTPS,
                        speculativeReport: specReport
                    )
                )

                return ContainerRunSummary(
                    reusedTokens: reusedTokens,
                    didTrim: apcMatch.didTrim,
                    isHybrid: isHybrid,
                    fullSequenceCount: fullSequenceIDs.count
                )
            }

            await self.updateObservedKVState(
                cachedTokens: summary.reusedTokens,
                sliceTruncated: summary.didTrim,
                isHybrid: summary.isHybrid
            )
            await self.recordContextUsedOnly(summary.fullSequenceCount)
        }
    }

    private func recordContextUsedOnly(_ total: Int) {
        lastContextUsed = total
    }

    #if canImport(MLXVLM)
    private struct OptionalProcessorConfiguration: Codable, Sendable {
        let processorClass: String?

        enum CodingKeys: String, CodingKey {
            case processorClass = "processor_class"
        }
    }

    private struct ConfigModelTypeProbe: Codable, Sendable {
        let modelType: String?

        enum CodingKeys: String, CodingKey {
            case modelType = "model_type"
        }
    }

    private static func mapModelTypeToVLMProcessorClass(_ modelType: String?) -> String? {
        switch modelType?.lowercased() {
        case "qwen3_5", "qwen3_5_moe", "qwen3_8", "qwen3_8_moe", "qwen3_vl", "qwen3_vl_moe", "qwen4_exp", "qwen4_moe":
            return "Qwen3VLProcessor"
        case "qwen2_5_vl":
            return "Qwen2_5_VLProcessor"
        case "qwen2_vl":
            return "Qwen2VLProcessor"
        case "mistral3":
            return "Mistral3Processor"
        case "gemma4_unified":
            return "Gemma4UnifiedProcessor"
        case "gemma4":
            return "Gemma4Processor"
        case "diffusion_gemma":
            return "DiffusionGemma4Processor"
        case "gemma3", "gemma3_text":
            return "Gemma3Processor"
        case "paligemma":
            return "PaliGemmaProcessor"
        case "pixtral":
            return "PixtralProcessor"
        case "lfm3_vl":
            return "Lfm3VlProcessor"
        case "lfm2_vl", "lfm2-vl":
            return "Lfm2VlProcessor"
        case "glm_ocr":
            return "Glm46VProcessor"
        case "muse_glimmer":
            return "MuseGlimmerProcessor"
        case "inkling2", "inkling2_loop":
            return "Inkling2Processor"
        case "granite_docling":
            return "GraniteDoclingProcessor"
        case "idefics3":
            return "Idefics3Processor"
        case "smolvlm":
            return "SmolVLMProcessor"
        case "llava_qwen2":
            return "FastVLMProcessor"
        default:
            return nil
        }
    }

    private static func buildOverriddenVLMProcessor(
        in dirURL: URL,
        tokenizer: any MLXLMCommon.Tokenizer
    ) async throws -> any UserInputProcessor {
        let cfgURL = dirURL.appendingPathComponent("config.json")
        let cfgData = try? Data(contentsOf: cfgURL)
        let modelType: String? = cfgData.flatMap {
            (try? JSONDecoder().decode(ConfigModelTypeProbe.self, from: $0))?.modelType
        }

        let candidates = ["preprocessor_config.json", "processor_config.json"]
        for name in candidates {
            let file = dirURL.appendingPathComponent(name)
            guard let data = try? Data(contentsOf: file) else { continue }
            let explicitClass = (try? JSONDecoder().decode(OptionalProcessorConfiguration.self, from: data))?.processorClass?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let resolvedClass = (explicitClass?.isEmpty == false ? explicitClass : nil)
                ?? mapModelTypeToVLMProcessorClass(modelType)
            if let resolvedClass {
                return try await VLMProcessorTypeRegistry.shared.createModel(
                    configuration: data,
                    processorType: resolvedClass,
                    tokenizer: tokenizer
                )
            }
        }
        if let cfgData, let modelType {
            let loadCtx = VLMProcessorLoadingContext(
                modelId: dirURL.lastPathComponent,
                modelType: modelType,
                configurationData: cfgData
            )
            let fallbackResolvers: [any VLMProcessorLoadingResolver] = [
                Qwen35ProcessorLoadingResolver(),
                Inkling2ProcessorLoadingResolver(),
            ]
            for resolver in fallbackResolvers {
                if let resolved = try? resolver.fallbackProcessorConfiguration(for: loadCtx) {
                    return try await VLMProcessorTypeRegistry.shared.createModel(
                        configuration: resolved.data,
                        processorType: resolved.processorType,
                        tokenizer: tokenizer
                    )
                }
            }
        }
        throw ModelFactoryError.unsupportedProcessorType("missing preprocessor_config/processor_config")
    }
    #endif
    #endif
}

// MARK: - Pure-Swift MLX Model Conversion (`MLXModelConverter` -> `MLXLMCommon.convert`)

public enum MLXQuantizationMode: String, Sendable, Codable, CaseIterable {
    case affine = "affine"
    case mxfp4 = "mxfp4"
    case mxfp8 = "mxfp8"
    case nvfp4 = "nvfp4"

    public var defaultBits: Int {
        switch self {
        case .mxfp8:
            return 8
        case .affine, .mxfp4, .nvfp4:
            return 4
        }
    }

    public var defaultGroupSize: Int {
        switch self {
        case .mxfp4, .mxfp8, .nvfp4:
            return 32
        case .affine:
            return 64
        }
    }
}

public enum MLXQuantizationCalibration: String, Sendable, Codable, CaseIterable {
    case standard = "standard"
    case q4Zero = "q4_zero"
}

public struct MLXConversionSpec: Sendable, Equatable {
    public var bits: Int?
    public var groupSize: Int?
    public var mode: MLXQuantizationMode
    public var calibration: MLXQuantizationCalibration
    public var maxShardSizeBytes: Int64
    public var overwriteExistingOutput: Bool

    public init(
        bits: Int? = nil,
        groupSize: Int? = nil,
        mode: MLXQuantizationMode = .affine,
        calibration: MLXQuantizationCalibration = .standard,
        maxShardSizeBytes: Int64 = 5 * 1024 * 1024 * 1024,
        overwriteExistingOutput: Bool = false
    ) {
        self.bits = bits
        self.groupSize = groupSize
        self.mode = mode
        self.calibration = calibration
        self.maxShardSizeBytes = maxShardSizeBytes
        self.overwriteExistingOutput = overwriteExistingOutput
    }

    public var resolvedBits: Int {
        if calibration == .q4Zero { return 4 }
        return bits ?? mode.defaultBits
    }

    public var resolvedGroupSize: Int {
        if calibration == .q4Zero { return 32 }
        return groupSize ?? mode.defaultGroupSize
    }
}

public enum MLXModelConversionError: LocalizedError, Sendable, Equatable {
    case missingConfigJSON(URL)
    case noSafetensorsFiles(URL)
    case unsupportedPyTorchWeights(URL)
    case sourceAlreadyQuantized(URL, String)
    case outputDirectoryExists(URL)
    case outputDirectoryOverlapsSource(URL)
    case incompatibleCalibration(MLXQuantizationCalibration, Int, Int, MLXQuantizationMode)
    case runtimeUnavailable(String)

    public var errorDescription: String? {
        switch self {
        case .missingConfigJSON(let dir):
            return "Missing config.json in source directory \(dir.path)"
        case .noSafetensorsFiles(let dir):
            return "No .safetensors weight files found in \(dir.path)"
        case .unsupportedPyTorchWeights(let dir):
            return "PyTorch .bin weights in \(dir.path) are not supported; convert from .safetensors"
        case .sourceAlreadyQuantized(let dir, let detail):
            return "Source model in \(dir.path) is already quantized (\(detail))"
        case .outputDirectoryExists(let dir):
            return "Output directory \(dir.path) already exists (pass --overwrite to replace)"
        case .outputDirectoryOverlapsSource(let dir):
            return "Output directory \(dir.path) cannot overlap the source checkpoint directory"
        case .incompatibleCalibration(let cal, let bits, let gs, let mode):
            return "Calibration '\(cal.rawValue)' requires bits=4, groupSize=32, mode=affine (got bits=\(bits), groupSize=\(gs), mode=\(mode.rawValue))"
        case .runtimeUnavailable(let detail):
            return detail
        }
    }
}

public struct MLXConversionPlan: Sendable, Equatable {
    public let sourceDirectory: URL
    public let outputDirectory: URL
    public let modelType: String
    public let isVisionModel: Bool
    public let resolvedBits: Int
    public let resolvedGroupSize: Int
    public let mode: MLXQuantizationMode
    public let calibration: MLXQuantizationCalibration
    public let safetensorsFiles: [String]
    public let sidecarFiles: [String]
    public let reasoningFormat: String
}

public enum MLXModelConverter {
    private static let sidecarExtensions: Set<String> = [
        "json", "jsonl", "jinja", "txt", "model", "tiktoken", "py", "md", "toml",
    ]

    public static func planConversion(
        from sourceDirectory: URL,
        to outputDirectory: URL,
        spec: MLXConversionSpec = .init()
    ) throws -> MLXConversionPlan {
        let fm = FileManager.default
        let srcCanonical = sourceDirectory.standardizedFileURL
        let dstCanonical = outputDirectory.standardizedFileURL

        if srcCanonical.path == dstCanonical.path {
            throw MLXModelConversionError.outputDirectoryOverlapsSource(dstCanonical)
        }
        if fm.fileExists(atPath: dstCanonical.path) && !spec.overwriteExistingOutput {
            throw MLXModelConversionError.outputDirectoryExists(dstCanonical)
        }
        if spec.calibration == .q4Zero,
           (spec.resolvedBits != 4 || spec.resolvedGroupSize != 32 || spec.mode != .affine) {
            throw MLXModelConversionError.incompatibleCalibration(
                spec.calibration,
                spec.resolvedBits,
                spec.resolvedGroupSize,
                spec.mode
            )
        }

        let configURL = srcCanonical.appendingPathComponent("config.json")
        guard let configData = try? Data(contentsOf: configURL),
              let configJSON = try? JSONSerialization.jsonObject(with: configData) as? [String: Any] else {
            throw MLXModelConversionError.missingConfigJSON(srcCanonical)
        }

        if let quantDict = configJSON["quantization"] as? [String: Any],
           let qBits = quantDict["bits"] as? Int {
            throw MLXModelConversionError.sourceAlreadyQuantized(srcCanonical, "bits=\(qBits)")
        }
        if let quantConfig = configJSON["quantization_config"] as? [String: Any],
           !quantConfig.isEmpty {
            throw MLXModelConversionError.sourceAlreadyQuantized(srcCanonical, "quantization_config present")
        }

        let entries = (try? fm.contentsOfDirectory(at: srcCanonical, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])) ?? []
        let safetensors = entries.filter { $0.pathExtension.lowercased() == "safetensors" }
            .map(\.lastPathComponent)
            .sorted()
        let hasPyTorchBins = entries.contains { $0.pathExtension.lowercased() == "bin" && $0.lastPathComponent.hasPrefix("pytorch_model") }
        if safetensors.isEmpty {
            if hasPyTorchBins {
                throw MLXModelConversionError.unsupportedPyTorchWeights(srcCanonical)
            }
            throw MLXModelConversionError.noSafetensorsFiles(srcCanonical)
        }

        let sidecars = entries.filter { url in
            let ext = url.pathExtension.lowercased()
            return sidecarExtensions.contains(ext) && url.lastPathComponent != "config.json"
        }.map(\.lastPathComponent).sorted()

        let modelType = (configJSON["model_type"] as? String) ?? "unknown"
        let isVision = ModelTemplateInfo.hasVisionConfiguration(in: srcCanonical, configJSON: configJSON)
        let templateInfo = ModelTemplateInfo.inspect(modelDirectory: srcCanonical)

        return MLXConversionPlan(
            sourceDirectory: srcCanonical,
            outputDirectory: dstCanonical,
            modelType: modelType,
            isVisionModel: isVision,
            resolvedBits: spec.resolvedBits,
            resolvedGroupSize: spec.resolvedGroupSize,
            mode: spec.mode,
            calibration: spec.calibration,
            safetensorsFiles: safetensors,
            sidecarFiles: sidecars,
            reasoningFormat: templateInfo.reasoningFormat.wireIdentifier
        )
    }

    public static func convert(
        from sourceDirectory: URL,
        to outputDirectory: URL,
        spec: MLXConversionSpec = .init(),
        progressHandler: @escaping @Sendable (String) -> Void = { _ in }
    ) async throws -> (plan: MLXConversionPlan, weightsURLs: [URL]) {
        let plan = try planConversion(from: sourceDirectory, to: outputDirectory, spec: spec)

        #if canImport(MLX) && canImport(MLXNN) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(MLXVLM)
        let mlxMode: QuantizationMode
        switch spec.mode {
        case .affine: mlxMode = .affine
        case .mxfp4: mlxMode = .mxfp4
        case .mxfp8: mlxMode = .mxfp8
        case .nvfp4: mlxMode = .nvfp4
        }

        let mlxCalibration: ModelConversionQuantizationCalibration =
            (spec.calibration == .q4Zero) ? .q4Zero : .standard

        let options = ModelConversionOptions(
            bits: plan.resolvedBits,
            groupSize: plan.resolvedGroupSize,
            mode: mlxMode,
            calibration: mlxCalibration,
            maxShardSize: spec.maxShardSizeBytes,
            overwriteExistingOutput: spec.overwriteExistingOutput
        )

        let result: ModelConversionResult
        if plan.isVisionModel {
            let configURL = plan.sourceDirectory.appendingPathComponent("config.json")
            let configData = try Data(contentsOf: configURL)
            if let vlmModel = try? await VLMModelFactory.shared.typeRegistry.createModel(
                configuration: configData,
                modelType: plan.modelType
            ) {
                result = try MLXLMCommon.convert(
                    modelDirectory: plan.sourceDirectory,
                    tokenizerDirectory: plan.sourceDirectory,
                    model: vlmModel,
                    to: plan.outputDirectory,
                    options: options,
                    progressHandler: { prog in
                        progressHandler("[\(prog.stage.rawValue)] \(prog.message ?? "")")
                    }
                )
            } else {
                result = try await LLMModelFactory.shared.convert(
                    from: plan.sourceDirectory,
                    to: plan.outputDirectory,
                    options: options,
                    progressHandler: { prog in
                        progressHandler("[\(prog.stage.rawValue)] \(prog.message ?? "")")
                    }
                )
            }
        } else {
            result = try await LLMModelFactory.shared.convert(
                from: plan.sourceDirectory,
                to: plan.outputDirectory,
                options: options,
                progressHandler: { prog in
                    progressHandler("[\(prog.stage.rawValue)] \(prog.message ?? "")")
                }
            )
        }
        return (plan, result.weightsURLs)
        #else
        throw MLXModelConversionError.runtimeUnavailable(
            "Pure-Swift MLX weight quantization requires MLXLMCommon & Metal shaders. Run via `./scripts/build_native.sh cli convert-mlx ...`."
        )
        #endif
    }
}
