import Darwin
import Foundation
import HeylookCore
import Metal
import Speech

public enum ComputeSchedulerError: LocalizedError, Sendable, Equatable {
    case queueOverloaded(depth: Int, maxDepth: Int)
    case modelNotFound(String)
    case modelBusy(String)

    public var errorDescription: String? {
        switch self {
        case let .queueOverloaded(depth, maxDepth):
            return "model_overloaded: GPU generation queue is full (\(depth)/\(maxDepth))"
        case let .modelNotFound(modelID):
            return "model_not_found: '\(modelID)' is not registered"
        case let .modelBusy(modelID):
            return "model_busy: '\(modelID)' has active generation traffic and cannot be unloaded"
        }
    }
}

public enum ProviderExecutionError: LocalizedError, Sendable, Equatable {
    case checkpointNotFound(modelID: String, path: String)
    case binaryNotFound(modelID: String, binaryPath: String)
    case runtimeUnavailable(modelID: String, detail: String)
    case invalidRequest(detail: String)

    public var errorDescription: String? {
        switch self {
        case let .checkpointNotFound(modelID, path):
            return "checkpoint_not_found: Model '\(modelID)' weights not found at '\(path)'"
        case let .binaryNotFound(modelID, binaryPath):
            return "binary_not_found: Executable for '\(modelID)' not found at '\(binaryPath)'"
        case let .runtimeUnavailable(modelID, detail):
            return "runtime_unavailable: Cannot execute '\(modelID)' (\(detail))"
        case let .invalidRequest(detail):
            return "invalid_request: \(detail)"
        }
    }
}

/// Unified provider protocol implemented by `MLXSwiftProvider`, `CoreAIProvider`,
/// `GGUFSubprocessProvider`, and `RemoteHeylookProvider`.
public protocol InferenceProvider: Sendable {
    var modelID: String { get }
    var providerKind: EngineProviderKind { get }

    func describe() async -> EngineDescription
    func preload() async throws
    func clearCache() async -> Bool

    func generate(
        requestID: String,
        request: MessagesRequest,
        effectiveSampling: SamplerSettings,
        registry: RequestRegistry
    ) async -> AsyncThrowingStream<GenerationChunk, Error>

    func planImages(sizes: [[Int]]) async throws -> ImagePlanResult
    func renderPromptPreview(request: MessagesRequest) async throws -> PromptPreviewResult
    func observedContractState() async -> ObservedContractState
    func warmUp1Token() async throws

    func unload() async
}

public extension InferenceProvider {
    func preload() async throws {}
    func clearCache() async -> Bool { false }
    func unload() async {}

    /// Explicit `onProgress` overload delivering prefill progress via `PrefillProgressBridge`.
    func generate(
        requestID: String,
        request: MessagesRequest,
        effectiveSampling: SamplerSettings,
        registry: RequestRegistry,
        onProgress: (@Sendable (Int, Int) async -> Void)?
    ) async -> AsyncThrowingStream<GenerationChunk, Error> {
        await PrefillProgressBridge.$current.withValue(onProgress) {
            await generate(
                requestID: requestID,
                request: request,
                effectiveSampling: effectiveSampling,
                registry: registry
            )
        }
    }
}

/// Hardware memory and CPU telemetry for Apple Silicon Unified Memory.
public enum HardwareMemoryMonitor {
    public struct MemorySnapshot: Codable, Sendable, Equatable {
        public let totalPhysicalRAMGB: Double
        public let metalRecommendedMaxWorkingSetGB: Double
        public let metalCurrentAllocatedMB: Int
        public let processResidentMB: Int
        public let deviceName: String
        public let ramUsedGB: Double
        public let ramAvailableGB: Double
        public let cpuPercent: Double
        public let subprocessResidentMB: Int

        public init(
            totalPhysicalRAMGB: Double,
            metalRecommendedMaxWorkingSetGB: Double,
            metalCurrentAllocatedMB: Int,
            processResidentMB: Int,
            deviceName: String,
            ramUsedGB: Double = 0,
            ramAvailableGB: Double = 0,
            cpuPercent: Double = 0,
            subprocessResidentMB: Int = 0
        ) {
            self.totalPhysicalRAMGB = totalPhysicalRAMGB
            self.metalRecommendedMaxWorkingSetGB = metalRecommendedMaxWorkingSetGB
            self.metalCurrentAllocatedMB = metalCurrentAllocatedMB
            self.processResidentMB = processResidentMB
            self.deviceName = deviceName
            self.ramUsedGB = ramUsedGB
            self.ramAvailableGB = ramAvailableGB
            self.cpuPercent = cpuPercent
            self.subprocessResidentMB = subprocessResidentMB
        }
    }

    public static func snapshot() -> MemorySnapshot {
        let physBytes = ProcessInfo.processInfo.physicalMemory
        let physGB = Double(physBytes) / (1024.0 * 1024.0 * 1024.0)

        let device = MTLCreateSystemDefaultDevice()
        let recommendedGB = Double(device?.recommendedMaxWorkingSetSize ?? 0) / (1024.0 * 1024.0 * 1024.0)
        let currentMetalMB = Int((device?.currentAllocatedSize ?? 0) / (1024 * 1024))
        let devName = device?.name ?? "Apple Silicon"

        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size) / 4
        let kerr: kern_return_t = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
            }
        }
        let rssMB = kerr == KERN_SUCCESS ? Int(info.resident_size / (1024 * 1024)) : 0

        var vmStats = vm_statistics64()
        var vmCount = mach_msg_type_number_t(MemoryLayout<vm_statistics64>.size / MemoryLayout<integer_t>.size)
        var pageSize: vm_size_t = 16384
        host_page_size(mach_host_self(), &pageSize)
        let vmRes: kern_return_t = withUnsafeMutablePointer(to: &vmStats) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(vmCount)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &vmCount)
            }
        }
        let ramUsedGB: Double
        let ramAvailableGB: Double
        if vmRes == KERN_SUCCESS {
            let pageBytes = Double(pageSize)
            let usedPages = Double(vmStats.active_count)
                + Double(vmStats.wire_count)
                + Double(vmStats.compressor_page_count)
            let used = (usedPages * pageBytes) / (1024.0 * 1024.0 * 1024.0)
            ramUsedGB = min(physGB, (used * 10).rounded() / 10)
            ramAvailableGB = max(0, ((physGB - ramUsedGB) * 10).rounded() / 10)
        } else {
            let approxUsed = Double(rssMB) / 1024.0
            ramUsedGB = (approxUsed * 10).rounded() / 10
            ramAvailableGB = max(0, ((physGB - approxUsed) * 10).rounded() / 10)
        }

        var loadAvg: Double = 0
        let nCores = max(1, ProcessInfo.processInfo.activeProcessorCount)
        let cpuPct: Double
        if getloadavg(&loadAvg, 1) == 1 {
            cpuPct = min(100.0, max(0.0, ((loadAvg / Double(nCores)) * 1000.0).rounded() / 10.0))
        } else {
            cpuPct = 0.0
        }

        #if os(macOS)
        let subRSS = SubprocessLifecycleRegistry.shared.totalSubprocessResidentMB()
        #else
        let subRSS = 0
        #endif

        return MemorySnapshot(
            totalPhysicalRAMGB: (physGB * 10).rounded() / 10,
            metalRecommendedMaxWorkingSetGB: (recommendedGB * 10).rounded() / 10,
            metalCurrentAllocatedMB: currentMetalMB,
            processResidentMB: rssMB,
            deviceName: devName,
            ramUsedGB: ramUsedGB,
            ramAvailableGB: ramAvailableGB,
            cpuPercent: cpuPct,
            subprocessResidentMB: subRSS
        )
    }
}

/// Dual-lane Heterogeneous Compute Scheduler (`GPU GenerationGate` + `ANE Co-Residency Lane`),
/// active-generation eviction/unload guard, live RAM headroom co-residency gate, and GPU embedding serialization.
public actor ComputeScheduler {
    public struct SchedulerMetrics: Codable, Sendable, Equatable {
        public let gpuGateBusy: Bool
        public let gpuQueueDepth: Int
        public let maxQueueDepth: Int
        public let activeANETasks: Int
        public let loadedGPUModels: [String]
        public let loadedANEModels: [String]
        public let pinnedModels: [String]

        public init(
            gpuGateBusy: Bool = false,
            gpuQueueDepth: Int = 0,
            maxQueueDepth: Int = 2,
            activeANETasks: Int = 0,
            loadedGPUModels: [String] = [],
            loadedANEModels: [String] = [],
            pinnedModels: [String] = []
        ) {
            self.gpuGateBusy = gpuGateBusy
            self.gpuQueueDepth = gpuQueueDepth
            self.maxQueueDepth = maxQueueDepth
            self.activeANETasks = activeANETasks
            self.loadedGPUModels = loadedGPUModels
            self.loadedANEModels = loadedANEModels
            self.pinnedModels = pinnedModels
        }
    }

    public struct VoiceASRSummary: Codable, Sendable, Equatable {
        public let available: Bool
        public let defaultModel: String?
        public let backend: String
        public let models: [String]

        enum CodingKeys: String, CodingKey {
            case available
            case defaultModel = "default_model"
            case backend
            case models
        }

        public init(
            available: Bool,
            defaultModel: String?,
            backend: String,
            models: [String] = []
        ) {
            self.available = available
            self.defaultModel = defaultModel
            self.backend = backend
            self.models = models
        }
    }

    private var providers: [String: any InferenceProvider] = [:]
    private var descriptions: [String: EngineDescription] = [:]
    private var auxiliaryASRProviders: [String: CoreAIProvider] = [:]
    private var lruOrderGPU: [String] = []
    private var loadedANE: Set<String> = []
    private var activeGenerationCounts: [String: Int] = [:]
    private var lastUsedAt: [String: Date] = [:]
    private var defaultIdleUnloadSeconds: TimeInterval?
    private var idleReaperTask: Task<Void, Never>?
    private var memoryPressureSource: DispatchSourceMemoryPressure?
    private var loadSnapshots: [String: [String: JSONValue]] = [:]
    private var loadedProviders: [String: EngineProviderKind] = [:]
    private var maxLoadedGPUModels: Int
    private var maxQueueDepth: Int

    private var gpuGateBusy: Bool = false
    private var gpuWaiters: [CheckedContinuation<Void, Never>] = []
    private var activeANETasks: Int = 0

    public static func hardwareScaledDefaultMaxLoadedGPUModels(
        workingSetGB: Double = HardwareMemoryMonitor.snapshot().metalRecommendedMaxWorkingSetGB
    ) -> Int {
        if workingSetGB >= 128.0 { return 4 }
        if workingSetGB >= 48.0 { return 3 }
        if workingSetGB > 0 && workingSetGB < 24.0 { return 1 }
        return workingSetGB > 0 ? 2 : 3
    }

    public init(maxLoadedGPUModels: Int? = nil, maxQueueDepth: Int = 2) {
        self.maxLoadedGPUModels = max(1, maxLoadedGPUModels ?? Self.hardwareScaledDefaultMaxLoadedGPUModels())
        self.maxQueueDepth = max(1, maxQueueDepth)
    }

    public func reconfigureLimits(maxLoadedGPUModels: Int? = nil, maxQueueDepth: Int? = nil) {
        if let maxLoadedGPUModels {
            self.maxLoadedGPUModels = max(1, maxLoadedGPUModels)
        }
        if let maxQueueDepth {
            self.maxQueueDepth = max(1, maxQueueDepth)
        }
    }

    public func register(provider: any InferenceProvider, description: EngineDescription) async {
        providers[description.modelID] = provider
        descriptions[description.modelID] = description
        if description.isLoaded {
            let evicted = recordResidency(for: description)
            for evictedID in evicted {
                await providers[evictedID]?.unload()
            }
        }
    }

    /// Registers a batch of discovered `EngineDescription` entries using `ProviderFactory`.
    public func registerDiscoveredModels(_ discovered: [EngineDescription]) async {
        for desc in discovered {
            let provider = ProviderFactory.makeProvider(for: desc)
            await register(provider: provider, description: desc)
        }
    }

    public func reloadRegistry(_ discovered: [EngineDescription]) async {
        let newIDs = Set(discovered.map(\.modelID))
        let removedIDs = Set(descriptions.keys).subtracting(newIDs)
        for id in removedIDs {
            await unloadModel(id)
            providers.removeValue(forKey: id)
            descriptions.removeValue(forKey: id)
        }
        for var desc in discovered {
            if let existing = descriptions[desc.modelID], existing.isLoaded {
                desc.isLoaded = true
                descriptions[desc.modelID] = desc
            } else {
                let provider = ProviderFactory.makeProvider(for: desc)
                await register(provider: provider, description: desc)
            }
        }
    }

    public func removeModel(_ modelID: String) async -> Bool {
        guard descriptions[modelID] != nil else { return false }
        await unloadModel(modelID)
        providers.removeValue(forKey: modelID)
        descriptions.removeValue(forKey: modelID)
        return true
    }

    public func clearAllCaches() async -> Int {
        var cleared = 0
        for (_, provider) in providers {
            if await provider.clearCache() {
                cleared += 1
            }
        }
        return cleared
    }

    public func listModels() -> [EngineDescription] {
        descriptions.values.sorted { $0.modelID.localizedStandardCompare($1.modelID) == .orderedAscending }
    }

    public func modelDescription(for id: String) -> EngineDescription? {
        descriptions[id]
    }

    public func activeGenerations(for modelID: String) -> Int {
        activeGenerationCounts[modelID, default: 0]
    }

    public func beginGeneration(for modelID: String) {
        activeGenerationCounts[modelID, default: 0] += 1
        lastUsedAt[modelID] = Date()
    }

    public func endGeneration(for modelID: String) {
        lastUsedAt[modelID] = Date()
        let next = activeGenerationCounts[modelID, default: 0] - 1
        if next <= 0 {
            activeGenerationCounts.removeValue(forKey: modelID)
        } else {
            activeGenerationCounts[modelID] = next
        }
    }

    public func markLastUsed(_ date: Date, for modelID: String) {
        lastUsedAt[modelID] = date
    }

    public func configureIdleUnload(seconds: TimeInterval?, pollIntervalSeconds: TimeInterval = 30.0) {
        if let seconds, seconds > 0 {
            defaultIdleUnloadSeconds = seconds
            startIdleReaper(pollIntervalSeconds: max(0.05, pollIntervalSeconds))
        } else {
            defaultIdleUnloadSeconds = nil
            stopIdleReaper()
        }
    }

    public func startIdleReaper(pollIntervalSeconds: TimeInterval = 30.0) {
        idleReaperTask?.cancel()
        let sleepNs = UInt64(max(0.05, pollIntervalSeconds) * 1_000_000_000)
        idleReaperTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: sleepNs)
                if Task.isCancelled { break }
                _ = await self?.evictIdleModels()
            }
        }
    }

    public func stopIdleReaper() {
        idleReaperTask?.cancel()
        idleReaperTask = nil
    }

    public func evictIdleModels(now: Date = Date()) async -> [String] {
        var evicted: [String] = []
        for id in Array(lruOrderGPU) {
            guard descriptions[id]?.isPinned != true,
                  activeGenerationCounts[id, default: 0] == 0 else {
                continue
            }
            let perModelOverride: TimeInterval? = {
                guard let path = descriptions[id]?.modelPath else { return nil }
                let dirURL = HeylookConfig.resolveModelDirectoryURL(from: path)
                guard let raw = HeylookConfig.loadSidecar(in: dirURL)?.unloadAfterIdleSeconds else { return nil }
                return TimeInterval(raw)
            }()
            let effectiveTimeout: TimeInterval?
            if let perModelOverride {
                effectiveTimeout = perModelOverride > 0 ? perModelOverride : nil
            } else {
                effectiveTimeout = defaultIdleUnloadSeconds
            }
            guard let timeout = effectiveTimeout, timeout > 0 else { continue }
            let last = lastUsedAt[id] ?? .distantPast
            if now.timeIntervalSince(last) >= timeout {
                await unloadModel(id)
                evicted.append(id)
            }
        }
        return evicted
    }

    public func startMemoryPressureMonitor() {
        guard memoryPressureSource == nil else { return }
        let source = DispatchSource.makeMemoryPressureSource(eventMask: [.warning, .critical], queue: .global(qos: .utility))
        source.setEventHandler { [weak self, weak source] in
            guard let source else { return }
            let critical = source.data.contains(.critical)
            Task { [weak self] in
                _ = await self?.handleMemoryPressure(critical: critical)
            }
        }
        source.resume()
        memoryPressureSource = source
    }

    public func stopMemoryPressureMonitor() {
        memoryPressureSource?.cancel()
        memoryPressureSource = nil
    }

    public func handleMemoryPressure(critical: Bool) async -> [String] {
        let evictableIDs = lruOrderGPU.filter { id in
            descriptions[id]?.isPinned != true && activeGenerationCounts[id, default: 0] == 0
        }
        guard !evictableIDs.isEmpty else {
            if critical {
                _ = await clearAllCaches()
            }
            return []
        }
        let targets = critical ? evictableIDs : [evictableIDs[0]]
        for id in targets {
            await unloadModel(id)
        }
        if critical {
            _ = await clearAllCaches()
        }
        return targets
    }

    public func setPinned(_ pinned: Bool, for modelID: String) {
        guard var desc = descriptions[modelID] else { return }
        desc.isPinned = pinned
        descriptions[modelID] = desc
    }

    /// Computes reload-class field names that differ between the loaded snapshot and
    /// an updated `ModelSidecarConfig`, deriving directly from `ProviderConfigSchema.staleReloadFields`.
    public func staleReloadFields(
        for modelID: String,
        updatedSidecar: ModelSidecarConfig
    ) -> [String] {
        guard let desc = descriptions[modelID] else { return [] }
        let dirURL = HeylookConfig.resolveModelDirectoryURL(from: desc.modelPath)
        let currentConfig = updatedSidecar.toExplicitJSONDictionary()
        let snapshot = loadSnapshots[modelID]
            ?? (desc.isLoaded ? (HeylookConfig.loadSidecar(in: dirURL)?.toExplicitJSONDictionary() ?? [:]) : nil)
        let tplState = HeylookConfig.inspectChatTemplate(in: dirURL)
        return ProviderConfigSchema.staleReloadFields(
            provider: updatedSidecar.provider ?? desc.provider,
            loadedSnapshot: snapshot,
            currentConfig: currentConfig,
            chatTemplateStale: tplState.observedStale,
            loadedProvider: loadedProviders[modelID] ?? desc.provider
        )
    }

    public func loadedConfigSnapshot(for modelID: String) -> [String: JSONValue]? {
        loadSnapshots[modelID]
    }

    /// Runs live `RAMFitCalculator.assess` against a registered model with optional what-if overrides.
    public func assessRAMFit(
        for modelID: String,
        overrides: RAMFitOverrides = .init(),
        headroomGB: Double? = nil
    ) throws -> RAMFitReport {
        guard let desc = descriptions[modelID] else {
            throw ComputeSchedulerError.modelNotFound(modelID)
        }
        return RAMFitCalculator.assess(
            for: desc,
            overrides: overrides,
            headroomOverrideGB: headroomGB
        )
    }

    @discardableResult
    public func applySidecarUpdate(_ sidecar: ModelSidecarConfig, for modelID: String) throws -> EngineDescription {
        guard let existing = descriptions[modelID] else {
            throw ComputeSchedulerError.modelNotFound(modelID)
        }
        let updatedControls: ThinkingControls?
        if let explicitThinking = sidecar.supportsThinking, let controls = existing.thinkingControls {
            updatedControls = ThinkingControls(
                supportsThinking: explicitThinking,
                canDisableThinking: controls.canDisableThinking,
                defaultEnabled: controls.defaultEnabled,
                switchVariable: controls.switchVariable,
                depthVariable: controls.depthVariable,
                depthValues: controls.depthValues
            )
        } else {
            updatedControls = existing.thinkingControls
        }
        let updatedTemplateSource: ProvenanceField<String>
        let dirURL = HeylookConfig.resolveModelDirectoryURL(from: existing.modelPath)
        let fallbackTemplateSource = existing.templateSource.value == "chat_template.heylook.jinja"
            ? (existing.provider == .gguf ? "gguf_embedded" : "tokenizer_config.json")
            : existing.templateSource.value
        let inspectedChatTemplate = HeylookConfig.inspectChatTemplate(
            in: dirURL,
            fallbackSource: fallbackTemplateSource
        )
        if let customTemplate = sidecar.chatTemplatePath, !customTemplate.isEmpty {
            updatedTemplateSource = ProvenanceField(
                value: customTemplate,
                provenance: .configured,
                effect: .reload
            )
        } else if inspectedChatTemplate.hasOverride {
            updatedTemplateSource = ProvenanceField(
                value: inspectedChatTemplate.source,
                provenance: .configured,
                effect: .reload
            )
        } else if existing.templateSource.value == "chat_template.heylook.jinja" {
            updatedTemplateSource = ProvenanceField(
                value: inspectedChatTemplate.source,
                provenance: .derived,
                effect: .reload
            )
        } else {
            updatedTemplateSource = existing.templateSource
        }

        let updatedDrafter: ProvenanceField<String?>
        if sidecar.unsetKeys.contains("draft_model") || sidecar.unsetKeys.contains("draft_model_path") {
            updatedDrafter = ProvenanceField(value: nil, provenance: .configured, effect: .reload)
        } else if let draftModel = sidecar.draftModel, !draftModel.isEmpty {
            updatedDrafter = ProvenanceField(value: draftModel, provenance: .configured, effect: .reload)
        } else {
            updatedDrafter = existing.speculativeDrafter
        }

        let updated = EngineDescription(
            modelID: existing.modelID,
            provider: sidecar.provider ?? existing.provider,
            modelPath: existing.modelPath,
            architecture: existing.architecture,
            quantization: existing.quantization,
            computePlacement: sidecar.computePlacement.map {
                ProvenanceField(value: $0, provenance: .configured, effect: .reload, computePlacement: $0)
            } ?? existing.computePlacement,
            isPinned: sidecar.pinned ?? existing.isPinned,
            isLoaded: existing.isLoaded,
            contextSize: sidecar.ctxSize.map {
                ProvenanceField(value: $0, provenance: .configured, effect: .reload)
            } ?? existing.contextSize,
            flashAttention: sidecar.flashAttn.map {
                ProvenanceField(value: $0, provenance: .configured, effect: .reload)
            } ?? existing.flashAttention,
            supportsVision: sidecar.supportsVision.map {
                ProvenanceField(value: $0, provenance: .configured, effect: .reload)
            } ?? existing.supportsVision,
            supportsAudio: existing.supportsAudio,
            supportsEmbeddings: existing.supportsEmbeddings,
            supportsThinking: sidecar.supportsThinking.map {
                ProvenanceField(value: $0, provenance: .configured, effect: .perRequest)
            } ?? existing.supportsThinking,
            thinkingBudget: sidecar.sampling.thinkingBudget.map {
                ProvenanceField(value: $0, provenance: .configured, effect: .perRequest)
            } ?? existing.thinkingBudget,
            reasoningFormat: existing.reasoningFormat,
            thinkingControls: updatedControls,
            templateSource: updatedTemplateSource,
            speculativeDrafter: updatedDrafter,
            estimatedMemoryMB: existing.estimatedMemoryMB,
            tags: sidecar.tags.isEmpty ? existing.tags : sidecar.tags
        )
        descriptions[modelID] = updated
        return updated
    }

    public func activateModel(_ modelID: String, warm: Bool = false) async throws -> EngineDescription {
        guard var desc = descriptions[modelID] else {
            throw ComputeSchedulerError.modelNotFound(modelID)
        }
        let evictedIDs = planEvictionsIfActivating(desc)
        for evictedID in evictedIDs {
            await unloadModel(evictedID)
        }
        if warm, let provider = providers[modelID] {
            try await provider.preload()
            var refreshed = await provider.describe()
            refreshed.isLoaded = true
            refreshed.isPinned = desc.isPinned
            desc = refreshed
        } else {
            desc.isLoaded = true
        }
        descriptions[modelID] = desc
        let dirURL = HeylookConfig.resolveModelDirectoryURL(from: desc.modelPath)
        loadSnapshots[modelID] = HeylookConfig.loadSidecar(in: dirURL)?.toExplicitJSONDictionary() ?? [:]
        loadedProviders[modelID] = desc.provider
        let postEvicted = recordResidency(for: desc)
        for evictedID in postEvicted {
            loadSnapshots.removeValue(forKey: evictedID)
            loadedProviders.removeValue(forKey: evictedID)
            await providers[evictedID]?.unload()
        }
        return desc
    }

    /// Strict HTTP-facing unload: refuses with `ComputeSchedulerError.modelBusy` (HTTP `409`)
    /// whenever the target model currently has active generation traffic.
    public func tryUnloadModel(_ modelID: String) async throws {
        guard descriptions[modelID] != nil else { return }
        guard activeGenerationCounts[modelID, default: 0] == 0 else {
            throw ComputeSchedulerError.modelBusy(modelID)
        }
        await unloadModel(modelID)
    }

    public func unloadModel(_ modelID: String) async {
        guard var desc = descriptions[modelID] else { return }
        desc.isLoaded = false
        descriptions[modelID] = desc
        lruOrderGPU.removeAll { $0 == modelID }
        loadedANE.remove(modelID)
        lastUsedAt.removeValue(forKey: modelID)
        loadSnapshots.removeValue(forKey: modelID)
        loadedProviders.removeValue(forKey: modelID)
        await providers[modelID]?.unload()
    }

    public func unloadAllModels() async {
        stopIdleReaper()
        stopMemoryPressureMonitor()
        let allIDs = Array(descriptions.keys)
        for id in allIDs {
            if var desc = descriptions[id] {
                desc.isLoaded = false
                descriptions[id] = desc
            }
        }
        lruOrderGPU.removeAll()
        loadedANE.removeAll()
        activeGenerationCounts.removeAll()
        lastUsedAt.removeAll()
        loadSnapshots.removeAll()
        loadedProviders.removeAll()
        for (_, provider) in providers {
            await provider.unload()
        }
        for (_, asrProvider) in auxiliaryASRProviders {
            await asrProvider.unload()
        }
        auxiliaryASRProviders.removeAll()
    }

    /// Acquires a compute lease on either the ANE Co-Resident Lane (concurrent) or Metal GPU GenerationGate.
    /// Automatically protects `modelID` from eviction/unload for the duration of the operation.
    public func withComputeLease<T: Sendable>(
        for modelID: String,
        operation: @Sendable () async throws -> T
    ) async throws -> T {
        let desc = try await activateModel(modelID, warm: false)
        beginGeneration(for: modelID)
        defer { endGeneration(for: modelID) }

        let usesANELane = desc.computePlacement.value.runsOnNeuralEngineLane
        if usesANELane {
            activeANETasks += 1
            defer { activeANETasks -= 1 }
            return try await operation()
        }

        return try await withGPUGateLease(operation: operation)
    }

    /// Serializes GPU-bound embedding execution on the exact `GenerationGate` used by GPU LLMs,
    /// preventing Metal buffer/command-queue contention during concurrent multimodal indexing + chat.
    public func withGPUEmbeddingLease<T: Sendable>(
        operation: @Sendable () async throws -> T
    ) async throws -> T {
        try await withGPUGateLease(operation: operation)
    }

    private func withGPUGateLease<T: Sendable>(
        operation: @Sendable () async throws -> T
    ) async throws -> T {
        if gpuGateBusy {
            guard gpuWaiters.count < maxQueueDepth else {
                throw ComputeSchedulerError.queueOverloaded(
                    depth: gpuWaiters.count,
                    maxDepth: maxQueueDepth
                )
            }
            await withCheckedContinuation { (cont: CheckedContinuation<Void, Never>) in
                gpuWaiters.append(cont)
            }
        } else {
            gpuGateBusy = true
        }

        defer {
            if let next = gpuWaiters.first {
                gpuWaiters.removeFirst()
                next.resume()
            } else {
                gpuGateBusy = false
            }
        }

        return try await operation()
    }

    public func provider(for modelID: String) throws -> any InferenceProvider {
        guard let provider = providers[modelID] else {
            throw ComputeSchedulerError.modelNotFound(modelID)
        }
        return provider
    }

    public func voiceASRSummary() -> VoiceASRSummary {
        let explicitASRs = descriptions.values
            .filter { $0.supportsAudio.value || $0.tags.contains("asr") || $0.tags.contains("speech") }
            .sorted { $0.modelID.localizedStandardCompare($1.modelID) == .orderedAscending }

        var availableIDs: [String] = []
        var defaultModel: String?
        var backend = "unavailable"

        let nativeSpeechModels = explicitASRs.filter { desc in
            guard let manifest = try? CoreAIBundleManifest.inspect(at: URL(fileURLWithPath: desc.modelPath)) else {
                return false
            }
            #if canImport(CoreAISpeech)
            return manifest.isSpeechRecognizer
            #else
            return false
            #endif
        }
        for m in nativeSpeechModels {
            availableIDs.append(m.modelID)
        }
        if let first = nativeSpeechModels.first {
            defaultModel = first.modelID
            backend = "coreai_speech"
        }

        if SpeechTranscriptionService.isSystemSpeechAvailable {
            if !availableIDs.contains(SpeechTranscriptionService.systemSpeechModelID) {
                availableIDs.append(SpeechTranscriptionService.systemSpeechModelID)
            }
            if defaultModel == nil {
                defaultModel = SpeechTranscriptionService.systemSpeechModelID
                backend = "apple_speech_transcriber"
            }
        }

        return VoiceASRSummary(
            available: !availableIDs.isEmpty,
            defaultModel: defaultModel,
            backend: backend,
            models: availableIDs
        )
    }

    public func resolveASRProvider(
        preferredModelID: String? = nil
    ) throws -> (provider: CoreAIProvider, isRegisteredInCatalog: Bool) {
        if let preferred = preferredModelID, !preferred.isEmpty {
            if preferred == SpeechTranscriptionService.systemSpeechModelID {
                guard SpeechTranscriptionService.isSystemSpeechAvailable else {
                    throw ProviderExecutionError.runtimeUnavailable(
                        modelID: preferred,
                        detail: "Apple SpeechTranscriber is unavailable on this host."
                    )
                }
                if let registered = providers[preferred] as? CoreAIProvider {
                    return (registered, true)
                }
                if let aux = auxiliaryASRProviders[preferred] {
                    return (aux, false)
                }
                let sysProvider = CoreAIProvider(description: SpeechTranscriptionService.systemSpeechDescription())
                auxiliaryASRProviders[preferred] = sysProvider
                return (sysProvider, false)
            }
            if let explicit = providers[preferred] as? CoreAIProvider {
                return (explicit, true)
            }
            throw ComputeSchedulerError.modelNotFound(preferred)
        }

        let explicitASRs = descriptions.values
            .filter { $0.supportsAudio.value || $0.tags.contains("asr") || $0.tags.contains("speech") }
            .sorted { $0.modelID.localizedStandardCompare($1.modelID) == .orderedAscending }

        for desc in explicitASRs {
            if let manifest = try? CoreAIBundleManifest.inspect(at: URL(fileURLWithPath: desc.modelPath)),
               let provider = providers[desc.modelID] as? CoreAIProvider {
                #if canImport(CoreAISpeech)
                if manifest.isSpeechRecognizer {
                    return (provider, true)
                }
                #endif
            }
        }

        if SpeechTranscriptionService.isSystemSpeechAvailable {
            let sysID = SpeechTranscriptionService.systemSpeechModelID
            if let registered = providers[sysID] as? CoreAIProvider {
                return (registered, true)
            }
            if let aux = auxiliaryASRProviders[sysID] {
                return (aux, false)
            }
            let sysProvider = CoreAIProvider(description: SpeechTranscriptionService.systemSpeechDescription())
            auxiliaryASRProviders[sysID] = sysProvider
            return (sysProvider, false)
        }

        if let fallbackDesc = explicitASRs.first,
           let provider = providers[fallbackDesc.modelID] as? CoreAIProvider {
            return (provider, true)
        }

        throw ProviderExecutionError.runtimeUnavailable(
            modelID: preferredModelID ?? SpeechTranscriptionService.systemSpeechModelID,
            detail: "No compiled CoreAISpeech .aimodel bundle or Apple SpeechTranscriber is available on this host."
        )
    }

    public func transcribeVoice(
        wavData: Data,
        languageHint: String = "en",
        preferredASRModelID: String? = nil
    ) async throws -> ANESpeechTranscriptionResult {
        let resolved = try resolveASRProvider(preferredModelID: preferredASRModelID)
        if resolved.isRegisteredInCatalog {
            return try await withComputeLease(for: resolved.provider.modelID) {
                try await resolved.provider.transcribeAudio(
                    wavData: wavData,
                    languageHint: languageHint
                )
            }
        }
        activeANETasks += 1
        loadedANE.insert(resolved.provider.modelID)
        defer { activeANETasks -= 1 }
        return try await resolved.provider.transcribeAudio(
            wavData: wavData,
            languageHint: languageHint
        )
    }

    public func metrics() -> SchedulerMetrics {
        let pinned = descriptions.values.filter(\.isPinned).map(\.modelID).sorted()
        return SchedulerMetrics(
            gpuGateBusy: gpuGateBusy,
            gpuQueueDepth: gpuWaiters.count,
            maxQueueDepth: maxQueueDepth,
            activeANETasks: activeANETasks,
            loadedGPUModels: lruOrderGPU,
            loadedANEModels: loadedANE.sorted(),
            pinnedModels: pinned
        )
    }

    private func planEvictionsIfActivating(_ desc: EngineDescription) -> [String] {
        guard !desc.computePlacement.value.runsOnNeuralEngineLane else { return [] }
        if lruOrderGPU.contains(desc.modelID) { return [] }

        var simulated = lruOrderGPU + [desc.modelID]
        var toEvict: [String] = []

        func isEvictable(_ id: String) -> Bool {
            id != desc.modelID
                && descriptions[id]?.isPinned != true
                && activeGenerationCounts[id, default: 0] == 0
        }

        // 1. Enforce maxLoadedGPUModels limit (never evicting pinned or actively-generating models)
        while simulated.count > maxLoadedGPUModels {
            guard let candidateIdx = simulated.firstIndex(where: isEvictable) else { break }
            toEvict.append(simulated.remove(at: candidateIdx))
        }

        // 2. Enforce live Metal headroom before keeping multiple GPU models co-resident
        let residentOthers = simulated.filter { $0 != desc.modelID }
        if !residentOthers.isEmpty {
            let incomingFit = RAMFitCalculator.assess(for: desc)
            let incomingFootprint = incomingFit.weightsGB + incomingFit.mmprojGB + incomingFit.drafterGB + incomingFit.kvGB
            let mem = RAMFitCalculator.liveMemorySnapshot()
            // Reclaimable RAM already excludes current wired GPU models; check if incoming fits in remaining headroom
            var availableForIncoming = min(mem.reclaimableGB, mem.workingSetGB)
            while availableForIncoming < incomingFootprint + 2.0 {
                guard let candidateIdx = simulated.firstIndex(where: isEvictable) else { break }
                let evictID = simulated.remove(at: candidateIdx)
                toEvict.append(evictID)
                if let evDesc = descriptions[evictID] {
                    let evFit = RAMFitCalculator.assess(for: evDesc)
                    availableForIncoming += evFit.weightsGB + evFit.mmprojGB + evFit.drafterGB
                } else {
                    availableForIncoming += 4.0
                }
            }
        }

        return toEvict
    }

    @discardableResult
    private func recordResidency(for desc: EngineDescription) -> [String] {
        if desc.computePlacement.value.runsOnNeuralEngineLane {
            loadedANE.insert(desc.modelID)
            return []
        }
        lruOrderGPU.removeAll { $0 == desc.modelID }
        lruOrderGPU.append(desc.modelID)
        lastUsedAt[desc.modelID] = Date()

        var evictedIDs: [String] = []
        while lruOrderGPU.count > maxLoadedGPUModels {
            guard let candidateIdx = lruOrderGPU.firstIndex(where: { id in
                descriptions[id]?.isPinned != true
                    && id != desc.modelID
                    && activeGenerationCounts[id, default: 0] == 0
            }) else {
                break
            }
            let evictedID = lruOrderGPU.remove(at: candidateIdx)
            if var evicted = descriptions[evictedID] {
                evicted.isLoaded = false
                descriptions[evictedID] = evicted
            }
            evictedIDs.append(evictedID)
        }
        return evictedIDs
    }
}
