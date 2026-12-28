import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import Observation
import UniformTypeIdentifiers
import HeylookCore
import HeylookEmbeddings
import HeylookEngines
import HeylookServer

/// Staged multimodal attachment supporting optional ≤2048px max-edge downscaling (`Shrink` vs `Full res`)
/// and in-session multi-turn replay across Chat turns.
public struct StagedChatAttachment: Identifiable, Sendable, Equatable {
    public let id: String
    public let kind: MessagesRequest.MediaKind
    public let mimeType: String
    public let filename: String
    public let originalData: Data
    public let shrunk2048Data: Data?
    public let shrunkMimeType: String?
    public let originalPixelWidth: Int?
    public let originalPixelHeight: Int?
    public let shrunkPixelWidth: Int?
    public let shrunkPixelHeight: Int?
    public var useShrunk2048: Bool

    public init(
        id: String = UUID().uuidString,
        kind: MessagesRequest.MediaKind,
        mimeType: String,
        filename: String,
        originalData: Data,
        shrunk2048Data: Data? = nil,
        shrunkMimeType: String? = nil,
        originalPixelWidth: Int? = nil,
        originalPixelHeight: Int? = nil,
        shrunkPixelWidth: Int? = nil,
        shrunkPixelHeight: Int? = nil,
        useShrunk2048: Bool? = nil
    ) {
        self.id = id
        self.kind = kind
        self.mimeType = mimeType
        self.filename = filename
        self.originalData = originalData
        self.shrunk2048Data = shrunk2048Data
        self.shrunkMimeType = shrunkMimeType
        self.originalPixelWidth = originalPixelWidth
        self.originalPixelHeight = originalPixelHeight
        self.shrunkPixelWidth = shrunkPixelWidth
        self.shrunkPixelHeight = shrunkPixelHeight
        self.useShrunk2048 = useShrunk2048 ?? (shrunk2048Data != nil)
    }

    public var canToggleShrink: Bool {
        kind == .image && shrunk2048Data != nil
    }

    public var effectiveData: Data {
        if useShrunk2048, let shrunk2048Data {
            return shrunk2048Data
        }
        return originalData
    }

    public var effectiveMimeType: String {
        if useShrunk2048, shrunk2048Data != nil, let shrunkMimeType {
            return shrunkMimeType
        }
        return mimeType
    }

    public var dimensionsLabel: String? {
        if useShrunk2048, let sw = shrunkPixelWidth, let sh = shrunkPixelHeight {
            return "\(sw)×\(sh)"
        }
        if let ow = originalPixelWidth, let oh = originalPixelHeight {
            return "\(ow)×\(oh)"
        }
        return nil
    }

    public var wireAttachment: MessagesRequest.MediaAttachment {
        MessagesRequest.MediaAttachment(
            id: id,
            kind: kind,
            mimeType: effectiveMimeType,
            base64Data: effectiveData.base64EncodedString(),
            filename: filename
        )
    }

    public static func make(
        kind: MessagesRequest.MediaKind,
        mimeType: String,
        filename: String,
        data: Data
    ) -> StagedChatAttachment {
        guard kind == .image,
              let source = CGImageSourceCreateWithData(data as CFData, nil),
              let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let width = props[kCGImagePropertyPixelWidth] as? Int,
              let height = props[kCGImagePropertyPixelHeight] as? Int,
              width > 0, height > 0 else {
            return StagedChatAttachment(
                kind: kind,
                mimeType: mimeType,
                filename: filename,
                originalData: data
            )
        }

        guard max(width, height) > 2048 else {
            return StagedChatAttachment(
                kind: .image,
                mimeType: mimeType,
                filename: filename,
                originalData: data,
                originalPixelWidth: width,
                originalPixelHeight: height
            )
        }

        let thumbOpts: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
            kCGImageSourceThumbnailMaxPixelSize: 2048
        ]
        guard let cgThumb = CGImageSourceCreateThumbnailAtIndex(source, 0, thumbOpts as CFDictionary) else {
            return StagedChatAttachment(
                kind: .image,
                mimeType: mimeType,
                filename: filename,
                originalData: data,
                originalPixelWidth: width,
                originalPixelHeight: height
            )
        }

        let mutableData = NSMutableData()
        let outUTType = mimeType == "image/png" ? UTType.png.identifier : UTType.jpeg.identifier
        let outMime = mimeType == "image/png" ? "image/png" : "image/jpeg"
        if let dest = CGImageDestinationCreateWithData(mutableData, outUTType as CFString, 1, nil) {
            let destProps: [CFString: Any] = outMime == "image/jpeg"
                ? [kCGImageDestinationLossyCompressionQuality: 0.9]
                : [:]
            CGImageDestinationAddImage(dest, cgThumb, destProps as CFDictionary)
            if CGImageDestinationFinalize(dest) {
                return StagedChatAttachment(
                    kind: .image,
                    mimeType: mimeType,
                    filename: filename,
                    originalData: data,
                    shrunk2048Data: mutableData as Data,
                    shrunkMimeType: outMime,
                    originalPixelWidth: width,
                    originalPixelHeight: height,
                    shrunkPixelWidth: cgThumb.width,
                    shrunkPixelHeight: cgThumb.height,
                    useShrunk2048: true
                )
            }
        }

        return StagedChatAttachment(
            kind: .image,
            mimeType: mimeType,
            filename: filename,
            originalData: data,
            originalPixelWidth: width,
            originalPixelHeight: height
        )
    }
}

public enum DestructiveActionPrompt: Identifiable, Equatable, Sendable {
    case clearEmbeddingIndex
    case unloadAllModels
    case deleteConversation(id: String, title: String)
    case deleteNotebook(id: String, title: String)
    case deleteMessage(id: String, conversationID: String)
    case deletePreset(id: String, name: String)
    case clearAllConversationsAndNotebooks

    public var id: String {
        switch self {
        case .clearEmbeddingIndex:
            return "clearEmbeddingIndex"
        case .unloadAllModels:
            return "unloadAllModels"
        case .deleteConversation(let id, _):
            return "deleteConversation:\(id)"
        case .deleteNotebook(let id, _):
            return "deleteNotebook:\(id)"
        case .deleteMessage(let id, _):
            return "deleteMessage:\(id)"
        case .deletePreset(let id, _):
            return "deletePreset:\(id)"
        case .clearAllConversationsAndNotebooks:
            return "clearAllConversationsAndNotebooks"
        }
    }

    public var title: String {
        switch self {
        case .clearEmbeddingIndex:
            return "Clear Embedding Index?"
        case .unloadAllModels:
            return "Unload All Resident Models?"
        case .deleteConversation:
            return "Delete Conversation?"
        case .deleteNotebook:
            return "Delete Notebook?"
        case .deleteMessage:
            return "Delete Message?"
        case .deletePreset:
            return "Delete Preset?"
        case .clearAllConversationsAndNotebooks:
            return "Clear All Conversations & Notebooks?"
        }
    }

    public var confirmLabel: String {
        switch self {
        case .clearEmbeddingIndex:
            return "Clear Index"
        case .unloadAllModels:
            return "Unload All Models"
        case .deleteConversation:
            return "Delete Conversation"
        case .deleteNotebook:
            return "Delete Notebook"
        case .deleteMessage:
            return "Delete Message"
        case .deletePreset:
            return "Delete Preset"
        case .clearAllConversationsAndNotebooks:
            return "Clear All Data"
        }
    }

    public var message: String {
        switch self {
        case .clearEmbeddingIndex:
            return "This removes all indexed artifacts and Matryoshka vectors from VectorStore SQLite."
        case .unloadAllModels:
            return "This unloads all GPU and ANE models, clears Metal/ANE caches, and terminates llama-server subprocesses."
        case .deleteConversation(_, let title):
            return "Permanently delete \"\(title)\" and all of its messages?"
        case .deleteNotebook(_, let title):
            return "Permanently delete notebook \"\(title)\"?"
        case .deleteMessage:
            return "Remove this message from the conversation? Surrounding turns will be preserved."
        case .deletePreset(_, let name):
            return "Permanently delete preset \"\(name)\"?"
        case .clearAllConversationsAndNotebooks:
            return "Permanently delete all conversations, messages, media blobs, turn stats, and notebooks? Saved presets and indexed embeddings are preserved."
        }
    }
}

public enum StructuredOutputMode: String, CaseIterable, Identifiable, Sendable {
    case text = "text"
    case jsonObject = "json_object"
    case jsonSchema = "json_schema"

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .text: return "Text"
        case .jsonObject: return "JSON Object"
        case .jsonSchema: return "JSON Schema"
        }
    }
}

public struct StagedImagePlanEstimate: Sendable, Equatable {
    public let resizedWidth: Int
    public let resizedHeight: Int
    public let estimatedTokens: Int
    public let tokenCap: Int

    public init(resizedWidth: Int, resizedHeight: Int, estimatedTokens: Int, tokenCap: Int) {
        self.resizedWidth = resizedWidth
        self.resizedHeight = resizedHeight
        self.estimatedTokens = estimatedTokens
        self.tokenCap = tokenCap
    }
}

public enum EmbeddingsSubMode: String, CaseIterable, Identifiable, Sendable {
    case search = "Media Search"
    case compareMatrix = "N×N Compare"
    case evalLab = "Embedding Lab"

    public var id: String { rawValue }

    public var icon: String {
        switch self {
        case .search: return "magnifyingglass"
        case .compareMatrix: return "square.grid.3x3.fill"
        case .evalLab: return "chart.bar.xaxis"
        }
    }
}

public struct CompareMatrixItem: Identifiable, Sendable, Equatable {
    public let id: String
    public var label: String
    public var kind: ArtifactKind
    public var textContent: String
    public var fileURL: URL?

    public init(
        id: String = UUID().uuidString,
        label: String,
        kind: ArtifactKind = .text,
        textContent: String = "",
        fileURL: URL? = nil
    ) {
        self.id = id
        self.label = label
        self.kind = kind
        self.textContent = textContent
        self.fileURL = fileURL
    }
}

public struct EmbeddingLabConfigRun: Identifiable, Sendable, Equatable {
    public let id: String
    public let label: String
    public let checkpointName: String
    public let computePresetLabel: String
    public let shortPlacementBadge: String
    public let metricsByDim: [EmbeddingLabRunner.DimensionMetrics]
    public let meanTop1Margin: Double
    public let worstTop1Margin: Double
    public let evalLatencyMs: Double
    public let aneMemoryMB: Int
    public let gpuMemoryMB: Int
    public let timestampUnixMs: Int64

    public init(
        id: String = UUID().uuidString,
        label: String,
        checkpointName: String,
        computePresetLabel: String,
        shortPlacementBadge: String,
        metricsByDim: [EmbeddingLabRunner.DimensionMetrics],
        meanTop1Margin: Double,
        worstTop1Margin: Double,
        evalLatencyMs: Double,
        aneMemoryMB: Int,
        gpuMemoryMB: Int,
        timestampUnixMs: Int64 = SQLiteStore.nowMillis()
    ) {
        self.id = id
        self.label = label
        self.checkpointName = checkpointName
        self.computePresetLabel = computePresetLabel
        self.shortPlacementBadge = shortPlacementBadge
        self.metricsByDim = metricsByDim
        self.meanTop1Margin = meanTop1Margin
        self.worstTop1Margin = worstTop1Margin
        self.evalLatencyMs = evalLatencyMs
        self.aneMemoryMB = aneMemoryMB
        self.gpuMemoryMB = gpuMemoryMB
        self.timestampUnixMs = timestampUnixMs
    }
}

public enum PerfTimeWindow: String, CaseIterable, Identifiable, Sendable {
    case oneHour = "1h"
    case sixHours = "6h"
    case twentyFourHours = "24h"
    case sevenDays = "7d"

    public var id: String { rawValue }

    public var label: String { rawValue }
}

public typealias WorkbenchShellController = HeylookWorkbenchViewModel

/// Lean `@Observable` shell coordinator delegating domain work to modular controllers:
/// - `chat: ChatController` + `chatSettings: DocumentSettingsController`
/// - `notebookPresets: NotebookAndPresetsController` + `notebookSettings: DocumentSettingsController`
/// - `embeddings: EmbeddingsStudioController`
/// - `modelsPerf: ModelsAndPerfController`
///
/// Zero background 3-second polling: metrics, perf profiles, and observability update strictly on
/// demand and after model/generation lifecycle events.
@MainActor
@Observable
public final class HeylookWorkbenchViewModel {
    // MARK: - Core Services & Shell Navigation

    public let store: SQLiteStore
    public let vectorStore: VectorStore
    public let scheduler: ComputeScheduler
    public let registry: RequestRegistry
    public let router: HeylookRouter
    public let server: HeylookHTTPServer

    public var activeSurface: HeylookSurface = .chat {
        didSet {
            guard oldValue != activeSurface else { return }
            handleActiveSurfaceTransition(from: oldValue, to: activeSurface)
        }
    }

    public var showLoadPanel: Bool = false
    public var showInspector: Bool = true
    public var pendingConfirmation: DestructiveActionPrompt?
    public var statusBanner: String?
    public var lastChatError: String?

    // MARK: - Focused Domain Controllers

    public let chatSettings: DocumentSettingsController
    public let notebookSettings: DocumentSettingsController
    public let chat: ChatController
    public let notebookPresets: NotebookAndPresetsController
    public let embeddings: EmbeddingsStudioController
    public let modelsPerf: ModelsAndPerfController

    /// Returns the settings controller belonging to the active document surface (`chatSettings` vs `notebookSettings`).
    public var activeDocumentSettings: DocumentSettingsController {
        activeSurface == .notebook ? notebookSettings : chatSettings
    }

    @ObservationIgnored private var storeMutationTask: Task<Void, Never>?

    public init(
        autoBootstrap: Bool = true,
        store: SQLiteStore? = nil,
        vectorStore: VectorStore? = nil,
        config: HeylookConfig? = nil,
        embeddingEngine: (any EmbeddingEngine)? = nil
    ) {
        let dbURL = HeylookConfig.defaultStoreURL
        let vecDbURL = HeylookConfig.defaultVectorStoreURL
        let cfg = config ?? HeylookConfig.loadDefault()
        let sqliteStore = store
            ?? (try? SQLiteStore(databaseURL: dbURL))
            ?? (try! SQLiteStore(databaseURL: URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("heylook_fallback.sqlite")))
        let vecStore = vectorStore
            ?? (try? VectorStore(databaseURL: vecDbURL))
            ?? (try! VectorStore(databaseURL: URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("heylook_vec_fallback.sqlite")))
        let computeScheduler = ComputeScheduler(maxLoadedGPUModels: cfg.maxLoadedModels, maxQueueDepth: cfg.maxQueueDepth)
        let reqRegistry = RequestRegistry.shared

        self.store = sqliteStore
        self.vectorStore = vecStore
        self.scheduler = computeScheduler
        self.registry = reqRegistry

        let embControllerInitEngine = embeddingEngine ?? NativeMLXEmbeddingGemma2.makeBestAvailableEngine(computeOptions: .hybridANETowers)
        let httpRouter = HeylookRouter(
            store: sqliteStore,
            scheduler: computeScheduler,
            registry: reqRegistry,
            embeddingEngine: embeddingEngine,
            bindHost: cfg.serverHost,
            allowedHosts: cfg.allowedHosts,
            adminToken: cfg.adminToken ?? ProcessInfo.processInfo.environment["HEYLOOK_ADMIN_TOKEN"],
            isReadOnlyConfig: HeylookConfig.isReadOnlyModelConfig
        )
        self.router = httpRouter
        self.server = HeylookHTTPServer(
            router: httpRouter,
            host: cfg.serverHost,
            port: UInt16(cfg.serverPort)
        )

        self.chatSettings = DocumentSettingsController(scopeKind: .conversation, store: sqliteStore)
        self.notebookSettings = DocumentSettingsController(scopeKind: .notebook, store: sqliteStore)
        self.chat = ChatController(
            store: sqliteStore,
            scheduler: computeScheduler,
            registry: reqRegistry,
            chatSettings: self.chatSettings,
            localService: httpRouter.service
        )
        self.notebookPresets = NotebookAndPresetsController(
            store: sqliteStore,
            scheduler: computeScheduler,
            registry: reqRegistry,
            notebookSettings: self.notebookSettings,
            localService: httpRouter.service
        )
        self.embeddings = EmbeddingsStudioController(
            vectorStore: vecStore,
            router: httpRouter,
            embeddingEngine: embControllerInitEngine
        )
        self.modelsPerf = ModelsAndPerfController(
            config: cfg,
            store: sqliteStore,
            scheduler: computeScheduler,
            router: httpRouter,
            server: self.server
        )

        wireControllers()

        if autoBootstrap {
            Task {
                await bootstrap()
            }
        }
    }

    private func wireControllers() {
        chatSettings.activeModelProvider = { [weak self] in self?.modelsPerf.activeModelDescription }
        chatSettings.livePresetsProvider = { [weak self] in self?.notebookPresets.presets ?? [] }
        chatSettings.onPresetsChanged = { [weak self] next in
            self?.notebookPresets.presets = next
        }
        chatSettings.onPersistDocumentParams = { [weak self] docID, params, presetID in
            self?.chat.persistConversationParamsCallback(docID: docID, params: params, appliedPresetID: presetID)
        }
        chatSettings.onPersistDocumentSystemPrompt = { [weak self] docID, prompt in
            self?.chat.persistConversationSystemPromptCallback(docID: docID, systemPrompt: prompt)
        }
        chatSettings.onSchedulePromptPreview = { [weak self] in
            if self?.chat.showPromptPreview == true {
                self?.chat.schedulePromptPreviewRefresh()
            }
        }
        chatSettings.onStatusMessage = { [weak self] msg in self?.statusBanner = msg }
        chatSettings.onErrorMessage = { [weak self] msg in self?.lastChatError = msg }
        chatSettings.onRequestDeletePresetConfirmation = { [weak self] preset in
            self?.pendingConfirmation = .deletePreset(id: preset.id, name: preset.name)
        }

        notebookSettings.activeModelProvider = { [weak self] in self?.modelsPerf.activeModelDescription }
        notebookSettings.livePresetsProvider = { [weak self] in self?.notebookPresets.presets ?? [] }
        notebookSettings.onPresetsChanged = { [weak self] next in
            self?.notebookPresets.presets = next
        }
        notebookSettings.onPersistDocumentParams = { [weak self] docID, params, presetID in
            self?.notebookPresets.persistNotebookParamsCallback(docID: docID, params: params, appliedPresetID: presetID)
        }
        notebookSettings.onPersistDocumentSystemPrompt = { [weak self] docID, prompt in
            self?.notebookPresets.persistNotebookSystemPromptCallback(docID: docID, systemPrompt: prompt)
        }
        notebookSettings.onStatusMessage = { [weak self] msg in self?.statusBanner = msg }
        notebookSettings.onErrorMessage = { [weak self] msg in self?.lastChatError = msg }
        notebookSettings.onRequestDeletePresetConfirmation = { [weak self] preset in
            self?.pendingConfirmation = .deletePreset(id: preset.id, name: preset.name)
        }

        chat.configureDependencies(
            remoteBackend: { [weak self] in self?.modelsPerf.activeRemoteBackend },
            connectedRemoteServerURL: { [weak self] in self?.modelsPerf.connectedRemoteServerURL },
            registeredModels: { [weak self] in self?.modelsPerf.registeredModels ?? [] },
            generationModels: { [weak self] in self?.modelsPerf.generationModels ?? [] },
            activeModelID: { [weak self] in self?.modelsPerf.selectedModelID ?? "" },
            activeModel: { [weak self] in self?.modelsPerf.activeModelDescription },
            activeEngineContract: { [weak self] in
                guard let self else { return nil }
                return await self.modelsPerf.activeEngineContract(for: self.modelsPerf.selectedModelID)
            },
            sidecarLoader: { [weak self] desc in
                self?.modelsPerf.loadSidecarConfig(for: desc) ?? ModelSidecarConfig()
            }
        )
        chat.onSelectModelID = { [weak self] id in self?.modelsPerf.selectedModelID = id }
        chat.onStatusMessage = { [weak self] msg in self?.statusBanner = msg }
        chat.onErrorMessage = { [weak self] msg in self?.lastChatError = msg }
        chat.onSwitchToChatSurface = { [weak self] in self?.activeSurface = .chat }
        chat.onGenerationCompleted = { [weak self] in
            await self?.modelsPerf.refreshMetrics()
        }

        notebookPresets.configureDependencies(
            remoteBackend: { [weak self] in self?.modelsPerf.activeRemoteBackend },
            activeModelID: { [weak self] in self?.modelsPerf.selectedModelID ?? "" },
            activeModel: { [weak self] in self?.modelsPerf.activeModelDescription },
            generationModels: { [weak self] in self?.modelsPerf.generationModels ?? [] },
            activeEngineContract: { [weak self] in
                guard let self else { return nil }
                return await self.modelsPerf.activeEngineContract(for: self.modelsPerf.selectedModelID)
            }
        )
        notebookPresets.onSelectModelID = { [weak self] id in self?.modelsPerf.selectedModelID = id }
        notebookPresets.onStatusMessage = { [weak self] msg in self?.statusBanner = msg }
        notebookPresets.onErrorMessage = { [weak self] msg in self?.lastChatError = msg }
        notebookPresets.onPresetsUpdated = { [weak self] in
            self?.chatSettings.recomputeDriftState()
            self?.notebookSettings.recomputeDriftState()
        }
        notebookPresets.onSendToChatRequested = { [weak self] conv in
            guard let self else { return }
            self.chat.conversations = (try? self.store.listConversations()) ?? self.chat.conversations
            self.chat.selectConversation(conv.id)
            self.activeSurface = .chat
        }
        notebookPresets.onGenerationCompleted = { [weak self] in
            await self?.modelsPerf.refreshMetrics()
        }

        embeddings.onStatusMessage = { [weak self] msg in self?.statusBanner = msg }

        modelsPerf.onStatusMessage = { [weak self] msg in self?.statusBanner = msg }
        modelsPerf.onModelsChanged = { [weak self] _ in
            self?.chat.refreshASRAvailability()
        }
        modelsPerf.onSelectedModelChanged = { [weak self] _, desc in
            guard let self else { return }
            if self.chat.showPromptPreview {
                self.chat.schedulePromptPreviewRefresh()
            }
            if self.activeSurface == .notebook {
                _ = self.notebookSettings.reconcileSettings(for: desc, engineContract: nil)
            } else {
                _ = self.chatSettings.reconcileSettings(for: desc, engineContract: nil)
            }
        }
        modelsPerf.onRefreshANEReportsIfNeeded = { [weak self] in
            await self?.embeddings.refreshComputeReportsIfNeeded()
        }
        modelsPerf.onUnloadEmbeddingEngine = { [weak self] in
            await self?.embeddings.unloadActiveEngine()
        }
        modelsPerf.onSchedulePromptPreview = { [weak self] in
            if self?.chat.showPromptPreview == true {
                self?.chat.schedulePromptPreviewRefresh()
            }
        }
        modelsPerf.onRemoteBackendChanged = { [weak self] remote in
            guard let self else { return }
            if let remote {
                self.embeddings.embeddingServerURLString = remote.baseURL.absoluteString
                await self.notebookPresets.syncWithRemoteBackend(remote)
                await self.chat.syncWithRemoteBackend(remote)
                self.wireRemotePresetCallbacks(remote)
            } else {
                self.wireRemotePresetCallbacks(nil)
                self.refreshStoreData()
            }
        }
    }

    private func wireRemotePresetCallbacks(_ remote: RemoteWorkbenchBackend?) {
        if let remote {
            let createHandler: (PresetRecord) async throws -> PresetRecord = { record in
                let dto = try await remote.createPreset(
                    name: record.name,
                    systemPrompt: record.systemPrompt,
                    params: record.settings
                )
                return PresetRecord(
                    id: dto.id,
                    name: dto.name,
                    scope: record.scope,
                    settings: dto.params.settings,
                    systemPrompt: dto.systemPrompt,
                    description: record.description
                )
            }
            let updateHandler: (PresetRecord) async throws -> PresetRecord = { record in
                let dto = try await remote.updatePreset(
                    id: record.id,
                    name: record.name,
                    systemPrompt: record.systemPrompt,
                    params: record.settings
                )
                return PresetRecord(
                    id: dto.id,
                    name: dto.name,
                    scope: record.scope,
                    settings: dto.params.settings,
                    systemPrompt: dto.systemPrompt,
                    description: record.description
                )
            }
            chatSettings.remoteCreatePresetHandler = createHandler
            chatSettings.remoteUpdatePresetHandler = updateHandler
            notebookSettings.remoteCreatePresetHandler = createHandler
            notebookSettings.remoteUpdatePresetHandler = updateHandler
        } else {
            chatSettings.remoteCreatePresetHandler = nil
            chatSettings.remoteUpdatePresetHandler = nil
            notebookSettings.remoteCreatePresetHandler = nil
            notebookSettings.remoteUpdatePresetHandler = nil
        }
    }

    // MARK: - Bootstrap, Lifecycle & Surface Transitions (Zero Polling)

    public func bootstrap() async {
        notebookPresets.seedDefaultPresetsIfNeeded()

        let discovered = modelsPerf.config.discoverConfiguredModels()
        await scheduler.registerDiscoveredModels(discovered)

        modelsPerf.registeredModels = await scheduler.listModels()
        if modelsPerf.selectedModelID.isEmpty {
            modelsPerf.selectedModelID = modelsPerf.generationModels.first(where: { $0.isLoaded })?.modelID
                ?? modelsPerf.generationModels.first?.modelID
                ?? modelsPerf.registeredModels.first?.modelID
                ?? ""
        }

        embeddings.setupEmbeddingCoordinator()
        await embeddings.syncEmbeddingEngineToRouter()
        refreshStoreData()
        await modelsPerf.refreshMetrics()

        storeMutationTask?.cancel()
        let stream = store.mutationStream()
        storeMutationTask = Task { [weak self] in
            for await event in stream {
                guard !Task.isCancelled, let self else { break }
                self.handleStoreMutationEvent(event)
            }
        }
    }

    private func handleStoreMutationEvent(_ event: StoreMutationEvent) {
        notebookPresets.handleStoreMutationEvent(event)
        chat.handleStoreMutationEvent(event, activeSurface: activeSurface)
        if case .messagesChanged = event {
            modelsPerf.refreshPerfAndObservability()
        } else if case .dataCleared = event {
            modelsPerf.refreshPerfAndObservability()
        }
    }

    private func handleActiveSurfaceTransition(from oldSurface: HeylookSurface, to newSurface: HeylookSurface) {
        if oldSurface == .notebook {
            notebookPresets.flushNotebookSaveIfDirty()
        } else if oldSurface == .chat {
            chatSettings.flushPendingWrites()
        }

        if newSurface == .notebook {
            if let modelID = notebookPresets.notebooks.first(where: { $0.id == notebookPresets.selectedNotebookID })?.modelID,
               !modelID.isEmpty,
               modelsPerf.generationModels.contains(where: { $0.modelID == modelID }) {
                modelsPerf.selectedModelID = modelID
            }
            notebookSettings.recomputeDriftState()
        } else if newSurface == .chat {
            if let convID = chat.selectedConversationID,
               let conv = chat.conversations.first(where: { $0.id == convID }),
               let defModel = conv.defaultModelID,
               !defModel.isEmpty,
               modelsPerf.generationModels.contains(where: { $0.modelID == defModel }) {
                modelsPerf.selectedModelID = defModel
            }
            chatSettings.recomputeDriftState()
        } else if newSurface == .perf || newSurface == .models {
            modelsPerf.refreshPerfAndObservability()
            Task { await modelsPerf.refreshMetrics() }
        }
    }

    public func flushPendingEdits() {
        chatSettings.flushPendingWrites()
        notebookSettings.flushPendingWrites()
        notebookPresets.flushNotebookSaveIfDirty()
    }

    public func refreshStoreData() {
        notebookPresets.refreshFromStore()
        chat.refreshFromStore()
    }

    public func confirmDestructiveAction(_ action: DestructiveActionPrompt) {
        switch action {
        case .clearEmbeddingIndex:
            embeddings.clearEmbeddingIndex()
        case .unloadAllModels:
            Task { await modelsPerf.unloadAllModels() }
        case .deleteConversation(let id, _):
            chat.deleteConversation(id)
        case .deleteNotebook(let id, _):
            notebookPresets.deleteNotebook(id)
        case .deleteMessage(let id, let conversationID):
            chat.deleteSingleMessage(id: id, conversationID: conversationID)
        case .deletePreset(let id, _):
            notebookPresets.deletePresetByID(id)
        case .clearAllConversationsAndNotebooks:
            clearAllStoreData()
        }
    }

    public func clearAllStoreData() {
        if chat.isGenerating {
            chat.cancelGeneration()
        }
        if notebookPresets.isNotebookGenerating {
            notebookPresets.cancelNotebookGeneration()
        }
        do {
            try store.clearAllData()
            refreshStoreData()
            modelsPerf.refreshPerfAndObservability()
            statusBanner = "Cleared all conversations, messages, media blobs, stats, and notebooks."
        } catch {
            lastChatError = error.localizedDescription
            statusBanner = "Clear all data failed: \(error.localizedDescription)"
        }
    }

    public func shutdown() async {
        flushPendingEdits()
        storeMutationTask?.cancel()
        storeMutationTask = nil
        chat.cancelBackgroundTasks()
        embeddings.stopBackgroundTasks()
        modelsPerf.stopBonjourDiscovery()
        if modelsPerf.isServerRunning {
            await server.stop()
            modelsPerf.isServerRunning = false
        } else {
            await scheduler.unloadAllModels()
            await embeddings.unloadActiveEngine()
        }
        await modelsPerf.refreshMetrics()
    }
}
