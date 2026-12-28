import CryptoKit
import Foundation

/// Per-folder `model.heylook.toml` sidecar configuration.
/// Compatible with Python `heylookitsanllm`'s override-only model discovery and extended with
/// Apple Silicon compute placement (`compute_unit`, per-tower ANE overrides, `pinned`).
public struct ModelSidecarConfig: Codable, Sendable, Equatable {
    public var id: String?
    public var provider: EngineProviderKind?
    public var pinned: Bool?
    public var computePlacement: ComputePlacement?
    public var visionComputePlacement: ComputePlacement?
    public var audioComputePlacement: ComputePlacement?
    public var textComputePlacement: ComputePlacement?
    public var ctxSize: Int?
    public var flashAttn: Bool?
    public var supportsVision: Bool?
    public var supportsThinking: Bool?
    public var imageMaxTokens: Int?
    public var draftModel: String?
    public var specType: String?
    public var draftBlockSize: Int?
    public var kvBits: Int?
    public var prefillStepSize: Int?
    public var unloadAfterIdleSeconds: Int?
    public var chatTemplate: String?
    public var chatTemplatePath: String?
    public var useSidecarChatTemplate: Bool?
    public var unsetKeys: [String]
    public var sampling: SamplerSettings
    public var tags: [String]
    /// Explicitly populated key names parsed from `model.heylook.toml` or `[[models]]` (`exclude_unset`).
    public var explicitKeys: Set<String>
    /// Additional provider config fields (`cache_ram_mb`, `ctx_checkpoints`, `kv_bits`, etc.).
    public var extraConfig: [String: JSONValue]

    public init(
        id: String? = nil,
        provider: EngineProviderKind? = nil,
        pinned: Bool? = nil,
        computePlacement: ComputePlacement? = nil,
        visionComputePlacement: ComputePlacement? = nil,
        audioComputePlacement: ComputePlacement? = nil,
        textComputePlacement: ComputePlacement? = nil,
        ctxSize: Int? = nil,
        flashAttn: Bool? = nil,
        supportsVision: Bool? = nil,
        supportsThinking: Bool? = nil,
        imageMaxTokens: Int? = nil,
        draftModel: String? = nil,
        specType: String? = nil,
        draftBlockSize: Int? = nil,
        kvBits: Int? = nil,
        prefillStepSize: Int? = nil,
        unloadAfterIdleSeconds: Int? = nil,
        chatTemplate: String? = nil,
        chatTemplatePath: String? = nil,
        useSidecarChatTemplate: Bool? = nil,
        unsetKeys: [String] = [],
        sampling: SamplerSettings = SamplerSettings(),
        tags: [String] = [],
        explicitKeys: Set<String> = [],
        extraConfig: [String: JSONValue] = [:]
    ) {
        self.id = id
        self.provider = provider
        self.pinned = pinned
        self.computePlacement = computePlacement
        self.visionComputePlacement = visionComputePlacement
        self.audioComputePlacement = audioComputePlacement
        self.textComputePlacement = textComputePlacement
        self.ctxSize = ctxSize
        self.flashAttn = flashAttn
        self.supportsVision = supportsVision
        self.supportsThinking = supportsThinking
        self.imageMaxTokens = imageMaxTokens
        self.draftModel = draftModel
        self.specType = specType
        self.draftBlockSize = draftBlockSize
        self.kvBits = kvBits
        self.prefillStepSize = prefillStepSize
        self.unloadAfterIdleSeconds = unloadAfterIdleSeconds
        self.chatTemplate = chatTemplate
        self.chatTemplatePath = chatTemplatePath
        self.useSidecarChatTemplate = useSidecarChatTemplate
        self.unsetKeys = unsetKeys
        self.sampling = sampling
        self.tags = tags
        self.explicitKeys = explicitKeys
        self.extraConfig = extraConfig
    }

    public static func == (lhs: ModelSidecarConfig, rhs: ModelSidecarConfig) -> Bool {
        lhs.id == rhs.id
            && lhs.provider == rhs.provider
            && lhs.pinned == rhs.pinned
            && lhs.computePlacement == rhs.computePlacement
            && lhs.visionComputePlacement == rhs.visionComputePlacement
            && lhs.audioComputePlacement == rhs.audioComputePlacement
            && lhs.textComputePlacement == rhs.textComputePlacement
            && lhs.ctxSize == rhs.ctxSize
            && lhs.flashAttn == rhs.flashAttn
            && lhs.supportsVision == rhs.supportsVision
            && lhs.supportsThinking == rhs.supportsThinking
            && lhs.imageMaxTokens == rhs.imageMaxTokens
            && lhs.draftModel == rhs.draftModel
            && lhs.specType == rhs.specType
            && lhs.draftBlockSize == rhs.draftBlockSize
            && lhs.kvBits == rhs.kvBits
            && lhs.prefillStepSize == rhs.prefillStepSize
            && lhs.unloadAfterIdleSeconds == rhs.unloadAfterIdleSeconds
            && lhs.chatTemplate == rhs.chatTemplate
            && lhs.chatTemplatePath == rhs.chatTemplatePath
            && lhs.useSidecarChatTemplate == rhs.useSidecarChatTemplate
            && lhs.unsetKeys == rhs.unsetKeys
            && lhs.sampling == rhs.sampling
            && lhs.tags == rhs.tags
    }

    /// Parses a `model.heylook.toml` file content into a `ModelSidecarConfig` using `TOMLCodec`.
    public static func parseTOML(_ text: String) -> ModelSidecarConfig {
        let parsed = TOMLCodec.parseBestEffort(text)
        var flattened: [String: TOMLValue] = [:]
        for (k, v) in parsed {
            if k == "config", case .table(let sub) = v {
                for (sk, sv) in sub { flattened[sk] = sv }
            } else if case .table(let sub) = v {
                for (sk, sv) in sub where flattened[sk] == nil { flattened[sk] = sv }
            } else {
                flattened[k] = v
            }
        }
        return fromTOMLTable(flattened)
    }

    private static let supersededAliasMap: [String: String] = [
        "thinking": "enable_thinking",
        "draft_model": "draft_model_path",
        "context_size": "ctx_size",
        "context_length": "ctx_size",
        "cache_size": "ctx_size",
        "vision": "supports_vision",
        "thinking_capable": "supports_thinking",
        "reasoning_effort": "thinking_depth",
        "reasoning_strength": "thinking_depth",
        "thinking_budget_tokens": "thinking_budget",
        "path": "model_path",
    ]

    static func fromTOMLTable(_ kv: [String: TOMLValue]) -> ModelSidecarConfig {
        var config = ModelSidecarConfig()
        config.id = kv["id"]?.stringValue
        if let p = kv["provider"]?.stringValue?.lowercased() {
            config.provider = EngineProviderKind(rawValue: p)
        }
        config.pinned = kv["pinned"]?.boolValue
        if let cu = kv["compute_unit"]?.stringValue {
            config.computePlacement = ComputePlacement(rawValue: cu)
        }
        if let vcu = kv["vision_compute_unit"]?.stringValue {
            config.visionComputePlacement = ComputePlacement(rawValue: vcu)
        }
        if let acu = kv["audio_compute_unit"]?.stringValue {
            config.audioComputePlacement = ComputePlacement(rawValue: acu)
        }
        if let tcu = kv["text_compute_unit"]?.stringValue {
            config.textComputePlacement = ComputePlacement(rawValue: tcu)
        }
        config.ctxSize = kv["ctx_size"]?.intValue
            ?? kv["context_size"]?.intValue
            ?? kv["context_length"]?.intValue
            ?? kv["cache_size"]?.intValue
        if let faBool = kv["flash_attn"]?.boolValue {
            config.flashAttn = faBool
        } else if let faStr = kv["flash_attn"]?.stringValue?.lowercased() {
            if faStr == "on" || faStr == "true" {
                config.flashAttn = true
            } else if faStr == "off" || faStr == "false" {
                config.flashAttn = false
            }
        }
        config.supportsVision = kv["vision"]?.boolValue ?? kv["supports_vision"]?.boolValue
        config.supportsThinking = kv["thinking_capable"]?.boolValue ?? kv["supports_thinking"]?.boolValue
        config.imageMaxTokens = kv["image_max_tokens"]?.intValue
        config.draftModel = kv["draft_model"]?.stringValue ?? kv["draft_model_path"]?.stringValue
        config.specType = kv["spec_type"]?.stringValue
        config.draftBlockSize = kv["draft_block_size"]?.intValue
        config.kvBits = kv["kv_bits"]?.intValue
        config.prefillStepSize = kv["prefill_step_size"]?.intValue
        config.unloadAfterIdleSeconds = kv["unload_after_idle_seconds"]?.intValue
        config.chatTemplate = kv["chat_template"]?.stringValue
        config.chatTemplatePath = kv["chat_template_path"]?.stringValue
        config.useSidecarChatTemplate = kv["use_sidecar_chat_template"]?.boolValue
        config.unsetKeys = kv["unset"]?.stringArrayValue ?? []
        config.tags = kv["tags"]?.stringArrayValue ?? []

        config.sampling = SamplerSettings(
            temperature: kv["temperature"]?.doubleValue,
            topP: kv["top_p"]?.doubleValue,
            topK: kv["top_k"]?.intValue,
            minP: kv["min_p"]?.doubleValue,
            repetitionPenalty: kv["repetition_penalty"]?.doubleValue,
            repetitionContextSize: kv["repetition_context_size"]?.intValue,
            presencePenalty: kv["presence_penalty"]?.doubleValue,
            maxTokens: kv["max_tokens"]?.intValue,
            seed: kv["seed"]?.intValue,
            thinking: kv["thinking"]?.boolValue ?? kv["enable_thinking"]?.boolValue,
            thinkingDepth: kv["thinking_depth"]?.stringValue
                ?? kv["reasoning_effort"]?.stringValue
                ?? kv["reasoning_strength"]?.stringValue,
            thinkingBudget: kv["thinking_budget"]?.intValue
                ?? kv["thinking_budget_tokens"]?.intValue,
            stopSequences: kv["stop_sequences"]?.stringArrayValue
        )

        var normalizedKeys: Set<String> = []
        var extras: [String: JSONValue] = [:]
        for (rawKey, rawVal) in kv {
            let canonical = Self.supersededAliasMap[rawKey] ?? rawKey
            normalizedKeys.insert(canonical)
            if rawKey == canonical || extras[canonical] == nil {
                extras[canonical] = rawVal.toJSONValue()
            }
        }
        config.explicitKeys = normalizedKeys
        config.extraConfig = extras
        return config
    }

    /// Exports only explicitly set canonical keys as `[String: JSONValue]` for `AdminModelWireRow.config` (`exclude_unset`).
    public func toExplicitJSONDictionary() -> [String: JSONValue] {
        var out: [String: JSONValue] = [:]
        for (rawKey, v) in extraConfig {
            let k = Self.supersededAliasMap[rawKey] ?? rawKey
            let isExplicit = explicitKeys.isEmpty || explicitKeys.contains(rawKey) || explicitKeys.contains(k)
            guard isExplicit else { continue }
            if rawKey == k || out[k] == nil {
                out[k] = v
            }
        }
        if let pinned { out["pinned"] = .bool(pinned) }
        if let cu = computePlacement { out["compute_unit"] = .string(cu.rawValue) }
        if let vcu = visionComputePlacement { out["vision_compute_unit"] = .string(vcu.rawValue) }
        if let acu = audioComputePlacement { out["audio_compute_unit"] = .string(acu.rawValue) }
        if let tcu = textComputePlacement { out["text_compute_unit"] = .string(tcu.rawValue) }
        if let ctxSize { out["ctx_size"] = .int(ctxSize) }
        if let flashAttn {
            if case .string? = out["flash_attn"] {
                // Preserve explicit string representation ("on" / "off" / "auto") stored in TOML
            } else {
                out["flash_attn"] = .bool(flashAttn)
            }
        }
        if let supportsVision { out["supports_vision"] = .bool(supportsVision) }
        if let supportsThinking { out["supports_thinking"] = .bool(supportsThinking) }
        if let imageMaxTokens { out["image_max_tokens"] = .int(imageMaxTokens) }
        if let draftModel { out["draft_model_path"] = .string(draftModel) }
        if let specType { out["spec_type"] = .string(specType) }
        if let draftBlockSize { out["draft_block_size"] = .int(draftBlockSize) }
        if let kvBits { out["kv_bits"] = .int(kvBits) }
        if let prefillStepSize { out["prefill_step_size"] = .int(prefillStepSize) }
        if let unloadAfterIdleSeconds { out["unload_after_idle_seconds"] = .int(unloadAfterIdleSeconds) }
        if let chatTemplate { out["chat_template"] = .string(chatTemplate) }
        if let chatTemplatePath { out["chat_template_path"] = .string(chatTemplatePath) }
        if let useSidecarChatTemplate { out["use_sidecar_chat_template"] = .bool(useSidecarChatTemplate) }
        if !tags.isEmpty { out["tags"] = .array(tags.map { .string($0) }) }
        if let v = sampling.temperature { out["temperature"] = .double(v) }
        if let v = sampling.topP { out["top_p"] = .double(v) }
        if let v = sampling.topK { out["top_k"] = .int(v) }
        if let v = sampling.minP { out["min_p"] = .double(v) }
        if let v = sampling.repetitionPenalty { out["repetition_penalty"] = .double(v) }
        if let v = sampling.repetitionContextSize { out["repetition_context_size"] = .int(v) }
        if let v = sampling.presencePenalty { out["presence_penalty"] = .double(v) }
        if let v = sampling.maxTokens { out["max_tokens"] = .int(v) }
        if let v = sampling.seed { out["seed"] = .int(v) }
        if let v = sampling.thinking { out["enable_thinking"] = .bool(v) }
        if let v = sampling.thinkingDepth { out["thinking_depth"] = .string(v) }
        if let v = sampling.thinkingBudget { out["thinking_budget"] = .int(v) }
        if let v = sampling.stopSequences, !v.isEmpty { out["stop_sequences"] = .array(v.map { .string($0) }) }
        return out
    }

    /// Serializes this sidecar into clean `model.heylook.toml` format via `TOMLCodec`.
    public func toTOML() -> String {
        var lines: [String] = ["# model.heylook.toml — Per-model override sidecar"]
        var emitted: Set<String> = []
        func appendKV(_ key: String, _ val: TOMLValue) {
            emitted.insert(key)
            lines.append("\(TOMLCodec.formatKey(key)) = \(TOMLCodec.formatValue(val))")
        }
        if let id { appendKV("id", .string(id)) }
        if let provider { appendKV("provider", .string(provider.rawValue)) }
        if let pinned { appendKV("pinned", .bool(pinned)) }
        if let computePlacement { appendKV("compute_unit", .string(computePlacement.rawValue)) }
        if let visionComputePlacement { appendKV("vision_compute_unit", .string(visionComputePlacement.rawValue)) }
        if let audioComputePlacement { appendKV("audio_compute_unit", .string(audioComputePlacement.rawValue)) }
        if let textComputePlacement { appendKV("text_compute_unit", .string(textComputePlacement.rawValue)) }
        if let ctxSize { appendKV("ctx_size", .int(ctxSize)) }
        if let flashAttn { appendKV("flash_attn", .bool(flashAttn)) }
        if let supportsVision { appendKV("vision", .bool(supportsVision)) }
        if let supportsThinking { appendKV("thinking_capable", .bool(supportsThinking)) }
        if let imageMaxTokens { appendKV("image_max_tokens", .int(imageMaxTokens)) }
        if let draftModel { appendKV("draft_model", .string(draftModel)) }
        if let specType { appendKV("spec_type", .string(specType)) }
        if let draftBlockSize { appendKV("draft_block_size", .int(draftBlockSize)) }
        if let kvBits { appendKV("kv_bits", .int(kvBits)) }
        if let prefillStepSize { appendKV("prefill_step_size", .int(prefillStepSize)) }
        if let chatTemplate { appendKV("chat_template", .string(chatTemplate)) }
        if let chatTemplatePath { appendKV("chat_template_path", .string(chatTemplatePath)) }
        if let useSidecarChatTemplate { appendKV("use_sidecar_chat_template", .bool(useSidecarChatTemplate)) }
        if !unsetKeys.isEmpty { appendKV("unset", .array(unsetKeys.map { .string($0) })) }
        if !tags.isEmpty { appendKV("tags", .array(tags.map { .string($0) })) }
        if let v = sampling.temperature { appendKV("temperature", .double(v)) }
        if let v = sampling.topP { appendKV("top_p", .double(v)) }
        if let v = sampling.topK { appendKV("top_k", .int(v)) }
        if let v = sampling.minP { appendKV("min_p", .double(v)) }
        if let v = sampling.repetitionPenalty { appendKV("repetition_penalty", .double(v)) }
        if let v = sampling.repetitionContextSize { appendKV("repetition_context_size", .int(v)) }
        if let v = sampling.presencePenalty { appendKV("presence_penalty", .double(v)) }
        if let v = sampling.maxTokens { appendKV("max_tokens", .int(v)) }
        if let v = sampling.seed { appendKV("seed", .int(v)) }
        if let v = sampling.thinking { appendKV("thinking", .bool(v)) }
        if let v = sampling.thinkingDepth { appendKV("thinking_depth", .string(v)) }
        if let v = sampling.thinkingBudget { appendKV("thinking_budget", .int(v)) }
        if let v = sampling.stopSequences, !v.isEmpty {
            appendKV("stop_sequences", .array(v.map { .string($0) }))
        }
        let handMappedAliases: Set<String> = [
            "context_size", "context_length", "cache_size", "supports_vision", "supports_thinking",
            "draft_model_path", "enable_thinking", "reasoning_effort", "reasoning_strength", "thinking_budget_tokens",
        ]
        for key in extraConfig.keys.sorted() where !emitted.contains(key) && !handMappedAliases.contains(key) {
            if let tv = TOMLValue.fromJSONValue(extraConfig[key]!) {
                appendKV(key, tv)
            }
        }
        return lines.joined(separator: "\n") + "\n"
    }
}

/// Root `heylook.toml` server & workbench configuration.
/// Supports both flat top-level keys and Python `heylookitsanllm`'s `[scan] folders = [...]`
/// and `[[models]]` table sections.
public struct HeylookConfig: Codable, Sendable, Equatable {
    public struct ExplicitModelEntry: Codable, Sendable, Equatable {
        public let id: String
        public let path: String
        public let provider: EngineProviderKind
        public let sidecar: ModelSidecarConfig

        public init(
            id: String,
            path: String,
            provider: EngineProviderKind = .mlx,
            sidecar: ModelSidecarConfig = ModelSidecarConfig()
        ) {
            self.id = id
            self.path = path
            self.provider = provider
            self.sidecar = sidecar
        }
    }

    public var defaultModel: String?
    public var maxLoadedModels: Int
    public var maxQueueDepth: Int
    public var idleUnloadSeconds: Int?
    public var scanFolders: [String]
    public var allowedHosts: [String]
    public var serverHost: String
    public var serverPort: Int
    public var adminToken: String?
    public var explicitModels: [ExplicitModelEntry]

    public init(
        defaultModel: String? = nil,
        maxLoadedModels: Int = 3,
        maxQueueDepth: Int = 2,
        idleUnloadSeconds: Int? = nil,
        scanFolders: [String] = [],
        allowedHosts: [String] = [],
        serverHost: String = "127.0.0.1",
        serverPort: Int = 8000,
        adminToken: String? = nil,
        explicitModels: [ExplicitModelEntry] = []
    ) {
        self.defaultModel = defaultModel
        self.maxLoadedModels = max(1, maxLoadedModels)
        self.maxQueueDepth = max(1, maxQueueDepth)
        self.idleUnloadSeconds = idleUnloadSeconds
        self.scanFolders = scanFolders
        self.allowedHosts = allowedHosts
        self.serverHost = serverHost
        self.serverPort = serverPort
        self.adminToken = adminToken
        self.explicitModels = explicitModels
    }

    /// Canonical application support directory (`~/Library/Application Support/Heylook`),
    /// shared between `HeylookApp`, `HeylookUI`, `HeylookServer`, and `heylook-cli`.
    public static var defaultAppSupportDirectory: URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSTemporaryDirectory())
        let dir = base.appendingPathComponent("Heylook", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    /// Canonical SQLite WAL store path for conversations, messages, notebooks, and presets.
    /// Honors `HEYLOOK_STORE_DB_PATH` or `HEYLOOK_DB_PATH` (when ending in `heylook.sqlite`).
    public static var defaultStoreURL: URL {
        let env = ProcessInfo.processInfo.environment
        if let custom = env["HEYLOOK_STORE_DB_PATH"], !custom.isEmpty {
            return URL(fileURLWithPath: (custom as NSString).expandingTildeInPath)
        }
        if let custom = env["HEYLOOK_DB_PATH"], !custom.isEmpty, custom.hasSuffix("heylook.sqlite") {
            return URL(fileURLWithPath: (custom as NSString).expandingTildeInPath)
        }
        return defaultAppSupportDirectory.appendingPathComponent("heylook.sqlite")
    }

    /// Canonical SQLite WAL vector store path for `HeylookEmbeddings` (`VectorStore`).
    /// Honors `HEYLOOK_VECTOR_DB_PATH` or `HEYLOOK_DB_PATH`.
    public static var defaultVectorStoreURL: URL {
        let env = ProcessInfo.processInfo.environment
        if let custom = env["HEYLOOK_VECTOR_DB_PATH"], !custom.isEmpty {
            return URL(fileURLWithPath: (custom as NSString).expandingTildeInPath)
        }
        if let custom = env["HEYLOOK_DB_PATH"], !custom.isEmpty {
            return URL(fileURLWithPath: (custom as NSString).expandingTildeInPath)
        }
        return defaultAppSupportDirectory.appendingPathComponent("heylook_vectors.sqlite")
    }

    /// Resolves a model path (which may point to a directory or a `.gguf` file) to its parent directory URL.
    public static func resolveModelDirectoryURL(from modelPath: String) -> URL {
        let rawURL = URL(fileURLWithPath: (modelPath as NSString).expandingTildeInPath)
        if rawURL.pathExtension.lowercased() == "gguf" {
            return rawURL.deletingLastPathComponent()
        }
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: rawURL.path, isDirectory: &isDir), !isDir.boolValue {
            return rawURL.deletingLastPathComponent()
        }
        return rawURL
    }

    /// Resolves the 5-layer `SamplerCascade` (`builtin` -> `vendor generation_config.json` ->
    /// `model.heylook.toml` -> `preset` -> `request`) from a model directory path.
    public static func resolveEffectiveSampling(
        modelPath: String?,
        preset: SamplerSettings? = nil,
        request: SamplerSettings? = nil,
        thinkingCapable: Bool? = nil
    ) -> SamplerCascade.ResolvedSampling {
        var vendorSettings: SamplerSettings?
        var modelSidecarSettings: SamplerSettings?
        if let modelPath, !modelPath.isEmpty {
            let dirURL = resolveModelDirectoryURL(from: modelPath)
            vendorSettings = loadVendorSampling(in: dirURL)
            let sidecarURL = dirURL.appendingPathComponent("model.heylook.toml")
            if let text = try? String(contentsOf: sidecarURL, encoding: .utf8) {
                modelSidecarSettings = ModelSidecarConfig.parseTOML(text).sampling
            }
        }
        return SamplerCascade.resolve(
            vendor: vendorSettings,
            modelSidecar: modelSidecarSettings,
            preset: preset,
            request: request,
            thinkingCapable: thinkingCapable
        )
    }

    /// Loads `heylook.toml` from `HEYLOOK_CONFIG`, `./heylook.toml`, the package source root
    /// (when launched from Xcode DerivedData), `~/Library/Application Support/Heylook/heylook.toml`,
    /// or `~/.heylook/heylook.toml`, merging `HEYLOOK_MODELS_DIR` if present.
    public static func loadDefault() -> HeylookConfig {
        let env = ProcessInfo.processInfo.environment
        let fm = FileManager.default
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        #if os(macOS)
        let home = fm.homeDirectoryForCurrentUser
        #else
        let home = URL(fileURLWithPath: NSHomeDirectory(), isDirectory: true)
        #endif
        let sourceRepoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()

        var candidates: [URL] = []
        if let custom = env["HEYLOOK_CONFIG"], !custom.isEmpty {
            candidates.append(URL(fileURLWithPath: (custom as NSString).expandingTildeInPath))
        }
        candidates.append(cwd.appendingPathComponent("heylook.toml"))
        candidates.append(sourceRepoRoot.appendingPathComponent("heylook.toml"))
        candidates.append(defaultAppSupportDirectory.appendingPathComponent("heylook.toml"))
        candidates.append(home.appendingPathComponent(".heylook/heylook.toml"))

        var config = HeylookConfig()
        var loadedFromFile = false
        for url in candidates {
            if let text = try? String(contentsOf: url, encoding: .utf8) {
                config = parseTOML(text)
                loadedFromFile = true
                break
            }
        }
        if let modelsDir = env["HEYLOOK_MODELS_DIR"], !modelsDir.isEmpty, !config.scanFolders.contains(modelsDir) {
            config.scanFolders.append(modelsDir)
        }
        if !loadedFromFile && config.scanFolders.isEmpty && config.explicitModels.isEmpty {
            let defaultStorage = home
                .appendingPathComponent("Storage", isDirectory: true)
                .appendingPathComponent("llms", isDirectory: true)
            if fm.fileExists(atPath: defaultStorage.path) {
                config.scanFolders = [defaultStorage.path]
            }
        }
        return config
    }

    /// Parses `heylook.toml` using the spec-accurate recursive-descent `TOMLCodec`
    /// supporting `[scan]`, `[settings]`, `[server]`, and `[[models]]` + `[models.config]`.
    public static func parseTOML(_ text: String) -> HeylookConfig {
        let root = TOMLCodec.parseBestEffort(text)
        let scanSec = root["scan"]?.tableValue ?? [:]
        let settingsSec = root["settings"]?.tableValue ?? [:]
        let serverSec = root["server"]?.tableValue ?? [:]

        let folders = root["scan_folders"]?.stringArrayValue
            ?? scanSec["folders"]?.stringArrayValue
            ?? root["folders"]?.stringArrayValue
            ?? []

        var explicit: [ExplicitModelEntry] = []
        if let modelTables = root["models"]?.arrayValue {
            for item in modelTables {
                guard case .table(let rawTable) = item else { continue }
                let subCfg = rawTable["config"]?.tableValue
                var configSource = subCfg ?? rawTable
                if subCfg == nil {
                    // Strip [[models]] table-header identity keys from flat entries so they do not leak into AdminModelWireRow.config.
                    configSource.removeValue(forKey: "id")
                    configSource.removeValue(forKey: "provider")
                }
                if let legacyPath = configSource.removeValue(forKey: "path"), configSource["model_path"] == nil {
                    configSource["model_path"] = legacyPath
                }

                let rawPath = configSource["model_path"]?.stringValue
                    ?? rawTable["model_path"]?.stringValue
                    ?? rawTable["path"]?.stringValue
                    ?? ""
                guard !rawPath.isEmpty else { continue }
                let id = rawTable["id"]?.stringValue
                    ?? configSource["id"]?.stringValue
                    ?? URL(fileURLWithPath: rawPath).lastPathComponent
                let provRaw = (rawTable["provider"]?.stringValue ?? configSource["provider"]?.stringValue)?.lowercased() ?? ""
                let prov = EngineProviderKind(rawValue: provRaw)
                    ?? (rawPath.lowercased().hasSuffix(".gguf") ? .gguf : .mlx)
                let sidecar = ModelSidecarConfig.fromTOMLTable(configSource)
                explicit.append(ExplicitModelEntry(id: id, path: rawPath, provider: prov, sidecar: sidecar))
            }
        }

        return HeylookConfig(
            defaultModel: root["default_model"]?.stringValue ?? settingsSec["default_model"]?.stringValue,
            maxLoadedModels: settingsSec["max_loaded_models"]?.intValue ?? root["max_loaded_models"]?.intValue ?? 3,
            maxQueueDepth: settingsSec["max_queue_depth"]?.intValue ?? root["max_queue_depth"]?.intValue ?? 2,
            idleUnloadSeconds: settingsSec["idle_unload_seconds"]?.intValue ?? root["idle_unload_seconds"]?.intValue,
            scanFolders: folders,
            allowedHosts: settingsSec["allowed_hosts"]?.stringArrayValue ?? root["allowed_hosts"]?.stringArrayValue ?? [],
            serverHost: settingsSec["host"]?.stringValue ?? root["host"]?.stringValue ?? serverSec["host"]?.stringValue ?? "127.0.0.1",
            serverPort: settingsSec["port"]?.intValue ?? root["port"]?.intValue ?? serverSec["port"]?.intValue ?? 8000,
            adminToken: settingsSec["admin_token"]?.stringValue ?? root["admin_token"]?.stringValue ?? serverSec["admin_token"]?.stringValue,
            explicitModels: explicit
        )
    }

    /// Canonical single source of truth for `HEYLOOK_READONLY_MODEL_CONFIG` (`1`, `true`, `yes`).
    public static var isReadOnlyModelConfig: Bool {
        guard let raw = ProcessInfo.processInfo.environment["HEYLOOK_READONLY_MODEL_CONFIG"]?.lowercased() else {
            return false
        }
        return raw == "1" || raw == "true" || raw == "yes"
    }

    /// Bridged alias for `isReadOnlyModelConfig` preserving Wave 1 caller compatibility.
    public static var isModelConfigReadOnly: Bool { isReadOnlyModelConfig }

    /// Resolves the active `heylook.toml` file URL used for reading and persisting operator configuration updates.
    public static func activeConfigURL() -> URL {
        let env = ProcessInfo.processInfo.environment
        if let custom = env["HEYLOOK_CONFIG"], !custom.isEmpty {
            return URL(fileURLWithPath: (custom as NSString).expandingTildeInPath)
        }
        let cwdToml = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("heylook.toml")
        if FileManager.default.fileExists(atPath: cwdToml.path) {
            return cwdToml
        }
        return defaultAppSupportDirectory.appendingPathComponent("heylook.toml")
    }

    /// Loads `model.heylook.toml` from `candidateDir` when present.
    public static func loadSidecar(in candidateDir: URL) -> ModelSidecarConfig? {
        let dir = resolveModelDirectoryURL(from: candidateDir.path)
        let sidecarURL = dir.appendingPathComponent("model.heylook.toml")
        guard let text = try? String(contentsOf: sidecarURL, encoding: .utf8) else {
            return nil
        }
        return ModelSidecarConfig.parseTOML(text)
    }

    /// Writes `model.heylook.toml` atomically inside `candidateDir`.
    public static func writeSidecar(_ sidecar: ModelSidecarConfig, in candidateDir: URL) throws {
        let dir = resolveModelDirectoryURL(from: candidateDir.path)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let sidecarURL = dir.appendingPathComponent("model.heylook.toml")
        try sidecar.toTOML().write(to: sidecarURL, atomically: true, encoding: .utf8)
    }

    /// Surgically patches `model.heylook.toml` via `TOMLCodec`, preserving `#` comments and untouched keys.
    /// Deletes `model.heylook.toml` if unsetting keys (`JSONValue.null`) leaves it empty.
    @discardableResult
    public static func applySidecarPatch(
        _ updates: [String: JSONValue],
        in candidateDir: URL
    ) throws -> Bool {
        let dir = resolveModelDirectoryURL(from: candidateDir.path)
        let sidecarURL = dir.appendingPathComponent("model.heylook.toml")
        return try TOMLCodec.applyModelSidecarPatch(at: sidecarURL, updates: updates)
    }

    /// Convenience static discovery entry point matching `loadDefault().discoverConfiguredModels()`.
    public static func discoverConfiguredModels() -> [EngineDescription] {
        loadDefault().discoverConfiguredModels()
    }

    /// Persists this `HeylookConfig` atomically to `configURL` (or `activeConfigURL()` when omitted).
    public func save(to configURL: URL? = nil) throws {
        let targetURL = configURL ?? Self.activeConfigURL()
        try FileManager.default.createDirectory(
            at: targetURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try toTOML().write(to: targetURL, atomically: true, encoding: .utf8)
    }

    private static func normalizeScanFolderPath(_ rawPath: String) -> String {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        if trimmed == "/" || trimmed.hasPrefix("~") {
            return trimmed.count > 1 && trimmed.hasSuffix("/") ? String(trimmed.dropLast()) : trimmed
        }
        return URL(fileURLWithPath: trimmed).standardizedFileURL.path
    }

    /// Appends `folderPath` to `scanFolders` if non-empty and not already present (comparing normalized paths).
    @discardableResult
    public mutating func addScanFolder(_ folderPath: String) -> Bool {
        let trimmed = folderPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let normalizedNew = Self.normalizeScanFolderPath(trimmed)
        let alreadyExists = scanFolders.contains { existing in
            existing == trimmed || Self.normalizeScanFolderPath(existing) == normalizedNew
        }
        guard !alreadyExists else { return false }
        scanFolders.append(trimmed)
        return true
    }

    /// Removes `folderPath` from `scanFolders` (matching either exact text or normalized filesystem path).
    @discardableResult
    public mutating func removeScanFolder(_ folderPath: String) -> Bool {
        let trimmed = folderPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        let normalizedTarget = Self.normalizeScanFolderPath(trimmed)
        let before = scanFolders.count
        scanFolders.removeAll { existing in
            existing == trimmed || Self.normalizeScanFolderPath(existing) == normalizedTarget
        }
        return scanFolders.count != before
    }

    /// Non-destructively adds a watched/scan folder to `heylook.toml` on disk via surgical TOML editing,
    /// preserving `#` comments, `[settings]`, `[[models]]`, `admin_token`, and `allowed_hosts`.
    @discardableResult
    public static func addScanFolder(_ folderPath: String, configURL: URL? = nil) throws -> HeylookConfig {
        let targetURL = configURL ?? activeConfigURL()
        if let existingText = try? String(contentsOf: targetURL, encoding: .utf8) {
            var cfg = parseTOML(existingText)
            if cfg.addScanFolder(folderPath) {
                let parsed = TOMLCodec.parseBestEffort(existingText)
                let updated: String
                if parsed["scan_folders"] != nil && parsed["scan"] == nil {
                    updated = TOMLCodec.updateKey(
                        in: existingText,
                        section: nil,
                        key: "scan_folders",
                        value: .array(cfg.scanFolders.map { .string($0) })
                    )
                } else {
                    updated = TOMLCodec.updateScanConfig(in: existingText, folders: cfg.scanFolders)
                }
                try updated.write(to: targetURL, atomically: true, encoding: .utf8)
            }
            return cfg
        }
        var cfg = configURL == nil ? loadDefault() : HeylookConfig()
        _ = cfg.addScanFolder(folderPath)
        try cfg.save(to: targetURL)
        return cfg
    }

    /// Non-destructively removes a watched/scan folder from `heylook.toml` on disk via surgical TOML editing,
    /// preserving `#` comments, `[settings]`, `[[models]]`, `admin_token`, and `allowed_hosts`.
    @discardableResult
    public static func removeScanFolder(_ folderPath: String, configURL: URL? = nil) throws -> HeylookConfig {
        let targetURL = configURL ?? activeConfigURL()
        if let existingText = try? String(contentsOf: targetURL, encoding: .utf8) {
            var cfg = parseTOML(existingText)
            if cfg.removeScanFolder(folderPath) {
                let parsed = TOMLCodec.parseBestEffort(existingText)
                let updated: String
                if parsed["scan_folders"] != nil && parsed["scan"] == nil {
                    updated = TOMLCodec.updateKey(
                        in: existingText,
                        section: nil,
                        key: "scan_folders",
                        value: .array(cfg.scanFolders.map { .string($0) })
                    )
                } else {
                    updated = TOMLCodec.updateScanConfig(in: existingText, folders: cfg.scanFolders)
                }
                try updated.write(to: targetURL, atomically: true, encoding: .utf8)
            }
            return cfg
        }
        var cfg = configURL == nil ? loadDefault() : HeylookConfig()
        _ = cfg.removeScanFolder(folderPath)
        try cfg.save(to: targetURL)
        return cfg
    }

    /// Surgically updates `[settings]` keys in `heylook.toml`, preserving `#` comments and untouched sections.
    @discardableResult
    public static func updateSettingsSection(
        _ updates: [String: JSONValue],
        configURL: URL? = nil
    ) throws -> HeylookConfig {
        let targetURL = configURL ?? activeConfigURL()
        let fm = FileManager.default
        let existingText = (try? String(contentsOf: targetURL, encoding: .utf8))
            ?? "# heylook.toml — Global server & model discovery configuration\n"
        let updated = TOMLCodec.updateSettings(in: existingText, updates: updates)
        try fm.createDirectory(at: targetURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try updated.write(to: targetURL, atomically: true, encoding: .utf8)
        return parseTOML(updated)
    }

    public func toTOML() -> String {
        var lines: [String] = ["# heylook.toml — Global server & model discovery configuration"]
        if let defaultModel { lines.append("default_model = \(TOMLCodec.formatValue(.string(defaultModel)))") }
        lines.append("max_loaded_models = \(maxLoadedModels)")
        lines.append("max_queue_depth = \(maxQueueDepth)")
        if let idleUnloadSeconds { lines.append("idle_unload_seconds = \(idleUnloadSeconds)") }
        lines.append("host = \(TOMLCodec.formatValue(.string(serverHost)))")
        lines.append("port = \(serverPort)")
        if let adminToken, !adminToken.isEmpty {
            lines.append("admin_token = \(TOMLCodec.formatValue(.string(adminToken)))")
        }
        if !allowedHosts.isEmpty {
            lines.append("allowed_hosts = \(TOMLCodec.formatValue(.array(allowedHosts.map { .string($0) })))")
        }
        if !scanFolders.isEmpty {
            lines.append("scan_folders = \(TOMLCodec.formatValue(.array(scanFolders.map { .string($0) })))")
        }
        for entry in explicitModels {
            lines.append("")
            lines.append("[[models]]")
            lines.append("id = \(TOMLCodec.formatValue(.string(entry.id)))")
            lines.append("path = \(TOMLCodec.formatValue(.string(entry.path)))")
            lines.append("provider = \(TOMLCodec.formatValue(.string(entry.provider.rawValue)))")
            for extra in entry.sidecar.toTOML().components(separatedBy: .newlines) {
                let t = extra.trimmingCharacters(in: .whitespaces)
                if t.isEmpty || t.hasPrefix("#") || t.hasPrefix("id =") || t.hasPrefix("provider =") {
                    continue
                }
                lines.append(t)
            }
        }
        return lines.joined(separator: "\n") + "\n"
    }

    /// Resolves the 4-rung GGUF chat template ladder (`gguf.md`):
    /// 1. Explicit `chat_template_path` (`configured`)
    /// 2. Operator override `chat_template.heylook.jinja` in the model dir (`configured`)
    /// 3. Sidecar `chat_template.jinja` in the model dir unless `use_sidecar_chat_template = false` (`derived`)
    /// 4. Embedded GGUF header template (`"gguf_embedded"`, `derived`).
    public static func resolveGGUFTemplate(
        in candidateDir: URL,
        sidecar: ModelSidecarConfig?
    ) -> (source: ProvenanceField<String>, resolvedFilePath: String?) {
        let fm = FileManager.default
        if let explicitPath = sidecar?.chatTemplatePath, !explicitPath.isEmpty {
            let url = explicitPath.hasPrefix("/")
                ? URL(fileURLWithPath: explicitPath)
                : candidateDir.appendingPathComponent(explicitPath)
            return (
                ProvenanceField(value: url.lastPathComponent, provenance: .configured, effect: .reload),
                url.standardizedFileURL.path
            )
        }
        let operatorOverride = candidateDir.appendingPathComponent("chat_template.heylook.jinja")
        if fm.fileExists(atPath: operatorOverride.path) {
            return (
                ProvenanceField(value: "chat_template.heylook.jinja", provenance: .configured, effect: .reload),
                operatorOverride.standardizedFileURL.path
            )
        }
        let allowSidecar = sidecar?.useSidecarChatTemplate ?? true
        let sidecarJinja = candidateDir.appendingPathComponent("chat_template.jinja")
        if allowSidecar && fm.fileExists(atPath: sidecarJinja.path) {
            return (
                ProvenanceField(value: "chat_template.jinja", provenance: .derived, effect: .reload),
                sidecarJinja.standardizedFileURL.path
            )
        }
        return (
            ProvenanceField(value: "gguf_embedded", provenance: .derived, effect: .reload),
            nil
        )
    }

    /// Discovers a paired speculative drafter or built-in MTP head for a model directory (`gguf.md` & `mlx.md`).
    /// Respects `unset = ["draft_model_path", "spec_type"]` in `model.heylook.toml`.
    public static func discoverDrafter(
        in candidateDir: URL,
        provider: EngineProviderKind,
        sidecar: ModelSidecarConfig?
    ) -> (draftModelPath: String?, specType: String?) {
        let unset = Set(sidecar?.unsetKeys ?? [])
        if unset.contains("draft_model_path") || unset.contains("draft_model") || unset.contains("spec_type") {
            return (nil, nil)
        }
        if let explicitDraft = sidecar?.draftModel, !explicitDraft.isEmpty {
            let expanded = (explicitDraft as NSString).expandingTildeInPath
            let resolved: String
            if expanded.hasPrefix("/") {
                resolved = URL(fileURLWithPath: expanded).standardizedFileURL.path
            } else {
                resolved = candidateDir.appendingPathComponent(expanded).standardizedFileURL.path
            }
            return (resolved, sidecar?.specType)
        }
        if let explicitSpec = sidecar?.specType, !explicitSpec.isEmpty {
            return (nil, explicitSpec)
        }

        let fm = FileManager.default
        let drafterPrefixes = ["mtp-", "dflash-", "dspark-", "eagle3-"]

        func findDrafterFile(in folder: URL) -> String? {
            guard let items = try? fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil) else {
                return nil
            }
            for item in items.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                let lower = item.lastPathComponent.lowercased()
                if lower.hasSuffix(".gguf") && drafterPrefixes.contains(where: { lower.hasPrefix($0) }) {
                    return item.standardizedFileURL.path
                }
            }
            return nil
        }

        if provider == .gguf {
            if let rootDrafter = findDrafterFile(in: candidateDir) {
                return (rootDrafter, nil)
            }
            for subName in ["MTP", "dspark", "dflash", "eagle3"] {
                let subDir = candidateDir.appendingPathComponent(subName, isDirectory: true)
                if let subDrafter = findDrafterFile(in: subDir) {
                    return (subDrafter, nil)
                }
            }
            // Also check parent directory if candidateDir is a per-quant variant subfolder
            let parentDir = candidateDir.deletingLastPathComponent()
            if let parentDrafter = findDrafterFile(in: parentDir) {
                return (parentDrafter, nil)
            }
            for subName in ["MTP", "dspark", "dflash", "eagle3"] {
                let parentSub = parentDir.appendingPathComponent(subName, isDirectory: true)
                if let subDrafter = findDrafterFile(in: parentSub) {
                    return (subDrafter, nil)
                }
            }
        } else if provider == .mlx {
            // Check for built-in Mistral `model-mtp.safetensors`, Inkling `mtp.safetensors`, or index/config-declared MTP weights
            if fm.fileExists(atPath: candidateDir.appendingPathComponent("model-mtp.safetensors").path)
                || fm.fileExists(atPath: candidateDir.appendingPathComponent("mtp.safetensors").path) {
                return (candidateDir.standardizedFileURL.path, "draft-mtp")
            }
            let indexURL = candidateDir.appendingPathComponent("model.safetensors.index.json")
            if let data = try? Data(contentsOf: indexURL),
               let text = String(data: data, encoding: .utf8),
               text.contains("\"mtp.") || text.contains(".mtp.") {
                return (candidateDir.standardizedFileURL.path, "draft-mtp")
            }
            // Check for nested or sibling *-mtp / *-MTP-* drafter folder
            if let children = try? fm.contentsOfDirectory(at: candidateDir, includingPropertiesForKeys: [.isDirectoryKey]) {
                if let nestedMTP = children.first(where: { $0.lastPathComponent.lowercased().contains("-mtp") }) {
                    return (nestedMTP.standardizedFileURL.path, "draft-mtp")
                }
            }

            let targetConfig = loadJSONDictionary(at: candidateDir.appendingPathComponent("config.json"))
            let textCfg = targetConfig?["text_config"] as? [String: Any]
            if targetConfig?["mtp_config"] != nil
                || ((targetConfig?["mtp_num_hidden_layers"] as? NSNumber)?.intValue ?? 0) > 0
                || ((textCfg?["mtp_num_hidden_layers"] as? NSNumber)?.intValue ?? 0) > 0
                || ((targetConfig?["num_nextn_predict_layers"] as? NSNumber)?.intValue ?? 0) > 0 {
                return (candidateDir.standardizedFileURL.path, "draft-mtp")
            }
            let targetHiddenSize = extractTargetHiddenSize(from: targetConfig)

            let parentDir = candidateDir.deletingLastPathComponent()
            let baseLower = candidateDir.lastPathComponent.lowercased()
            if let siblings = try? fm.contentsOfDirectory(at: parentDir, includingPropertiesForKeys: [.isDirectoryKey]) {
                for sibling in siblings.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                    var isDir: ObjCBool = false
                    guard fm.fileExists(atPath: sibling.path, isDirectory: &isDir), isDir.boolValue else { continue }
                    let sLower = sibling.lastPathComponent.lowercased()
                    guard sLower != baseLower else { continue }

                    let siblingConfig = loadJSONDictionary(at: sibling.appendingPathComponent("config.json"))
                    let siblingModelType = (siblingConfig?["model_type"] as? String)?.lowercased() ?? ""
                    let siblingArchs = (siblingConfig?["architectures"] as? [String]) ?? []
                    let isAssistantCheckpoint = sLower.hasSuffix("-assistant")
                        || siblingModelType == "gemma4_assistant"
                        || siblingArchs.contains(where: { $0.localizedCaseInsensitiveContains("assistant") })

                    let stem: String?
                    if let range = sLower.range(of: "-mtp") {
                        stem = String(sLower[..<range.lowerBound])
                    } else if sLower.hasSuffix("-assistant") {
                        stem = String(sLower.dropLast("-assistant".count))
                    } else if isAssistantCheckpoint, let lastDash = sLower.lastIndex(of: "-") {
                        stem = String(sLower[..<lastDash])
                    } else {
                        stem = nil
                    }

                    guard let stem, !stem.isEmpty, baseLower.hasPrefix(stem) else { continue }

                    // Verify `backbone_hidden_size` / `target_hidden_size` matches target `hidden_size` when both exist.
                    let drafterHidden = extractDrafterBackboneHiddenSize(from: siblingConfig)
                    if let want = targetHiddenSize, let got = drafterHidden, want != got {
                        continue
                    }

                    // Both `-mtp` and `-assistant` / `model_type == "gemma4_assistant"` pair as `"draft-mtp"`.
                    let spec = (isAssistantCheckpoint || sLower.contains("-mtp") || siblingModelType.contains("mtp"))
                        ? "draft-mtp"
                        : "draft-model"
                    return (sibling.standardizedFileURL.path, spec)
                }
            }
        }
        return (nil, nil)
    }

    private static func extractTargetHiddenSize(from configJSON: [String: Any]?) -> Int? {
        guard let configJSON else { return nil }
        if let h = (configJSON["hidden_size"] as? NSNumber)?.intValue {
            return h
        }
        if let textCfg = configJSON["text_config"] as? [String: Any],
           let h = (textCfg["hidden_size"] as? NSNumber)?.intValue {
            return h
        }
        return nil
    }

    private static func extractDrafterBackboneHiddenSize(from configJSON: [String: Any]?) -> Int? {
        guard let configJSON else { return nil }
        if let h = (configJSON["backbone_hidden_size"] as? NSNumber)?.intValue {
            return h
        }
        if let h = (configJSON["target_hidden_size"] as? NSNumber)?.intValue {
            return h
        }
        if let textCfg = configJSON["text_config"] as? [String: Any] {
            if let h = (textCfg["backbone_hidden_size"] as? NSNumber)?.intValue {
                return h
            }
            if let h = (textCfg["target_hidden_size"] as? NSNumber)?.intValue {
                return h
            }
        }
        return (configJSON["hidden_size"] as? NSNumber)?.intValue
    }

    /// Loads vendor sampling defaults strictly from `SamplerCascade.vendorSamplingKeys`
    /// (`temperature`, `top_p`, `top_k`) in `generation_config.json` or `.gguf` header `general.sampling.*`.
    public static func loadVendorSampling(in candidateDir: URL) -> SamplerSettings? {
        if let json = loadJSONDictionary(at: candidateDir.appendingPathComponent("generation_config.json")) {
            let temp = (json["temperature"] as? NSNumber)?.doubleValue
            let topP = (json["top_p"] as? NSNumber)?.doubleValue
            let topK = (json["top_k"] as? NSNumber)?.intValue
            if temp != nil || topP != nil || topK != nil {
                return SamplerSettings(temperature: temp, topP: topP, topK: topK)
            }
        }
        if let ggufURL = firstGGUFFile(in: candidateDir),
           let header = GGUFHeaderReader.readFileHeader(at: ggufURL),
           let ggufSampling = header.vendorSampling {
            return ggufSampling
        }
        return nil
    }

    /// Derives the per-image vision soft-token budget from `processor_config.json` or `config.json`
    /// (`vision_config`), falling back to `280` when unspecified.
    public static func estimateImageTokenBudget(in candidateDir: URL) -> Int {
        if let procJSON = loadJSONDictionary(at: candidateDir.appendingPathComponent("processor_config.json")) {
            if let ip = procJSON["image_processor"] as? [String: Any],
               let maxSoft = (ip["max_soft_tokens"] as? NSNumber)?.intValue,
               maxSoft > 0 {
                return maxSoft
            }
            if let maxPixels = (procJSON["max_pixels"] as? NSNumber)?.intValue,
               let patchSize = (procJSON["patch_size"] as? NSNumber)?.intValue,
               patchSize > 0 {
                let mergeSize = max(1, (procJSON["merge_size"] as? NSNumber)?.intValue ?? 2)
                let denom = patchSize * patchSize * mergeSize * mergeSize
                if denom > 0 {
                    return max(1, maxPixels / denom)
                }
            }
        }
        if let configJSON = loadJSONDictionary(at: candidateDir.appendingPathComponent("config.json")),
           let visionCfg = configJSON["vision_config"] as? [String: Any] {
            if let defaultLen = (visionCfg["default_output_length"] as? NSNumber)?.intValue,
               defaultLen > 0 {
                return defaultLen
            }
            if let imageSize = (visionCfg["image_size"] as? NSNumber)?.intValue,
               let patchSize = (visionCfg["patch_size"] as? NSNumber)?.intValue,
               patchSize > 0 {
                let mergeSize = max(
                    1,
                    (visionCfg["spatial_merge_size"] as? NSNumber)?.intValue
                        ?? (visionCfg["pooling_kernel_size"] as? NSNumber)?.intValue
                        ?? (configJSON["mm_tokens_per_image"] as? NSNumber).map { _ in 1 }
                        ?? 1
                )
                if let mmTokens = (configJSON["mm_tokens_per_image"] as? NSNumber)?.intValue, mmTokens > 0 {
                    return mmTokens
                }
                let grid = imageSize / patchSize
                return max(1, (grid * grid) / (mergeSize * mergeSize))
            }
        }
        return 280
    }

    public typealias ChatTemplateInspection = ChatTemplateState

    /// One copy of a chat template discovered in ladder order (`chat_template_files.py:template_sources`).
    public struct ChatTemplateSourceEntry: Codable, Sendable, Equatable {
        public let source: String
        public let file: String?
        public let sha256: String
        public let inForce: Bool
        public let provenance: String
        public let downloadCommit: String?
        public let prefixStable: Bool?
        public let prefixNote: String?
        public let thinking: EngineThinkingFacts?
        public let template: String

        enum CodingKeys: String, CodingKey {
            case source
            case file
            case sha256
            case inForce = "in_force"
            case provenance
            case downloadCommit = "download_commit"
            case prefixStable = "prefix_stable"
            case prefixNote = "prefix_note"
            case thinking
            case template
        }

        public init(
            source: String,
            file: String? = nil,
            sha256: String,
            inForce: Bool,
            provenance: String,
            downloadCommit: String? = nil,
            prefixStable: Bool? = nil,
            prefixNote: String? = nil,
            thinking: EngineThinkingFacts? = nil,
            template: String
        ) {
            self.source = source
            self.file = file
            self.sha256 = sha256
            self.inForce = inForce
            self.provenance = provenance
            self.downloadCommit = downloadCommit
            self.prefixStable = prefixStable
            self.prefixNote = prefixNote
            self.thinking = thinking
            self.template = template
        }

        public func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(source, forKey: .source)
            if let file { try c.encode(file, forKey: .file) } else { try c.encodeNil(forKey: .file) }
            try c.encode(sha256, forKey: .sha256)
            try c.encode(inForce, forKey: .inForce)
            try c.encode(provenance, forKey: .provenance)
            if let downloadCommit { try c.encode(downloadCommit, forKey: .downloadCommit) } else { try c.encodeNil(forKey: .downloadCommit) }
            if let prefixStable { try c.encode(prefixStable, forKey: .prefixStable) } else { try c.encodeNil(forKey: .prefixStable) }
            if let prefixNote { try c.encode(prefixNote, forKey: .prefixNote) } else { try c.encodeNil(forKey: .prefixNote) }
            if let thinking { try c.encode(thinking, forKey: .thinking) } else { try c.encodeNil(forKey: .thinking) }
            try c.encode(template, forKey: .template)
        }
    }

    public struct ChatTemplateState: Codable, Sendable, Equatable {
        public let source: String
        public let hasOverride: Bool
        public let template: String
        public let origin: String
        public let writable: Bool
        public let inertReason: String?
        /// Truthful runtime staleness: `nil` when no loaded template/hash was provided (unloaded),
        /// `true`/`false` when compared against the loaded process template (`chat_template_files.py`).
        public let observedStale: Bool?
        /// Non-optional Wave 1 bridge (`observedStale ?? false`) so callers expecting `Bool` compile cleanly until Wave 2 upgrades `ChatTemplateResponse.stale` to `Bool?`.
        public var stale: Bool { observedStale ?? false }
        public let prefixStable: Bool
        public let prefixNote: String?
        public let modifiedSinceDownload: Bool?
        public let caps: TemplateCapabilities
        /// Body of `chat_template.heylook.jinja` on disk even when outranked by an explicit path/override.
        public let overrideTemplate: String?
        /// Every copy of the chat template present in ladder order (`chat_template_files.py:template_sources`).
        public let sources: [ChatTemplateSourceEntry]
        /// Conversation shapes rejected by this template when probed.
        public let refusedShapes: [String]

        public var overridePresent: Bool { hasOverride }
        public var detectedCapabilities: TemplateCapabilities { caps }
        public var prefixStabilityNote: String? { prefixNote }

        enum CodingKeys: String, CodingKey {
            case source
            case hasOverride = "has_override"
            case overridePresent = "override_present"
            case template
            case origin
            case writable
            case inertReason = "inert_reason"
            case stale
            case prefixStable = "prefix_stable"
            case prefixNote = "prefix_note"
            case modifiedSinceDownload = "modified_since_download"
            case caps
            case overrideTemplate = "override_template"
            case sources
            case refusedShapes = "refused_shapes"
        }

        public init(
            source: String,
            hasOverride: Bool,
            template: String,
            origin: String? = nil,
            writable: Bool = !HeylookConfig.isReadOnlyModelConfig,
            inertReason: String? = nil,
            stale: Bool? = nil,
            prefixStable: Bool? = nil,
            prefixNote: String? = nil,
            modifiedSinceDownload: Bool? = nil,
            caps: TemplateCapabilities? = nil,
            overrideTemplate: String? = nil,
            sources: [ChatTemplateSourceEntry] = [],
            refusedShapes: [String] = []
        ) {
            self.source = source
            self.hasOverride = hasOverride
            self.template = template
            self.origin = origin ?? (hasOverride ? "operator_override" : (source == "gguf_embedded" ? "gguf_header" : "vendor_file"))
            self.writable = writable
            self.inertReason = inertReason
            self.observedStale = stale
            if let prefixStable {
                self.prefixStable = prefixStable
                self.prefixNote = prefixNote
            } else {
                let stability = HeylookJinjaRenderer.checkPrefixStability(template: template)
                self.prefixStable = stability.stable
                self.prefixNote = prefixNote ?? stability.note
            }
            self.modifiedSinceDownload = modifiedSinceDownload
            self.caps = caps ?? HeylookJinjaRenderer.detectCapabilities(template: template)
            self.overrideTemplate = overrideTemplate
            self.sources = sources
            self.refusedShapes = refusedShapes
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            let source = try c.decode(String.self, forKey: .source)
            let hasOverride = try c.decodeIfPresent(Bool.self, forKey: .hasOverride)
                ?? c.decodeIfPresent(Bool.self, forKey: .overridePresent)
                ?? false
            let template = try c.decode(String.self, forKey: .template)
            let origin = try c.decodeIfPresent(String.self, forKey: .origin)
            let writable = try c.decodeIfPresent(Bool.self, forKey: .writable) ?? !HeylookConfig.isReadOnlyModelConfig
            let inertReason = try c.decodeIfPresent(String.self, forKey: .inertReason)
            let stale = try c.decodeIfPresent(Bool.self, forKey: .stale)
            let prefixStable = try c.decodeIfPresent(Bool.self, forKey: .prefixStable)
            let prefixNote = try c.decodeIfPresent(String.self, forKey: .prefixNote)
            let modified = try c.decodeIfPresent(Bool.self, forKey: .modifiedSinceDownload)
            let caps = try c.decodeIfPresent(TemplateCapabilities.self, forKey: .caps)
            let overrideTemplate = try c.decodeIfPresent(String.self, forKey: .overrideTemplate)
            let sources = try c.decodeIfPresent([ChatTemplateSourceEntry].self, forKey: .sources) ?? []
            let refusedShapes = try c.decodeIfPresent([String].self, forKey: .refusedShapes) ?? []
            self.init(
                source: source,
                hasOverride: hasOverride,
                template: template,
                origin: origin,
                writable: writable,
                inertReason: inertReason,
                stale: stale,
                prefixStable: prefixStable,
                prefixNote: prefixNote,
                modifiedSinceDownload: modified,
                caps: caps,
                overrideTemplate: overrideTemplate,
                sources: sources,
                refusedShapes: refusedShapes
            )
        }

        public func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(source, forKey: .source)
            try c.encode(hasOverride, forKey: .hasOverride)
            try c.encode(hasOverride, forKey: .overridePresent)
            try c.encode(template, forKey: .template)
            try c.encode(origin, forKey: .origin)
            try c.encode(writable, forKey: .writable)
            try c.encode(inertReason, forKey: .inertReason)
            if let observedStale {
                try c.encode(observedStale, forKey: .stale)
            } else {
                try c.encodeNil(forKey: .stale)
            }
            try c.encode(prefixStable, forKey: .prefixStable)
            try c.encode(prefixNote, forKey: .prefixNote)
            try c.encode(modifiedSinceDownload, forKey: .modifiedSinceDownload)
            try c.encode(caps, forKey: .caps)
            if let overrideTemplate {
                try c.encode(overrideTemplate, forKey: .overrideTemplate)
            } else {
                try c.encodeNil(forKey: .overrideTemplate)
            }
            try c.encode(sources, forKey: .sources)
            try c.encode(refusedShapes, forKey: .refusedShapes)
        }
    }

    public static func sha256Hex(_ text: String) -> String {
        let digest = SHA256.hash(data: Data(text.utf8))
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    private static func hfFileProvenance(fileURL: URL, repoRoot: URL) -> (provenance: String, commit: String?, modifiedSinceDownload: Bool?) {
        let fm = FileManager.default
        guard let fileData = try? Data(contentsOf: fileURL) else {
            return ("no download record", nil, nil)
        }
        let fileName = fileURL.lastPathComponent
        let dir = fileURL.deletingLastPathComponent()
        var candidateRoots = [dir]
        if repoRoot.standardizedFileURL.path != dir.standardizedFileURL.path {
            candidateRoots.append(repoRoot)
        } else {
            candidateRoots.append(dir.deletingLastPathComponent())
        }

        for root in candidateRoots {
            let metaURL = root
                .appendingPathComponent(".cache", isDirectory: true)
                .appendingPathComponent("huggingface", isDirectory: true)
                .appendingPathComponent("download", isDirectory: true)
                .appendingPathComponent("\(fileName).metadata")
            guard fm.fileExists(atPath: metaURL.path),
                  let metaText = try? String(contentsOf: metaURL, encoding: .utf8)
            else { continue }

            let lines = metaText
                .components(separatedBy: .newlines)
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            guard lines.count >= 2 else { continue }
            let commitRaw = lines[0]
            let commit: String? = commitRaw.isEmpty ? nil : commitRaw
            let rawETag = lines[1].trimmingCharacters(in: CharacterSet(charactersIn: "\"'")).lowercased()
            if rawETag.count == 40, rawETag.allSatisfy({ $0.isHexDigit }) {
                var gitBlob = Data("blob \(fileData.count)\0".utf8)
                gitBlob.append(fileData)
                let digest = Insecure.SHA1.hash(data: gitBlob)
                    .map { String(format: "%02x", $0) }
                    .joined()
                let modified = (digest != rawETag)
                return (modified ? "modified since download" : "downloaded", commit, modified)
            } else if rawETag.count == 64, rawETag.allSatisfy({ $0.isHexDigit }) {
                let digest = SHA256.hash(data: fileData)
                    .map { String(format: "%02x", $0) }
                    .joined()
                let modified = (digest != rawETag)
                return (modified ? "modified since download" : "downloaded", commit, modified)
            }
        }
        return ("no download record", nil, nil)
    }

    /// Checks HuggingFace Hub `.cache/huggingface/download/<filename>.metadata` git-blob SHA-1 / LFS SHA-256 ETag
    /// to detect whether a vendor file on disk was edited after download (`chat_template_files.py`).
    /// Returns `nil` when no `.metadata` file exists, `false` when clean, and `true` when modified.
    public static func checkModifiedSinceDownload(fileURL: URL, repoRoot: URL? = nil) -> Bool? {
        let dir = fileURL.deletingLastPathComponent()
        return hfFileProvenance(fileURL: fileURL, repoRoot: repoRoot ?? dir).modifiedSinceDownload
    }

    /// Extracts default chat template string from `tokenizer_config.json` or `chat_template.json`.
    private static func readTemplateFromJSONFile(at url: URL) -> String? {
        guard let dict = loadJSONDictionary(at: url) else { return nil }
        if let str = dict["chat_template"] as? String {
            return str
        }
        if let list = dict["chat_template"] as? [[String: Any]] {
            if let defEntry = list.first(where: { ($0["name"] as? String) == "default" }),
               let tpl = defEntry["template"] as? String {
                return tpl
            }
            if let firstTpl = list.first?["template"] as? String {
                return firstTpl
            }
        }
        return nil
    }

    /// Inspects the active chat template in `candidateDir` across the full template ladder:
    /// inline/sidecar `chat_template` -> `chat_template_path` -> `chat_template.heylook.jinja` ->
    /// `chat_template.jinja` -> `tokenizer_config.json` -> `chat_template.json` -> `gguf_embedded`.
    public static func inspectChatTemplate(
        in candidateDir: URL,
        fallbackSource: String = "none",
        loadedTemplateText: String? = nil,
        loadedTemplateSHA256: String? = nil,
        refusedShapes: [String]? = nil
    ) -> ChatTemplateState {
        let dir = candidateDir.pathExtension.lowercased() == "gguf"
            ? candidateDir.deletingLastPathComponent()
            : candidateDir
        let fm = FileManager.default
        let sidecar = loadSidecar(in: dir)
        let overrideURL = dir.appendingPathComponent("chat_template.heylook.jinja")
        let sidecarURL = dir.appendingPathComponent("chat_template.jinja")
        let tokConfigURL = dir.appendingPathComponent("tokenizer_config.json")
        let chatTemplateJSONURL = dir.appendingPathComponent("chat_template.json")
        let writable = !isReadOnlyModelConfig && fm.isWritableFile(atPath: dir.path)

        let overrideOnDisk: String? = fm.fileExists(atPath: overrideURL.path)
            ? (try? String(contentsOf: overrideURL, encoding: .utf8))
            : nil
        let hasOverride = overrideOnDisk != nil

        // Gather all candidate template copies in ladder order so `sources` reports every copy present.
        var rawCandidates: [(label: String, fileURL: URL?, body: String, fixedProv: String?, origin: String, sourceName: String)] = []

        if let inlineOrRef = sidecar?.chatTemplate, !inlineOrRef.isEmpty {
            let candidateFile = inlineOrRef.hasPrefix("/")
                ? URL(fileURLWithPath: inlineOrRef)
                : dir.appendingPathComponent(inlineOrRef)
            if fm.fileExists(atPath: candidateFile.path),
               let t = try? String(contentsOf: candidateFile, encoding: .utf8) {
                rawCandidates.append(("explicit path", candidateFile, t, "explicit path", "sidecar", candidateFile.lastPathComponent))
            } else {
                rawCandidates.append(("model.heylook.toml", nil, inlineOrRef, "configured", "sidecar", "model.heylook.toml"))
            }
        }

        if let explicitPath = sidecar?.chatTemplatePath, !explicitPath.isEmpty {
            let explicitURL = explicitPath.hasPrefix("/")
                ? URL(fileURLWithPath: explicitPath)
                : dir.appendingPathComponent(explicitPath)
            if let t = try? String(contentsOf: explicitURL, encoding: .utf8) {
                rawCandidates.append(("explicit path", explicitURL, t, "explicit path", "explicit_path", explicitURL.lastPathComponent))
            }
        }

        if let overrideOnDisk {
            rawCandidates.append(("heylook override", overrideURL, overrideOnDisk, "heylook override", "operator_override", "chat_template.heylook.jinja"))
        }

        let allowSidecar = sidecar?.useSidecarChatTemplate ?? true
        if fm.fileExists(atPath: sidecarURL.path),
           let t = try? String(contentsOf: sidecarURL, encoding: .utf8),
           !t.isEmpty {
            if allowSidecar {
                rawCandidates.append(("chat_template.jinja", sidecarURL, t, nil, "vendor_sidecar", "chat_template.jinja"))
            }
        }

        if let tokTpl = readTemplateFromJSONFile(at: tokConfigURL), !tokTpl.isEmpty {
            rawCandidates.append(("tokenizer_config.json (its chat_template)", tokConfigURL, tokTpl, nil, "tokenizer_config", "tokenizer_config.json"))
        }

        if let jsonTpl = readTemplateFromJSONFile(at: chatTemplateJSONURL), !jsonTpl.isEmpty {
            rawCandidates.append(("chat_template.json (its chat_template)", chatTemplateJSONURL, jsonTpl, nil, "chat_template_json", "chat_template.json"))
        }

        if let ggufURL = firstGGUFFile(in: candidateDir),
           let ggufHeader = GGUFHeaderReader.readFileHeader(at: ggufURL),
           let embedded = ggufHeader.embeddedChatTemplate,
           !embedded.isEmpty {
            rawCandidates.append(("embedded in the GGUF", nil, embedded, "embedded", "gguf_header", "gguf_embedded"))
        }

        let winner = rawCandidates.first
        let activeTemplate = winner?.body ?? ""
        let activeSource = winner?.sourceName ?? fallbackSource
        let activeOrigin = winner?.origin ?? "fallback"

        let inertReason: String?
        if let explicitPath = sidecar?.chatTemplatePath, !explicitPath.isEmpty {
            inertReason = "Explicit chat_template_path ('\(explicitPath)') in model.heylook.toml overrides chat_template.heylook.jinja."
        } else if hasOverride, winner?.origin != "operator_override" {
            inertReason = "chat_template.heylook.jinja is on disk but not in force — the model resolves to '\(activeSource)' instead."
        } else {
            inertReason = nil
        }

        // Truthful staleness: `nil` when unloaded (neither loadedTemplateText nor loadedTemplateSHA256 known).
        let activeSHA = activeTemplate.isEmpty ? nil : sha256Hex(activeTemplate)
        let observedStale: Bool?
        if let loadedSHA = loadedTemplateSHA256 {
            observedStale = (activeSHA != nil) ? (loadedSHA != activeSHA) : false
        } else if let loadedTemplateText {
            observedStale = loadedTemplateText != activeTemplate
        } else {
            observedStale = nil
        }

        var modifiedWinner: Bool? = nil
        if let winnerFile = winner?.fileURL, winner?.fixedProv == nil {
            modifiedWinner = checkModifiedSinceDownload(fileURL: winnerFile, repoRoot: dir)
        }

        // Build full `sources` ladder entries
        var claimed = false
        var sourceEntries: [ChatTemplateSourceEntry] = []
        sourceEntries.reserveCapacity(rawCandidates.count)
        for cand in rawCandidates {
            let prov: String
            let commit: String?
            if let fixed = cand.fixedProv {
                prov = fixed
                commit = nil
            } else if let url = cand.fileURL {
                let hf = hfFileProvenance(fileURL: url, repoRoot: dir)
                prov = hf.provenance
                commit = hf.commit
            } else {
                prov = "no download record"
                commit = nil
            }
            let isInForce = !claimed && !activeTemplate.isEmpty && cand.body == activeTemplate
            claimed = claimed || isInForce
            let stability = HeylookJinjaRenderer.checkPrefixStability(template: cand.body)
            let copyInfo = ModelTemplateInfo.analyze(
                templateText: cand.body,
                templateSource: cand.fileURL?.lastPathComponent ?? cand.sourceName
            )
            sourceEntries.append(ChatTemplateSourceEntry(
                source: cand.label,
                file: cand.fileURL?.lastPathComponent,
                sha256: sha256Hex(cand.body),
                inForce: isInForce,
                provenance: prov,
                downloadCommit: commit,
                prefixStable: stability.stable,
                prefixNote: stability.note,
                thinking: copyInfo.thinkingControls.toEngineThinkingFacts(templateName: cand.fileURL?.lastPathComponent ?? cand.sourceName),
                template: cand.body
            ))
        }

        // If `chat_template.jinja` exists when `use_sidecar_chat_template == false`, still list it in `sources` (with `in_force: false`).
        if !allowSidecar,
           fm.fileExists(atPath: sidecarURL.path),
           let disabledBody = try? String(contentsOf: sidecarURL, encoding: .utf8),
           !disabledBody.isEmpty {
            let hf = hfFileProvenance(fileURL: sidecarURL, repoRoot: dir)
            let stability = HeylookJinjaRenderer.checkPrefixStability(template: disabledBody)
            let copyInfo = ModelTemplateInfo.analyze(templateText: disabledBody, templateSource: "chat_template.jinja")
            sourceEntries.append(ChatTemplateSourceEntry(
                source: "chat_template.jinja (bypassed by use_sidecar_chat_template = false)",
                file: "chat_template.jinja",
                sha256: sha256Hex(disabledBody),
                inForce: false,
                provenance: hf.provenance,
                downloadCommit: hf.commit,
                prefixStable: stability.stable,
                prefixNote: stability.note,
                thinking: copyInfo.thinkingControls.toEngineThinkingFacts(templateName: "chat_template.jinja"),
                template: disabledBody
            ))
        }

        return ChatTemplateState(
            source: activeSource,
            hasOverride: hasOverride,
            template: activeTemplate,
            origin: activeOrigin,
            writable: writable,
            inertReason: inertReason,
            stale: observedStale,
            modifiedSinceDownload: modifiedWinner,
            overrideTemplate: overrideOnDisk,
            sources: sourceEntries,
            refusedShapes: refusedShapes ?? []
        )
    }

    /// True when `chat_template.heylook.jinja` exists inside `candidateDir`.
    public static func hasChatTemplateOverride(in candidateDir: URL) -> Bool {
        let dir = candidateDir.pathExtension.lowercased() == "gguf"
            ? candidateDir.deletingLastPathComponent()
            : candidateDir
        return FileManager.default.fileExists(atPath: dir.appendingPathComponent("chat_template.heylook.jinja").path)
    }

    /// Validates Jinja2 syntax and standard message shapes, then writes `chat_template.heylook.jinja`
    /// inside `candidateDir` without mutating vendor files.
    @discardableResult
    public static func writeChatTemplateOverride(
        _ template: String,
        in candidateDir: URL
    ) throws -> ChatTemplateState {
        try HeylookJinjaRenderer.validateSyntax(template)
        let refused = HeylookJinjaRenderer.probeRefusedShapes(template: template)
        let dir = candidateDir.pathExtension.lowercased() == "gguf"
            ? candidateDir.deletingLastPathComponent()
            : candidateDir
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let overrideURL = dir.appendingPathComponent("chat_template.heylook.jinja")
        try template.write(to: overrideURL, atomically: true, encoding: .utf8)
        return inspectChatTemplate(in: candidateDir, refusedShapes: refused)
    }

    /// Removes `chat_template.heylook.jinja` from `candidateDir` and returns the reverted template state.
    @discardableResult
    public static func deleteChatTemplateOverride(
        in candidateDir: URL,
        fallbackSource: String = "gguf_embedded"
    ) -> ChatTemplateState {
        let dir = candidateDir.pathExtension.lowercased() == "gguf"
            ? candidateDir.deletingLastPathComponent()
            : candidateDir
        let overrideURL = dir.appendingPathComponent("chat_template.heylook.jinja")
        if FileManager.default.fileExists(atPath: overrideURL.path) {
            try? FileManager.default.removeItem(at: overrideURL)
        }
        return inspectChatTemplate(in: candidateDir, fallbackSource: fallbackSource)
    }

    /// Evaluates the model's real Jinja2 chat template against `turns` and returns the rendered prompt,
    /// special-token markers, continuation flag, and dropped/unrendered media counts.
    public static func renderPromptDetailed(
        in candidateDir: URL?,
        system: String?,
        turns: [MessagesRequest.MessageTurn],
        thinkingEnabled: Bool = false,
        thinkingDepth: String? = nil,
        continuation: Bool? = nil,
        modelSupportsVision: Bool? = nil,
        modelSupportsAudio: Bool? = nil
    ) throws -> PromptRenderResult {
        var source = "default_chatml"
        var templateText = ""
        var templateInfo = ModelTemplateInfo.analyze(templateText: "")
        var bosToken = ""
        var eosToken = ""
        var effectiveVision = modelSupportsVision ?? true
        var effectiveAudio = modelSupportsAudio ?? true

        if let candidateDir {
            let dir = resolveModelDirectoryURL(from: candidateDir.path)
            let state = inspectChatTemplate(in: dir, fallbackSource: "default_chatml")
            templateText = state.template
            source = state.source
            templateInfo = ModelTemplateInfo.inspect(modelDirectory: dir)

            if let tokCfg = loadJSONDictionary(at: dir.appendingPathComponent("tokenizer_config.json")) {
                if let b = tokCfg["bos_token"] as? String { bosToken = b }
                else if let bDict = tokCfg["bos_token"] as? [String: Any], let c = bDict["content"] as? String { bosToken = c }
                if let e = tokCfg["eos_token"] as? String { eosToken = e }
                else if let eDict = tokCfg["eos_token"] as? [String: Any], let c = eDict["content"] as? String { eosToken = c }
            }
            if modelSupportsVision == nil {
                let mmproj = discoverMMProj(in: dir)
                effectiveVision = ModelTemplateInfo.hasVisionConfiguration(in: dir) || mmproj != nil
            }
            if modelSupportsAudio == nil {
                let cfg = loadJSONDictionary(at: dir.appendingPathComponent("config.json"))
                let mmprojHeader = discoverMMProj(in: dir).flatMap { GGUFHeaderReader.readFileHeader(at: URL(fileURLWithPath: $0)) }
                effectiveAudio = (cfg?["audio_config"] != nil) || (mmprojHeader?.hasAudioEncoder == true)
            }
        }

        let effectiveTemplate = templateText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? HeylookJinjaRenderer.defaultChatMLTemplate
            : templateText
        let caps = HeylookJinjaRenderer.detectCapabilities(template: effectiveTemplate)

        let isContinuation = continuation ?? (turns.last?.role == "assistant")
        var droppedMedia = 0
        var unrenderedMedia = 0
        var jinjaMessages: [JinjaValue] = []

        if let sys = system, !sys.isEmpty, turns.first?.role != "system" {
            jinjaMessages.append(.object([
                "role": .string("system"),
                "content": .string(sys),
            ]))
        }

        for turn in turns {
            let orderedParts = turn.parts
            let hasMediaParts = orderedParts.contains {
                if case .media = $0 { return true }
                return false
            }

            var msgObj: [String: JinjaValue] = [
                "role": .string(turn.role),
            ]
            if let thinking = turn.thinking, !thinking.isEmpty {
                msgObj["thinking"] = .string(thinking)
                msgObj["reasoning_content"] = .string(thinking)
            }

            if hasMediaParts {
                var keptParts: [JinjaValue] = []
                for part in orderedParts {
                    switch part {
                    case .text(let text):
                        if !text.isEmpty {
                            keptParts.append(.object([
                                "type": .string("text"),
                                "text": .string(text),
                            ]))
                        }
                    case .thinking(let th):
                        if !th.isEmpty && msgObj["thinking"] == nil {
                            msgObj["thinking"] = .string(th)
                            msgObj["reasoning_content"] = .string(th)
                        }
                    case .media(let media):
                        if media.kind == "image" {
                            if !effectiveVision {
                                droppedMedia += 1
                            } else {
                                if !caps.supportsVision {
                                    unrenderedMedia += 1
                                }
                                keptParts.append(.object(["type": .string("image")]))
                            }
                        } else if media.kind == "audio" {
                            if !effectiveAudio {
                                droppedMedia += 1
                            } else {
                                if !caps.supportsAudio {
                                    unrenderedMedia += 1
                                }
                                keptParts.append(.object(["type": .string("audio")]))
                            }
                        }
                    }
                }
                if keptParts.isEmpty || (!caps.requiresTypedContent && !caps.supportsVision && !caps.supportsAudio) {
                    msgObj["content"] = .string(turn.content)
                } else {
                    msgObj["content"] = .array(keptParts)
                }
            } else {
                msgObj["content"] = .string(turn.content)
            }
            jinjaMessages.append(.object(msgObj))
        }

        var context: [String: JinjaValue] = [
            "messages": .array(jinjaMessages),
            "add_generation_prompt": .bool(!isContinuation),
            "enable_thinking": .bool(thinkingEnabled),
            "bos_token": .string(bosToken),
            "eos_token": .string(eosToken),
            "content": .string(turns.last?.content ?? ""),
        ]
        if let depth = thinkingDepth, !depth.isEmpty {
            if let depthVar = templateInfo.thinkingControls.depthVariable {
                context[depthVar] = .string(depth)
            }
            context["reasoning_effort"] = .string(depth)
        } else if !thinkingEnabled, let offDepth = templateInfo.thinkingControls.depthOffValues.first {
            if let depthVar = templateInfo.thinkingControls.depthVariable {
                context[depthVar] = .string(offDepth)
            }
            context["reasoning_effort"] = .string(offDepth)
        }

        var rendered = try HeylookJinjaRenderer.render(template: effectiveTemplate, context: context)
        if isContinuation {
            let turnEndCandidates = [
                eosToken,
                "<|im_end|>\n", "<|im_end|>",
                "<end_of_turn>\n", "<end_of_turn>",
                "<turn|>\n", "<turn|>",
                "<|eot_id|>", "<|end|>", "<|eot|>",
            ].filter { !$0.isEmpty }
            for suffix in turnEndCandidates {
                if rendered.hasSuffix(suffix) {
                    rendered.removeLast(suffix.count)
                    break
                }
            }
        }

        let markers = HeylookJinjaRenderer.extractMarkers(
            in: rendered,
            specialTokens: templateInfo.specialTokens
        )
        return PromptRenderResult(
            prompt: rendered,
            source: source,
            markers: markers,
            continuation: isContinuation,
            droppedMedia: droppedMedia,
            unrenderedMedia: unrenderedMedia
        )
    }

    /// Renders a model-derived prompt preview by evaluating the model directory's active Jinja2 template
    /// (`chat_template.heylook.jinja`, `chat_template.jinja`, `tokenizer_config.json`, or `gguf_embedded`).
    public static func renderPromptPreview(
        in candidateDir: URL?,
        system: String?,
        messages: [(role: String, content: String, thinking: String?)],
        thinkingEnabled: Bool = false,
        thinkingDepth: String? = nil
    ) -> (prompt: String, source: String) {
        let turns = messages.map {
            MessagesRequest.MessageTurn(role: $0.role, content: $0.content, thinking: $0.thinking)
        }
        do {
            let result = try renderPromptDetailed(
                in: candidateDir,
                system: system,
                turns: turns,
                thinkingEnabled: thinkingEnabled,
                thinkingDepth: thinkingDepth,
                continuation: false
            )
            return (result.prompt, result.source)
        } catch {
            return ("/* Jinja template error: \(error.localizedDescription) */", "template_error")
        }
    }

    /// Convenience overload accepting a `modelPath` string directly.
    public static func renderPromptPreview(
        modelPath: String,
        provider: EngineProviderKind = .mlx,
        turns: [(role: String, content: String, thinking: String?)],
        thinkingEnabled: Bool = false,
        thinkingDepth: String? = nil
    ) -> (prompt: String, source: String) {
        let dirURL = modelPath.isEmpty ? nil : resolveModelDirectoryURL(from: modelPath)
        return renderPromptPreview(
            in: dirURL,
            system: nil,
            messages: turns,
            thinkingEnabled: thinkingEnabled,
            thinkingDepth: thinkingDepth
        )
    }

    /// Discovers a `mmproj*.gguf` multimodal vision projector in `candidateDir` or its parent repo directory.
    public static func discoverMMProj(in candidateDir: URL) -> String? {
        let fm = FileManager.default
        for folder in [candidateDir, candidateDir.deletingLastPathComponent()] {
            guard let items = try? fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil) else {
                continue
            }
            for item in items.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                let lower = item.lastPathComponent.lowercased()
                if lower.hasSuffix(".gguf") && lower.contains("mmproj") {
                    return item.standardizedFileURL.path
                }
            }
        }
        return nil
    }

    /// Strips `-00001-of-00005` shard suffix and `.gguf` extension from a GGUF filename (`model_importer.py`).
    public static func ggufModelStem(from filename: String) -> String {
        var name = filename
        if name.lowercased().hasSuffix(".gguf") {
            name = String(name.dropLast(5))
        }
        if let range = name.range(of: #"-\d{5}-of-\d{5}$"#, options: .regularExpression) {
            name.removeSubrange(range)
        }
        return name
    }

    /// True when `candidateDir` is a per-quant variant subfolder (e.g. `UD-Q6_K_XL/` or `Q8_0/`)
    /// whose name is a proper substring of the primary `.gguf` file stem (`model_importer.py`).
    public static func isGGUFVariantDirectory(_ candidateDir: URL, primaryGGUFFile: URL) -> Bool {
        let stem = ggufModelStem(from: primaryGGUFFile.lastPathComponent).lowercased()
        let dirName = candidateDir.lastPathComponent.lowercased()
        return dirName != stem && stem.contains(dirName)
    }

    /// Discovers all models configured in this `HeylookConfig`, combining `scanFolders`
    /// and explicit `[[models]]` entries (`explicitModels` take precedence on matching `modelID` or `modelPath`).
    public func discoverConfiguredModels(
        includeCoreAI: Bool = FeatureFlags.enableCoreAI
    ) -> [EngineDescription] {
        let folderURLs = scanFolders.map { URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath) }
        return Self.discoverModels(
            in: folderURLs,
            explicitModels: explicitModels,
            includeCoreAI: includeCoreAI
        )
    }

    /// Returns true when `dir` directly contains root-level model weight assets (non-recursive).
    private static func directoryHasRootCheckpointAssets(
        _ dir: URL,
        fm: FileManager,
        drafterSubfolderNames: Set<String>
    ) -> Bool {
        guard let items = try? fm.contentsOfDirectory(
            at: dir,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else {
            return false
        }
        var hasMetadata = false
        var hasCoreAIBundle = false
        var hasWhisperEnc = false
        var hasWhisperDec = false
        for item in items {
            let name = item.lastPathComponent
            let lower = name.lowercased()
            let ext = item.pathExtension.lowercased()
            if lower == "model.safetensors.index.json" || lower == "consolidated.safetensors.index.json" {
                return true
            }
            if ext == "safetensors" {
                return true
            }
            if ext == "gguf" {
                if !lower.contains("mmproj")
                    && !lower.hasPrefix("mtp-")
                    && !lower.hasPrefix("dflash-")
                    && !lower.hasPrefix("dspark-")
                    && !lower.hasPrefix("eagle3-")
                    && !lower.contains("-dspark-") {
                    return true
                }
            }
            if lower == "metadata.json" {
                hasMetadata = true
            } else if lower == "encoder.aimodel" {
                hasWhisperEnc = true
            } else if lower == "decoder.aimodel" {
                hasWhisperDec = true
            } else if (ext == "aimodel" || ext == "mlmodelc") && !drafterSubfolderNames.contains(lower) {
                hasCoreAIBundle = true
            }
        }
        return (hasMetadata && hasCoreAIBundle) || (hasWhisperEnc && hasWhisperDec)
    }

    /// True when `config.json` identifies a standalone ASR checkpoint (NeMo/Parakeet/Cohere ASR/Whisper)
    /// that must not be advertised as an `[mlx]` chat model.
    private static func isStandaloneASRCheckpoint(configJSON: [String: Any]?) -> Bool {
        guard let configJSON else { return false }
        let modelTypeLower = (configJSON["model_type"] as? String)?.lowercased() ?? ""
        if modelTypeLower.contains("asr") || modelTypeLower.contains("whisper") || modelTypeLower.contains("parakeet") {
            return true
        }
        if let target = (configJSON["target"] as? String)?.lowercased(),
           target.contains("nemo.collections.asr") {
            return true
        }
        if configJSON["rnnt_reduction"] != nil {
            return true
        }
        if let defaults = configJSON["model_defaults"] as? [String: Any],
           defaults["tdt_durations"] != nil {
            return true
        }
        if let archs = configJSON["architectures"] as? [String],
           archs.contains(where: {
               $0.localizedCaseInsensitiveContains("Asr")
                   || $0.localizedCaseInsensitiveContains("ForCTC")
                   || $0.localizedCaseInsensitiveContains("ForSpeechSeq2Seq")
           }) {
            return true
        }
        return false
    }

    /// Scans `scanFolders` for `.safetensors` (MLX), `.aimodel` / `.mlmodelc` (CoreAI / ANE),
    /// and `.gguf` (llama-server) model directories (following symlinked subfolders), merging any
    /// `model.heylook.toml` sidecar as well as explicit `[[models]]` entries from `heylook.toml`.
    public static func discoverModels(
        in folders: [URL],
        explicitModels: [ExplicitModelEntry] = [],
        includeCoreAI: Bool = FeatureFlags.enableCoreAI
    ) -> [EngineDescription] {
        var byID: [String: EngineDescription] = [:]
        let fm = FileManager.default
        let drafterSubfolderNames: Set<String> = ["mtp", "dspark", "dflash", "eagle3", "coreml", "ane"]
        var visitedCanonicalRoots = Set<String>()
        var rootQueue: [(scanURL: URL, aliasName: String?)] = []

        for root in folders {
            let expandedRoot = URL(fileURLWithPath: (root.path as NSString).expandingTildeInPath).resolvingSymlinksInPath().standardizedFileURL
            guard fm.fileExists(atPath: expandedRoot.path) else { continue }
            if visitedCanonicalRoots.insert(expandedRoot.path).inserted {
                rootQueue.append((expandedRoot, nil))
            }
        }

        var visitedDirs = Set<String>()
        var queueIndex = 0
        while queueIndex < rootQueue.count {
            let currentRoot = rootQueue[queueIndex]
            queueIndex += 1
            let expandedRoot = currentRoot.scanURL
            let expandedRootStdPath = expandedRoot.standardizedFileURL.path

            // If this queued entry is itself a symlinked checkpoint directory, inspect it directly.
            if let aliasName = currentRoot.aliasName,
               directoryHasRootCheckpointAssets(expandedRoot, fm: fm, drafterSubfolderNames: drafterSubfolderNames) {
                let dirPath = expandedRootStdPath
                if !visitedDirs.contains(dirPath) {
                    visitedDirs.insert(dirPath)
                    let aliasLower = aliasName.lowercased()
                    let isDrafterAlias = drafterSubfolderNames.contains(aliasLower)
                        || aliasLower.hasSuffix("-assistant")
                        || aliasLower.hasSuffix("-mtp")
                        || aliasLower.contains("-mtp-")
                        || aliasLower.contains("-dspark-")
                    if !isDrafterAlias {
                        let rootItems = (try? fm.contentsOfDirectory(
                            at: expandedRoot,
                            includingPropertiesForKeys: nil,
                            options: [.skipsHiddenFiles]
                        )) ?? []
                        let primaryGGUF = firstGGUFFile(in: expandedRoot)
                        let hasSafetensors = rootItems.contains { item in
                            let lower = item.lastPathComponent.lowercased()
                            return item.pathExtension.lowercased() == "safetensors"
                                || lower == "model.safetensors.index.json"
                                || lower == "consolidated.safetensors.index.json"
                        }
                        let detectedProvider: EngineProviderKind
                        let defaultPlacement: ComputePlacement
                        if primaryGGUF != nil {
                            detectedProvider = .gguf
                            defaultPlacement = .ggufSubprocess
                        } else if hasSafetensors {
                            detectedProvider = .mlx
                            defaultPlacement = .mlxGPU
                        } else {
                            detectedProvider = .coreai
                            defaultPlacement = .ane
                        }
                        let configJSON = loadJSONDictionary(at: expandedRoot.appendingPathComponent("config.json"))
                        let modelTypeLower = (configJSON?["model_type"] as? String)?.lowercased() ?? ""
                        let isExcluded = (!includeCoreAI && detectedProvider == .coreai)
                            || modelTypeLower == "gemma4_assistant"
                            || modelTypeLower.hasSuffix("_assistant")
                            || modelTypeLower == "qwen3_tts"
                            || modelTypeLower.hasSuffix("_tts")
                            || (detectedProvider == .mlx && isStandaloneASRCheckpoint(configJSON: configJSON))
                        if !isExcluded {
                            let sidecar = loadSidecar(in: expandedRoot)
                            let desc = buildEngineDescription(
                                for: expandedRoot,
                                detectedProvider: detectedProvider,
                                defaultPlacement: defaultPlacement,
                                primaryGGUFURL: primaryGGUF,
                                configJSON: configJSON,
                                explicitID: sidecar?.id ?? aliasName,
                                explicitSidecar: sidecar
                            )
                            byID[desc.modelID] = desc
                        }
                    }
                }
                continue
            }

            guard let enumerator = fm.enumerator(
                at: expandedRoot,
                includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey],
                options: [.skipsHiddenFiles]
            ) else { continue }

            var claimedCheckpointDirs = Set<String>()
            for case let url as URL in enumerator {
                let rvals = try? url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
                let isDir = rvals?.isDirectory == true
                let isSymlink = rvals?.isSymbolicLink == true
                let stdPath = url.standardizedFileURL.path
                let parentPath = url.deletingLastPathComponent().standardizedFileURL.path

                if isSymlink {
                    let resolved = url.resolvingSymlinksInPath().standardizedFileURL
                    var targetIsDir: ObjCBool = false
                    if fm.fileExists(atPath: resolved.path, isDirectory: &targetIsDir), targetIsDir.boolValue {
                        let linkLower = url.lastPathComponent.lowercased()
                        if !drafterSubfolderNames.contains(linkLower),
                           visitedCanonicalRoots.insert(resolved.path).inserted {
                            rootQueue.append((resolved, url.lastPathComponent))
                        }
                        continue
                    }
                }

                if isDir {
                    if claimedCheckpointDirs.contains(where: { parentPath == $0 || parentPath.hasPrefix($0 + "/") }) {
                        enumerator.skipDescendants()
                        continue
                    }
                    let dirNameLower = url.lastPathComponent.lowercased()
                    if drafterSubfolderNames.contains(dirNameLower) {
                        enumerator.skipDescendants()
                        continue
                    }
                    if url.pathExtension.lowercased() != "aimodel"
                        && url.pathExtension.lowercased() != "mlmodelc"
                        && directoryHasRootCheckpointAssets(url, fm: fm, drafterSubfolderNames: drafterSubfolderNames) {
                        claimedCheckpointDirs.insert(stdPath)
                        continue
                    }
                    if url.pathExtension.lowercased() != "aimodel"
                        && url.pathExtension.lowercased() != "mlmodelc" {
                        continue
                    }
                } else if claimedCheckpointDirs.contains(where: { parentPath.hasPrefix($0 + "/") }) {
                    continue
                }

                let ext = url.pathExtension.lowercased()
                let candidateDir: URL
                let detectedProvider: EngineProviderKind
                let defaultPlacement: ComputePlacement
                var primaryGGUFURL: URL?

                if ext == "safetensors" {
                    candidateDir = url.deletingLastPathComponent()
                    detectedProvider = .mlx
                    defaultPlacement = .mlxGPU
                } else if ext == "aimodel" || ext == "mlmodelc" {
                    let parentDir = url.deletingLastPathComponent()
                    let urlLower = url.lastPathComponent.lowercased()
                    // Skip auxiliary ANE tower sub-bundles inside an MLX checkpoint's `coreml/` or `ane/` folder
                    if drafterSubfolderNames.contains(parentDir.lastPathComponent.lowercased())
                        || drafterSubfolderNames.contains(urlLower) {
                        enumerator.skipDescendants()
                        continue
                    }
                    guard includeCoreAI else {
                        enumerator.skipDescendants()
                        continue
                    }
                    guard let resolvedRoot = resolveCoreAIBundleRoot(for: url, scanRoot: expandedRoot) else {
                        continue
                    }
                    if resolvedRoot.standardizedFileURL.path == url.standardizedFileURL.path {
                        enumerator.skipDescendants()
                    }
                    candidateDir = resolvedRoot
                    detectedProvider = .coreai
                    defaultPlacement = .ane
                } else if ext == "gguf" {
                    let lowerName = url.lastPathComponent.lowercased()
                    if lowerName.contains("mmproj")
                        || lowerName.hasPrefix("mtp-")
                        || lowerName.hasPrefix("dflash-")
                        || lowerName.hasPrefix("dspark-")
                        || lowerName.hasPrefix("eagle3-")
                        || lowerName.contains("-dspark-") {
                        continue
                    }
                    let parentDir = url.deletingLastPathComponent()
                    if drafterSubfolderNames.contains(parentDir.lastPathComponent.lowercased()) {
                        continue
                    }
                    candidateDir = parentDir
                    detectedProvider = .gguf
                    defaultPlacement = .ggufSubprocess
                    primaryGGUFURL = url
                } else {
                    continue
                }

                let dirPath = candidateDir.standardizedFileURL.path
                guard !visitedDirs.contains(dirPath) else { continue }
                visitedDirs.insert(dirPath)
                if dirPath != expandedRootStdPath {
                    claimedCheckpointDirs.insert(dirPath)
                }

                let dirLower = candidateDir.lastPathComponent.lowercased()
                if drafterSubfolderNames.contains(dirLower)
                    || dirLower.hasSuffix("-assistant")
                    || dirLower.hasSuffix("-mtp")
                    || dirLower.contains("-mtp-")
                    || dirLower.contains("-dspark-") {
                    continue
                }

                let configJSON = loadJSONDictionary(at: candidateDir.appendingPathComponent("config.json"))
                let modelTypeLower = (configJSON?["model_type"] as? String)?.lowercased() ?? ""
                if modelTypeLower == "gemma4_assistant"
                    || modelTypeLower.hasSuffix("_assistant")
                    || modelTypeLower == "qwen3_tts"
                    || modelTypeLower.hasSuffix("_tts") {
                    continue
                }
                if detectedProvider == .mlx && isStandaloneASRCheckpoint(configJSON: configJSON) {
                    continue
                }
                if let archs = configJSON?["architectures"] as? [String],
                   archs.contains(where: {
                       $0.localizedCaseInsensitiveContains("assistant")
                           || $0 == "D1Model"
                           || $0.localizedCaseInsensitiveContains("Qwen3TTS")
                           || $0.localizedCaseInsensitiveContains("Diffusion")
                   }) {
                    continue
                }
                if configJSON?["mtp_num_layers"] != nil && configJSON?["num_hidden_layers"] == nil {
                    continue
                }

                let desc = buildEngineDescription(
                    for: candidateDir,
                    detectedProvider: detectedProvider,
                    defaultPlacement: defaultPlacement,
                    primaryGGUFURL: primaryGGUFURL,
                    configJSON: configJSON,
                    explicitID: nil,
                    explicitSidecar: nil
                )
                byID[desc.modelID] = desc
            }
        }

        for entry in explicitModels {
            let expandedURL = URL(fileURLWithPath: (entry.path as NSString).expandingTildeInPath).standardizedFileURL
            let ext = expandedURL.pathExtension.lowercased()
            let candidateDir = ext == "gguf" ? expandedURL.deletingLastPathComponent() : expandedURL
            let primaryGGUF = ext == "gguf" ? expandedURL : firstGGUFFile(in: candidateDir)
            let defaultPlacement: ComputePlacement
            switch entry.provider {
            case .mlx: defaultPlacement = .mlxGPU
            case .coreai: defaultPlacement = .ane
            case .gguf: defaultPlacement = .ggufSubprocess
            case .remote: defaultPlacement = .remote
            }
            let configJSON = loadJSONDictionary(at: candidateDir.appendingPathComponent("config.json"))
            let desc = buildEngineDescription(
                for: candidateDir,
                detectedProvider: entry.provider,
                defaultPlacement: defaultPlacement,
                primaryGGUFURL: primaryGGUF,
                configJSON: configJSON,
                explicitID: entry.id,
                explicitSidecar: entry.sidecar
            )
            // Remove any earlier folder-scanned entry that points at the same directory path
            if let existingSamePath = byID.first(where: { $0.value.modelPath == desc.modelPath })?.key {
                byID.removeValue(forKey: existingSamePath)
            }
            byID[desc.modelID] = desc
        }

        return byID.values.sorted { $0.modelID.localizedStandardCompare($1.modelID) == .orderedAscending }
    }

    /// Resolves the canonical root directory for a discovered `.aimodel` or `.mlmodelc` entry without
    /// ever collapsing a top-level `<model>.aimodel` directory into its parent `scanRoot`.
    private static func resolveCoreAIBundleRoot(for url: URL, scanRoot: URL) -> URL? {
        let fm = FileManager.default
        let standardizedURL = url.standardizedFileURL
        let standardizedScanRoot = scanRoot.standardizedFileURL
        let parentDir = standardizedURL.deletingLastPathComponent()

        var isDir: ObjCBool = false
        let existsAsDir = fm.fileExists(atPath: standardizedURL.path, isDirectory: &isDir) && isDir.boolValue
        if parentDir.path != standardizedScanRoot.path {
            let parentHasManifest = fm.fileExists(atPath: parentDir.appendingPathComponent("metadata.json").path)
            let parentHasWhisper = fm.fileExists(atPath: parentDir.appendingPathComponent("encoder.aimodel").path)
                && fm.fileExists(atPath: parentDir.appendingPathComponent("decoder.aimodel").path)
            if parentHasManifest || parentHasWhisper {
                return parentDir
            }
        }
        if existsAsDir {
            let hasManifest = fm.fileExists(atPath: standardizedURL.appendingPathComponent("metadata.json").path)
            let hasWhisperAssets = fm.fileExists(atPath: standardizedURL.appendingPathComponent("encoder.aimodel").path)
                && fm.fileExists(atPath: standardizedURL.appendingPathComponent("decoder.aimodel").path)
            if hasManifest || hasWhisperAssets || parentDir.path == standardizedScanRoot.path {
                return standardizedURL
            }
        }
        guard parentDir.path != standardizedScanRoot.path else {
            return existsAsDir ? standardizedURL : nil
        }
        return parentDir
    }

    /// Reads compiled `EmbeddingGemma2TextANE.mlmodelc/metadata.json` (multi-function or single-function)
    /// to derive the maximum static sequence bucket (e.g., `2048`) without depending on `HeylookEmbeddings`.
    private static func compiledANETextMaxSequence(in bundleDir: URL) -> Int? {
        let candidates = [
            bundleDir.appendingPathComponent("coreml/EmbeddingGemma2TextANE.mlmodelc/metadata.json"),
            bundleDir.appendingPathComponent("EmbeddingGemma2TextANE.mlmodelc/metadata.json"),
        ]
        guard let metaURL = candidates.first(where: { FileManager.default.fileExists(atPath: $0.path) }),
              let data = try? Data(contentsOf: metaURL),
              let raw = try? JSONSerialization.jsonObject(with: data)
        else {
            return nil
        }
        let entries: [[String: Any]]
        if let arr = raw as? [[String: Any]] {
            entries = arr
        } else if let dict = raw as? [String: Any] {
            entries = [dict]
        } else {
            return nil
        }

        var maxSeq: Int?
        func inspectSchema(_ schema: [[String: Any]]) {
            for input in schema where (input["name"] as? String) == "packed_input" {
                if let enumStr = input["enumeratedShapes"] as? String,
                   let enumData = enumStr.data(using: .utf8),
                   let shapes = try? JSONSerialization.jsonObject(with: enumData) as? [[Int]] {
                    for shape in shapes where shape.count >= 2 && shape[1] > 0 {
                        maxSeq = max(maxSeq ?? 0, shape[1])
                    }
                }
                if let shapeStr = input["shape"] as? String,
                   let shapeData = shapeStr.data(using: .utf8),
                   let shape = try? JSONSerialization.jsonObject(with: shapeData) as? [Int],
                   shape.count >= 2, shape[1] > 0 {
                    maxSeq = max(maxSeq ?? 0, shape[1])
                }
            }
        }
        for entry in entries {
            if let fns = entry["functions"] as? [[String: Any]] {
                for fn in fns {
                    if let schema = fn["inputSchema"] as? [[String: Any]] {
                        inspectSchema(schema)
                    }
                }
            }
            if let schema = entry["inputSchema"] as? [[String: Any]] {
                inspectSchema(schema)
            }
        }
        return maxSeq
    }

    /// Inspects a Core AI bundle directory for `speech_recognizer` metadata (`parakeet_tdt` / `whisper`)
    /// or legacy Whisper `encoder.aimodel` + `decoder.aimodel` assets.
    public static func inspectSpeechRecognizerArchitecture(in bundleDir: URL) -> String? {
        let fm = FileManager.default
        if let meta = loadJSONDictionary(at: bundleDir.appendingPathComponent("metadata.json")),
           let kind = (meta["kind"] as? String)?.lowercased(),
           kind == "speech_recognizer" {
            if let cfg = meta["config"] as? [String: Any],
               let arch = cfg["architecture"] as? String,
               !arch.isEmpty {
                return arch.lowercased()
            }
            return "whisper"
        }
        let hasWhisperEncoder = fm.fileExists(atPath: bundleDir.appendingPathComponent("encoder.aimodel").path)
        let hasWhisperDecoder = fm.fileExists(atPath: bundleDir.appendingPathComponent("decoder.aimodel").path)
        if hasWhisperEncoder && hasWhisperDecoder {
            return "whisper"
        }
        return nil
    }

    private static func buildEngineDescription(
        for candidateDir: URL,
        detectedProvider: EngineProviderKind,
        defaultPlacement: ComputePlacement,
        primaryGGUFURL: URL?,
        configJSON: [String: Any]?,
        explicitID: String?,
        explicitSidecar: ModelSidecarConfig?
    ) -> EngineDescription {
        let fm = FileManager.default
        let dirPath = candidateDir.standardizedFileURL.path
        let isVariant = (detectedProvider == .gguf && primaryGGUFURL != nil)
            ? isGGUFVariantDirectory(candidateDir, primaryGGUFFile: primaryGGUFURL!)
            : false
        let repoRootDir = isVariant ? candidateDir.deletingLastPathComponent() : candidateDir

        let sidecarURL = fm.fileExists(atPath: candidateDir.appendingPathComponent("model.heylook.toml").path)
            ? candidateDir.appendingPathComponent("model.heylook.toml")
            : repoRootDir.appendingPathComponent("model.heylook.toml")
        let fileSidecar: ModelSidecarConfig? = (try? String(contentsOf: sidecarURL, encoding: .utf8))
            .map { ModelSidecarConfig.parseTOML($0) }
        let sidecar = explicitSidecar ?? fileSidecar

        let defaultID: String
        if isVariant, let primaryGGUFURL {
            defaultID = ggufModelStem(from: primaryGGUFURL.lastPathComponent)
        } else {
            defaultID = candidateDir.lastPathComponent
        }
        let modelID = explicitID ?? sidecar?.id ?? defaultID
        let provider = sidecar?.provider ?? detectedProvider
        let placementValue = sidecar?.computePlacement ?? defaultPlacement
        let placementProv: ProvenanceSource = sidecar?.computePlacement != nil ? .configured : .derived

        let ggufHeader = primaryGGUFURL.flatMap { GGUFHeaderReader.readFileHeader(at: $0) }
        let speechBundleArch = provider == .coreai ? inspectSpeechRecognizerArchitecture(in: candidateDir) : nil
        let isSpeechBundle = speechBundleArch != nil
        let paramsJSON: [String: Any]? = configJSON == nil
            ? loadJSONDictionary(at: candidateDir.appendingPathComponent("params.json"))
            : nil
        let coreAIMeta = provider == .coreai ? loadJSONDictionary(at: candidateDir.appendingPathComponent("metadata.json")) : nil
        let coreAILangArch = ((coreAIMeta?["language"] as? [String: Any])?["architecture"] as? String)
            ?? (coreAIMeta?["model_type"] as? String)
        let archString = speechBundleArch
            ?? (configJSON?["model_type"] as? String)
            ?? (configJSON?["architectures"] as? [String])?.first
            ?? (paramsJSON != nil ? "mistral" : nil)
            ?? coreAILangArch
            ?? ggufHeader?.architecture
            ?? provider.rawValue

        // Truthful embedding classification derived strictly from checkpoint artifacts — never from `modelID` substrings.
        let hasSentenceTransformers = fm.fileExists(atPath: candidateDir.appendingPathComponent("modules.json").path)
            || fm.fileExists(atPath: candidateDir.appendingPathComponent("config_sentence_transformers.json").path)
        let configModelType = (configJSON?["model_type"] as? String)?.lowercased() ?? ""
        let isBidirectional = (configJSON?["use_bidirectional_attention"] as? Bool) == true
        let isEmbedding = !isSpeechBundle && (
            hasSentenceTransformers
            || isBidirectional
            || configModelType == "embedding_gemma2"
            || configModelType.contains("embedding")
            || (coreAIMeta?["kind"] as? String)?.lowercased() == "embedding"
            || (ggufHeader?.isEmbedding == true)
        )

        let mmprojPath = provider == .gguf ? discoverMMProj(in: candidateDir) : nil
        let mmprojHeader = mmprojPath.flatMap { GGUFHeaderReader.readFileHeader(at: URL(fileURLWithPath: $0)) }
        let coreAIComponents = coreAIMeta?["components"] as? [String: Any]
        let hasCoreAIVision = coreAIComponents?["vision"] != nil
        let hasCoreAIAudio = coreAIComponents?["audio"] != nil
        let rawHasVision: Bool = if isSpeechBundle {
            false
        } else if provider == .gguf {
            (mmprojHeader?.hasVisionEncoder == true) || (mmprojPath != nil && mmprojHeader == nil)
        } else {
            ModelTemplateInfo.hasVisionConfiguration(in: candidateDir, configJSON: configJSON)
                || hasCoreAIVision
                || (paramsJSON?["vision_encoder"] != nil)
                || fm.fileExists(atPath: candidateDir.appendingPathComponent("model-vision.safetensors").path)
        }
        let hasVision = sidecar?.supportsVision ?? rawHasVision
        let hasAudio = isSpeechBundle
            || configJSON?["audio_config"] != nil
            || configJSON?["audio_token_id"] != nil
            || (mmprojHeader?.hasAudioEncoder == true)
            || hasCoreAIAudio
        let coreAIMaxCtx = (coreAIMeta?["maxContextLength"] as? Int)
            ?? (coreAIMeta?["max_context_length"] as? Int)
            ?? ((coreAIMeta?["language"] as? [String: Any])?["max_context_length"] as? Int)
        let embeddingMaxSeq: Int? = if isEmbedding {
            if provider == .coreai, let aneMax = Self.compiledANETextMaxSequence(in: candidateDir) {
                aneMax
            } else if let sbJSON = loadJSONDictionary(at: candidateDir.appendingPathComponent("sentence_bert_config.json")),
                      let maxSeq = (sbJSON["max_seq_length"] as? NSNumber)?.intValue, maxSeq > 0 {
                maxSeq
            } else if configModelType == "embedding_gemma2" {
                8192
            } else {
                nil
            }
        } else {
            nil
        }
        func validCtx(_ raw: Any?) -> Int? {
            guard let n = (raw as? NSNumber)?.intValue, n > 0, n <= 16_777_216 else { return nil }
            return n
        }
        let textConfigDict = configJSON?["text_config"] as? [String: Any]
        let ctxCandidates: [Int?] = [
            sidecar?.ctxSize,
            embeddingMaxSeq,
            validCtx(configJSON?["max_position_embeddings"]),
            validCtx(textConfigDict?["max_position_embeddings"]),
            validCtx(textConfigDict?["model_max_length"]),
            validCtx(configJSON?["model_max_length"]),
            validCtx(paramsJSON?["max_position_embeddings"]),
            validCtx(paramsJSON?["max_seq_len"]),
            coreAIMaxCtx,
            ggufHeader?.contextLength,
        ]
        let ctxValue = ctxCandidates.compactMap { $0 }.first ?? (isSpeechBundle ? 448 : 8192)

        let templateInfo = ModelTemplateInfo.inspect(
            modelDirectory: candidateDir,
            modelID: modelID
        )
        let templateField: ProvenanceField<String>
        if provider == .gguf {
            let ownTemplate = resolveGGUFTemplate(in: candidateDir, sidecar: sidecar)
            if ownTemplate.source.value == "gguf_embedded" && isVariant {
                templateField = resolveGGUFTemplate(in: repoRootDir, sidecar: sidecar).source
            } else {
                templateField = ownTemplate.source
            }
        } else if isSpeechBundle {
            templateField = ProvenanceField(
                value: "speech_recognizer",
                provenance: .notApplicable,
                effect: .reload
            )
        } else if templateInfo.templateSource == "none" || templateInfo.templateSource == "default_chatml" || templateInfo.templateSource.isEmpty {
            templateField = ProvenanceField(
                value: "none",
                provenance: .unknown,
                effect: .reload
            )
        } else {
            let resolvedSource = templateInfo.templateSource
            templateField = ProvenanceField(
                value: resolvedSource,
                provenance: resolvedSource == "chat_template.heylook.jinja" ? .configured : .derived,
                effect: .reload
            )
        }
        let derivedSupportsThinking: Bool
        if isEmbedding || isSpeechBundle {
            derivedSupportsThinking = false
        } else if templateField.value != "none" {
            derivedSupportsThinking = templateInfo.thinkingControls.supportsThinking
        } else {
            derivedSupportsThinking = false
        }

        var tags = sidecar?.tags ?? []
        if isEmbedding && !tags.contains("embedding") {
            tags.append("embedding")
        }
        if isSpeechBundle {
            if !tags.contains("asr") { tags.append("asr") }
            if !tags.contains("speech") { tags.append("speech") }
        }
        let drafter = discoverDrafter(in: candidateDir, provider: provider, sidecar: sidecar)
        if drafter.draftModelPath != nil || drafter.specType != nil || ggufHeader?.hasBuiltInMTP == true {
            if !tags.contains("mtp") {
                tags.append("mtp")
            }
        }
        if hasVision && !tags.contains("vision") {
            tags.append("vision")
        }
        if hasAudio && !isEmbedding && !tags.contains("audio") {
            tags.append("audio")
        }

        let drafterVal: String? = drafter.draftModelPath
            ?? drafter.specType
            ?? (ggufHeader?.hasBuiltInMTP == true ? "draft-mtp" : nil)
        let drafterProv: ProvenanceSource
        if sidecar?.draftModel != nil {
            drafterProv = .configured
        } else if drafterVal != nil {
            drafterProv = .derived
        } else {
            drafterProv = .notApplicable
        }
        let estimatedMB = estimateModelMemoryMB(
            in: candidateDir,
            primaryGGUFURL: primaryGGUFURL,
            drafterPath: drafter.draftModelPath,
            mmprojPath: mmprojPath
        )
        let quantValue = inferQuantization(from: modelID, configJSON: configJSON)
        let archField = ProvenanceField(value: archString, provenance: .derived, effect: .reload)
        let quantField = ProvenanceField(value: quantValue, provenance: .derived, effect: .reload)
        let placementField = ProvenanceField(
            value: placementValue,
            provenance: placementProv,
            effect: .reload,
            computePlacement: placementValue
        )
        let ctxField = ProvenanceField(
            value: ctxValue,
            provenance: sidecar?.ctxSize != nil ? .configured : .derived,
            effect: .reload
        )
        let faField = ProvenanceField(
            value: sidecar?.flashAttn ?? true,
            provenance: sidecar?.flashAttn != nil ? .configured : .derived,
            effect: .reload
        )
        let visionField = ProvenanceField(
            value: hasVision,
            provenance: sidecar?.supportsVision != nil ? .configured : .derived,
            effect: .reload
        )
        let audioField = ProvenanceField(value: hasAudio, provenance: .derived, effect: .reload)
        let embField = ProvenanceField(value: isEmbedding, provenance: .derived, effect: .reload)
        let thinkField = ProvenanceField(
            value: isEmbedding ? false : (sidecar?.supportsThinking ?? derivedSupportsThinking),
            provenance: isEmbedding ? .notApplicable : (sidecar?.supportsThinking != nil ? .configured : .derived),
            effect: .perRequest
        )
        let budgetField = ProvenanceField(
            value: isEmbedding ? nil : sidecar?.sampling.thinkingBudget,
            provenance: (!isEmbedding && sidecar?.sampling.thinkingBudget != nil) ? .configured : .notApplicable,
            effect: .perRequest
        )
        let reasoningField = ProvenanceField(
            value: isEmbedding ? "none" : templateInfo.reasoningFormat.wireIdentifier,
            provenance: isEmbedding ? .notApplicable : .derived,
            effect: .reload
        )
        let specDrafterField = ProvenanceField(
            value: drafterVal,
            provenance: drafterProv,
            effect: .reload
        )

        return EngineDescription(
            modelID: modelID,
            provider: provider,
            modelPath: dirPath,
            architecture: archField,
            quantization: quantField,
            computePlacement: placementField,
            isPinned: sidecar?.pinned ?? false,
            isLoaded: false,
            contextSize: ctxField,
            flashAttention: faField,
            supportsVision: visionField,
            supportsAudio: audioField,
            supportsEmbeddings: embField,
            supportsThinking: thinkField,
            thinkingBudget: budgetField,
            reasoningFormat: reasoningField,
            thinkingControls: isEmbedding ? nil : templateInfo.thinkingControls,
            templateSource: templateField,
            speculativeDrafter: specDrafterField,
            estimatedMemoryMB: estimatedMB,
            tags: tags
        )
    }

}
