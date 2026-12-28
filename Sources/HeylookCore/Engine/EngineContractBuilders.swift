import CryptoKit
import Foundation

extension HeylookConfig {
    // MARK: - Canonical Wire & EngineContract Builders (contract.py + capabilities.py + admin_api.py)

    /// Derives `EngineContract` from a registered `EngineDescription` plus optional sidecar & live loaded snapshot.
    /// Guarantees zero host paths are leaked (`EngineSanitization.publicValue`).
    public static func buildEngineContract(
        for description: EngineDescription,
        sidecar: ModelSidecarConfig? = nil,
        loadedSnapshot: [String: JSONValue]? = nil,
        loadedTemplateText: String? = nil,
        runningContextLength: Int? = nil,
        runtimeCaps: [String: Bool]? = nil,
        speculativeInForce: Bool? = nil
    ) -> EngineContract {
        let dirURL = resolveModelDirectoryURL(from: description.modelPath)
        let activeSidecar = sidecar ?? loadSidecar(in: dirURL)
        let tplState = inspectChatTemplate(
            in: dirURL,
            fallbackSource: "none",
            loadedTemplateText: loadedTemplateText
        )

        let runtimeName: String
        let runtimeDesc: String
        let engineDefaultName: String
        switch description.provider {
        case .mlx:
            runtimeName = "mlx-swift"
            runtimeDesc = "every MLX model runs on the MLX Swift engine"
            engineDefaultName = "mlx-swift-lm"
        case .gguf:
            runtimeName = "llama.cpp"
            runtimeDesc = "every GGUF model runs on a llama-server subprocess"
            engineDefaultName = "llama.cpp"
        case .coreai:
            runtimeName = "coreai"
            runtimeDesc = "runs on Apple Neural Engine / CoreML runtime"
            engineDefaultName = "coreai"
        case .remote:
            runtimeName = "remote-heylook"
            runtimeDesc = "proxied to a peer Heylook instance over LAN HTTP"
            engineDefaultName = "remote"
        }

        let isEmbedding = description.supportsEmbeddings.value

        let lengthFact = Fact<Int>(
            value: description.contextSize.value,
            provenance: description.contextSize.provenance,
            source: description.contextSize.provenance == .configured
                ? "ctx_size configured for this model"
                : (isEmbedding ? "embedding context limit" : "model checkpoint metadata")
        )
        let runningFact: Fact<Int> = if description.provider == .mlx || description.provider == .coreai {
            Fact<Int>(
                provenance: .notApplicable,
                source: isEmbedding
                    ? "embedding operation"
                    : "\(runtimeName) grows KV allocations dynamically rather than fixing a context slot"
            )
        } else if let runningContextLength, description.isLoaded {
            Fact<Int>(value: runningContextLength, provenance: .observed, source: "llama-server /props at ready")
        } else {
            Fact<Int>(provenance: .unknown, source: "not loaded")
        }

        if isEmbedding {
            let embNA = Fact<String>(provenance: .notApplicable, source: "embedding operation")
            let embNABool = Fact<Bool>(provenance: .notApplicable, source: "embedding operation")
            let embNACaps = Fact<[String: Bool]>(provenance: .notApplicable, source: "embedding operation")
            let embNAFields = Fact<[String]>(provenance: .notApplicable, source: "embedding operation")

            var mods = ["text"]
            if description.supportsVision.value { mods.append(contentsOf: ["image", "video"]) }
            if description.supportsAudio.value { mods.append("audio") }
            let prompts = (loadJSONDictionary(at: dirURL.appendingPathComponent("config_sentence_transformers.json"))?["prompts"] as? [String: String]) ?? [:]
            let embeddingFacts = EngineEmbeddingFacts(
                modalities: mods,
                dimensions: [128, 256, 512, 768],
                nativeDimensions: 768,
                maxInputTokens: description.contextSize.value,
                prompts: prompts,
                normalization: "l2",
                videoAudio: "separate_audio_block",
                limits: EngineEmbeddingLimits(),
                computePlacement: description.computePlacement.value.rawValue
            )

            return EngineContract(
                runtime: Fact<String>(value: runtimeName, provenance: .derived, source: runtimeDesc),
                context: EngineContextFacts(length: lengthFact, running: runningFact),
                template: EngineTemplateFacts(
                    origin: embNA,
                    path: embNA,
                    sha256: embNA,
                    runningSha256: embNA,
                    prefixStable: embNABool,
                    caps: embNACaps
                ),
                settings: [:],
                cache: [:],
                thinking: nil,
                speculative: EngineSpeculativeFacts(
                    drafter: embNA,
                    type: embNA,
                    inForce: embNABool
                ),
                decoding: EngineDecodingFacts(
                    mode: embNA,
                    requestFields: embNAFields
                ),
                embedding: embeddingFacts
            )
        }

        let tplOrigin = Fact<String>(
            value: tplState.template.isEmpty ? nil : tplState.origin,
            provenance: tplState.template.isEmpty ? .unknown : .derived,
            source: "chat template ladder"
        )
        let tplPathStr: String? = tplState.source == "gguf_embedded" || tplState.template.isEmpty
            ? nil
            : EngineSanitization.publicPathString(tplState.source)
        let tplPathFact = Fact<String>(
            value: tplPathStr,
            provenance: tplPathStr != nil ? .derived : .unknown,
            source: tplPathStr != nil ? "template file in force" : "embedded or absent"
        )
        let tplShaFact = Fact<String>(
            value: tplState.template.isEmpty ? nil : sha256Hex(tplState.template),
            provenance: tplState.template.isEmpty ? .unknown : .derived,
            source: tplPathStr ?? "chat template ladder"
        )
        let runningShaFact: Fact<String> = if let loadedTemplateText {
            Fact<String>(value: sha256Hex(loadedTemplateText), provenance: .observed, source: "template active in loaded provider")
        } else {
            Fact<String>(provenance: .unknown, source: "not loaded")
        }
        let prefixFact = Fact<Bool>(
            value: tplState.template.isEmpty ? nil : tplState.prefixStable,
            provenance: tplState.template.isEmpty ? .unknown : .derived,
            source: tplState.prefixNote ?? "evaluated in HeylookJinjaRenderer"
        )
        let capsFact: Fact<[String: Bool]> = if let runtimeCaps {
            Fact<[String: Bool]>(value: runtimeCaps, provenance: .observed, source: "running engine capability report")
        } else if description.provider == .gguf {
            Fact<[String: Bool]>(provenance: .unknown, source: "not loaded")
        } else {
            Fact<[String: Bool]>(provenance: .notApplicable, source: "\(runtimeName) evaluates templates natively")
        }

        let templateFacts = EngineTemplateFacts(
            origin: tplOrigin,
            path: tplPathFact,
            sha256: tplShaFact,
            runningSha256: runningShaFact,
            prefixStable: prefixFact,
            caps: capsFact
        )

        let resolvedVendorSamplers = description.provider == .gguf
            ? firstGGUFFile(in: dirURL).flatMap { GGUFHeaderReader.readFileHeader(at: $0)?.vendorSampling }
            : loadVendorSampling(in: dirURL)
        let samplerSummary: SamplerCascade.ModelSamplerSummary? = SamplerCascade.resolveModelDefaults(
            vendor: resolvedVendorSamplers,
            modelSidecar: activeSidecar?.sampling,
            thinkingCapable: description.supportsThinking.value
        )
        let unstoredSamplerSummary: SamplerCascade.ModelSamplerSummary? = activeSidecar != nil
            ? SamplerCascade.resolveModelDefaults(
                vendor: resolvedVendorSamplers,
                modelSidecar: nil,
                thinkingCapable: description.supportsThinking.value
            )
            : nil

        let explicitDict = activeSidecar?.toExplicitJSONDictionary() ?? [:]
        var effectiveCfg = explicitDict
        effectiveCfg["model_path"] = .string(description.modelPath)
        effectiveCfg["ctx_size"] = .int(description.contextSize.value)

        let settings = ProviderConfigSchema.buildEngineSettings(
            provider: description.provider,
            effectiveConfig: effectiveCfg,
            explicitKeys: activeSidecar?.explicitKeys ?? [],
            writtenStoreName: activeSidecar != nil ? "model.heylook.toml" : nil,
            engineDefaultName: engineDefaultName,
            samplerSummary: samplerSummary,
            unstoredSamplerSummary: unstoredSamplerSummary
        )

        let discoveredDrafter = discoverDrafter(
            in: dirURL,
            provider: description.provider,
            sidecar: activeSidecar
        )
        let drafterStr = description.speculativeDrafter.value.map(EngineSanitization.publicPathString)
        let resolvedSpecType = activeSidecar?.specType ?? discoveredDrafter.specType
        let drafterFact = Fact<String>(
            value: drafterStr,
            provenance: drafterStr != nil ? description.speculativeDrafter.provenance : .derived,
            source: drafterStr != nil ? "discovered or configured speculative drafter" : "no speculative drafter attached"
        )
        let specTypeFact = Fact<String>(
            value: resolvedSpecType,
            provenance: activeSidecar?.specType != nil
                ? .configured
                : (resolvedSpecType != nil ? .derived : (drafterStr != nil ? .unknown : .notApplicable)),
            source: activeSidecar?.specType != nil
                ? "configured spec_type"
                : (resolvedSpecType != nil ? "derived drafter mode" : (drafterStr != nil ? "unspecified drafter mode" : "no drafter"))
        )
        let inForceFact: Fact<Bool> = if let speculativeInForce {
            Fact<Bool>(value: speculativeInForce, provenance: .observed, source: "running provider speculative status")
        } else {
            Fact<Bool>(provenance: .unknown, source: "not loaded")
        }

        let speculativeFacts = EngineSpeculativeFacts(
            drafter: drafterFact,
            type: specTypeFact,
            inForce: inForceFact
        )

        let decodingFacts = EngineDecodingFacts(
            mode: Fact<String>(
                value: "autoregressive",
                provenance: .derived,
                source: "derived from checkpoint configuration"
            ),
            requestFields: Fact<[String]>(
                value: ProviderConfigSchema.wireSamplerFieldNames,
                provenance: .derived,
                source: "SamplerCascade.SamplerFieldKey"
            )
        )

        let cacheFacts: [String: Fact<JSONValue>] = [
            "reuse": Fact(
                value: .string(description.provider == .gguf ? "host RAM prompt cache" : "in-memory prefix cache"),
                provenance: .derived,
                source: "derived from \(runtimeName) KV cache architecture"
            ),
            "disk": Fact(
                value: .bool(false),
                provenance: .derived,
                source: "prompt-derived state is kept strictly in memory"
            ),
        ]

        let thinkingFacts: EngineThinkingFacts? = description.isSpeechRecognizer
            ? nil
            : description.thinkingControls?.toEngineThinkingFacts(
                templateName: tplState.template.isEmpty ? nil : EngineSanitization.publicPathString(tplState.source)
            )

        return EngineContract(
            runtime: Fact<String>(value: runtimeName, provenance: .derived, source: runtimeDesc),
            context: EngineContextFacts(length: lengthFact, running: runningFact),
            template: templateFacts,
            settings: settings,
            cache: cacheFacts,
            thinking: thinkingFacts,
            speculative: speculativeFacts,
            decoding: decodingFacts,
            embedding: nil
        )
    }

    /// Derives `PublicModelWireRow` for `GET /v1/models` with zero host path leakage (`NEVER modelPath`).
    public static func buildPublicWireRow(
        for description: EngineDescription,
        sidecar: ModelSidecarConfig? = nil
    ) -> PublicModelWireRow {
        let dirURL = resolveModelDirectoryURL(from: description.modelPath)
        let activeSidecar = sidecar ?? loadSidecar(in: dirURL)
        let isEmbedding = description.supportsEmbeddings.value

        let thinkingDefault: Bool
        let samplerDefaults: [String: JSONValue]
        let samplerSources: [String: String]
        if isEmbedding {
            thinkingDefault = false
            samplerDefaults = [:]
            samplerSources = [:]
        } else {
            let vendorSamplers = description.provider == .gguf
                ? firstGGUFFile(in: dirURL).flatMap { GGUFHeaderReader.readFileHeader(at: $0)?.vendorSampling }
                : loadVendorSampling(in: dirURL)
            let samplerSummary = SamplerCascade.resolveModelDefaults(
                vendor: vendorSamplers,
                modelSidecar: activeSidecar?.sampling,
                thinkingCapable: description.supportsThinking.value
            )
            thinkingDefault = samplerSummary.thinkingDefault
            samplerDefaults = samplerSummary.samplerDefaults
            samplerSources = samplerSummary.samplerSources
        }

        var modalities = ["text"]
        if description.supportsVision.value { modalities.append("vision") }
        if description.supportsAudio.value { modalities.append("audio") }

        var capabilities: [String] = []
        if isEmbedding {
            capabilities.append("embedding")
        } else if description.isSpeechRecognizer {
            capabilities.append("transcription")
        } else {
            capabilities.append("chat")
        }
        if description.supportsVision.value { capabilities.append("vision") }
        if description.supportsAudio.value { capabilities.append("audio") }
        if !isEmbedding && description.supportsThinking.value {
            capabilities.append("thinking")
            if let depthVar = description.thinkingControls?.depthVariable, !depthVar.isEmpty {
                capabilities.append("reasoning_effort")
            }
            if description.thinkingControls?.budgetEnforced == true {
                capabilities.append("thinking_budget")
            }
        }

        return PublicModelWireRow(
            id: description.modelID,
            provider: description.provider,
            modalities: modalities,
            capabilities: capabilities,
            thinkingDefault: thinkingDefault,
            samplerDefaults: samplerDefaults,
            samplerSources: samplerSources,
            engine: buildEngineContract(for: description, sidecar: activeSidecar)
        )
    }

    /// Derives `AdminModelWireRow` for `GET /v1/admin/models` with `config` restricted strictly to explicitly stored keys.
    public static func buildAdminWireRow(
        for description: EngineDescription,
        sidecar: ModelSidecarConfig? = nil,
        isFromConfig: Bool = false,
        loadedSnapshot: [String: JSONValue]? = nil,
        loadedTemplateText: String? = nil
    ) -> AdminModelWireRow {
        let dirURL = resolveModelDirectoryURL(from: description.modelPath)
        let activeSidecar = sidecar ?? loadSidecar(in: dirURL)
        let publicRow = buildPublicWireRow(for: description, sidecar: activeSidecar)
        let explicitConfig = activeSidecar?.toExplicitJSONDictionary() ?? [:]
        let tplState = inspectChatTemplate(in: dirURL, loadedTemplateText: loadedTemplateText)
        let staleFields = description.isLoaded
            ? ProviderConfigSchema.staleReloadFields(
                provider: description.provider,
                loadedSnapshot: loadedSnapshot,
                currentConfig: explicitConfig,
                chatTemplateStale: tplState.observedStale
            )
            : []

        return AdminModelWireRow(
            id: description.modelID,
            provider: description.provider,
            description: nil,
            tags: description.tags,
            capabilities: publicRow.capabilities,
            config: explicitConfig,
            loaded: description.isLoaded,
            source: (isFromConfig || activeSidecar != nil) ? .config : .discovered,
            staleReloadFields: staleFields,
            engine: buildEngineContract(
                for: description,
                sidecar: activeSidecar,
                loadedSnapshot: loadedSnapshot,
                loadedTemplateText: loadedTemplateText
            ),
            thinkingDefault: publicRow.thinkingDefault,
            samplerDefaults: publicRow.samplerDefaults,
            samplerSources: publicRow.samplerSources
        )
    }

    /// Computes total weight file footprint in MB from `.safetensors`, `.gguf`, `.aimodel`, `.mlmodelc`, and `.bin` files on disk.
    public static func estimateModelMemoryMB(
        in candidateDir: URL,
        primaryGGUFURL: URL? = nil,
        drafterPath: String? = nil,
        mmprojPath: String? = nil
    ) -> Int {
        let fm = FileManager.default
        let weightExtensions: Set<String> = ["safetensors", "gguf", "bin", "mlx"]
        var totalBytes: Int64 = 0
        var visited = Set<String>()

        func addFileSize(_ url: URL) {
            let std = url.standardizedFileURL.path
            guard !visited.contains(std) else { return }
            visited.insert(std)
            if let attrs = try? fm.attributesOfItem(atPath: std),
               let sz = (attrs[.size] as? NSNumber)?.int64Value,
               sz > 0 {
                totalBytes += sz
            }
        }

        if let primaryGGUFURL {
            let stem = ggufModelStem(from: primaryGGUFURL.lastPathComponent).lowercased()
            let folder = primaryGGUFURL.deletingLastPathComponent()
            if let items = try? fm.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.fileSizeKey]) {
                for item in items where item.pathExtension.lowercased() == "gguf" {
                    let itemStem = ggufModelStem(from: item.lastPathComponent).lowercased()
                    if itemStem == stem || item.standardizedFileURL.path == primaryGGUFURL.standardizedFileURL.path {
                        addFileSize(item)
                    }
                }
            } else {
                addFileSize(primaryGGUFURL)
            }
        } else if let enumerator = fm.enumerator(
            at: candidateDir,
            includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey],
            options: [.skipsHiddenFiles]
        ) {
            for case let fileURL as URL in enumerator {
                let ext = fileURL.pathExtension.lowercased()
                let pathLower = fileURL.path.lowercased()
                if weightExtensions.contains(ext)
                    || pathLower.contains(".aimodel/")
                    || pathLower.contains(".mlmodelc/") {
                    addFileSize(fileURL)
                }
            }
        }

        if let mmprojPath, !mmprojPath.isEmpty {
            addFileSize(URL(fileURLWithPath: mmprojPath))
        }
        if let drafterPath, !drafterPath.isEmpty, drafterPath != candidateDir.standardizedFileURL.path {
            let dURL = URL(fileURLWithPath: drafterPath)
            var isDir: ObjCBool = false
            if fm.fileExists(atPath: dURL.path, isDirectory: &isDir) {
                if isDir.boolValue {
                    if let items = try? fm.contentsOfDirectory(at: dURL, includingPropertiesForKeys: nil) {
                        for item in items where weightExtensions.contains(item.pathExtension.lowercased()) {
                            addFileSize(item)
                        }
                    }
                } else {
                    addFileSize(dURL)
                }
            }
        }

        guard totalBytes > 0 else { return 0 }
        return max(1, Int(totalBytes / 1_048_576))
    }

    static func loadJSONDictionary(at url: URL) -> [String: Any]? {
        guard let data = try? Data(contentsOf: url),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        return obj
    }

    static func firstGGUFFile(in candidateDir: URL) -> URL? {
        if candidateDir.pathExtension.lowercased() == "gguf" {
            return candidateDir
        }
        guard let items = try? FileManager.default.contentsOfDirectory(at: candidateDir, includingPropertiesForKeys: nil) else {
            return nil
        }
        return items
            .sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            .first(where: { url in
                let lower = url.lastPathComponent.lowercased()
                return url.pathExtension.lowercased() == "gguf"
                    && !lower.contains("mmproj")
                    && !lower.hasPrefix("draft")
                    && !lower.contains("-draft")
                    && !lower.hasPrefix("mtp-")
                    && !lower.contains("-mtp")
                    && !lower.hasPrefix("eagle")
                    && !lower.contains("-dspark-")
            })
    }

    static func inferQuantization(from modelID: String, configJSON: [String: Any]?) -> String {
        if let qCfg = configJSON?["quantization"] as? [String: Any],
           let bits = qCfg["bits"] as? Int {
            return "\(bits)-bit"
        }
        let lower = modelID.lowercased()
        if lower.contains("bf16") { return "bf16" }
        if lower.contains("fp16") { return "fp16" }
        if lower.contains("8bit") || lower.contains("q8") { return "8-bit" }
        if lower.contains("4bit") || lower.contains("q4") { return "4-bit" }
        return "native"
    }
}
