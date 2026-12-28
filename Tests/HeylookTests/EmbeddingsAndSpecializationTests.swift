import CoreGraphics
import Darwin
import Foundation
import Testing
@testable import HeylookCore
@testable import HeylookEmbeddings
@testable import HeylookEngines
@testable import HeylookServer
#if canImport(MLXLMCommon)
import class MLXLMCommon.KVCacheSimple
import class MLXLMCommon.MambaCache
#endif

@Suite("Multimodal Embeddings, Tokenizer, Model Specialization, GGUF Spawn & RAM Fit Suite")
struct EmbeddingsAndSpecializationTests {

    @Test("POST /v1/embeddings enforces model routing (422/404/400/409), prompt_name validation, GGUF windows refusal, and single/multi windows.seconds planning")
    func testEmbeddingsRoutesValidationWindowsAndCancellation() async throws {
        let embEngine = TestDeterministicEmbeddingEngine(
            modelID: "custom-emb-mlx",
            knownPrompts: ["Retrieval-query", "Retrieval-document", "STS"],
            maxWindowSeconds: 32.0,
            simulatedVideoDurationSeconds: 10.5
        )
        let harness = try TestRouterHarness(embeddingEngine: embEngine)

        // Register a non-embedding chat model + a GGUF embedding model backed by a real minimal GGUF header (for GGUF `windows` 400 test)
        _ = await harness.registerStub(id: "chat-only-mlx", provider: .mlx, supportsEmbeddings: false)
        let ggufEmbDir = harness.sandbox.modelsDir.appendingPathComponent("embed-gguf", isDirectory: true)
        try FileManager.default.createDirectory(at: ggufEmbDir, withIntermediateDirectories: true)
        try GGUFHeaderReader.buildMinimalGGUF(
            version: 3,
            tensorCount: 4,
            stringMetadata: ["general.architecture": "gemma-embedding"],
            uint32Metadata: ["gemma-embedding.embedding_length": 768, "gemma-embedding.context_length": 8192]
        ).write(to: ggufEmbDir.appendingPathComponent("embed.gguf"))
        _ = await harness.registerStub(
            id: "embed-gguf",
            provider: .gguf,
            modelPath: ggufEmbDir.path,
            supportsVision: true,
            supportsEmbeddings: true,
            isLoaded: false
        )

        // 1. Missing or empty `model` -> 422; unknown `model` -> 404; chat model -> 400
        let missingModel = try await harness.sendJSON("POST", "/v1/embeddings", object: ["input": "hello"])
        #expect(missingModel.status == 422)

        let emptyModel = try await harness.sendJSON("POST", "/v1/embeddings", object: ["model": "   ", "input": "hello"])
        #expect(emptyModel.status == 422)

        let unknownModel = try await harness.sendJSON("POST", "/v1/embeddings", object: ["model": "does-not-exist", "input": "hello"])
        #expect(unknownModel.status == 404)

        let chatModel = try await harness.sendJSON("POST", "/v1/embeddings", object: ["model": "chat-only-mlx", "input": "hello"])
        #expect(chatModel.status == 400)

        // 2. Unknown `prompt_name` -> 400
        let badPrompt = try await harness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: [
                "model": "custom-emb-mlx",
                "input": [["content": [["type": "text", "text": "hello"]], "prompt_name": "InvalidTaskName"]],
            ]
        )
        #expect(badPrompt.status == 400)

        // 3. GGUF embedding model rejects video `windows` cleanly with 400
        let dummyVideoB64 = Data("FAKE_MP4_BYTES_FOR_VALIDATION".utf8).base64EncodedString()
        let ggufWindows = try await harness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: [
                "model": "embed-gguf",
                "input": [[
                    "content": [[
                        "type": "video",
                        "source": ["type": "base64", "media_type": "video/mp4", "data": dummyVideoB64],
                        "windows": ["seconds": 8.0, "sampling": "fps"],
                    ]],
                ]],
            ]
        )
        #expect(ggufWindows.status == 400)

        // 4. Short <= 16s clip (`10.5s`) returns a single window (1 window!) rather than dropping sub-16s clips
        let shortClipResp = try await harness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: [
                "model": "custom-emb-mlx",
                "dimensions": 256,
                "input": [[
                    "prompt_name": "Retrieval-document",
                    "content": [[
                        "type": "video",
                        "source": ["type": "base64", "media_type": "video/mp4", "data": dummyVideoB64],
                        "windows": ["seconds": 16.0, "sampling": "fps"],
                    ]],
                ]],
            ]
        )
        #expect(shortClipResp.status == 200)
        let shortJSON = try TestFixtures.decodeJSONObject(shortClipResp.body)
        #expect(shortJSON["dimensions"] as? Int == 256)
        let row0 = try #require((shortJSON["data"] as? [[String: Any]])?.first)
        let windows0 = try #require(row0["windows"] as? [[String: Any]])
        #expect(windows0.count == 1)
        #expect(windows0[0]["start"] as? Double == 0.0)
        #expect(windows0[0]["end"] as? Double == 10.5)

        // 5. WindowPlanner consecutive multi-window ranges (`45s` @ `16s` -> 3 non-overlapping windows)
        //    plus <= 16s short clip single-window (`12s` @ `32s` -> 1 window)
        let shortTimes = WindowPlanner.uniformSampleTimes(duration: 12.0, fps: 1.0, maxFrames: 32)
        let singlePlanned = WindowPlanner.planWindows(times: shortTimes, duration: 12.0, windowSeconds: 32.0)
        #expect(singlePlanned.count == 1)
        #expect(singlePlanned[0].start == 0.0)
        #expect(singlePlanned[0].end == 12.0)

        let longRanges = WindowPlanner.consecutiveRanges(duration: 45.0, windowSeconds: 16.0)
        #expect(longRanges.count == 3)
        #expect(longRanges[0].start == 0.0 && longRanges[0].end == 16.0)
        #expect(longRanges[1].start == 16.0 && longRanges[1].end == 32.0)
        #expect(longRanges[2].start == 32.0 && longRanges[2].end == 45.0)

        // 5b. Overlapping `stride` (`64s` @ `32s` window / `16s` stride -> 3 full windows, zero redundant tail)
        //     plus `/v1/embeddings` wire `windows.stride` routing and 422/400 bounds
        let overlapRanges = WindowPlanner.consecutiveRanges(
            duration: 64.0,
            windowSeconds: 32.0,
            strideSeconds: 16.0
        )
        #expect(overlapRanges.count == 3)
        #expect(overlapRanges[0].start == 0.0 && overlapRanges[0].end == 32.0)
        #expect(overlapRanges[1].start == 16.0 && overlapRanges[1].end == 48.0)
        #expect(overlapRanges[2].start == 32.0 && overlapRanges[2].end == 64.0)

        let strideResp = try await harness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: [
                "model": "custom-emb-mlx",
                "dimensions": 128,
                "input": [[
                    "content": [[
                        "type": "video",
                        "source": ["type": "base64", "media_type": "video/mp4", "data": dummyVideoB64],
                        "windows": ["seconds": 6.0, "stride": 3.0, "sampling": "fps"],
                    ]],
                ]],
            ]
        )
        #expect(strideResp.status == 200)
        let strideJSON = try TestFixtures.decodeJSONObject(strideResp.body)
        let strideRow = try #require((strideJSON["data"] as? [[String: Any]])?.first)
        let strideWins = try #require(strideRow["windows"] as? [[String: Any]])
        // 10.5s clip with 6.0s window and 3.0s stride -> [0.0, 6.0], [3.0, 9.0], [6.0, 10.5]
        #expect(strideWins.count == 3)
        #expect(strideWins[0]["start"] as? Double == 0.0 && strideWins[0]["end"] as? Double == 6.0)
        #expect(strideWins[1]["start"] as? Double == 3.0 && strideWins[1]["end"] as? Double == 9.0)
        #expect(strideWins[2]["start"] as? Double == 6.0 && strideWins[2]["end"] as? Double == 10.5)

        for badWin: [String: Any] in [["seconds": 6.0, "stride": -2.0], ["seconds": 6.0, "stride": true]] {
            let badResp = try await harness.sendJSON(
                "POST",
                "/v1/embeddings",
                object: [
                    "model": "custom-emb-mlx",
                    "input": [[
                        "content": [[
                            "type": "video",
                            "source": ["type": "base64", "media_type": "video/mp4", "data": dummyVideoB64],
                            "windows": badWin,
                        ]],
                    ]],
                ]
            )
            #expect(badResp.status == 422)
        }

        let tooManyWinsResp = try await harness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: [
                "model": "custom-emb-mlx",
                "input": [[
                    "content": [[
                        "type": "video",
                        "source": ["type": "base64", "media_type": "video/mp4", "data": dummyVideoB64],
                        "windows": ["seconds": 2.0, "stride": 0.01],
                    ]],
                ]],
            ]
        )
        #expect(tooManyWinsResp.status == 400)

        // 6. Active /v1/embeddings request cancelled via DELETE /v1/requests/{id} returns 409 cancelled
        let slowEmb = TestDeterministicEmbeddingEngine(
            modelID: "slow-emb-mlx",
            perItemDelayNanoseconds: 400_000_000
        )
        let cancelHarness = try TestRouterHarness(embeddingEngine: slowEmb)
        let reqID = "req_emb_cancel_probe"
        let embTask = Task {
            try await cancelHarness.sendJSON(
                "POST",
                "/v1/embeddings",
                headers: ["X-Request-ID": reqID],
                object: ["model": "slow-emb-mlx", "input": "cancel me"]
            )
        }
        var registered = false
        for _ in 0..<40 {
            if !cancelHarness.registry.activeRequests().isEmpty {
                registered = true
                break
            }
            try await Task.sleep(nanoseconds: 10_000_000)
        }
        #expect(registered)
        let delResp = await cancelHarness.send("DELETE", "/v1/requests/\(reqID)")
        #expect(delResp.status == 200)
        let embResultResp = try await embTask.value
        #expect(embResultResp.status == 409)
    }

    @Test("Matryoshka VectorStore model_id invalidation and IndexCoordinator corpus lifecycle")
    func testTokenizerMatryoshkaVectorStoreAndIndexCoordinator() async throws {
        let sandbox = try TestTempSandbox(prefix: "heylook_vec")
        defer { sandbox.cleanup() }

        // Matryoshka L2 projections (`768/512/256/128`) & VectorStore `model_id` invalidation
        let store = try VectorStore(databaseURL: sandbox.vectorDBURL)
        let engineA = TestDeterministicEmbeddingEngine(modelID: "emb-model-a")
        let vec = engineA.embed(text: "Apple Neural Engine Matryoshka slices")
        for dim in [768, 512, 256, 128] {
            let proj = Matryoshka.project(vec, dimensions: dim)
            #expect(proj.count == dim)
            let norm = sqrt(proj.reduce(0) { $0 + $1 * $1 })
            #expect(abs(norm - 1.0) < 1e-4)
        }

        let corpusDir = sandbox.rootURL.appendingPathComponent("corpus", isDirectory: true)
        try FileManager.default.createDirectory(at: corpusDir, withIntermediateDirectories: true)
        let docURL = corpusDir.appendingPathComponent("note.md")
        try "Apple Neural Engine co-residency keeps vision towers hot.".write(to: docURL, atomically: true, encoding: .utf8)
        let coordinator = IndexCoordinator(engine: engineA, store: store)
        let res1 = try await coordinator.indexURLs([corpusDir])
        #expect(res1.indexed == 1)

        // Second pass skips unchanged file under the same modelID
        let res2 = try await coordinator.indexURLs([corpusDir])
        #expect(res2.indexed == 0)

        // Model ID change invalidates stored vectors cleanly via `isUpToDate(..., modelID:)`
        let fp = ContentFingerprint(byteCount: 54, modifiedUnixMs: 1_700_000_000_000)
        let art = Artifact(id: "art-model-check", collectionID: "default", kind: .text, url: docURL, title: "note", fingerprint: fp)
        try store.upsert(artifact: art, chunks: [EmbeddedChunk(id: "art-model-check#0", artifactID: art.id, span: .pages(startPage: 1, endPage: 1), vector: vec)], modelID: "emb-model-a")
        #expect(try store.isUpToDate(artifactID: art.id, fingerprint: fp, modelID: "emb-model-a") == true)
        #expect(try store.isUpToDate(artifactID: art.id, fingerprint: fp, modelID: "emb-model-b") == false)

        // Search works at 256d and deleted file is pruned on next index pass
        let hits = try await coordinator.search(queryText: "Neural Engine co-residency", dimensions: 256, taskOverride: .query, limit: 5)
        #expect(!hits.isEmpty)

        try FileManager.default.removeItem(at: docURL)
        _ = try await coordinator.indexURLs([corpusDir])
        let statsAfterDelete = try store.stats()
        #expect(statsAfterDelete.countsByKind[.text] == nil)
    }

    @Test("Gemma4Specialization validates gemma4_assistant hidden_size, 48px vision geometry, Leviathan acceptance-residual exactness, and GGUF flags/clamping")
    func testGemma4SpecializationGeometryLeviathanAndGGUFSpawn() throws {
        let gemmaSpec = Gemma4Specialization()
        func makeSig(
            modelType: String?,
            hiddenSize: Int?,
            patchSize: Int? = nil,
            poolingKernelSize: Int? = nil,
            maxSoftTokens: Int? = nil,
            draftModelType: String? = nil,
            draftBackboneHiddenSize: Int? = nil
        ) -> CheckpointSignature {
            CheckpointSignature(
                modelType: modelType,
                hiddenSize: hiddenSize,
                slidingWindow: nil,
                layerTypes: [],
                hasSlidingWindowAttention: false,
                hasLinearOrRecurrentState: false,
                patchSize: patchSize,
                poolingKernelSize: poolingKernelSize,
                maxSoftTokens: maxSoftTokens,
                draftModelType: draftModelType,
                draftBackboneHiddenSize: draftBackboneHiddenSize,
                draftMaxContext: nil,
                hasMMProj: false,
                hasAudioEncoder: false
            )
        }

        // 1. gemma4_assistant `draft-mtp` + backbone_hidden_size match vs mismatch
        let matchingSig = makeSig(
            modelType: "gemma4",
            hiddenSize: 2048,
            patchSize: 16,
            poolingKernelSize: 3,
            maxSoftTokens: 280,
            draftModelType: "gemma4_assistant",
            draftBackboneHiddenSize: 2048
        )
        #expect(gemmaSpec.matches(matchingSig) == true)
        #expect(gemmaSpec.validatesMTPDrafterCompatibility(matchingSig) == true)
        #expect(gemmaSpec.allowsMTPAfterMultimodalPrefill(matchingSig) == true)

        let geom = try #require(gemmaSpec.visionGeometry(for: matchingSig))
        #expect(geom.alignmentMultiplePx == 48)
        #expect(geom.visionSoftTokensPerImage == 280)

        let mismatchedHidden = makeSig(
            modelType: "gemma4",
            hiddenSize: 2048,
            draftModelType: "gemma4_assistant",
            draftBackboneHiddenSize: 4096
        )
        #expect(gemmaSpec.validatesMTPDrafterCompatibility(mismatchedHidden) == false)

        let wrongDrafterType = makeSig(
            modelType: "gemma4",
            hiddenSize: 2048,
            draftModelType: "llama_assistant",
            draftBackboneHiddenSize: 2048
        )
        #expect(gemmaSpec.validatesMTPDrafterCompatibility(wrongDrafterType) == false)

        // 2. Leviathan lossless speculative rejection sampling exact distribution invariant:
        //    For any target distribution p and draft distribution q,
        //    P_emit(k) = q(k) * min(1, p(k)/q(k)) + (1 - sum_j q(j)*min(1, p(j)/q(j))) * max(0, p(k) - q(k)) / sum_m max(0, p(m) - q(m))
        //    MUST equal p(k) identically across every vocabulary outcome!
        let p: [Double] = [0.55, 0.25, 0.15, 0.05]
        let q: [Double] = [0.30, 0.40, 0.10, 0.20]
        let acceptMass = zip(p, q).reduce(0.0) { acc, pair in
            acc + pair.1 * min(1.0, pair.0 / pair.1)
        }
        let residual = zip(p, q).map { max(0.0, $0 - $1) }
        let resSum = residual.reduce(0.0, +)
        #expect(abs((1.0 - acceptMass) - resSum) < 1e-12)
        for k in p.indices {
            let pEmit = q[k] * min(1.0, p[k] / q[k]) + (1.0 - acceptMass) * (residual[k] / resSum)
            #expect(abs(pEmit - p[k]) < 1e-12)
        }

        // 3. SWA/Gemma4 GGUF spawn omits `--cache-reuse`, sets `--ctx-checkpoints 32 --checkpoint-min-step 256 --reasoning-preserve`,
        //    and clamps `--image-max-tokens <= ubatch` for non-causal mmproj projectors.
        let sandbox = try TestTempSandbox(prefix: "heylook_g4_gguf")
        defer { sandbox.cleanup() }
        let modelDir = sandbox.modelsDir.appendingPathComponent("gemma4-gguf-vlm", isDirectory: true)
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)

        let modelGGUF = GGUFHeaderReader.buildMinimalGGUF(
            version: 3,
            tensorCount: 32,
            stringMetadata: ["general.architecture": "gemma4"],
            uint32Metadata: [
                "gemma4.context_length": 32768,
                "gemma4.attention.sliding_window": 1024,
            ]
        )
        let modelPath = modelDir.appendingPathComponent("Gemma4-VLM-Q4_K_M.gguf")
        try modelGGUF.write(to: modelPath)

        let mmprojGGUF = GGUFHeaderReader.buildMinimalGGUF(
            version: 3,
            tensorCount: 16,
            stringMetadata: ["clip.projector_type": "gemma4"]
        )
        let mmprojPath = modelDir.appendingPathComponent("mmproj-Gemma4-f16.gguf")
        try mmprojGGUF.write(to: mmprojPath)

        try "image_max_tokens = 4096\n".write(
            to: modelDir.appendingPathComponent("model.heylook.toml"),
            atomically: true,
            encoding: .utf8
        )

        let vlmDesc = EngineDescription(
            modelID: "gemma4-gguf-vlm",
            provider: .gguf,
            modelPath: modelDir.path,
            contextSize: ProvenanceField(value: 32768, provenance: .derived),
            supportsVision: ProvenanceField(value: true, provenance: .derived),
            supportsThinking: ProvenanceField(value: true, provenance: .derived)
        )
        let spawn = GGUFSpawnConfig.autoSized(for: vlmDesc, headroomGB: 64.0)
        GGUFPortPool.shared.releasePort(for: vlmDesc.modelID)

        #expect(spawn.cacheReuse == nil)
        #expect(spawn.ctxCheckpoints == 32)
        #expect(spawn.checkpointMinStep == 256)
        #expect(spawn.reasoningPreserve == true)
        #expect((spawn.imageMaxTokens ?? Int.max) <= (spawn.ubatchSize ?? 512))

        let argv = GGUFSubprocessProvider.buildLlamaServerArgs(config: spawn)
        #expect(!argv.contains("--cache-reuse"))
        #expect(argv.contains("--reasoning-preserve"))
        if let ckptIdx = argv.firstIndex(of: "--ctx-checkpoints"), ckptIdx + 1 < argv.count {
            #expect(argv[ckptIdx + 1] == "32")
        } else {
            Issue.record("Missing --ctx-checkpoints 32 in GGUF argv: \(argv)")
        }
        if let stepIdx = argv.firstIndex(of: "--checkpoint-min-step"), stepIdx + 1 < argv.count {
            #expect(argv[stepIdx + 1] == "256")
        } else {
            Issue.record("Missing --checkpoint-min-step 256 in GGUF argv: \(argv)")
        }
    }

    @Test("GGUFPortPool skips OS-bound sockets, SubprocessLifecycleRegistry rejects fast exits, and RAMFitCalculator distinguishes MLX hard fail vs GGUF warn")
    func testPortPoolFastExitAndRAMFitCalculator() async throws {
        // 1. OS socket bind probe
        let sockFD = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        #expect(sockFD >= 0)
        defer { if sockFD >= 0 { Darwin.close(sockFD) } }
        var reuse: Int32 = 1
        _ = setsockopt(sockFD, SOL_SOCKET, SO_REUSEADDR, &reuse, socklen_t(MemoryLayout<Int32>.size))
        let busyPort = 28390
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = UInt16(busyPort).bigEndian
        addr.sin_addr.s_addr = CFSwapInt32HostToBig(INADDR_LOOPBACK)
        let rc = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
                Darwin.bind(sockFD, sockPtr, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        if rc == 0 {
            _ = Darwin.listen(sockFD, 2)
            #expect(GGUFPortPool.isPortAvailable(busyPort) == false)
            let localPool = GGUFPortPool(basePort: busyPort)
            let chosen = localPool.acquirePort(for: "probe-gguf")
            #expect(chosen > busyPort)
            localPool.releaseAll()
        }

        // 2. Fast-exiting subprocess rejected cleanly
        #if os(macOS)
        let sandbox = try TestTempSandbox(prefix: "heylook_subproc")
        defer { sandbox.cleanup() }
        let fakeModel = sandbox.modelsDir.appendingPathComponent("tiny.gguf")
        try Data("GGUF".utf8).write(to: fakeModel)
        let fastExitCfg = GGUFSpawnConfig(binaryPath: "/usr/bin/false", modelPath: fakeModel.path, port: 28992)
        let ggufProvider = GGUFSubprocessProvider(
            description: EngineDescription(modelID: "fast-exit", provider: .gguf, modelPath: fakeModel.path),
            spawnConfig: fastExitCfg
        )
        do {
            _ = try await ggufProvider.launchSubprocess()
            Issue.record("Expected fast-exiting child process to throw ProviderExecutionError")
        } catch let err as ProviderExecutionError {
            switch err {
            case .runtimeUnavailable:
                break
            default:
                Issue.record("Expected runtimeUnavailable, got \(err)")
            }
        }
        #endif

        // 3. RAMFitCalculator constants & MLX hard `fail` vs GGUF `warn` working-set boundary + `sysctlSuggestMB`
        #expect(RAMFitCalculator.thinHeadroomGB == 24.0)
        let fitSandbox = try TestTempSandbox(prefix: "heylook_ramfit")
        defer { fitSandbox.cleanup() }
        let mlxWeightsDir = fitSandbox.modelsDir.appendingPathComponent("big-mlx", isDirectory: true)
        try FileManager.default.createDirectory(at: mlxWeightsDir, withIntermediateDirectories: true)
        try Data(repeating: 1, count: 1024).write(to: mlxWeightsDir.appendingPathComponent("weights.safetensors"))

        // Use a small workingSetGB snapshot vs real 25 MB weights so MLX hard-fails working set while GGUF only warns
        let largeSparseURL = mlxWeightsDir.appendingPathComponent("model.safetensors")
        let twentyFiveMB = Data(repeating: 0xAA, count: 25 * 1024 * 1024)
        try twentyFiveMB.write(to: largeSparseURL)

        let tightSnapshot = RAMFitMemorySnapshot(
            totalGB: 16.0,
            reclaimableGB: 10.0,
            workingSetGB: 0.01, // smaller than 25 MB (~0.023 GB), triggering working-set threshold with plenty of total reclaimable RAM
            maxBufferGB: 8.0,
            wiredLimitMB: 100
        )

        let mlxDesc = EngineDescription(modelID: "tight-mlx", provider: .mlx, modelPath: mlxWeightsDir.path)
        let mlxFit = RAMFitCalculator.assess(for: mlxDesc, snapshot: tightSnapshot)
        #expect(mlxFit.hardWorkingSet == true)
        #expect(mlxFit.workingSetDecision == .fail)
        #expect(mlxFit.fits == false)
        #expect(mlxFit.decision == .fail)
        #expect(mlxFit.sysctlSuggestMB != nil)

        let ggufFile = fitSandbox.modelsDir.appendingPathComponent("tight.gguf")
        try twentyFiveMB.write(to: ggufFile)
        let ggufDesc = EngineDescription(modelID: "tight-gguf", provider: .gguf, modelPath: ggufFile.path)
        let ggufFit = RAMFitCalculator.assess(for: ggufDesc, snapshot: tightSnapshot)
        #expect(ggufFit.hardWorkingSet == false)
        #expect(ggufFit.workingSetDecision == .warn)
        #expect(ggufFit.decision == .thin) // < 24.0 GB thinHeadroomGB
    }

    @Test("ModelComputeOptions calculates ANE vs GPU memory splits and ANECoreMLRuntime computes 99x128 audio log-mel spectrograms")
    func testModelComputeOptionsAndAudioLogMelSpectrogram() {
        var opts = ModelComputeOptions.hybridANETowers
        let splitHybrid = opts.memorySplitMB
        #expect(splitHybrid.aneMB == 335 + 611)
        #expect(splitHybrid.gpuMB == 542)

        opts = .allNeuralEngine
        let splitAllANE = opts.memorySplitMB
        #expect(splitAllANE.aneMB == 335 + 611 + 542)
        #expect(splitAllANE.gpuMB == 0)

        let samples = (0..<16_000).map { i in sin(Float(i) * 2 * .pi * 440.0 / 16_000.0) }
        let mel = ANECoreMLRuntime.computeAudioLogMel(pcmSamples: samples)
        #expect(mel != nil)
        #expect(mel?.frameCount == 99)
        #expect(mel?.features.count == 99 * 128)
    }

    @Test("CoreAIProvider.preload validates CoreML ANE embedding bundles and HybridLocalEmbeddingEngine enforces 1024-token 400 limit")
    func testCoreAIANEEmbeddingPreloadAndTokenLimit() async throws {
        let sandbox = try TestTempSandbox(prefix: "heylook_ane_emb")
        defer { sandbox.cleanup() }
        let bundleDir = sandbox.modelsDir.appendingPathComponent("embeddinggemma-2-ane", isDirectory: true)
        let coremlDir = bundleDir.appendingPathComponent("coreml", isDirectory: true)
        try FileManager.default.createDirectory(at: coremlDir, withIntermediateDirectories: true)

        let cfg = """
        {
          "model_type": "embedding_gemma2",
          "text_config": {"hidden_size": 512, "num_hidden_layers": 24},
          "vision_config": {"default_output_length": 280},
          "audio_config": {"hidden_size": 512}
        }
        """
        try cfg.write(to: bundleDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        let tok = """
        {
          "version": "1.0",
          "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "vocab": {
              "<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3,
              "▁a": 4, "a": 5, " ": 6
            },
            "merges": []
          },
          "added_tokens": [
            {"id": 0, "content": "<pad>", "special": true},
            {"id": 1, "content": "<eos>", "special": true},
            {"id": 2, "content": "<bos>", "special": true},
            {"id": 3, "content": "<unk>", "special": true}
          ],
          "pre_tokenizer": {"type": "Whitespace"}
        }
        """
        try tok.write(to: bundleDir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        let tokCfg = """
        {
          "tokenizer_class": "PreTrainedTokenizerFast",
          "bos_token": "<bos>",
          "eos_token": "<eos>",
          "unk_token": "<unk>",
          "pad_token": "<pad>"
        }
        """
        try tokCfg.write(to: bundleDir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)

        let desc = EngineDescription(
            modelID: "embeddinggemma-2-ane",
            provider: .coreai,
            modelPath: bundleDir.path,
            architecture: ProvenanceField(value: "embedding_gemma2", provenance: .derived, effect: .reload),
            computePlacement: ProvenanceField(value: .ane, provenance: .configured, effect: .reload, computePlacement: .ane),
            supportsVision: ProvenanceField(value: true, provenance: .derived, effect: .reload),
            supportsAudio: ProvenanceField(value: true, provenance: .derived, effect: .reload),
            supportsEmbeddings: ProvenanceField(value: true, provenance: .derived, effect: .reload)
        )
        let providerMissing = CoreAIProvider(description: desc)
        do {
            try await providerMissing.preload()
            Issue.record("Expected checkpointNotFound when EmbeddingGemma2TextANE.mlmodelc is absent")
        } catch let err as ProviderExecutionError {
            if case .checkpointNotFound = err {
                // expected
            } else {
                Issue.record("Expected checkpointNotFound, got \(err)")
            }
        }

        // Create TextANE bundle with fixed [1, 512, 513] metadata.json -> derives 512 max tokens
        let textBundle = coremlDir.appendingPathComponent("EmbeddingGemma2TextANE.mlmodelc", isDirectory: true)
        try FileManager.default.createDirectory(at: textBundle, withIntermediateDirectories: true)
        try Data([0x01]).write(to: textBundle.appendingPathComponent("coremldata.bin"))
        let meta512 = """
        [{"inputSchema": [{"name": "packed_input", "shape": "[1, 512, 513]", "hasShapeFlexibility": "0"}]}]
        """
        try meta512.write(to: textBundle.appendingPathComponent("metadata.json"), atomically: true, encoding: .utf8)
        let providerPresent = CoreAIProvider(description: desc)
        try await providerPresent.preload()
        let describedAfterLoad = await providerPresent.describe()
        #expect(describedAfterLoad.isLoaded == true)

        let engine = HybridLocalEmbeddingEngine(checkpointURL: bundleDir, computeOptions: .allNeuralEngine)
        #expect(engine.aneTextSequenceBuckets == [512])
        #expect(engine.effectiveMaxInputTokens == 512)
        #expect(engine.supportedModalities == ["text"])

        // 600 single-character tokens exceeds 512 ANE fixed bucket -> typed 400 (not 503)
        #if canImport(Tokenizers)
        let longText = String(repeating: "a ", count: 600)
        do {
            _ = try await engine.embedBatch([EmbeddingInput(parts: [.text(longText)], promptName: nil)], dimensions: 768)
            Issue.record("Expected 400 EmbeddingValidationError.invalidInput for >512 tokens")
        } catch let valErr as EmbeddingValidationError {
            #expect(valErr.statusCode == 400)
        }
        #endif

        // Upgrade metadata.json to Multi-Function MLProgram (seq_128..seq_2048) -> auto-discovers all buckets & function names
        let metaMultiFn = """
        [{
          "functions": [
            {"name": "seq_128", "inputSchema": [{"name": "packed_input", "shape": "[1, 128, 513]"}]},
            {"name": "seq_256", "inputSchema": [{"name": "packed_input", "shape": "[1, 256, 513]"}]},
            {"name": "seq_512", "inputSchema": [{"name": "packed_input", "shape": "[1, 512, 513]"}]},
            {"name": "seq_1024", "inputSchema": [{"name": "packed_input", "shape": "[1, 1024, 513]"}]},
            {"name": "seq_2048", "inputSchema": [{"name": "packed_input", "shape": "[1, 2048, 513]"}]}
          ],
          "inputSchema": [{"name": "packed_input", "shape": "[1, 512, 513]"}]
        }]
        """
        try metaMultiFn.write(to: textBundle.appendingPathComponent("metadata.json"), atomically: true, encoding: .utf8)
        let fnMap = ANETowerInspector.textSequenceFunctionMap(in: bundleDir)
        #expect(fnMap == [128: "seq_128", 256: "seq_256", 512: "seq_512", 1024: "seq_1024", 2048: "seq_2048"])
        #expect(ANETowerInspector.textSequenceBuckets(in: bundleDir) == [128, 256, 512, 1024, 2048])
        let engineMultiFn = HybridLocalEmbeddingEngine(checkpointURL: bundleDir, computeOptions: .allNeuralEngine)
        #expect(engineMultiFn.aneTextSequenceBuckets == [128, 256, 512, 1024, 2048])
        #expect(engineMultiFn.effectiveMaxInputTokens == 2048)
    }

    @Test("ANECoreMLRuntime.computeAudioLogMel matches Gemma4AudioFeatureExtractor (< 1e-4), pads 640-sample SSCP tails, decodes streaming WAVs, and rejects NaN/Inf vectors")
    func testAudioLogMelParitySSCPStreamingWAVAndNaNGuards() async throws {
        // 1. Deterministic 1.0s (16,000-sample) multi-tone waveform pinned against Python Gemma4AudioFeatureExtractor
        var wav1s = [Float](repeating: 0, count: 16_000)
        for i in 0..<16_000 {
            let t = Double(i) / 16_000.0
            wav1s[i] = Float(
                0.5 * sin(2.0 * Double.pi * 440.0 * t)
                + 0.3 * cos(2.0 * Double.pi * 1760.0 * t)
                + 0.1 * sin(2.0 * Double.pi * 5500.0 * t)
            )
        }
        let mel1s = try #require(ANECoreMLRuntime.computeAudioLogMel(pcmSamples: wav1s, padToSSCPStride: false))
        #expect(mel1s.frameCount == 99)
        #expect(mel1s.features.count == 99 * 128)
        #expect(ANECoreMLRuntime.audioMelFrameCount(forSampleCount: 16_000) == 99)
        #expect(ANECoreMLRuntime.audioTokenCount(forMelFrameCount: 99) == 25)
        #expect(ANECoreMLRuntime.audioMelFrameCount(forSampleCount: 480_000) == 2999)
        #expect(ANECoreMLRuntime.audioTokenCount(forMelFrameCount: 2999) == 750)

        let minVal = try #require(mel1s.features.min())
        let maxVal = try #require(mel1s.features.max())
        let meanVal = mel1s.features.reduce(0.0) { $0 + Double($1) } / Double(mel1s.features.count)
        #expect(abs(minVal - (-6.907755)) < 1e-4)
        #expect(abs(maxVal - 3.527382) < 1e-4)
        #expect(abs(meanVal - (-3.721760)) < 1e-4)

        let expectedFrame0: [Float] = [-6.907755, 0.867116, -0.317833, 0.677782, 0.169979, 0.599981]
        for (j, exp) in expectedFrame0.enumerated() {
            #expect(abs(mel1s.features[j] - exp) < 1e-4)
        }
        let expectedFrame50: [Float] = [-1.348319, -2.074280, -1.796189, -2.098703, -4.094163, -2.768207]
        for (j, exp) in expectedFrame50.enumerated() {
            #expect(abs(mel1s.features[50 * 128 + 30 + j] - exp) < 1e-4)
        }
        let expectedFrame98Tail: [Float] = [-6.666740, -6.710875, -6.744290, -6.771881, -6.781474, -6.789798]
        for (j, exp) in expectedFrame98Tail.enumerated() {
            #expect(abs(mel1s.features[98 * 128 + 122 + j] - exp) < 1e-4)
        }

        // 2. Ragged 5,000-sample clip -> 640-sample SSCP tail pad to 5,120 samples, matching padded Gemma4AudioFeatureExtractor
        var wav5k = [Float](repeating: 0, count: 5_000)
        for i in 0..<5_000 {
            let t = Double(i) / 16_000.0
            wav5k[i] = Float(0.4 * sin(2.0 * Double.pi * 880.0 * t))
        }
        let padded5k = try #require(ANECoreMLRuntime.padPCMForSSCP(wav5k))
        #expect(padded5k.count == 5_120)
        let mel5k = try #require(ANECoreMLRuntime.computeAudioLogMel(pcmSamples: wav5k, padToSSCPStride: true))
        #expect(mel5k.frameCount == 31)
        #expect(ANECoreMLRuntime.audioMelFrameCount(forSampleCount: 5_000, padToSSCPStride: true) == 31)
        #expect(ANECoreMLRuntime.audioTokenCount(forMelFrameCount: 31) == 8)
        let expected5kFrame0: [Float] = [-6.907755, -0.126624, -1.309950, -0.326737]
        for (j, exp) in expected5kFrame0.enumerated() {
            #expect(abs(mel5k.features[j] - exp) < 1e-4)
        }
        let expected5kFrame30: [Float] = [-5.611062, -5.483782, -4.869188, -4.981675]
        for (j, exp) in expected5kFrame30.enumerated() {
            #expect(abs(mel5k.features[30 * 128 + 20 + j] - exp) < 1e-4)
        }

        // Non-finite PCM rejected cleanly
        #expect(ANECoreMLRuntime.padPCMForSSCP([0.1, .nan, 0.2]) == nil)
        #expect(ANECoreMLRuntime.computeAudioLogMel(pcmSamples: [Float](repeating: .infinity, count: 640)) == nil)

        // 3. Streaming WAV (0xFFFFFFFF RIFF + data sizes) decoded in-RAM + MIME extension mapping
        var streamingWAV = Data()
        streamingWAV.append(contentsOf: "RIFF".utf8)
        var maxU32 = UInt32(0xFFFF_FFFF).littleEndian
        withUnsafeBytes(of: &maxU32) { streamingWAV.append(contentsOf: $0) }
        streamingWAV.append(contentsOf: "WAVEfmt ".utf8)
        var fmtLen = UInt32(16).littleEndian
        withUnsafeBytes(of: &fmtLen) { streamingWAV.append(contentsOf: $0) }
        var fmtTag = UInt16(1).littleEndian
        var ch = UInt16(1).littleEndian
        var sr = UInt32(16_000).littleEndian
        var byteRate = UInt32(32_000).littleEndian
        var blockAlign = UInt16(2).littleEndian
        var bps = UInt16(16).littleEndian
        withUnsafeBytes(of: &fmtTag) { streamingWAV.append(contentsOf: $0) }
        withUnsafeBytes(of: &ch) { streamingWAV.append(contentsOf: $0) }
        withUnsafeBytes(of: &sr) { streamingWAV.append(contentsOf: $0) }
        withUnsafeBytes(of: &byteRate) { streamingWAV.append(contentsOf: $0) }
        withUnsafeBytes(of: &blockAlign) { streamingWAV.append(contentsOf: $0) }
        withUnsafeBytes(of: &bps) { streamingWAV.append(contentsOf: $0) }
        streamingWAV.append(contentsOf: "data".utf8)
        withUnsafeBytes(of: &maxU32) { streamingWAV.append(contentsOf: $0) }
        for i in 0..<640 {
            var s = Int16(Int32(sin(Float(i) * 0.1) * 16_000.0)).littleEndian
            withUnsafeBytes(of: &s) { streamingWAV.append(contentsOf: $0) }
        }
        let decodedStreaming = try await ArtifactProcessor.decodeMonoPCM(from: streamingWAV, mimeType: "audio/wav")
        #expect(decodedStreaming.count == 640)
        let streamingAllFinite = decodedStreaming.allSatisfy(\.isFinite)
        #expect(streamingAllFinite)
        let tailAllZero = padded5k.suffix(120).allSatisfy { $0 == 0 }
        #expect(tailAllZero)
        #expect(ArtifactProcessor.fileExtension(forMediaKind: .audio, mimeType: "audio/mpeg") == "mp3")
        #expect(ArtifactProcessor.fileExtension(forMediaKind: .audio, mimeType: "audio/mp4; codecs=mp4a") == "m4a")
        #expect(ArtifactProcessor.fileExtension(forMediaKind: .audio, mimeType: "audio/flac") == "flac")

        // 4. Matryoshka.validatedProject rejects NaN, Inf, empty, and all-zero vectors
        #expect(throws: EmbeddingEngineError.self) {
            _ = try Matryoshka.validatedProject([], dimensions: 128)
        }
        #expect(throws: EmbeddingEngineError.self) {
            _ = try Matryoshka.validatedProject([1.0, .nan, 0.5, 0.2], dimensions: 4)
        }
        #expect(throws: EmbeddingEngineError.self) {
            _ = try Matryoshka.validatedProject([1.0, .infinity, 0.5, 0.2], dimensions: 4)
        }
        #expect(throws: EmbeddingEngineError.self) {
            _ = try Matryoshka.validatedProject([0.0, 0.0, 0.0, 0.0], dimensions: 4)
        }
        let unit = try Matryoshka.validatedProject([3.0, 4.0, 0.0, 0.0], dimensions: 2)
        #expect(abs(unit[0] - 0.6) < 1e-5)
        #expect(abs(unit[1] - 0.8) < 1e-5)
    }

    @Test("POST /v1/embeddings enforces capability-gated vision_tokens, ANE bucket override, and symmetric audio_windows")
    func testVisionTokensAndAudioWindowsWireAndANE() async throws {
        let embEngine = TestDeterministicEmbeddingEngine(
            modelID: "custom-emb-mlx",
            knownPrompts: ["SearchQuery"],
            maxWindowSeconds: 32.0,
            simulatedVideoDurationSeconds: 26.0
        )
        let harness = try TestRouterHarness(embeddingEngine: embEngine)

        // 1. vision_tokens validation: bool/<=0 -> 422; unsupported value -> 400; valid 280 -> 200
        let boolVT = try await harness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: ["model": "custom-emb-mlx", "vision_tokens": true, "input": "hello"]
        )
        #expect(boolVT.status == 422)

        let zeroVT = try await harness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: ["model": "custom-emb-mlx", "vision_tokens": 0, "input": "hello"]
        )
        #expect(zeroVT.status == 422)

        let badVT = try await harness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: ["model": "custom-emb-mlx", "vision_tokens": 999, "input": "hello"]
        )
        #expect(badVT.status == 400)

        let okVT = try await harness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: ["model": "custom-emb-mlx", "vision_tokens": 280, "input": "hello"]
        )
        #expect(okVT.status == 200)

        // 2. audio_windows validation: sampling key on audio -> 422; >30s -> 400; valid {seconds:12, stride:6} -> 200
        let dummyAudioB64 = Data("FAKE_WAV_BYTES".utf8).base64EncodedString()
        let badAudioSampling = try await harness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: [
                "model": "custom-emb-mlx",
                "input": [[
                    "content": [[
                        "type": "audio",
                        "source": ["type": "base64", "media_type": "audio/wav", "data": dummyAudioB64],
                        "windows": ["seconds": 12.0, "sampling": "fps"],
                    ]],
                ]],
            ]
        )
        #expect(badAudioSampling.status == 422)

        let tooLongAudioWin = try await harness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: [
                "model": "custom-emb-mlx",
                "input": [[
                    "content": [[
                        "type": "audio",
                        "source": ["type": "base64", "media_type": "audio/wav", "data": dummyAudioB64],
                        "windows": ["seconds": 45.0],
                    ]],
                ]],
            ]
        )
        #expect(tooLongAudioWin.status == 400)

        let okAudioWin = try await harness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: [
                "model": "custom-emb-mlx",
                "dimensions": 128,
                "input": [[
                    "content": [[
                        "type": "audio",
                        "source": ["type": "base64", "media_type": "audio/wav", "data": dummyAudioB64],
                        "windows": ["seconds": 12.0, "stride": 6.0],
                    ]],
                ]],
            ]
        )
        #expect(okAudioWin.status == 200)
        let audJSON = try TestFixtures.decodeJSONObject(okAudioWin.body)
        let audRow = try #require((audJSON["data"] as? [[String: Any]])?.first)
        let audWins = try #require(audRow["windows"] as? [[String: Any]])
        // 26.0s clip with 12.0s window / 6.0s stride -> [0,12], [6,18], [12,24], [18,26]
        #expect(audWins.count == 4)
        #expect(audWins[0]["start"] as? Double == 0.0 && audWins[0]["end"] as? Double == 12.0)
        #expect(audWins[3]["start"] as? Double == 18.0 && audWins[3]["end"] as? Double == 26.0)

        // 3. ANECoreMLRuntime.prepareImagePixels forces 280-token (672x960) even on compact 672x480 input
        let cs = CGColorSpace(name: CGColorSpace.sRGB)!
        let ctx = try #require(CGContext(
            data: nil,
            width: 672,
            height: 480,
            bitsPerComponent: 8,
            bytesPerRow: 672 * 4,
            space: cs,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ))
        let cg = try #require(ctx.makeImage())
        let autoPrep = try #require(ANECoreMLRuntime.prepareImagePixels(from: cg, forVideoBudget: false))
        #expect(autoPrep.height == 480 && autoPrep.width == 672)
        let forced280 = try #require(ANECoreMLRuntime.prepareImagePixels(from: cg, forVideoBudget: false, visionTokens: 280))
        #expect(forced280.height == 672 && forced280.width == 960)
        let forced140 = try #require(ANECoreMLRuntime.prepareImagePixels(from: cg, forVideoBudget: false, visionTokens: 140))
        #expect(forced140.height == 480 && forced140.width == 672)

        // 4. Non-string windows.sampling is rejected with 422 (never silently coerced to .fps)
        let dummyVideoB64 = Data("FAKE_MP4".utf8).base64EncodedString()
        let badSamplingType = try await harness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: [
                "model": "custom-emb-mlx",
                "input": [[
                    "content": [[
                        "type": "video",
                        "source": ["type": "base64", "media_type": "video/mp4", "data": dummyVideoB64],
                        "windows": ["seconds": 8.0, "sampling": 123],
                    ]],
                ]],
            ]
        )
        #expect(badSamplingType.status == 422)

        // 5. GPU aspect-preserving 48px target sizing preserves aspect ratios across vision_tokens ladder
        for budget in EmbeddingRequestLimits.gemma2VisionTokens {
            let sz = ANECoreMLRuntime.aspectPreservingTargetSize(width: 1920, height: 1080, maxSoftTokens: budget)
            #expect(sz.width % 48 == 0 && sz.height % 48 == 0)
            #expect((sz.width / 48) * (sz.height / 48) <= budget)
            #expect(sz.width > sz.height)
        }
    }

    @Test("EmbeddingModelFacts ANE clamping and FactChecking/CodeRetrieval prompts")
    func testBPEMergesAddedTokensANEFactsAndPromptNames() throws {
        let sandbox = try TestTempSandbox(prefix: "heylook_bpe_tok")
        defer { sandbox.cleanup() }

        // Verify EmbeddingModelFacts clamps ANE maxInputTokens, videoWindows.maxSeconds, and compiled modalities
        let aneDir = sandbox.modelsDir.appendingPathComponent("emb-ane-facts", isDirectory: true)
        let coremlDir = aneDir.appendingPathComponent("coreml", isDirectory: true)
        try FileManager.default.createDirectory(at: coremlDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: aneDir.appendingPathComponent("1_Pooling"), withIntermediateDirectories: true)
        try """
        {
          "model_type": "embedding_gemma2",
          "text_config": {"hidden_size": 512, "num_hidden_layers": 24, "embedding_dim": 768},
          "vision_config": {"default_output_length": 280},
          "audio_config": {"hidden_size": 1024}
        }
        """.write(to: aneDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try """
        {"pooling_mode": "mean", "embedding_dimension": 768}
        """.write(to: aneDir.appendingPathComponent("1_Pooling/config.json"), atomically: true, encoding: .utf8)
        try """
        {"prompts": {"FactChecking": "task: fact checking | query: ", "CodeRetrieval": "task: code retrieval | query: "}}
        """.write(to: aneDir.appendingPathComponent("config_sentence_transformers.json"), atomically: true, encoding: .utf8)
        try """
        {"video_processor": {"fps": 1.0, "max_frames": 32, "max_soft_tokens": 140}}
        """.write(to: aneDir.appendingPathComponent("processor_config.json"), atomically: true, encoding: .utf8)

        let textBundle = coremlDir.appendingPathComponent("EmbeddingGemma2TextANE.mlmodelc", isDirectory: true)
        try FileManager.default.createDirectory(at: textBundle, withIntermediateDirectories: true)
        try Data([0x01]).write(to: textBundle.appendingPathComponent("coremldata.bin"))
        try """
        [{"functions": [
          {"name": "seq_512", "inputSchema": [{"name": "packed_input", "shape": "[1, 512, 513]"}]},
          {"name": "seq_2048", "inputSchema": [{"name": "packed_input", "shape": "[1, 2048, 513]"}]}
        ]}]
        """.write(to: textBundle.appendingPathComponent("metadata.json"), atomically: true, encoding: .utf8)
        let visBundle = coremlDir.appendingPathComponent("EmbeddingGemma2VisionANE.mlmodelc", isDirectory: true)
        try FileManager.default.createDirectory(at: visBundle, withIntermediateDirectories: true)
        try Data([0x01]).write(to: visBundle.appendingPathComponent("coremldata.bin"))

        let desc = try NativeMLXEmbeddingGemma2.CheckpointDescriptor.load(from: aneDir)
        #expect(desc.embeddingDim == 768)
        #expect(desc.poolingModeMeanTokens == true)

        let aneFacts = EmbeddingModelFacts.fromCheckpoint(desc, computePlacement: "ane", modelPath: aneDir)
        #expect(aneFacts.maxInputTokens == 2048)
        #expect(aneFacts.modalities == ["text", "image", "video"]) // AudioANE absent -> gated off
        #expect(aneFacts.videoWindows?.maxSeconds == 13.0)
        #expect(aneFacts.audioWindows == nil)

        let factRes = try desc.resolvePrompt(for: EmbeddingInput(parts: [.text("earth is round")], task: .factVerification))
        #expect(factRes.promptName == "FactChecking")
        #expect(factRes.prefix == "task: fact checking | query: ")

        let codeRes = try desc.resolvePrompt(for: EmbeddingInput(parts: [.text("sort array")], task: .codeRetrieval))
        #expect(codeRes.promptName == "CodeRetrieval")
        #expect(codeRes.prefix == "task: code retrieval | query: ")
    }

    @Test("HybridLocalEmbeddingEngine rejects media placeholder tokens next to media with 400, GET /v1/models omits chat fields on embedding rows, and VisionANE selects 16:9 / 9:16 buckets")
    func testPlaceholderGuardEmbeddingModelsRowAndWidescreenBuckets() async throws {
        let sandbox = try TestTempSandbox(prefix: "heylook_emb_p4")
        defer { sandbox.cleanup() }

        // 1. Placeholder 400 guard in HybridLocalEmbeddingEngine (both text-before-media and media-before-text)
        let bundleDir = sandbox.modelsDir.appendingPathComponent("emb-ane-ph", isDirectory: true)
        let coremlDir = bundleDir.appendingPathComponent("coreml", isDirectory: true)
        try FileManager.default.createDirectory(at: coremlDir, withIntermediateDirectories: true)
        try """
        {
          "model_type": "embedding_gemma2",
          "image_token_id": 258880,
          "audio_token_id": 258881,
          "video_token_id": 258884,
          "text_config": {"hidden_size": 512, "num_hidden_layers": 24, "embedding_dim": 768},
          "vision_config": {"default_output_length": 280},
          "audio_config": {"hidden_size": 1024}
        }
        """.write(to: bundleDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try """
        {
          "version": "1.0",
          "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
          "added_tokens": [
            {"id": 0, "content": "<pad>", "special": true},
            {"id": 1, "content": "<eos>", "special": true},
            {"id": 2, "content": "<bos>", "special": true},
            {"id": 3, "content": "<unk>", "special": true},
            {"id": 258880, "content": "<|image|>", "special": true},
            {"id": 258881, "content": "<|audio|>", "special": true},
            {"id": 258884, "content": "<|video|>", "special": true}
          ],
          "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "vocab": {
              "<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3,
              "▁": 4, "a": 5, "b": 6, "▁a": 7
            },
            "merges": [["▁", "a"]]
          }
        }
        """.write(to: bundleDir.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        try """
        {
          "tokenizer_class": "PreTrainedTokenizerFast",
          "bos_token": "<bos>",
          "eos_token": "<eos>",
          "unk_token": "<unk>",
          "pad_token": "<pad>"
        }
        """.write(to: bundleDir.appendingPathComponent("tokenizer_config.json"), atomically: true, encoding: .utf8)

        let textBundle = coremlDir.appendingPathComponent("EmbeddingGemma2TextANE.mlmodelc", isDirectory: true)
        try FileManager.default.createDirectory(at: textBundle, withIntermediateDirectories: true)
        try Data([0x01]).write(to: textBundle.appendingPathComponent("coremldata.bin"))
        try """
        [{"functions": [{"name": "seq_512", "inputSchema": [{"name": "packed_input", "shape": "[1, 512, 513]"}]}]}]
        """.write(to: textBundle.appendingPathComponent("metadata.json"), atomically: true, encoding: .utf8)

        let visBundle = coremlDir.appendingPathComponent("EmbeddingGemma2VisionANE.mlmodelc", isDirectory: true)
        try FileManager.default.createDirectory(at: visBundle, withIntermediateDirectories: true)
        try Data([0x01]).write(to: visBundle.appendingPathComponent("coremldata.bin"))
        let tenShapeMeta = """
        [{
          "inputSchema": [{
            "name": "pixels",
            "enumeratedShapes": "[[1,3,384,720],[1,3,480,672],[1,3,528,528],[1,3,672,480],[1,3,720,384],[1,3,576,1056],[1,3,672,960],[1,3,768,768],[1,3,960,672],[1,3,1056,576]]"
          }]
        }]
        """
        try tenShapeMeta.write(to: visBundle.appendingPathComponent("metadata.json"), atomically: true, encoding: .utf8)

        // 10-shape VisionANE metadata maps cleanly to canonical [140, 280] tiers
        #expect(ANETowerInspector.visionTokenBuckets(in: bundleDir) == [140, 280])

        #if canImport(Tokenizers)
        let engine = HybridLocalEmbeddingEngine(checkpointURL: bundleDir, computeOptions: .allNeuralEngine)
        let fakeImagePart = EmbeddingPart.media(
            kind: .image,
            mimeType: "image/jpeg",
            data: Data([0xFF, 0xD8, 0xFF, 0xD9]),
            url: nil
        )
        let cases: [[EmbeddingPart]] = [
            [.text("photo <|image|> caption"), fakeImagePart],
            [fakeImagePart, .text("trailing <|audio|> tag")],
            [.text("clip <|video|>"), fakeImagePart],
        ]
        for parts in cases {
            do {
                _ = try await engine.embedBatch([EmbeddingInput(parts: parts)], dimensions: 768)
                Issue.record("Expected 400 EmbeddingValidationError for placeholder token next to media")
            } catch let valErr as EmbeddingValidationError {
                #expect(valErr.statusCode == 400)
                #expect(valErr.localizedDescription.contains("placeholder"))
            }
        }
        #endif

        // 2. GET /v1/models omits chat decoding/cache/settings/template fields on embedding rows
        let harness = try TestRouterHarness()
        _ = await harness.registerStub(
            id: "emb-ane-ph",
            provider: .coreai,
            modelPath: bundleDir.path,
            supportsVision: true,
            supportsAudio: false,
            supportsEmbeddings: true,
            supportsThinking: false,
            isLoaded: false
        )
        let modelsResp = await harness.send("GET", "/v1/models")
        #expect(modelsResp.status == 200)
        let modelsJSON = try TestFixtures.decodeJSONObject(modelsResp.body)
        let rows = try #require(modelsJSON["data"] as? [[String: Any]])
        let embRow = try #require(rows.first { ($0["id"] as? String) == "emb-ane-ph" })
        let caps = try #require(embRow["capabilities"] as? [String])
        #expect(caps.contains("embedding"))
        #expect(!caps.contains("chat"))
        #expect((embRow["sampler_defaults"] as? [String: Any])?.isEmpty == true)
        #expect((embRow["sampler_sources"] as? [String: String])?.isEmpty == true)

        let eng = try #require(embRow["engine"] as? [String: Any])
        #expect((eng["cache"] as? [String: Any])?.isEmpty == true)
        #expect((eng["settings"] as? [String: Any])?.isEmpty == true)
        #expect(eng["thinking"] is NSNull)
        let decoding = try #require(eng["decoding"] as? [String: [String: Any]])
        #expect(decoding["mode"]?["provenance"] as? String == "not_applicable")
        #expect(decoding["mode"]?["value"] is NSNull)
        #expect(decoding["request_fields"]?["provenance"] as? String == "not_applicable")
        #expect(decoding["request_fields"]?["value"] is NSNull)
        let spec = try #require(eng["speculative"] as? [String: [String: Any]])
        #expect(spec["drafter"]?["provenance"] as? String == "not_applicable")
        let tpl = try #require(eng["template"] as? [String: [String: Any]])
        #expect(tpl["origin"]?["provenance"] as? String == "not_applicable")
        let embObj = try #require(eng["embedding"] as? [String: Any])
        #expect(embObj["vision_tokens"] as? [Int] == [140, 280])

        // 3. Vision ANE 16:9 and 9:16 bucket selection
        func makeImage(width: Int, height: Int) throws -> CGImage {
            let cs = CGColorSpace(name: CGColorSpace.sRGB)!
            let ctx = try #require(CGContext(
                data: nil,
                width: width,
                height: height,
                bitsPerComponent: 8,
                bytesPerRow: width * 4,
                space: cs,
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            ))
            return try #require(ctx.makeImage())
        }

        let wide16x9 = try makeImage(width: 1920, height: 1080)
        let wide280 = try #require(ANECoreMLRuntime.prepareImagePixels(from: wide16x9))
        #expect(wide280.height == 576 && wide280.width == 1056)
        let wide140 = try #require(ANECoreMLRuntime.prepareImagePixels(from: wide16x9, visionTokens: 140))
        #expect(wide140.height == 384 && wide140.width == 720)
        let wideVideo = try #require(ANECoreMLRuntime.prepareImagePixels(from: wide16x9, forVideoBudget: true))
        #expect(wideVideo.height == 384 && wideVideo.width == 720)

        let tall9x16 = try makeImage(width: 1080, height: 1920)
        let tall280 = try #require(ANECoreMLRuntime.prepareImagePixels(from: tall9x16))
        #expect(tall280.height == 1056 && tall280.width == 576)
        let tall140 = try #require(ANECoreMLRuntime.prepareImagePixels(from: tall9x16, visionTokens: 140))
        #expect(tall140.height == 720 && tall140.width == 384)

        let phoneTall = try makeImage(width: 1170, height: 2532)
        let phone280 = try #require(ANECoreMLRuntime.prepareImagePixels(from: phoneTall))
        #expect(phone280.height == 1056 && phone280.width == 576)

        // 4. Stale defaultEmbeddingEngine pointing at a non-existent dir with the same modelID
        //    must NOT hijack a registered model at a real checkpoint directory.
        let missingDir = sandbox.rootURL.appendingPathComponent("missing/emb-ane-ph", isDirectory: true)
        let staleDefault = HybridLocalEmbeddingEngine(checkpointURL: missingDir, computeOptions: .allNeuralEngine)
        #expect(staleDefault.modelID == "emb-ane-ph")
        #expect(staleDefault.checkpointDirectoryURL == missingDir)
        let hijackHarness = try TestRouterHarness(embeddingEngine: staleDefault)
        _ = await hijackHarness.registerStub(
            id: "emb-ane-ph",
            provider: .coreai,
            modelPath: bundleDir.path,
            supportsVision: true,
            supportsAudio: false,
            supportsEmbeddings: true,
            supportsThinking: false,
            isLoaded: false
        )
        // Because bundleDir has tokenizer.json with <|image|>, hitting placeholder guard proves
        // WorkbenchService resolved bundleDir rather than staleDefault (which has no tokenizer.json -> 503).
        let phResp = try await hijackHarness.sendJSON(
            "POST",
            "/v1/embeddings",
            object: [
                "model": "emb-ane-ph",
                "input": [[
                    "content": [
                        ["type": "text", "text": "bad <|image|>"],
                        ["type": "image", "source": ["type": "base64", "media_type": "image/jpeg", "data": Data([0xFF, 0xD8, 0xFF, 0xD9]).base64EncodedString()]],
                    ],
                ]],
            ]
        )
        #if canImport(Tokenizers)
        #expect(phResp.status == 400)
        #else
        #expect(phResp.status == 503)
        #endif
    }

    @Test("discoverModels skips nested checkpoint subfolders and non-servable TTS checkpoints, and resolveStructuredSchemaJSON validates response_format")
    func testDiscoverModelsPruningAndStructuredSchemaResolution() throws {
        let sandbox = try TestTempSandbox(prefix: "heylook_discover_prune")
        defer { sandbox.cleanup() }
        let fm = FileManager.default

        // 1. Valid MLX chat checkpoint with nested component subfolders containing safetensors.
        let chatDir = sandbox.modelsDir.appendingPathComponent("MyChat-MLX", isDirectory: true)
        let nestedAudio = chatDir.appendingPathComponent("audio_tokenizer", isDirectory: true)
        try fm.createDirectory(at: nestedAudio, withIntermediateDirectories: true)
        try #"{"model_type":"qwen3","num_hidden_layers":2}"#.write(
            to: chatDir.appendingPathComponent("config.json"),
            atomically: true,
            encoding: .utf8
        )
        try Data("s".utf8).write(to: chatDir.appendingPathComponent("model.safetensors"))
        try #"{"model_type":"audio_tokenizer"}"#.write(
            to: nestedAudio.appendingPathComponent("config.json"),
            atomically: true,
            encoding: .utf8
        )
        try Data("s".utf8).write(to: nestedAudio.appendingPathComponent("model.safetensors"))

        // 2. Non-servable Qwen3-TTS checkpoint with prosody_axes, speaker_encoder, speech_tokenizer.
        let ttsDir = sandbox.modelsDir.appendingPathComponent("Qwen3-TTS-12Hz-1.7B-CustomVoice-bf16", isDirectory: true)
        try fm.createDirectory(at: ttsDir, withIntermediateDirectories: true)
        try #"{"model_type":"qwen3_tts","architectures":["Qwen3TTSForConditionalGeneration"]}"#.write(
            to: ttsDir.appendingPathComponent("config.json"),
            atomically: true,
            encoding: .utf8
        )
        try Data("s".utf8).write(to: ttsDir.appendingPathComponent("model.safetensors"))
        for sub in ["prosody_axes", "speaker_encoder", "speech_tokenizer"] {
            let subURL = ttsDir.appendingPathComponent(sub, isDirectory: true)
            try fm.createDirectory(at: subURL, withIntermediateDirectories: true)
            try #"{"model_type":"sub"}"#.write(
                to: subURL.appendingPathComponent("config.json"),
                atomically: true,
                encoding: .utf8
            )
            try Data("s".utf8).write(to: subURL.appendingPathComponent("model.safetensors"))
        }

        let discovered = HeylookConfig.discoverModels(in: [sandbox.modelsDir])
        let ids = discovered.map(\.modelID)
        #expect(ids == ["MyChat-MLX"])

        // 3. resolveStructuredSchemaJSON covers text, json_object, json_schema, and missing schema error.
        #expect(try MLXSwiftProvider.resolveStructuredSchemaJSON(for: nil) == nil)
        #expect(try MLXSwiftProvider.resolveStructuredSchemaJSON(for: ResponseFormat(type: "text")) == nil)
        #expect(try MLXSwiftProvider.resolveStructuredSchemaJSON(for: ResponseFormat(type: "json_object")) == #"{"type":"object"}"#)
        let schemaVal: JSONValue = .object([
            "type": .string("object"),
            "properties": .object(["status": .object(["type": .string("string")])]),
            "required": .array([.string("status")]),
        ])
        let resolved = try MLXSwiftProvider.resolveStructuredSchemaJSON(
            for: ResponseFormat(type: "json_schema", jsonSchema: .init(name: "ping", schema: schemaVal, strict: true))
        )
        #expect(resolved?.contains("\"required\":[\"status\"]") == true)
        do {
            _ = try MLXSwiftProvider.resolveStructuredSchemaJSON(for: ResponseFormat(type: "json_schema"))
            Issue.record("Expected missing json_schema.schema to throw")
        } catch let err as ProviderExecutionError {
            if case .invalidRequest = err {
                // expected
            } else {
                Issue.record("Expected invalidRequest, got \(err)")
            }
        }
    }

    @Test("SpeculativeReport draftShare, 1-token decode TPS guard, sidecar prefill_step_size/kv_bits/draft_block_size, embedding metadata, and Mistral params.json fail-closed")
    func testTelemetrySidecarEmbeddingAndMistralConsolidatedGuards() async throws {
        // 1. SpeculativeReport emittedTokens + draftShare
        let spec = SpeculativeReport(
            drafterID: "gemma-4-26B-A4B-it-mtp",
            mode: "draft-mtp",
            draftedTokens: 3,
            acceptedTokens: 3,
            emittedTokens: 4
        )
        #expect(spec.emittedTokens == 4)
        #expect(abs(spec.draftShare - 0.75) < 1e-6)

        // 2. 1-token decode TPS guard prevents prefill-drain spikes
        #expect(StreamingPipeline.computeDecodeTokensPerSecond(generatedTokens: 0, postFirstTokenSeconds: 0.0002) == 0.0)
        #expect(StreamingPipeline.computeDecodeTokensPerSecond(generatedTokens: 1, postFirstTokenSeconds: 0.0002) == 0.0)
        let steady = StreamingPipeline.computeDecodeTokensPerSecond(generatedTokens: 11, postFirstTokenSeconds: 0.1)
        #expect(abs(steady - 100.0) < 1e-6)

        // 3. ModelSidecarConfig round-trip for prefill_step_size, kv_bits, draft_block_size
        let toml = """
        prefill_step_size = 1024
        kv_bits = 8
        draft_block_size = 6
        """
        let parsed = ModelSidecarConfig.parseTOML(toml)
        #expect(parsed.prefillStepSize == 1024)
        #expect(parsed.kvBits == 8)
        #expect(parsed.draftBlockSize == 6)
        let exported = parsed.toExplicitJSONDictionary()
        #expect(exported["prefill_step_size"] == .int(1024))
        #expect(exported["kv_bits"] == .int(8))
        #expect(exported["draft_block_size"] == .int(6))
        let reparsed = ModelSidecarConfig.parseTOML(parsed.toTOML())
        #expect(reparsed == parsed)

        // 4. Embedding checkpoint metadata zeroes thinking/reasoning and tags embedding
        let sandbox = try TestTempSandbox(prefix: "heylook_emb_mistral")
        defer { sandbox.cleanup() }
        let fm = FileManager.default
        let embDir = sandbox.modelsDir.appendingPathComponent("embeddinggemma-2-MLX-BF16", isDirectory: true)
        try fm.createDirectory(at: embDir, withIntermediateDirectories: true)
        try #"{"model_type":"embedding_gemma2","architectures":["EmbeddingGemma2Model"]}"#.write(
            to: embDir.appendingPathComponent("config.json"),
            atomically: true,
            encoding: .utf8
        )
        try Data("s".utf8).write(to: embDir.appendingPathComponent("model.safetensors"))

        // 5. Mistral consolidated checkpoint (params.json + tekken.json, no config.json) fails closed truthfully
        let mistralDir = sandbox.modelsDir.appendingPathComponent("NemoChonk-Nano-95B-A7B-Preview-MLX", isDirectory: true)
        try fm.createDirectory(at: mistralDir, withIntermediateDirectories: true)
        try #"{"max_seq_len":1048576}"#.write(
            to: mistralDir.appendingPathComponent("params.json"),
            atomically: true,
            encoding: .utf8
        )
        try #"{}"#.write(
            to: mistralDir.appendingPathComponent("tekken.json"),
            atomically: true,
            encoding: .utf8
        )
        try Data("s".utf8).write(to: mistralDir.appendingPathComponent("consolidated.safetensors"))

        let discovered = HeylookConfig.discoverModels(in: [sandbox.modelsDir])
        let embDesc = try #require(discovered.first { $0.modelID == "embeddinggemma-2-MLX-BF16" })
        #expect(embDesc.supportsEmbeddings.value == true)
        #expect(embDesc.supportsThinking.value == false)
        #expect(embDesc.supportsThinking.provenance == .notApplicable)
        #expect(embDesc.reasoningFormat.value == "none")
        #expect(embDesc.reasoningFormat.provenance == .notApplicable)
        #expect(embDesc.thinkingControls == nil)
        #expect(embDesc.tags.contains("embedding"))

        let mistralDesc = try #require(discovered.first { $0.modelID == "NemoChonk-Nano-95B-A7B-Preview-MLX" })
        let mistralProvider = MLXSwiftProvider(description: mistralDesc)
        do {
            try await mistralProvider.preload()
            Issue.record("Expected Mistral consolidated checkpoint preload to fail closed")
        } catch let err as ProviderExecutionError {
            if case .runtimeUnavailable(_, let detail) = err {
                #expect(detail.contains("params.json"))
                #expect(detail.contains("tekken.json"))
            } else {
                Issue.record("Expected runtimeUnavailable, got \(err)")
            }
        }

        // 6. Inkling 2 DSpark discovery (mtp.safetensors + text_config.model_max_length + message_frame)
        let inkDir = sandbox.modelsDir.appendingPathComponent("Inkling-2-Mini-Test", isDirectory: true)
        try fm.createDirectory(at: inkDir, withIntermediateDirectories: true)
        try """
        {
          "model_type": "inkling2_loop",
          "text_config": { "model_max_length": 1048576 },
          "vision_config": { "native_patch_size": 20 },
          "mtp_config": { "block_size": 8 }
        }
        """.write(to: inkDir.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try "{{ '<|message_model|><|content_thinking|>t<|end_message|>' }}".write(
            to: inkDir.appendingPathComponent("chat_template.jinja"),
            atomically: true,
            encoding: .utf8
        )
        try Data("s".utf8).write(to: inkDir.appendingPathComponent("model.safetensors"))
        try Data("m".utf8).write(to: inkDir.appendingPathComponent("mtp.safetensors"))

        let inkDiscovered = HeylookConfig.discoverModels(in: [sandbox.modelsDir])
        let inkDesc = try #require(inkDiscovered.first { $0.modelID == "Inkling-2-Mini-Test" })
        #expect(inkDesc.contextSize.value == 1_048_576)
        #expect(inkDesc.tags.contains("mtp"))
        #expect(inkDesc.reasoningFormat.value == "message_frame")
        #expect(inkDesc.supportsThinking.value == true)
    }

    @Test("ComputeScheduler evicts idle unpinned GPU models, handles memory pressure, and GGUF B.7 helpers emit KNOBS_OFF + live RSS")
    func testWaveBIdleReaperMemoryPressureAndGGUFHardening() async throws {
        // 1. Idle unload reaper & memory-pressure eviction (respecting pins and active generation locks)
        let sandbox = try TestTempSandbox(prefix: "heylook_wave_b")
        defer { sandbox.cleanup() }
        let scheduler = ComputeScheduler(maxLoadedGPUModels: 4)

        let mA = EngineDescription(modelID: "idle-a", provider: .mlx, modelPath: sandbox.modelsDir.appendingPathComponent("a").path, isLoaded: true)
        let mB = EngineDescription(modelID: "pinned-b", provider: .mlx, modelPath: sandbox.modelsDir.appendingPathComponent("b").path, isPinned: true, isLoaded: true)
        let mC = EngineDescription(modelID: "busy-c", provider: .mlx, modelPath: sandbox.modelsDir.appendingPathComponent("c").path, isLoaded: true)
        let mD = EngineDescription(modelID: "fresh-d", provider: .mlx, modelPath: sandbox.modelsDir.appendingPathComponent("d").path, isLoaded: true)
        for m in [mA, mB, mC, mD] {
            await scheduler.register(provider: TestStubInferenceProvider(description: m), description: m)
        }
        await scheduler.beginGeneration(for: "busy-c")
        let oldDate = Date(timeIntervalSinceNow: -600)
        await scheduler.markLastUsed(oldDate, for: "idle-a")
        await scheduler.markLastUsed(oldDate, for: "pinned-b")
        await scheduler.markLastUsed(oldDate, for: "busy-c")
        await scheduler.markLastUsed(Date(), for: "fresh-d")

        await scheduler.configureIdleUnload(seconds: 300, pollIntervalSeconds: 60)
        let idleEvicted = await scheduler.evictIdleModels(now: Date())
        #expect(idleEvicted == ["idle-a"])
        #expect(await scheduler.modelDescription(for: "idle-a")?.isLoaded == false)
        #expect(await scheduler.modelDescription(for: "pinned-b")?.isLoaded == true)
        #expect(await scheduler.modelDescription(for: "busy-c")?.isLoaded == true)
        #expect(await scheduler.modelDescription(for: "fresh-d")?.isLoaded == true)

        // Memory pressure warning evicts oldest idle unpinned GPU model (fresh-d); critical clears caches safely
        let warnEvicted = await scheduler.handleMemoryPressure(critical: false)
        #expect(warnEvicted == ["fresh-d"])
        await scheduler.endGeneration(for: "busy-c")
        let critEvicted = await scheduler.handleMemoryPressure(critical: true)
        #expect(critEvicted == ["busy-c"])
        #expect(await scheduler.modelDescription(for: "pinned-b")?.isLoaded == true)
        await scheduler.stopIdleReaper()

        // 2. GGUF B.7: switchless chat_template_kwargs, explicit KNOBS_OFF defaults, and thinHeadroomGB == 24.0
        #expect(RAMFitCalculator.thinHeadroomGB == 24.0)
        let switchlessInfo = ModelTemplateInfo(
            reasoningFormat: .tagPair(open: "<think>", close: "</think>", prefillsThinking: false),
            thinkingControls: ThinkingControls(
                supportsThinking: true,
                canDisableThinking: true,
                defaultEnabled: true,
                switchVariable: nil,
                depthVariable: "reasoning_effort",
                depthValues: ["none", "low", "high"],
                depthOffValues: ["none"]
            ),
            specialTokens: [],
            strippableSpecialTokens: [],
            templateSource: "chat_template.jinja"
        )
        let kwargsOff = GGUFSubprocessProvider.buildTemplateKwargs(
            templateInfo: switchlessInfo,
            enableThinking: false,
            thinkingDepth: nil
        )
        #expect(kwargsOff["enable_thinking"] == nil)
        #expect(kwargsOff["reasoning_effort"] as? String == "none")

        let body = GGUFSubprocessProvider.buildChatCompletionBody(
            messages: [["role": "user", "content": "hi"]],
            effectiveSampling: SamplerSettings(),
            enableThinking: false,
            templateKwargs: kwargsOff
        )
        #expect(body["top_k"] as? Int == 0)
        #expect(body["min_p"] as? Double == 0.0)
        #expect(body["repeat_penalty"] as? Double == 1.0)
        #expect(body["presence_penalty"] as? Double == 0.0)
        #expect(body["reasoning_budget_tokens"] as? Int == 0)

        // 3. Live Darwin proc_pidinfo RSS reporting
        #if os(macOS)
        #expect(SubprocessLifecycleRegistry.residentMemoryMB(forPID: getpid()) > 0)
        #endif
    }

    #if canImport(MLXLMCommon)
    @Test("MLXSwiftProvider.sequenceCacheOffset ignores MambaCache zero offsets on hybrid models")
    func testSequenceCacheOffsetIgnoresMambaCache() {
        let mamba = MambaCache()
        let kv = KVCacheSimple()
        kv.offset = 42
        let kv2 = KVCacheSimple()
        kv2.offset = 38
        #expect(MLXSwiftProvider.sequenceCacheOffset([mamba, kv, kv2]) == 38)
        #expect(MLXSwiftProvider.sequenceCacheOffset([mamba]) == 0)
    }
    #endif
}
