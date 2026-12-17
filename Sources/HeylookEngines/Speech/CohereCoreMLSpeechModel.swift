import Accelerate
@preconcurrency import CoreML
import Foundation

/// Pure-Swift CoreML + Accelerate (ANE) inference engine for Cohere Transcribe 2.0 / 2.0 Nano
/// (`cohere_encoder.mlmodelc` + `cohere_decoder_cache_external_v3.mlmodelc` + `vocab.json`).
///
/// Matches the FluidInference CoreML contract:
/// - Encoder input: `input_features` `[1, 128, 3500]` Float32 (Slaney log-mel, 10 ms hop,
///   preemphasis 0.97, per-feature mean/std normalized over valid frames) + `feature_length` `[1]` Int32.
/// - Encoder output: `hidden_states` `[1, 438, 1024]` Float16.
/// - Decoder step: 4-layer GQA transformer with external static 256-slot Float16 KV cache
///   (`k_cache_0..3`, `v_cache_0..3`), `cross_attention_mask` `[1, 1, 1, 438]` Float16,
///   `attention_mask` `[1, 1, 1, 256]` Float16 -> `logits` `[1, 16384]` Float32.
public actor CohereCoreMLSpeechModel {
    public static let sampleRateHz: Int = 16_000
    public static let numMelBins: Int = 128
    public static let maxMelFrames: Int = 3_500
    public static let maxEncoderFrames: Int = 438
    public static let maxCacheSlots: Int = 256
    public static let vocabSize: Int = 16_384
    public static let eosTokenID: Int32 = 3
    public static let decoderStartTokenID: Int32 = 13_764

    private static let nFFT: Int = 512
    private static let winLength: Int = 400
    private static let hopLength: Int = 160
    private static let nFreqs: Int = 257
    private static let preemphasis: Float = 0.97
    private static let logZeroGuard: Float = 1.0 / 16_777_216.0  // 2^-24
    private static let normEps: Float = 1e-5
    public static let chunkSamples: Int = 20 * 16_000
    private static let splitSearchSamples: Int = 4 * 16_000
    private static let splitWindowSamples: Int = 1_600
    private static let minBisectSamples: Int = 6 * 16_000

    private static let languageTokenIDs: [String: Int32] = [
        "ar": 28,
        "de": 76,
        "el": 77,
        "en": 62,
        "es": 169,
        "fr": 69,
        "it": 97,
        "ja": 98,
        "ko": 110,
        "nl": 60,
        "pl": 148,
        "pt": 149,
        "vi": 194,
        "zh": 50,
    ]
    private static let unknownLanguageTokenID: Int32 = 21
    private static let verbatimTokenID: Int32 = 221
    private static let cleanTokenID: Int32 = 222

    private final class FFTSetupBox: @unchecked Sendable {
        let setup: FFTSetup
        init(log2n: vDSP_Length) throws {
            guard let s = vDSP_create_fftsetup(log2n, FFTRadix(kFFTRadix2)) else {
                throw LoadError.coreMLFailure("Failed to allocate vDSP radix-2 FFT setup (log2n=\(log2n))")
            }
            self.setup = s
        }
        deinit {
            vDSP_destroy_fftsetup(setup)
        }
    }

    private final class EncoderFeatureProvider: NSObject, MLFeatureProvider {
        let inputFeaturesValue: MLFeatureValue
        let featureLengthValue: MLFeatureValue
        let featureNames: Set<String> = ["input_features", "feature_length"]

        init(inputFeatures: MLMultiArray, featureLength: MLMultiArray) {
            self.inputFeaturesValue = MLFeatureValue(multiArray: inputFeatures)
            self.featureLengthValue = MLFeatureValue(multiArray: featureLength)
        }

        func featureValue(for featureName: String) -> MLFeatureValue? {
            switch featureName {
            case "input_features": return inputFeaturesValue
            case "feature_length": return featureLengthValue
            default: return nil
            }
        }
    }

    private final class DecoderFeatureProvider: NSObject, MLFeatureProvider {
        let inputIDValue: MLFeatureValue
        let positionIDValue: MLFeatureValue
        let encoderHiddenValue: MLFeatureValue
        let crossMaskValue: MLFeatureValue
        let selfMaskValue: MLFeatureValue
        var kValues: [MLFeatureValue]
        var vValues: [MLFeatureValue]
        let featureNames: Set<String>

        init(
            inputID: MLMultiArray,
            positionID: MLMultiArray,
            encoderHidden: MLMultiArray,
            crossMask: MLMultiArray,
            selfMask: MLMultiArray,
            kCaches: [MLMultiArray],
            vCaches: [MLMultiArray]
        ) {
            self.inputIDValue = MLFeatureValue(multiArray: inputID)
            self.positionIDValue = MLFeatureValue(multiArray: positionID)
            self.encoderHiddenValue = MLFeatureValue(multiArray: encoderHidden)
            self.crossMaskValue = MLFeatureValue(multiArray: crossMask)
            self.selfMaskValue = MLFeatureValue(multiArray: selfMask)
            self.kValues = kCaches.map { MLFeatureValue(multiArray: $0) }
            self.vValues = vCaches.map { MLFeatureValue(multiArray: $0) }
            var names: Set<String> = [
                "input_id",
                "position_id",
                "encoder_hidden_states",
                "cross_attention_mask",
                "attention_mask",
            ]
            for i in 0..<kCaches.count {
                names.insert("k_cache_\(i)")
                names.insert("v_cache_\(i)")
            }
            self.featureNames = names
        }

        func featureValue(for featureName: String) -> MLFeatureValue? {
            switch featureName {
            case "input_id": return inputIDValue
            case "position_id": return positionIDValue
            case "encoder_hidden_states": return encoderHiddenValue
            case "cross_attention_mask": return crossMaskValue
            case "attention_mask": return selfMaskValue
            case "k_cache_0": return kValues.count > 0 ? kValues[0] : nil
            case "v_cache_0": return vValues.count > 0 ? vValues[0] : nil
            case "k_cache_1": return kValues.count > 1 ? kValues[1] : nil
            case "v_cache_1": return vValues.count > 1 ? vValues[1] : nil
            case "k_cache_2": return kValues.count > 2 ? kValues[2] : nil
            case "v_cache_2": return vValues.count > 2 ? vValues[2] : nil
            case "k_cache_3": return kValues.count > 3 ? kValues[3] : nil
            case "v_cache_3": return vValues.count > 3 ? vValues[3] : nil
            default:
                if featureName.hasPrefix("k_cache_"), let idx = Int(featureName.dropFirst(8)), idx >= 0, idx < kValues.count {
                    return kValues[idx]
                }
                if featureName.hasPrefix("v_cache_"), let idx = Int(featureName.dropFirst(8)), idx >= 0, idx < vValues.count {
                    return vValues[idx]
                }
                return nil
            }
        }
    }

    private let encoderModel: MLModel
    private let decoderModel: MLModel
    private let vocabPieces: [String]
    private let numDecoderLayers: Int
    private let numKVHeads: Int
    private let headDim: Int
    private let stftWindow: [Float]
    private let melFilterbank: [Float]  // [128 * 257] row-major
    private let fftBox: FFTSetupBox

    // Pre-allocated reusable CoreML input tensors (actor-isolated: single active call at a time)
    private let inputFeaturesArr: MLMultiArray
    private let featureLengthArr: MLMultiArray
    private let encoderProvider: EncoderFeatureProvider
    private let crossMaskArr: MLMultiArray
    private let selfMaskArr: MLMultiArray
    private let inputIDArr: MLMultiArray
    private let positionIDArr: MLMultiArray
    private let zeroKCaches: [MLMultiArray]
    private let zeroVCaches: [MLMultiArray]
    private let kOutNames: [String]
    private let vOutNames: [String]

    public enum LoadError: Error, LocalizedError {
        case missingAsset(String)
        case invalidVocab(String)
        case coreMLFailure(String)

        public var errorDescription: String? {
            switch self {
            case .missingAsset(let msg), .invalidVocab(let msg), .coreMLFailure(let msg):
                return msg
            }
        }
    }

    public init(bundleURL: URL, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws {
        let fm = FileManager.default
        let canonicalBundleDir = bundleURL.resolvingSymlinksInPath()
        let canonicalBundlePrefix = canonicalBundleDir.path.hasSuffix("/")
            ? canonicalBundleDir.path
            : canonicalBundleDir.path + "/"

        func resolveContainedAsset(_ relativePath: String, label: String) throws -> URL {
            let trimmed = relativePath.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty,
                  !trimmed.hasPrefix("/"),
                  !trimmed.hasPrefix("~"),
                  !trimmed.split(separator: "/").contains("..") else {
                throw LoadError.missingAsset("Invalid \(label) asset path '\(relativePath)' outside bundle directory")
            }
            let candidate = canonicalBundleDir.appendingPathComponent(trimmed).resolvingSymlinksInPath()
            guard candidate.path.hasPrefix(canonicalBundlePrefix) else {
                throw LoadError.missingAsset("Asset path '\(relativePath)' escapes bundle directory")
            }
            return candidate
        }

        var encoderRel = "cohere_encoder.mlmodelc"
        var decoderRel = "cohere_decoder_cache_external_v3.mlmodelc"
        var vocabRel = "vocab.json"
        var layers = 4
        var kvHeads = 4
        var hDim = 128

        let rawMetaPath = canonicalBundleDir.appendingPathComponent("metadata.json").path
        var isDir: ObjCBool = false
        let metaExists = (try? fm.attributesOfItem(atPath: rawMetaPath)) != nil || fm.fileExists(atPath: rawMetaPath, isDirectory: &isDir)
        if metaExists {
            let metaURL = try resolveContainedAsset("metadata.json", label: "metadata")
            if let data = try? Data(contentsOf: metaURL),
               let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if let assets = json["assets"] as? [String: Any] {
                    if let e = assets["encoder"] as? String, !e.isEmpty { encoderRel = e }
                    if let d = assets["decoder_step"] as? String, !d.isEmpty { decoderRel = d }
                    if let v = assets["vocab"] as? String, !v.isEmpty { vocabRel = v }
                }
                if let cfg = json["config"] as? [String: Any],
                   let dec = cfg["decoder"] as? [String: Any] {
                    if let l = dec["num_layers"] as? Int {
                        guard (1...64).contains(l) else {
                            throw LoadError.coreMLFailure("metadata.json num_layers \(l) is outside supported range 1...64")
                        }
                        layers = l
                    }
                    if let h = dec["num_kv_heads"] as? Int {
                        guard (1...64).contains(h) else {
                            throw LoadError.coreMLFailure("metadata.json num_kv_heads \(h) is outside supported range 1...64")
                        }
                        kvHeads = h
                    }
                    if let d = dec["head_dim"] as? Int {
                        guard (1...1024).contains(d) else {
                            throw LoadError.coreMLFailure("metadata.json head_dim \(d) is outside supported range 1...1024")
                        }
                        hDim = d
                    }
                }
            }
        }

        let encoderURL = try resolveContainedAsset(encoderRel, label: "encoder")
        let decoderURL = try resolveContainedAsset(decoderRel, label: "decoder")
        let vocabURL = try resolveContainedAsset(vocabRel, label: "vocab")

        guard fm.fileExists(atPath: encoderURL.path) else {
            throw LoadError.missingAsset("Missing Cohere CoreML encoder at \(encoderURL.path)")
        }
        guard fm.fileExists(atPath: decoderURL.path) else {
            throw LoadError.missingAsset("Missing Cohere CoreML decoder at \(decoderURL.path)")
        }
        guard fm.fileExists(atPath: vocabURL.path) else {
            throw LoadError.missingAsset("Missing Cohere vocab.json at \(vocabURL.path)")
        }

        let vocabData = try Data(contentsOf: vocabURL)
        guard let rawVocab = try JSONSerialization.jsonObject(with: vocabData) as? [String: String] else {
            throw LoadError.invalidVocab("vocab.json at \(vocabURL.path) is not a string->string JSON map")
        }
        let maxAllowedVocabID = 262_144
        var maxID = Self.vocabSize - 1
        for key in rawVocab.keys {
            guard let id = Int(key), String(id) == key, id >= 0, id <= maxAllowedVocabID else {
                throw LoadError.invalidVocab("vocab.json at \(vocabURL.path) contains out-of-range token id '\(key)'")
            }
            if id > maxID {
                maxID = id
            }
        }
        var pieces = Array(repeating: "", count: max(Self.vocabSize, maxID + 1))
        for (k, v) in rawVocab {
            if let idx = Int(k), idx >= 0, idx < pieces.count {
                pieces[idx] = v
            }
        }

        let mlConfig = MLModelConfiguration()
        mlConfig.computeUnits = computeUnits
        self.encoderModel = try MLModel(contentsOf: encoderURL, configuration: mlConfig)
        self.decoderModel = try MLModel(contentsOf: decoderURL, configuration: mlConfig)
        self.vocabPieces = pieces
        self.numDecoderLayers = layers
        self.numKVHeads = kvHeads
        self.headDim = hDim
        self.stftWindow = Self.buildPaddedHannWindow()
        self.melFilterbank = Self.buildSlaneyMelFilterbank()

        self.fftBox = try FFTSetupBox(log2n: vDSP_Length(9))

        let inFeat = try MLMultiArray(
            shape: [1, NSNumber(value: Self.numMelBins), NSNumber(value: Self.maxMelFrames)],
            dataType: .float32
        )
        let featLen = try MLMultiArray(shape: [1], dataType: .int32)
        self.inputFeaturesArr = inFeat
        self.featureLengthArr = featLen
        self.encoderProvider = EncoderFeatureProvider(inputFeatures: inFeat, featureLength: featLen)
        self.crossMaskArr = try MLMultiArray(
            shape: [1, 1, 1, NSNumber(value: Self.maxEncoderFrames)],
            dataType: .float16
        )
        self.selfMaskArr = try MLMultiArray(
            shape: [1, 1, 1, NSNumber(value: Self.maxCacheSlots)],
            dataType: .float16
        )
        self.inputIDArr = try MLMultiArray(shape: [1, 1], dataType: .int32)
        self.positionIDArr = try MLMultiArray(shape: [1, 1], dataType: .int32)

        let cacheShape: [NSNumber] = [
            1,
            NSNumber(value: kvHeads),
            NSNumber(value: Self.maxCacheSlots),
            NSNumber(value: hDim),
        ]
        var initK: [MLMultiArray] = []
        var initV: [MLMultiArray] = []
        initK.reserveCapacity(layers)
        initV.reserveCapacity(layers)
        for _ in 0..<layers {
            let kArr = try MLMultiArray(shape: cacheShape, dataType: .float16)
            let vArr = try MLMultiArray(shape: cacheShape, dataType: .float16)
            Self.zeroFloat16Array(kArr)
            Self.zeroFloat16Array(vArr)
            initK.append(kArr)
            initV.append(vArr)
        }
        self.zeroKCaches = initK
        self.zeroVCaches = initV
        self.kOutNames = (0..<layers).map { "k_cache_\($0)_out" }
        self.vOutNames = (0..<layers).map { "v_cache_\($0)_out" }
    }

    /// Transcribe 16 kHz mono Float32 PCM samples on the Apple Neural Engine.
    public func transcribe(
        pcm: [Float],
        languageHint: String = "en",
        cleanTranscript: Bool = false,
        maxTokensPerChunk: Int = 250
    ) throws -> String {
        guard !pcm.isEmpty else { return "" }

        let normalizedLang = Self.normalizeLanguageCode(languageHint)
        let langTokenID = Self.languageTokenIDs[normalizedLang] ?? Self.unknownLanguageTokenID
        let modeTokenID = cleanTranscript ? Self.cleanTokenID : Self.verbatimTokenID
        let prompt: [Int32] = [
            Self.decoderStartTokenID,
            7,   // <|startofcontext|>
            4,   // <|startoftranscript|>
            5,   // <|pnc|>
            modeTokenID,
            langTokenID,
        ]

        let noSpace = normalizedLang == "ja" || normalizedLang == "zh"
        let separator = noSpace ? "" : " "
        let effectiveMaxTokens = max(1, min(maxTokensPerChunk, Self.maxCacheSlots - prompt.count))

        var chunkTexts: [String] = []
        var position = 0
        while position < pcm.count {
            try Task.checkCancellation()
            var end = min(position + Self.chunkSamples, pcm.count)
            if end < pcm.count {
                let searchStart = max(position + Self.splitWindowSamples, end - Self.splitSearchSamples)
                if searchStart + Self.splitWindowSamples < end {
                    end = Self.findLowestEnergySplit(
                        in: pcm,
                        searchStart: searchStart,
                        searchEnd: end,
                        windowSamples: Self.splitWindowSamples
                    )
                }
            }
            let text = try transcribeRange(
                pcm: pcm,
                range: position..<end,
                prompt: prompt,
                maxGeneratedTokens: effectiveMaxTokens,
                separator: separator
            )
            if !text.isEmpty {
                chunkTexts.append(text)
            }
            position = end
        }

        return chunkTexts.joined(separator: separator).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Find the midpoint of the lowest-energy `windowSamples` valley inside `searchStart..<searchEnd`.
    public static func findLowestEnergySplit(
        in pcm: [Float],
        searchStart: Int,
        searchEnd: Int,
        windowSamples: Int = 1_600
    ) -> Int {
        let clampedStart = max(0, min(searchStart, pcm.count))
        let clampedEnd = max(clampedStart, min(searchEnd, pcm.count))
        guard windowSamples > 0, clampedStart + windowSamples <= clampedEnd else {
            return clampedEnd
        }
        var bestSplit = clampedEnd
        var bestEnergy = Float.greatestFiniteMagnitude
        var idx = clampedStart
        pcm.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            while idx + windowSamples <= clampedEnd {
                var meanSq: Float = 0
                vDSP_measqv(base + idx, 1, &meanSq, vDSP_Length(windowSamples))
                if meanSq < bestEnergy {
                    bestEnergy = meanSq
                    bestSplit = idx + (windowSamples / 2)
                }
                idx += windowSamples
            }
        }
        return max(clampedStart + 1, min(bestSplit, clampedEnd))
    }

    private func transcribeRange(
        pcm: [Float],
        range: Range<Int>,
        prompt: [Int32],
        maxGeneratedTokens: Int,
        separator: String,
        depth: Int = 0
    ) throws -> String {
        let slice = Array(pcm[range])
        let (text, hitTokenCap) = try transcribeSingleWindow(
            samples: slice,
            prompt: prompt,
            maxGeneratedTokens: maxGeneratedTokens
        )
        // Safety net: if a long/dense window hit the 250-token KV cap without EOS, bisect
        // at the quietest valley in its middle third so the tail is never silently clipped.
        if hitTokenCap, maxGeneratedTokens >= 32, range.count >= Self.minBisectSamples, depth < 3 {
            let third = range.count / 3
            let midSplit = Self.findLowestEnergySplit(
                in: pcm,
                searchStart: range.lowerBound + third,
                searchEnd: range.upperBound - third,
                windowSamples: Self.splitWindowSamples
            )
            if midSplit > range.lowerBound + Self.splitWindowSamples,
               midSplit < range.upperBound - Self.splitWindowSamples {
                let left = try transcribeRange(
                    pcm: pcm,
                    range: range.lowerBound..<midSplit,
                    prompt: prompt,
                    maxGeneratedTokens: maxGeneratedTokens,
                    separator: separator,
                    depth: depth + 1
                )
                let right = try transcribeRange(
                    pcm: pcm,
                    range: midSplit..<range.upperBound,
                    prompt: prompt,
                    maxGeneratedTokens: maxGeneratedTokens,
                    separator: separator,
                    depth: depth + 1
                )
                if left.isEmpty { return right }
                if right.isEmpty { return left }
                return "\(left)\(separator)\(right)"
            }
        }
        return text
    }

    private func transcribeSingleWindow(
        samples: [Float],
        prompt: [Int32],
        maxGeneratedTokens: Int
    ) throws -> (text: String, hitTokenCap: Bool) {
        try Task.checkCancellation()
        let (melFlat, validMelFrames) = extractNormalizedLogMel(samples: samples)
        guard validMelFrames > 0 else { return ("", false) }

        // Pack mel [1, 128, 3500] Float32 into pre-allocated reusable encoder input tensor
        let melStride = inputFeaturesArr.strides[1].intValue
        let frameStride = inputFeaturesArr.strides[2].intValue
        let dstPtr = inputFeaturesArr.dataPointer.assumingMemoryBound(to: Float.self)
        let totalAllocated = Self.numMelBins * melStride
        memset(dstPtr, 0, totalAllocated * MemoryLayout<Float>.size)

        melFlat.withUnsafeBufferPointer { srcBuf in
            guard let srcBase = srcBuf.baseAddress else { return }
            if frameStride == 1 {
                for m in 0..<Self.numMelBins {
                    memcpy(
                        dstPtr + m * melStride,
                        srcBase + m * validMelFrames,
                        validMelFrames * MemoryLayout<Float>.size
                    )
                }
            } else {
                for m in 0..<Self.numMelBins {
                    let rowDst = dstPtr + m * melStride
                    let rowSrc = srcBase + m * validMelFrames
                    for t in 0..<validMelFrames {
                        rowDst[t * frameStride] = rowSrc[t]
                    }
                }
            }
        }

        featureLengthArr.dataPointer.assumingMemoryBound(to: Int32.self)[0] = Int32(validMelFrames)

        try Task.checkCancellation()
        let encOut = try encoderModel.prediction(from: encoderProvider)
        guard let encoderHidden = encOut.featureValue(for: "hidden_states")?.multiArrayValue else {
            throw LoadError.coreMLFailure("Cohere CoreML encoder did not return 'hidden_states'")
        }

        // Valid encoder frames after 3x stride-2 subsampling: floor((n - 1) / 2) + 1 applied 3 times
        var validEncFrames = validMelFrames
        for _ in 0..<3 {
            validEncFrames = ((validEncFrames - 1) / 2) + 1
        }
        validEncFrames = max(1, min(validEncFrames, Self.maxEncoderFrames))

        // Populate pre-allocated cross_attention_mask [1, 1, 1, 438] Float16
        let crossPtr = crossMaskArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let crossStep = crossMaskArr.strides[3].intValue
        let negInfMask = Float16(-10_000.0)
        for i in 0..<Self.maxEncoderFrames {
            crossPtr[i * crossStep] = i < validEncFrames ? Float16(0.0) : negInfMask
        }

        // Reset pre-allocated causal self-attention mask [1, 1, 1, 256] Float16 (updated O(1) per step)
        let selfPtr = selfMaskArr.dataPointer.assumingMemoryBound(to: Float16.self)
        let selfStep = selfMaskArr.strides[3].intValue
        for i in 0..<Self.maxCacheSlots {
            selfPtr[i * selfStep] = negInfMask
        }

        let inputIDPtr = inputIDArr.dataPointer.assumingMemoryBound(to: Int32.self)
        let positionIDPtr = positionIDArr.dataPointer.assumingMemoryBound(to: Int32.self)

        let decProvider = DecoderFeatureProvider(
            inputID: inputIDArr,
            positionID: positionIDArr,
            encoderHidden: encoderHidden,
            crossMask: crossMaskArr,
            selfMask: selfMaskArr,
            kCaches: zeroKCaches,
            vCaches: zeroVCaches
        )

        let totalSteps = min(Self.maxCacheSlots, prompt.count + maxGeneratedTokens)
        var currentToken = prompt[0]
        var generatedTokens: [Int] = []
        generatedTokens.reserveCapacity(64)

        var reachedEOS = false
        for step in 0..<totalSteps {
            try Task.checkCancellation()
            inputIDPtr[0] = currentToken
            positionIDPtr[0] = Int32(step)
            selfPtr[step * selfStep] = Float16(0.0)

            let decOut = try decoderModel.prediction(from: decProvider)

            for layer in 0..<numDecoderLayers {
                guard let nextKVal = decOut.featureValue(for: kOutNames[layer]),
                      let nextVVal = decOut.featureValue(for: vOutNames[layer]) else {
                    throw LoadError.coreMLFailure("Cohere CoreML decoder missing KV output for layer \(layer)")
                }
                decProvider.kValues[layer] = nextKVal
                decProvider.vValues[layer] = nextVVal
            }

            if step < prompt.count - 1 {
                currentToken = prompt[step + 1]
                continue
            }

            guard let logits = decOut.featureValue(for: "logits")?.multiArrayValue else {
                throw LoadError.coreMLFailure("Cohere CoreML decoder did not return 'logits'")
            }
            let nextToken = Self.argmaxFloat32(logits)
            if nextToken == Self.eosTokenID {
                reachedEOS = true
                break
            }
            generatedTokens.append(Int(nextToken))
            currentToken = nextToken
        }

        let hitTokenCap = !reachedEOS && generatedTokens.count >= maxGeneratedTokens
        return (decodeTokens(generatedTokens), hitTokenCap)
    }

    // MARK: - Mel-Spectrogram Frontend (CohereAudioFrontend / NeMo Slaney Parity)

    /// Computes `[128, validFrames]` row-major normalized log-mel features matching `CohereAudioFrontend`.
    public func extractNormalizedLogMel(samples: [Float]) -> (mel: [Float], validFrames: Int) {
        let count = samples.count
        guard count > 0 else { return ([], 0) }

        // Preemphasis: y[0] = x[0], y[n] = x[n] - 0.97 * x[n - 1]
        var pre = [Float](repeating: 0, count: count)
        pre[0] = samples[0]
        if count > 1 {
            var negAlpha = -Self.preemphasis
            samples.withUnsafeBufferPointer { sBuf in
                pre.withUnsafeMutableBufferPointer { pBuf in
                    guard let sBase = sBuf.baseAddress, let pBase = pBuf.baseAddress else { return }
                    // p[1...] = s[1...] + (-0.97) * s[0..<(count-1)]
                    vDSP_vsma(sBase, 1, &negAlpha, sBase + 1, 1, pBase + 1, 1, vDSP_Length(count - 1))
                }
            }
        }

        // Center-pad with nFFT / 2 = 256 zeros on both sides (pad_mode="constant")
        let pad = Self.nFFT / 2
        var padded = [Float](repeating: 0, count: count + 2 * pad)
        pre.withUnsafeBufferPointer { src in
            padded.withUnsafeMutableBufferPointer { dst in
                if let s = src.baseAddress, let d = dst.baseAddress {
                    memcpy(d + pad, s, count * MemoryLayout<Float>.size)
                }
            }
        }

        let rawFrames = 1 + (padded.count - Self.nFFT) / Self.hopLength
        let validFrames = min(count / Self.hopLength, min(rawFrames, Self.maxMelFrames))
        guard validFrames > 0 else { return ([], 0) }

        // Compute power spectrogram [nFreqs, validFrames] (257 x T, row-major)
        var powerT = [Float](repeating: 0, count: Self.nFreqs * validFrames)
        let halfN = Self.nFFT / 2
        var windowed = [Float](repeating: 0, count: Self.nFFT)
        var splitReal = [Float](repeating: 0, count: halfN)
        var splitImag = [Float](repeating: 0, count: halfN)

        padded.withUnsafeBufferPointer { padBuf in
            stftWindow.withUnsafeBufferPointer { winBuf in
                windowed.withUnsafeMutableBufferPointer { frameBuf in
                    splitReal.withUnsafeMutableBufferPointer { reBuf in
                        splitImag.withUnsafeMutableBufferPointer { imBuf in
                            powerT.withUnsafeMutableBufferPointer { powBuf in
                                guard let padBase = padBuf.baseAddress,
                                      let winBase = winBuf.baseAddress,
                                      let frameBase = frameBuf.baseAddress,
                                      let reBase = reBuf.baseAddress,
                                      let imBase = imBuf.baseAddress,
                                      let powBase = powBuf.baseAddress else { return }

                                var split = DSPSplitComplex(realp: reBase, imagp: imBase)
                                for t in 0..<validFrames {
                                    let offset = t * Self.hopLength
                                    vDSP_vmul(padBase + offset, 1, winBase, 1, frameBase, 1, vDSP_Length(Self.nFFT))
                                    frameBase.withMemoryRebound(to: DSPComplex.self, capacity: halfN) { cPtr in
                                        vDSP_ctoz(cPtr, 2, &split, 1, vDSP_Length(halfN))
                                    }
                                    vDSP_fft_zrip(fftBox.setup, &split, 1, vDSP_Length(9), FFTDirection(kFFTDirection_Forward))

                                    // vDSP_fft_zrip scales output by 2x -> power = 0.25 * (re^2 + im^2)
                                    let dc = reBase[0]
                                    let nyq = imBase[0]
                                    powBase[t] = 0.25 * dc * dc
                                    powBase[(Self.nFreqs - 1) * validFrames + t] = 0.25 * nyq * nyq
                                    for k in 1..<halfN {
                                        let r = reBase[k]
                                        let im = imBase[k]
                                        powBase[k * validFrames + t] = 0.25 * (r * r + im * im)
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Mel projection: [128, 257] x [257, validFrames] -> [128, validFrames]
        var mel = [Float](repeating: 0, count: Self.numMelBins * validFrames)
        vDSP_mmul(
            melFilterbank, 1,
            powerT, 1,
            &mel, 1,
            vDSP_Length(Self.numMelBins),
            vDSP_Length(validFrames),
            vDSP_Length(Self.nFreqs)
        )

        // log(mel + 2^-24) and per-feature mean/std normalization (Bessel-corrected variance)
        var guardEps = Self.logZeroGuard
        var totalElems = Int32(mel.count)
        let denom = validFrames > 1 ? Float(validFrames - 1) : 1.0
        mel.withUnsafeMutableBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            vDSP_vsadd(base, 1, &guardEps, base, 1, vDSP_Length(totalElems))
            vvlogf(base, base, &totalElems)
            for m in 0..<Self.numMelBins {
                let row = base + m * validFrames
                var mean: Float = 0
                vDSP_meanv(row, 1, &mean, vDSP_Length(validFrames))
                var negMean = -mean
                vDSP_vsadd(row, 1, &negMean, row, 1, vDSP_Length(validFrames))
                var std: Float = 0
                if validFrames > 1 {
                    var sumSq: Float = 0
                    vDSP_svesq(row, 1, &sumSq, vDSP_Length(validFrames))
                    std = sqrt(sumSq / denom)
                }
                var invScale = 1.0 / (std + Self.normEps)
                vDSP_vsmul(row, 1, &invScale, row, 1, vDSP_Length(validFrames))
            }
        }

        return (mel, validFrames)
    }

    // MARK: - Tokenizer & Helpers

    private func decodeTokens(_ tokenIDs: [Int]) -> String {
        var bytes: [UInt8] = []
        bytes.reserveCapacity(tokenIDs.count * 6)
        for tid in tokenIDs {
            guard tid >= 0, tid < vocabPieces.count else { continue }
            let piece = vocabPieces[tid]
            if piece.isEmpty || piece == "<pad>" || piece == "<unk>" { continue }
            if piece.hasPrefix("<|") && piece.hasSuffix("|>") { continue }
            if piece.count == 6, piece.hasPrefix("<0x"), piece.hasSuffix(">") {
                let hexStart = piece.index(piece.startIndex, offsetBy: 3)
                let hexEnd = piece.index(piece.endIndex, offsetBy: -1)
                if let byteVal = UInt8(piece[hexStart..<hexEnd], radix: 16) {
                    bytes.append(byteVal)
                    continue
                }
            }
            let normalized = piece.replacingOccurrences(of: "\u{2581}", with: " ")
            bytes.append(contentsOf: normalized.utf8)
        }
        return String(decoding: bytes, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public static func normalizeLanguageCode(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if trimmed.isEmpty || trimmed == "auto" { return "auto" }
        if let prefix = trimmed.split(whereSeparator: { $0 == "-" || $0 == "_" }).first {
            return String(prefix)
        }
        return trimmed
    }

    private static func buildPaddedHannWindow() -> [Float] {
        var out = [Float](repeating: 0, count: nFFT)
        let leftPad = (nFFT - winLength) / 2
        let denom = Double(winLength - 1)
        for n in 0..<winLength {
            out[leftPad + n] = Float(0.5 * (1.0 - cos(2.0 * Double.pi * Double(n) / denom)))
        }
        return out
    }

    private static func buildSlaneyMelFilterbank() -> [Float] {
        func hzToMel(_ freq: Double) -> Double {
            let fSp = 200.0 / 3.0
            let minLogHz = 1000.0
            let minLogMel = minLogHz / fSp
            let logStep = log(6.4) / 27.0
            if freq >= minLogHz {
                return minLogMel + log(freq / minLogHz) / logStep
            }
            return freq / fSp
        }

        func melToHz(_ mel: Double) -> Double {
            let fSp = 200.0 / 3.0
            let minLogHz = 1000.0
            let minLogMel = minLogHz / fSp
            let logStep = log(6.4) / 27.0
            if mel >= minLogMel {
                return minLogHz * exp(logStep * (mel - minLogMel))
            }
            return mel * fSp
        }

        let nyquist = Double(sampleRateHz) / 2.0
        let allFreqs = (0..<nFreqs).map { Double($0) * nyquist / Double(nFreqs - 1) }
        let mMin = hzToMel(0.0)
        let mMax = hzToMel(nyquist)
        let fPts = (0..<(numMelBins + 2)).map { i in
            melToHz(mMin + (mMax - mMin) * Double(i) / Double(numMelBins + 1))
        }

        var fb = [Float](repeating: 0, count: numMelBins * nFreqs)
        for m in 0..<numMelBins {
            let fLow = fPts[m]
            let fMid = fPts[m + 1]
            let fHigh = fPts[m + 2]
            let enorm = 2.0 / (fHigh - fLow)
            let leftDenom = fMid - fLow
            let rightDenom = fHigh - fMid
            for k in 0..<nFreqs {
                let f = allFreqs[k]
                let down = (f - fLow) / leftDenom
                let up = (fHigh - f) / rightDenom
                let w = max(0.0, min(down, up)) * enorm
                fb[m * nFreqs + k] = Float(w)
            }
        }
        return fb
    }

    private static func argmaxFloat32(_ array: MLMultiArray) -> Int32 {
        let count = array.count
        guard count > 0 else { return eosTokenID }
        let ptr = array.dataPointer.assumingMemoryBound(to: Float.self)
        let lastStride = array.strides.last?.intValue ?? 1
        if lastStride == 1 {
            var maxVal: Float = 0
            var maxIdx: vDSP_Length = 0
            vDSP_maxvi(ptr, 1, &maxVal, &maxIdx, vDSP_Length(count))
            return Int32(maxIdx)
        }
        var bestIdx = 0
        var bestVal = -Float.greatestFiniteMagnitude
        for i in 0..<count {
            let v = ptr[i * lastStride]
            if v > bestVal {
                bestVal = v
                bestIdx = i
            }
        }
        return Int32(bestIdx)
    }

    private static func zeroFloat16Array(_ array: MLMultiArray) {
        let total = array.shape.first.map { $0.intValue * (array.strides.first?.intValue ?? 1) } ?? array.count
        memset(array.dataPointer, 0, total * MemoryLayout<Float16>.size)
    }
}
