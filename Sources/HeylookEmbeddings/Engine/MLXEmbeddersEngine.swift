import Foundation
import HeylookCore

#if canImport(MLX) && canImport(MLXEmbedders) && canImport(MLXLMCommon) && canImport(Tokenizers)
import MLX
import MLXEmbedders
import MLXLMCommon
import Tokenizers

/// Generic MLX text `EmbeddingEngine` backed directly by upstream `MLXEmbedders.EmbedderModelFactory`
/// for non-`EmbeddingGemma2` embedding checkpoints (`bert`, `modernbert`, `nomic_bert`, `qwen3`, `gemma3`, `lfm2`).
public actor MLXEmbeddersEngine: EmbeddingEngine {
    public nonisolated let modelID: String
    public nonisolated let checkpointURL: URL
    public nonisolated var checkpointDirectoryURL: URL? { checkpointURL }
    public nonisolated let nativeDimensions: Int
    public nonisolated let supportedDimensions: [Int]

    private var container: EmbedderModelContainer?

    public init(checkpointURL: URL, modelID: String? = nil) {
        self.checkpointURL = checkpointURL
        self.modelID = modelID ?? checkpointURL.lastPathComponent
        let configDim = Self.readEmbeddingDimension(in: checkpointURL) ?? 768
        self.nativeDimensions = configDim
        self.supportedDimensions = [configDim]
    }

    public static func supportsCheckpoint(at checkpointURL: URL) -> Bool {
        let cfgURL = checkpointURL.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let mt = (json["model_type"] as? String)?.lowercased() else {
            return false
        }
        let supported: Set<String> = [
            "bert", "roberta", "xlm-roberta", "distilbert",
            "nomic_bert", "qwen3", "lfm2",
            "gemma3", "gemma3_text", "gemma3n", "modernbert",
        ]
        return supported.contains(mt)
    }

    private static func readEmbeddingDimension(in checkpointURL: URL) -> Int? {
        let cfgURL = checkpointURL.appendingPathComponent("config.json")
        guard let data = try? Data(contentsOf: cfgURL),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        if let d = json["hidden_size"] as? Int, d > 0 { return d }
        if let text = json["text_config"] as? [String: Any], let d = text["hidden_size"] as? Int, d > 0 {
            return d
        }
        return nil
    }

    private func ensureContainerLoaded() async throws -> EmbedderModelContainer {
        if let existing = container {
            return existing
        }
        let loaded = try await EmbedderModelFactory.shared.loadContainer(
            from: checkpointURL,
            using: HeylookTransformersTokenizerLoader()
        )
        self.container = loaded
        return loaded
    }

    public func unload() async {
        container = nil
    }

    public func embedBatch(
        _ inputs: [EmbeddingInput],
        dimensions: Int?
    ) async throws -> [EmbeddedOutput] {
        guard !inputs.isEmpty else { return [] }
        let targetDim = dimensions ?? nativeDimensions
        let loaded = try await ensureContainerLoaded()
        let texts = inputs.map { input in
            input.parts.compactMap { part -> String? in
                if case .text(let s) = part { return s }
                return nil
            }.joined(separator: "\n")
        }

        let results: [(vector: [Float], tokenCount: Int)] = try await loaded.perform { context in
            let encoded = texts.map { context.tokenizer.encode(text: $0, addSpecialTokens: true) }
            let maxLen = max(1, encoded.map(\.count).max() ?? 1)
            let padID = context.tokenizer.convertTokenToId("<pad>") ?? 0
            var rows: [Int32] = []
            var maskRows: [Float] = []
            rows.reserveCapacity(encoded.count * maxLen)
            maskRows.reserveCapacity(encoded.count * maxLen)
            for ids in encoded {
                let clamped = Array(ids.prefix(maxLen))
                rows.append(contentsOf: clamped.map(Int32.init))
                let padCount = maxLen - clamped.count
                if padCount > 0 {
                    rows.append(contentsOf: repeatElement(Int32(padID), count: padCount))
                }
                maskRows.append(contentsOf: repeatElement(1.0, count: clamped.count))
                if padCount > 0 {
                    maskRows.append(contentsOf: repeatElement(0.0, count: padCount))
                }
            }
            let inputIDs = MLXArray(rows, [encoded.count, maxLen])
            let attentionMask = MLXArray(maskRows, [encoded.count, maxLen])
            let output = context.model(
                inputIDs,
                positionIds: nil,
                tokenTypeIds: nil,
                attentionMask: attentionMask
            )
            let pooled = context.pooling(
                output,
                mask: attentionMask,
                normalize: true,
                applyLayerNorm: false
            )
            eval(pooled)
            return encoded.enumerated().map { idx, ids in
                let rawVec = pooled[idx].asArray(Float.self)
                let projected = Matryoshka.project(rawVec, dimensions: min(targetDim, rawVec.count))
                return (vector: projected, tokenCount: ids.count)
            }
        }

        return zip(inputs, results).map { input, res in
            EmbeddedOutput(
                vector: res.vector,
                inputTokens: res.tokenCount,
                promptName: input.promptName
            )
        }
    }
}
#endif
