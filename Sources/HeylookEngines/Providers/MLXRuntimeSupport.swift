import CryptoKit
import Foundation
import HeylookCore

#if canImport(CoreImage)
import CoreImage
#endif

#if canImport(MLX) && canImport(MLXLMCommon) && canImport(MLXLLM) && canImport(Tokenizers)
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN
import Tokenizers

#if canImport(MLXVLM)
import MLXVLM
#endif

// MARK: - Pre-Rendered VLM Tokenizer Proxy

/// Bridges `HeylookConfig.renderPromptDetailed` (including `chat_template.heylook.jinja`, sidecar templates,
/// prior `thinking`, and open-turn continuation) into `MLXVLM` `UserInputProcessor` implementations so
/// both LLMs and VLMs honor identical template rendering while still executing native VLM image expansion.
final class PreRenderedVLMTokenizerProxy: MLXLMCommon.Tokenizer, @unchecked Sendable {
    private let base: any MLXLMCommon.Tokenizer
    private let preRenderedTokens: [Int]

    init(base: any MLXLMCommon.Tokenizer, preRenderedTokens: [Int]) {
        self.base = base
        self.preRenderedTokens = preRenderedTokens
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        base.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        base.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        base.convertTokenToId(token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        base.convertIdToToken(id)
    }

    func makeStreamingDetokenizer() -> any StreamingDetokenizer {
        base.makeStreamingDetokenizer()
    }

    var bosToken: String? { base.bosToken }
    var eosToken: String? { base.eosToken }
    var unknownToken: String? { base.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        preRenderedTokens
    }
}

// MARK: - LRU Vision Feature / Preprocessed Image Cache

struct CachedVisionImage: @unchecked Sendable {
    let key: String
    let resizedImage: CIImage
    let width: Int
    let height: Int
    var lastUsedAt: Date
    let approxBytes: Int
}

/// Bounded LRU cache of preprocessed VLM images keyed by `(SHA-256 of image bytes + processor geometry)`.
/// Ensures repeat multimodal turns skip CPU resize/color-space work and produce identical media salts
/// so `APCSnapshotCache` can reuse KV prefixes across matching image sets.
final class VisionFeatureCache: @unchecked Sendable {
    private let lock = NSLock()
    private let maxEntries: Int
    private let maxBytes: Int
    private var entries: [String: CachedVisionImage] = [:]
    private var order: [String] = []
    private(set) var hits: Int = 0
    private(set) var misses: Int = 0

    static func hardwareScaledLimits(
        snapshot: RAMFitMemorySnapshot = RAMFitCalculator.liveMemorySnapshot()
    ) -> (maxEntries: Int, maxBytes: Int) {
        let minBytes = 256 * 1024 * 1024
        let maxCeiling = 4 * 1024 * 1024 * 1024
        let shareBytes = Int(max(0, snapshot.workingSetGB) * 0.05 * 1_073_741_824.0)
        let bytes = min(maxCeiling, max(minBytes, shareBytes))
        let count = snapshot.workingSetGB >= 64.0 ? 64 : 16
        return (count, bytes)
    }

    init(maxEntries: Int? = nil, maxBytes: Int? = nil) {
        let defaults = Self.hardwareScaledLimits()
        self.maxEntries = max(1, maxEntries ?? defaults.maxEntries)
        self.maxBytes = max(64 * 1024 * 1024, maxBytes ?? defaults.maxBytes)
    }

    static func cacheKey(imageData: Data, geometryKey: String) -> String {
        let digest = SHA256.hash(data: imageData)
        let hex = digest.map { String(format: "%02x", $0) }.joined()
        return "\(hex):\(geometryKey)"
    }

    static func mediaSalt(forKeys keys: [String]) -> String {
        guard !keys.isEmpty else { return "" }
        return keys.joined(separator: "|")
    }

    func get(key: String) -> CachedVisionImage? {
        lock.lock()
        defer { lock.unlock() }
        guard var hit = entries[key] else {
            misses += 1
            return nil
        }
        hits += 1
        hit.lastUsedAt = Date()
        entries[key] = hit
        order.removeAll { $0 == key }
        order.append(key)
        return hit
    }

    func insert(key: String, resizedImage: CIImage, width: Int, height: Int) {
        lock.lock()
        defer { lock.unlock() }
        let bytes = max(1, width * height * 4)
        let entry = CachedVisionImage(
            key: key,
            resizedImage: resizedImage,
            width: width,
            height: height,
            lastUsedAt: Date(),
            approxBytes: bytes
        )
        entries[key] = entry
        order.removeAll { $0 == key }
        order.append(key)
        enforceBounds()
    }

    func clear() {
        lock.lock()
        defer { lock.unlock() }
        entries.removeAll()
        order.removeAll()
        hits = 0
        misses = 0
    }

    private func enforceBounds() {
        while order.count > maxEntries || totalBytes > maxBytes {
            guard let oldest = order.first else { break }
            order.removeFirst()
            entries.removeValue(forKey: oldest)
        }
    }

    private var totalBytes: Int {
        entries.values.reduce(0) { $0 + $1.approxBytes }
    }
}

// MARK: - Multi-Branch APC Snapshot Cache

struct APCSnapshotMatch: @unchecked Sendable {
    let caches: [any KVCache]?
    let state: LMOutput.State?
    let reusedPrefixTokens: Int
    let didTrim: Bool
    let missCause: String?
}

/// Multi-branch in-memory Automatic Prefix Cache (APC) modeled on `vlm_engine.py` (`APC_CHECKPOINT_ENTRIES = 16`).
/// Stores exact post-template `[Int]` token ID sequences paired with `mediaSalt` and copied `[any KVCache]`
/// snapshots at turn boundaries, system-prompt boundaries, and aligned checkpoints so multi-turn branching
/// and hybrid/SWA models reuse cached KV state without detokenize/re-encode drift or invalid SSM trims.
final class APCSnapshotCache: @unchecked Sendable {
    struct Entry: @unchecked Sendable {
        let id: UUID
        let tokenIDs: [Int]
        let mediaSalt: String
        let kvConfigKey: String
        let caches: [any KVCache]
        let state: LMOutput.State?
        var lastUsedAt: Date
        let isHybridOrSWA: Bool
    }

    private let lock = NSLock()
    private let maxEntries: Int
    private var entries: [Entry] = []
    private var evictedDueToMemory = false

    static func hardwareScaledDefaultMaxEntries(
        snapshot: RAMFitMemorySnapshot = RAMFitCalculator.liveMemorySnapshot()
    ) -> Int {
        if snapshot.workingSetGB >= 64.0 { return 64 }
        if snapshot.workingSetGB >= 32.0 { return 32 }
        return 16
    }

    init(maxEntries: Int? = nil) {
        self.maxEntries = max(1, maxEntries ?? Self.hardwareScaledDefaultMaxEntries())
    }

    var isEmpty: Bool {
        lock.lock()
        defer { lock.unlock() }
        return entries.isEmpty
    }

    func reset() {
        lock.lock()
        defer { lock.unlock() }
        entries.removeAll()
        evictedDueToMemory = false
    }

    func pruneForMemoryPressureIfNeeded(minHeadroomGB: Double = 2.0) {
        let mem = RAMFitCalculator.liveMemorySnapshot()
        lock.lock()
        defer { lock.unlock() }
        pruneUnlocked(mem: mem, minHeadroomGB: minHeadroomGB)
    }

    private func pruneUnlocked(mem: RAMFitMemorySnapshot, minHeadroomGB: Double = 2.0) {
        if mem.reclaimableGB < minHeadroomGB && !entries.isEmpty {
            let removeCount = max(1, entries.count / 2)
            let sorted = entries.sorted { $0.lastUsedAt < $1.lastUsedAt }
            let toRemove = Set(sorted.prefix(removeCount).map(\.id))
            entries.removeAll { toRemove.contains($0.id) }
            evictedDueToMemory = true
        }
    }

    func match(
        promptTokenIDs: [Int],
        mediaSalt: String,
        kvConfigKey: String = "default",
        isHybridOrSWA: Bool,
        allowsMediaPrefixMatch: Bool = false
    ) -> APCSnapshotMatch {
        let mem = RAMFitCalculator.liveMemorySnapshot()
        lock.lock()
        defer { lock.unlock() }
        pruneUnlocked(mem: mem)

        guard !entries.isEmpty else {
            let cause = evictedDueToMemory ? "memory" : "cold"
            evictedDueToMemory = false
            return APCSnapshotMatch(caches: nil, state: nil, reusedPrefixTokens: 0, didTrim: false, missCause: cause)
        }

        let promptLen = promptTokenIDs.count
        guard promptLen > 1 else {
            return APCSnapshotMatch(caches: nil, state: nil, reusedPrefixTokens: 0, didTrim: false, missCause: "cold")
        }

        // Filter candidates matching exact kvConfigKey and either exact mediaSalt or (when the model
        // implements PreparedInputSplitting) a non-empty `|`-delimited prefix of mediaSalt so different
        // image sets or KV quantization settings never alias each other's KV prefix.
        let kvMatchingEntries = entries.filter { $0.kvConfigKey == kvConfigKey }
        let matchingSaltEntries = kvMatchingEntries.filter { entry in
            entry.mediaSalt == mediaSalt
                || (allowsMediaPrefixMatch && !entry.mediaSalt.isEmpty && mediaSalt.hasPrefix(entry.mediaSalt + "|"))
        }
        guard !matchingSaltEntries.isEmpty else {
            let cause: String = (!mediaSalt.isEmpty || kvMatchingEntries.contains { !$0.mediaSalt.isEmpty })
                ? "new_image_set"
                : "history_diverged"
            return APCSnapshotMatch(caches: nil, state: nil, reusedPrefixTokens: 0, didTrim: false, missCause: cause)
        }

        var bestEntryIndex: Int?
        var bestCommon = 0
        var bestExactMedia = false
        var bestRequiresTrim = false

        for idx in matchingSaltEntries.indices {
            let entry = matchingSaltEntries[idx]
            let isExactMedia = (entry.mediaSalt == mediaSalt)
            let limit = min(entry.tokenIDs.count, promptLen - 1)
            guard limit > 0 else { continue }
            var common = 0
            while common < limit && entry.tokenIDs[common] == promptTokenIDs[common] {
                common += 1
            }
            guard common > 0 else { continue }

            let excess = entry.tokenIDs.count - common
            let canReuse: Bool
            let requiresTrim: Bool
            if excess == 0 {
                canReuse = true
                requiresTrim = false
            } else if !isHybridOrSWA && canTrimPromptCache(entry.caches, numTokens: excess) {
                canReuse = true
                requiresTrim = true
            } else if isHybridOrSWA && entry.caches.allSatisfy({ $0.maxTrimCount >= excess }) {
                canReuse = true
                requiresTrim = true
            } else {
                canReuse = false
                requiresTrim = false
            }
            if canReuse && (common > bestCommon || (common == bestCommon && isExactMedia && !bestExactMedia)) {
                bestCommon = common
                bestEntryIndex = idx
                bestExactMedia = isExactMedia
                bestRequiresTrim = requiresTrim
            }
        }

        guard let winnerIdx = bestEntryIndex, bestCommon > 0 else {
            let cause = evictedDueToMemory ? "memory" : "history_diverged"
            evictedDueToMemory = false
            return APCSnapshotMatch(caches: nil, state: nil, reusedPrefixTokens: 0, didTrim: false, missCause: cause)
        }

        let winner = matchingSaltEntries[winnerIdx]
        if let globalIdx = entries.firstIndex(where: { $0.id == winner.id }) {
            entries[globalIdx].lastUsedAt = Date()
        }

        let copied = winner.caches.map { $0.copy() }
        if bestRequiresTrim {
            let excess = winner.tokenIDs.count - bestCommon
            if excess > 0 {
                let trimmed = trimPromptCache(copied, numTokens: excess)
                if trimmed != excess {
                    return APCSnapshotMatch(caches: nil, state: nil, reusedPrefixTokens: 0, didTrim: false, missCause: "history_diverged")
                }
            }
        }
        return APCSnapshotMatch(
            caches: copied,
            state: winner.state,
            reusedPrefixTokens: bestCommon,
            didTrim: bestRequiresTrim,
            missCause: nil
        )
    }

    func recordSnapshot(
        tokenIDs: [Int],
        mediaSalt: String,
        kvConfigKey: String = "default",
        caches: [any KVCache],
        state: LMOutput.State?,
        isHybridOrSWA: Bool
    ) {
        guard !tokenIDs.isEmpty, !caches.isEmpty else { return }
        lock.lock()
        defer { lock.unlock() }
        // Deduplicate exact tokenIDs + mediaSalt + kvConfigKey branch.
        if let existingIdx = entries.firstIndex(where: {
            $0.tokenIDs == tokenIDs && $0.mediaSalt == mediaSalt && $0.kvConfigKey == kvConfigKey
        }) {
            entries.remove(at: existingIdx)
        }
        let copied = caches.map { $0.copy() }
        entries.append(
            Entry(
                id: UUID(),
                tokenIDs: tokenIDs,
                mediaSalt: mediaSalt,
                kvConfigKey: kvConfigKey,
                caches: copied,
                state: state,
                lastUsedAt: Date(),
                isHybridOrSWA: isHybridOrSWA
            )
        )
        while entries.count > maxEntries {
            if let oldestIdx = entries.indices.min(by: { entries[$0].lastUsedAt < entries[$1].lastUsedAt }) {
                entries.remove(at: oldestIdx)
            } else {
                break
            }
        }
    }
}

// MARK: - GPU Closing Thinking Token Injection Processor

/// Combines optional base `LogitProcessor` (repetition/presence penalties) with GPU-level closing
/// thinking token injection when either `RequestRegistry.requestReasoningEnd` OR `thinkingBudget`
/// fires mid-generation, forcing the model's closer sequence (`</think>` / `<channel|>`) on GPU.
struct ThinkingControlLogitProcessor: LogitProcessor {
    private enum Phase {
        case observing
        case forcingCloser(index: Int)
        case completed
    }

    private var base: LogitProcessor?
    private let requestID: String
    private let openTokenIDs: [Int]
    private let closeTokenIDs: [Int]
    private let thinkingBudget: Int?
    private var insideThinking: Bool
    private(set) var thinkingTokensSeen: Int = 0
    private var openMatchedPrefix: Int = 0
    private var closeMatchedPrefix: Int = 0
    private var phase: Phase = .observing

    init(
        base: LogitProcessor?,
        requestID: String,
        openTokenIDs: [Int],
        closeTokenIDs: [Int],
        thinkingEnabled: Bool,
        startsInThinking: Bool,
        thinkingBudget: Int?
    ) {
        self.base = base
        self.requestID = requestID
        self.thinkingBudget = thinkingEnabled ? thinkingBudget : nil
        self.insideThinking = thinkingEnabled && startsInThinking
        self.openTokenIDs = openTokenIDs
        self.closeTokenIDs = closeTokenIDs
    }

    init(
        base: LogitProcessor?,
        requestID: String,
        reasoningFormat: ReasoningFormat,
        thinkingEnabled: Bool,
        startsInThinking: Bool,
        thinkingBudget: Int?,
        tokenizer: any MLXLMCommon.Tokenizer
    ) {
        let (openIDs, closeIDs) = Self.encodeDelimiters(for: reasoningFormat, tokenizer: tokenizer)
        self.init(
            base: base,
            requestID: requestID,
            openTokenIDs: openIDs,
            closeTokenIDs: closeIDs,
            thinkingEnabled: thinkingEnabled,
            startsInThinking: startsInThinking,
            thinkingBudget: thinkingBudget
        )
    }

    static func encodeDelimiters(
        for reasoningFormat: ReasoningFormat,
        tokenizer: any MLXLMCommon.Tokenizer
    ) -> (open: [Int], close: [Int]) {
        switch reasoningFormat {
        case .tagPair(let open, let close, _):
            return (
                tokenizer.encode(text: open, addSpecialTokens: false),
                tokenizer.encode(text: close, addSpecialTokens: false)
            )
        case .gemmaChannel(let openPrefix, let closeTag):
            return (
                tokenizer.encode(text: openPrefix, addSpecialTokens: false),
                tokenizer.encode(text: closeTag, addSpecialTokens: false)
            )
        case .messageFrame:
            return (
                tokenizer.encode(text: "<|content_thinking|>", addSpecialTokens: false),
                tokenizer.encode(text: "<|end_message|>", addSpecialTokens: false)
            )
        case .harmonyChannel, .recipientChannel, .none:
            return ([], [])
        }
    }

    func copy() -> Self {
        var dup = self
        dup.base = base?.copy()
        return dup
    }

    mutating func prompt(_ prompt: MLXArray) {
        base?.prompt(prompt)
        let promptIDs = prompt.asArray(Int.self)
        for tok in promptIDs {
            advanceBoundary(tokenID: tok, countForBudget: false)
        }
        checkTriggers()
    }

    func process(logits: MLXArray) -> MLXArray {
        var effective = base?.process(logits: logits) ?? logits
        if case .forcingCloser(let index) = phase,
           index < closeTokenIDs.count {
            let targetID = closeTokenIDs[index]
            let vocab = effective.dim(-1)
            let vocabRange = MLXArray(Int32(0) ..< Int32(vocab))
            let allowedMask = vocabRange .== Int32(targetID)
            let masked = MLX.where(allowedMask, MLXArray(Float(0)), MLXArray(-Float.infinity))
            effective = broadcast(masked.asType(effective.dtype), to: effective.shape)
        }
        return effective
    }

    mutating func didSample(token: MLXArray) {
        base?.didSample(token: token)
        eval(token)
        let tokID = token.item(Int.self)
        advanceBoundary(tokenID: tokID, countForBudget: true)
        checkTriggers()
    }

    mutating func didEmit(token: Int) {
        base?.didEmit(token: token)
    }

    mutating func finalizeGeneration() {
        base?.finalizeGeneration()
    }

    private mutating func advanceBoundary(tokenID: Int, countForBudget: Bool) {
        if case .completed = phase { return }

        if case .forcingCloser(let index) = phase {
            let nextIndex = index + 1
            if nextIndex >= closeTokenIDs.count {
                insideThinking = false
                phase = .completed
            } else {
                phase = .forcingCloser(index: nextIndex)
            }
            return
        }

        if !insideThinking {
            if !openTokenIDs.isEmpty {
                if tokenID == openTokenIDs[openMatchedPrefix] {
                    openMatchedPrefix += 1
                    if openMatchedPrefix == openTokenIDs.count {
                        insideThinking = true
                        openMatchedPrefix = 0
                    }
                } else {
                    openMatchedPrefix = (tokenID == openTokenIDs[0]) ? 1 : 0
                }
            }
            return
        }

        if countForBudget {
            thinkingTokensSeen += 1
        }
        if !closeTokenIDs.isEmpty {
            if tokenID == closeTokenIDs[closeMatchedPrefix] {
                closeMatchedPrefix += 1
                if closeMatchedPrefix == closeTokenIDs.count {
                    insideThinking = false
                    closeMatchedPrefix = 0
                    phase = .completed
                }
            } else {
                closeMatchedPrefix = (tokenID == closeTokenIDs[0]) ? 1 : 0
            }
        }
    }

    private mutating func checkTriggers() {
        guard case .observing = phase, insideThinking, !closeTokenIDs.isEmpty else { return }
        let regState = RequestRegistry.shared.state(for: requestID)
        let budgetHit = thinkingBudget.map { $0 >= 0 && thinkingTokensSeen >= $0 } ?? false
        if regState.isReasoningEndRequested || budgetHit {
            // Skip any suffix already emitted as part of partial closer match
            let startIdx = min(closeMatchedPrefix, closeTokenIDs.count - 1)
            phase = .forcingCloser(index: startIdx)
        }
    }
}

#endif
