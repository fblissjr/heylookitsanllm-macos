import Foundation
import HeylookCore

#if canImport(MLX)
import MLX
#endif

/// Canonical factory mapping an `EngineDescription` to its concrete `InferenceProvider` actor.
public enum ProviderFactory {
    public static func makeProvider(
        for description: EngineDescription,
        remoteBaseURL: URL = URL(string: "http://127.0.0.1:8000")!
    ) -> any InferenceProvider {
        switch description.provider {
        case .mlx:
            return MLXSwiftProvider(description: description)
        case .coreai:
            return CoreAIProvider(description: description)
        case .gguf:
            return GGUFSubprocessProvider(description: description)
        case .remote:
            let resolvedURL = URL(string: description.modelPath) ?? remoteBaseURL
            return RemoteHeylookProvider(baseURL: resolvedURL, description: description)
        }
    }
}

/// Multi-chunk holdback filter matching `stop_sequences` across arbitrary token boundaries.
/// Applied strictly to visible assistant content (`delta.text`), never to `<think>` reasoning text.
public struct StopSequenceFilter: Sendable {
    public let stopSequences: [String]
    private var pending: String = ""
    public private(set) var matchedStopSequence: String?

    public init(stopSequences: [String]) {
        self.stopSequences = stopSequences.filter { !$0.isEmpty }
    }

    public var isActive: Bool {
        !stopSequences.isEmpty
    }

    public mutating func feed(_ chunk: String) -> (emitted: String, matchedStop: String?) {
        guard !stopSequences.isEmpty else {
            return (chunk, nil)
        }
        if let matchedStopSequence {
            return ("", matchedStopSequence)
        }
        guard !chunk.isEmpty else {
            return ("", nil)
        }

        pending.append(chunk)

        var earliestRange: Range<String.Index>?
        var earliestStop: String?
        for stop in stopSequences {
            if let range = pending.range(of: stop) {
                if let currentEarliest = earliestRange {
                    if range.lowerBound < currentEarliest.lowerBound
                        || (range.lowerBound == currentEarliest.lowerBound && stop.count > (earliestStop?.count ?? 0)) {
                        earliestRange = range
                        earliestStop = stop
                    }
                } else {
                    earliestRange = range
                    earliestStop = stop
                }
            }
        }

        if let matchRange = earliestRange, let stop = earliestStop {
            let safePrefix = String(pending[..<matchRange.lowerBound])
            pending.removeAll(keepingCapacity: false)
            matchedStopSequence = stop
            return (safePrefix, stop)
        }

        var holdbackCount = 0
        for stop in stopSequences {
            let maxCheck = min(pending.count, stop.count - 1)
            guard maxCheck > holdbackCount else { continue }
            for k in stride(from: maxCheck, through: holdbackCount + 1, by: -1) {
                if pending.suffix(k) == stop.prefix(k) {
                    holdbackCount = k
                    break
                }
            }
        }

        if holdbackCount == 0 {
            let out = pending
            pending.removeAll(keepingCapacity: true)
            return (out, nil)
        }

        let emitCount = pending.count - holdbackCount
        guard emitCount > 0 else {
            return ("", nil)
        }

        let splitIdx = pending.index(pending.startIndex, offsetBy: emitCount)
        let emitted = String(pending[..<splitIdx])
        pending = String(pending[splitIdx...])
        return (emitted, nil)
    }

    public mutating func flush() -> String {
        guard matchedStopSequence == nil, !pending.isEmpty else {
            let empty = ""
            pending.removeAll(keepingCapacity: false)
            return empty
        }
        let out = pending
        pending.removeAll(keepingCapacity: false)
        return out
    }
}

/// Unified streaming token/telemetry events pushed by every concrete inference engine.
public enum ProviderStreamEvent: Sendable {
    case progress(processed: Int, total: Int)
    case rawToken(String)
    case splitReasoning(String)
    case splitContent(String)
    case cacheDetail(promptTokens: Int, cachedTokens: Int, outcome: CacheOutcome, cause: String?)
    case telemetry(
        promptTokens: Int? = nil,
        cachedTokens: Int? = nil,
        promptTPS: Double? = nil,
        generationTPS: Double? = nil,
        speculativeReport: SpeculativeReport? = nil
    )
}

/// Single canonical token-streaming state machine shared by `MLXSwiftProvider`, `CoreAIProvider`,
/// and `GGUFSubprocessProvider`. Centralizes immediate `RequestRegistry` cancellation,
/// `ReasoningParser` state transitions (`forceEndReasoning()`, `thinkingBudget`), `StripSpecials`,
/// multi-chunk `StopSequenceFilter`, prefill progress delivery, and `CacheReport` / `SpeculativeReport` assembly.
public enum StreamingPipeline {
    /// Computes steady-state post-prefill decode throughput (`(generatedTokens - 1) / seconds`).
    /// Token #1 is sampled during prefill (`prepare`), so 0 or 1 emitted tokens truthfully report `0.0`.
    public static func computeDecodeTokensPerSecond(
        generatedTokens: Int,
        postFirstTokenSeconds: TimeInterval
    ) -> Double {
        let decodeTokens = generatedTokens - 1
        guard decodeTokens > 0, postFirstTokenSeconds > 1e-5 else { return 0.0 }
        return Double(decodeTokens) / postFirstTokenSeconds
    }

    private static func livePeakMemoryGB(previous: Double = 0.0) -> Double {
        let rssGB = Double(HardwareMemoryMonitor.snapshot().processResidentMB) / 1024.0
        #if canImport(MLX)
        let mlxGB = Double(max(MLX.Memory.activeMemory, MLX.Memory.peakMemory)) / 1_073_741_824.0
        #else
        let mlxGB = 0.0
        #endif
        return max(previous, max(rssGB, mlxGB))
    }
    public static func transformEventStream(
        requestID: String,
        cacheReport: CacheReport,
        defaultSpeculativeReport: SpeculativeReport? = nil,
        startsInThinking: Bool = false,
        reasoningFormat: ReasoningFormat? = nil,
        thinkingEnabled: Bool = true,
        strippableSpecialTokens: [String]? = nil,
        stopSequences: [String] = [],
        maxTokens: Int? = nil,
        thinkingBudget: Int? = nil,
        computePlacement: ComputePlacement,
        registry: RequestRegistry,
        onProgress: (@Sendable (Int, Int) async -> Void)? = nil,
        onReasoningEndHook: (@Sendable () async -> Void)? = nil,
        onAbortHook: (@Sendable () async -> Void)? = nil,
        onComplete: (@Sendable (String) async -> Void)? = nil,
        producer: @escaping @Sendable (AsyncThrowingStream<ProviderStreamEvent, Error>.Continuation) async throws -> Void
    ) -> AsyncThrowingStream<GenerationChunk, Error> {
        final class ProducerTaskBox: @unchecked Sendable {
            private let lock = NSLock()
            private var task: Task<Void, Never>?
            func set(_ t: Task<Void, Never>) {
                lock.lock()
                task = t
                lock.unlock()
            }
            func cancel() {
                lock.lock()
                let t = task
                lock.unlock()
                t?.cancel()
            }
        }
        let producerBox = ProducerTaskBox()
        let capturedProgressSink = onProgress ?? PrefillProgressBridge.current

        let events = AsyncThrowingStream<ProviderStreamEvent, Error> { eventCont in
            let pTask = Task {
                do {
                    try await producer(eventCont)
                    eventCont.finish()
                } catch is CancellationError {
                    eventCont.finish()
                } catch let urlErr as URLError where urlErr.code == .cancelled {
                    eventCont.finish()
                } catch {
                    eventCont.finish(throwing: error)
                }
            }
            producerBox.set(pTask)
            eventCont.onTermination = { _ in
                pTask.cancel()
            }
        }

        registry.addCancelHandler(for: requestID) {
            producerBox.cancel()
            if let onAbortHook {
                Task { await onAbortHook() }
            }
        }

        return AsyncThrowingStream { continuation in
            let consumerTask = Task {
                var reasoningParser: ReasoningParser
                if let reasoningFormat {
                    reasoningParser = ReasoningParser(
                        format: reasoningFormat,
                        thinkingEnabled: thinkingEnabled,
                        startsInThinkingOverride: startsInThinking ? true : nil
                    )
                } else {
                    reasoningParser = ReasoningParser(startsInThinking: startsInThinking)
                }
                var stripSpecials = StripSpecials(
                    tokens: strippableSpecialTokens ?? StripSpecials.defaultSpecialTokens
                )
                var stopFilter = StopSequenceFilter(stopSequences: stopSequences)
                var generatedCount = 0
                var thinkingTokenCount = 0
                var contentTokenCount = 0
                var accumulatedVisibleText = ""
                var promptTokens = cacheReport.promptTokens
                var cachedTokens = cacheReport.cachedTokens
                var observedCacheOutcome = cacheReport.outcome
                var observedCacheCause = cacheReport.cause
                var sawObservedCache = false
                var promptTPS = 0.0
                var generationTPS = 0.0
                var observedSpecReport = defaultSpeculativeReport
                var firedReasoningEndHook = false
                var finalStopReason: StopReason = .endTurn
                var memGB = Self.livePeakMemoryGB()

                let startWall = Date.timeIntervalSinceReferenceDate
                var firstTokenWall: TimeInterval?
                var thinkingStartWall: TimeInterval?
                var thinkingEndWall: TimeInterval?
                var contentStartWall: TimeInterval?

                func recordTokenTiming(hasThinking: Bool, hasContent: Bool) {
                    let now = Date.timeIntervalSinceReferenceDate
                    if firstTokenWall == nil && (hasThinking || hasContent) {
                        firstTokenWall = now
                    }
                    if hasThinking {
                        if thinkingStartWall == nil { thinkingStartWall = now }
                        thinkingEndWall = now
                    }
                    if hasContent {
                        if contentStartWall == nil { contentStartWall = now }
                        if thinkingStartWall != nil && thinkingEndWall == nil {
                            thinkingEndWall = now
                        }
                    }
                }

                func buildTimingMetrics() -> (ttft: Double?, thinkDur: Double?, contentDur: Double?, genDur: Double, computedGenTPS: Double) {
                    let endWall = Date.timeIntervalSinceReferenceDate
                    let genDurMs = max(0.0, (endWall - startWall) * 1000.0)
                    let ttftMs = firstTokenWall.map { max(0.0, ($0 - startWall) * 1000.0) }
                    let thinkMs: Double? = if let ts = thinkingStartWall {
                        max(0.0, ((thinkingEndWall ?? contentStartWall ?? endWall) - ts) * 1000.0)
                    } else {
                        nil
                    }
                    let contentMs: Double? = if let cs = contentStartWall {
                        max(0.0, (endWall - cs) * 1000.0)
                    } else {
                        nil
                    }
                    let decodeTPS = firstTokenWall.map {
                        Self.computeDecodeTokensPerSecond(
                            generatedTokens: generatedCount,
                            postFirstTokenSeconds: endWall - $0
                        )
                    } ?? 0.0
                    return (ttftMs, thinkMs, contentMs, genDurMs, decodeTPS)
                }

                do {
                    streamLoop: for try await event in events {
                        let state = registry.state(for: requestID)
                        if state.isAborted || Task.isCancelled {
                            producerBox.cancel()
                            if let onAbortHook {
                                await onAbortHook()
                            }
                            let flushed = reasoningParser.finalize()
                            let rawTail = stripSpecials.feed(flushed.text) + stripSpecials.finalize()
                            let (filteredTail, _) = stopFilter.feed(rawTail)
                            let flushedStop = stopFilter.flush()
                            let cleanText = filteredTail + flushedStop
                            accumulatedVisibleText.append(cleanText)
                            memGB = Self.livePeakMemoryGB(previous: memGB)
                            let timings = buildTimingMetrics()
                            let resolvedCache = sawObservedCache
                                ? CacheReport(
                                    promptTokens: promptTokens,
                                    cachedTokens: cachedTokens,
                                    processedTokens: max(0, promptTokens - cachedTokens),
                                    outcome: observedCacheOutcome,
                                    cause: observedCacheOutcome == .reused ? nil : observedCacheCause
                                )
                                : cacheReport
                            continuation.yield(
                                GenerationChunk(
                                    text: cleanText,
                                    thinking: flushed.thinking,
                                    tokenCount: generatedCount,
                                    thinkingTokens: thinkingTokenCount,
                                    contentTokens: contentTokenCount,
                                    promptTokens: promptTokens,
                                    generationTPS: generationTPS > 0 ? generationTPS : timings.computedGenTPS,
                                    promptTPS: promptTPS,
                                    ttftMs: timings.ttft,
                                    thinkingDurationMs: timings.thinkDur,
                                    contentDurationMs: timings.contentDur,
                                    generationDurationMs: timings.genDur,
                                    peakMemoryGB: memGB,
                                    stopReason: .cancelled,
                                    cacheReport: resolvedCache,
                                    speculativeReport: observedSpecReport,
                                    activeComputePlacement: computePlacement
                                )
                            )
                            continuation.finish()
                            return
                        }

                        let budgetExceeded = if let budget = thinkingBudget, budget > 0 {
                            thinkingTokenCount >= budget && !reasoningParser.reasoningEndedForced
                        } else {
                            false
                        }

                        if state.isReasoningEndRequested || budgetExceeded {
                            if !firedReasoningEndHook {
                                firedReasoningEndHook = true
                                if let onReasoningEndHook {
                                    await onReasoningEndHook()
                                }
                            }
                            if !reasoningParser.reasoningEndedForced {
                                let forced = reasoningParser.forceEndReasoning()
                                let scrubbedForced = stripSpecials.feed(forced.text)
                                let (cleanForcedText, matched) = stopFilter.feed(scrubbedForced)
                                accumulatedVisibleText.append(cleanForcedText)
                                recordTokenTiming(hasThinking: !forced.thinking.isEmpty, hasContent: !cleanForcedText.isEmpty)
                                if !cleanForcedText.isEmpty || !forced.thinking.isEmpty {
                                    continuation.yield(
                                        GenerationChunk(
                                            text: cleanForcedText,
                                            thinking: forced.thinking,
                                            tokenCount: generatedCount,
                                            thinkingTokens: thinkingTokenCount,
                                            contentTokens: contentTokenCount,
                                            promptTokens: promptTokens,
                                            generationTPS: generationTPS,
                                            promptTPS: promptTPS,
                                            peakMemoryGB: memGB,
                                            activeComputePlacement: computePlacement
                                        )
                                    )
                                }
                                if matched != nil {
                                    finalStopReason = .stopSequence
                                    producerBox.cancel()
                                    break streamLoop
                                }
                            }
                        }

                        switch event {
                        case let .progress(processed, total):
                            if let capturedProgressSink, total > 0 {
                                await capturedProgressSink(max(0, processed), total)
                            }

                        case .rawToken(let rawTok):
                            generatedCount += 1
                            let delta = reasoningParser.feed(rawTok)
                            let scrubbedText = stripSpecials.feed(delta.text)
                            let (cleanText, matched) = stopFilter.feed(scrubbedText)
                            if !delta.thinking.isEmpty {
                                thinkingTokenCount += 1
                            }
                            if !cleanText.isEmpty || (!scrubbedText.isEmpty && matched == nil) {
                                contentTokenCount += 1
                            }
                            accumulatedVisibleText.append(cleanText)
                            recordTokenTiming(hasThinking: !delta.thinking.isEmpty, hasContent: !cleanText.isEmpty)
                            if !cleanText.isEmpty || !delta.thinking.isEmpty {
                                continuation.yield(
                                    GenerationChunk(
                                        text: cleanText,
                                        thinking: delta.thinking,
                                        tokenCount: generatedCount,
                                        thinkingTokens: thinkingTokenCount,
                                        contentTokens: contentTokenCount,
                                        promptTokens: promptTokens,
                                        generationTPS: generationTPS,
                                        promptTPS: promptTPS,
                                        peakMemoryGB: memGB,
                                        activeComputePlacement: computePlacement
                                    )
                                )
                            }
                            if matched != nil {
                                finalStopReason = .stopSequence
                                producerBox.cancel()
                                break streamLoop
                            }

                        case .splitReasoning(let thinkTok):
                            if reasoningParser.reasoningEndedForced {
                                continue
                            }
                            generatedCount += 1
                            if thinkingEnabled && !thinkTok.isEmpty {
                                thinkingTokenCount += 1
                                recordTokenTiming(hasThinking: true, hasContent: false)
                                continuation.yield(
                                    GenerationChunk(
                                        text: "",
                                        thinking: thinkTok,
                                        tokenCount: generatedCount,
                                        thinkingTokens: thinkingTokenCount,
                                        contentTokens: contentTokenCount,
                                        promptTokens: promptTokens,
                                        generationTPS: generationTPS,
                                        promptTPS: promptTPS,
                                        peakMemoryGB: memGB,
                                        activeComputePlacement: computePlacement
                                    )
                                )
                            }

                        case .splitContent(let contentTok):
                            generatedCount += 1
                            let scrubbedText = stripSpecials.feed(contentTok)
                            let (cleanText, matched) = stopFilter.feed(scrubbedText)
                            if !cleanText.isEmpty || (!scrubbedText.isEmpty && matched == nil) {
                                contentTokenCount += 1
                            }
                            accumulatedVisibleText.append(cleanText)
                            recordTokenTiming(hasThinking: false, hasContent: !cleanText.isEmpty)
                            if !cleanText.isEmpty {
                                continuation.yield(
                                    GenerationChunk(
                                        text: cleanText,
                                        thinking: "",
                                        tokenCount: generatedCount,
                                        thinkingTokens: thinkingTokenCount,
                                        contentTokens: contentTokenCount,
                                        promptTokens: promptTokens,
                                        generationTPS: generationTPS,
                                        promptTPS: promptTPS,
                                        peakMemoryGB: memGB,
                                        activeComputePlacement: computePlacement
                                    )
                                )
                            }
                            if matched != nil {
                                finalStopReason = .stopSequence
                                producerBox.cancel()
                                break streamLoop
                            }

                        case let .cacheDetail(pTok, cTok, outcome, cause):
                            promptTokens = pTok
                            cachedTokens = cTok
                            observedCacheOutcome = outcome
                            observedCacheCause = cause
                            sawObservedCache = true
                            memGB = Self.livePeakMemoryGB(previous: memGB)

                        case let .telemetry(pTok, cTok, pTPS, gTPS, spec):
                            if let pTok { promptTokens = pTok }
                            if let cTok {
                                cachedTokens = cTok
                                observedCacheOutcome = cTok > 0 ? .reused : .miss
                                if cTok > 0 { observedCacheCause = nil }
                                sawObservedCache = true
                            }
                            if let pTPS { promptTPS = pTPS }
                            if let gTPS { generationTPS = gTPS }
                            if let spec { observedSpecReport = spec }
                            memGB = Self.livePeakMemoryGB(previous: memGB)
                        }

                        if let limit = maxTokens, limit > 0, generatedCount >= limit {
                            finalStopReason = .maxTokens
                            producerBox.cancel()
                            break streamLoop
                        }
                    }

                    if registry.state(for: requestID).isAborted || Task.isCancelled {
                        finalStopReason = .cancelled
                    }

                    let tail = reasoningParser.finalize()
                    let rawTailText = stripSpecials.feed(tail.text) + stripSpecials.finalize()
                    let tailText: String
                    if finalStopReason == .stopSequence {
                        tailText = ""
                    } else {
                        let (filteredTail, matched) = stopFilter.feed(rawTailText)
                        if matched != nil {
                            finalStopReason = .stopSequence
                            tailText = filteredTail
                        } else {
                            tailText = filteredTail + stopFilter.flush()
                        }
                    }
                    accumulatedVisibleText.append(tailText)
                    if finalStopReason != .cancelled, let onComplete {
                        await onComplete(accumulatedVisibleText)
                    }
                    let finalCache: CacheReport = sawObservedCache
                        ? CacheReport(
                            promptTokens: promptTokens,
                            cachedTokens: cachedTokens,
                            processedTokens: max(0, promptTokens - cachedTokens),
                            outcome: observedCacheOutcome,
                            cause: observedCacheOutcome == .reused ? nil : observedCacheCause
                        )
                        : cacheReport
                    let timings = buildTimingMetrics()
                    memGB = Self.livePeakMemoryGB(previous: memGB)

                    continuation.yield(
                        GenerationChunk(
                            text: tailText,
                            thinking: finalStopReason == .stopSequence ? "" : tail.thinking,
                            tokenCount: generatedCount,
                            thinkingTokens: thinkingTokenCount,
                            contentTokens: contentTokenCount,
                            promptTokens: promptTokens,
                            generationTPS: generationTPS > 0 ? generationTPS : timings.computedGenTPS,
                            promptTPS: promptTPS,
                            ttftMs: timings.ttft,
                            thinkingDurationMs: timings.thinkDur,
                            contentDurationMs: timings.contentDur,
                            generationDurationMs: timings.genDur,
                            peakMemoryGB: memGB,
                            stopReason: finalStopReason,
                            cacheReport: finalCache,
                            speculativeReport: observedSpecReport,
                            activeComputePlacement: computePlacement
                        )
                    )
                    continuation.finish()
                } catch {
                    producerBox.cancel()
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in
                producerBox.cancel()
                consumerTask.cancel()
            }
        }
    }
}
