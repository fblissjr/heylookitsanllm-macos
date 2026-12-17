import Accelerate
@preconcurrency import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import PDFKit

#if os(macOS)
import CoreServices
#endif

/// Duration-scaled video window frame planner (`fps` default vs `content` novelty).
public enum WindowPlanner {
    public static let candidateFPS: Double = 4.0
    public static let suppressionRadius: Int = 1

    public struct PlannedWindow: Sendable, Equatable {
        public let start: Double
        public let end: Double
        public let selectedIndices: [Int]
        public let frameTimes: [Double]

        public init(start: Double, end: Double, selectedIndices: [Int], frameTimes: [Double]) {
            self.start = start
            self.end = end
            self.selectedIndices = selectedIndices
            self.frameTimes = frameTimes
        }
    }

    public static func pickFPS(
        times: [Double],
        lo: Double,
        hi: Double,
        fps: Double = 1.0,
        maxFrames: Int = 32
    ) -> [Int] {
        guard !times.isEmpty, fps > 0, hi > lo else { return [] }
        let inWindow = times.enumerated().compactMap { i, t in
            (t >= lo && t < hi) ? i : nil
        }
        let searchIndices = inWindow.isEmpty ? Array(times.indices) : inWindow
        let step = 1.0 / fps
        var chosen = Set<Int>()
        var t = lo
        var count = 0
        while t < hi && count < maxFrames {
            var bestIdx = searchIndices[0]
            var bestDist = Double.infinity
            for i in searchIndices {
                let d = abs(times[i] - t)
                if d < bestDist {
                    bestDist = d
                    bestIdx = i
                }
            }
            chosen.insert(bestIdx)
            t += step
            count += 1
        }
        return chosen.sorted()
    }

    public static func pickContent(
        thumbnails: [[Float]],
        times: [Double],
        lo: Double,
        hi: Double,
        fps: Double = 1.0,
        maxFrames: Int = 32
    ) -> [Int] {
        let inWindow = times.enumerated().compactMap { i, t in
            (t >= lo && t < hi && i < thumbnails.count) ? i : nil
        }
        guard !inWindow.isEmpty else { return [] }
        let budget = min(maxFrames, max(2, Int(ceil((hi - lo) * fps))))
        if inWindow.count <= budget {
            return inWindow
        }

        let anchorCount = max(1, budget / 2)
        var anchors = [Int]()
        if anchorCount == 1 {
            anchors = [0]
        } else {
            for k in 0..<anchorCount {
                let pos = Double(k) * Double(inWindow.count - 1) / Double(anchorCount - 1)
                anchors.append(Int(pos.rounded()))
            }
        }

        let pixelCount = thumbnails[inWindow[0]].count
        let referencePool = anchors.count >= 3 ? anchors.map { thumbnails[inWindow[$0]] } : inWindow.map { thumbnails[$0] }
        var background = [Float](repeating: 0, count: pixelCount)
        for p in 0..<pixelCount {
            var col = referencePool.map { $0[p] }
            col.sort()
            background[p] = col[col.count / 2]
        }

        var novelty = [(offset: Int, score: Float)]()
        novelty.reserveCapacity(inWindow.count)
        for (offset, globalIdx) in inWindow.enumerated() {
            let thumb = thumbnails[globalIdx]
            var diffSum: Float = 0
            for p in 0..<pixelCount {
                diffSum += abs(thumb[p] - background[p])
            }
            novelty.append((offset, diffSum / Float(max(1, pixelCount))))
        }
        novelty.sort { $0.score > $1.score }

        var chosen = Set(anchors)
        var blocked = Set<Int>()
        for item in novelty {
            if chosen.count >= budget { break }
            if chosen.contains(item.offset) || blocked.contains(item.offset) { continue }
            chosen.insert(item.offset)
            for r in (item.offset - suppressionRadius)...(item.offset + suppressionRadius) {
                blocked.insert(r)
            }
        }
        return chosen.sorted().map { inWindow[$0] }
    }

    /// Returns `[start, end)` window boundaries across `duration` stepping by `strideSeconds ?? windowSeconds`
    /// and terminating once a window reaches `duration`.
    public static func consecutiveRanges(
        duration: Double,
        windowSeconds: Double,
        strideSeconds: Double? = nil
    ) -> [(start: Double, end: Double)] {
        let effectiveStride = strideSeconds ?? windowSeconds
        guard duration > 0, windowSeconds > 0, effectiveStride > 0,
              duration.isFinite, windowSeconds.isFinite, effectiveStride.isFinite else { return [] }
        var ranges = [(start: Double, end: Double)]()
        var lo = 0.0
        while lo < duration - 1e-6 {
            let hi = min(lo + windowSeconds, duration)
            ranges.append((start: lo, end: hi))
            if hi >= duration - 1e-6 { break }
            lo += effectiveStride
        }
        return ranges
    }

    /// Computes frame timestamps sampled uniformly across the full `duration` (never truncated at `maxFrames / fps`),
    /// matching MLX-VLM `EmbeddingGemma2VideoProcessor.sampledIndices`.
    public static func uniformSampleTimes(
        duration: Double,
        nativeFPS: Double = 30.0,
        fps: Double = 1.0,
        maxFrames: Int = 32
    ) -> [Double] {
        guard duration > 0, nativeFPS > 0, fps > 0, maxFrames > 0 else { return [] }
        let frameCount = max(1, Int((duration * nativeFPS).rounded()))
        let stepFrames = nativeFPS / fps
        let candidateCount = max(1, Int(Double(frameCount) / nativeFPS * fps))
        let candidates = (0..<candidateCount).map { min(frameCount - 1, Int(Double($0) * stepFrames)) }
        let selected: [Int]
        if candidates.count > maxFrames {
            let linStep = Double(candidates.count - 1) / Double(max(maxFrames - 1, 1))
            selected = (0..<maxFrames).map { pos in
                pos > 0 && pos == maxFrames - 1
                    ? candidates[candidates.count - 1]
                    : candidates[Int(Double(pos) * linStep)]
            }
        } else {
            selected = candidates
        }
        var seen = Set<Int>()
        return selected.compactMap { frameIndex -> Double? in
            guard seen.insert(frameIndex).inserted else { return nil }
            return (Double(frameIndex) + 0.5) / nativeFPS
        }
    }

    public static func planWindows(
        times: [Double],
        duration: Double,
        windowSeconds: Double = 32.0,
        strideSeconds: Double? = nil,
        sampling: VideoWindowSampling = .fps,
        fps: Double = 1.0,
        maxFrames: Int = 32,
        thumbnails: [[Float]] = []
    ) -> [PlannedWindow] {
        guard sampling != .off, duration > 0, windowSeconds > 0 else { return [] }
        let stride = max(0.5, strideSeconds ?? windowSeconds)
        var out = [PlannedWindow]()
        var lo = 0.0
        while lo < duration - 1e-6 {
            let hi = min(lo + windowSeconds, duration)
            let sel: [Int]
            if sampling == .content && !thumbnails.isEmpty {
                sel = pickContent(thumbnails: thumbnails, times: times, lo: lo, hi: hi, fps: fps, maxFrames: maxFrames)
            } else {
                sel = pickFPS(times: times, lo: lo, hi: hi, fps: fps, maxFrames: maxFrames)
            }
            let filtered = sel.filter { times[$0] >= lo && times[$0] < hi }
            let finalSel = filtered.isEmpty ? sel : filtered
            if !finalSel.isEmpty {
                out.append(
                    PlannedWindow(
                        start: (lo * 1000).rounded() / 1000,
                        end: (hi * 1000).rounded() / 1000,
                        selectedIndices: finalSel,
                        frameTimes: finalSel.map { (times[$0] * 1000).rounded() / 1000 }
                    )
                )
            }
            if hi >= duration { break }
            lo += stride
        }
        return out
    }
}

/// Multimodal artifact processor (`AVFoundation`, `ImageIO`, `PDFKit`).
public enum ArtifactProcessor {
    public static let maxThumbnailEdge: Int = 240
    public static let audioSampleRate: Int = 16_000
    public static let audioWindowSeconds: Double = 30.0
    public static let audioStrideSeconds: Double = 15.0
    /// Hard upper bound on decoded mono audio samples (30 min @ 16 kHz) to prevent OOM / decompression bombs.
    public static let maxDecodedAudioSamples: Int = 16_000 * 60 * 30

    public struct VideoTrackMetadata: Sendable, Equatable {
        public let startSeconds: Double
        public let duration: Double
        public let nativeFPS: Double

        public init(startSeconds: Double, duration: Double, nativeFPS: Double) {
            self.startSeconds = startSeconds
            self.duration = duration
            self.nativeFPS = nativeFPS
        }
    }

    public struct VideoCandidateSet: Sendable {
        public let duration: Double
        public let times: [Double]
        public let thumbnails: [[Float]]

        public init(duration: Double, times: [Double], thumbnails: [[Float]]) {
            self.duration = duration
            self.times = times
            self.thumbnails = thumbnails
        }
    }

    public struct AudioWindowSlice: Sendable {
        public let start: Double
        public let end: Double
        public let samples: [Float]
        public let wavData: Data
        public let rmsEnergy: Float

        public init(start: Double, end: Double, samples: [Float], wavData: Data, rmsEnergy: Float) {
            self.start = start
            self.end = end
            self.samples = samples
            self.wavData = wavData
            self.rmsEnergy = rmsEnergy
        }
    }

    public struct DocumentChunkPlan: Sendable {
        public let span: ArtifactSpan
        public let text: String
        public let thumbnailJPEG: Data?

        public init(span: ArtifactSpan, text: String, thumbnailJPEG: Data? = nil) {
            self.span = span
            self.text = text
            self.thumbnailJPEG = thumbnailJPEG
        }
    }

    public static func makeThumbnailJPEG(
        for url: URL,
        kind: ArtifactKind,
        atSeconds: Double = 0.1
    ) async -> Data? {
        switch kind {
        case .image:
            guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
            let options: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: maxThumbnailEdge,
            ]
            guard let cgImage = CGImageSourceCreateThumbnailAtIndex(src, 0, options as CFDictionary) else {
                return nil
            }
            return encodeJPEG(cgImage)

        case .video:
            let asset = AVURLAsset(url: url)
            let generator = AVAssetImageGenerator(asset: asset)
            generator.appliesPreferredTrackTransform = true
            generator.maximumSize = CGSize(width: maxThumbnailEdge, height: maxThumbnailEdge)
            let time = CMTime(seconds: max(0, atSeconds), preferredTimescale: 600)
            guard let (cgImage, _) = try? await generator.image(at: time) else {
                return nil
            }
            return encodeJPEG(cgImage)

        case .document:
            guard url.pathExtension.lowercased() == "pdf",
                  let doc = PDFDocument(url: url),
                  let page = doc.page(at: 0)
            else { return nil }
            return renderPDFPageJPEG(page, maxEdge: maxThumbnailEdge)

        case .audio, .text, .code:
            return nil
        }
    }

    /// Inspects video track timing without decoding any video frames.
    public static func inspectVideoMetadata(for videoURL: URL) async throws -> VideoTrackMetadata? {
        let asset = AVURLAsset(url: videoURL)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            return nil
        }
        let (timeRange, nominalFPS) = try await track.load(.timeRange, .nominalFrameRate)
        let startSeconds = max(0, timeRange.start.seconds.isFinite ? timeRange.start.seconds : 0)
        let duration = max(0, timeRange.duration.seconds)
        let nativeFPS = Double(nominalFPS) > 0 ? Double(nominalFPS) : 30.0
        guard duration > 0 else { return nil }
        return VideoTrackMetadata(startSeconds: startSeconds, duration: duration, nativeFPS: nativeFPS)
    }

    /// Selects and decodes frames for a single `[lo, hi)` window, bounding memory to one window at a time
    /// instead of decoding the entire video upfront.
    public static func decodeVideoWindowFrames(
        for videoURL: URL,
        metadata: VideoTrackMetadata,
        lo: Double,
        hi: Double,
        sampling: VideoWindowSampling,
        fps: Double = 1.0,
        maxFrames: Int = 32,
        candidateFPS: Double = WindowPlanner.candidateFPS,
        thumbEdge: Int = 32
    ) async throws -> [(time: Double, image: CGImage)] {
        let clampedLo = max(0.0, lo)
        let clampedHi = min(metadata.duration, hi)
        guard clampedHi > clampedLo else { return [] }

        let rate = sampling == .content ? candidateFPS : max(fps, 0.1)
        let stepFrames = max(1, Int((metadata.nativeFPS / rate).rounded()))
        let startFrame = max(0, Int(floor(clampedLo * metadata.nativeFPS)))
        let endFrame = max(startFrame + 1, Int(ceil(clampedHi * metadata.nativeFPS)))

        var candidateTimes = [Double]()
        var queryCMTimes = [CMTime]()
        var frameIdx = startFrame
        while frameIdx < endFrame {
            let logicalTime = Double(frameIdx) / metadata.nativeFPS
            if logicalTime >= clampedLo && logicalTime < clampedHi {
                candidateTimes.append(logicalTime)
                let centerSeconds = metadata.startSeconds + (Double(frameIdx) + 0.5) / metadata.nativeFPS
                queryCMTimes.append(CMTime(seconds: centerSeconds, preferredTimescale: 90_000))
            }
            frameIdx += stepFrames
        }
        if candidateTimes.isEmpty {
            candidateTimes = [clampedLo]
            let centerSeconds = metadata.startSeconds + clampedLo + 0.5 / metadata.nativeFPS
            queryCMTimes = [CMTime(seconds: centerSeconds, preferredTimescale: 90_000)]
        }

        let selectedTimes: [Double]
        if sampling == .content {
            let asset = AVURLAsset(url: videoURL)
            let generator = AVAssetImageGenerator(asset: asset)
            generator.appliesPreferredTrackTransform = true
            generator.maximumSize = CGSize(width: thumbEdge * 2, height: thumbEdge * 2)
            generator.requestedTimeToleranceBefore = .zero
            generator.requestedTimeToleranceAfter = .zero

            var decodedTimes = [Double]()
            var thumbnails = [[Float]]()
            var idx = 0
            for await result in generator.images(for: queryCMTimes) {
                try Task.checkCancellation()
                let logicalTime = idx < candidateTimes.count ? candidateTimes[idx] : clampedLo
                idx += 1
                if case let .success(_, cgImage, _) = result {
                    decodedTimes.append((logicalTime * 1000).rounded() / 1000)
                    thumbnails.append(rasterizeRGBThumb(cgImage, edge: thumbEdge))
                }
            }
            let picked = WindowPlanner.pickContent(
                thumbnails: thumbnails,
                times: decodedTimes,
                lo: clampedLo,
                hi: clampedHi,
                fps: fps,
                maxFrames: maxFrames
            )
            selectedTimes = picked.map { decodedTimes[$0] }
        } else {
            let picked = WindowPlanner.pickFPS(
                times: candidateTimes,
                lo: clampedLo,
                hi: clampedHi,
                fps: fps,
                maxFrames: maxFrames
            )
            selectedTimes = picked.map { candidateTimes[$0] }
        }

        guard !selectedTimes.isEmpty else { return [] }
        return try await decodeVideoFrames(
            for: videoURL,
            at: selectedTimes,
            startOffsetSeconds: metadata.startSeconds
        )
    }

    public static func extractVideoCandidates(
        for videoURL: URL,
        sampling: VideoWindowSampling = .content,
        candidateFPS: Double = WindowPlanner.candidateFPS,
        thumbEdge: Int = 32,
        windowStart: Double? = nil,
        windowEnd: Double? = nil
    ) async throws -> VideoCandidateSet {
        guard let metadata = try await inspectVideoMetadata(for: videoURL) else {
            return VideoCandidateSet(duration: 0, times: [], thumbnails: [])
        }
        let lo = max(0.0, windowStart ?? 0.0)
        let hi = min(metadata.duration, windowEnd ?? metadata.duration)
        guard hi > lo else {
            return VideoCandidateSet(duration: metadata.duration, times: [], thumbnails: [])
        }

        let rate = sampling == .content ? candidateFPS : 1.0
        let stepFrames = max(1, Int((metadata.nativeFPS / rate).rounded()))
        let startFrame = max(0, Int(floor(lo * metadata.nativeFPS)))
        let endFrame = max(startFrame + 1, Int(ceil(hi * metadata.nativeFPS)))
        var candidateTimes = [Double]()
        var queryCMTimes = [CMTime]()
        var frameIdx = startFrame
        while frameIdx < endFrame {
            let logicalTime = Double(frameIdx) / metadata.nativeFPS
            if logicalTime >= lo && logicalTime < hi {
                candidateTimes.append(logicalTime)
                let centerSeconds = metadata.startSeconds + (Double(frameIdx) + 0.5) / metadata.nativeFPS
                queryCMTimes.append(CMTime(seconds: centerSeconds, preferredTimescale: 90_000))
            }
            frameIdx += stepFrames
        }
        if candidateTimes.isEmpty {
            candidateTimes = [lo]
            queryCMTimes = [CMTime(seconds: metadata.startSeconds + lo, preferredTimescale: 90_000)]
        }

        // Only decode thumbnails when a specific `[windowStart, windowEnd)` window is requested;
        // whole-video planning never decodes all frames upfront.
        guard sampling == .content, (windowStart != nil || windowEnd != nil) else {
            return VideoCandidateSet(duration: metadata.duration, times: candidateTimes, thumbnails: [])
        }

        let asset = AVURLAsset(url: videoURL)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: thumbEdge * 2, height: thumbEdge * 2)
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero

        var decodedTimes = [Double]()
        var thumbnails = [[Float]]()
        var idx = 0
        for await result in generator.images(for: queryCMTimes) {
            try Task.checkCancellation()
            let logicalTime = idx < candidateTimes.count ? candidateTimes[idx] : lo
            idx += 1
            if case let .success(_, cgImage, _) = result {
                decodedTimes.append((logicalTime * 1000).rounded() / 1000)
                thumbnails.append(rasterizeRGBThumb(cgImage, edge: thumbEdge))
            }
        }
        return VideoCandidateSet(duration: metadata.duration, times: decodedTimes, thumbnails: thumbnails)
    }

    public static func decodeVideoFrames(
        for videoURL: URL,
        at times: [Double],
        startOffsetSeconds: Double = 0.0
    ) async throws -> [(time: Double, image: CGImage)] {
        guard !times.isEmpty else { return [] }
        let asset = AVURLAsset(url: videoURL)
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero

        let cmTimes = times.map { CMTime(seconds: startOffsetSeconds + $0, preferredTimescale: 90_000) }
        var out = [(Double, CGImage)]()
        var idx = 0
        for await result in generator.images(for: cmTimes) {
            let logicalTime = idx < times.count ? times[idx] : 0.0
            idx += 1
            if case let .success(_, cgImage, _) = result {
                out.append((max(0, (logicalTime * 1000).rounded() / 1000), cgImage))
            }
        }
        return out
    }

    public static func extractAudioWindows(
        for url: URL,
        windowSeconds: Double = audioWindowSeconds,
        strideSeconds: Double = audioStrideSeconds,
        sampleRate: Int = audioSampleRate,
        minRMSEnergy: Float = 1e-4
    ) async throws -> (wholeWAV: Data?, duration: Double, windows: [AudioWindowSlice]) {
        let samples = try await decodeMonoPCM(for: url, sampleRate: sampleRate)
        guard !samples.isEmpty else { return (nil, 0, []) }
        let duration = Double(samples.count) / Double(sampleRate)
        let maxWholeSamples = min(samples.count, Int(windowSeconds * Double(sampleRate)))
        let wholeSlice = Array(samples.prefix(maxWholeSamples))
        var wholeRMS: Float = 0
        vDSP_rmsqv(wholeSlice, 1, &wholeRMS, vDSP_Length(wholeSlice.count))
        let wholeWAV = wholeRMS >= minRMSEnergy ? encodeWAV16Mono(samples: wholeSlice, sampleRate: sampleRate) : nil

        guard duration > windowSeconds else { return (wholeWAV, duration, []) }
        let winSamples = max(1, Int(windowSeconds * Double(sampleRate)))
        let stepSamples = max(1, Int(strideSeconds * Double(sampleRate)))
        var windows = [AudioWindowSlice]()
        var startSample = 0
        while startSample < samples.count {
            let endSample = min(samples.count, startSample + winSamples)
            let chunk = Array(samples[startSample..<endSample])
            var rms: Float = 0
            if !chunk.isEmpty {
                vDSP_rmsqv(chunk, 1, &rms, vDSP_Length(chunk.count))
            }
            let startSec = (Double(startSample) / Double(sampleRate) * 1000).rounded() / 1000
            let endSec = (Double(endSample) / Double(sampleRate) * 1000).rounded() / 1000
            if rms >= minRMSEnergy, chunk.count >= sampleRate / 2 {
                let wav = encodeWAV16Mono(samples: chunk, sampleRate: sampleRate)
                windows.append(
                    AudioWindowSlice(
                        start: startSec,
                        end: endSec,
                        samples: chunk,
                        wavData: wav,
                        rmsEnergy: rms
                    )
                )
            }
            if endSample >= samples.count { break }
            startSample += stepSamples
        }
        return (wholeWAV, duration, windows)
    }

    /// Maps a media kind + MIME type to a safe, allowlisted file extension (never caller-controlled paths).
    public static func fileExtension(forMediaKind kind: ArtifactKind, mimeType: String) -> String {
        let base = mimeType
            .split(separator: ";", maxSplits: 1)
            .first?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? ""
        switch base {
        case "image/jpeg", "image/jpg": return "jpg"
        case "image/png": return "png"
        case "image/webp": return "webp"
        case "image/gif": return "gif"
        case "image/heic": return "heic"
        case "image/heif": return "heif"
        case "image/tiff": return "tiff"
        case "audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave": return "wav"
        case "audio/mpeg", "audio/mp3": return "mp3"
        case "audio/mp4", "audio/m4a", "audio/x-m4a", "audio/aac": return "m4a"
        case "audio/flac", "audio/x-flac": return "flac"
        case "audio/aiff", "audio/x-aiff": return "aiff"
        case "audio/caf", "audio/x-caf": return "caf"
        case "audio/ogg", "audio/opus": return "ogg"
        case "audio/webm": return "webm"
        case "video/mp4": return "mp4"
        case "video/quicktime": return "mov"
        case "video/x-m4v": return "m4v"
        case "video/webm": return "webm"
        case "video/x-matroska": return "mkv"
        default:
            switch kind {
            case .image: return "jpg"
            case .audio: return "wav"
            case .video: return "mp4"
            default: return "bin"
            }
        }
    }

    /// Parses standard and streaming (`0xFFFFFFFF` RIFF/data chunk size) RIFF/WAVE containers in RAM
    /// by walking subchunks (`fmt `, `FLLR`, `JUNK`, `LIST`, `data`), downmixing to mono and resampling.
    public static func decodeRIFFChunksMonoPCM(
        from data: Data,
        targetSampleRate: Int = audioSampleRate
    ) -> [Float]? {
        guard data.count >= 12,
              String(decoding: data.prefix(4), as: UTF8.self) == "RIFF",
              String(decoding: data.subdata(in: 8..<12), as: UTF8.self) == "WAVE"
        else { return nil }

        func readUInt16LE(_ offset: Int) -> UInt16 {
            UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)
        }
        func readUInt32LE(_ offset: Int) -> UInt32 {
            UInt32(data[offset])
                | (UInt32(data[offset + 1]) << 8)
                | (UInt32(data[offset + 2]) << 16)
                | (UInt32(data[offset + 3]) << 24)
        }

        var audioFormat: UInt16 = 1
        var channels: Int = 1
        var srcSampleRate: Int = audioSampleRate
        var bitsPerSample: Int = 16
        var sawFmt = false
        var dataRange: Range<Int>?

        var cursor = 12
        while cursor + 8 <= data.count {
            let chunkID = String(decoding: data.subdata(in: cursor..<(cursor + 4)), as: UTF8.self)
            let rawChunkU32 = readUInt32LE(cursor + 4)
            let payloadStart = cursor + 8
            if chunkID == "data" {
                let clampedEnd: Int
                if rawChunkU32 == 0xFFFF_FFFF {
                    clampedEnd = data.count
                } else {
                    clampedEnd = min(data.count, payloadStart + Int(rawChunkU32))
                }
                dataRange = payloadStart..<clampedEnd
                break
            }
            if rawChunkU32 == 0xFFFF_FFFF {
                return nil
            }
            let rawChunkSize = Int(rawChunkU32)
            let clampedEnd = min(data.count, payloadStart + max(0, rawChunkSize))

            if chunkID == "fmt " && clampedEnd - payloadStart >= 16 {
                audioFormat = readUInt16LE(payloadStart)
                channels = Int(readUInt16LE(payloadStart + 2))
                srcSampleRate = Int(readUInt32LE(payloadStart + 4))
                bitsPerSample = Int(readUInt16LE(payloadStart + 14))
                if audioFormat == 0xFFFE && clampedEnd - payloadStart >= 26 {
                    audioFormat = readUInt16LE(payloadStart + 24)
                }
                sawFmt = true
            }

            let paddedSize = rawChunkSize + (rawChunkSize & 1)
            guard paddedSize >= 0, payloadStart + paddedSize > cursor else { break }
            cursor = payloadStart + paddedSize
        }

        guard sawFmt, let resolvedRange = dataRange else {
            return nil
        }

        guard (1...16).contains(channels),
              bitsPerSample == 8 || bitsPerSample == 16 || bitsPerSample == 24 || bitsPerSample == 32,
              (1_000...384_000).contains(srcSampleRate) else {
            return nil
        }

        let bytesPerSample = bitsPerSample / 8
        let frameStride = bytesPerSample * channels
        guard frameStride > 0 else { return nil }
        let frameCount = resolvedRange.count / frameStride
        guard frameCount > 0 else { return [] }
        guard audioFormat == 1 || (audioFormat == 3 && bitsPerSample == 32) else { return nil }

        let maxRawFrames = Self.maxDecodedAudioSamples * 4
        let clampedTargetRate = max(1_000, targetSampleRate)
        let estOutFrames = Double(frameCount) * Double(clampedTargetRate) / Double(srcSampleRate)
        guard frameCount <= maxRawFrames,
              estOutFrames.isFinite,
              estOutFrames <= Double(Self.maxDecodedAudioSamples) else {
            return nil
        }

        var mono = [Float]()
        mono.reserveCapacity(frameCount)
        for frame in 0..<frameCount {
            let frameBase = resolvedRange.lowerBound + frame * frameStride
            var accum: Float = 0
            for ch in 0..<channels {
                let off = frameBase + ch * bytesPerSample
                let sample: Float
                if audioFormat == 3 && bytesPerSample == 4 {
                    sample = Float(bitPattern: readUInt32LE(off))
                } else if bytesPerSample == 1 {
                    sample = (Float(data[off]) - 128.0) / 128.0
                } else if bytesPerSample == 2 {
                    sample = Float(Int16(bitPattern: readUInt16LE(off))) / 32768.0
                } else if bytesPerSample == 3 {
                    let b0 = Int32(data[off])
                    let b1 = Int32(data[off + 1]) << 8
                    let b2 = Int32(Int8(bitPattern: data[off + 2])) << 16
                    sample = Float(b0 | b1 | b2) / 8_388_608.0
                } else if bytesPerSample == 4 {
                    sample = Float(Int32(bitPattern: readUInt32LE(off))) / 2_147_483_648.0
                } else {
                    sample = 0
                }
                guard sample.isFinite else { return nil }
                accum += sample
            }
            mono.append(accum / Float(channels))
        }

        let out: [Float]
        if abs(Double(srcSampleRate - targetSampleRate)) < 0.5 {
            out = mono
        } else {
            out = resampleMonoFloatPCM(
                samples: mono,
                sourceSampleRate: Double(srcSampleRate),
                targetSampleRate: Double(max(1_000, targetSampleRate))
            )
        }
        return out.allSatisfy(\.isFinite) ? out : nil
    }

    /// Decodes raw audio bytes into resampled mono `Float32` PCM (`16 kHz` default), parsing RIFF/WAVE
    /// (including `0xFFFFFFFF` streaming WAVs) directly in RAM before falling back to a MIME-typed temp file.
    public static func decodeMonoPCM(
        from data: Data,
        mimeType: String? = nil,
        sampleRate: Int = audioSampleRate
    ) async throws -> [Float] {
        guard !data.isEmpty else { return [] }
        if let riff = decodeRIFFChunksMonoPCM(from: data, targetSampleRate: sampleRate), !riff.isEmpty {
            return riff
        }
        let ext = fileExtension(forMediaKind: .audio, mimeType: mimeType ?? "audio/wav")
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("heylook-audio-\(UUID().uuidString).\(ext)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        try data.write(to: tmp, options: .atomic)
        return try await decodeMonoPCM(for: tmp, sampleRate: sampleRate)
    }

    public static func decodeMonoPCM(for url: URL, sampleRate: Int = audioSampleRate) async throws -> [Float] {
        let targetRate = Double(max(1000, sampleRate))

        // 1. Try AVAudioFile first (WAV, AIFF, CAF, MP3, M4A, FLAC), downmixing to mono and resampling to `sampleRate`.
        if let audioFile = try? AVAudioFile(forReading: url) {
            let srcFormat = audioFile.processingFormat
            let rawLength = audioFile.length
            let channels = Int(srcFormat.channelCount)
            let maxRawFrames = Int64(min(UInt32.max, UInt32(Self.maxDecodedAudioSamples * 4)))
            if rawLength > 0,
               (1...16).contains(channels),
               srcFormat.sampleRate >= 1_000,
               srcFormat.sampleRate <= 384_000 {
                let maxSourceFramesForCap = max(
                    1,
                    min(
                        maxRawFrames,
                        Int64((Double(Self.maxDecodedAudioSamples) * srcFormat.sampleRate / targetRate).rounded(.down))
                    )
                )
                let framesToRead = min(rawLength, maxSourceFramesForCap)
                let frameCount = AVAudioFrameCount(framesToRead)
                if let srcBuffer = AVAudioPCMBuffer(pcmFormat: srcFormat, frameCapacity: frameCount) {
                    try? audioFile.read(into: srcBuffer, frameCount: frameCount)
                    let readFrames = Int(srcBuffer.frameLength)
                    if readFrames > 0, let channelData = srcBuffer.floatChannelData {
                        var monoSource = [Float](repeating: 0, count: readFrames)
                        if channels == 1 {
                            monoSource = Array(UnsafeBufferPointer(start: channelData[0], count: readFrames))
                        } else {
                            for ch in 0..<channels {
                                vDSP_vadd(monoSource, 1, channelData[ch], 1, &monoSource, 1, vDSP_Length(readFrames))
                            }
                            var invCh = 1.0 / Float(channels)
                            vDSP_vsmul(monoSource, 1, &invCh, &monoSource, 1, vDSP_Length(readFrames))
                        }
                        guard monoSource.allSatisfy(\.isFinite) else { return [] }

                        if abs(srcFormat.sampleRate - targetRate) < 0.5 {
                            return monoSource.count <= Self.maxDecodedAudioSamples
                                ? monoSource
                                : Array(monoSource.prefix(Self.maxDecodedAudioSamples))
                        }
                        let resampled = resampleMonoFloatPCM(
                            samples: monoSource,
                            sourceSampleRate: srcFormat.sampleRate,
                            targetSampleRate: targetRate
                        )
                        return resampled.allSatisfy(\.isFinite) ? resampled : []
                    }
                }
            }
        }

        // 1b. Handle streaming RIFF/WAVE files (`0xFFFFFFFF` sizes) or non-standard WAV chunks AVAudioFile declines.
        if let rawData = try? Data(contentsOf: url, options: .mappedIfSafe),
           let riffSamples = decodeRIFFChunksMonoPCM(from: rawData, targetSampleRate: sampleRate),
           !riffSamples.isEmpty {
            return riffSamples
        }

        // 2. Fallback to AVAssetReaderTrackOutput for video containers (.mp4, .mov, .m4v) with audio soundtracks.
        let asset = AVURLAsset(url: url)
        guard let audioTrack = try? await asset.loadTracks(withMediaType: .audio).first,
              let reader = try? AVAssetReader(asset: asset)
        else {
            return []
        }

        let outputSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: targetRate,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false,
        ]
        let trackOutput = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: outputSettings)
        let sampleProvider = reader.outputProvider(for: trackOutput)
        guard (try? reader.start()) != nil else { return [] }
        defer { reader.cancelReading() }

        var decoded = [Float]()
        do {
            while let readySampleBuffer = try await sampleProvider.next() {
                try Task.checkCancellation()
                if decoded.count >= Self.maxDecodedAudioSamples {
                    break
                }
                readySampleBuffer.withUnsafeSampleBuffer { sampleBuffer in
                    if let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) {
                        let byteLen = CMBlockBufferGetDataLength(blockBuffer)
                        if byteLen >= MemoryLayout<Float>.size {
                            var rawBytes = [UInt8](repeating: 0, count: byteLen)
                            let copyStatus = CMBlockBufferCopyDataBytes(
                                blockBuffer,
                                atOffset: 0,
                                dataLength: byteLen,
                                destination: &rawBytes
                            )
                            if copyStatus == kCMBlockBufferNoErr {
                                let remaining = max(0, Self.maxDecodedAudioSamples - decoded.count)
                                let sampleCount = min(byteLen / MemoryLayout<Float>.size, remaining)
                                rawBytes.withUnsafeBytes { rawPtr in
                                    if let fPtr = rawPtr.baseAddress?.assumingMemoryBound(to: Float.self) {
                                        decoded.append(contentsOf: UnsafeBufferPointer(start: fPtr, count: sampleCount))
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            // End of stream or unreadable tail
        }
        return decoded.allSatisfy(\.isFinite) ? decoded : []
    }

    /// Resamples mono Float32 PCM from `sourceSampleRate` to `targetSampleRate` via `AVAudioConverter`
    /// (with a `vDSP_vlint` linear-interpolation fallback if `AVAudioConverter` declines an exotic rate).
    public static func resampleMonoFloatPCM(
        samples: [Float],
        sourceSampleRate: Double,
        targetSampleRate: Double
    ) -> [Float] {
        guard !samples.isEmpty, sourceSampleRate > 0, targetSampleRate > 0 else { return [] }
        guard samples.count <= Self.maxDecodedAudioSamples * 4 else { return [] }
        if abs(sourceSampleRate - targetSampleRate) < 0.5 {
            return samples.count <= Self.maxDecodedAudioSamples
                ? samples
                : Array(samples.prefix(Self.maxDecodedAudioSamples))
        }

        let estDouble = (Double(samples.count) * targetSampleRate / sourceSampleRate).rounded()
        guard estDouble.isFinite, estDouble > 0, estDouble <= Double(Self.maxDecodedAudioSamples) else {
            return []
        }
        let outCountEst = max(1, Int(estDouble))
        if samples.count == 1 {
            return [Float](repeating: samples[0], count: outCountEst)
        }
        let chunkCapacity = AVAudioFrameCount(min(max(outCountEst + 64, 4096), 262_144))
        if let srcFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sourceSampleRate, channels: 1, interleaved: false),
           let dstFmt = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: targetSampleRate, channels: 1, interleaved: false),
           let converter = AVAudioConverter(from: srcFmt, to: dstFmt),
           let inBuf = AVAudioPCMBuffer(pcmFormat: srcFmt, frameCapacity: AVAudioFrameCount(samples.count)),
           let outBuf = AVAudioPCMBuffer(pcmFormat: dstFmt, frameCapacity: chunkCapacity) {
            inBuf.frameLength = AVAudioFrameCount(samples.count)
            if let dstPtr = inBuf.floatChannelData?[0] {
                samples.withUnsafeBufferPointer { srcPtr in
                    dstPtr.update(from: srcPtr.baseAddress!, count: samples.count)
                }
            }
            final class FeedState: @unchecked Sendable {
                var didSupply = false
            }
            let feedState = FeedState()
            var converted: [Float] = []
            converted.reserveCapacity(outCountEst + 64)
            var convError: NSError?
            var conversionSucceeded = true
            while true {
                outBuf.frameLength = 0
                let status = converter.convert(to: outBuf, error: &convError) { _, outStatus in
                    if feedState.didSupply {
                        outStatus.pointee = .endOfStream
                        return nil
                    }
                    feedState.didSupply = true
                    outStatus.pointee = .haveData
                    return inBuf
                }
                if convError != nil || status == .error {
                    conversionSucceeded = false
                    break
                }
                if outBuf.frameLength > 0, let outPtr = outBuf.floatChannelData?[0] {
                    converted.append(contentsOf: UnsafeBufferPointer(start: outPtr, count: Int(outBuf.frameLength)))
                }
                if status == .endOfStream || (status == .inputRanDry && feedState.didSupply) || outBuf.frameLength == 0 {
                    break
                }
            }
            if conversionSucceeded && !converted.isEmpty {
                return converted
            }
        }

        // Exact Double-indexed linear interpolation fallback (avoids vDSP_vlint OOB at last index and Float precision > 2^24)
        let ratio = sourceSampleRate / targetSampleRate
        let lastIdx = samples.count - 1
        var resampled = [Float](repeating: 0, count: outCountEst)
        for i in 0..<outCountEst {
            let pos = Double(i) * ratio
            if pos >= Double(lastIdx) {
                resampled[i] = samples[lastIdx]
            } else if pos <= 0 {
                resampled[i] = samples[0]
            } else {
                let idx = Int(pos)
                let frac = Float(pos - Double(idx))
                let s0 = samples[idx]
                let s1 = samples[idx + 1]
                resampled[i] = s0 + frac * (s1 - s0)
            }
        }
        return resampled
    }

    public static func encodeWAV16Mono(samples: [Float], sampleRate: Int = audioSampleRate) -> Data {
        let numSamples = samples.count
        let dataBytes = UInt32(numSamples * 2)
        let riffChunkSize = 36 + dataBytes
        let byteRate = UInt32(sampleRate * 2)
        let blockAlign: UInt16 = 2
        let bitsPerSample: UInt16 = 16

        var data = Data()
        data.reserveCapacity(44 + Int(dataBytes))
        data.append(contentsOf: "RIFF".utf8)
        withUnsafeBytes(of: riffChunkSize.littleEndian) { data.append(contentsOf: $0) }
        data.append(contentsOf: "WAVEfmt ".utf8)
        withUnsafeBytes(of: UInt32(16).littleEndian) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: UInt16(1).littleEndian) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: UInt16(1).littleEndian) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: UInt32(sampleRate).littleEndian) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: byteRate.littleEndian) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: blockAlign.littleEndian) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: bitsPerSample.littleEndian) { data.append(contentsOf: $0) }
        data.append(contentsOf: "data".utf8)
        withUnsafeBytes(of: dataBytes.littleEndian) { data.append(contentsOf: $0) }

        var pcm16 = [Int16](repeating: 0, count: numSamples)
        for i in 0..<numSamples {
            let clamped = max(-1.0, min(1.0, samples[i]))
            pcm16[i] = Int16((clamped * 32767.0).rounded()).littleEndian
        }
        pcm16.withUnsafeBytes { data.append(contentsOf: $0) }
        return data
    }

    public static func encodeAudioSliceWAV(
        samples: [Float],
        sampleRate: Int = audioSampleRate,
        startSeconds: Double,
        endSeconds: Double,
        minRMSEnergy: Float = 1e-4
    ) -> Data? {
        guard !samples.isEmpty, endSeconds > startSeconds else { return nil }
        let startIdx = max(0, min(samples.count, Int((startSeconds * Double(sampleRate)).rounded())))
        let endIdx = max(startIdx, min(samples.count, Int((endSeconds * Double(sampleRate)).rounded())))
        guard endIdx - startIdx >= sampleRate / 2 else { return nil }
        let slice = Array(samples[startIdx..<endIdx])
        var rms: Float = 0
        vDSP_rmsqv(slice, 1, &rms, vDSP_Length(slice.count))
        guard rms >= minRMSEnergy else { return nil }
        return encodeWAV16Mono(samples: slice, sampleRate: sampleRate)
    }

    public static func chunkDocument(at url: URL) throws -> [DocumentChunkPlan] {
        let ext = url.pathExtension.lowercased()
        if ext == "pdf" {
            guard let pdf = PDFDocument(url: url), pdf.pageCount > 0 else { return [] }
            var pagePlans = [DocumentChunkPlan]()
            var allTexts = [String]()
            var firstThumb: Data?

            for idx in 0..<pdf.pageCount {
                guard let page = pdf.page(at: idx) else { continue }
                let pageNumber = idx + 1
                let pageThumb = renderPDFPageJPEG(page, maxEdge: maxThumbnailEdge)
                if firstThumb == nil { firstThumb = pageThumb }
                let rawText = (page.string ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                if !rawText.isEmpty { allTexts.append(rawText) }
                if !rawText.isEmpty || pageThumb != nil {
                    pagePlans.append(
                        DocumentChunkPlan(
                            span: .pages(startPage: pageNumber, endPage: pageNumber),
                            text: rawText,
                            thumbnailJPEG: pageThumb
                        )
                    )
                }
            }
            let wholeText = allTexts.joined(separator: "\n\n")
            if pdf.pageCount == 1, let single = pagePlans.first {
                return [DocumentChunkPlan(span: .whole, text: single.text, thumbnailJPEG: single.thumbnailJPEG)]
            }
            var out = [DocumentChunkPlan]()
            if !wholeText.isEmpty || firstThumb != nil {
                out.append(DocumentChunkPlan(span: .whole, text: String(wholeText.prefix(8000)), thumbnailJPEG: firstThumb))
            }
            out.append(contentsOf: pagePlans)
            return out
        }

        let text = (try? String(contentsOf: url, encoding: .utf8)) ?? ""
        return chunkTextDocument(text).map {
            DocumentChunkPlan(span: $0.span, text: $0.text, thumbnailJPEG: nil)
        }
    }

    public static func chunkTextDocument(
        _ text: String,
        maxLinesPerChunk: Int = 60,
        overlapLines: Int = 10
    ) -> [(span: ArtifactSpan, text: String)] {
        let lines = text.components(separatedBy: .newlines)
        guard lines.contains(where: { !$0.trimmingCharacters(in: .whitespaces).isEmpty }) else { return [] }
        if lines.count <= maxLinesPerChunk {
            return [(.whole, text)]
        }
        var chunks: [(ArtifactSpan, String)] = [(.whole, String(text.prefix(8000)))]
        let step = max(1, maxLinesPerChunk - overlapLines)
        var start = 0
        while start < lines.count {
            let end = min(lines.count, start + maxLinesPerChunk)
            let slice = lines[start..<end].joined(separator: "\n")
            if !slice.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                chunks.append((.lines(startLine: start + 1, endLine: end), slice))
            }
            if end == lines.count { break }
            start += step
        }
        return chunks
    }

    private static func rasterizeRGBThumb(_ cgImage: CGImage, edge: Int) -> [Float] {
        var rgba = [UInt8](repeating: 0, count: edge * edge * 4)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: &rgba,
            width: edge,
            height: edge,
            bitsPerComponent: 8,
            bytesPerRow: edge * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else {
            return [Float](repeating: 0, count: edge * edge * 3)
        }
        ctx.interpolationQuality = .low
        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: edge, height: edge))

        var rgb = [Float]()
        rgb.reserveCapacity(edge * edge * 3)
        for i in stride(from: 0, to: rgba.count, by: 4) {
            rgb.append(Float(rgba[i]))
            rgb.append(Float(rgba[i + 1]))
            rgb.append(Float(rgba[i + 2]))
        }
        return rgb
    }

    private static func renderPDFPageJPEG(_ page: PDFPage, maxEdge: Int) -> Data? {
        let bounds = page.bounds(for: .mediaBox)
        guard bounds.width > 0, bounds.height > 0 else { return nil }
        let scale = min(1.0, CGFloat(maxEdge) / max(bounds.width, bounds.height))
        let width = max(1, Int((bounds.width * scale).rounded()))
        let height = max(1, Int((bounds.height * scale).rounded()))
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        ctx.saveGState()
        ctx.scaleBy(x: scale, y: scale)
        page.draw(with: .mediaBox, to: ctx)
        ctx.restoreGState()
        guard let cgImage = ctx.makeImage() else { return nil }
        return encodeJPEG(cgImage)
    }

    private static func encodeJPEG(_ cgImage: CGImage, quality: Double = 0.78) -> Data? {
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data as CFMutableData, "public.jpeg" as CFString, 1, nil) else {
            return nil
        }
        let props: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: quality]
        CGImageDestinationAddImage(dest, cgImage, props as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return data as Data
    }
}

#if os(macOS)
/// Lightweight macOS `FSEventStream` watcher for watched folders.
public final class FolderWatcher: @unchecked Sendable {
    private let lock = NSLock()
    private var streamRef: FSEventStreamRef?
    private let queue = DispatchQueue(label: "heylook.folder-watcher", qos: .utility)
    private var debounceWorkItem: DispatchWorkItem?
    private let debounceInterval: TimeInterval
    private let onChange: @Sendable ([URL]) -> Void
    private var watchedPaths: [String] = []

    public init(
        debounceInterval: TimeInterval = 1.5,
        onChange: @escaping @Sendable ([URL]) -> Void
    ) {
        self.debounceInterval = debounceInterval
        self.onChange = onChange
    }

    deinit {
        stop()
    }

    public func watch(urls: [URL]) {
        let paths = Array(Set(urls.map { $0.standardizedFileURL.path })).sorted()
        lock.lock()
        if paths == watchedPaths && streamRef != nil {
            lock.unlock()
            return
        }
        stopUnlocked()
        watchedPaths = paths
        guard !paths.isEmpty else {
            lock.unlock()
            return
        }

        var context = FSEventStreamContext(
            version: 0,
            info: Unmanaged.passUnretained(self).toOpaque(),
            retain: nil,
            release: nil,
            copyDescription: nil
        )
        let flags = FSEventStreamCreateFlags(
            kFSEventStreamCreateFlagUseCFTypes
                | kFSEventStreamCreateFlagFileEvents
                | kFSEventStreamCreateFlagNoDefer
        )
        if let stream = FSEventStreamCreate(
            kCFAllocatorDefault,
            Self.eventCallback,
            &context,
            paths as CFArray,
            FSEventStreamEventId(kFSEventStreamEventIdSinceNow),
            0.5,
            flags
        ) {
            self.streamRef = stream
            FSEventStreamSetDispatchQueue(stream, queue)
            FSEventStreamStart(stream)
        }
        lock.unlock()
    }

    public func stop() {
        lock.lock()
        stopUnlocked()
        lock.unlock()
    }

    private func stopUnlocked() {
        debounceWorkItem?.cancel()
        debounceWorkItem = nil
        if let stream = streamRef {
            FSEventStreamStop(stream)
            FSEventStreamInvalidate(stream)
            FSEventStreamRelease(stream)
            streamRef = nil
        }
    }

    private static let eventCallback: FSEventStreamCallback = {
        _, clientCallBackInfo, _, _, _, _ in
        guard let info = clientCallBackInfo else { return }
        let watcher = Unmanaged<FolderWatcher>.fromOpaque(info).takeUnretainedValue()
        watcher.scheduleNotify()
    }

    private func scheduleNotify() {
        lock.lock()
        debounceWorkItem?.cancel()
        let currentURLs = watchedPaths.map { URL(fileURLWithPath: $0) }
        let callback = onChange
        let item = DispatchWorkItem { callback(currentURLs) }
        debounceWorkItem = item
        let delay = debounceInterval
        lock.unlock()
        queue.asyncAfter(deadline: .now() + delay, execute: item)
    }
}
#endif
