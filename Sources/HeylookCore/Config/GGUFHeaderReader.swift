import Foundation

/// Pure-Swift GGUF v2/v3 binary header reader that inspects magic bytes, version,
/// tensor/KV counts, tensor names, and string/integer/boolean/float metadata without spawning a C++ process.
public enum GGUFHeaderReader {
    public struct HeaderSummary: Sendable, Equatable {
        public let version: UInt32
        public let tensorCount: UInt64
        public let metadataKVCount: UInt64
        public let stringMetadata: [String: String]
        public let uintMetadata: [String: UInt64]
        public let boolMetadata: [String: Bool]
        public let doubleMetadata: [String: Double]
        public let tensorNames: [String]

        public init(
            version: UInt32,
            tensorCount: UInt64,
            metadataKVCount: UInt64,
            stringMetadata: [String: String] = [:],
            uintMetadata: [String: UInt64] = [:],
            boolMetadata: [String: Bool] = [:],
            doubleMetadata: [String: Double] = [:],
            tensorNames: [String] = []
        ) {
            self.version = version
            self.tensorCount = tensorCount
            self.metadataKVCount = metadataKVCount
            self.stringMetadata = stringMetadata
            self.uintMetadata = uintMetadata
            self.boolMetadata = boolMetadata
            self.doubleMetadata = doubleMetadata
            self.tensorNames = tensorNames
        }

        public var architecture: String? {
            stringMetadata["general.architecture"]
        }

        public var embeddedChatTemplate: String? {
            stringMetadata["tokenizer.chat_template"]
        }

        public var contextLength: Int? {
            if let arch = architecture, let val = uintMetadata["\(arch).context_length"] {
                return Int(val)
            }
            if let entry = uintMetadata.first(where: { $0.key.hasSuffix(".context_length") }) {
                return Int(entry.value)
            }
            return nil
        }

        /// Pooling type from `<arch>.pooling_type` (> 0 indicates sentence/multimodal embedding checkpoint).
        public var poolingType: UInt64? {
            if let arch = architecture, let val = uintMetadata["\(arch).pooling_type"] {
                return val
            }
            return uintMetadata.first(where: { $0.key.hasSuffix(".pooling_type") })?.value
        }

        /// True when GGUF architecture or `pooling_type` indicates an embedding checkpoint.
        public var isEmbedding: Bool {
            if architecture == "gemma-embedding2" { return true }
            if let p = poolingType, p > 0 { return true }
            return false
        }

        public var hasVisionEncoder: Bool {
            boolMetadata["clip.has_vision_encoder"] == true
        }

        public var hasAudioEncoder: Bool {
            boolMetadata["clip.has_audio_encoder"] == true
        }

        public var clipProjectorType: String? {
            stringMetadata["clip.projector_type"] ?? stringMetadata["clip.vision.projector_type"]
        }

        /// True when `clip.projector_type` is a non-causal vision projector (`gemma4`, `siglip`, `qwen2vl`,
        /// `qwen2.5vl`, `qwen3vl`, `pixtral`, `internvl`) where `llama-server` requires
        /// `--image-max-tokens <= n_ubatch` so `llama_context::decode` does not abort.
        public var hasNonCausalVisionProjector: Bool {
            guard let proj = clipProjectorType?.lowercased() else { return false }
            let nonCausal = ["gemma4", "siglip", "qwen2vl", "qwen2.5vl", "qwen3vl", "qwen3_5", "pixtral", "internvl", "minicpmv"]
            return nonCausal.contains(where: { proj.contains($0) })
        }

        /// True when the GGUF header declares sliding-window attention (`*.attention.sliding_window > 0`).
        public var hasSlidingWindowAttention: Bool {
            uintMetadata.contains { key, val in
                key.hasSuffix(".attention.sliding_window") && val > 0
            }
        }

        /// True when the GGUF header declares linear-attention / delta-net SSM layers (`linear_attention` or `*.ssm.time_step_rank`).
        public var hasLinearAttention: Bool {
            let allKeys = Array(uintMetadata.keys) + Array(stringMetadata.keys) + Array(boolMetadata.keys)
            return allKeys.contains { key in
                let lower = key.lowercased()
                return lower.contains("linear_attention") || lower.hasSuffix(".ssm.time_step_rank")
            }
        }

        /// Memory kind classification matching `gguf_metadata.py:memory_kind` (`"hybrid_recurrent"` | `"sliding_window"` | `"full_attention"`).
        public var memoryKind: String? {
            guard architecture != nil else { return nil }
            let hasSSM = uintMetadata.keys.contains { key in
                key.hasSuffix(".ssm.conv_kernel")
                    || key.hasSuffix(".ssm.inner_size")
                    || key.hasSuffix(".ssm.state_size")
            } || hasLinearAttention
            if hasSSM {
                return "hybrid_recurrent"
            }
            if hasSlidingWindowAttention {
                return "sliding_window"
            }
            return "full_attention"
        }

        /// True when the GGUF header declares recurrent/SSM, linear-attention, or sliding-window checkpointed memory,
        /// requiring `--cache-ram` / context checkpoints in `llama-server`.
        public var isHybridRecurrent: Bool {
            uintMetadata.keys.contains { key in
                key.hasSuffix(".ssm.conv_kernel")
                    || key.hasSuffix(".ssm.inner_size")
                    || key.hasSuffix(".ssm.state_size")
            } || hasLinearAttention || hasSlidingWindowAttention
        }

        /// Derived speculative drafter type matching `gguf_metadata.py:spec_type_from_gguf` (`"draft-dflash"`, `"draft-eagle3"`, `"draft-mtp"`).
        public var speculativeType: String? {
            if let arch = architecture?.lowercased() {
                if arch == "dflash" {
                    return "draft-dflash"
                }
                if arch == "eagle" || arch == "eagle3" || arch == "draft-eagle3" {
                    return "draft-eagle3"
                }
            }
            if uintMetadata.contains(where: { $0.key.hasSuffix(".nextn_predict_layers") && $0.value > 0 }) {
                return "draft-mtp"
            }
            if tensorNames.contains(where: { $0.contains(".nextn.") || $0.hasPrefix("nextn.") }) {
                return "draft-mtp"
            }
            return nil
        }

        /// True when the GGUF header declares built-in Multi-Token Prediction layers (`*.nextn_predict_layers > 0` or `nextn.*` tensors).
        public var hasBuiltInMTP: Bool {
            uintMetadata.contains { key, val in
                key.hasSuffix(".nextn_predict_layers") && val > 0
            } || tensorNames.contains(where: { $0.contains(".nextn.") || $0.hasPrefix("nextn.") })
        }

        /// Extracts vendor sampling recommendations strictly from `SamplerCascade.vendorSamplingKeys`
        /// (`general.sampling.temp`, `general.sampling.top_p`, `general.sampling.top_k`) embedded in the GGUF header.
        public var vendorSampling: SamplerSettings? {
            let temp = doubleMetadata["general.sampling.temp"].map { (($0 * 1_000_000).rounded() / 1_000_000) }
            let topP = doubleMetadata["general.sampling.top_p"].map { (($0 * 1_000_000).rounded() / 1_000_000) }
            let topK = uintMetadata["general.sampling.top_k"].map(Int.init)
            guard temp != nil || topP != nil || topK != nil else {
                return nil
            }
            return SamplerSettings(
                temperature: temp,
                topP: topP,
                topK: topK
            )
        }
    }

    public static func readFileHeader(at url: URL, maxBytes: Int = 67_108_864) -> HeaderSummary? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        guard let data = try? handle.read(upToCount: maxBytes) else { return nil }
        return readHeader(from: data)
    }

    public static func readHeader(from data: Data) -> HeaderSummary? {
        guard data.count >= 24 else { return nil }
        let magic = String(decoding: data.prefix(4), as: UTF8.self)
        guard magic == "GGUF" else { return nil }

        return data.withUnsafeBytes { rawBuf -> HeaderSummary? in
            let totalBytes = rawBuf.count
            guard let base = rawBuf.baseAddress else { return nil }

            func loadLE<T: FixedWidthInteger>(_ type: T.Type, at pos: Int) -> T {
                base.advanced(by: pos).loadUnaligned(as: T.self).littleEndian
            }

            let version = loadLE(UInt32.self, at: 4)
            guard version == 2 || version == 3 else { return nil }
            let tensorCount = loadLE(UInt64.self, at: 8)
            let kvCount = loadLE(UInt64.self, at: 16)

            var offset = 24
            var strings: [String: String] = [:]
            var uints: [String: UInt64] = [:]
            var bools: [String: Bool] = [:]
            var doubles: [String: Double] = [:]

            func readUInt32() -> UInt32? {
                guard offset + 4 <= totalBytes else { return nil }
                let val = loadLE(UInt32.self, at: offset)
                offset += 4
                return val
            }

            func readUInt64() -> UInt64? {
                guard offset + 8 <= totalBytes else { return nil }
                let val = loadLE(UInt64.self, at: offset)
                offset += 8
                return val
            }

            func readString() -> String? {
                guard let len = readUInt64() else { return nil }
                guard len <= 4_194_304, offset + Int(len) <= totalBytes else { return nil }
                let slice = UnsafeRawBufferPointer(rebasing: rawBuf[offset..<(offset + Int(len))])
                offset += Int(len)
                return String(decoding: slice, as: UTF8.self)
            }

            func skipString() -> Bool {
                guard let len = readUInt64() else { return false }
                guard len <= 4_194_304, offset + Int(len) <= totalBytes else { return false }
                offset += Int(len)
                return true
            }

            func fixedElementSize(for type: UInt32) -> Int? {
                switch type {
                case 0, 1, 7: return 1
                case 2, 3: return 2
                case 4, 5, 6: return 4
                case 10, 11, 12: return 8
                default: return nil
                }
            }

            func skipOrReadValue(type: UInt32, key: String?) -> Bool {
                switch type {
                case 0: // UINT8
                    guard offset + 1 <= totalBytes else { return false }
                    let b = rawBuf[offset]
                    offset += 1
                    if let key { uints[key] = UInt64(b) }
                    return true
                case 1: // INT8
                    guard offset + 1 <= totalBytes else { return false }
                    offset += 1
                    return true
                case 7: // BOOL
                    guard offset + 1 <= totalBytes else { return false }
                    let b = rawBuf[offset]
                    offset += 1
                    if let key { bools[key] = (b != 0) }
                    return true
                case 2: // UINT16
                    guard offset + 2 <= totalBytes else { return false }
                    let v = loadLE(UInt16.self, at: offset)
                    offset += 2
                    if let key { uints[key] = UInt64(v) }
                    return true
                case 3: // INT16
                    guard offset + 2 <= totalBytes else { return false }
                    offset += 2
                    return true
                case 4: // UINT32
                    guard let v = readUInt32() else { return false }
                    if let key { uints[key] = UInt64(v) }
                    return true
                case 5: // INT32
                    guard offset + 4 <= totalBytes else { return false }
                    offset += 4
                    return true
                case 6: // FLOAT32
                    guard let bits = readUInt32() else { return false }
                    if let key {
                        doubles[key] = Double(Float(bitPattern: bits))
                    }
                    return true
                case 8: // STRING
                    if let key {
                        guard let str = readString() else { return false }
                        strings[key] = str
                        return true
                    } else {
                        return skipString()
                    }
                case 9: // ARRAY (supports 256k+ vocab arrays without String allocations)
                    guard let elemType = readUInt32(), let count = readUInt64(), count <= 4_000_000 else {
                        return false
                    }
                    if let elemSize = fixedElementSize(for: elemType) {
                        let byteSpan = Int(count) * elemSize
                        guard byteSpan >= 0, offset + byteSpan <= totalBytes else { return false }
                        offset += byteSpan
                        return true
                    }
                    if elemType == 8 {
                        for _ in 0..<count {
                            if !skipString() { return false }
                        }
                        return true
                    }
                    for _ in 0..<count {
                        if !skipOrReadValue(type: elemType, key: nil) { return false }
                    }
                    return true
                case 10: // UINT64
                    guard let v = readUInt64() else { return false }
                    if let key { uints[key] = v }
                    return true
                case 11: // INT64
                    guard offset + 8 <= totalBytes else { return false }
                    offset += 8
                    return true
                case 12: // FLOAT64
                    guard let bits = readUInt64() else { return false }
                    if let key {
                        doubles[key] = Double(bitPattern: bits)
                    }
                    return true
                default:
                    return false
                }
            }

            let maxEntries = min(kvCount, 1_000_000)
            var kvComplete = true
            for _ in 0..<maxEntries {
                guard offset < totalBytes else { kvComplete = false; break }
                guard let key = readString(), let valType = readUInt32() else { kvComplete = false; break }
                if !skipOrReadValue(type: valType, key: key) {
                    kvComplete = false
                    break
                }
            }

            var tensorNames: [String] = []
            if kvComplete && tensorCount > 0 {
                let maxTensors = min(tensorCount, 200_000)
                tensorNames.reserveCapacity(Int(min(maxTensors, 4096)))
                for _ in 0..<maxTensors {
                    guard offset < totalBytes else { break }
                    guard let name = readString(), let nDims = readUInt32() else { break }
                    let tailBytes = Int(nDims) * 8 + 4 + 8
                    guard nDims <= 16, offset + tailBytes <= totalBytes else { break }
                    tensorNames.append(name)
                    offset += tailBytes
                }
            }

            return HeaderSummary(
                version: version,
                tensorCount: tensorCount,
                metadataKVCount: kvCount,
                stringMetadata: strings,
                uintMetadata: uints,
                boolMetadata: bools,
                doubleMetadata: doubles,
                tensorNames: tensorNames
            )
        }
    }

    /// Builds a valid GGUF v2/v3 binary header with embedded string, string-array, uint32, bool, and float32 KV entries.
    public static func buildMinimalGGUF(
        version: UInt32 = 3,
        tensorCount: UInt64 = 0,
        stringMetadata: [String: String] = [:],
        stringArrayMetadata: [String: [String]] = [:],
        uint32Metadata: [String: UInt32] = [:],
        boolMetadata: [String: Bool] = [:],
        float32Metadata: [String: Float] = [:]
    ) -> Data {
        var data = Data("GGUF".utf8)
        var verLE = version.littleEndian
        var tcLE = tensorCount.littleEndian
        let totalKV = UInt64(
            stringArrayMetadata.count
                + stringMetadata.count
                + uint32Metadata.count
                + boolMetadata.count
                + float32Metadata.count
        )
        var kvLE = totalKV.littleEndian

        withUnsafeBytes(of: &verLE) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: &tcLE) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: &kvLE) { data.append(contentsOf: $0) }

        func appendString(_ s: String) {
            let utf8 = Array(s.utf8)
            var lenLE = UInt64(utf8.count).littleEndian
            withUnsafeBytes(of: &lenLE) { data.append(contentsOf: $0) }
            data.append(contentsOf: utf8)
        }

        func appendUInt32(_ v: UInt32) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }

        func appendUInt64(_ v: UInt64) {
            var le = v.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }

        // Emit array metadata FIRST (matching llama.cpp / HF GGUF layout where `tokenizer.ggml.tokens` precedes later KV entries)
        for (k, arr) in stringArrayMetadata.sorted(by: { $0.key < $1.key }) {
            appendString(k)
            appendUInt32(9) // ARRAY
            appendUInt32(8) // elemType = STRING
            appendUInt64(UInt64(arr.count))
            for elem in arr {
                appendString(elem)
            }
        }
        for (k, v) in stringMetadata.sorted(by: { $0.key < $1.key }) {
            appendString(k)
            appendUInt32(8) // STRING
            appendString(v)
        }
        for (k, v) in uint32Metadata.sorted(by: { $0.key < $1.key }) {
            appendString(k)
            appendUInt32(4) // UINT32
            appendUInt32(v)
        }
        for (k, v) in boolMetadata.sorted(by: { $0.key < $1.key }) {
            appendString(k)
            appendUInt32(7) // BOOL
            data.append(v ? 1 : 0)
        }
        for (k, v) in float32Metadata.sorted(by: { $0.key < $1.key }) {
            appendString(k)
            appendUInt32(6) // FLOAT32
            appendUInt32(v.bitPattern)
        }
        return data
    }
}

/// Top-level convenience alias for `HeylookConfig.ChatTemplateState`.
public typealias ChatTemplateInspection = HeylookConfig.ChatTemplateState
