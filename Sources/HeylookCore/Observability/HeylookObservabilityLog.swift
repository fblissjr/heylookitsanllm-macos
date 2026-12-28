import Foundation

/// Structured JSONL observability & telemetry event log ring (`api-and-store.md`).
public final class HeylookObservabilityLog: @unchecked Sendable {
    public struct Entry: Codable, Sendable, Equatable, Identifiable {
        public var id: String { "\(timestampMs)-\(category)-\(requestID ?? "")-\(message.hashValue)" }
        public let timestampMs: Int64
        public let level: String
        public let category: String
        public let message: String
        public let requestID: String?
        public let metadata: [String: String]

        enum CodingKeys: String, CodingKey {
            case timestampMs = "timestamp_ms"
            case level
            case category
            case message
            case requestID = "request_id"
            case metadata
        }

        public init(
            timestampMs: Int64 = SQLiteStore.nowMillis(),
            level: String = "INFO",
            category: String = "server",
            message: String,
            requestID: String? = nil,
            metadata: [String: String] = [:]
        ) {
            self.timestampMs = timestampMs
            self.level = HeylookObservabilityLog.normalizeLevel(level)
            self.category = category
            self.message = message
            self.requestID = requestID
            self.metadata = metadata
        }
    }

    public static let shared = HeylookObservabilityLog()

    private let lock = NSLock()
    private var ring: [Entry] = []
    private var maxEntriesStorage: Int
    private var minimumLevelStorage: String
    public let logFileURL: URL?

    public static func normalizeLevel(_ raw: String) -> String {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).uppercased() {
        case "DEBUG", "TRACE":
            return "DEBUG"
        case "WARN", "WARNING":
            return "WARN"
        case "ERROR", "ERR", "CRITICAL", "FATAL":
            return "ERROR"
        default:
            return "INFO"
        }
    }

    public static func severityRank(for level: String) -> Int {
        switch normalizeLevel(level) {
        case "DEBUG": return 0
        case "INFO": return 1
        case "WARN": return 2
        case "ERROR": return 3
        default: return 1
        }
    }

    /// Active minimum severity threshold (`DEBUG`, `INFO`, `WARN`, `ERROR`).
    public var level: String {
        get {
            lock.lock()
            defer { lock.unlock() }
            return minimumLevelStorage
        }
        set {
            setLevel(newValue)
        }
    }

    /// Maximum number of structured events retained in the in-memory ring buffer.
    public var retentionLimit: Int {
        get {
            lock.lock()
            defer { lock.unlock() }
            return maxEntriesStorage
        }
        set {
            setRetentionLimit(newValue)
        }
    }

    /// Snapshot of all currently retained structured events in chronological order.
    public var recentEvents: [Entry] {
        lock.lock()
        defer { lock.unlock() }
        return ring
    }

    public init(maxEntries: Int = 1000, level: String = "INFO", logFileURL: URL? = nil) {
        self.maxEntriesStorage = max(16, maxEntries)
        self.minimumLevelStorage = Self.normalizeLevel(level)
        if let logFileURL {
            self.logFileURL = logFileURL
        } else if let envPath = ProcessInfo.processInfo.environment["HEYLOOK_LOG_PATH"], !envPath.isEmpty {
            self.logFileURL = URL(fileURLWithPath: (envPath as NSString).expandingTildeInPath)
        } else {
            self.logFileURL = HeylookConfig.defaultAppSupportDirectory.appendingPathComponent("heylook_events.jsonl")
        }
    }

    public func setLevel(_ newLevel: String) {
        let normalized = Self.normalizeLevel(newLevel)
        lock.lock()
        minimumLevelStorage = normalized
        lock.unlock()
    }

    public func setRetentionLimit(_ limit: Int) {
        let clamped = max(16, min(50_000, limit))
        lock.lock()
        maxEntriesStorage = clamped
        if ring.count > clamped {
            ring.removeFirst(ring.count - clamped)
        }
        lock.unlock()
    }

    public func record(
        level: String = "INFO",
        category: String = "server",
        message: String,
        requestID: String? = nil,
        metadata: [String: String] = [:]
    ) {
        let normalized = Self.normalizeLevel(level)
        let incomingRank = Self.severityRank(for: normalized)

        lock.lock()
        let activeMinRank = Self.severityRank(for: minimumLevelStorage)
        guard incomingRank >= activeMinRank else {
            lock.unlock()
            return
        }
        let entry = Entry(
            level: normalized,
            category: category,
            message: message,
            requestID: requestID,
            metadata: metadata
        )
        ring.append(entry)
        if ring.count > maxEntriesStorage {
            ring.removeFirst(ring.count - maxEntriesStorage)
        }
        let targetURL = logFileURL
        lock.unlock()

        if let targetURL,
           let encoded = try? JSONEncoder().encode(entry),
           var line = String(data: encoded, encoding: .utf8)?.data(using: .utf8) {
            line.append(0x0A)
            try? FileManager.default.createDirectory(
                at: targetURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            if FileManager.default.fileExists(atPath: targetURL.path),
               let handle = try? FileHandle(forWritingTo: targetURL) {
                defer { try? handle.close() }
                _ = try? handle.seekToEnd()
                try? handle.write(contentsOf: line)
            } else {
                try? line.write(to: targetURL, options: .atomic)
            }
        }
    }

    public func recentEntries(
        limit: Int = 200,
        level: String? = nil,
        category: String? = nil,
        search: String? = nil
    ) -> [Entry] {
        lock.lock()
        let snapshot = ring
        let cap = maxEntriesStorage
        lock.unlock()

        let minRank = level.map { Self.severityRank(for: $0) }
        let normalizedCat = category?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let query = search?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()

        let filtered = snapshot.filter { entry in
            if let minRank, Self.severityRank(for: entry.level) < minRank {
                return false
            }
            if let normalizedCat, !normalizedCat.isEmpty, entry.category.lowercased() != normalizedCat {
                return false
            }
            if let query, !query.isEmpty {
                let matchesMsg = entry.message.lowercased().contains(query)
                let matchesCat = entry.category.lowercased().contains(query)
                let matchesReq = entry.requestID?.lowercased().contains(query) == true
                let matchesMeta = entry.metadata.contains {
                    $0.key.lowercased().contains(query) || $0.value.lowercased().contains(query)
                }
                if !matchesMsg && !matchesCat && !matchesReq && !matchesMeta {
                    return false
                }
            }
            return true
        }
        let clamped = max(1, min(limit, cap))
        return Array(filtered.suffix(clamped))
    }

    public func clear() {
        lock.lock()
        ring.removeAll()
        let targetURL = logFileURL
        lock.unlock()
        if let targetURL {
            try? FileManager.default.removeItem(at: targetURL)
        }
    }
}
