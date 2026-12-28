import Foundation

/// Explicit opt-in environment gates for experimental or secondary runtimes and UI surfaces.
/// All flags default to `false` so the default workbench stays focused on parity MLX + GGUF workflows.
public enum FeatureFlags: Sendable {
    /// Enables auto-discovery and scheduling of `.aimodel` / CoreAI ANE bundles (`HEYLOOK_ENABLE_COREAI=1`).
    public static var enableCoreAI: Bool {
        isEnabled("HEYLOOK_ENABLE_COREAI")
    }

    /// Enables experimental ASR dictation controls and speech routing (`HEYLOOK_ENABLE_EXPERIMENTAL_ASR=1`).
    public static var enableExperimentalASR: Bool {
        isEnabled("HEYLOOK_ENABLE_EXPERIMENTAL_ASR")
    }

    /// Enables experimental local Media Corpus indexing UI (`HEYLOOK_ENABLE_EXPERIMENTAL_CORPUS=1`).
    public static var enableExperimentalCorpus: Bool {
        isEnabled("HEYLOOK_ENABLE_EXPERIMENTAL_CORPUS")
    }

    private static func isEnabled(_ envKey: String) -> Bool {
        guard let raw = ProcessInfo.processInfo.environment[envKey]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() else {
            return false
        }
        return raw == "1" || raw == "true" || raw == "yes" || raw == "on"
    }
}
