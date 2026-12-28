import Foundation

/// Canonical settings-only starter presets matching `heylookitsanllm/src/heylook_llm/data/presets/*.md`.
/// System prompts are always omitted (`scope: "sampler"`, `systemPrompt: nil`) so starter presets
/// compose cleanly over any conversation or model sidecar defaults.
public enum BundledStarterPresets {
    public static let all: [PresetRecord] = [
        PresetRecord(
            id: "bundled:vendor-default",
            name: "vendor-default",
            scope: "sampler",
            settings: SamplerSettings(),
            systemPrompt: nil,
            description: "Resets every knob to the active model's own vendor defaults (generation_config.json / model.heylook.toml) or Heylook's floor (temp 1.0, top_p 0.95). Safest baseline before tuning."
        ),
        PresetRecord(
            id: "bundled:fast-direct-chat",
            name: "fast-direct-chat",
            scope: "sampler",
            settings: SamplerSettings(
                temperature: 0.75,
                topP: 1.0,
                topK: 0,
                minP: 0.05,
                presencePenalty: 0.35,
                thinking: false
            ),
            systemPrompt: nil,
            description: "Low-latency everyday chat with thinking off. Replaces static top_k/top_p with adaptive min_p 0.05 and mild presence_penalty 0.35 to stay crisp without filler echoes."
        ),
        PresetRecord(
            id: "bundled:reasoned-concise",
            name: "reasoned-concise",
            scope: "sampler",
            settings: SamplerSettings(
                temperature: 0.8,
                presencePenalty: 0.0,
                thinking: true,
                thinkingDepth: "low",
                thinkingBudget: 384
            ),
            systemPrompt: nil,
            description: "Short, guarded reasoning for everyday analysis without runaway scratchpads. Caps thinking at 384 tokens (graceful sentence close) with presence_penalty 0.0."
        ),
        PresetRecord(
            id: "bundled:precise-code-json",
            name: "precise-code-json",
            scope: "sampler",
            settings: SamplerSettings(
                temperature: 0.2,
                topP: 0.9,
                topK: 20,
                presencePenalty: 0.0,
                thinking: true
            ),
            systemPrompt: nil,
            description: "Low temperature + top_k 20 keeps syntax, identifiers, and types crisp while thinking plans edge cases. Forces presence_penalty 0.0 so repeated keywords and variable names are never penalized."
        ),
        PresetRecord(
            id: "bundled:vision-extract-direct",
            name: "vision-extract-direct",
            scope: "sampler",
            settings: SamplerSettings(
                temperature: 0.2,
                topP: 0.9,
                topK: 20,
                presencePenalty: 0.0,
                thinking: false
            ),
            systemPrompt: nil,
            description: "Single-turn multimodal extraction/OCR preset. Skips thinking for fast replies and zero preamble; top_k 20 and temp 0.2 keep labels, colors, and JSON keys exact."
        ),
        PresetRecord(
            id: "bundled:creative-polished-fast",
            name: "creative-polished-fast",
            scope: "sampler",
            settings: SamplerSettings(
                temperature: 1.0,
                topP: 1.0,
                topK: 0,
                minP: 0.05,
                presencePenalty: 0.35,
                thinking: false
            ),
            systemPrompt: nil,
            description: "Clean, natural prose with zero thinking wait and full speculative decoding speed. top_p 1.0 and top_k 0 hand full control to adaptive min_p 0.05."
        ),
        PresetRecord(
            id: "bundled:creative-anti-cliche-xtc",
            name: "creative-anti-cliche-xtc",
            scope: "sampler",
            settings: SamplerSettings(
                temperature: 1.05,
                topP: 1.0,
                topK: 0,
                minP: 0.04,
                thinking: false
            ),
            systemPrompt: nil,
            description: "Everyday anti-slop preset with lifted temperature 1.05 and adaptive min_p 0.04, lossless under speculative drafting."
        ),
        PresetRecord(
            id: "bundled:creative-storyteller-capped",
            name: "creative-storyteller-capped",
            scope: "sampler",
            settings: SamplerSettings(
                temperature: 1.08,
                topP: 1.0,
                topK: 0,
                minP: 0.05,
                thinking: true,
                thinkingDepth: "low",
                thinkingBudget: 384
            ),
            systemPrompt: nil,
            description: "Plots scene beats briefly (low effort, 384-token cap) without letting CoT drain prose warmth. Keeps presence_penalty unset."
        ),
        PresetRecord(
            id: "bundled:creative-dola-voice",
            name: "creative-dola-voice",
            scope: "sampler",
            settings: SamplerSettings(
                temperature: 1.0,
                topP: 1.0,
                topK: 0,
                minP: 0.05,
                presencePenalty: 0.35,
                thinking: false
            ),
            systemPrompt: nil,
            description: "Sharpens literary diction with clean min_p 0.05 and mild presence_penalty 0.35 (keep temperature <= 1.05)."
        ),
        PresetRecord(
            id: "bundled:ideation-brainstorm",
            name: "ideation-brainstorm",
            scope: "sampler",
            settings: SamplerSettings(
                temperature: 1.15,
                topP: 1.0,
                topK: 0,
                minP: 0.04,
                thinking: true,
                thinkingBudget: 384
            ),
            systemPrompt: nil,
            description: "Bounded 384-token brainstorming scratchpad paired with lifted temperature (1.15) and adaptive min_p 0.04 tail trimming."
        ),
        PresetRecord(
            id: "bundled:loom-vivid-branch",
            name: "loom-vivid-branch",
            scope: "sampler",
            settings: SamplerSettings(
                temperature: 1.2,
                topP: 1.0,
                topK: 0,
                minP: 0.05,
                presencePenalty: 0.45,
                thinking: false
            ),
            systemPrompt: nil,
            description: "High-variety continuation profile tuned for multi-branch exploration at full speculative speed. min_p 0.05 keeps grammar crisp while temp 1.2 separates sibling branches."
        ),
        PresetRecord(
            id: "bundled:loom-wild-exploratory",
            name: "loom-wild-exploratory",
            scope: "sampler",
            settings: SamplerSettings(
                temperature: 1.35,
                topP: 1.0,
                topK: 0,
                minP: 0.07,
                presencePenalty: 0.6,
                thinking: false
            ),
            systemPrompt: nil,
            description: "Maximum lateral leap for multiverse forks. Higher min_p 0.07 prevents word salad at temp 1.35; skip for factual or structured outputs."
        ),
    ]
}
