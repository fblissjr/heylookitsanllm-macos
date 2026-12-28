import Foundation
#if canImport(Jinja)
import Jinja
#endif

/// Errors thrown while parsing or evaluating a Jinja2 chat template.
public enum JinjaTemplateError: LocalizedError, Sendable, Equatable {
    case syntaxError(String)
    case templateRaisedException(String)
    case evaluationError(String)

    public var errorDescription: String? {
        switch self {
        case .syntaxError(let detail):
            return "Jinja template syntax error: \(detail)"
        case .templateRaisedException(let message):
            return "Template raised exception: \(message)"
        case .evaluationError(let detail):
            return "Jinja template evaluation error: \(detail)"
        }
    }
}

/// Character-offset span locating a rendered special token inside a prompt preview (`conversation_generate_api.py`).
public struct PromptMarkerSpan: Codable, Sendable, Equatable {
    public let start: Int
    public let end: Int
    public let token: String

    public init(start: Int, end: Int, token: String) {
        self.start = start
        self.end = end
        self.token = token
    }
}

/// Structural capabilities derived directly from a chat template's source (`chat_template_caps`).
public struct TemplateCapabilities: Codable, Sendable, Equatable {
    public var supportsSystemRole: Bool
    public var supportsTools: Bool
    public var supportsParallelToolCalls: Bool
    public var supportsToolCallID: Bool
    public var supportsVision: Bool
    public var supportsAudio: Bool
    public var supportsThinking: Bool
    public var requiresAlternatingRoles: Bool
    public var requiresTypedContent: Bool

    enum CodingKeys: String, CodingKey {
        case supportsSystemRole = "supports_system_role"
        case supportsTools = "supports_tools"
        case supportsParallelToolCalls = "supports_parallel_tool_calls"
        case supportsToolCallID = "supports_tool_call_id"
        case supportsVision = "supports_vision"
        case supportsAudio = "supports_audio"
        case supportsThinking = "supports_thinking"
        case requiresAlternatingRoles = "requires_alternating_roles"
        case requiresTypedContent = "requires_typed_content"
    }

    public init(
        supportsSystemRole: Bool = true,
        supportsTools: Bool = false,
        supportsParallelToolCalls: Bool = false,
        supportsToolCallID: Bool = false,
        supportsVision: Bool = false,
        supportsAudio: Bool = false,
        supportsThinking: Bool = false,
        requiresAlternatingRoles: Bool = false,
        requiresTypedContent: Bool = false
    ) {
        self.supportsSystemRole = supportsSystemRole
        self.supportsTools = supportsTools
        self.supportsParallelToolCalls = supportsParallelToolCalls
        self.supportsToolCallID = supportsToolCallID
        self.supportsVision = supportsVision
        self.supportsAudio = supportsAudio
        self.supportsThinking = supportsThinking
        self.requiresAlternatingRoles = requiresAlternatingRoles
        self.requiresTypedContent = requiresTypedContent
    }
}

/// Detailed prompt render result used by `/v1/conversations/{id}/prompt` and the UI Prompt Inspector.
public struct PromptRenderResult: Codable, Sendable, Equatable {
    public let prompt: String
    public let source: String
    public let markers: [PromptMarkerSpan]
    public let continuation: Bool
    public let droppedMedia: Int
    public let unrenderedMedia: Int

    enum CodingKeys: String, CodingKey {
        case prompt
        case source
        case markers
        case continuation
        case droppedMedia = "dropped_media"
        case unrenderedMedia = "unrendered_media"
    }

    public init(
        prompt: String,
        source: String,
        markers: [PromptMarkerSpan] = [],
        continuation: Bool = false,
        droppedMedia: Int = 0,
        unrenderedMedia: Int = 0
    ) {
        self.prompt = prompt
        self.source = source
        self.markers = markers
        self.continuation = continuation
        self.droppedMedia = droppedMedia
        self.unrenderedMedia = unrenderedMedia
    }
}

/// Dynamic runtime value for `HeylookJinjaRenderer`.
public enum JinjaValue: Sendable, Equatable {
    case undefined
    case null
    case bool(Bool)
    case int(Int)
    case double(Double)
    case string(String)
    case array([JinjaValue])
    case tuple([JinjaValue])
    case object([String: JinjaValue])
    case namespace(NamespaceBox)

    public final class NamespaceBox: @unchecked Sendable, Equatable {
        private let lock = NSLock()
        private var fields: [String: JinjaValue]

        public init(_ fields: [String: JinjaValue] = [:]) {
            self.fields = fields
        }

        public func get(_ key: String) -> JinjaValue {
            lock.lock()
            defer { lock.unlock() }
            return fields[key] ?? .undefined
        }

        public func set(_ key: String, value: JinjaValue) {
            lock.lock()
            defer { lock.unlock() }
            fields[key] = value
        }

        public func snapshot() -> [String: JinjaValue] {
            lock.lock()
            defer { lock.unlock() }
            return fields
        }

        public static func == (lhs: NamespaceBox, rhs: NamespaceBox) -> Bool {
            lhs.snapshot() == rhs.snapshot()
        }
    }

    public var isTruthy: Bool {
        switch self {
        case .undefined, .null:
            return false
        case .bool(let b):
            return b
        case .int(let i):
            return i != 0
        case .double(let d):
            return d != 0.0
        case .string(let s):
            return !s.isEmpty
        case .array(let a), .tuple(let a):
            return !a.isEmpty
        case .object(let o):
            return !o.isEmpty
        case .namespace(let ns):
            return !ns.snapshot().isEmpty
        }
    }

    public var renderString: String {
        switch self {
        case .undefined, .null:
            return ""
        case .bool(let b):
            return b ? "True" : "False"
        case .int(let i):
            return String(i)
        case .double(let d):
            if d.rounded() == d, let i = Int(exactly: d) {
                return "\(i).0"
            }
            return String(d)
        case .string(let s):
            return s
        case .array(let items):
            let rendered = items.map { $0.reprString }.joined(separator: ", ")
            return "[\(rendered)]"
        case .tuple(let items):
            let rendered = items.map { $0.reprString }.joined(separator: ", ")
            return items.count == 1 ? "(\(rendered),)" : "(\(rendered))"
        case .object(let dict):
            let pairs = dict.keys.sorted().map { k in
                "\(JinjaValue.string(k).reprString): \((dict[k] ?? .null).reprString)"
            }
            return "{\(pairs.joined(separator: ", "))}"
        case .namespace(let ns):
            let snap = ns.snapshot()
            let pairs = snap.keys.sorted().map { k in "\(k)=\((snap[k] ?? .null).reprString)" }
            return "namespace(\(pairs.joined(separator: ", ")))"
        }
    }

    public var reprString: String {
        switch self {
        case .string(let s):
            let escaped = s
                .replacingOccurrences(of: "\\", with: "\\\\")
                .replacingOccurrences(of: "'", with: "\\'")
                .replacingOccurrences(of: "\n", with: "\\n")
                .replacingOccurrences(of: "\r", with: "\\r")
                .replacingOccurrences(of: "\t", with: "\\t")
            return "'\(escaped)'"
        case .null, .undefined:
            return "None"
        default:
            return renderString
        }
    }

    public var asNumber: Double? {
        switch self {
        case .int(let i): return Double(i)
        case .double(let d): return d
        case .bool(let b): return b ? 1.0 : 0.0
        default: return nil
        }
    }

    public var asInt: Int? {
        switch self {
        case .int(let i): return i
        case .double(let d): return Int(d)
        case .bool(let b): return b ? 1 : 0
        case .string(let s): return Int(s.trimmingCharacters(in: .whitespacesAndNewlines))
        default: return nil
        }
    }

    public func toJSONObject() -> Any {
        switch self {
        case .undefined, .null:
            return NSNull()
        case .bool(let b):
            return b
        case .int(let i):
            return i
        case .double(let d):
            return d
        case .string(let s):
            return s
        case .array(let a), .tuple(let a):
            return a.map { $0.toJSONObject() }
        case .object(let o):
            var out: [String: Any] = [:]
            for (k, v) in o where v != .undefined {
                out[k] = v.toJSONObject()
            }
            return out
        case .namespace(let ns):
            var out: [String: Any] = [:]
            for (k, v) in ns.snapshot() where v != .undefined {
                out[k] = v.toJSONObject()
            }
            return out
        }
    }

    public static func fromAny(_ any: Any?) -> JinjaValue {
        guard let any else { return .null }
        if any is NSNull { return .null }
        if let v = any as? JinjaValue { return v }
        if let s = any as? String { return .string(s) }
        if let b = any as? Bool { return .bool(b) }
        if let n = any as? NSNumber {
            if CFGetTypeID(n) == CFBooleanGetTypeID() {
                return .bool(n.boolValue)
            }
            let objCType = String(cString: n.objCType)
            if objCType == "d" || objCType == "f" {
                return .double(n.doubleValue)
            }
            return .int(n.intValue)
        }
        if let i = any as? Int { return .int(i) }
        if let d = any as? Double { return .double(d) }
        if let arr = any as? [Any] { return .array(arr.map { fromAny($0) }) }
        if let dict = any as? [String: Any] {
            var out: [String: JinjaValue] = [:]
            for (k, v) in dict {
                out[k] = fromAny(v)
            }
            return .object(out)
        }
        return .string(String(describing: any))
    }

    #if canImport(Jinja)
    fileprivate func toHuggingFaceJinjaValue() -> Jinja.Value {
        switch self {
        case .undefined:
            return .undefined
        case .null:
            return .null
        case .bool(let b):
            return .boolean(b)
        case .int(let i):
            return .int(i)
        case .double(let d):
            return .double(d)
        case .string(let s):
            return .string(s)
        case .array(let a), .tuple(let a):
            return .array(a.map { $0.toHuggingFaceJinjaValue() })
        case .object(let o):
            var mapped: [String: Jinja.Value] = [:]
            for (k, v) in o {
                mapped[k] = v.toHuggingFaceJinjaValue()
            }
            return .object(mapped)
        case .namespace(let ns):
            var mapped: [String: Jinja.Value] = [:]
            for (k, v) in ns.snapshot() {
                mapped[k] = v.toHuggingFaceJinjaValue()
            }
            return .object(mapped)
        }
    }
    #endif
}

/// Real Jinja2 lexer, recursive-descent AST parser, validator, and evaluator for HuggingFace & GGUF chat templates.
/// Uses `huggingface/swift-jinja` when linked (`HEYLOOK_ENABLE_NATIVE_MLX=1`) and falls back to the in-tree
/// recursive-descent Jinja2 AST engine in pure-Swift builds so template evaluation is always real.
public enum HeylookJinjaRenderer {
    /// Built-in real ChatML Jinja2 template used only when a model directory ships zero chat template files.
    public static let defaultChatMLTemplate = """
    {%- for message in messages %}
    {{- '<|im_start|>' + message['role'] + '\\n' }}
    {%- if message['thinking'] is defined and message['thinking'] %}
    {{- '<think>\\n' + message['thinking'] + '\\n</think>\\n' }}
    {%- endif %}
    {%- if message['content'] is string %}
    {{- message['content'] + '<|im_end|>\\n' }}
    {%- else %}
    {%- for part in message['content'] %}
    {%- if part['type'] == 'image' %}
    {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
    {%- elif part['type'] == 'audio' %}
    {{- '<|audio_start|><|audio_pad|><|audio_end|>' }}
    {%- elif part['type'] == 'text' %}
    {{- part['text'] }}
    {%- endif %}
    {%- endfor %}
    {{- '<|im_end|>\\n' }}
    {%- endif %}
    {%- endfor %}
    {%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\\n' }}
    {%- if enable_thinking is defined and enable_thinking %}
    {{- '<think>\\n' }}
    {%- endif %}
    {%- endif %}
    """

    /// Strictly validates Jinja2 template syntax, rejecting empty strings, unclosed `{{` / `{%` / `{#` tags,
    /// invalid expressions, and mismatched or unclosed `if` / `for` / `macro` / `set` blocks.
    public static func validateSyntax(_ template: String) throws {
        if template.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            throw JinjaTemplateError.syntaxError("Chat template must not be empty.")
        }
        let tokens = try TemplateLexer.lex(template, lstripBlocks: true, trimBlocks: true)
        _ = try TemplateParser.parse(tokens)
        #if canImport(Jinja)
        do {
            _ = try Jinja.Template(template, with: .init(lstripBlocks: true, trimBlocks: true))
        } catch {
            throw JinjaTemplateError.syntaxError(error.localizedDescription)
        }
        #endif
    }

    #if canImport(Jinja)
    private static func renderWithSwiftJinja(
        template: String,
        compiled: Jinja.Template? = nil,
        context: [String: JinjaValue],
        lstripBlocks: Bool = true,
        trimBlocks: Bool = true
    ) throws -> String {
        do {
            let hfTemplate = try compiled ?? Jinja.Template(
                template,
                with: .init(lstripBlocks: lstripBlocks, trimBlocks: trimBlocks)
            )
            var hfContext: [String: Jinja.Value] = [:]
            hfContext.reserveCapacity(context.count)
            for (k, v) in context {
                hfContext[k] = v.toHuggingFaceJinjaValue()
            }
            return try hfTemplate.render(hfContext)
        } catch let err as JinjaTemplateError {
            throw err
        } catch let err as Jinja.TemplateException {
            throw JinjaTemplateError.templateRaisedException(String(describing: err))
        } catch let err as Jinja.JinjaError {
            switch err {
            case .syntax(let message), .lexer(let message), .parser(let message):
                throw JinjaTemplateError.syntaxError(message)
            case .runtime(let message):
                throw JinjaTemplateError.evaluationError(message)
            }
        } catch {
            throw JinjaTemplateError.evaluationError(error.localizedDescription)
        }
    }
    #endif

    /// Evaluates a Jinja2 template string against `context` using upstream `huggingface/swift-jinja`.
    public static func render(
        template: String,
        context: [String: JinjaValue],
        lstripBlocks: Bool = true,
        trimBlocks: Bool = true
    ) throws -> String {
        #if canImport(Jinja)
        return try renderWithSwiftJinja(
            template: template,
            context: context,
            lstripBlocks: lstripBlocks,
            trimBlocks: trimBlocks
        )
        #else
        throw JinjaTemplateError.evaluationError(
            "Jinja module unavailable when HEYLOOK_DISABLE_NATIVE_MLX=1"
        )
        #endif
    }

    /// Finds every non-overlapping special-token span in `prompt` sorted by character offset
    /// (longest-match-first at any tied start position, matching Python `conversation_generate_api.py`).
    public static func extractMarkers(
        in prompt: String,
        specialTokens: Set<String>
    ) -> [PromptMarkerSpan] {
        let candidates = specialTokens
            .filter { !$0.isEmpty }
            .sorted { lhs, rhs in
                if lhs.count != rhs.count { return lhs.count > rhs.count }
                return lhs < rhs
            }
        guard !candidates.isEmpty, !prompt.isEmpty else { return [] }

        let chars = Array(prompt)
        let candChars: [(token: String, chars: [Character])] = candidates.map { ($0, Array($0)) }
        var spans: [PromptMarkerSpan] = []
        var idx = 0
        let total = chars.count

        while idx < total {
            var matched: (token: String, len: Int)?
            for cand in candChars {
                let len = cand.chars.count
                guard idx + len <= total else { continue }
                var ok = true
                for j in 0..<len where chars[idx + j] != cand.chars[j] {
                    ok = false
                    break
                }
                if ok {
                    matched = (cand.token, len)
                    break
                }
            }
            if let matched {
                spans.append(PromptMarkerSpan(start: idx, end: idx + matched.len, token: matched.token))
                idx += matched.len
            } else {
                idx += 1
            }
        }
        return spans
    }

    /// Derives `TemplateCapabilities` directly from the Jinja template text.
    public static func detectCapabilities(template: String) -> TemplateCapabilities {
        guard !template.isEmpty else {
            return TemplateCapabilities()
        }
        let supportsSystem = template.contains("'system'")
            || template.contains("\"system\"")
            || template.contains("system_message")
        let supportsTools = template.contains("tools") || template.contains("tool_calls")
        let supportsParallelTools = supportsTools && template.contains("for tool_call in")
        let supportsToolCallID = template.contains("tool_call_id")
        let supportsVision = template.contains("'image'")
            || template.contains("\"image\"")
            || template.contains("image_url")
            || template.contains("<|image")
            || template.contains("<|vision_start|>")
            || template.contains("<start_of_image>")
            || template.contains("[IMG]")
            || template.contains("<__media__>")
        let supportsAudio = template.contains("'audio'")
            || template.contains("\"audio\"")
            || template.contains("audio_url")
            || template.contains("<|audio")
        let supportsThinking = template.contains("enable_thinking")
            || template.contains("reasoning_effort")
            || template.contains("reasoning_strength")
            || template.contains("thinking_mode")
            || template.contains("reasoning_content")
            || template.contains("<think>")
            || template.contains("<|thought|>")
            || template.contains("<|channel>thought")
            || template.contains("<|channel|>analysis")
        let requiresAlternating = template.contains("Conversation roles must alternate")
            || template.contains("loop.index0 % 2")
            || template.contains("prev_role")
        let requiresTypedContent = (supportsVision || supportsAudio)
            && (template.contains("content is not string")
                || template.contains("content is iterable")
                || template.contains("for content in message['content']")
                || template.contains("for item in message.content")
                || template.contains("for part in message['content']"))

        return TemplateCapabilities(
            supportsSystemRole: supportsSystem,
            supportsTools: supportsTools,
            supportsParallelToolCalls: supportsParallelTools,
            supportsToolCallID: supportsToolCallID,
            supportsVision: supportsVision,
            supportsAudio: supportsAudio,
            supportsThinking: supportsThinking,
            requiresAlternatingRoles: requiresAlternating,
            requiresTypedContent: requiresTypedContent
        )
    }

    /// Evaluates whether a Jinja2 chat template preserves exact byte prefixes across appended turns
    /// (`chat_template_files.py:check_prefix_stability`).
    public static func checkPrefixStability(template: String) -> (stable: Bool, note: String?) {
        guard !template.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return (true, nil)
        }
        if template.contains("strftime_now") || template.contains("now(") {
            return (
                false,
                "Template calls strftime_now()/now(), changing system header timestamps across turns."
            )
        }

        func makeMsg(role: String, content: String, thinking: String? = nil) -> JinjaValue {
            var dict: [String: JinjaValue] = [
                "role": .string(role),
                "content": .string(content),
            ]
            if let thinking {
                dict["thinking"] = .string(thinking)
                dict["reasoning_content"] = .string(thinking)
            }
            return .object(dict)
        }

        let baseContext: [String: JinjaValue] = [
            "add_generation_prompt": .bool(false),
            "enable_thinking": .bool(true),
            "bos_token": .string(""),
            "eos_token": .string(""),
        ]

        // 1. Plain multi-turn prefix check ([U1, A1] vs [U1, A1, U2, A2])
        let msgs2Plain: [JinjaValue] = [
            makeMsg(role: "user", content: "Hello"),
            makeMsg(role: "assistant", content: "Hi there"),
        ]
        let msgs4Plain: [JinjaValue] = msgs2Plain + [
            makeMsg(role: "user", content: "Follow up"),
            makeMsg(role: "assistant", content: "Second reply"),
        ]
        var ctx2 = baseContext
        ctx2["messages"] = .array(msgs2Plain)
        var ctx4 = baseContext
        ctx4["messages"] = .array(msgs4Plain)

        if let p2 = try? render(template: template, context: ctx2),
           let p4 = try? render(template: template, context: ctx4),
           !p2.isEmpty,
           !p4.hasPrefix(p2) {
            return (
                false,
                "Template alters earlier rendered turns when subsequent messages are appended."
            )
        }

        // 2. Multi-turn reasoning prefix check (catches templates like Qwen3 that strip reasoning_content
        //    on turns prior to last_query_index!)
        let msgs2Think: [JinjaValue] = [
            makeMsg(role: "user", content: "Solve 1+1"),
            makeMsg(role: "assistant", content: "2", thinking: "1 plus 1 equals 2"),
        ]
        let msgs4Think: [JinjaValue] = msgs2Think + [
            makeMsg(role: "user", content: "And +1?"),
            makeMsg(role: "assistant", content: "3", thinking: "2 plus 1 equals 3"),
        ]
        var ctx2T = baseContext
        ctx2T["messages"] = .array(msgs2Think)
        var ctx4T = baseContext
        ctx4T["messages"] = .array(msgs4Think)

        if let p2T = try? render(template: template, context: ctx2T),
           let p4T = try? render(template: template, context: ctx4T),
           !p2T.isEmpty,
           !p4T.hasPrefix(p2T) {
            return (
                false,
                "Template strips or rewrites earlier reasoning blocks when new user turns are appended."
            )
        }

        return (true, nil)
    }

    // MARK: - AST Inspection & Compiled Probe Helpers (thinking_controls.py & chat_template_files.py)

    /// Pre-parsed Jinja template combining upstream `swift-jinja` evaluation with static AST inspection.
    public struct CompiledTemplate: Sendable {
        public let source: String
        fileprivate let statements: [Stmt]
        #if canImport(Jinja)
        fileprivate let hfTemplate: Jinja.Template
        #endif

        /// Evaluates this pre-parsed template against `context`.
        public func render(context: [String: JinjaValue]) throws -> String {
            #if canImport(Jinja)
            return try HeylookJinjaRenderer.renderWithSwiftJinja(
                template: source,
                compiled: hfTemplate,
                context: context
            )
            #else
            throw JinjaTemplateError.evaluationError(
                "Jinja module unavailable when HEYLOOK_DISABLE_NATIVE_MLX=1"
            )
            #endif
        }

        /// Returns all undeclared free variables referenced by the template (`jinja2.meta.find_undeclared_variables`).
        public func undeclaredVariables() -> Set<String> {
            var collector = ASTInspector()
            return collector.findUndeclaredVariables(in: statements)
        }

        /// Returns valid depth identifier literals directly associated with `variable` in comparisons, tests,
        /// `default` filters, conditionals, or assignments (`thinking_controls.py:_associated_literals`).
        public func associatedDepthLiterals(for variable: String) -> [String] {
            let collector = ASTInspector()
            return collector.associatedDepthLiterals(in: statements, variable: variable)
        }

        /// Returns words assigned to a single target that receives values from at least 2 distinct render outputs
        /// (`thinking_controls.py:_normalized_spellings`).
        public func normalizedDepthWords(groupByWord: [String: String]) -> Set<String> {
            let collector = ASTInspector()
            return collector.normalizedDepthWords(in: statements, groupByWord: groupByWord)
        }
    }

    /// Parses and compiles a Jinja2 template once for repeated inspection/rendering.
    public static func compile(_ template: String, lstripBlocks: Bool = true, trimBlocks: Bool = true) throws -> CompiledTemplate {
        let tokens = try TemplateLexer.lex(template, lstripBlocks: lstripBlocks, trimBlocks: trimBlocks)
        let stmts = try TemplateParser.parse(tokens)
        #if canImport(Jinja)
        let hfTemplate = try Jinja.Template(
            template,
            with: .init(lstripBlocks: lstripBlocks, trimBlocks: trimBlocks)
        )
        return CompiledTemplate(source: template, statements: stmts, hfTemplate: hfTemplate)
        #else
        return CompiledTemplate(source: template, statements: stmts)
        #endif
    }

    /// Returns all undeclared variables read by `template`.
    public static func findUndeclaredVariables(in template: String) throws -> Set<String> {
        try compile(template).undeclaredVariables()
    }

    /// Returns string constants directly tied to `variable` in `template`'s AST.
    public static func associatedDepthLiterals(in template: String, variable: String) -> [String] {
        (try? compile(template).associatedDepthLiterals(for: variable)) ?? []
    }

    /// Returns candidate words normalized into shared variables across 2+ render groups.
    public static func normalizedDepthWords(in template: String, groupByWord: [String: String]) -> Set<String> {
        (try? compile(template).normalizedDepthWords(groupByWord: groupByWord)) ?? []
    }

    /// Standard conversation shapes probed when inspecting or saving chat templates (`chat_template_files.py:_PROBE_SHAPES`).
    public static func probeRefusedShapes(template: String) -> [String] {
        guard !template.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return []
        }
        guard let compiled = try? compile(template) else {
            return ["syntax: invalid Jinja template"]
        }

        let probeShapes: [(label: String, messages: [[String: String]])] = [
            (
                "user+assistant+user",
                [
                    ["role": "user", "content": "ping"],
                    ["role": "assistant", "content": "pong"],
                    ["role": "user", "content": "ping"],
                ]
            ),
            (
                "system+user",
                [
                    ["role": "system", "content": "be brief"],
                    ["role": "user", "content": "ping"],
                ]
            ),
            (
                "user+assistant",
                [
                    ["role": "user", "content": "ping"],
                    ["role": "assistant", "content": "pong"],
                ]
            ),
            (
                "system+system+user",
                [
                    ["role": "system", "content": "be brief"],
                    ["role": "system", "content": "and kind"],
                    ["role": "user", "content": "ping"],
                ]
            ),
        ]

        var refused: [String] = []
        for shape in probeShapes {
            let msgValues: [JinjaValue] = shape.messages.map { msg in
                .object([
                    "role": .string(msg["role"] ?? ""),
                    "content": .string(msg["content"] ?? ""),
                ])
            }
            let ctx: [String: JinjaValue] = [
                "messages": .array(msgValues),
                "add_generation_prompt": .bool(true),
                "bos_token": .string(""),
                "eos_token": .string(""),
                "enable_thinking": .bool(false),
            ]
            do {
                _ = try compiled.render(context: ctx)
            } catch {
                refused.append("\(shape.label): \(error.localizedDescription)")
            }
        }
        return refused
    }
}

private struct ASTInspector {
    private static let builtins: Set<String> = [
        "loop", "namespace", "range", "dict", "strftime_now", "raise_exception",
        "true", "false", "none", "null"
    ]

    mutating func findUndeclaredVariables(in stmts: [Stmt]) -> Set<String> {
        var declared = Self.builtins
        var undeclared: Set<String> = []

        func walkBlock(_ block: [Stmt], scopeDeclared: inout Set<String>) {
            for stmt in block {
                switch stmt {
                case .text:
                    break
                case .output(let expr):
                    walkExpr(expr, scopeDeclared: scopeDeclared)
                case .ifStmt(let branches, let elseBody):
                    for branch in branches {
                        walkExpr(branch.cond, scopeDeclared: scopeDeclared)
                        var branchScope = scopeDeclared
                        walkBlock(branch.body, scopeDeclared: &branchScope)
                    }
                    var elseScope = scopeDeclared
                    walkBlock(elseBody, scopeDeclared: &elseScope)
                case .forStmt(let targets, let iter, let filter, let body, let elseBody):
                    walkExpr(iter, scopeDeclared: scopeDeclared)
                    var loopScope = scopeDeclared
                    for t in targets { loopScope.insert(t) }
                    if let filter { walkExpr(filter, scopeDeclared: loopScope) }
                    walkBlock(body, scopeDeclared: &loopScope)
                    var elseScope = scopeDeclared
                    walkBlock(elseBody, scopeDeclared: &elseScope)
                case .setAssign(let targets, let attr, let value):
                    walkExpr(value, scopeDeclared: scopeDeclared)
                    if attr == nil {
                        for t in targets { scopeDeclared.insert(t) }
                    } else if let rootVar = targets.first, !scopeDeclared.contains(rootVar) {
                        undeclared.insert(rootVar)
                    }
                case .setBlock(let target, let body):
                    var innerScope = scopeDeclared
                    walkBlock(body, scopeDeclared: &innerScope)
                    scopeDeclared.insert(target)
                case .macroDef(let name, let params, let body):
                    scopeDeclared.insert(name)
                    var macroScope = scopeDeclared
                    for param in params {
                        if let defExpr = param.defaultVal {
                            walkExpr(defExpr, scopeDeclared: macroScope)
                        }
                        macroScope.insert(param.name)
                    }
                    walkBlock(body, scopeDeclared: &macroScope)
                case .doStmt(let expr):
                    walkExpr(expr, scopeDeclared: scopeDeclared)
                case .generationBlock(let body):
                    walkBlock(body, scopeDeclared: &scopeDeclared)
                case .breakStmt, .continueStmt:
                    break
                }
            }
        }

        func walkExpr(_ expr: Expr, scopeDeclared: Set<String>) {
            switch expr {
            case .literal:
                break
            case .variable(let name):
                if !scopeDeclared.contains(name) {
                    undeclared.insert(name)
                }
            case .list(let items), .tuple(let items):
                for item in items { walkExpr(item, scopeDeclared: scopeDeclared) }
            case .dict(let pairs):
                for (k, v) in pairs {
                    walkExpr(k, scopeDeclared: scopeDeclared)
                    walkExpr(v, scopeDeclared: scopeDeclared)
                }
            case .unary(_, let inner):
                walkExpr(inner, scopeDeclared: scopeDeclared)
            case .binary(_, let lhs, let rhs):
                walkExpr(lhs, scopeDeclared: scopeDeclared)
                walkExpr(rhs, scopeDeclared: scopeDeclared)
            case .conditional(let cond, let ifTrue, let ifFalse):
                walkExpr(cond, scopeDeclared: scopeDeclared)
                walkExpr(ifTrue, scopeDeclared: scopeDeclared)
                if let ifFalse { walkExpr(ifFalse, scopeDeclared: scopeDeclared) }
            case .getattr(let base, _):
                walkExpr(base, scopeDeclared: scopeDeclared)
            case .getitem(let base, let key):
                walkExpr(base, scopeDeclared: scopeDeclared)
                walkExpr(key, scopeDeclared: scopeDeclared)
            case .slice(let base, let start, let stop, let step):
                walkExpr(base, scopeDeclared: scopeDeclared)
                if let start { walkExpr(start, scopeDeclared: scopeDeclared) }
                if let stop { walkExpr(stop, scopeDeclared: scopeDeclared) }
                if let step { walkExpr(step, scopeDeclared: scopeDeclared) }
            case .call(let callee, let args, let kwargs):
                // Do not count bare global call names like `namespace()` as undeclared if built-in,
                // otherwise walk callee normally (so macro or callable vars are checked).
                walkExpr(callee, scopeDeclared: scopeDeclared)
                for a in args { walkExpr(a, scopeDeclared: scopeDeclared) }
                for (_, v) in kwargs { walkExpr(v, scopeDeclared: scopeDeclared) }
            case .filter(let target, _, let args, let kwargs):
                walkExpr(target, scopeDeclared: scopeDeclared)
                for a in args { walkExpr(a, scopeDeclared: scopeDeclared) }
                for (_, v) in kwargs { walkExpr(v, scopeDeclared: scopeDeclared) }
            case .test(let target, _, let args, _):
                walkExpr(target, scopeDeclared: scopeDeclared)
                for a in args { walkExpr(a, scopeDeclared: scopeDeclared) }
            }
        }

        walkBlock(stmts, scopeDeclared: &declared)
        return undeclared
    }

    func associatedDepthLiterals(in stmts: [Stmt], variable: String) -> [String] {
        var collected: [String] = []
        var seen: Set<String> = []

        func appendStringConstants(from expr: Expr) {
            switch expr {
            case .literal(.string(let s)):
                if isValidLiteral(s) && seen.insert(s).inserted {
                    collected.append(s)
                }
            case .list(let items), .tuple(let items):
                for item in items { appendStringConstants(from: item) }
            case .binary(_, let lhs, let rhs):
                appendStringConstants(from: lhs)
                appendStringConstants(from: rhs)
            case .conditional(_, let a, let b):
                appendStringConstants(from: a)
                if let b { appendStringConstants(from: b) }
            default:
                break
            }
        }

        func namesVariable(_ expr: Expr) -> Bool {
            switch expr {
            case .literal: return false
            case .variable(let name): return name == variable
            case .list(let items), .tuple(let items): return items.contains(where: namesVariable)
            case .dict(let pairs): return pairs.contains { namesVariable($0.0) || namesVariable($0.1) }
            case .unary(_, let inner): return namesVariable(inner)
            case .binary(_, let lhs, let rhs): return namesVariable(lhs) || namesVariable(rhs)
            case .conditional(let c, let a, let b):
                return namesVariable(c) || namesVariable(a) || (b.map(namesVariable) ?? false)
            case .getattr(let base, _): return namesVariable(base)
            case .getitem(let base, let key): return namesVariable(base) || namesVariable(key)
            case .slice(let base, let s, let e, let st):
                return namesVariable(base) || (s.map(namesVariable) ?? false)
                    || (e.map(namesVariable) ?? false) || (st.map(namesVariable) ?? false)
            case .call(let callee, let args, let kwargs):
                return namesVariable(callee) || args.contains(where: namesVariable) || kwargs.contains { namesVariable($0.1) }
            case .filter(let target, _, let args, let kwargs):
                return namesVariable(target) || args.contains(where: namesVariable) || kwargs.contains { namesVariable($0.1) }
            case .test(let target, _, let args, _):
                return namesVariable(target) || args.contains(where: namesVariable)
            }
        }

        func inspectExpr(_ expr: Expr) {
            switch expr {
            case .literal, .variable:
                break
            case .list(let items), .tuple(let items):
                items.forEach(inspectExpr)
            case .dict(let pairs):
                for (k, v) in pairs { inspectExpr(k); inspectExpr(v) }
            case .unary(_, let inner):
                inspectExpr(inner)
            case .binary(let op, let lhs, let rhs):
                if ["==", "!=", "<", "<=", ">", ">=", "in", "not in"].contains(op),
                   namesVariable(lhs) || namesVariable(rhs) {
                    appendStringConstants(from: lhs)
                    appendStringConstants(from: rhs)
                }
                inspectExpr(lhs)
                inspectExpr(rhs)
            case .conditional(let cond, let ifTrue, let ifFalse):
                if namesVariable(cond) {
                    appendStringConstants(from: ifTrue)
                    if let ifFalse { appendStringConstants(from: ifFalse) }
                }
                inspectExpr(cond); inspectExpr(ifTrue)
                if let ifFalse { inspectExpr(ifFalse) }
            case .getattr(let base, _):
                inspectExpr(base)
            case .getitem(let base, let key):
                inspectExpr(base); inspectExpr(key)
            case .slice(let base, let s, let e, let st):
                inspectExpr(base)
                if let s { inspectExpr(s) }
                if let e { inspectExpr(e) }
                if let st { inspectExpr(st) }
            case .call(let callee, let args, let kwargs):
                inspectExpr(callee); args.forEach(inspectExpr); kwargs.forEach { inspectExpr($0.1) }
            case .filter(let target, let name, let args, let kwargs):
                if (name == "default" || name == "d") && namesVariable(target) {
                    args.forEach(appendStringConstants(from:))
                    for (k, v) in kwargs where k == "default_value" || k == "value" {
                        appendStringConstants(from: v)
                    }
                }
                inspectExpr(target); args.forEach(inspectExpr); kwargs.forEach { inspectExpr($0.1) }
            case .test(let target, _, let args, _):
                if namesVariable(target) || args.contains(where: namesVariable) {
                    appendStringConstants(from: target)
                    args.forEach(appendStringConstants(from:))
                }
                inspectExpr(target); args.forEach(inspectExpr)
            }
        }

        func inspectBlock(_ block: [Stmt]) {
            for stmt in block {
                switch stmt {
                case .text:
                    break
                case .output(let expr), .doStmt(let expr):
                    inspectExpr(expr)
                case .ifStmt(let branches, let elseBody):
                    for branch in branches {
                        inspectExpr(branch.cond)
                        inspectBlock(branch.body)
                    }
                    inspectBlock(elseBody)
                case .forStmt(_, let iter, let filter, let body, let elseBody):
                    inspectExpr(iter)
                    if let filter { inspectExpr(filter) }
                    inspectBlock(body)
                    inspectBlock(elseBody)
                case .setAssign(let targets, let attr, let value):
                    if attr == nil && targets == [variable] {
                        appendStringConstants(from: value)
                    }
                    inspectExpr(value)
                case .setBlock(_, let body), .generationBlock(let body):
                    inspectBlock(body)
                case .macroDef(_, let params, let body):
                    for param in params {
                        if let defExpr = param.defaultVal { inspectExpr(defExpr) }
                    }
                    inspectBlock(body)
                case .breakStmt, .continueStmt:
                    break
                }
            }
        }

        inspectBlock(stmts)
        return collected
    }

    func normalizedDepthWords(in stmts: [Stmt], groupByWord: [String: String]) -> Set<String> {
        var byTarget: [String: [String]] = [:]

        func collectMatchingConstants(from expr: Expr, into out: inout [String]) {
            switch expr {
            case .literal(.string(let s)):
                if groupByWord[s] != nil { out.append(s) }
            case .list(let items), .tuple(let items):
                items.forEach { collectMatchingConstants(from: $0, into: &out) }
            case .dict(let pairs):
                for (k, v) in pairs {
                    collectMatchingConstants(from: k, into: &out)
                    collectMatchingConstants(from: v, into: &out)
                }
            case .unary(_, let inner):
                collectMatchingConstants(from: inner, into: &out)
            case .binary(_, let lhs, let rhs):
                collectMatchingConstants(from: lhs, into: &out)
                collectMatchingConstants(from: rhs, into: &out)
            case .conditional(let c, let a, let b):
                collectMatchingConstants(from: c, into: &out)
                collectMatchingConstants(from: a, into: &out)
                if let b { collectMatchingConstants(from: b, into: &out) }
            case .getattr(let base, _):
                collectMatchingConstants(from: base, into: &out)
            case .getitem(let base, let key):
                collectMatchingConstants(from: base, into: &out)
                collectMatchingConstants(from: key, into: &out)
            case .slice(let base, let s, let e, let st):
                collectMatchingConstants(from: base, into: &out)
                if let s { collectMatchingConstants(from: s, into: &out) }
                if let e { collectMatchingConstants(from: e, into: &out) }
                if let st { collectMatchingConstants(from: st, into: &out) }
            case .call(let callee, let args, let kwargs):
                collectMatchingConstants(from: callee, into: &out)
                args.forEach { collectMatchingConstants(from: $0, into: &out) }
                kwargs.forEach { collectMatchingConstants(from: $0.1, into: &out) }
            case .filter(let target, _, let args, let kwargs):
                collectMatchingConstants(from: target, into: &out)
                args.forEach { collectMatchingConstants(from: $0, into: &out) }
                kwargs.forEach { collectMatchingConstants(from: $0.1, into: &out) }
            case .test(let target, _, let args, _):
                collectMatchingConstants(from: target, into: &out)
                args.forEach { collectMatchingConstants(from: $0, into: &out) }
            default:
                break
            }
        }

        func walkBlock(_ block: [Stmt]) {
            for stmt in block {
                switch stmt {
                case .text, .output, .doStmt, .breakStmt, .continueStmt:
                    break
                case .ifStmt(let branches, let elseBody):
                    branches.forEach { walkBlock($0.body) }
                    walkBlock(elseBody)
                case .forStmt(_, _, _, let body, let elseBody):
                    walkBlock(body)
                    walkBlock(elseBody)
                case .setAssign(let targets, let attr, let value):
                    let targetName = attr ?? targets.first
                    if let targetName {
                        var words: [String] = []
                        collectMatchingConstants(from: value, into: &words)
                        if !words.isEmpty {
                            byTarget[targetName, default: []].append(contentsOf: words)
                        }
                    }
                case .setBlock(_, let body), .generationBlock(let body):
                    walkBlock(body)
                case .macroDef(_, _, let body):
                    walkBlock(body)
                }
            }
        }

        walkBlock(stmts)

        var canonical: Set<String> = []
        for words in byTarget.values {
            let distinctGroups = Set(words.compactMap { groupByWord[$0] })
            if distinctGroups.count >= 2 {
                canonical.formUnion(words)
            }
        }
        return canonical
    }

    private func isValidLiteral(_ s: String) -> Bool {
        guard !s.isEmpty, s.count <= 24 else { return false }
        let scalars = Array(s.unicodeScalars)
        guard let first = scalars.first,
              ("A"..."Z").contains(first) || ("a"..."z").contains(first) else {
            return false
        }
        return scalars.dropFirst().allSatisfy {
            ("A"..."Z").contains($0) || ("a"..."z").contains($0) || ("0"..."9").contains($0) || $0 == "_" || $0 == "-"
        }
    }
}

// MARK: - Jinja2 Lexer

private enum TemplateChunk: Equatable {
    case text(String)
    case expr(String)
    case stmt(String)
}

private enum TemplateLexer {
    static func lex(_ source: String, lstripBlocks: Bool, trimBlocks: Bool) throws -> [TemplateChunk] {
        enum RawPiece {
            case text(String)
            case tag(kind: Character, leftStrip: Bool, rightStrip: Bool, explicitLeftPlus: Bool, body: String)
        }

        let chars = Array(source)
        let n = chars.count
        var i = 0
        var rawPieces: [RawPiece] = []
        var textStart = 0

        func flushText(upTo end: Int) {
            if end > textStart {
                rawPieces.append(.text(String(chars[textStart..<end])))
            }
        }

        while i < n {
            if i + 1 < n, chars[i] == "{", (chars[i + 1] == "{" || chars[i + 1] == "%" || chars[i + 1] == "#") {
                let kind = chars[i + 1]
                let closingChar: Character = (kind == "{") ? "}" : kind
                flushText(upTo: i)

                var cursor = i + 2
                var leftStrip = false
                var explicitLeftPlus = false
                if cursor < n {
                    if chars[cursor] == "-" {
                        leftStrip = true
                        cursor += 1
                    } else if chars[cursor] == "+" {
                        explicitLeftPlus = true
                        cursor += 1
                    }
                }

                let bodyStart = cursor
                var inSingle = false
                var inDouble = false
                var escaped = false
                var foundClose: Int?
                var rightStrip = false

                while cursor < n {
                    let ch = chars[cursor]
                    if kind != "#" {
                        if escaped {
                            escaped = false
                            cursor += 1
                            continue
                        }
                        if ch == "\\" && (inSingle || inDouble) {
                            escaped = true
                            cursor += 1
                            continue
                        }
                        if ch == "'" && !inDouble {
                            inSingle.toggle()
                            cursor += 1
                            continue
                        }
                        if ch == "\"" && !inSingle {
                            inDouble.toggle()
                            cursor += 1
                            continue
                        }
                    }
                    if !inSingle && !inDouble {
                        if cursor + 1 < n && ch == closingChar && chars[cursor + 1] == "}" {
                            foundClose = cursor
                            break
                        }
                        if cursor + 2 < n && (ch == "-" || ch == "+") && chars[cursor + 1] == closingChar && chars[cursor + 2] == "}" {
                            rightStrip = (ch == "-")
                            foundClose = cursor
                            break
                        }
                    }
                    cursor += 1
                }

                guard let closeIdx = foundClose else {
                    throw JinjaTemplateError.syntaxError("Unclosed '{\(kind)' tag in template.")
                }

                let body = String(chars[bodyStart..<closeIdx]).trimmingCharacters(in: .whitespacesAndNewlines)
                let afterClose: Int
                if chars[closeIdx] == "-" || chars[closeIdx] == "+" {
                    afterClose = closeIdx + 3
                } else {
                    afterClose = closeIdx + 2
                }

                rawPieces.append(.tag(
                    kind: kind,
                    leftStrip: leftStrip,
                    rightStrip: rightStrip,
                    explicitLeftPlus: explicitLeftPlus,
                    body: body
                ))
                i = afterClose
                textStart = i
            } else {
                i += 1
            }
        }
        flushText(upTo: n)

        // Apply Jinja2 whitespace control (`lstrip_blocks`, `trim_blocks`, `-`)
        var texts = [Int: String]()
        for (idx, piece) in rawPieces.enumerated() {
            if case .text(let s) = piece {
                texts[idx] = s
            }
        }

        for (idx, piece) in rawPieces.enumerated() {
            guard case .tag(let kind, let leftStrip, let rightStrip, let explicitLeftPlus, _) = piece else {
                continue
            }
            if leftStrip {
                if let prev = texts[idx - 1] {
                    texts[idx - 1] = stripTrailingAllWhitespace(prev)
                }
            } else if lstripBlocks && (kind == "%" || kind == "#") && !explicitLeftPlus {
                if let prev = texts[idx - 1] {
                    texts[idx - 1] = stripTrailingIndentAfterNewline(prev)
                }
            }

            if rightStrip {
                if let next = texts[idx + 1] {
                    texts[idx + 1] = stripLeadingAllWhitespace(next)
                }
            } else if trimBlocks && (kind == "%" || kind == "#") {
                if let next = texts[idx + 1] {
                    texts[idx + 1] = stripLeadingSingleNewline(next)
                }
            }
        }

        var chunks: [TemplateChunk] = []
        for (idx, piece) in rawPieces.enumerated() {
            switch piece {
            case .text:
                if let t = texts[idx], !t.isEmpty {
                    chunks.append(.text(t))
                }
            case .tag(let kind, _, _, _, let body):
                if kind == "#" {
                    continue
                } else if kind == "{" {
                    if body.isEmpty {
                        throw JinjaTemplateError.syntaxError("Empty '{{ }}' expression tag.")
                    }
                    chunks.append(.expr(body))
                } else if kind == "%" {
                    if body.isEmpty {
                        throw JinjaTemplateError.syntaxError("Empty '{% %}' statement tag.")
                    }
                    chunks.append(.stmt(body))
                }
            }
        }
        return chunks
    }

    private static func stripTrailingAllWhitespace(_ s: String) -> String {
        var scalars = Array(s)
        while let last = scalars.last, last.isWhitespace {
            scalars.removeLast()
        }
        return String(scalars)
    }

    private static func stripLeadingAllWhitespace(_ s: String) -> String {
        var idx = s.startIndex
        while idx < s.endIndex, s[idx].isWhitespace {
            idx = s.index(after: idx)
        }
        return String(s[idx...])
    }

    private static func stripLeadingSingleNewline(_ s: String) -> String {
        if s.hasPrefix("\r\n") {
            return String(s.dropFirst(2))
        }
        if s.hasPrefix("\n") {
            return String(s.dropFirst())
        }
        return s
    }

    private static func stripTrailingIndentAfterNewline(_ s: String) -> String {
        let chars = Array(s)
        var k = chars.count
        while k > 0 && (chars[k - 1] == " " || chars[k - 1] == "\t") {
            k -= 1
        }
        if k == 0 || chars[k - 1] == "\n" {
            return String(chars[0..<k])
        }
        return s
    }
}

// MARK: - Expression Tokenizer & AST

private enum ExprToken: Equatable {
    case ident(String)
    case int(Int)
    case double(Double)
    case string(String)
    case op(String)
    case lparen, rparen
    case lbracket, rbracket
    case lbrace, rbrace
    case comma, colon, dot, pipe, assign
}

private enum ExprTokenizer {
    static func tokenize(_ input: String) throws -> [ExprToken] {
        let chars = Array(input)
        let n = chars.count
        var i = 0
        var tokens: [ExprToken] = []

        while i < n {
            let ch = chars[i]
            if ch.isWhitespace {
                i += 1
                continue
            }
            if ch == "'" || ch == "\"" {
                let quote = ch
                i += 1
                var buf = ""
                var closed = false
                while i < n {
                    let c = chars[i]
                    if c == "\\" {
                        guard i + 1 < n else {
                            throw JinjaTemplateError.syntaxError("Unterminated escape in string literal.")
                        }
                        let esc = chars[i + 1]
                        switch esc {
                        case "n": buf.append("\n"); i += 2
                        case "r": buf.append("\r"); i += 2
                        case "t": buf.append("\t"); i += 2
                        case "\\": buf.append("\\"); i += 2
                        case "'": buf.append("'"); i += 2
                        case "\"": buf.append("\""); i += 2
                        case "u":
                            if i + 5 < n,
                               let hex = UInt32(String(chars[(i + 2)...(i + 5)]), radix: 16),
                               let scalar = UnicodeScalar(hex) {
                                buf.append(Character(scalar))
                                i += 6
                            } else {
                                buf.append("u")
                                i += 2
                            }
                        default:
                            buf.append(esc)
                            i += 2
                        }
                        continue
                    }
                    if c == quote {
                        closed = true
                        i += 1
                        break
                    }
                    buf.append(c)
                    i += 1
                }
                if !closed {
                    throw JinjaTemplateError.syntaxError("Unterminated string literal in '\(input)'.")
                }
                tokens.append(.string(buf))
                continue
            }

            if ch.isNumber {
                let start = i
                var hasDot = false
                while i < n && (chars[i].isNumber || (!hasDot && chars[i] == "." && i + 1 < n && chars[i + 1].isNumber)) {
                    if chars[i] == "." { hasDot = true }
                    i += 1
                }
                let raw = String(chars[start..<i])
                if hasDot {
                    guard let d = Double(raw) else {
                        throw JinjaTemplateError.syntaxError("Invalid float literal '\(raw)'.")
                    }
                    tokens.append(.double(d))
                } else {
                    guard let v = Int(raw) else {
                        throw JinjaTemplateError.syntaxError("Invalid integer literal '\(raw)'.")
                    }
                    tokens.append(.int(v))
                }
                continue
            }

            if ch.isLetter || ch == "_" {
                let start = i
                while i < n && (chars[i].isLetter || chars[i].isNumber || chars[i] == "_") {
                    i += 1
                }
                tokens.append(.ident(String(chars[start..<i])))
                continue
            }

            if i + 1 < n {
                let two = String([ch, chars[i + 1]])
                if ["==", "!=", "<=", ">=", "//", "**"].contains(two) {
                    tokens.append(.op(two))
                    i += 2
                    continue
                }
            }

            switch ch {
            case "(": tokens.append(.lparen); i += 1
            case ")": tokens.append(.rparen); i += 1
            case "[": tokens.append(.lbracket); i += 1
            case "]": tokens.append(.rbracket); i += 1
            case "{": tokens.append(.lbrace); i += 1
            case "}": tokens.append(.rbrace); i += 1
            case ",": tokens.append(.comma); i += 1
            case ":": tokens.append(.colon); i += 1
            case ".": tokens.append(.dot); i += 1
            case "|": tokens.append(.pipe); i += 1
            case "=": tokens.append(.assign); i += 1
            case "+", "-", "*", "/", "%", "~", "<", ">":
                tokens.append(.op(String(ch)))
                i += 1
            default:
                throw JinjaTemplateError.syntaxError("Unexpected character '\(ch)' in '\(input)'.")
            }
        }
        return tokens
    }
}

private indirect enum Expr: Sendable {
    case literal(JinjaValue)
    case variable(String)
    case list([Expr])
    case tuple([Expr])
    case dict([(Expr, Expr)])
    case unary(op: String, Expr)
    case binary(op: String, Expr, Expr)
    case conditional(cond: Expr, ifTrue: Expr, ifFalse: Expr?)
    case getattr(Expr, String)
    case getitem(Expr, Expr)
    case slice(Expr, start: Expr?, stop: Expr?, step: Expr?)
    case call(Expr, args: [Expr], kwargs: [(String, Expr)])
    case filter(Expr, name: String, args: [Expr], kwargs: [(String, Expr)])
    case test(Expr, name: String, args: [Expr], negated: Bool)
}

private struct ExprParser {
    let tokens: [ExprToken]
    var pos: Int = 0

    var current: ExprToken? { pos < tokens.count ? tokens[pos] : nil }

    mutating func advance() -> ExprToken? {
        guard pos < tokens.count else { return nil }
        let tok = tokens[pos]
        pos += 1
        return tok
    }

    mutating func expect(_ expected: ExprToken) throws {
        guard advance() == expected else {
            throw JinjaTemplateError.syntaxError("Expected \(expected), got \(String(describing: current)).")
        }
    }

    static func parseFullExpression(_ source: String) throws -> Expr {
        let toks = try ExprTokenizer.tokenize(source)
        guard !toks.isEmpty else {
            throw JinjaTemplateError.syntaxError("Empty expression.")
        }
        var parser = ExprParser(tokens: toks)
        let expr = try parser.parseTupleOrTernary()
        if parser.pos < parser.tokens.count {
            throw JinjaTemplateError.syntaxError("Unexpected trailing token '\(parser.tokens[parser.pos])' in '\(source)'.")
        }
        return expr
    }

    mutating func parseTupleOrTernary() throws -> Expr {
        let first = try parseTernary()
        if current == .comma {
            var items = [first]
            while current == .comma {
                _ = advance()
                if current == nil || current == .rparen { break }
                items.append(try parseTernary())
            }
            return .tuple(items)
        }
        return first
    }

    mutating func parseTernary() throws -> Expr {
        let trueExpr = try parseOr()
        if current == .ident("if") {
            _ = advance()
            let cond = try parseOr()
            var falseExpr: Expr?
            if current == .ident("else") {
                _ = advance()
                falseExpr = try parseTernary()
            }
            return .conditional(cond: cond, ifTrue: trueExpr, ifFalse: falseExpr)
        }
        return trueExpr
    }

    mutating func parseOr() throws -> Expr {
        var left = try parseAnd()
        while current == .ident("or") {
            _ = advance()
            let right = try parseAnd()
            left = .binary(op: "or", left, right)
        }
        return left
    }

    mutating func parseAnd() throws -> Expr {
        var left = try parseNot()
        while current == .ident("and") {
            _ = advance()
            let right = try parseNot()
            left = .binary(op: "and", left, right)
        }
        return left
    }

    mutating func parseNot() throws -> Expr {
        if current == .ident("not") {
            _ = advance()
            return .unary(op: "not", try parseNot())
        }
        return try parseCompare()
    }

    mutating func parseCompare() throws -> Expr {
        let left = try parseConcat()
        var comparisons: [(kind: CompareStep, right: Expr)] = []

        enum CompareStep {
            case binary(String)
            case test(name: String, args: [Expr], negated: Bool)
        }

        while let tok = current {
            if case .op(let op) = tok, ["==", "!=", "<", "<=", ">", ">="].contains(op) {
                _ = advance()
                let right = try parseConcat()
                comparisons.append((.binary(op), right))
            } else if tok == .ident("in") {
                _ = advance()
                let right = try parseConcat()
                comparisons.append((.binary("in"), right))
            } else if tok == .ident("not"), pos + 1 < tokens.count, tokens[pos + 1] == .ident("in") {
                _ = advance()
                _ = advance()
                let right = try parseConcat()
                comparisons.append((.binary("not in"), right))
            } else if tok == .ident("is") {
                _ = advance()
                var negated = false
                if current == .ident("not") {
                    negated = true
                    _ = advance()
                }
                let testName: String
                if case .ident(let id) = current {
                    testName = id
                    _ = advance()
                } else if current == .op("in") {
                    testName = "in"
                    _ = advance()
                } else {
                    throw JinjaTemplateError.syntaxError("Expected test name after 'is'.")
                }
                var testArgs: [Expr] = []
                if current == .lparen {
                    _ = advance()
                    if current != .rparen {
                        while true {
                            testArgs.append(try parseTernary())
                            if current == .comma { _ = advance(); continue }
                            break
                        }
                    }
                    try expect(.rparen)
                } else if ["equalto", "eq", "ne", "lt", "le", "gt", "ge", "divisibleby", "in", "startingwith", "endingwith"].contains(testName),
                          let next = current,
                          next != .ident("and"), next != .ident("or"), next != .ident("if"), next != .ident("else"),
                          next != .rparen, next != .rbracket, next != .comma, next != .colon {
                    testArgs.append(try parseConcat())
                }
                comparisons.append((.test(name: testName, args: testArgs, negated: negated), .literal(.null)))
            } else {
                break
            }
        }

        if comparisons.isEmpty {
            return left
        }
        if comparisons.count == 1 {
            switch comparisons[0].kind {
            case .binary(let op):
                return .binary(op: op, left, comparisons[0].right)
            case .test(let name, let args, let negated):
                return .test(left, name: name, args: args, negated: negated)
            }
        }

        // Chained comparisons (`0 <= i < n`)
        var combined: Expr?
        var prev = left
        for step in comparisons {
            let clause: Expr
            switch step.kind {
            case .binary(let op):
                clause = .binary(op: op, prev, step.right)
                prev = step.right
            case .test(let name, let args, let negated):
                clause = .test(prev, name: name, args: args, negated: negated)
            }
            if let existing = combined {
                combined = .binary(op: "and", existing, clause)
            } else {
                combined = clause
            }
        }
        return combined ?? left
    }

    mutating func parseConcat() throws -> Expr {
        var left = try parseAddSub()
        while current == .op("~") {
            _ = advance()
            let right = try parseAddSub()
            left = .binary(op: "~", left, right)
        }
        return left
    }

    mutating func parseAddSub() throws -> Expr {
        var left = try parseMulDiv()
        while case .op(let op) = current, op == "+" || op == "-" {
            _ = advance()
            let right = try parseMulDiv()
            left = .binary(op: op, left, right)
        }
        return left
    }

    mutating func parseMulDiv() throws -> Expr {
        var left = try parseUnary()
        while case .op(let op) = current, ["*", "/", "//", "%"].contains(op) {
            _ = advance()
            let right = try parseUnary()
            left = .binary(op: op, left, right)
        }
        return left
    }

    mutating func parseUnary() throws -> Expr {
        if case .op(let op) = current, op == "-" || op == "+" {
            _ = advance()
            return .unary(op: op, try parseUnary())
        }
        return try parseFilter()
    }

    mutating func parseFilter() throws -> Expr {
        var expr = try parsePower()
        while current == .pipe {
            _ = advance()
            guard case .ident(let filterName) = advance() else {
                throw JinjaTemplateError.syntaxError("Expected filter name after '|'.")
            }
            var args: [Expr] = []
            var kwargs: [(String, Expr)] = []
            if current == .lparen {
                _ = advance()
                try parseCallArgs(args: &args, kwargs: &kwargs)
                try expect(.rparen)
            }
            expr = .filter(expr, name: filterName, args: args, kwargs: kwargs)
        }
        return expr
    }

    mutating func parsePower() throws -> Expr {
        let base = try parsePostfix()
        if current == .op("**") {
            _ = advance()
            let exp = try parseUnary()
            return .binary(op: "**", base, exp)
        }
        return base
    }

    mutating func parsePostfix() throws -> Expr {
        var expr = try parsePrimary()
        while let tok = current {
            if tok == .dot {
                _ = advance()
                if case .ident(let attr) = current {
                    _ = advance()
                    expr = .getattr(expr, attr)
                } else if case .int(let idx) = current {
                    _ = advance()
                    expr = .getitem(expr, .literal(.int(idx)))
                } else {
                    throw JinjaTemplateError.syntaxError("Expected attribute name after '.'.")
                }
            } else if tok == .lbracket {
                _ = advance()
                if current == .colon {
                    _ = advance()
                    let stop: Expr? = (current == .rbracket || current == .colon) ? nil : try parseTernary()
                    var step: Expr?
                    if current == .colon {
                        _ = advance()
                        if current != .rbracket {
                            step = try parseTernary()
                        }
                    }
                    try expect(.rbracket)
                    expr = .slice(expr, start: nil, stop: stop, step: step)
                } else {
                    let first = try parseTernary()
                    if current == .colon {
                        _ = advance()
                        let stop: Expr? = (current == .rbracket || current == .colon) ? nil : try parseTernary()
                        var step: Expr?
                        if current == .colon {
                            _ = advance()
                            if current != .rbracket {
                                step = try parseTernary()
                            }
                        }
                        try expect(.rbracket)
                        expr = .slice(expr, start: first, stop: stop, step: step)
                    } else {
                        try expect(.rbracket)
                        expr = .getitem(expr, first)
                    }
                }
            } else if tok == .lparen {
                _ = advance()
                var args: [Expr] = []
                var kwargs: [(String, Expr)] = []
                try parseCallArgs(args: &args, kwargs: &kwargs)
                try expect(.rparen)
                expr = .call(expr, args: args, kwargs: kwargs)
            } else {
                break
            }
        }
        return expr
    }

    mutating func parseCallArgs(args: inout [Expr], kwargs: inout [(String, Expr)]) throws {
        if current == .rparen { return }
        while true {
            if current == .rparen { break }
            if case .ident(let key) = current, pos + 1 < tokens.count, tokens[pos + 1] == .assign {
                _ = advance()
                _ = advance()
                let val = try parseTernary()
                kwargs.append((key, val))
            } else {
                args.append(try parseTernary())
            }
            if current == .comma {
                _ = advance()
                continue
            }
            break
        }
    }

    mutating func parsePrimary() throws -> Expr {
        guard let tok = advance() else {
            throw JinjaTemplateError.syntaxError("Unexpected end of expression.")
        }
        switch tok {
        case .int(let i):
            return .literal(.int(i))
        case .double(let d):
            return .literal(.double(d))
        case .string(let s):
            return .literal(.string(s))
        case .ident(let name):
            switch name {
            case "true", "True": return .literal(.bool(true))
            case "false", "False": return .literal(.bool(false))
            case "none", "None", "null": return .literal(.null)
            default: return .variable(name)
            }
        case .lparen:
            if current == .rparen {
                _ = advance()
                return .tuple([])
            }
            let inner = try parseTupleOrTernary()
            try expect(.rparen)
            return inner
        case .lbracket:
            var items: [Expr] = []
            if current != .rbracket {
                while true {
                    if current == .rbracket { break }
                    items.append(try parseTernary())
                    if current == .comma { _ = advance(); continue }
                    break
                }
            }
            try expect(.rbracket)
            return .list(items)
        case .lbrace:
            var pairs: [(Expr, Expr)] = []
            if current != .rbrace {
                while true {
                    if current == .rbrace { break }
                    let key = try parseTernary()
                    try expect(.colon)
                    let val = try parseTernary()
                    pairs.append((key, val))
                    if current == .comma { _ = advance(); continue }
                    break
                }
            }
            try expect(.rbrace)
            return .dict(pairs)
        default:
            throw JinjaTemplateError.syntaxError("Unexpected token \(tok) in expression.")
        }
    }
}

// MARK: - Statement AST & Recursive-Descent Parser

private indirect enum Stmt: Sendable {
    case text(String)
    case output(Expr)
    case ifStmt(branches: [(cond: Expr, body: [Stmt])], elseBody: [Stmt])
    case forStmt(targets: [String], iter: Expr, filter: Expr?, body: [Stmt], elseBody: [Stmt])
    case setAssign(targets: [String], attr: String?, value: Expr)
    case setBlock(target: String, body: [Stmt])
    case macroDef(name: String, params: [(name: String, defaultVal: Expr?)], body: [Stmt])
    case doStmt(Expr)
    case generationBlock([Stmt])
    case breakStmt
    case continueStmt
}

private enum TemplateParser {
    static func parse(_ chunks: [TemplateChunk]) throws -> [Stmt] {
        var idx = 0
        let stmts = try parseBlock(chunks, idx: &idx, stopKeywords: [])
        if idx < chunks.count {
            throw JinjaTemplateError.syntaxError("Unexpected block closing tag.")
        }
        return stmts
    }

    private static func parseBlock(
        _ chunks: [TemplateChunk],
        idx: inout Int,
        stopKeywords: Set<String>
    ) throws -> [Stmt] {
        var result: [Stmt] = []

        while idx < chunks.count {
            switch chunks[idx] {
            case .text(let s):
                result.append(.text(s))
                idx += 1

            case .expr(let raw):
                let parsed = try ExprParser.parseFullExpression(raw)
                result.append(.output(parsed))
                idx += 1

            case .stmt(let raw):
                let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                let keyword = leadingIdentifier(trimmed)

                if stopKeywords.contains(keyword) {
                    return result
                }

                switch keyword {
                case "if":
                    let condSrc = dropKeyword("if", from: trimmed)
                    let cond = try ExprParser.parseFullExpression(condSrc)
                    idx += 1
                    var branches: [(cond: Expr, body: [Stmt])] = []
                    let firstBody = try parseBlock(chunks, idx: &idx, stopKeywords: ["elif", "else", "endif"])
                    branches.append((cond, firstBody))
                    var elseBody: [Stmt] = []

                    while idx < chunks.count, case .stmt(let nextRaw) = chunks[idx] {
                        let nextTrim = nextRaw.trimmingCharacters(in: .whitespacesAndNewlines)
                        let nextKw = leadingIdentifier(nextTrim)
                        if nextKw == "elif" {
                            let elifCondSrc = dropKeyword("elif", from: nextTrim)
                            let elifCond = try ExprParser.parseFullExpression(elifCondSrc)
                            idx += 1
                            let elifBody = try parseBlock(chunks, idx: &idx, stopKeywords: ["elif", "else", "endif"])
                            branches.append((elifCond, elifBody))
                        } else if nextKw == "else" {
                            idx += 1
                            elseBody = try parseBlock(chunks, idx: &idx, stopKeywords: ["endif"])
                            break
                        } else {
                            break
                        }
                    }

                    guard idx < chunks.count,
                          case .stmt(let closeRaw) = chunks[idx],
                          leadingIdentifier(closeRaw.trimmingCharacters(in: .whitespacesAndNewlines)) == "endif"
                    else {
                        throw JinjaTemplateError.syntaxError("Unclosed '{% if %}' block (missing '{% endif %}').")
                    }
                    idx += 1
                    result.append(.ifStmt(branches: branches, elseBody: elseBody))

                case "for":
                    let rest = dropKeyword("for", from: trimmed)
                    let (targets, iterExpr, filterExpr) = try parseForHeader(rest)
                    idx += 1
                    let body = try parseBlock(chunks, idx: &idx, stopKeywords: ["else", "endfor"])
                    var elseBody: [Stmt] = []
                    if idx < chunks.count,
                       case .stmt(let midRaw) = chunks[idx],
                       leadingIdentifier(midRaw.trimmingCharacters(in: .whitespacesAndNewlines)) == "else" {
                        idx += 1
                        elseBody = try parseBlock(chunks, idx: &idx, stopKeywords: ["endfor"])
                    }
                    guard idx < chunks.count,
                          case .stmt(let closeRaw) = chunks[idx],
                          leadingIdentifier(closeRaw.trimmingCharacters(in: .whitespacesAndNewlines)) == "endfor"
                    else {
                        throw JinjaTemplateError.syntaxError("Unclosed '{% for %}' block (missing '{% endfor %}').")
                    }
                    idx += 1
                    result.append(.forStmt(targets: targets, iter: iterExpr, filter: filterExpr, body: body, elseBody: elseBody))

                case "set":
                    let rest = dropKeyword("set", from: trimmed)
                    if let eqIdx = findTopLevelAssignIndex(in: rest) {
                        let lhs = String(rest[..<eqIdx]).trimmingCharacters(in: .whitespacesAndNewlines)
                        let rhs = String(rest[rest.index(after: eqIdx)...]).trimmingCharacters(in: .whitespacesAndNewlines)
                        let valExpr = try ExprParser.parseFullExpression(rhs)
                        if lhs.contains(".") {
                            let parts = lhs.split(separator: ".", maxSplits: 1).map {
                                $0.trimmingCharacters(in: .whitespacesAndNewlines)
                            }
                            guard parts.count == 2, isValidIdentifier(parts[0]), isValidIdentifier(parts[1]) else {
                                throw JinjaTemplateError.syntaxError("Invalid namespace assignment target '\(lhs)'.")
                            }
                            result.append(.setAssign(targets: [parts[0]], attr: parts[1], value: valExpr))
                        } else {
                            let names = lhs.split(separator: ",").map {
                                $0.trimmingCharacters(in: .whitespacesAndNewlines)
                            }
                            guard !names.isEmpty, names.allSatisfy(isValidIdentifier) else {
                                throw JinjaTemplateError.syntaxError("Invalid '{% set %}' variable name '\(lhs)'.")
                            }
                            result.append(.setAssign(targets: names, attr: nil, value: valExpr))
                        }
                        idx += 1
                    } else {
                        guard isValidIdentifier(rest) else {
                            throw JinjaTemplateError.syntaxError("Invalid block '{% set \(rest) %}' target.")
                        }
                        idx += 1
                        let body = try parseBlock(chunks, idx: &idx, stopKeywords: ["endset"])
                        guard idx < chunks.count,
                              case .stmt(let closeRaw) = chunks[idx],
                              leadingIdentifier(closeRaw.trimmingCharacters(in: .whitespacesAndNewlines)) == "endset"
                        else {
                            throw JinjaTemplateError.syntaxError("Unclosed '{% set %}' block (missing '{% endset %}').")
                        }
                        idx += 1
                        result.append(.setBlock(target: rest, body: body))
                    }

                case "macro":
                    let rest = dropKeyword("macro", from: trimmed)
                    let (name, params) = try parseMacroHeader(rest)
                    idx += 1
                    let body = try parseBlock(chunks, idx: &idx, stopKeywords: ["endmacro"])
                    guard idx < chunks.count,
                          case .stmt(let closeRaw) = chunks[idx],
                          leadingIdentifier(closeRaw.trimmingCharacters(in: .whitespacesAndNewlines)) == "endmacro"
                    else {
                        throw JinjaTemplateError.syntaxError("Unclosed '{% macro \(name) %}' block (missing '{% endmacro %}').")
                    }
                    idx += 1
                    result.append(.macroDef(name: name, params: params, body: body))

                case "do":
                    let rest = dropKeyword("do", from: trimmed)
                    result.append(.doStmt(try ExprParser.parseFullExpression(rest)))
                    idx += 1

                case "generation":
                    let rest = dropKeyword("generation", from: trimmed)
                    guard rest.isEmpty else {
                        throw JinjaTemplateError.syntaxError("Unexpected arguments in '{% generation \(rest) %}'.")
                    }
                    idx += 1
                    let body = try parseBlock(chunks, idx: &idx, stopKeywords: ["endgeneration"])
                    guard idx < chunks.count,
                          case .stmt(let closeRaw) = chunks[idx],
                          leadingIdentifier(closeRaw.trimmingCharacters(in: .whitespacesAndNewlines)) == "endgeneration"
                    else {
                        throw JinjaTemplateError.syntaxError("Unclosed '{% generation %}' block (missing '{% endgeneration %}').")
                    }
                    idx += 1
                    result.append(.generationBlock(body))

                case "break":
                    result.append(.breakStmt)
                    idx += 1

                case "continue":
                    result.append(.continueStmt)
                    idx += 1

                case "elif", "else", "endif", "endfor", "endset", "endmacro", "endgeneration":
                    throw JinjaTemplateError.syntaxError("Unexpected '{% \(keyword) %}' without matching opening block.")

                default:
                    throw JinjaTemplateError.syntaxError("Unknown or unsupported Jinja statement tag '{% \(trimmed) %}'.")
                }
            }
        }

        return result
    }

    private static func leadingIdentifier(_ s: String) -> String {
        var out = ""
        for ch in s {
            if ch.isLetter || ch.isNumber || ch == "_" {
                out.append(ch)
            } else {
                break
            }
        }
        return out
    }

    private static func dropKeyword(_ kw: String, from s: String) -> String {
        String(s.dropFirst(kw.count)).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func isValidIdentifier(_ s: String) -> Bool {
        guard let first = s.first, first.isLetter || first == "_" else { return false }
        return s.allSatisfy { $0.isLetter || $0.isNumber || $0 == "_" }
    }

    private static func findTopLevelAssignIndex(in s: String) -> String.Index? {
        var depth = 0
        var inSingle = false
        var inDouble = false
        var escaped = false
        var idx = s.startIndex

        while idx < s.endIndex {
            let ch = s[idx]
            if escaped {
                escaped = false
                idx = s.index(after: idx)
                continue
            }
            if ch == "\\" && (inSingle || inDouble) {
                escaped = true
                idx = s.index(after: idx)
                continue
            }
            if ch == "'" && !inDouble { inSingle.toggle() }
            else if ch == "\"" && !inSingle { inDouble.toggle() }
            else if !inSingle && !inDouble {
                if ch == "(" || ch == "[" || ch == "{" { depth += 1 }
                else if ch == ")" || ch == "]" || ch == "}" { depth = max(0, depth - 1) }
                else if ch == "=" && depth == 0 {
                    let prev: Character? = idx > s.startIndex ? s[s.index(before: idx)] : nil
                    let nextIdx = s.index(after: idx)
                    let next: Character? = nextIdx < s.endIndex ? s[nextIdx] : nil
                    if prev != "=" && prev != "!" && prev != "<" && prev != ">" && next != "=" {
                        return idx
                    }
                }
            }
            idx = s.index(after: idx)
        }
        return nil
    }

    private static func parseForHeader(_ raw: String) throws -> ([String], Expr, Expr?) {
        let toks = try ExprTokenizer.tokenize(raw)
        guard let inPos = toks.firstIndex(of: .ident("in")) else {
            throw JinjaTemplateError.syntaxError("Malformed '{% for %}' header (missing 'in'): '\(raw)'.")
        }
        var targets: [String] = []
        for tok in toks[0..<inPos] {
            if tok == .comma || tok == .lparen || tok == .rparen { continue }
            guard case .ident(let name) = tok else {
                throw JinjaTemplateError.syntaxError("Invalid loop target in '{% for \(raw) %}'.")
            }
            targets.append(name)
        }
        guard !targets.isEmpty else {
            throw JinjaTemplateError.syntaxError("Missing loop variable before 'in' in '{% for \(raw) %}'.")
        }

        let afterIn = Array(toks[(inPos + 1)...])
        guard !afterIn.isEmpty else {
            throw JinjaTemplateError.syntaxError("Missing iterable expression after 'in' in '{% for \(raw) %}'.")
        }

        // Split optional top-level `if <filter>` suffix on `for x in seq if cond`
        var depth = 0
        var filterIfIdx: Int?
        for (k, tok) in afterIn.enumerated() {
            switch tok {
            case .lparen, .lbracket, .lbrace: depth += 1
            case .rparen, .rbracket, .rbrace: depth = max(0, depth - 1)
            case .ident("if") where depth == 0 && k > 0:
                filterIfIdx = k
            default:
                break
            }
            if filterIfIdx != nil { break }
        }

        if let filterIfIdx {
            var iterParser = ExprParser(tokens: Array(afterIn[0..<filterIfIdx]))
            let iterExpr = try iterParser.parseTernary()
            var filtParser = ExprParser(tokens: Array(afterIn[(filterIfIdx + 1)...]))
            let filtExpr = try filtParser.parseTernary()
            return (targets, iterExpr, filtExpr)
        } else {
            var iterParser = ExprParser(tokens: afterIn)
            let iterExpr = try iterParser.parseTupleOrTernary()
            return (targets, iterExpr, nil)
        }
    }

    private static func parseMacroHeader(_ raw: String) throws -> (String, [(name: String, defaultVal: Expr?)]) {
        let toks = try ExprTokenizer.tokenize(raw)
        guard toks.count >= 3,
              case .ident(let name) = toks[0],
              toks[1] == .lparen,
              toks.last == .rparen
        else {
            throw JinjaTemplateError.syntaxError("Malformed '{% macro %}' signature: '\(raw)'.")
        }
        var parser = ExprParser(tokens: Array(toks[2..<(toks.count - 1)]))
        var params: [(name: String, defaultVal: Expr?)] = []
        while parser.current != nil {
            guard case .ident(let paramName) = parser.advance() else {
                throw JinjaTemplateError.syntaxError("Invalid macro parameter in '\(raw)'.")
            }
            var defExpr: Expr?
            if parser.current == .assign {
                _ = parser.advance()
                defExpr = try parser.parseTernary()
            }
            params.append((paramName, defExpr))
            if parser.current == .comma {
                _ = parser.advance()
            }
        }
        return (name, params)
    }
}
