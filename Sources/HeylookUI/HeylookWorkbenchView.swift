import Foundation
import Observation
import SwiftUI
import UniformTypeIdentifiers
import HeylookCore
import HeylookEmbeddings
import HeylookEngines
import HeylookServer

#if os(macOS)
import AppKit
#endif

/// Accessible contrast-aware styling palette derived from `@Environment(\.colorSchemeContrast)`.
/// Ensures borders, subtle chips, and muted ink remain legible under High Contrast / Increase Contrast.
public struct AdaptiveContrastStyle: Sendable, Equatable {
    public let isIncreased: Bool

    public init(isIncreased: Bool) {
        self.isIncreased = isIncreased
    }

    public init(_ contrast: ColorSchemeContrast) {
        self.isIncreased = (contrast == .increased)
    }

    public var borderOpacity: Double { isIncreased ? 0.34 : 0.10 }
    public var subtleBorderOpacity: Double { isIncreased ? 0.28 : 0.06 }
    public var chipFillOpacity: Double { isIncreased ? 0.22 : 0.12 }
    public var bannerFillOpacity: Double { isIncreased ? 0.18 : 0.10 }
    public var mutedInkOpacity: Double { isIncreased ? 0.86 : 0.62 }
    public var borderWidth: CGFloat { isIncreased ? 1.25 : 0.75 }

    public func borderColor(_ base: Color = .primary) -> Color {
        base.opacity(borderOpacity)
    }

    public func subtleBorderColor(_ base: Color = .primary) -> Color {
        base.opacity(subtleBorderOpacity)
    }
}

public enum HeylookSurface: String, CaseIterable, Identifiable, Sendable {
    case chat = "Chat"
    case notebook = "Notebook"
    case presets = "Presets"
    case embeddings = "Embeddings & ANE"
    case models = "Models"
    case perf = "Perf & Server"

    public var id: String { rawValue }

    public var shortTitle: String {
        switch self {
        case .chat: return "Chat"
        case .notebook: return "Notebook"
        case .presets: return "Presets"
        case .embeddings: return "Embeddings"
        case .models: return "Models"
        case .perf: return "Perf & Server"
        }
    }

    public var icon: String {
        switch self {
        case .chat: return "bubble.left.and.bubble.right"
        case .notebook: return "doc.text"
        case .presets: return "slider.horizontal.3"
        case .embeddings: return "sparkles.rectangle.stack"
        case .models: return "cpu"
        case .perf: return "gauge.with.dots.needle.67percent"
        }
    }

    public var tintColor: Color {
        switch self {
        case .chat: return .blue
        case .notebook: return .orange
        case .presets: return .teal
        case .embeddings: return .purple
        case .models: return .mint
        case .perf: return .indigo
        }
    }
}

// MARK: - Root Multiplatform Workbench View

public struct HeylookRootView: View {
    @Bindable var viewModel: HeylookWorkbenchViewModel
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.colorSchemeContrast) private var colorSchemeContrast
    @State private var columnVisibility: NavigationSplitViewVisibility = .all
    @State private var showShortcutsSheet: Bool = false

    public init(viewModel: HeylookWorkbenchViewModel) {
        self.viewModel = viewModel
    }

    private var activeModelSelectionBinding: Binding<String> {
        Binding(
            get: { viewModel.modelsPerf.selectedModelID },
            set: { newID in
                viewModel.chat.selectGenerationModel(newID)
            }
        )
    }

    private var isCompactWidth: Bool {
        horizontalSizeClass == .compact
    }

    public var body: some View {
        let genModels = viewModel.modelsPerf.generationModels
        let contrastStyle = AdaptiveContrastStyle(colorSchemeContrast)
        NavigationSplitView(columnVisibility: $columnVisibility) {
            HeylookSidebarView(viewModel: viewModel)
                .navigationTitle("Heylook")
                .modifier(DesktopSplitColumnWidthModifier(isCompact: isCompactWidth))
        } detail: {
            VStack(spacing: 0) {
                if let banner = viewModel.statusBanner, !banner.isEmpty {
                    StatusBannerBar(banner: banner, contrastStyle: contrastStyle) {
                        viewModel.statusBanner = nil
                    }
                    Divider()
                }

                if viewModel.modelsPerf.registeredModels.isEmpty {
                    EmptyModelsDiscoveryBanner(
                        contrastStyle: contrastStyle,
                        onRescan: { Task { await viewModel.modelsPerf.rescanConfiguredModels() } },
                        onOpenModels: { viewModel.activeSurface = .models },
                        onOpenPerf: { viewModel.activeSurface = .perf }
                    )
                    Divider()
                }

                Group {
                    switch viewModel.activeSurface {
                    case .chat:
                        ChatWorkbenchSurface(viewModel: viewModel)
                    case .notebook:
                        NotebookSurface(viewModel: viewModel)
                    case .presets:
                        PresetsSurface(viewModel: viewModel)
                    case .embeddings:
                        EmbeddingsStudioSurface(viewModel: viewModel)
                    case .models:
                        ModelsInspectorSurface(viewModel: viewModel)
                    case .perf:
                        PerfServerSurface(viewModel: viewModel)
                    }
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .modifier(ToolbarContainerBehavior27_3Modifier())
            .inspector(isPresented: $viewModel.showInspector) {
                Group {
                    switch viewModel.activeSurface {
                    case .embeddings:
                        EmbeddingsInspectorView(
                            hit: viewModel.embeddings.selectedHit,
                            selectedDimension: viewModel.embeddings.selectedDimension,
                            onSelectDimension: { dim in
                                viewModel.embeddings.selectedDimension = dim
                                Task { await viewModel.embeddings.runEmbeddingSearch() }
                            },
                            onSendToCompare: { hit in
                                viewModel.embeddings.sendHitToPairwiseCompare(hit)
                            },
                            onPinToLab: { hit in
                                Task { await viewModel.embeddings.pinHitToRetrievalLab(hit) }
                            }
                        )
                    case .chat, .notebook, .presets, .models, .perf:
                        LoadAndSamplerInspectorView(viewModel: viewModel)
                    }
                }
                .modifier(DesktopInspectorColumnWidthModifier(isCompact: isCompactWidth))
            }
            .toolbar {
                ToolbarItem(placement: .automatic) {
                    Picker("Active Model", selection: activeModelSelectionBinding) {
                        if genModels.isEmpty {
                            Text("No Generation Models").tag("")
                        }
                        if !viewModel.modelsPerf.selectedModelID.isEmpty,
                           !genModels.contains(where: { $0.modelID == viewModel.modelsPerf.selectedModelID }) {
                            Text("○ \(viewModel.modelsPerf.selectedModelID)").tag(viewModel.modelsPerf.selectedModelID)
                        }
                        ForEach(genModels) { model in
                            let dot = viewModel.modelsPerf.loadingModelIDs.contains(model.modelID)
                                ? "◐"
                                : (model.isLoaded ? "●" : "○")
                            Text("\(dot) \(model.modelID)").tag(model.modelID)
                        }
                    }
                    .frame(minWidth: isCompactWidth ? nil : 190, maxWidth: isCompactWidth ? 200 : 320)
                    .help("Select active generation model (● loaded in Unified Memory, ○ unloaded)")
                }
                .visibilityPriority(.high)

                ToolbarSpacer(.fixed)

                ToolbarItemGroup(placement: .automatic) {
                    Button {
                        showShortcutsSheet = true
                    } label: {
                        Label("Shortcuts", systemImage: "questionmark.circle")
                    }
                    .keyboardShortcut("/", modifiers: [.command])
                    .help("Keyboard Shortcuts (? or ⌘/)")

                    Button {
                        viewModel.showInspector.toggle()
                    } label: {
                        Label("Inspector", systemImage: "sidebar.right")
                    }
                    .keyboardShortcut("i", modifiers: [.command, .option])
                    .help("Toggle Right Inspector — Presets, Samplers & System Prompt (⌥⌘I)")
                }
                .visibilityPriority(.high)

                #if os(iOS)
                ToolbarOverflowMenu {
                    Button {
                        Task { await viewModel.modelsPerf.rescanConfiguredModels() }
                    } label: {
                        Label("Re-scan Models", systemImage: "arrow.clockwise")
                    }

                    Button {
                        Task { await viewModel.modelsPerf.toggleServer() }
                    } label: {
                        Label(
                            viewModel.modelsPerf.isServerRunning ? "Stop HTTP Server" : "Start HTTP Server",
                            systemImage: viewModel.modelsPerf.isServerRunning ? "stop.circle" : "play.circle"
                        )
                    }
                }
                #endif
            }
            .sheet(isPresented: $showShortcutsSheet) {
                KeyboardShortcutsSheet()
            }
            .confirmationDialog(
                viewModel.pendingConfirmation?.title ?? "Confirm Action",
                item: $viewModel.pendingConfirmation
            ) { action in
                Button(action.confirmLabel, role: .destructive) {
                    viewModel.confirmDestructiveAction(action)
                }
                Button("Cancel", role: .cancel) {}
            } message: { action in
                Text(action.message)
            }
            .confirmationDialog(
                "Replace System Prompt?",
                isPresented: Binding(
                    get: { viewModel.activeDocumentSettings.pendingPromptReplacement != nil },
                    set: { isPresented in
                        if !isPresented { viewModel.activeDocumentSettings.cancelPendingPromptReplacement() }
                    }
                )
            ) {
                Button("Replace Prompt & Apply", role: .destructive) {
                    viewModel.activeDocumentSettings.confirmPendingPromptReplacement(replacePrompt: true)
                }
                Button("Apply Settings Only") {
                    viewModel.activeDocumentSettings.confirmPendingPromptReplacement(replacePrompt: false)
                }
                Button("Cancel", role: .cancel) {
                    viewModel.activeDocumentSettings.cancelPendingPromptReplacement()
                }
            } message: {
                if let pending = viewModel.activeDocumentSettings.pendingPromptReplacement {
                    Text("Preset \"\(pending.preset.name)\" includes a system prompt. Replace the current prompt, or copy only its sampler settings?")
                }
            }
        }
        .onKeyPress(.escape) {
            handleLayeredEscape()
        }
        .onKeyPress(characters: CharacterSet(charactersIn: "?"), phases: .down) { press in
            handleHelpShortcutKeyPress(press)
        }
    }

    private func handleHelpShortcutKeyPress(_ press: KeyPress) -> KeyPress.Result {
        guard !Self.isEditingTextInput() else { return .ignored }
        guard press.modifiers.isDisjoint(with: [.command, .control, .option]) else { return .ignored }
        guard press.characters == "?" else { return .ignored }
        showShortcutsSheet.toggle()
        return .handled
    }

    private static func isEditingTextInput() -> Bool {
        #if os(macOS)
        guard let responder = NSApp?.keyWindow?.firstResponder else { return false }
        return responder is NSTextView || responder is NSText
        #else
        return false
        #endif
    }

    /// Dismisses open overlays, sheets, inline message editor, and drawers BEFORE stopping active generation (`hotkeys.js` parity).
    private func handleLayeredEscape() -> KeyPress.Result {
        if showShortcutsSheet {
            showShortcutsSheet = false
            return .handled
        }
        if viewModel.pendingConfirmation != nil {
            viewModel.pendingConfirmation = nil
            return .handled
        }
        if viewModel.activeDocumentSettings.pendingPromptReplacement != nil {
            viewModel.activeDocumentSettings.cancelPendingPromptReplacement()
            return .handled
        }
        if viewModel.modelsPerf.editingSidecarModel != nil {
            viewModel.modelsPerf.editingSidecarModel = nil
            return .handled
        }
        if viewModel.modelsPerf.showMLXConverterSheet {
            viewModel.modelsPerf.showMLXConverterSheet = false
            return .handled
        }
        if viewModel.embeddings.showEvalLabDrawer {
            viewModel.embeddings.showEvalLabDrawer = false
            return .handled
        }
        if viewModel.showLoadPanel {
            viewModel.showLoadPanel = false
            return .handled
        }
        if viewModel.chat.pendingModelSwitchTargetID != nil {
            viewModel.chat.cancelPendingModelSwitch()
            return .handled
        }
        if viewModel.chat.editingMessageID != nil {
            viewModel.chat.cancelEditingMessage()
            return .handled
        }
        if viewModel.chat.showPromptPreview {
            viewModel.chat.showPromptPreview = false
            return .handled
        }
        if viewModel.showInspector {
            viewModel.showInspector = false
            return .handled
        }
        if viewModel.chat.isGenerating {
            viewModel.chat.cancelGeneration()
            return .handled
        }
        if viewModel.notebookPresets.isNotebookGenerating {
            viewModel.notebookPresets.cancelNotebookGeneration()
            return .handled
        }
        return .ignored
    }
}

private struct DesktopSplitColumnWidthModifier: ViewModifier {
    let isCompact: Bool

    func body(content: Content) -> some View {
        if isCompact {
            content
        } else {
            content.navigationSplitViewColumnWidth(min: 250, ideal: 280, max: 340)
        }
    }
}

private struct DesktopInspectorColumnWidthModifier: ViewModifier {
    let isCompact: Bool

    func body(content: Content) -> some View {
        if isCompact {
            content
        } else {
            content.inspectorColumnWidth(min: 310, ideal: 350, max: 440)
        }
    }
}

private struct ToolbarContainerBehavior27_3Modifier: ViewModifier {
    func body(content: Content) -> some View {
        if #available(macOS 27.3, iOS 27.3, *) {
            content.toolbarContainerBehavior(.automatic)
        } else {
            content
        }
    }
}

private struct StatusBannerBar: View {
    let banner: String
    let contrastStyle: AdaptiveContrastStyle
    let onDismiss: () -> Void

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: "info.circle.fill")
                .foregroundStyle(.blue)
            Text(banner)
                .font(.caption.weight(.medium))
                .lineLimit(2)
                .textSelection(.enabled)
            Spacer()
            Button(action: onDismiss) {
                Image(systemName: "xmark.circle.fill")
                    .foregroundStyle(.secondary)
                    .frame(minWidth: 28, minHeight: 28)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Dismiss status banner")
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 6)
        .background(Color.blue.opacity(contrastStyle.bannerFillOpacity))
    }
}

private struct EmptyModelsDiscoveryBanner: View {
    let contrastStyle: AdaptiveContrastStyle
    let onRescan: () -> Void
    let onOpenModels: () -> Void
    let onOpenPerf: () -> Void

    var body: some View {
        GlassEffectContainer(spacing: 10) {
            HStack(spacing: 10) {
                Image(systemName: "externaldrive.badge.plus")
                    .foregroundStyle(.orange)
                Text("No local models discovered in heylook.toml [scan]. Add Watch Folders in Models or connect a Bonjour peer.")
                    .font(.caption.weight(.medium))
                Spacer()
                Button("Re-scan Folders", action: onRescan)
                    .buttonStyle(.glass)
                    .controlSize(.small)

                Button("Watch Folders", action: onOpenModels)
                    .buttonStyle(.glassProminent)
                    .controlSize(.small)

                Button("Bonjour Peers", action: onOpenPerf)
                    .buttonStyle(.glass)
                    .controlSize(.small)
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 8)
        .background(Color.orange.opacity(contrastStyle.bannerFillOpacity))
    }
}

// MARK: - Unified Sidebar with Contextual Surface Sections

private struct HeylookSidebarView: View {
    @Bindable var viewModel: HeylookWorkbenchViewModel
    @Environment(\.appearsActive) private var appearsActive
    @Environment(\.colorSchemeContrast) private var colorSchemeContrast
    @State private var isDropTargeted = false

    var body: some View {
        let contrastStyle = AdaptiveContrastStyle(colorSchemeContrast)
        List {
            Section("Workbench") {
                ForEach(HeylookSurface.allCases) { surface in
                    Button {
                        viewModel.activeSurface = surface
                    } label: {
                        HStack(spacing: 8) {
                            Image(systemName: surface.icon)
                                .frame(width: 18)
                                .foregroundStyle(viewModel.activeSurface == surface ? Color.accentColor : surface.tintColor)
                            Text(surface.shortTitle)
                                .fontWeight(viewModel.activeSurface == surface ? .semibold : .regular)
                                .foregroundStyle(.primary)
                            Spacer()
                            if isSurfaceBusy(surface) {
                                ProgressView()
                                    .controlSize(.mini)
                            }
                            if let badge = badgeText(for: surface) {
                                Text(badge)
                                    .font(.caption2.monospacedDigit())
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 1)
                                    .background(
                                        Capsule().fill(
                                            viewModel.activeSurface == surface
                                                ? Color.accentColor.opacity(contrastStyle.chipFillOpacity)
                                                : Color.secondary.opacity(contrastStyle.chipFillOpacity)
                                        )
                                    )
                                    .overlay(
                                        Capsule().strokeBorder(
                                            contrastStyle.borderColor(viewModel.activeSurface == surface ? Color.accentColor : .secondary),
                                            lineWidth: contrastStyle.isIncreased ? 1 : 0
                                        )
                                    )
                                    .foregroundStyle(viewModel.activeSurface == surface ? Color.accentColor : .secondary)
                            }
                        }
                        .padding(.vertical, 3)
                        .padding(.horizontal, 6)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .listRowBackground(
                        RoundedRectangle(cornerRadius: 6)
                            .fill(viewModel.activeSurface == surface ? Color.accentColor.opacity(0.14) : Color.clear)
                    )
                }
            }

            switch viewModel.activeSurface {
            case .chat:
                ChatConversationsSidebarSection(viewModel: viewModel)
            case .notebook:
                NotebooksSidebarSection(viewModel: viewModel)
            case .presets:
                PresetsSidebarSection(viewModel: viewModel)
            case .embeddings:
                EmbeddingsSidebarSections(viewModel: viewModel)
            case .models:
                ModelsFilterSidebarSection(viewModel: viewModel)
            case .perf:
                PerfQuickActionsSidebarSection(viewModel: viewModel)
            }
        }
        .listStyle(.sidebar)
        .onDrop(of: [.fileURL], isTargeted: $isDropTargeted) { providers in
            guard viewModel.activeSurface == .embeddings else { return false }
            for provider in providers {
                _ = provider.loadObject(ofClass: URL.self) { url, _ in
                    guard let url else { return }
                    Task { @MainActor in
                        viewModel.embeddings.startIndexing([url])
                    }
                }
            }
            return true
        }
        .safeAreaInset(edge: .bottom) {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Circle()
                        .fill(viewModel.modelsPerf.isServerRunning ? Color.green : Color.secondary.opacity(0.5))
                        .frame(width: 8, height: 8)
                    Text(viewModel.modelsPerf.isServerRunning ? "Server :\(viewModel.modelsPerf.serverPort)" : "Server Offline")
                        .font(.caption.monospaced())
                    Spacer()
                    Button(viewModel.modelsPerf.isServerRunning ? "Stop" : "Serve") {
                        Task { await viewModel.modelsPerf.toggleServer() }
                    }
                    .buttonStyle(.glass)
                    .controlSize(.small)
                }
                Text("\(viewModel.modelsPerf.schedulerMetrics.loadedGPUModels.count) GPU • \(viewModel.modelsPerf.schedulerMetrics.loadedANEModels.count) ANE")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }
            .padding(10)
            .glassEffect(.regular, in: .rect(cornerRadius: 12))
            .padding(8)
            .opacity(appearsActive ? 1.0 : 0.6)
        }
    }

    private func isSurfaceBusy(_ surface: HeylookSurface) -> Bool {
        switch surface {
        case .chat: return viewModel.chat.isGenerating
        case .notebook: return viewModel.notebookPresets.isNotebookGenerating
        case .presets: return false
        case .embeddings: return viewModel.embeddings.isIndexing
        case .models: return !viewModel.modelsPerf.loadingModelIDs.isEmpty
        case .perf: return false
        }
    }

    private func badgeText(for surface: HeylookSurface) -> String? {
        switch surface {
        case .chat:
            return viewModel.chat.conversations.isEmpty ? nil : "\(viewModel.chat.conversations.count)"
        case .notebook:
            return viewModel.notebookPresets.notebooks.isEmpty ? nil : "\(viewModel.notebookPresets.notebooks.count)"
        case .presets:
            return viewModel.notebookPresets.presets.isEmpty ? nil : "\(viewModel.notebookPresets.presets.count)"
        case .embeddings:
            return viewModel.embeddings.artifactCount > 0 ? "\(viewModel.embeddings.artifactCount)" : nil
        case .models:
            return viewModel.modelsPerf.registeredModels.isEmpty ? nil : "\(viewModel.modelsPerf.registeredModels.count)"
        case .perf:
            return viewModel.modelsPerf.isServerRunning ? "LIVE" : nil
        }
    }
}

// MARK: - Extracted Contextual Sidebar Sections

private struct ChatConversationsSidebarSection: View {
    @Bindable var viewModel: HeylookWorkbenchViewModel
    @Environment(\.colorSchemeContrast) private var colorSchemeContrast
    @State private var renamingConversation: ConversationRecord?
    @State private var renameDraftTitle: String = ""

    var body: some View {
        @Bindable var chat = viewModel.chat
        let contrastStyle = AdaptiveContrastStyle(colorSchemeContrast)
        Section {
            Button {
                viewModel.chat.createNewConversation()
            } label: {
                Label("New Conversation", systemImage: "plus.bubble")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.accentColor)
            }
            .buttonStyle(.plain)

            if viewModel.chat.conversations.count > 3 || !viewModel.chat.conversationSearchQuery.isEmpty {
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass")
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                    TextField("Filter conversations…", text: $chat.conversationSearchQuery)
                        .textFieldStyle(.plain)
                        .font(.caption)
                    if !viewModel.chat.conversationSearchQuery.isEmpty {
                        Button {
                            viewModel.chat.conversationSearchQuery = ""
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.caption2)
                                .foregroundStyle(.secondary)
                        }
                        .buttonStyle(.plain)
                    }
                }
                .padding(.horizontal, 6)
                .padding(.vertical, 4)
                .background(Color.secondary.opacity(0.09), in: RoundedRectangle(cornerRadius: 6))
                .overlay(
                    RoundedRectangle(cornerRadius: 6)
                        .strokeBorder(contrastStyle.borderColor(.secondary), lineWidth: contrastStyle.isIncreased ? 1 : 0)
                )
            }

            ForEach(viewModel.chat.filteredConversations) { conv in
                let isSelected = viewModel.chat.selectedConversationID == conv.id
                let isStreamingHere = viewModel.chat.isGenerating && viewModel.chat.generatingConversationID == conv.id
                Button {
                    viewModel.chat.selectConversation(conv.id)
                } label: {
                    HStack(spacing: 6) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(conv.title)
                                .font(.subheadline.weight(isSelected ? .semibold : .regular))
                                .lineLimit(1)
                            HStack(spacing: 4) {
                                if let modelID = conv.defaultModelID, !modelID.isEmpty {
                                    Text(modelID)
                                        .font(.caption2.monospaced())
                                        .foregroundStyle(.secondary)
                                        .lineLimit(1)
                                }
                                if conv.appliedPresetID != nil || conv.params != nil {
                                    Image(systemName: "dial.medium")
                                        .font(.system(size: 9))
                                        .foregroundStyle(.indigo)
                                }
                            }
                        }
                        Spacer(minLength: 0)
                        if isStreamingHere {
                            ProgressView()
                                .controlSize(.mini)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.vertical, 2)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .listRowBackground(
                    RoundedRectangle(cornerRadius: 6)
                        .fill(isSelected ? Color.accentColor.opacity(0.16) : Color.clear)
                )
                .contextMenu {
                    Button {
                        renameDraftTitle = conv.title
                        renamingConversation = conv
                    } label: {
                        Label("Rename Conversation…", systemImage: "pencil")
                            .labelStyle(.titleAndIcon)
                    }

                    Button {
                        viewModel.chat.cloneConversation(id: conv.id)
                    } label: {
                        Label("Clone Conversation", systemImage: "doc.on.doc")
                            .labelStyle(.titleAndIcon)
                    }

                    Divider()

                    Button(role: .destructive) {
                        viewModel.pendingConfirmation = .deleteConversation(id: conv.id, title: conv.title)
                    } label: {
                        Label("Delete Conversation…", systemImage: "trash")
                            .labelStyle(.titleAndIcon)
                    }
                }
                .swipeActions(edge: .trailing, allowsFullSwipe: false) {
                    Button(role: .destructive) {
                        viewModel.pendingConfirmation = .deleteConversation(id: conv.id, title: conv.title)
                    } label: {
                        Label("Delete", systemImage: "trash")
                    }
                }
            }
        } header: {
            HStack {
                Text("Conversations")
                Spacer()
                Button {
                    viewModel.chat.createNewConversation()
                } label: {
                    Image(systemName: "square.and.pencil")
                        .font(.caption)
                }
                .buttonStyle(.borderless)
                .help("New Conversation (⌘N)")
            }
        }
        .alert(
            "Rename Conversation",
            isPresented: Binding(
                get: { renamingConversation != nil },
                set: { if !$0 { renamingConversation = nil } }
            ),
            presenting: renamingConversation
        ) { conv in
            TextField("Conversation title", text: $renameDraftTitle)
            Button("Save") {
                viewModel.chat.renameConversation(id: conv.id, newTitle: renameDraftTitle)
                renamingConversation = nil
            }
            Button("Cancel", role: .cancel) {
                renamingConversation = nil
            }
        }
    }
}

private struct NotebooksSidebarSection: View {
    @Bindable var viewModel: HeylookWorkbenchViewModel

    var body: some View {
        Section {
            Button {
                viewModel.notebookPresets.createNewNotebook()
            } label: {
                Label("New Notebook", systemImage: "doc.badge.plus")
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(Color.accentColor)
            }
            .buttonStyle(.plain)

            ForEach(viewModel.notebookPresets.notebooks) { nb in
                let isSelected = viewModel.notebookPresets.selectedNotebookID == nb.id
                Button {
                    viewModel.notebookPresets.selectNotebook(nb.id)
                } label: {
                    HStack(spacing: 6) {
                        VStack(alignment: .leading, spacing: 2) {
                            Text(nb.title)
                                .font(.subheadline.weight(isSelected ? .semibold : .regular))
                                .lineLimit(1)
                            if let modelID = nb.modelID, !modelID.isEmpty {
                                Text(modelID)
                                    .font(.caption2.monospaced())
                                    .foregroundStyle(.secondary)
                                    .lineLimit(1)
                            }
                        }
                        Spacer(minLength: 0)
                        if isSelected && viewModel.notebookPresets.isNotebookGenerating {
                            ProgressView()
                                .controlSize(.mini)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.vertical, 2)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .listRowBackground(
                    RoundedRectangle(cornerRadius: 6)
                        .fill(isSelected ? Color.accentColor.opacity(0.16) : Color.clear)
                )
                .contextMenu {
                    Button(role: .destructive) {
                        viewModel.pendingConfirmation = .deleteNotebook(id: nb.id, title: nb.title)
                    } label: {
                        Label("Delete Notebook…", systemImage: "trash")
                    }
                }
                .swipeActions(edge: .trailing, allowsFullSwipe: false) {
                    Button(role: .destructive) {
                        viewModel.pendingConfirmation = .deleteNotebook(id: nb.id, title: nb.title)
                    } label: {
                        Label("Delete", systemImage: "trash")
                    }
                }
            }
        } header: {
            HStack {
                Text("Saved Notebooks")
                Spacer()
                Button {
                    viewModel.notebookPresets.createNewNotebook()
                } label: {
                    Image(systemName: "plus")
                        .font(.caption)
                }
                .buttonStyle(.borderless)
                .help("New Notebook (⇧⌘N)")
            }
        }
    }
}

private struct PresetsSidebarSection: View {
    @Bindable var viewModel: HeylookWorkbenchViewModel

    var body: some View {
        Section("Active Preset State") {
            HStack {
                Image(systemName: "dial.medium")
                    .foregroundStyle(.teal)
                Text(viewModel.activeDocumentSettings.selectedPresetName ?? "Model Defaults")
                    .font(.caption.weight(.semibold))
                    .lineLimit(1)
                Spacer()
                if viewModel.activeDocumentSettings.selectedPresetName != nil || viewModel.activeDocumentSettings.hasAnyManualSamplerOverride {
                    Button("Reset") {
                        viewModel.activeDocumentSettings.clearPresetSelection()
                    }
                    .font(.caption2)
                    .buttonStyle(.borderless)
                }
            }
        }

        Section("Scope Filter") {
            Button {
                viewModel.notebookPresets.presetScopeFilter = nil
            } label: {
                HStack {
                    Text("All Presets")
                        .fontWeight(viewModel.notebookPresets.presetScopeFilter == nil ? .semibold : .regular)
                    Spacer()
                    Text("\(viewModel.notebookPresets.presets.count)")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            Button {
                viewModel.notebookPresets.presetScopeFilter = "sampler"
            } label: {
                HStack {
                    Text("Sampler Only")
                        .fontWeight(viewModel.notebookPresets.presetScopeFilter == "sampler" ? .semibold : .regular)
                    Spacer()
                    Text("\(viewModel.notebookPresets.presets.filter { $0.scope == "sampler" }.count)")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            Button {
                viewModel.notebookPresets.presetScopeFilter = "full"
            } label: {
                HStack {
                    Text("Full (+ System Prompt)")
                        .fontWeight(viewModel.notebookPresets.presetScopeFilter == "full" ? .semibold : .regular)
                    Spacer()
                    Text("\(viewModel.notebookPresets.presets.filter { $0.scope == "full" }.count)")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
        }
    }
}

private struct ModelsFilterSidebarSection: View {
    @Bindable var viewModel: HeylookWorkbenchViewModel

    var body: some View {
        Section("Provider Filter") {
            Button {
                viewModel.modelsPerf.selectedProviderFilter = nil
            } label: {
                HStack {
                    Label("All Providers", systemImage: "square.stack.3d.up")
                        .fontWeight(viewModel.modelsPerf.selectedProviderFilter == nil ? .semibold : .regular)
                    Spacer()
                    Text("\(viewModel.modelsPerf.registeredModels.count)")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            ForEach(EngineProviderKind.allCases, id: \.self) { provider in
                let count = viewModel.modelsPerf.modelCountsByProvider[provider] ?? 0
                Button {
                    viewModel.modelsPerf.selectedProviderFilter = provider
                } label: {
                    HStack {
                        Text(provider.displayName)
                            .fontWeight(viewModel.modelsPerf.selectedProviderFilter == provider ? .semibold : .regular)
                        Spacer()
                        Text("\(count)")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
        }

        Section("Model Actions") {
            Button {
                Task { await viewModel.modelsPerf.rescanConfiguredModels() }
            } label: {
                Label("Re-scan heylook.toml", systemImage: "arrow.clockwise")
            }
            .buttonStyle(.plain)

            Button {
                viewModel.modelsPerf.convertingSourceModel = nil
                viewModel.modelsPerf.showMLXConverterSheet = true
            } label: {
                Label("Quantize / Convert MLX…", systemImage: "cube.transparent")
            }
            .buttonStyle(.plain)

            Button(role: .destructive) {
                if viewModel.modelsPerf.schedulerMetrics.loadedGPUModels.isEmpty && viewModel.modelsPerf.schedulerMetrics.loadedANEModels.isEmpty {
                    Task { await viewModel.modelsPerf.unloadAllModels() }
                } else {
                    viewModel.pendingConfirmation = .unloadAllModels
                }
            } label: {
                Label("Unload All Models", systemImage: "eject.circle")
            }
            .buttonStyle(.plain)
        }
    }
}

private struct PerfQuickActionsSidebarSection: View {
    @Bindable var viewModel: HeylookWorkbenchViewModel

    var body: some View {
        Section("Telemetry & Server") {
            Button {
                Task { await viewModel.modelsPerf.refreshMetrics() }
            } label: {
                Label("Refresh Telemetry", systemImage: "arrow.clockwise")
            }
            .buttonStyle(.plain)

            Button {
                Task { await viewModel.modelsPerf.toggleServer() }
            } label: {
                Label(
                    viewModel.modelsPerf.isServerRunning ? "Stop HTTP Server" : "Start HTTP Server",
                    systemImage: viewModel.modelsPerf.isServerRunning ? "stop.circle" : "play.circle"
                )
            }
            .buttonStyle(.plain)

            Button(role: .destructive) {
                if viewModel.modelsPerf.schedulerMetrics.loadedGPUModels.isEmpty && viewModel.modelsPerf.schedulerMetrics.loadedANEModels.isEmpty {
                    Task { await viewModel.modelsPerf.unloadAllModels() }
                } else {
                    viewModel.pendingConfirmation = .unloadAllModels
                }
            } label: {
                Label("Unload All & Reclaim Memory", systemImage: "memorychip")
            }
            .buttonStyle(.plain)
        }
    }
}

// MARK: - Keyboard Shortcuts Cheat Sheet

private struct KeyboardShortcutsSheet: View {
    @Environment(\.dismiss) private var dismiss
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.colorSchemeContrast) private var colorSchemeContrast

    private let shortcuts: [(category: String, items: [(keys: String, action: String)])] = [
        (
            "Navigation & Surfaces",
            [
                ("⌘1 – ⌘6", "Switch between Chat, Notebook, Presets, Embeddings, Models, and Perf"),
                ("⌥⌘I", "Toggle Right Inspector (Presets, Samplers & System Prompt)"),
                ("? / ⌘/", "Show / Hide Keyboard Shortcuts")
            ]
        ),
        (
            "Chat & Notebook Generation",
            [
                ("⌘N", "New Conversation"),
                ("⇧⌘N", "New Notebook"),
                ("⌘↩", "Send Chat Prompt / Continue Notebook at Cursor"),
                ("⇧⌘V", "Paste Image from Clipboard into Chat Composer"),
                ("Esc", "Close Sheets, Editor & Drawers → Stop Active Generation")
            ]
        ),
        (
            "Window & Lifecycle",
            [
                ("⌥⌘N", "Open Workbench Window"),
                ("⌘S", "Save Active Notebook Snapshot")
            ]
        )
    ]

    var body: some View {
        let contrastStyle = AdaptiveContrastStyle(colorSchemeContrast)
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                HStack {
                    Label("Keyboard Shortcuts", systemImage: "keyboard")
                        .font(.headline)
                    Spacer()
                    Button("Done") { dismiss() }
                        .buttonStyle(.borderedProminent)
                        .controlSize(.small)
                        .keyboardShortcut(.defaultAction)
                }

                Divider()

                ForEach(shortcuts, id: \.category) { group in
                    VStack(alignment: .leading, spacing: 6) {
                        Text(group.category)
                            .font(.caption.weight(.semibold))
                            .foregroundStyle(.secondary)
                        ForEach(group.items, id: \.keys) { item in
                            HStack(spacing: 12) {
                                Text(item.action)
                                    .font(.caption)
                                Spacer()
                                Text(item.keys)
                                    .font(.caption.monospaced().weight(.semibold))
                                    .padding(.horizontal, 7)
                                    .padding(.vertical, 2)
                                    .background(Color.secondary.opacity(contrastStyle.chipFillOpacity), in: RoundedRectangle(cornerRadius: 5))
                                    .overlay(
                                        RoundedRectangle(cornerRadius: 5)
                                            .strokeBorder(contrastStyle.borderColor(.secondary), lineWidth: contrastStyle.isIncreased ? 1 : 0)
                                    )
                            }
                        }
                    }
                }
            }
            .padding(20)
        }
        .frame(minWidth: horizontalSizeClass == .compact ? nil : 440)
    }
}
