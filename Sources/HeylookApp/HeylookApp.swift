import Observation
import SwiftUI
import UniformTypeIdentifiers
import HeylookCore
import HeylookUI

#if os(macOS)
import AppKit

@MainActor
final class HeylookAppDelegate: NSObject, NSApplicationDelegate {
    func applicationWillFinishLaunching(_ notification: Notification) {
        NSApplication.shared.setActivationPolicy(.regular)
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate()
        for window in NSApplication.shared.windows {
            window.styleMask.insert(.resizable)
            window.makeKeyAndOrderFront(nil)
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }
}
#endif

@main
struct HeylookApp: App {
    #if os(macOS)
    @NSApplicationDelegateAdaptor(HeylookAppDelegate.self) private var appDelegate
    #endif
    @Environment(\.scenePhase) private var scenePhase
    @State private var viewModel = HeylookWorkbenchViewModel()

    init() {
        #if os(macOS)
        NSApplication.shared.setActivationPolicy(.regular)
        NSApplication.shared.activate()
        #endif
    }

    var body: some Scene {
        WindowGroup("Heylook Workbench", id: "workbench") {
            HeylookRootView(viewModel: viewModel)
                #if os(macOS)
                .frame(minWidth: 980, minHeight: 640)
                .onAppear {
                    NSApplication.shared.setActivationPolicy(.regular)
                    NSApplication.shared.activate()
                    for window in NSApplication.shared.windows {
                        window.styleMask.insert(.resizable)
                        window.makeKeyAndOrderFront(nil)
                    }
                }
                #endif
                .onChange(of: scenePhase) { _, newPhase in
                    if newPhase == .inactive || newPhase == .background {
                        viewModel.flushPendingEdits()
                    }
                }
        }
        #if os(macOS)
        .defaultSize(width: 1360, height: 860)
        .windowResizability(.contentMinSize)
        .commands {
            SidebarCommands()
            InspectorCommands()
            CommandGroup(replacing: .newItem) {
                HeylookNewItemCommandsView(viewModel: viewModel)
            }
        }
        #endif

        #if os(macOS)
        Settings {
            HeylookSettingsView(viewModel: viewModel)
        }

        MenuBarExtra(
            "Heylook",
            systemImage: viewModel.modelsPerf.isServerRunning ? "bolt.horizontal.circle.fill" : "bolt.horizontal.circle"
        ) {
            HeylookMenuBarMenuContent(viewModel: viewModel)
        }
        #endif
    }
}

#if os(macOS)
private struct HeylookNewItemCommandsView: View {
    @Bindable var viewModel: HeylookWorkbenchViewModel
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        Button {
            openAndActivateWorkbench()
            viewModel.activeSurface = .chat
            viewModel.chat.createNewConversation()
        } label: {
            Label("New Conversation", systemImage: "plus.bubble")
                .labelStyle(.titleAndIcon)
        }
        .keyboardShortcut("n", modifiers: [.command])

        Button {
            openAndActivateWorkbench()
            viewModel.activeSurface = .notebook
            viewModel.notebookPresets.createNewNotebook()
        } label: {
            Label("New Notebook", systemImage: "doc.badge.plus")
                .labelStyle(.titleAndIcon)
        }
        .keyboardShortcut("n", modifiers: [.command, .shift])

        Button {
            openAndActivateWorkbench()
        } label: {
            Label("Open Workbench Window", systemImage: "macwindow")
                .labelStyle(.titleAndIcon)
        }
        .keyboardShortcut("n", modifiers: [.command, .option])

        Divider()

        ForEach(Array(HeylookSurface.allCases.enumerated()), id: \.element.id) { idx, surface in
            Button {
                openAndActivateWorkbench()
                viewModel.activeSurface = surface
            } label: {
                Label("Show \(surface.rawValue)", systemImage: surface.icon)
                    .labelStyle(.titleAndIcon)
            }
            .keyboardShortcut(KeyEquivalent(Character("\(idx + 1)")), modifiers: [.command])
        }
    }

    private func openAndActivateWorkbench() {
        if NSApplication.shared.windows.allSatisfy({ !$0.isVisible }) {
            openWindow(id: "workbench")
        }
        NSApplication.shared.activate()
    }
}

private struct HeylookMenuBarMenuContent: View {
    @Bindable var viewModel: HeylookWorkbenchViewModel
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Heylook Inference & ANE Server")
                .font(.headline)

            Text(
                viewModel.modelsPerf.isServerRunning
                    ? "Online • 127.0.0.1:\(viewModel.modelsPerf.serverPort)"
                    : "Server Stopped"
            )
            .font(.caption.monospaced())

            Text(
                String(
                    format: "Memory: %d MB Metal • %d MB RSS • %.1f GB Sys RAM • %.0f%% CPU",
                    viewModel.modelsPerf.memorySnapshot.metalCurrentAllocatedMB,
                    viewModel.modelsPerf.memorySnapshot.processResidentMB,
                    viewModel.modelsPerf.memorySnapshot.ramUsedGB,
                    viewModel.modelsPerf.memorySnapshot.cpuPercent
                )
            )
            .font(.caption2.monospaced())
            .foregroundStyle(.secondary)

            let gpuList = viewModel.modelsPerf.schedulerMetrics.loadedGPUModels
            let aneList = viewModel.modelsPerf.schedulerMetrics.loadedANEModels
            if gpuList.isEmpty && aneList.isEmpty {
                Text("Residency: 0 GPU • 0 ANE models loaded")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            } else {
                if !gpuList.isEmpty {
                    Text("GPU (\(gpuList.count)): \(gpuList.joined(separator: ", "))")
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                if !aneList.isEmpty {
                    Text("ANE (\(aneList.count)): \(aneList.joined(separator: ", "))")
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
            }

            Divider()

            Button {
                openWindow(id: "workbench")
                NSApplication.shared.activate()
            } label: {
                Label("Open Workbench", systemImage: "macwindow")
                    .labelStyle(.titleAndIcon)
            }

            Button {
                Task { await viewModel.modelsPerf.toggleServer() }
            } label: {
                Label(
                    viewModel.modelsPerf.isServerRunning ? "Stop Server" : "Start Server",
                    systemImage: viewModel.modelsPerf.isServerRunning ? "stop.circle" : "play.circle"
                )
                .labelStyle(.titleAndIcon)
            }

            Button {
                Task { await viewModel.modelsPerf.unloadAllModels() }
            } label: {
                Label("Unload All Models", systemImage: "eject.circle")
                    .labelStyle(.titleAndIcon)
            }

            Divider()

            Button {
                Task {
                    await viewModel.shutdown()
                    NSApplication.shared.terminate(nil)
                }
            } label: {
                Label("Quit Heylook", systemImage: "power")
                    .labelStyle(.titleAndIcon)
            }
        }
        .padding(8)
    }
}

struct HeylookSettingsView: View {
    @Bindable var viewModel: HeylookWorkbenchViewModel
    @State private var showScanFolderImporter: Bool = false
    @State private var showClearDataConfirmation: Bool = false

    var body: some View {
        @Bindable var modelsPerf = viewModel.modelsPerf
        @Bindable var embeddings = viewModel.embeddings
        TabView {
            Tab("Server & Network", systemImage: "network") {
                Form {
                    Section("Embedded HTTP & SSE Server") {
                        LabeledContent("Server Status") {
                            HStack(spacing: 8) {
                                Circle()
                                    .fill(viewModel.modelsPerf.isServerRunning ? Color.green : Color.secondary)
                                    .frame(width: 8, height: 8)
                                Text(viewModel.modelsPerf.isServerRunning ? "Online (127.0.0.1:\(viewModel.modelsPerf.serverPort))" : "Offline")
                                    .font(.caption.monospaced())
                                Button(viewModel.modelsPerf.isServerRunning ? "Stop" : "Start") {
                                    Task { await viewModel.modelsPerf.toggleServer() }
                                }
                                .buttonStyle(.borderedProminent)
                                .controlSize(.small)
                            }
                        }
                        TextField("Remote Peer URL", text: $modelsPerf.remoteServerURLString)
                            .font(.caption.monospaced())
                    }
                }
                .formStyle(.grouped)
            }

            Tab("Models & Scan Folders", systemImage: "folder.badge.gearshape") {
                Form {
                    Section {
                        if HeylookConfig.isReadOnlyModelConfig {
                            Label("Read-only mode active (HEYLOOK_READONLY_MODEL_CONFIG=1)", systemImage: "lock.fill")
                                .font(.caption)
                                .foregroundStyle(.orange)
                        }

                        if viewModel.modelsPerf.config.scanFolders.isEmpty {
                            Text("No scan_folders configured in heylook.toml.")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        } else {
                            ForEach(viewModel.modelsPerf.config.scanFolders, id: \.self) { folder in
                                HStack {
                                    Image(systemName: "folder.fill")
                                        .foregroundStyle(.secondary)
                                    Text(folder)
                                        .font(.caption.monospaced())
                                        .lineLimit(1)
                                        .truncationMode(.middle)
                                    Spacer()
                                    Button(role: .destructive) {
                                        Task { await viewModel.modelsPerf.removeModelScanFolder(folder) }
                                    } label: {
                                        Image(systemName: "minus.circle.fill")
                                            .foregroundStyle(.red)
                                            .frame(minWidth: 28, minHeight: 28)
                                            .contentShape(Rectangle())
                                    }
                                    .buttonStyle(.plain)
                                    .disabled(HeylookConfig.isReadOnlyModelConfig)
                                    .help("Remove folder from heylook.toml")
                                }
                            }
                        }

                        HStack(spacing: 10) {
                            Button {
                                showScanFolderImporter = true
                            } label: {
                                Label("Add Scan Folder…", systemImage: "folder.badge.plus")
                            }
                            .disabled(HeylookConfig.isReadOnlyModelConfig)

                            Button {
                                Task { await viewModel.modelsPerf.rescanConfiguredModels() }
                            } label: {
                                Label("Re-scan Models", systemImage: "arrow.clockwise")
                            }
                        }
                    } header: {
                        Text("heylook.toml [scan] Folders")
                    }
                }
                .formStyle(.grouped)
                .fileImporter(
                    isPresented: $showScanFolderImporter,
                    allowedContentTypes: [.folder],
                    allowsMultipleSelection: true
                ) { result in
                    if case .success(let urls) = result {
                        Task {
                            for url in urls {
                                await modelsPerf.addModelScanFolder(url)
                            }
                        }
                    }
                }
            }

            Tab("Embeddings & ANE", systemImage: "sparkles.rectangle.stack") {
                Form {
                    Section("Default Checkpoint & Server") {
                        TextField("Embedding Checkpoint Path", text: $embeddings.checkpointPath)
                            .font(.caption.monospaced())
                        TextField("Embedding Server URL", text: $embeddings.embeddingServerURLString)
                            .font(.caption.monospaced())
                        Toggle("Include Video Soundtrack (16 kHz Audio)", isOn: $embeddings.loadAudioFromVideo)
                    }
                }
                .formStyle(.grouped)
            }

            Tab("Data & Reset", systemImage: "externaldrive.badge.minus") {
                Form {
                    Section("SQLite Store Maintenance") {
                        LabeledContent("Conversations & Notebooks") {
                            Text("\(viewModel.chat.conversations.count) conversations • \(viewModel.notebookPresets.notebooks.count) notebooks • \(viewModel.notebookPresets.presets.count) presets")
                                .font(.caption.monospaced())
                                .foregroundStyle(.secondary)
                        }
                        Button("Clear All Conversations & Notebooks…", role: .destructive) {
                            showClearDataConfirmation = true
                        }
                    }
                }
                .formStyle(.grouped)
                .confirmationDialog(
                    "Clear All Conversations & Notebooks?",
                    isPresented: $showClearDataConfirmation
                ) {
                    Button("Clear All Data", role: .destructive) {
                        viewModel.clearAllStoreData()
                    }
                    Button("Cancel", role: .cancel) {}
                } message: {
                    Text("Permanently delete all conversations, messages, media blobs, turn stats, and notebooks? Saved presets and indexed embeddings are preserved.")
                }
            }
        }
        .frame(minWidth: 560, minHeight: 360)
    }
}
#endif
