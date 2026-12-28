//
//  DynaMoEApp.swift
//  DynaMoE
//
//  Created by Derek Parris on 8/16/26.
//

import SwiftUI
import SwiftData
import Combine
import Sparkle
import UserNotifications

final class UpdaterViewModel: ObservableObject {
    static let shared = UpdaterViewModel()

    private let updaterController: SPUStandardUpdaterController
    private var stateCancellable: AnyCancellable?

    // Mirrors SPUUpdater.canCheckForUpdates (KVO-observable) so views can react to it
    @Published private(set) var canCheckForUpdates: Bool = false

    private init() {
        let isTesting = ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil || NSClassFromString("XCTestCase") != nil
        updaterController = SPUStandardUpdaterController(startingUpdater: !isTesting, updaterDelegate: nil, userDriverDelegate: nil)

        if !isTesting {
            stateCancellable = updaterController.updater.publisher(for: \.canCheckForUpdates)
                .removeDuplicates()
                .receive(on: RunLoop.main)
                .sink { [weak self] value in
                    self?.canCheckForUpdates = value
                }
        }
    }

    var automaticallyChecksForUpdates: Bool {
        get { updaterController.updater.automaticallyChecksForUpdates }
        set { updaterController.updater.automaticallyChecksForUpdates = newValue }
    }

    func checkForUpdates() {
        updaterController.checkForUpdates(nil)
    }
}

final class AppZoomManager: ObservableObject {
    static let shared = AppZoomManager()

    @Published var zoomScale: CGFloat {
        didSet {
            UserDefaults.standard.set(Double(zoomScale), forKey: "dynamoe_ui_zoom_scale")
            showZoomHUD()
        }
    }

    @Published var hudText: String? = nil
    private var hudDismissTask: Task<Void, Never>? = nil

    init() {
        let saved = UserDefaults.standard.double(forKey: "dynamoe_ui_zoom_scale")
        self.zoomScale = (saved >= 0.5 && saved <= 3.0) ? CGFloat(saved) : 1.0
    }

    func zoomIn() {
        if zoomScale < 2.5 {
            zoomScale = min(2.5, (zoomScale + 0.15).roundedScale())
        }
    }

    func zoomOut() {
        if zoomScale > 0.6 {
            zoomScale = max(0.6, (zoomScale - 0.15).roundedScale())
        }
    }

    func resetZoom() {
        zoomScale = 1.0
    }

    private func showZoomHUD() {
        let percent = Int(round(zoomScale * 100))
        hudText = "\(percent)%"
        hudDismissTask?.cancel()
        hudDismissTask = Task { @MainActor in
            try? await Task.sleep(nanoseconds: 1_200_000_000)
            if !Task.isCancelled {
                self.hudText = nil
            }
        }
    }

    var dynamicTypeSize: DynamicTypeSize {
        if zoomScale <= 0.75 { return .xSmall }
        if zoomScale <= 0.85 { return .small }
        if zoomScale <= 0.95 { return .medium }
        if zoomScale <= 1.05 { return .large }
        if zoomScale <= 1.15 { return .xLarge }
        if zoomScale <= 1.25 { return .xxLarge }
        if zoomScale <= 1.45 { return .xxxLarge }
        if zoomScale <= 1.75 { return .accessibility1 }
        if zoomScale <= 2.05 { return .accessibility2 }
        if zoomScale <= 2.35 { return .accessibility3 }
        return .accessibility4
    }
}

private extension CGFloat {
    func roundedScale() -> CGFloat {
        return (self * 100.0).rounded() / 100.0
    }
}

@main
struct DynaMoEApp: App {
    @ObservedObject private var zoomManager = AppZoomManager.shared
    @Environment(\.openWindow) private var openWindow
    @StateObject private var updaterViewModel = UpdaterViewModel.shared

    init() {
        // Local OpenAI-compatible server (M2): auto-start when previously
        // enabled via the Settings tab (`dynamoe_server_enabled`). App init is
        // deterministic where view .onAppear ordering is not.
        if !isTesting,
           UserDefaults.standard.object(forKey: ServerController.enabledKey) != nil,
           UserDefaults.standard.bool(forKey: ServerController.enabledKey) {
            ServerController.shared.start()
        }

        // MCP servers (Phase 7): load mcp.json, watch it for edits, and connect
        // whatever is enabled. Nothing here blocks launch: each server connects
        // on its own task and reports into MCPManager's published state.
        if !isTesting {
            MCPManager.shared.bootstrap()
        }

        // Skills (Phase 8): load skills.json, scan the skill folders, and watch
        // them for additions. The prompt advertises names and descriptions
        // only; the model reads a SKILL.md on demand with `skill_load`.
        if !isTesting {
            SkillsRegistry.shared.bootstrap()
        }

        // Background subagents are opt-in, so an absent switch reads as off.
        // Before this build the feature was always on, and an install that used
        // it must not lose that silently: seed the switch once from evidence of
        // prior use. An explicitly stored value is never touched, and a fresh
        // install has neither signal, so it stays off.
        if !isTesting {
            SubagentFeatureSettings.migrateIfNeeded()
        }

        // A finish banner is only useful if its click lands somewhere. The
        // delegate opens the inspector on the run the notice names.
        if !isTesting {
            UNUserNotificationCenter.current().delegate = SubagentNotificationDelegate.shared
        }
    }

    var sharedModelContainer: ModelContainer = {
        let schema = Schema([
            Item.self,
        ])
        let modelConfiguration = ModelConfiguration(schema: schema, isStoredInMemoryOnly: false)

        do {
            return try ModelContainer(for: schema, configurations: [modelConfiguration])
        } catch {
            fatalError("Could not create ModelContainer: \(error)")
        }
    }()

    private var isTesting: Bool {
        ProcessInfo.processInfo.environment["XCTestConfigurationFilePath"] != nil || NSClassFromString("XCTestCase") != nil
    }

    var body: some Scene {
        // A single main window, not a WindowGroup. Chat sessions are per-window
        // `@State` and the model/engine/KV cache are process-wide singletons, so a
        // second window could never run inference safely and would race on saves
        // (one window's full-snapshot save overwriting or orphan-deleting another
        // window's conversations). One window makes the snapshot save authoritative.
        Window("DynaMoE", id: "dynamoe-main") {
            if isTesting {
                Text("Running XCTest...")
            } else {
                ContentView()
                    .environmentObject(zoomManager)
                    .dynamicTypeSize(zoomManager.dynamicTypeSize)
            }
        }
        .modelContainer(sharedModelContainer)
        .commands {
            CommandGroup(replacing: .appInfo) {
                Button("About DynaMoE") {
                    openWindow(id: "about-dynamoe")
                }
            }
            CommandGroup(after: .appInfo) {
                Button("Check for Updates…") {
                    updaterViewModel.checkForUpdates()
                }
                .keyboardShortcut("u", modifiers: .command)
                .disabled(!updaterViewModel.canCheckForUpdates)
            }
            CommandGroup(replacing: .appSettings) {
                Button("Settings…") {
                    NotificationCenter.default.post(name: .openDynaMoESettings, object: nil)
                }
                .keyboardShortcut(",", modifiers: .command)
            }
            // ContentView owns the conversation list, so the command reaches it
            // the same way Settings does: a notification.
            CommandGroup(replacing: .newItem) {
                Button("New Chat") {
                    NotificationCenter.default.post(name: .newChatRequested, object: nil)
                }
                .keyboardShortcut("n", modifiers: .command)
            }
            SidebarCommands()
            CommandGroup(after: .sidebar) {
                Divider()
                Button("Actual Size") {
                    AppZoomManager.shared.resetZoom()
                }
                .keyboardShortcut("0", modifiers: .command)

                Button("Zoom In") {
                    AppZoomManager.shared.zoomIn()
                }
                .keyboardShortcut("=", modifiers: .command)

                Button("Zoom Out") {
                    AppZoomManager.shared.zoomOut()
                }
                .keyboardShortcut("-", modifiers: .command)
            }
            CommandGroup(replacing: .help) {
                Button("DynaMoE Help & Settings Guide") {
                    openWindow(id: "dynamoe-help")
                }
                .keyboardShortcut("?", modifiers: .command)
            }
            // The inspector toggle's tooltip promises ⌘D, and a tooltip is not a
            // binding: the button was the only way in from the keyboard. The
            // menu item is the binding, and it toggles the same state.
            CommandGroup(after: .toolbar) {
                Button("Toggle Subagent Inspector") {
                    withAnimation(.easeInOut(duration: 0.2)) {
                        SubagentManager.shared.isDrawerOpen.toggle()
                    }
                }
                .keyboardShortcut("d", modifiers: .command)
            }
        }

        Window("About DynaMoE", id: "about-dynamoe") {
            AboutDynaMoEView()
        }
        .windowResizability(.contentSize)

        Window("DynaMoE Help & Settings Guide", id: "dynamoe-help") {
            HelpAndSettingsGuideView()
        }
        .defaultSize(width: 880, height: 680)
    }
}
