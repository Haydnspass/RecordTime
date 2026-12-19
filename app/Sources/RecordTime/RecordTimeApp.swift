// RecordTime, native: one main window (bookmarks sidebar, playing view, library) and
// the standard Settings window (⌘,).

import AppKit
import SwiftUI

@main
struct RecordTimeApp: App {
    @NSApplicationDelegateAdaptor private var delegate: AppDelegate
    @State private var backend: Backend
    @State private var playing: Playing

    init() {
        let backend = Backend()
        _backend = State(initialValue: backend)
        _playing = State(initialValue: Playing(backend: backend))
    }

    var body: some Scene {
        Window("RecordTime", id: "main") {
            ContentView()
                .environment(backend)
                .environment(playing)
                .tint(.navy)
                .onAppear { backend.connect() }
        }
        .defaultSize(width: 1280, height: 820)
        .commands {
            SidebarCommands()
            CommandGroup(before: .sidebar) {
                Button("Playing") { playing.view = .play }.keyboardShortcut("1")
                Button("Library") { playing.view = .library }.keyboardShortcut("2")
                Divider()
            }
            CommandMenu("Playing") {
                Button(backend.running ? "Stop" : "Start") { playing.toggle() }
                    .keyboardShortcut(.return, modifiers: .command)
                Button("Bookmark This Bar") { playing.bookmark() }
                    .keyboardShortcut("d", modifiers: .command)
                    .disabled(backend.position == nil)
                Divider()
                Button("Previous Bookmark") { playing.step(-1) }
                    .keyboardShortcut(.leftArrow, modifiers: [.command, .option])
                Button("Next Bookmark") { playing.step(1) }
                    .keyboardShortcut(.rightArrow, modifiers: [.command, .option])
            }
        }

        SwiftUI.Settings {
            SettingsView()
                .environment(backend)
                .tint(.navy)
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    @MainActor private let process = BackendProcess()

    func applicationDidFinishLaunching(_ notification: Notification) {
        Task { @MainActor in await process.startIfNeeded() }
    }

    func applicationWillTerminate(_ notification: Notification) {
        MainActor.assumeIsolated { process.stop() }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}

extension Color {
    /// The app's navy; lighter in dark mode so it still reads.
    static let navy = Color(
        nsColor: NSColor(name: "navy") { appearance in
            appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua
                ? NSColor(srgbRed: 0.45, green: 0.62, blue: 0.88, alpha: 1)
                : NSColor(srgbRed: 0x14 / 255, green: 0x32 / 255, blue: 0x5c / 255, alpha: 1)
        })
    static let cut = Color(nsColor: .systemOrange)
}
