import AppKit
import SwiftUI

struct ContentView: View {
    @Environment(Backend.self) private var backend
    @Environment(Playing.self) private var playing
    @State private var window: NSWindow?
    @State private var monitor: Any?

    var body: some View {
        @Bindable var playing = playing
        NavigationSplitView {
            SidebarView()
                .navigationSplitViewColumnWidth(min: 200, ideal: 240, max: 320)
        } detail: {
            Group {
                switch playing.view {
                case .play: PlayingView()
                case .library: LibraryView()
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .overlay(alignment: .top) { banner }
        }
        .toolbar {
            ToolbarItem(placement: .principal) {
                Picker("View", selection: $playing.view) {
                    Text("Playing").tag(Playing.View.play)
                    Text("Library").tag(Playing.View.library)
                }
                .pickerStyle(.segmented)
                .fixedSize()
            }
            ToolbarItem(placement: .primaryAction) { StatusView() }
        }
        .toolbar(removing: .title)
        .frame(minWidth: 900, minHeight: 600)
        .background(WindowReader(window: $window))
        .onChange(of: backend.pieceId, initial: true) { playing.use(backend.pieceId) }
        .onAppear(perform: listenForKeys)
        .onDisappear { monitor.map(NSEvent.removeMonitor) }
    }

    @ViewBuilder private var banner: some View {
        if let error = backend.error {
            Text(error)
                .padding(.horizontal, 13).padding(.vertical, 8)
                .glassEffect(.regular.tint(.red.opacity(0.25)))
                .padding(13)
        } else if !backend.connected {
            Text("Starting the backend…")
                .foregroundStyle(.secondary)
                .padding(.horizontal, 13).padding(.vertical, 8)
                .glassEffect()
                .padding(13)
        }
    }

    /// Keys and pedals in this window, unless you are typing in a field.
    private func listenForKeys() {
        guard monitor == nil else { return }
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { incoming in
            // Monitors run on the main thread, with the event.
            nonisolated(unsafe) let event = incoming
            let handled = MainActor.assumeIsolated {
                guard let window, event.window === window, !(window.firstResponder is NSText),
                    let key = Keys.key(for: event), let action = playing.action(for: key)
                else { return false }
                if !event.isARepeat { playing.run(action) }
                return true
            }
            return handled ? nil : incoming
        }
    }
}

/// The backend's state, in the toolbar.
struct StatusView: View {
    @Environment(Backend.self) private var backend

    var body: some View {
        let (text, color): (String, Color) =
            !backend.connected
            ? ("Offline", .secondary)
            : backend.kind == "fake" ? ("Demo follower", .orange) : ("Connected", .green)
        Label {
            Text(text)
        } icon: {
            Circle().fill(color).frame(width: 7, height: 7)
        }
        .labelStyle(.titleAndIcon)
        .font(.callout)
        .foregroundStyle(.secondary)
        .padding(.horizontal, 8)
        .help("Backend at \(Backend.url.absoluteString)")
    }
}

/// Hands out the hosting NSWindow, to tell its key presses from the Settings window's.
struct WindowReader: NSViewRepresentable {
    @Binding var window: NSWindow?

    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        DispatchQueue.main.async {
            window = view.window
            // Nothing focused at first, so keys and pedals reach the playing view.
            view.window?.makeFirstResponder(nil)
        }
        return view
    }

    func updateNSView(_ nsView: NSView, context: Context) {}
}
