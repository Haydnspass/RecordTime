import AppKit
import SwiftUI

/// Settings (⌘,) as in System Settings: panes in a sidebar with search, grouped forms.
struct SettingsView: View {
    @State private var pane: Pane? = .microphone
    @State private var search = ""

    enum Pane: String, CaseIterable, Identifiable {
        case microphone, accompaniment, shortcuts, about
        var id: Self { self }

        var title: String {
            switch self {
            case .microphone: "Microphone"
            case .accompaniment: "Accompaniment"
            case .shortcuts: "Keys & Pedal"
            case .about: "About"
            }
        }

        var icon: String {
            switch self {
            case .microphone: "mic.fill"
            case .accompaniment: "speaker.wave.2.fill"
            case .shortcuts: "keyboard.fill"
            case .about: "info"
            }
        }

        var color: Color {
            switch self {
            case .microphone: .red
            case .accompaniment: .navy
            case .shortcuts: .gray
            case .about: .blue
            }
        }

        /// What search finds a pane by, beyond its title.
        var keywords: [String] {
            switch self {
            case .microphone: ["input", "audio", "device", "interface", "piano"]
            case .accompaniment:
                [
                    "output", "audio", "device", "airplay", "bluetooth", "wireless", "latency", "delay", "speaker",
                    "orchestra",
                ]
            case .shortcuts: ["shortcut", "key", "pedal", "page turner", "bookmark", "layout", "start", "stop"]
            case .about: ["version"]
            }
        }
    }

    private var panes: [Pane] {
        let query = search.trimmingCharacters(in: .whitespaces).lowercased()
        guard !query.isEmpty else { return Pane.allCases }
        return Pane.allCases.filter { pane in
            pane.title.lowercased().contains(query) || pane.keywords.contains { $0.contains(query) }
        }
    }

    var body: some View {
        NavigationSplitView {
            List(panes, selection: $pane) { pane in
                Label {
                    Text(pane.title)
                } icon: {
                    Image(systemName: pane.icon)
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(.white)
                        .frame(width: 22, height: 22)
                        .background(pane.color.gradient, in: RoundedRectangle(cornerRadius: 6))
                }
                .padding(.vertical, 2)
            }
            .searchable(text: $search, placement: .sidebar, prompt: "Search")
            .onChange(of: search) {
                if let first = panes.first, !panes.contains(where: { $0 == pane }) { pane = first }
            }
            .navigationSplitViewColumnWidth(min: 210, ideal: 220, max: 260)
            // The Settings window keeps its sidebar narrow otherwise.
            .frame(minWidth: 210)
            .toolbar(removing: .sidebarToggle)
        } detail: {
            Group {
                switch pane ?? .microphone {
                case .microphone: MicrophoneSettings()
                case .accompaniment: AccompanimentSettings()
                case .shortcuts: ShortcutSettings()
                case .about: AboutSettings()
                }
            }
            .navigationTitle((pane ?? .microphone).title)
        }
        .frame(width: 720, height: 500)
    }
}

// MARK: Audio

/// Reads and saves settings through the backend, which tells every window.
@MainActor
private struct SettingsBindings {
    var backend: Backend

    func value<T>(_ path: KeyPath<Settings, T>, _ key: String, default fallback: T) -> Binding<T> {
        Binding(
            get: { backend.settings?[keyPath: path] ?? fallback },
            set: { new in Task { await backend.save([key: new]) } }
        )
    }

    func device(_ path: KeyPath<Settings, String?>, _ key: String) -> Binding<String?> {
        Binding(
            get: { backend.settings?[keyPath: path] ?? nil },
            set: { new in Task { await backend.save([key: new ?? NSNull()]) } }
        )
    }
}

/// The sound devices, fresh whenever the app comes back to the front (a plugged-in interface).
private struct DeviceList: ViewModifier {
    @Environment(Backend.self) private var backend
    @Binding var devices: AudioDevices

    func body(content: Content) -> some View {
        content
            .task { devices = await backend.audioDevices() }
            .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
                Task { devices = await backend.audioDevices() }
            }
    }
}

private struct MicrophoneSettings: View {
    @Environment(Backend.self) private var backend
    @State private var devices = AudioDevices(devices: [], error: nil)

    var body: some View {
        let bind = SettingsBindings(backend: backend)
        Form {
            Section {
                Picker("Input", selection: bind.device(\.inputDevice, "input_device")) {
                    Text("System Default").tag(String?.none)
                    Divider()
                    ForEach(devices.devices.filter { $0.inputs > 0 }, id: \.name) { device in
                        Text(device.name).tag(Optional(device.name))
                    }
                }
            } footer: {
                Text("The microphone that hears your piano. An audio interface with a good microphone follows best.")
            }
            if let error = devices.error {
                Section { Label(error, systemImage: "exclamationmark.triangle").foregroundStyle(.orange) }
            }
        }
        .formStyle(.grouped)
        .disabled(backend.settings == nil)
        .modifier(DeviceList(devices: $devices))
    }
}

private struct AccompanimentSettings: View {
    @Environment(Backend.self) private var backend
    @State private var devices = AudioDevices(devices: [], error: nil)

    var body: some View {
        let bind = SettingsBindings(backend: backend)
        let wireless = backend.settings?.allowWirelessOutput == true
        Form {
            Section {
                Picker("Output", selection: bind.device(\.outputDevice, "output_device")) {
                    Text("System Default").tag(String?.none)
                    Divider()
                    ForEach(devices.devices.filter { $0.outputs > 0 }, id: \.name) { device in
                        Text(device.wireless ? "\(device.name) (wireless)" : device.name)
                            .tag(Optional(device.name))
                            .selectionDisabled(device.wireless && !wireless)
                    }
                }
            } footer: {
                Text("Where the orchestra plays.")
            }
            Section {
                Toggle(isOn: bind.value(\.allowWirelessOutput, "allow_wireless_output", default: false)) {
                    Text("Allow AirPlay and Bluetooth")
                    Text("They lag by a quarter second or more: too late to play along.")
                }
                LabeledContent {
                    Stepper(
                        value: bind.value(\.outputLatencyMs, "output_latency_ms", default: 0), in: 0...1000, step: 5
                    ) {
                        Text("\(backend.settings?.outputLatencyMs ?? 0) ms").monospacedDigit()
                    }
                } label: {
                    Text("Extra latency")
                    Text("Plays the orchestra earlier by this much, for speakers that lag.")
                }
            }
            if let error = devices.error {
                Section { Label(error, systemImage: "exclamationmark.triangle").foregroundStyle(.orange) }
            }
        }
        .formStyle(.grouped)
        .disabled(backend.settings == nil)
        .modifier(DeviceList(devices: $devices))
    }
}

// MARK: Shortcuts

private struct ShortcutSettings: View {
    @Environment(Backend.self) private var backend
    @State private var layouts: [ShortcutLayout] = []
    @State private var recording: Action?
    @State private var note: String?
    @State private var monitor: Any?

    var body: some View {
        let current = backend.settings?.shortcutLayout ?? ""
        Form {
            Section {
                Picker(
                    "Layout",
                    selection: Binding(
                        get: { current },
                        set: { id in Task { await backend.save(["shortcut_layout": id]) } }
                    )
                ) {
                    ForEach(layouts) { Text($0.name).tag($0.id) }
                    if current == "custom" {
                        Divider()
                        Text("Custom").tag("custom")
                    }
                }
            } footer: {
                Text(
                    layouts.first { $0.id == current }?.description
                        ?? "Your own keys. Pick a layout to start again from one.")
            }

            Section("Playing") { ForEach(Action.playing, id: \.self, content: row) }
            Section("Go to bookmark") { ForEach(Action.gotos, id: \.self, content: row) }
        }
        .formStyle(.grouped)
        .disabled(backend.settings == nil)
        .task { layouts = await backend.shortcutLayouts() }
        .onAppear(perform: listen)
        .onDisappear {
            monitor.map(NSEvent.removeMonitor)
            monitor = nil
            recording = nil
        }
    }

    private func row(_ action: Action) -> some View {
        LabeledContent {
            HStack(spacing: 5) {
                ForEach(keys(action), id: \.self) { key in
                    KeyCap(key)
                        .contextMenu { Button("Remove \(Keys.name(key))") { unassign(key, from: action) } }
                        .help("Right-click to remove")
                }
                if recording == action {
                    Text("Press a key… Esc cancels")
                        .font(.callout)
                        .foregroundStyle(Color.accentColor)
                } else {
                    Button("Add Key", systemImage: "plus") {
                        note = nil
                        recording = action
                    }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                }
            }
        } label: {
            Text(action.label)
            if let note, recording == nil, keys(action).contains(where: { note.contains(Keys.name($0)) }) {
                Text(note)
            }
        }
    }

    private func keys(_ action: Action) -> [String] {
        backend.settings?.shortcuts[action.rawValue] ?? []
    }

    private func listen() {
        guard monitor == nil else { return }
        monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { incoming in
            // Monitors run on the main thread, with the event.
            nonisolated(unsafe) let event = incoming
            let handled = MainActor.assumeIsolated {
                guard let action = recording else { return false }
                recording = nil
                if let key = Keys.key(for: event), key != "Escape" { assign(key, to: action) }
                return true
            }
            return handled ? nil : incoming
        }
    }

    /// Gives `key` to `action`; a key does one thing, so it leaves any other action.
    private func assign(_ key: String, to action: Action) {
        guard var shortcuts = backend.settings?.shortcuts else { return }
        let owner = Action.allCases.first { $0 != action && shortcuts[$0.rawValue]?.contains(key) == true }
        if let owner { shortcuts[owner.rawValue]?.removeAll { $0 == key } }
        if shortcuts[action.rawValue]?.contains(key) != true { shortcuts[action.rawValue, default: []].append(key) }
        note = owner.map { "\(Keys.name(key)) taken from \($0.label)." }
        Task { await backend.save(["shortcuts": shortcuts]) }
    }

    private func unassign(_ key: String, from action: Action) {
        guard var shortcuts = backend.settings?.shortcuts else { return }
        shortcuts[action.rawValue]?.removeAll { $0 == key }
        Task { await backend.save(["shortcuts": shortcuts]) }
    }
}

// MARK: About

private struct AboutSettings: View {
    var body: some View {
        VStack(spacing: 13) {
            Image(nsImage: NSApp.applicationIconImage).resizable().frame(width: 89, height: 89)
            Text("RecordTime").font(.title.weight(.semibold))
            Text("Version \(Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "–")")
                .foregroundStyle(.secondary)
            Text("Follows your playing from the microphone and keeps the orchestra with you.")
                .multilineTextAlignment(.center)
                .foregroundStyle(.secondary)
                .frame(maxWidth: 320)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}
