// The Python backend: its event stream, control and settings, and starting it.

import AppKit
import Foundation
import Observation

@MainActor @Observable
final class Backend {
    static let url = URL(string: "http://127.0.0.1:8765")!

    var connected = false
    var kind: String?
    var pieceId: String?
    var position: Position?
    var settings: Settings?
    var error: String?

    /// What the last click asked for, until the stream confirms it (true: running).
    private var expect: Bool?
    private var listener: Task<Void, Never>?

    /// Following right now, as far as the UI knows (clicks count before the stream catches up).
    var running: Bool {
        if let expect { return expect }
        guard let position else { return false }
        return position.state != "stopped"
    }

    // MARK: Event stream

    func connect() {
        guard listener == nil else { return }
        listener = Task { [weak self] in
            while !Task.isCancelled {
                await self?.listen()
                self?.connected = false
                try? await Task.sleep(for: .seconds(1))
            }
        }
    }

    private func listen() async {
        var request = URLRequest(url: Self.url.appending(path: "events"))
        request.timeoutInterval = 3600
        do {
            let (bytes, response) = try await URLSession.shared.bytes(for: request)
            guard (response as? HTTPURLResponse)?.statusCode == 200 else { return }
            connected = true
            error = nil
            Task { await self.loadSettings() }
            for try await line in bytes.lines where line.hasPrefix("data:") {
                receive(Data(line.dropFirst(5).trimmingCharacters(in: .whitespaces).utf8))
            }
        } catch {
            // Not running (yet): the loop in connect() tries again.
        }
    }

    private struct Envelope: Decodable { var type: String }

    private func receive(_ data: Data) {
        let decoder = JSONDecoder()
        guard let type = try? decoder.decode(Envelope.self, from: data).type else { return }
        switch type {
        case "hello":
            guard let hello = try? decoder.decode(Hello.self, from: data) else { return }
            if hello.protocol != protocolVersion {
                error = "Backend speaks protocol \(hello.protocol), this app \(protocolVersion)."
            }
            kind = hello.backend
            pieceId = hello.piece
        case "position":
            guard let position = try? decoder.decode(Position.self, from: data) else { return }
            self.position = position
            let stopped = position.state == "stopped"
            if let expect, expect != stopped { self.expect = nil }
        case "settings":
            settings = (try? decoder.decode(SettingsChanged.self, from: data))?.settings
        default:
            break
        }
    }

    // MARK: Control

    func start(bar: String? = nil) async {
        var body = ["action": "start"]
        if let bar, !bar.isEmpty { body["bar"] = bar }
        await control(body, expectRunning: true)
    }

    func stop() async {
        await control(["action": "stop"], expectRunning: false)
    }

    private struct ErrorBody: Decodable { var error: String? }

    private func control(_ body: [String: String], expectRunning: Bool) async {
        expect = expectRunning
        do {
            let (data, status) = try await Self.post("control", body: try JSONEncoder().encode(body))
            if status != 200 {
                expect = nil
                error = (try? JSONDecoder().decode(ErrorBody.self, from: data))?.error ?? "Backend answered \(status)"
            } else {
                error = nil
            }
        } catch {
            expect = nil
            self.error = "Backend unreachable: \(error.localizedDescription)"
        }
    }

    // MARK: Library, settings, devices

    func library() async -> [Piece] {
        (try? await Self.get("library", as: [Piece].self)) ?? []
    }

    func loadSettings() async {
        if let settings = try? await Self.get("settings", as: Settings.self) { self.settings = settings }
    }

    func audioDevices() async -> AudioDevices {
        (try? await Self.get("audio/devices", as: AudioDevices.self))
            ?? AudioDevices(devices: [], error: "Backend unreachable.")
    }

    func shortcutLayouts() async -> [ShortcutLayout] {
        (try? await Self.get("shortcuts/layouts", as: [ShortcutLayout].self)) ?? []
    }

    /// Change some settings; the backend saves them and every window hears about it.
    func save(_ changes: [String: Any]) async {
        guard let body = try? JSONSerialization.data(withJSONObject: changes) else { return }
        do {
            let (data, status) = try await Self.post("settings", body: body)
            if status == 200 {
                settings = try JSONDecoder().decode(Settings.self, from: data)
                error = nil
            } else {
                error = (try? JSONDecoder().decode(ErrorBody.self, from: data))?.error
            }
        } catch {
            self.error = "Backend unreachable: \(error.localizedDescription)"
        }
    }

    private static func get<T: Decodable>(_ path: String, as type: T.Type) async throws -> T {
        let (data, _) = try await URLSession.shared.data(from: url.appending(path: path))
        return try JSONDecoder().decode(T.self, from: data)
    }

    private static func post(_ path: String, body: Data) async throws -> (Data, Int) {
        var request = URLRequest(url: url.appending(path: path))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = body
        let (data, response) = try await URLSession.shared.data(for: request)
        return (data, (response as? HTTPURLResponse)?.statusCode ?? 0)
    }
}

/// Starts `uv run recordtime serve` unless a backend already listens (e.g. one you started).
@MainActor
final class BackendProcess {
    private var process: Process?

    func startIfNeeded() async {
        var request = URLRequest(url: Backend.url.appending(path: "health"))
        request.timeoutInterval = 0.5
        if (try? await URLSession.shared.data(for: request)) != nil { return }

        let process = Process()
        process.executableURL = Self.uv
        process.arguments = [
            "run", "--extra", "audio", "recordtime", "serve", "--port", "8765",
            // The backend quits by itself when this app is gone, however it ended.
            "--watch-pid", String(ProcessInfo.processInfo.processIdentifier),
        ]
        process.currentDirectoryURL = Self.repoRoot
        do {
            try process.run()
            self.process = process
        } catch {
            NSLog("RecordTime: could not start the backend: \(error)")
        }
    }

    func stop() {
        process?.terminate()
    }

    /// The repository: RECORDTIME_REPO, else where this source file was built from.
    private static var repoRoot: URL {
        if let repo = ProcessInfo.processInfo.environment["RECORDTIME_REPO"] {
            return URL(filePath: repo)
        }
        return URL(filePath: #filePath)  // app/Sources/RecordTime/Backend.swift
            .deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent()
    }

    /// `uv`, found even though apps started from the Finder don't get the shell's PATH.
    private static var uv: URL {
        if let uv = ProcessInfo.processInfo.environment["RECORDTIME_UV"] { return URL(filePath: uv) }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let candidates = [
            home.appending(path: ".local/bin/uv"), home.appending(path: ".cargo/bin/uv"),
            URL(filePath: "/opt/homebrew/bin/uv"), URL(filePath: "/usr/local/bin/uv"),
        ]
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0.path) }
            ?? URL(filePath: "/usr/bin/env")
    }
}
