// Mirrors src/recordtime/app/protocol.py; tests/test_app.py checks that they match.

import Foundation

let protocolVersion = 1

struct NextEvent: Codable, Equatable, Sendable {
    var kind: String
    var bar: String
    var inBars: Int
    var text: String

    enum CodingKeys: String, CodingKey {
        case kind, bar, text
        case inBars = "in_bars"
    }
}

struct Position: Codable, Equatable, Sendable {
    var type: String
    var t: Double
    var state: String
    var bar: String
    var beat: Int
    var beatsPerBar: Int
    var rehearsal: String?
    var barsAfterRehearsal: Int
    var section: String?
    var qpm: Double
    var confidence: Double
    var orchestraPlaying: Bool
    var nextEvent: NextEvent?

    enum CodingKeys: String, CodingKey {
        case type, t, state, bar, beat, rehearsal, section, qpm, confidence
        case beatsPerBar = "beats_per_bar"
        case barsAfterRehearsal = "bars_after_rehearsal"
        case orchestraPlaying = "orchestra_playing"
        case nextEvent = "next_event"
    }
}

struct Piece: Codable, Identifiable, Hashable, Sendable {
    var type: String
    var id: String
    var title: String
    var composer: String
    var kind: String
    var bars: Int
    var hasScore: Bool
    var accompaniment: String
    var detail: String

    enum CodingKeys: String, CodingKey {
        case type, id, title, composer, kind, bars, accompaniment, detail
        case hasScore = "has_score"
    }
}

struct Hello: Codable, Sendable {
    var type: String
    var `protocol`: Int
    var backend: String
    var piece: String
}

struct AudioDevice: Codable, Hashable, Sendable {
    var name: String
    var inputs: Int
    var outputs: Int
    var defaultInput: Bool
    var defaultOutput: Bool
    var sampleRate: Double
    var wireless: Bool

    enum CodingKeys: String, CodingKey {
        case name, inputs, outputs, wireless
        case defaultInput = "default_input"
        case defaultOutput = "default_output"
        case sampleRate = "sample_rate"
    }
}

struct AudioDevices: Codable, Sendable {
    var devices: [AudioDevice]
    var error: String?
}

struct Settings: Codable, Equatable, Sendable {
    var inputDevice: String?
    var outputDevice: String?
    var allowWirelessOutput: Bool
    var outputLatencyMs: Int
    var shortcutLayout: String
    /// Keys (as the web's KeyboardEvent.key) per action.
    var shortcuts: [String: [String]]

    enum CodingKeys: String, CodingKey {
        case shortcuts
        case inputDevice = "input_device"
        case outputDevice = "output_device"
        case allowWirelessOutput = "allow_wireless_output"
        case outputLatencyMs = "output_latency_ms"
        case shortcutLayout = "shortcut_layout"
    }
}

/// Sent to every event stream when settings change, so all windows follow.
struct SettingsChanged: Codable, Sendable {
    var type: String
    var settings: Settings
}

struct ShortcutLayout: Codable, Identifiable, Hashable, Sendable {
    var id: String
    var name: String
    var description: String
    var shortcuts: [String: [String]]
}

/// What a key can do in the playing view; mirrors ACTIONS in protocol.py.
enum Action: String, CaseIterable, Sendable {
    case startStop = "start_stop"
    case bookmark
    case previousBookmark = "previous_bookmark"
    case nextBookmark = "next_bookmark"
    case goto1 = "goto_bookmark_1"
    case goto2 = "goto_bookmark_2"
    case goto3 = "goto_bookmark_3"
    case goto4 = "goto_bookmark_4"
    case goto5 = "goto_bookmark_5"
    case goto6 = "goto_bookmark_6"
    case goto7 = "goto_bookmark_7"
    case goto8 = "goto_bookmark_8"
    case goto9 = "goto_bookmark_9"

    static let playing: [Action] = [.startStop, .bookmark, .previousBookmark, .nextBookmark]
    static let gotos: [Action] = [.goto1, .goto2, .goto3, .goto4, .goto5, .goto6, .goto7, .goto8, .goto9]

    /// 1…9 for the go-to actions.
    var gotoIndex: Int? {
        rawValue.hasPrefix("goto_bookmark_") ? Int(rawValue.suffix(1)) : nil
    }

    var label: String {
        switch self {
        case .startStop: "Start / stop"
        case .bookmark: "Bookmark this bar"
        case .previousBookmark: "Previous bookmark"
        case .nextBookmark: "Next bookmark"
        default: "Bookmark \(gotoIndex ?? 0)"
        }
    }
}
