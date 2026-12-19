// What the playing view and the bookmarks sidebar share: bookmarks of the current piece,
// jumps between them, and the short note shown after a key press.

import Foundation
import Observation

/// A bookmark remembers where it is in the printed score, to find it on paper too.
struct Bookmark: Codable, Hashable, Identifiable, Sendable {
    var bar: String
    var rehearsal: String?
    var after: Int
    var id: String { bar }
}

@MainActor @Observable
final class Playing {
    enum View: Hashable { case play, library }

    let backend: Backend
    var view: View = .play
    /// Where Start begins when nothing else says so.
    var startBar = ""
    /// "Bookmark 2 · bar 33", shown briefly after a key press.
    var flash: (id: Int, text: String)?
    private(set) var bookmarks: [Bookmark] = []
    private var key = "recordtime.bookmarks.none"

    init(backend: Backend) {
        self.backend = backend
    }

    /// Bookmarks belong to a piece: load those of `pieceId`.
    func use(_ pieceId: String?) {
        key = "recordtime.bookmarks.\(pieceId ?? "none")"
        let data = UserDefaults.standard.data(forKey: key) ?? Data("[]".utf8)
        bookmarks = (try? JSONDecoder().decode([Bookmark].self, from: data)) ?? []
    }

    private func save(_ next: [Bookmark]) {
        bookmarks = next.sorted { number($0.bar) < number($1.bar) }
        UserDefaults.standard.set(try? JSONEncoder().encode(bookmarks), forKey: key)
    }

    private func number(_ bar: String) -> Double { Double(bar) ?? 0 }

    func say(_ text: String) {
        let id = (flash?.id ?? 0) + 1
        flash = (id, text)
        Task {
            try? await Task.sleep(for: .seconds(1.8))
            if flash?.id == id { flash = nil }
        }
    }

    func bookmark() {
        guard let pos = backend.position else { return say("Start first, then bookmark") }
        if !bookmarks.contains(where: { $0.bar == pos.bar }) {
            save(bookmarks + [Bookmark(bar: pos.bar, rehearsal: pos.rehearsal, after: pos.barsAfterRehearsal)])
        }
        let index = bookmarks.firstIndex { $0.bar == pos.bar } ?? 0
        say("Bookmark \(index + 1) · bar \(pos.bar)")
    }

    func remove(_ bar: String) {
        save(bookmarks.filter { $0.bar != bar })
    }

    func jump(_ index: Int) {
        guard bookmarks.indices.contains(index) else {
            return say(bookmarks.isEmpty ? "No bookmarks yet" : "No bookmark \(index + 1)")
        }
        let bar = bookmarks[index].bar
        say("Bookmark \(index + 1) · bar \(bar)")
        view = .play
        Task { await backend.start(bar: bar) }
    }

    /// Previous: the last bookmark before the bar you are in; next: the first after it.
    func step(_ direction: Int) {
        let here = backend.position?.bar ?? (startBar.isEmpty ? nil : startBar)
        let numbers = bookmarks.map { number($0.bar) }
        let index: Int?
        if let here = here.map(number) {
            index = direction < 0 ? numbers.lastIndex { $0 < here } : numbers.firstIndex { $0 > here }
        } else {
            index = direction < 0 ? (numbers.isEmpty ? nil : numbers.count - 1) : (numbers.isEmpty ? nil : 0)
        }
        guard let index else { return say(direction < 0 ? "No earlier bookmark" : "No later bookmark") }
        jump(index)
    }

    func toggle() {
        Task {
            if backend.running { await backend.stop() } else { await backend.start(bar: startBar) }
        }
    }

    func run(_ action: Action) {
        switch action {
        case .startStop: toggle()
        case .bookmark: bookmark()
        case .previousBookmark: step(-1)
        case .nextBookmark: step(1)
        default: jump((action.gotoIndex ?? 1) - 1)
        }
    }

    // MARK: Keys

    func keys(of action: Action) -> [String] {
        backend.settings?.shortcuts[action.rawValue] ?? []
    }

    func action(for key: String) -> Action? {
        guard let shortcuts = backend.settings?.shortcuts else { return nil }
        return Action.allCases.first { shortcuts[$0.rawValue]?.contains(key) == true }
    }
}
