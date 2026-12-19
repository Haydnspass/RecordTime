// Keys as the backend stores them: the web's KeyboardEvent.key names ("ArrowLeft", " ",
// "b"), which also read well in the settings file.

import AppKit
import SwiftUI

enum Keys {
    /// The key an event stands for, or nil for ⌘/⌃/⌥ combinations (those belong to menus).
    static func key(for event: NSEvent) -> String? {
        let modifiers = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
        if !modifiers.isDisjoint(with: [.command, .control, .option]) { return nil }
        switch event.specialKey {
        case .leftArrow: return "ArrowLeft"
        case .rightArrow: return "ArrowRight"
        case .upArrow: return "ArrowUp"
        case .downArrow: return "ArrowDown"
        case .pageUp: return "PageUp"
        case .pageDown: return "PageDown"
        case .carriageReturn, .enter: return "Enter"
        case .delete, .backspace: return "Backspace"
        default: break
        }
        if event.keyCode == 53 { return "Escape" }
        guard let characters = event.charactersIgnoringModifiers, characters.count == 1 else { return nil }
        return characters == " " ? " " : characters.lowercased()
    }

    private static let names = [
        " ": "Space", "ArrowLeft": "←", "ArrowRight": "→", "ArrowUp": "↑", "ArrowDown": "↓",
        "PageUp": "Page Up", "PageDown": "Page Down", "Enter": "Return", "Backspace": "Delete",
        "Escape": "Esc",
    ]

    /// How a key is shown on a key cap.
    static func name(_ key: String) -> String {
        names[key] ?? (key.count == 1 ? key.uppercased() : key)
    }
}

/// A small key cap, as in the system's keyboard settings.
struct KeyCap: View {
    var key: String

    init(_ key: String) { self.key = key }

    var body: some View {
        Text(Keys.name(key))
            .font(.system(size: 11, weight: .semibold))
            .foregroundStyle(.secondary)
            .padding(.horizontal, 5)
            .frame(minWidth: 21, minHeight: 20)
            .background(.background, in: RoundedRectangle(cornerRadius: 5))
            .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(.separator))
    }
}
