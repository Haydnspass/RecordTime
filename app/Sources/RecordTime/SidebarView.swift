import SwiftUI

/// Bookmarks of the piece, as a source list. The row of the bar you are in is selected;
/// selecting another row jumps there.
struct SidebarView: View {
    @Environment(Backend.self) private var backend
    @Environment(Playing.self) private var playing

    var body: some View {
        let selection = Binding<String?>(
            get: { backend.position.flatMap { pos in playing.bookmarks.first { $0.bar == pos.bar }?.bar } },
            set: { bar in
                if let index = playing.bookmarks.firstIndex(where: { $0.bar == bar }) { playing.jump(index) }
            }
        )
        List(selection: selection) {
            // No heading while the list is empty: the notice below says it.
            Section(playing.bookmarks.isEmpty ? "" : "Bookmarks") {
                ForEach(Array(playing.bookmarks.enumerated()), id: \.element.id) { index, mark in
                    row(index, mark)
                        .tag(mark.bar)
                        .contextMenu {
                            Button("Go to Bookmark") { playing.jump(index) }
                            Button("Remove Bookmark", role: .destructive) { playing.remove(mark.bar) }
                        }
                }
            }
        }
        .listStyle(.sidebar)
        .overlay {
            if playing.bookmarks.isEmpty { empty }
        }
        // As "New Folder" in Notes: the add button sits at the foot of the sidebar.
        .safeAreaInset(edge: .bottom, spacing: 0) {
            HStack {
                Button {
                    playing.bookmark()
                } label: {
                    Label(
                        backend.position.map { "Bookmark Bar \($0.bar)" } ?? "New Bookmark", systemImage: "plus.circle")
                }
                .buttonStyle(.borderless)
                .disabled(backend.position == nil)
                .help(backend.position == nil ? "Start first, then bookmark" : "Bookmark the bar you are in")
                Spacer()
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 12)
        }
        .onDeleteCommand {
            if let bar = selection.wrappedValue { playing.remove(bar) }
        }
    }

    private func row(_ index: Int, _ mark: Bookmark) -> some View {
        HStack(spacing: 8) {
            Text("\(index + 1)")
                .font(.system(size: 11, weight: .bold).monospacedDigit())
                .foregroundStyle(index < 9 ? .white : .secondary)
                .frame(width: 18, height: 18)
                .background(
                    index < 9 ? Color.navy : Color.secondary.opacity(0.2), in: RoundedRectangle(cornerRadius: 5))
            Text("Bar \(mark.bar)").monospacedDigit()
            Spacer()
            if let rehearsal = mark.rehearsal {
                HStack(spacing: 2) {
                    RehearsalBox(rehearsal, size: 11, line: 1.25)
                    if mark.after > 0 { Text("+\(mark.after)") }
                }
                .font(.system(size: 11, weight: .semibold).monospacedDigit())
                .foregroundStyle(.secondary)
            }
        }
    }

    private var empty: some View {
        let mark = playing.keys(of: .bookmark).first.map(Keys.name) ?? "⌘D"
        let back = playing.keys(of: .previousBookmark).first.map(Keys.name)
        return ContentUnavailableView {
            Label("No Bookmarks", systemImage: "bookmark")
        } description: {
            Text(
                "Press \(mark) while you play to mark the bar you are in."
                    + (back.map { " \($0) takes you back to it." } ?? ""))
        }
    }
}

/// A rehearsal mark as printed: a number in a box.
struct RehearsalBox: View {
    var text: String
    var size: CGFloat
    var line: CGFloat

    init(_ text: String, size: CGFloat, line: CGFloat = 2) {
        self.text = text
        self.size = size
        self.line = line
    }

    var body: some View {
        Text(text)
            .padding(.horizontal, size * 0.18)
            .overlay(RoundedRectangle(cornerRadius: max(3, size * 0.12)).strokeBorder(lineWidth: line))
    }
}
