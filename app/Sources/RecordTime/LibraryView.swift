import SwiftUI

/// The pieces, as in Mail or Notes: a list of rich rows, and the selected piece beside it.
struct LibraryView: View {
    @Environment(Backend.self) private var backend
    @Environment(Playing.self) private var playing
    @State private var pieces: [Piece] = []
    @State private var selection: Piece.ID?

    private var selected: Piece? { pieces.first { $0.id == selection } }

    var body: some View {
        HStack(spacing: 0) {
            List(pieces, selection: $selection) { piece in
                PieceRow(piece: piece)
            }
            .listStyle(.inset)
            .alternatingRowBackgrounds(.disabled)
            .scrollContentBackground(.hidden)
            .contextMenu(forSelectionType: Piece.ID.self) { _ in
                Button("Play") { playing.view = .play }
            } primaryAction: { _ in
                playing.view = .play
            }
            .frame(minWidth: 280, idealWidth: 330, maxWidth: 380)

            Divider().ignoresSafeArea()

            Group {
                if let piece = selected {
                    PieceDetail(piece: piece) { playing.view = .play }
                } else {
                    ContentUnavailableView("No Piece Selected", systemImage: "music.note.list")
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .background(.background)
        }
        .task {
            pieces = await backend.library()
            selection = selection ?? pieces.first?.id
        }
    }
}

/// A row as in Mail: title and a quiet line under it, the status on a third line.
private struct PieceRow: View {
    var piece: Piece

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(alignment: .firstTextBaseline) {
                Text(piece.title).font(.headline).lineLimit(1)
                Spacer(minLength: 8)
                Text("\(piece.bars) bars").font(.caption).foregroundStyle(.secondary).monospacedDigit()
            }
            Text("\(piece.composer) · \(piece.kind == "concerto" ? "Concerto" : "Piano solo")")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .lineLimit(1)
            HStack(spacing: 6) {
                ScoreBadge(hasScore: piece.hasScore)
                AccompanimentBadge(status: piece.accompaniment)
            }
            .padding(.top, 3)
        }
        .padding(.vertical, 8)
        .padding(.horizontal, 4)
    }
}

/// The selected piece, large, with what you can do with it.
private struct PieceDetail: View {
    var piece: Piece
    var play: () -> Void

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 21) {
                VStack(alignment: .leading, spacing: 5) {
                    Text(piece.composer).font(.title3).foregroundStyle(.secondary)
                    Text(piece.title).font(.system(size: 34, weight: .bold)).fixedSize(
                        horizontal: false, vertical: true)
                }

                Button(action: play) {
                    Label("Play", systemImage: "play.fill").frame(minWidth: 89)
                }
                .buttonStyle(.glassProminent)
                .controlSize(.extraLarge)

                Grid(alignment: .leading, horizontalSpacing: 21, verticalSpacing: 13) {
                    fact("Bars", Text("\(piece.bars)").monospacedDigit())
                    fact("Score", ScoreBadge(hasScore: piece.hasScore))
                    fact(
                        "Accompaniment",
                        VStack(alignment: .leading, spacing: 5) {
                            AccompanimentBadge(status: piece.accompaniment)
                            Text(piece.detail).foregroundStyle(.secondary)
                        })
                }
                .padding(.top, 13)

                Divider()

                Text("Recordings you add stay on this Mac. RecordTime keeps only the bar map it computes.")
                    .font(.callout)
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: 560, alignment: .leading)
            .padding(.horizontal, 55)
            .padding(.vertical, 34)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func fact(_ label: String, _ value: some View) -> some View {
        GridRow(alignment: .firstTextBaseline) {
            Text(label).foregroundStyle(.secondary).gridColumnAlignment(.trailing)
            value
        }
    }
}

struct ScoreBadge: View {
    var hasScore: Bool

    var body: some View {
        Badge(text: hasScore ? "Score" : "No score", color: hasScore ? .secondary : .red)
    }
}

struct AccompanimentBadge: View {
    var status: String

    var body: some View {
        let (text, color): (String, Color) =
            switch status {
            case "ready": ("Ready", .green)
            case "not_needed": ("Solo", .secondary)
            case "missing": ("Missing", .red)
            case "aligning": ("Aligning…", .orange)
            case "review": ("Review", .orange)
            default: (status, .secondary)
            }
        Badge(text: text, color: color)
    }
}

/// A small tinted capsule, as for tags in Mail.
struct Badge: View {
    var text: String
    var color: Color

    var body: some View {
        Text(text)
            .font(.caption.weight(.medium))
            .foregroundStyle(color)
            .padding(.horizontal, 7)
            .padding(.vertical, 2)
            .background(color.opacity(0.12), in: .capsule)
    }
}
