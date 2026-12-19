import SwiftUI

/// Playing from paper: large, glanceable from the piano bench. The printed score is on
/// the music stand; this shows where the follower thinks you are and what comes next.
struct PlayingView: View {
    @Environment(Backend.self) private var backend
    @Environment(Playing.self) private var playing

    /// The start-bar field has focus only while you type in it: keys and pedals need it free.
    @FocusState private var editingStartBar: Bool

    private var pos: Position? { backend.position }

    var body: some View {
        VStack(spacing: 55) {
            GoldenSplit(alignment: .bottom) {
                barBlock
                facts
            }
            GoldenSplit(alignment: .fill) {
                nextCard
                orchestraCard
            }
        }
        .frame(maxWidth: 880)
        .padding(.horizontal, 55)
        // Optical centre: a little above the middle.
        .padding(.bottom, 55)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .safeAreaInset(edge: .bottom) { controls }
        .overlay(alignment: .top) { flash }
        .animation(.snappy, value: pos?.bar)
    }

    // MARK: Bar and facts

    private var barBlock: some View {
        VStack(spacing: 0) {
            Caption("Bar")
            Text(pos?.bar ?? "–")
                .font(.system(size: 178, weight: pos == nil ? .ultraLight : .bold))
                .monospacedDigit()
                .tracking(-6)
                .foregroundStyle(pos == nil ? .tertiary : .primary)
                .contentTransition(.numericText())
                .padding(.top, -13)
                .padding(.bottom, 5)
            HStack(spacing: 13) {
                ForEach(0..<(pos?.beatsPerBar ?? 3), id: \.self) { i in
                    Circle()
                        .fill(pos.map { i < $0.beat } == true ? Color.navy : Color.secondary.opacity(0.25))
                        .frame(width: 10, height: 10)
                }
            }
            .animation(.easeOut(duration: 0.12), value: pos?.beat)
        }
        .frame(maxWidth: .infinity)
    }

    private var facts: some View {
        VStack(alignment: .leading, spacing: 34) {
            VStack(alignment: .leading, spacing: 8) {
                Caption("Rehearsal")
                HStack(alignment: .firstTextBaseline, spacing: 13) {
                    if let rehearsal = pos?.rehearsal {
                        RehearsalBox(rehearsal, size: 42).font(.system(size: 42, weight: .semibold).monospacedDigit())
                        if let after = pos?.barsAfterRehearsal, after > 0 {
                            Text("+ \(after) \(after == 1 ? "bar" : "bars")").foregroundStyle(.secondary)
                        }
                    } else {
                        Text("–").font(.system(size: 42, weight: .light)).foregroundStyle(.tertiary)
                    }
                }
            }
            VStack(alignment: .leading, spacing: 8) {
                Caption("Tempo")
                // As printed in scores: ♩ = 59
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text("♩ =").font(.system(size: 30)).foregroundStyle(.secondary)
                    Text(pos.map { "\(Int($0.qpm.rounded()))" } ?? "–")
                        .font(.system(size: 42, weight: .semibold).monospacedDigit())
                        .contentTransition(.numericText())
                        .foregroundStyle(pos == nil ? .tertiary : .primary)
                }
                if let section = pos?.section {
                    Text(section).italic().foregroundStyle(.secondary)
                }
            }
        }
        .font(.body)
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.bottom, 5)
    }

    // MARK: Cards

    private var nextCard: some View {
        let event = pos?.nextEvent
        return Card(caption: "Next", warn: event?.kind == "cut") {
            if let event {
                Text(event.text)
                Text("\(event.inBars == 1 ? "Next bar" : "In \(event.inBars) bars") · bar \(event.bar)")
            } else {
                Text("Nothing special")
                Text("Keep playing")
            }
        }
    }

    private var orchestraCard: some View {
        let states = [
            "stopped": "Stopped", "listening": "Listening…", "following": "Following you", "lost": "Lost you",
        ]
        return Card(caption: "Orchestra") {
            Text(!backend.running ? "Silent" : pos?.orchestraPlaying == true ? "Playing with you" : "Waiting for you")
            Text(
                pos.map { "\(states[$0.state] ?? $0.state) · \(Int(($0.confidence * 100).rounded())) % sure" }
                    ?? "Press Start or play")
        }
    }

    // MARK: Controls, as a floating glass bar

    private var controls: some View {
        @Bindable var playing = playing
        return HStack(spacing: 21) {
            Button {
                playing.toggle()
            } label: {
                Label(backend.running ? "Stop" : "Start", systemImage: backend.running ? "stop.fill" : "play.fill")
                    .frame(minWidth: 68)
            }
            .buttonStyle(.glassProminent)
            .controlSize(.extraLarge)

            HStack(spacing: 8) {
                Text("from bar").foregroundStyle(.secondary)
                TextField("1", text: $playing.startBar)
                    .textFieldStyle(.roundedBorder)
                    .focused($editingStartBar)
                    .onSubmit { editingStartBar = false }
                    .frame(width: 55)
                    .monospacedDigit()
            }

            Spacer()

            HStack(spacing: 21) {
                hint(.startStop, "Start / stop")
                hint(.previousBookmark, "Back")
                hint(.nextBookmark, "On")
                hint(.bookmark, "Mark")
            }
            .font(.callout)
            .foregroundStyle(.secondary)
        }
        .padding(.horizontal, 21)
        .padding(.vertical, 13)
        .glassEffect(.regular, in: .capsule)
        .padding(.horizontal, 21)
        .padding(.bottom, 21)
    }

    @ViewBuilder private func hint(_ action: Action, _ text: String) -> some View {
        if let key = playing.keys(of: action).first {
            HStack(spacing: 5) {
                KeyCap(key)
                Text(text)
            }
        }
    }

    // MARK: Flash note after a key press

    @ViewBuilder private var flash: some View {
        if let flash = playing.flash {
            Text(flash.text)
                .font(.headline)
                .padding(.horizontal, 21)
                .padding(.vertical, 10)
                .glassEffect(.regular.tint(.navy.opacity(0.35)))
                .padding(.top, 21)
                .id(flash.id)
                .transition(.move(edge: .top).combined(with: .opacity))
                .animation(.spring(duration: 0.3), value: flash.id)
        }
    }
}

/// Small, spaced capitals in grey: the one label style of the view.
struct Caption: View {
    var text: String
    var warn = false

    init(_ text: String, warn: Bool = false) {
        self.text = text
        self.warn = warn
    }

    var body: some View {
        Text(text.uppercased())
            .font(.system(size: 11, weight: .semibold))
            .tracking(0.9)
            .foregroundStyle(warn ? AnyShapeStyle(Color.cut) : AnyShapeStyle(.secondary))
    }
}

/// A card: a caption, a title and a line under it. A cut gets an orange edge, not a fill.
struct Card<Content: View>: View {
    var caption: String
    var warn = false
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Caption(caption, warn: warn)
            // The first line is the title, the rest are small and grey.
            Group(subviews: content) { lines in
                ForEach(Array(lines.enumerated()), id: \.offset) { index, line in
                    if index == 0 {
                        line.font(.system(size: 26, weight: .semibold)).lineLimit(2)
                    } else {
                        line.font(.callout).foregroundStyle(.secondary)
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(21)
        .background(.background, in: RoundedRectangle(cornerRadius: 13))
        .overlay(
            RoundedRectangle(cornerRadius: 13).strokeBorder(
                warn ? Color.cut.opacity(0.45) : Color(nsColor: .separatorColor))
        )
        .overlay(alignment: .leading) {
            if warn {
                UnevenRoundedRectangle(topLeadingRadius: 13, bottomLeadingRadius: 13)
                    .fill(Color.cut)
                    .frame(width: 3)
            }
        }
    }
}

/// Two views side by side, split in the golden ratio (φ : 1), so rows line up.
struct GoldenSplit: Layout {
    enum Alignment { case bottom, fill }
    var alignment: Alignment
    var spacing: CGFloat = 21

    private func widths(_ width: CGFloat) -> (CGFloat, CGFloat) {
        let first = max(0, width - spacing) * 0.618
        return (first, width - spacing - first)
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        // Measured at a sensible width even when SwiftUI asks for the minimum (width 0):
        // text squeezed to nothing would report a huge height and push the window apart.
        let width = max(proposal.width ?? 880, 480)
        let (a, b) = widths(width)
        let height = max(
            subviews[0].sizeThatFits(ProposedViewSize(width: a, height: nil)).height,
            subviews[1].sizeThatFits(ProposedViewSize(width: b, height: nil)).height)
        return CGSize(width: width, height: height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let (a, b) = widths(bounds.width)
        for (subview, (x, width)) in zip(subviews, [(bounds.minX, a), (bounds.minX + a + spacing, b)]) {
            if alignment == .fill {
                subview.place(
                    at: CGPoint(x: x, y: bounds.minY), proposal: ProposedViewSize(width: width, height: bounds.height))
            } else {
                let height = subview.sizeThatFits(ProposedViewSize(width: width, height: nil)).height
                subview.place(
                    at: CGPoint(x: x, y: bounds.maxY - height), proposal: ProposedViewSize(width: width, height: height)
                )
            }
        }
    }
}
