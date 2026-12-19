# RecordTime for the Mac

A SwiftUI app. It shows where the follower thinks you are in the score (bar, rehearsal mark,
tempo, what comes next), keeps bookmarks you jump between with keys or a page-turner pedal,
and lists the pieces you can play. The listening and following happen in the Python backend
(`recordtime serve`), which the app starts and talks to over 127.0.0.1:8765.

## Run

Needs Xcode with the macOS 26 SDK or newer, and `uv`.

```sh
./bundle.sh           # builds build/RecordTime.app (bundle id dev.recordtime.native)
open build/RecordTime.app
```

The app starts the backend with
`uv run --extra audio recordtime serve --port 8765 --watch-pid <app pid>`, unless one already
listens (e.g. a `uv run recordtime serve` you started yourself, to see its log). The backend
quits by itself when the app is gone, however the app ended. `RECORDTIME_REPO` and
`RECORDTIME_UV` override where the app looks for the repository and for `uv`.

## How it is built

The system provides the look; the app draws only the playing view.

- Window: `NavigationSplitView` with the bookmarks in a Liquid Glass sidebar (View ▸ Hide
  Sidebar, ⌃⌘S), Playing / Library in the toolbar (⌘1 / ⌘2), and a floating glass control bar.
- Library: a list with rich rows and the selected piece beside it, as in Mail or Notes.
- Settings (⌘,): panes in a sidebar with search, as in System Settings. They are saved by the
  backend in `~/Library/Application Support/RecordTime/settings.json`, and every window
  follows changes through the event stream.
- Keys & Pedal: a page-turner pedal is a keyboard to the Mac, so its pedals are keys like any
  other. Pick a layout or record your own keys. Keys are stored with the web's key names
  (`ArrowLeft`, `PageDown`, `b`); ⌘/⌃/⌥ combinations stay with the menus (Playing ▸ Start ⌘↩,
  Bookmark This Bar ⌘D, Previous / Next Bookmark ⌥⌘← / ⌥⌘→).
- Bookmarks are kept per piece in the app's user defaults.

`Sources/RecordTime/Protocol.swift` mirrors `src/recordtime/app/protocol.py`;
`tests/test_app.py` fails when the two disagree.
