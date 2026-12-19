// swift-tools-version: 6.0
// RecordTime for the Mac, in SwiftUI. It talks to the Python backend (127.0.0.1:8765);
// the messages are in Sources/RecordTime/Protocol.swift, mirroring recordtime.app.protocol.
import PackageDescription

let package = Package(
    name: "RecordTime",
    platforms: [.macOS("26.0")],
    targets: [
        .executableTarget(name: "RecordTime", path: "Sources/RecordTime")
    ]
)
