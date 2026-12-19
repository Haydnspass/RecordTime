#!/bin/sh
# Builds RecordTime.app into build/: swift build, then the bundle
# around the binary. Usage: ./bundle.sh [debug|release]
set -eu
cd "$(dirname "$0")"
config="${1:-debug}"
swift build -c "$config"
app=build/RecordTime.app
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$(swift build -c "$config" --show-bin-path)/RecordTime" "$app/Contents/MacOS/"
cp Resources/AppIcon.icns "$app/Contents/Resources/AppIcon.icns"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleIdentifier</key><string>dev.recordtime.native</string>
  <key>CFBundleName</key><string>RecordTime</string>
  <key>CFBundleDisplayName</key><string>RecordTime</string>
  <key>CFBundleExecutable</key><string>RecordTime</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>26.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.music</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
  <key>NSMicrophoneUsageDescription</key><string>RecordTime listens to your piano to follow where you are in the score.</string>
</dict>
</plist>
PLIST
codesign --force --sign - "$app" >/dev/null
echo "$PWD/$app"
