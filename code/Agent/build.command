#!/bin/zsh
set -eu
cd "${0:A:h}"
app="$HOME/Applications/PO3 Agent.app"
contents="$app/Contents"
mkdir -p "$contents/MacOS" "$contents/Resources"
swiftc -swift-version 6 Core.swift Session.swift Views.swift App.swift -o "$contents/MacOS/PO3Agent"
cp Logo.png "$contents/Resources/"
icons=$(mktemp -d)/PO3.iconset
mkdir "$icons"
cp Logo.png "$icons/icon_512x512.png"
iconutil -c icns "$icons" -o "$contents/Resources/PO3.icns"
unlink "$icons/icon_512x512.png"
rmdir "$icons" "${icons:h}"
cat > "$contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>local.po3.agent</string>
<key>CFBundleName</key><string>PO3 Agent</string>
<key>CFBundleExecutable</key><string>PO3Agent</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleIconFile</key><string>PO3</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleShortVersionString</key><string>0.1</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
plutil -lint "$contents/Info.plist"
codesign --force --sign - "$app"
codesign --verify "$app"
echo "$app"
