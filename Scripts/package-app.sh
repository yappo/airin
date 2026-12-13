#!/bin/zsh
set -eu
cd "$(dirname "$0")/.."
name="Local Coding Agent.app"
if (( $# == 0 )); then name="Local Coding Agent (Development).app"; fi
destination="$PWD/.build/$name"
mkdir -p "$PWD/.build"
staging="$(mktemp -d "$PWD/.build/.agent-package.XXXXXXXX")"
trap '/bin/rm -rf "$staging"' EXIT
# A clean resource bundle also drops resources removed since the last release.
swift build -c release --scratch-path "$staging/build" --product LocalCodingAgent
bin="$(swift build -c release --scratch-path "$staging/build" --show-bin-path)"
app="$staging/$name"
contents="$app/Contents"
mkdir -p "$contents/MacOS" "$contents/Resources"
swift Scripts/render-app-icon.swift "$staging/Agent.iconset"
iconutil -c icns "$staging/Agent.iconset" -o "$contents/Resources/Agent.icns"
cp "$bin/LocalCodingAgent" "$contents/MacOS/"
cp "$staging/build/checkouts/SwiftSoup/LICENSE" "$contents/Resources/SwiftSoup-LICENSE.txt"
ditto "$bin/NewCodingAgent_QwenEngine.bundle" "$contents/Resources/NewCodingAgent_QwenEngine.bundle"
ditto "$bin/swift-json-schema_JSONSchema.bundle" "$contents/Resources/swift-json-schema_JSONSchema.bundle"
ditto "$bin/swift-crypto_Crypto.bundle" "$contents/Resources/swift-crypto_Crypto.bundle"
xcrun --sdk macosx metal -fmetal-math-mode=safe -c Sources/QwenEngine/Shaders/Qwen.metal -o .build/Qwen.air
xcrun --sdk macosx metallib .build/Qwen.air -o "$contents/Resources/Qwen.metallib"
if (( $# )); then
    model="$1"
    python3 Scripts/check-model.py "$model"
    target="$contents/Resources/Qwen4-35B-A3B-oQ4e-mtp"
    mkdir -p "$target"
    # APFS copy-on-write clones do not allocate a second set of model blocks.
    for file in "$model"/*(.N) "$model"/.gitattributes(.N); do cp -c "$file" "$target/"; done
fi
cat > "$contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>local.qwen.CodingAgent</string>
<key>CFBundleName</key><string>Local Coding Agent</string>
<key>CFBundleIconFile</key><string>Agent.icns</string>
<key>CFBundleExecutable</key><string>LocalCodingAgent</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleShortVersionString</key><string>0.1</string>
<key>LSMinimumSystemVersion</key><string>15.0</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
codesign --force --sign - "$app"
codesign --verify --strict "$app"
# Publish only a verified bundle. APFS can exchange two nonempty directories
# atomically, leaving the previous build in our temporary staging directory.
python3 - "$app" "$destination" <<'PY'
import ctypes
import os
import sys
source, destination = sys.argv[1:]
if not os.path.exists(destination):
    os.rename(source, destination)
else:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renamex_np(os.fsencode(source), os.fsencode(destination), 2) != 0:  # RENAME_SWAP
        raise OSError(ctypes.get_errno(), "Cannot exchange application bundles")
PY
print -r -- "$destination"

