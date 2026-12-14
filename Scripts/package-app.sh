#!/bin/zsh
set -eu
if (( $# )); then
    print -u2 "Usage: zsh Scripts/package-app.sh"
    print -u2 "Airin uses an external model. Select the folder in Model Settings after launch."
    exit 2
fi
cd "$(dirname "$0")/.."
name="Airin.app"
destination="$PWD/.build/$name"
mkdir -p "$PWD/.build"
staging="$(mktemp -d "$PWD/.build/.agent-package.XXXXXXXX")"
# Finder can recreate .DS_Store while a large staging tree is being removed.
trap '/bin/rm -rf "$staging" 2>/dev/null || /bin/rm -rf "$staging"' EXIT
app="$staging/$name"
contents="$app/Contents"
mkdir -p "$contents/MacOS" "$contents/Resources/Licenses"
# A clean resource bundle also drops resources removed since the last release.
swift build --force-resolved-versions -c release --scratch-path "$staging/build" --product Airin
bin="$(swift build -c release --scratch-path "$staging/build" --show-bin-path)"
cp Assets/Brand/Airin.icns "$contents/Resources/Airin.icns"
cp LICENSE "$contents/Resources/LICENSE.txt"
cp "$bin/Airin" "$contents/MacOS/"
# Remove local object paths and debug symbols before signing the final bundle.
if codesign -d "$contents/MacOS/Airin" 2>/dev/null; then
    codesign --remove-signature "$contents/MacOS/Airin"
fi
xcrun strip -S -x "$contents/MacOS/Airin"
for dependency in "$staging/build/checkouts"/*(/); do
    notices="$contents/Resources/Licenses/${dependency:t}"
    mkdir -p "$notices"
    for file in "$dependency"/{LICENSE,LICENSE.md,LICENSE.txt,NOTICE,NOTICE.txt}(N); do
        cp "$file" "$notices/"
    done
    if [[ ! -s "$notices/LICENSE" && ! -s "$notices/LICENSE.md" && ! -s "$notices/LICENSE.txt" ]]; then
        print -u2 "Missing license for ${dependency:t}"
        exit 1
    fi
done
cp Assets/Licenses/libyaml.txt "$contents/Resources/Licenses/Yams/libyaml.txt"
cp "$staging/build/checkouts/swift-nio/Sources/CNIOLLHTTP/LICENSE" "$contents/Resources/Licenses/swift-nio/CNIOLLHTTP-LICENSE"
ditto "$bin/Airin_QwenEngine.bundle" "$contents/Resources/Airin_QwenEngine.bundle"
# SwiftPM derives this resource identifier from the checkout directory.
plutil -replace CFBundleIdentifier -string airin.QwenEngine.resources \
    "$contents/Resources/Airin_QwenEngine.bundle/Contents/Info.plist"
ditto "$bin/swift-json-schema_JSONSchema.bundle" "$contents/Resources/swift-json-schema_JSONSchema.bundle"
ditto "$bin/swift-crypto_Crypto.bundle" "$contents/Resources/swift-crypto_Crypto.bundle"
xcrun --sdk macosx metal -mmacosx-version-min=27.0 -fmetal-math-mode=safe -c Sources/QwenEngine/Shaders/Qwen.metal -o "$staging/Qwen.air"
xcrun --sdk macosx metallib "$staging/Qwen.air" -o "$contents/Resources/Qwen.metallib"
cat > "$contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>local.qwen.CodingAgent</string>
<key>CFBundleDevelopmentRegion</key><string>en</string>
<key>CFBundleName</key><string>Airin</string>
<key>CFBundleIconFile</key><string>Airin.icns</string>
<key>CFBundleExecutable</key><string>Airin</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleShortVersionString</key><string>0.1</string>
<key>LSMinimumSystemVersion</key><string>27.0</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
if LC_ALL=C grep -Fq "$PWD/" "$contents/MacOS/Airin"; then
    print -u2 "The release executable still contains the source directory path."
    exit 1
fi
if [[ -n "$(find "$contents" \( -name '*.safetensors' -o -name 'tiktoken.model' -o -name '.models' -o -name '.qwen-agent' \) -print -quit)" ]]; then
    print -u2 "The app contains model or session data."
    exit 1
fi
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
ditto -c -k --keepParent --norsrc --noextattr "$app" "$staging/Airin.zip"
ditto -x -k "$staging/Airin.zip" "$staging/unpacked"
codesign --verify --deep --strict "$staging/unpacked/$name"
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
mv -f "$staging/Airin.zip" "$PWD/.build/Airin.zip"
print -r -- "$destination" "$PWD/.build/Airin.zip"

