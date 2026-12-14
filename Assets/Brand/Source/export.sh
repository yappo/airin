#!/bin/sh
# Rebuild the Airin assets on macOS. Optionally specify a separate output directory.
set -eu
src=$(cd "$(dirname "$0")" && pwd)
out=${1:-"$src/.."}
mkdir -p "$out"
out=$(cd "$out" && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/airin-brand.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT

cd "$src"
clang++ -std=c++17 -O3 chime.cpp -framework CoreGraphics -framework CoreFoundation \
    -framework ImageIO -o "$tmp/chime"
swiftc -module-cache-path "$tmp/modules" Logo.swift -o "$tmp/logo"
"$tmp/chime" 1024 8 "$tmp/airin-icon.png" "$tmp/airin-symbol.png"
"$tmp/logo" "$tmp/airin-symbol.png" "$tmp/airin-logo.png"

cd "$tmp"
mkdir Airin.iconset
for size in 16 32 128 256 512; do
    base=Airin.iconset/icon_${size}x${size}
    sips -z "$size" "$size" airin-icon.png --out "$base.png" >/dev/null
    if [ "$size" -eq 512 ]; then
        cp airin-icon.png "$base@2x.png"
    else
        sips -z "$((size * 2))" "$((size * 2))" airin-icon.png --out "$base@2x.png" >/dev/null
    fi
done
iconutil -c icns -o Airin.icns Airin.iconset
cp Airin.icns airin-icon.png airin-symbol.png airin-logo.png "$out/"
