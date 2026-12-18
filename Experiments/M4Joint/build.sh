#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
work="../../.build/M4Joint"
source_dir="../../Sources/QwenEngine"
mkdir -p "$work/cache"
python3 -B assemble.py "$work"
xcrun clang -O2 -fobjc-arc -c Bytes.m -o "$work/Bytes.o"
xcrun clang++ -std=c++20 -Wall -Wextra -O3 -mcpu=native -ffp-contract=fast -c CPU/Host.cpp -o "$work/Host.o"
xcrun swiftc -package-name Airin -O -whole-module-optimization -module-cache-path "$work/cache" \
  -import-objc-header Joint.h \
  "$source_dir"/{Attention,Checkpoint,ContextMemoryGuard,Experts,MetalStageProfiler,ModelManifest,NGram,RaceSampler,Recurrent,Tokenizer,VocabularyPacking}.swift \
  "$work"/{MetalGraph,Decoder,NativeDraft,Support}.swift SharedProjection.swift main.swift \
  "$work"/{Bytes,Host}.o -lIOReport -framework IOKit -lc++ -o "$work/airin-joint"
echo "Built .build/M4Joint/airin-joint"
