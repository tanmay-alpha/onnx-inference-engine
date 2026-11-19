#!/usr/bin/env bash
# Build the Crucible WASM runtime (pure-Rust interpreter in wasm/, NOT the
# native C++ engine) with wasm-pack for the web target. Output goes to
# web/public/wasm, the only copy (served by the web app, imported by
# benchmarks/bench_wasm.mjs).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/web/public/wasm"

echo "Building Crucible WASM module..."
wasm-pack build "$ROOT/wasm" --release --target web --out-dir "$OUT"

echo "WASM build complete: $(wc -c < "$OUT/crucible_wasm_bg.wasm") bytes ($OUT/crucible_wasm_bg.wasm)"
