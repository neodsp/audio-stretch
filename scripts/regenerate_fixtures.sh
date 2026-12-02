#!/usr/bin/env bash
# Rebuild the C++ reference driver and regenerate every expected-output fixture.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

CXX="${CXX:-g++}"
mkdir -p target tests/fixtures/f32 tests/fixtures/f64 tests/fixtures/input

if command -v python3 >/dev/null; then
    python3 scripts/generate_inputs.py
fi

echo "Building C++ reference comparison driver..."
"$CXX" -O2 -std=c++11 -I reference reference/compare.cpp -o target/reference-compare

run_f32() {
    local scenario="$1" input_frames="$2" output_frames="$3" input="$4"
    target/reference-compare "$scenario" 2 "$input_frames" "$output_frames" \
        "tests/fixtures/input/$input" "tests/fixtures/f32/$scenario.f32" f32
}

run_f32 identity         12000 12000 in12k.f32
run_f32 pitch            12000 12000 in12k.f32
run_f32 pitch_down       12000 12000 in12k.f32
run_f32 formant          12000 12000 in12k.f32
run_f32 formant_auto     12000 12000 in12k.f32
run_f32 custom           12000 12000 in12k.f32
run_f32 split            12000 12000 in12k.f32
run_f32 cheap            12000 12000 in12k.f32
run_f32 process_stretch  10000 15000 in10k.f32
run_f32 seek             12000 12000 in12k.f32
run_f32 exact            12000 10801 in12k.f32
run_f32 high_stretch      5750 12000 in5750.f32
run_f32 silence          12000 12000 silence12k.f32
run_f32 flush            10000 12000 in10k.f32
run_f32 output_seek_flush 12000  3880 in12k.f32
run_f32 streaming         12000 12000 in12k.f32
run_f32 custom_config    12000 12000 in12k.f32

run_f64() {
    local scenario="$1" input_frames="$2" output_frames="$3" input="$4"
    target/reference-compare "$scenario" 2 "$input_frames" "$output_frames" \
        "tests/fixtures/input/$input" "tests/fixtures/f64/$scenario.f64" f64
}

run_f64 pitch         12000 12000 in12k.f64
run_f64 high_stretch   5750 12000 in5750.f64
run_f64 exact         12000 10801 in12k.f64

echo "Fixtures regenerated."