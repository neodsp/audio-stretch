#!/usr/bin/env bash
# Build and run the C++ reference and Rust benchmarks with matching workloads.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
mkdir -p target

CXX="${CXX:-g++}"
echo "Building C++ reference benchmark (${CXX} -O3)..."
"$CXX" -O3 -DNDEBUG -std=c++11 -I reference reference/bench.cpp -o target/bench-cpp

echo "Running C++ benchmark..."
target/bench-cpp > target/bench-cpp.csv
echo "Building and running Rust benchmark (cargo --release)..."
cargo bench --bench stretch > target/bench-rust.csv

python3 - <<'PY'
import csv

def load(path):
    with open(path) as f:
        return {row["scenario"]: row for row in csv.DictReader(f)}

cpp = load("target/bench-cpp.csv")
rust = load("target/bench-rust.csv")
print()
print(f"{'scenario':22s} {'C++ ms':>10s} {'Rust ms':>10s} {'C++/Rust':>10s} {'Rust RT':>10s}")
print("-" * 66)
for name, cpp_row in cpp.items():
    rust_row = rust[name]
    cpp_ms = float(cpp_row["median_ms"])
    rust_ms = float(rust_row["median_ms"])
    print(f"{name:22s} {cpp_ms:10.3f} {rust_ms:10.3f} {cpp_ms/rust_ms:9.2f}x {float(rust_row['realtime_x']):9.1f}x")
print()
print("C++/Rust > 1 means the Rust port is faster. RT = seconds of audio per second.")
print("Raw CSV: target/bench-cpp.csv and target/bench-rust.csv")
PY