#!/usr/bin/env bash
# Run the test suite with RealtimeSanitizer enabled.
# Requires the `rtsan` feature and a supported target (Linux/macOS/iOS).
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

export RTSAN_ENABLE=1
cargo test --release --features rtsan -- --test-threads=1
