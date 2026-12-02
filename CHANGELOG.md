# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-12-02

### Added

- Initial native Rust port of the pitch/time stretching algorithm.
- `f32` and `f64` support, planar and interleaved buffer adapters.
- Presets, pitch/formant shifting, custom frequency maps, seeking, flushing,
  split computation, and exact fixed-length processing.
- Differential tests against the reference C++ implementation.
- Optional RealtimeSanitizer integration via the `rtsan` feature and
  `scripts/rtsan.sh`.
- C++/Rust benchmark suite.
- GitHub Actions workflows for tests, quality checks, real-time safety,
  compatibility, and releases.