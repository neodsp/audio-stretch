# Differential-test fixtures

All files are planar little-endian PCM, channel 0 first:

- `input/*.f32`, `input/*.f64` — inputs shared by the C++ and Rust drivers.
- `f32/*.f32` — expected output from the original C++ library (`Sample=float`).
- `f64/*.f64` — expected output from the original C++ library (`Sample=double`).

The file stem is the scenario name; channel count and frame counts are in
`tests/reference_comparison.rs` and `scripts/regenerate_fixtures.sh`.

Regenerate inputs and expected outputs from the repository root:

```sh
./scripts/regenerate_fixtures.sh
```

The input generator uses deterministic arithmetic and is only needed when
changing fixtures. `cargo test` does not run the generator or require a C++
compiler.