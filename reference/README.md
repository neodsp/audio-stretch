# C++ reference material

These files are **not** part of the Rust library:

- `signalsmith-stretch/` — unmodified upstream Signalsmith Stretch 1.3.2
  header and MIT license.
- `signalsmith-linear/` — Signalsmith Linear 0.6.6 headers needed by the
  stretcher, with their MIT license.
- `compare.cpp` — deterministic scenario driver used to generate the expected
  PCM fixtures in `tests/fixtures`.
- `bench.cpp` — C++ half of the side-by-side benchmark.

Build/run the comparison driver from the repository root:

```sh
g++ -O2 -std=c++11 -I reference reference/compare.cpp -o target/reference-compare
target/reference-compare pitch 2 12000 12000 \
    tests/fixtures/input/in12k.f32 /tmp/pitch.f32 f32
```

Use `./scripts/regenerate_fixtures.sh` to regenerate all fixtures, or
`./scripts/benchmark.sh` to run the C++/Rust benchmark comparison.
