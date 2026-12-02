# Attribution and licenses

This crate is a native Rust port of **Signalsmith Stretch 1.3.2**:

- Upstream: <https://github.com/Signalsmith-Audio/signalsmith-stretch>
- Upstream revision used: `88061fd4eda56a2353c5d65c74aa3f4ccf76f9da`
- Original author/copyright: Geraint Luff / Signalsmith Audio Ltd.
- Original license: MIT (reproduced in [`LICENSE`](LICENSE))

The unmodified upstream C++ header is retained under
[`reference/signalsmith-stretch/`](reference/signalsmith-stretch/) together with
its license. The small C++ programs in `reference/` are test/benchmark drivers
for that original code; they are not part of the Rust library.

The C++ implementation depends on **Signalsmith Linear 0.6.6**, which is also
MIT licensed:

- Upstream: <https://github.com/Signalsmith-Audio/linear>
- Revision used: `7bb1c8f36794d6980080ce817c91f8da8fe56a66` (tag `0.6.6`)
- License: [`reference/signalsmith-linear/LICENSE.txt`](reference/signalsmith-linear/LICENSE.txt)

The Rust implementation uses [RustFFT](https://crates.io/crates/rustfft) for the
inner complex FFTs. RustFFT, `num-complex`, and `num-traits` are separate
projects under their own licenses. Optional real-time safety checks use
[rtsan-standalone-rs](https://github.com/realtime-sanitizer/rtsan-standalone-rs)
(Apache-2.0). No C++ code is linked into the Rust crate.

The Rust port is also released under the MIT license. The original copyright
and permission notice must be retained in copies or substantial portions of
the software, as required by that license.