#![allow(clippy::manual_memcpy, clippy::needless_range_loop)]

//! A native Rust pitch/time stretching library.
//!
//! See `LICENSE` and `NOTICE.md` for source attribution and license details.
//!
//! # Example
//!
//! ```no_run
//! use audio_stretch::AudioStretch;
//!
//! let mut stretch = AudioStretch::<f32>::with_seed(1234);
//! stretch.preset_default(2, 48_000.0, false);
//! stretch.set_transpose_semitones(4.0, 0.0);
//!
//! let input = vec![vec![0.0; 48_000]; 2];
//! let mut output = vec![vec![0.0; 48_000]; 2];
//! stretch.process(&input, 48_000, &mut output, 48_000);
//! ```

mod fft;
mod sample;
mod stft;
mod stretch;

pub use sample::Sample;
pub use stretch::{AudioInput, AudioOutput, AudioStretch};

/// Convenience alias for the single-precision stretcher.
pub type Stretch = AudioStretch<f32>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_upstream_version() {
        assert_eq!(AudioStretch::<f32>::VERSION, [1, 3, 2]);
    }

    #[test]
    fn default_preset_has_expected_latency() {
        let mut stretch = AudioStretch::<f32>::with_seed(1);
        stretch.preset_default(2, 48_000.0, false);
        assert_eq!(stretch.block_samples(), 5_760);
        assert_eq!(stretch.interval_samples(), 1_440);
        assert_eq!(stretch.input_latency(), 2_880);
        assert_eq!(stretch.output_latency(), 2_880);
    }
}
