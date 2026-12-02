//! Real-time safety checks.
//!
//! Run these with the sanitizer enabled:
//!
//! ```sh
//! ./scripts/rtsan.sh
//! ```
//!
//! The `rtsan` feature annotates the audio-thread entry points with
//! `#[nonblocking]`. With `RTSAN_ENABLE=1`, any allocation, lock, or other
//! intercepted blocking call made while inside those methods aborts the test.

#![cfg(feature = "rtsan")]

use audio_stretch::AudioStretch;

const FRAMES: usize = 12_000;
const RATE: f32 = 48_000.0;

fn input() -> Vec<Vec<f32>> {
    (0..2)
        .map(|channel| {
            (0..FRAMES)
                .map(|i| {
                    let t = i as f32 / RATE;
                    (t * 220.0 * (channel + 1) as f32 * std::f32::consts::TAU).sin() * 0.25
                })
                .collect()
        })
        .collect()
}

fn configured() -> AudioStretch<f32> {
    let mut stretch = AudioStretch::with_seed(1234);
    stretch.preset_default(2, RATE, false);
    stretch.set_transpose_semitones(3.0, 0.0);
    stretch
}

#[test]
fn process_is_realtime_safe() {
    rtsan_standalone::ensure_initialized();
    let input = input();
    let mut output = vec![vec![0.0; FRAMES]; 2];
    configured().process(&input, FRAMES, &mut output, FRAMES);
}

#[test]
fn seek_is_realtime_safe() {
    rtsan_standalone::ensure_initialized();
    let input = input();
    let mut output = vec![vec![0.0; FRAMES]; 2];
    let mut stretch = configured();
    let mut warmup_output = vec![vec![0.0; FRAMES]; 2];
    stretch.process(&input, FRAMES, &mut warmup_output, FRAMES);
    stretch.reset();
    let seek_length = stretch.seek_length();
    stretch.seek(&input, seek_length, 0.8);
    let offset: Vec<Vec<f32>> = input
        .iter()
        .map(|channel| channel[seek_length..].to_vec())
        .collect();
    stretch.process(&offset, FRAMES - seek_length, &mut output, FRAMES);
}

#[test]
fn output_seek_is_realtime_safe() {
    rtsan_standalone::ensure_initialized();
    let input = input();
    let mut output = vec![vec![0.0; FRAMES]; 2];
    let mut stretch = configured();
    let mut warmup_output = vec![vec![0.0; FRAMES]; 2];
    stretch.process(&input, FRAMES, &mut warmup_output, FRAMES);
    let seek_length = stretch.output_seek_length(1.0);
    stretch.output_seek(&input, seek_length);
    let offset: Vec<Vec<f32>> = input
        .iter()
        .map(|channel| channel[seek_length..].to_vec())
        .collect();
    stretch.process(&offset, FRAMES - seek_length, &mut output, FRAMES);
}

#[test]
fn flush_is_realtime_safe() {
    rtsan_standalone::ensure_initialized();
    let input = input();
    let mut output = vec![vec![0.0; FRAMES]; 2];
    let mut stretch = configured();
    stretch.process(&input, FRAMES, &mut output, FRAMES);
    let mut tail = vec![vec![0.0; 2_000]; 2];
    stretch.flush_with_rate(&mut tail, 2_000, 1.0);
}

#[test]
fn exact_is_realtime_safe() {
    rtsan_standalone::ensure_initialized();
    let input = input();
    let mut output = vec![vec![0.0; 10_801]; 2];
    assert!(configured().exact(&input, FRAMES, &mut output, 10_801));
}

#[test]
fn split_formant_and_random_paths_are_realtime_safe() {
    rtsan_standalone::ensure_initialized();
    let input = input();
    let mut output = vec![vec![0.0; FRAMES]; 2];

    let mut split = AudioStretch::with_seed(7);
    split.preset_default(2, RATE, true);
    split.set_transpose_semitones(7.0, 8_000.0 / RATE);
    split.set_formant_semitones(5.0, true);
    split.set_formant_base(200.0 / RATE);
    split.process(&input, FRAMES, &mut output, FRAMES);

    let mut extreme = AudioStretch::with_seed(7);
    extreme.preset_default(2, RATE, false);
    let short_input = vec![vec![0.25; FRAMES / 2]; 2];
    extreme.process(&short_input, FRAMES / 2, &mut output, FRAMES);
}

#[test]
fn interleaved_process_is_realtime_safe() {
    rtsan_standalone::ensure_initialized();
    let input = vec![0.0f32; FRAMES * 2];
    let mut output = vec![0.0f32; FRAMES * 2];
    configured().process_interleaved(&input, FRAMES, &mut output, FRAMES);
}
