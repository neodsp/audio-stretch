//! Native Rust benchmark. `scripts/benchmark.sh` runs this and the matching
//! C++ benchmark (`reference/bench.cpp`) and prints a side-by-side report.

use std::hint::black_box;
use std::time::Instant;

use audio_stretch::AudioStretch;

const SAMPLE_RATE: usize = 48_000;
const CHANNELS: usize = 2;
const WARMUPS: usize = 1;
const ITERATIONS: usize = 5;

struct Scenario {
    name: &'static str,
    input_frames: usize,
    output_frames: usize,
    exact: bool,
}

const SCENARIOS: &[Scenario] = &[
    Scenario {
        name: "identity",
        input_frames: SAMPLE_RATE * 10,
        output_frames: SAMPLE_RATE * 10,
        exact: false,
    },
    Scenario {
        name: "pitch_shift",
        input_frames: SAMPLE_RATE * 10,
        output_frames: SAMPLE_RATE * 10,
        exact: false,
    },
    Scenario {
        name: "formants",
        input_frames: SAMPLE_RATE * 10,
        output_frames: SAMPLE_RATE * 10,
        exact: false,
    },
    Scenario {
        name: "time_stretch_1.25x",
        input_frames: SAMPLE_RATE * 8,
        output_frames: SAMPLE_RATE * 10,
        exact: false,
    },
    Scenario {
        name: "split_computation",
        input_frames: SAMPLE_RATE * 10,
        output_frames: SAMPLE_RATE * 10,
        exact: false,
    },
    Scenario {
        name: "cheap_preset",
        input_frames: SAMPLE_RATE * 10,
        output_frames: SAMPLE_RATE * 10,
        exact: false,
    },
    Scenario {
        name: "exact_time_stretch",
        input_frames: SAMPLE_RATE * 8,
        output_frames: SAMPLE_RATE * 10,
        exact: true,
    },
];

fn make_input(channels: usize, frames: usize) -> Vec<Vec<f32>> {
    (0..channels)
        .map(|c| {
            let mut state = 0x1234_5678u32 ^ (c as u32).wrapping_mul(0x9E37_79B9);
            (0..frames)
                .map(|i| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let noise = ((state >> 8) as f32) * (1.0 / 8_388_608.0) - 1.0;
                    let phase = (i as u32).wrapping_add(c as u32 * 1000) % 480;
                    let tone = if phase < 240 { 1.0 } else { -1.0 };
                    noise * 0.5 + tone * 0.25
                })
                .collect()
        })
        .collect()
}

fn configure(stretch: &mut AudioStretch<f32>, scenario: &str) {
    match scenario {
        "identity" => stretch.preset_default(CHANNELS, 48_000.0, false),
        "pitch_shift" => {
            stretch.preset_default(CHANNELS, 48_000.0, false);
            stretch.set_transpose_semitones(7.0, 8_000.0 / 48_000.0);
        }
        "formants" => {
            stretch.preset_default(CHANNELS, 48_000.0, false);
            stretch.set_transpose_semitones(3.0, 0.0);
            stretch.set_formant_semitones(5.0, true);
            stretch.set_formant_base(200.0 / 48_000.0);
        }
        "time_stretch_1.25x" | "exact_time_stretch" => {
            stretch.preset_default(CHANNELS, 48_000.0, false)
        }
        "split_computation" => {
            stretch.preset_default(CHANNELS, 48_000.0, true);
            stretch.set_transpose_semitones(2.0, 0.0);
        }
        "cheap_preset" => {
            stretch.preset_cheaper(CHANNELS, 48_000.0, false);
            stretch.set_transpose_factor(1.25, 0.1);
        }
        _ => unreachable!(),
    }
}

fn checksum(output: &[Vec<f32>]) -> f64 {
    let mut sum = 0.0f64;
    for (c, channel) in output.iter().enumerate() {
        for (i, &sample) in channel.iter().enumerate() {
            sum += (sample as f64) * (1.0 + ((i % 997) + c * 31) as f64);
        }
    }
    sum
}

fn main() {
    println!("scenario,implementation,median_ms,realtime_x,checksum");
    for scenario in SCENARIOS {
        let input = make_input(CHANNELS, scenario.input_frames);
        let mut output = vec![vec![0.0; scenario.output_frames]; CHANNELS];
        // Fresh stretcher state per run keeps the timed call identical between
        // iterations. Construction and configuration are deliberately outside
        // the timed region; only the audio-processing call is measured.
        for _ in 0..WARMUPS {
            let mut stretch = AudioStretch::<f32>::with_seed(1234);
            configure(&mut stretch, scenario.name);
            if scenario.exact {
                stretch.exact(
                    &input,
                    scenario.input_frames,
                    &mut output,
                    scenario.output_frames,
                );
            } else {
                stretch.process(
                    &input,
                    scenario.input_frames,
                    &mut output,
                    scenario.output_frames,
                );
            }
        }

        let mut timings = Vec::with_capacity(ITERATIONS);
        for _ in 0..ITERATIONS {
            let mut stretch = AudioStretch::<f32>::with_seed(1234);
            configure(&mut stretch, scenario.name);
            let start = Instant::now();
            if scenario.exact {
                stretch.exact(
                    &input,
                    scenario.input_frames,
                    &mut output,
                    scenario.output_frames,
                );
            } else {
                stretch.process(
                    &input,
                    scenario.input_frames,
                    &mut output,
                    scenario.output_frames,
                );
            }
            timings.push(start.elapsed().as_secs_f64() * 1000.0);
            black_box(&output);
        }
        timings.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = timings[timings.len() / 2];
        let audio_seconds = scenario.output_frames as f64 / SAMPLE_RATE as f64;
        println!(
            "{},rust,{:.3},{:.2},{:.9e}",
            scenario.name,
            median,
            audio_seconds / (median / 1000.0),
            checksum(&output)
        );
    }
}
