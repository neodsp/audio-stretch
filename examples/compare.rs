//! Runs the same deterministic scenario as `reference/compare.cpp`.
//! Used by `scripts/regenerate_fixtures.sh` and for local differential checks.

use audio_stretch::{AudioStretch, Sample};

fn read_raw<T: Sample>(path: &str, samples: usize) -> Vec<T> {
    let bytes = std::fs::read(path).unwrap();
    if std::mem::size_of::<T>() == 4 {
        assert_eq!(bytes.len(), samples * 4);
        bytes
            .chunks_exact(4)
            .map(|c| T::from_f64_lossy(f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64))
            .collect()
    } else {
        assert_eq!(bytes.len(), samples * 8);
        bytes
            .chunks_exact(8)
            .map(|c| {
                T::from_f64_lossy(f64::from_le_bytes([
                    c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7],
                ]))
            })
            .collect()
    }
}

fn write_raw<T: Sample>(path: &str, data: &[Vec<T>]) {
    let mut bytes = Vec::new();
    if std::mem::size_of::<T>() == 4 {
        for value in data.iter().flatten() {
            bytes.extend_from_slice(&value.to_f32().unwrap().to_le_bytes());
        }
    } else {
        for value in data.iter().flatten() {
            bytes.extend_from_slice(&value.to_f64_lossy().to_le_bytes());
        }
    }
    std::fs::write(path, bytes).unwrap();
}

fn run<T: Sample>(
    scenario: &str,
    channels: usize,
    input_samples: usize,
    output_samples: usize,
    input_path: &str,
    output_path: &str,
) -> Result<(), i32> {
    let flat = read_raw::<T>(input_path, channels * input_samples);
    let mut input = vec![vec![T::zero(); input_samples]; channels];
    let mut output = vec![vec![T::zero(); output_samples]; channels];
    for c in 0..channels {
        input[c].copy_from_slice(&flat[c * input_samples..(c + 1) * input_samples]);
    }

    let mut stretch = AudioStretch::<T>::with_seed(1234);
    let rate = T::from_f64_lossy(48_000.0);
    let standard = matches!(
        scenario,
        "identity"
            | "pitch"
            | "pitch_down"
            | "formant"
            | "formant_auto"
            | "custom"
            | "split"
            | "process_stretch"
            | "seek"
            | "exact"
            | "high_stretch"
            | "silence"
            | "flush"
            | "output_seek_flush"
            | "exact_steps"
            | "streaming"
    );

    if scenario == "custom_config" {
        stretch.configure(channels, 1001, 250, false);
        stretch.set_transpose_semitones(T::from_f64_lossy(3.0), T::zero());
        stretch.process(&input, input_samples, &mut output, output_samples);
    } else if standard {
        stretch.preset_default(channels, rate, scenario == "split");
        match scenario {
            "pitch" => stretch
                .set_transpose_semitones(T::from_f64_lossy(4.0), T::from_f64_lossy(8000.0) / rate),
            "pitch_down" => stretch.set_transpose_semitones(T::from_f64_lossy(-7.0), T::zero()),
            "formant" => {
                stretch.set_transpose_semitones(T::from_f64_lossy(3.0), T::zero());
                stretch.set_formant_semitones(T::from_f64_lossy(5.0), true);
                stretch.set_formant_base(T::from_f64_lossy(200.0) / rate);
            }
            "formant_auto" => {
                stretch.set_transpose_semitones(T::from_f64_lossy(-2.0), T::from_f64_lossy(0.1));
                stretch.set_formant_semitones(T::from_f64_lossy(-4.0), true);
                stretch.set_formant_base(T::zero());
            }
            "custom" => stretch.set_freq_map(|f| f * T::from_f64_lossy(1.5)),
            "split" => stretch.set_transpose_semitones(T::from_f64_lossy(2.0), T::zero()),
            _ => {}
        }

        if scenario == "seek" {
            let seek_length = stretch.seek_length();
            stretch.seek(&input, seek_length, 0.8);
            let offset_input: Vec<Vec<T>> = input
                .iter()
                .map(|channel| channel[seek_length..].to_vec())
                .collect();
            stretch.process(
                &offset_input,
                input_samples - seek_length,
                &mut output,
                output_samples,
            );
        } else if scenario == "exact" {
            if !stretch.exact(&input, input_samples, &mut output, output_samples) {
                return Err(6);
            }
        } else if scenario == "exact_steps" {
            let playback_rate =
                T::from_f64_lossy(input_samples as f64) / T::from_f64_lossy(output_samples as f64);
            let seek_length = stretch.output_seek_length(playback_rate);
            stretch.output_seek(&input, seek_length);
            let output_index = (T::from_f64_lossy(output_samples as f64)
                - T::from_f64_lossy(seek_length as f64) / playback_rate)
                .to_f64_lossy() as usize;
            let offset_input: Vec<Vec<T>> = input
                .iter()
                .map(|channel| channel[seek_length..].to_vec())
                .collect();
            let mut first = vec![vec![T::zero(); output_index]; channels];
            stretch.process(
                &offset_input,
                input_samples - seek_length,
                &mut first,
                output_index,
            );
            let mut tail = vec![vec![T::zero(); output_samples - output_index]; channels];
            stretch.flush_with_rate(&mut tail, output_samples - output_index, playback_rate);
            for c in 0..channels {
                output[c][..output_index].copy_from_slice(&first[c]);
                output[c][output_index..].copy_from_slice(&tail[c]);
            }
        } else if scenario == "output_seek_flush" {
            let playback_rate =
                T::from_f64_lossy(input_samples as f64) / T::from_f64_lossy(output_samples as f64);
            let seek_length = stretch.output_seek_length(playback_rate);
            stretch.output_seek(&input, seek_length);
            stretch.flush_with_rate(&mut output, output_samples, playback_rate);
        } else if scenario == "streaming" {
            stretch
                .set_transpose_semitones(T::from_f64_lossy(7.0), T::from_f64_lossy(8000.0) / rate);
            let chunk = 1000usize;
            for offset in (0..input_samples).step_by(chunk) {
                let length = chunk.min(input_samples - offset);
                let chunk_input: Vec<Vec<T>> = input
                    .iter()
                    .map(|channel| channel[offset..offset + length].to_vec())
                    .collect();
                let mut chunk_output = vec![vec![T::zero(); length]; channels];
                stretch.process(&chunk_input, length, &mut chunk_output, length);
                for c in 0..channels {
                    output[c][offset..offset + length].copy_from_slice(&chunk_output[c]);
                }
            }
        } else if scenario == "flush" {
            let tail = 2000usize;
            let process_out = output_samples - tail;
            let mut process_output = vec![vec![T::zero(); process_out]; channels];
            stretch.process(&input, input_samples, &mut process_output, process_out);
            let mut tail_output = vec![vec![T::zero(); tail]; channels];
            stretch.flush_with_rate(&mut tail_output, tail, T::one());
            for c in 0..channels {
                output[c][..process_out].copy_from_slice(&process_output[c]);
                output[c][process_out..].copy_from_slice(&tail_output[c]);
            }
        } else {
            stretch.process(&input, input_samples, &mut output, output_samples);
        }
    } else if scenario == "cheap" {
        stretch.preset_cheaper(channels, rate, false);
        stretch.set_transpose_factor(T::from_f64_lossy(1.25), T::from_f64_lossy(0.1));
        stretch.process(&input, input_samples, &mut output, output_samples);
    } else {
        eprintln!("unknown scenario {scenario}");
        return Err(7);
    }
    write_raw(output_path, &output);
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 7 {
        eprintln!("usage: compare SCENARIO CHANNELS INPUT_SAMPLES OUTPUT_SAMPLES IN OUT [f32|f64]");
        std::process::exit(1);
    }
    let sample_type = args.get(7).map(String::as_str).unwrap_or("f32");
    let result = if sample_type == "f64" {
        run::<f64>(
            &args[1],
            args[2].parse().unwrap(),
            args[3].parse().unwrap(),
            args[4].parse().unwrap(),
            &args[5],
            &args[6],
        )
    } else {
        run::<f32>(
            &args[1],
            args[2].parse().unwrap(),
            args[3].parse().unwrap(),
            args[4].parse().unwrap(),
            &args[5],
            &args[6],
        )
    };
    if let Err(code) = result {
        std::process::exit(code);
    }
}
