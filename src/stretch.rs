//! Core pitch/time stretching algorithm.
//!
//! The structure and arithmetic intentionally follow the reference C++
//! implementation closely so behaviour (including latency and phase handling)
//! matches it.

use std::time::{SystemTime, UNIX_EPOCH};

use crate::sample::Sample;
use crate::stft::{Stft, StftInput, StftOutput};
use num_complex::Complex;

const MAX_CLEAN_STRETCH: f64 = 2.0;
const NOISE_FLOOR: f64 = 1e-15;
const SPLIT_MAIN_PREDICTION: usize = 8;

/// A planar input buffer (`buffer[channel][index]`).
pub trait AudioInput<T> {
    fn channels(&self) -> usize;
    fn sample(&self, channel: usize, index: usize) -> T;
}

/// A planar output buffer (`buffer[channel][index]`).
pub trait AudioOutput<T> {
    fn channels(&self) -> usize;
    fn sample(&self, channel: usize, index: usize) -> T;
    fn set_sample(&mut self, channel: usize, index: usize, value: T);
}

impl<T: Sample, B: AsRef<[T]>> AudioInput<T> for [B] {
    fn channels(&self) -> usize {
        self.len()
    }

    fn sample(&self, channel: usize, index: usize) -> T {
        self[channel].as_ref()[index]
    }
}

impl<T: Sample, B: AsRef<[T]>> AudioInput<T> for Vec<B> {
    fn channels(&self) -> usize {
        self.len()
    }

    fn sample(&self, channel: usize, index: usize) -> T {
        self[channel].as_ref()[index]
    }
}

impl<T: Sample, B: AsMut<[T]> + AsRef<[T]>> AudioOutput<T> for [B] {
    fn channels(&self) -> usize {
        self.len()
    }

    fn sample(&self, channel: usize, index: usize) -> T {
        self[channel].as_ref()[index]
    }

    fn set_sample(&mut self, channel: usize, index: usize, value: T) {
        self[channel].as_mut()[index] = value;
    }
}

impl<T: Sample, B: AsMut<[T]> + AsRef<[T]>> AudioOutput<T> for Vec<B> {
    fn channels(&self) -> usize {
        self.len()
    }

    fn sample(&self, channel: usize, index: usize) -> T {
        self[channel].as_ref()[index]
    }

    fn set_sample(&mut self, channel: usize, index: usize, value: T) {
        self[channel].as_mut()[index] = value;
    }
}

struct ZeroInput {
    channels: usize,
}

impl<T: Sample> AudioInput<T> for ZeroInput {
    fn channels(&self) -> usize {
        self.channels
    }

    fn sample(&self, _channel: usize, _index: usize) -> T {
        T::zero()
    }
}

struct OffsetInput<'a, I: ?Sized> {
    input: &'a I,
    offset: usize,
}

impl<'a, T: Sample, I: AudioInput<T> + ?Sized> AudioInput<T> for OffsetInput<'a, I> {
    fn channels(&self) -> usize {
        self.input.channels()
    }

    fn sample(&self, channel: usize, index: usize) -> T {
        self.input.sample(channel, index + self.offset)
    }
}

struct OffsetOutput<'a, O: ?Sized> {
    output: &'a mut O,
    offset: usize,
}

impl<'a, T: Sample, O: AudioOutput<T> + ?Sized> AudioOutput<T> for OffsetOutput<'a, O> {
    fn channels(&self) -> usize {
        self.output.channels()
    }

    fn sample(&self, channel: usize, index: usize) -> T {
        self.output.sample(channel, index + self.offset)
    }

    fn set_sample(&mut self, channel: usize, index: usize, value: T) {
        self.output.set_sample(channel, index + self.offset, value);
    }
}

struct BufferOutput<'a, T: Sample> {
    data: &'a mut [T],
    channels: usize,
    length: usize,
}

impl<'a, T: Sample> AudioOutput<T> for BufferOutput<'a, T> {
    fn channels(&self) -> usize {
        self.channels
    }

    fn sample(&self, channel: usize, index: usize) -> T {
        self.data[channel * self.length + index]
    }

    fn set_sample(&mut self, channel: usize, index: usize, value: T) {
        self.data[channel * self.length + index] = value;
    }
}

#[inline]
fn mul<T: Sample>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// `a * conj(b)`.
#[inline]
fn mul_conj<T: Sample>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    Complex::new(a.re * b.re + a.im * b.im, a.im * b.re - a.re * b.im)
}

#[inline]
fn norm<T: Sample>(a: Complex<T>) -> T {
    a.re * a.re + a.im * a.im
}

/// libstdc++ `std::minstd_rand0`, the `std::default_random_engine` used by the
/// original header on the platforms we test against.
#[derive(Clone, Debug)]
struct MinStdRand0 {
    state: u64,
}

impl MinStdRand0 {
    const MODULUS: u64 = 2_147_483_647;

    fn new(seed: u64) -> Self {
        let mut state = seed % Self::MODULUS;
        if state == 0 {
            state = 1;
        }
        Self { state }
    }

    fn next_u32(&mut self) -> u32 {
        self.state = (self.state * 16_807) % Self::MODULUS;
        self.state as u32
    }

    fn min() -> u64 {
        1
    }

    fn max() -> u64 {
        Self::MODULUS - 1
    }

    /// Equivalent to libstdc++'s `generate_canonical<T, digits>`.
    fn canonical<T: Sample>(&mut self) -> T {
        if std::mem::size_of::<T>() == 4 {
            // R = 2^31 - 2, d = 24, k = 1, rd = 2^24, x = 127.
            loop {
                let sum = (self.next_u32() as u64 - Self::min()) as u32;
                let quotient = sum / 127;
                if quotient < 16_777_216 {
                    return T::from_f64_lossy(quotient as f32 as f64 / 16_777_216.0);
                }
            }
        } else {
            // R = 2^31 - 2, d = 53, k = 2.
            let r: u128 = (Self::max() - Self::min() + 1) as u128;
            let rd: u128 = 1u128 << 53;
            let x = (r * r) / rd;
            loop {
                let s0 = (self.next_u32() as u64 - Self::min()) as u128;
                let s1 = (self.next_u32() as u64 - Self::min()) as u128;
                let sum = s0 + s1 * r;
                let quotient = sum / x;
                if quotient < rd {
                    return T::from_f64_lossy(quotient as f64 / (rd as f64));
                }
            }
        }
    }

    fn uniform<T: Sample>(&mut self, low: T, high: T) -> T {
        self.canonical::<T>() * (high - low) + low
    }
}

#[derive(Clone)]
struct Band<T: Sample> {
    input: Complex<T>,
    prev_input: Complex<T>,
    output: Complex<T>,
    input_energy: T,
}

impl<T: Sample> Default for Band<T> {
    fn default() -> Self {
        Self {
            input: Complex::new(T::zero(), T::zero()),
            prev_input: Complex::new(T::zero(), T::zero()),
            output: Complex::new(T::zero(), T::zero()),
            input_energy: T::zero(),
        }
    }
}

#[derive(Clone, Copy)]
struct Peak<T: Sample> {
    input: T,
    output: T,
}

#[derive(Clone, Copy)]
struct PitchMapPoint<T: Sample> {
    input_bin: T,
    freq_grad: T,
}

#[derive(Clone, Copy)]
struct Prediction<T: Sample> {
    energy: T,
    input: Complex<T>,
}

impl<T: Sample> Default for Prediction<T> {
    fn default() -> Self {
        Self {
            energy: T::zero(),
            input: Complex::new(T::zero(), T::zero()),
        }
    }
}

struct BlockProcess<T: Sample> {
    samples_since_last: usize,
    steps: usize,
    step: usize,
    new_spectrum: bool,
    reanalyse_prev: bool,
    mapped_frequencies: bool,
    process_formants: bool,
    time_factor: T,
}

impl<T: Sample> Default for BlockProcess<T> {
    fn default() -> Self {
        Self {
            samples_since_last: usize::MAX,
            steps: 0,
            step: 0,
            new_spectrum: false,
            reanalyse_prev: false,
            mapped_frequencies: false,
            process_formants: false,
            time_factor: T::zero(),
        }
    }
}

/// Pitch/time stretcher, a Rust port of
/// Pitch/time stretcher.
pub struct AudioStretch<T: Sample = f32> {
    split_computation: bool,
    block_process: BlockProcess<T>,

    silence_counter: usize,
    silence_first: bool,

    freq_multiplier: T,
    freq_tonality_limit: T,
    custom_freq_map: Option<Box<dyn Fn(T) -> T>>,

    formant_compensation: bool,
    formant_multiplier: T,
    inv_formant_multiplier: T,
    formant_base_freq: T,

    stft: Stft<T>,
    stashed_input: StftInput<T>,
    stashed_output: StftOutput<T>,

    tmp_process_buffer: Vec<T>,
    tmp_pre_roll_buffer: Vec<T>,

    channels: usize,
    bands: usize,
    prev_input_offset: i32,
    did_seek: bool,
    seek_time_factor: T,

    channel_bands: Vec<Band<T>>,
    peaks: Vec<Peak<T>>,
    energy: Vec<T>,
    smoothed_energy: Vec<T>,
    output_map: Vec<PitchMapPoint<T>>,
    channel_predictions: Vec<Prediction<T>>,

    random_engine: MinStdRand0,
    process_spectrum_steps: usize,
    smooth_energy_state: T,

    freq_estimate_weighted: T,
    freq_estimate_weight: T,
    freq_estimate: T,
    formant_metric: Vec<T>,
}

impl<T: Sample> Default for AudioStretch<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Sample> AudioStretch<T> {
    pub const VERSION: [usize; 3] = [1, 3, 2];

    /// Creates a stretcher seeded from system entropy (the C++ constructor
    /// uses `std::random_device`).
    pub fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos() as u64)
            .unwrap_or(1);
        let address = &nanos as *const u64 as usize as u64;
        Self::with_seed(nanos ^ address.rotate_left(17))
    }

    /// Creates a deterministic stretcher. This maps to the C++ constructor
    /// taking a `long` seed for its random engine.
    pub fn with_seed(seed: u64) -> Self {
        Self {
            split_computation: false,
            block_process: BlockProcess::default(),
            silence_counter: 0,
            silence_first: true,
            freq_multiplier: T::one(),
            freq_tonality_limit: T::from_f64_lossy(0.5),
            custom_freq_map: None,
            formant_compensation: false,
            formant_multiplier: T::one(),
            inv_formant_multiplier: T::one(),
            formant_base_freq: T::zero(),
            stft: Stft::new(),
            stashed_input: StftInput::new(),
            stashed_output: StftOutput::new(),
            tmp_process_buffer: Vec::new(),
            tmp_pre_roll_buffer: Vec::new(),
            channels: 0,
            bands: 0,
            prev_input_offset: -1,
            did_seek: false,
            seek_time_factor: T::one(),
            channel_bands: Vec::new(),
            peaks: Vec::new(),
            energy: Vec::new(),
            smoothed_energy: Vec::new(),
            output_map: Vec::new(),
            channel_predictions: Vec::new(),
            random_engine: MinStdRand0::new(seed),
            process_spectrum_steps: 0,
            smooth_energy_state: T::zero(),
            freq_estimate_weighted: T::zero(),
            freq_estimate_weight: T::zero(),
            freq_estimate: T::zero(),
            formant_metric: Vec::new(),
        }
    }

    pub fn input_latency(&self) -> usize {
        self.stft.analysis_latency()
    }

    pub fn output_latency(&self) -> usize {
        self.stft.synthesis_latency()
            + if self.split_computation {
                self.stft.default_interval()
            } else {
                0
            }
    }

    #[cfg_attr(feature = "rtsan", rtsan_standalone::nonblocking)]
    pub fn reset(&mut self) {
        self.reset_impl();
    }

    fn reset_impl(&mut self) {
        self.stft.reset(T::from_f64_lossy(0.1));
        self.stashed_input.copy_from(&self.stft.input);
        self.stashed_output.copy_from(&self.stft.output);
        self.prev_input_offset = -1;
        self.channel_bands.fill(Band::default());
        self.silence_counter = 0;
        self.did_seek = false;
        self.block_process = BlockProcess::default();
        self.freq_estimate_weighted = T::zero();
        self.freq_estimate_weight = T::zero();
    }

    pub fn preset_default(&mut self, channels: usize, sample_rate: T, split_computation: bool) {
        self.configure(
            channels,
            (sample_rate.to_f64_lossy() * 0.12) as usize,
            (sample_rate.to_f64_lossy() * 0.03) as usize,
            split_computation,
        );
    }

    pub fn preset_cheaper(&mut self, channels: usize, sample_rate: T, split_computation: bool) {
        self.configure(
            channels,
            (sample_rate.to_f64_lossy() * 0.1) as usize,
            (sample_rate.to_f64_lossy() * 0.04) as usize,
            split_computation,
        );
    }

    pub fn configure(
        &mut self,
        channels: usize,
        block_samples: usize,
        interval_samples: usize,
        split_computation: bool,
    ) {
        self.split_computation = split_computation;
        self.channels = channels;
        self.stft
            .configure(channels, channels, block_samples, interval_samples + 1);
        self.stft.set_kaiser_interval(interval_samples);
        self.stft.reset(T::from_f64_lossy(0.1));
        self.stashed_input.copy_from(&self.stft.input);
        self.stashed_output.copy_from(&self.stft.output);

        self.bands = self.stft.bands();
        self.channel_bands = vec![Band::default(); self.bands * channels];
        self.peaks.reserve(self.bands / 2);
        self.energy = vec![T::zero(); self.bands];
        self.smoothed_energy = vec![T::zero(); self.bands];
        self.output_map = vec![
            PitchMapPoint {
                input_bin: T::zero(),
                freq_grad: T::zero()
            };
            self.bands
        ];
        self.channel_predictions = vec![Prediction::default(); channels * self.bands];

        self.block_process = BlockProcess::default();
        self.formant_metric = vec![T::zero(); self.bands + 2];
        self.tmp_process_buffer = vec![T::zero(); block_samples + interval_samples];
        self.tmp_pre_roll_buffer = vec![T::zero(); self.output_latency() * channels];
    }

    pub fn block_samples(&self) -> usize {
        self.stft.block_samples()
    }

    pub fn interval_samples(&self) -> usize {
        self.stft.default_interval()
    }

    pub fn split_computation(&self) -> bool {
        self.split_computation
    }

    pub fn set_transpose_factor(&mut self, multiplier: T, tonality_limit: T) {
        self.freq_multiplier = multiplier;
        if tonality_limit > T::zero() {
            self.freq_tonality_limit = tonality_limit / multiplier.sqrt();
        } else {
            self.freq_tonality_limit = T::one();
        }
        self.custom_freq_map = None;
    }

    pub fn set_transpose_semitones(&mut self, semitones: T, tonality_limit: T) {
        let factor = T::from_f64_lossy(2.0).powf(semitones / T::from_f64_lossy(12.0));
        self.set_transpose_factor(factor, tonality_limit);
    }

    pub fn set_freq_map<F>(&mut self, input_to_output: F)
    where
        F: Fn(T) -> T + 'static,
    {
        self.custom_freq_map = Some(Box::new(input_to_output));
    }

    pub fn clear_freq_map(&mut self) {
        self.custom_freq_map = None;
    }

    pub fn set_formant_factor(&mut self, multiplier: T, compensate_pitch: bool) {
        self.formant_multiplier = multiplier;
        self.inv_formant_multiplier = T::one() / multiplier;
        self.formant_compensation = compensate_pitch;
    }

    pub fn set_formant_semitones(&mut self, semitones: T, compensate_pitch: bool) {
        let factor = T::from_f64_lossy(2.0).powf(semitones / T::from_f64_lossy(12.0));
        self.set_formant_factor(factor, compensate_pitch);
    }

    pub fn set_formant_base(&mut self, base_freq: T) {
        self.formant_base_freq = base_freq;
    }

    fn band_to_freq(&self, band: T) -> T {
        self.stft.bin_to_freq(band)
    }

    fn freq_to_band(&self, freq: T) -> T {
        self.stft.freq_to_bin(freq)
    }

    fn bands_for_channel_mut(&mut self, channel: usize) -> &mut [Band<T>] {
        &mut self.channel_bands[channel * self.bands..(channel + 1) * self.bands]
    }

    fn get_complex_band(&self, channel: usize, index: i32, member: BandMember) -> Complex<T> {
        if index < 0 || index >= self.bands as i32 {
            return Complex::new(T::zero(), T::zero());
        }
        let band = &self.channel_bands[channel * self.bands + index as usize];
        match member {
            BandMember::Input => band.input,
            BandMember::PrevInput => band.prev_input,
        }
    }

    fn get_fractional_complex(
        &self,
        channel: usize,
        low_index: i32,
        fractional: T,
        member: BandMember,
    ) -> Complex<T> {
        let low = self.get_complex_band(channel, low_index, member);
        let high = self.get_complex_band(channel, low_index + 1, member);
        low + (high - low) * fractional
    }

    fn get_fractional_complex_at(
        &self,
        channel: usize,
        input_index: T,
        member: BandMember,
    ) -> Complex<T> {
        let low_index = input_index.floor().to_f64_lossy() as i32;
        let frac = input_index - T::from_f64_lossy(low_index as f64);
        self.get_fractional_complex(channel, low_index, frac, member)
    }

    #[cfg_attr(feature = "rtsan", rtsan_standalone::nonblocking)]
    pub fn seek<I: AudioInput<T> + ?Sized>(
        &mut self,
        inputs: &I,
        input_samples: usize,
        playback_rate: f64,
    ) {
        self.seek_impl(inputs, input_samples, playback_rate);
    }

    fn seek_impl<I: AudioInput<T> + ?Sized>(
        &mut self,
        inputs: &I,
        input_samples: usize,
        playback_rate: f64,
    ) {
        let size = self.stft.block_samples() + self.stft.default_interval();
        self.tmp_process_buffer.clear();
        self.tmp_process_buffer.resize(size, T::zero());

        let start_index = input_samples.saturating_sub(size);
        let pad_start = size + start_index - input_samples;
        let mut total_energy = T::zero();
        for c in 0..self.channels {
            for i in start_index..input_samples {
                let sample = inputs.sample(c, i);
                total_energy = total_energy + sample * sample;
                self.tmp_process_buffer[i - start_index + pad_start] = sample;
            }
            self.stft.write_input(c, size, &self.tmp_process_buffer);
        }
        self.stft.move_input(size);
        if total_energy >= T::from_f64_lossy(NOISE_FLOOR) {
            self.silence_counter = 0;
            self.silence_first = true;
        }
        self.did_seek = true;
        self.seek_time_factor = if playback_rate * self.stft.default_interval() as f64 > 1.0 {
            T::from_f64_lossy(1.0 / playback_rate)
        } else {
            T::from_f64_lossy(self.stft.default_interval() as f64)
        };
    }

    pub fn seek_length(&self) -> usize {
        self.stft.block_samples() + self.stft.default_interval()
    }

    #[cfg_attr(feature = "rtsan", rtsan_standalone::nonblocking)]
    pub fn output_seek<I: AudioInput<T> + ?Sized>(&mut self, inputs: &I, input_length: usize) {
        self.output_seek_impl(inputs, input_length);
    }

    fn output_seek_impl<I: AudioInput<T> + ?Sized>(&mut self, inputs: &I, input_length: usize) {
        self.reset_impl();
        let surplus_input = input_length.saturating_sub(self.input_latency());
        let playback_rate = T::from_f64_lossy(surplus_input as f64)
            / T::from_f64_lossy(self.output_latency() as f64);
        let seek_samples = input_length - surplus_input;
        self.seek_impl(inputs, seek_samples, playback_rate.to_f64_lossy());

        let latency = self.output_latency();
        let mut pre_roll_data = std::mem::take(&mut self.tmp_pre_roll_buffer);
        pre_roll_data.resize(latency * self.channels, T::zero());
        let mut pre_roll = BufferOutput {
            data: &mut pre_roll_data,
            channels: self.channels,
            length: latency,
        };
        let offset_input = OffsetInput {
            input: inputs,
            offset: seek_samples,
        };
        self.process_impl(&offset_input, surplus_input, &mut pre_roll, latency);

        for value in &mut pre_roll_data {
            *value = -*value;
        }
        for c in 0..self.channels {
            let channel = &mut pre_roll_data[c * latency..(c + 1) * latency];
            channel.reverse();
            self.stft.add_output(c, latency, channel);
        }
        self.tmp_pre_roll_buffer = pre_roll_data;
    }

    pub fn output_seek_length(&self, playback_rate: T) -> usize {
        (T::from_f64_lossy(self.input_latency() as f64)
            + playback_rate * T::from_f64_lossy(self.output_latency() as f64))
        .to_f64_lossy() as usize
    }

    fn copy_input_to_stft<I: AudioInput<T> + ?Sized>(
        &mut self,
        inputs: &I,
        to_index: i64,
        prev_copied_input: &mut i64,
    ) {
        let max_length = (self.stft.block_samples() + self.stft.default_interval()) as i64;
        let length = max_length.min(to_index - *prev_copied_input);
        debug_assert!(length >= 0, "input copy position moved backwards");
        let length = length.max(0) as usize;
        self.tmp_process_buffer.resize(length, T::zero());
        let offset = to_index - length as i64;
        for c in 0..self.channels {
            for i in 0..length {
                self.tmp_process_buffer[i] = inputs.sample(c, (offset + i as i64) as usize);
            }
            self.stft.write_input(c, length, &self.tmp_process_buffer);
        }
        self.stft.move_input(length);
        *prev_copied_input = to_index;
    }

    #[cfg_attr(feature = "rtsan", rtsan_standalone::nonblocking)]
    pub fn process<I: AudioInput<T> + ?Sized, O: AudioOutput<T> + ?Sized>(
        &mut self,
        inputs: &I,
        input_samples: usize,
        outputs: &mut O,
        output_samples: usize,
    ) {
        self.process_impl(inputs, input_samples, outputs, output_samples);
    }

    fn process_impl<I: AudioInput<T> + ?Sized, O: AudioOutput<T> + ?Sized>(
        &mut self,
        inputs: &I,
        input_samples: usize,
        outputs: &mut O,
        output_samples: usize,
    ) {
        let mut prev_copied_input: i64 = 0;
        let mut total_energy = T::zero();
        for c in 0..self.channels {
            for i in 0..input_samples {
                let sample = inputs.sample(c, i);
                total_energy = total_energy + sample * sample;
            }
        }

        if total_energy < T::from_f64_lossy(NOISE_FLOOR) {
            if self.silence_counter >= 2 * self.stft.block_samples() {
                if self.silence_first {
                    self.silence_first = false;
                    self.block_process = BlockProcess::default();
                    for band in &mut self.channel_bands {
                        band.input = Complex::new(T::zero(), T::zero());
                        band.prev_input = Complex::new(T::zero(), T::zero());
                        band.output = Complex::new(T::zero(), T::zero());
                        band.input_energy = T::zero();
                    }
                }

                if input_samples > 0 {
                    for output_index in 0..output_samples {
                        let input_index = output_index % input_samples;
                        for c in 0..self.channels {
                            outputs.set_sample(c, output_index, inputs.sample(c, input_index));
                        }
                    }
                } else {
                    for c in 0..self.channels {
                        for output_index in 0..output_samples {
                            outputs.set_sample(c, output_index, T::zero());
                        }
                    }
                }
                self.copy_input_to_stft(inputs, input_samples as i64, &mut prev_copied_input);
                return;
            }
            self.silence_counter += input_samples;
        } else {
            self.silence_counter = 0;
            self.silence_first = true;
        }

        let interval = self.stft.default_interval();
        for output_index in 0..output_samples {
            let new_block = self.block_process.samples_since_last >= interval;
            if new_block {
                self.block_process.step = 0;
                self.block_process.steps = 0;
                self.block_process.samples_since_last = 0;

                let input_offset = (T::from_f64_lossy(output_index as f64)
                    * T::from_f64_lossy(input_samples as f64)
                    / T::from_f64_lossy(output_samples as f64))
                .round()
                .to_f64_lossy() as i32;
                let input_interval = input_offset - self.prev_input_offset;
                self.prev_input_offset = input_offset;

                self.copy_input_to_stft(inputs, input_offset as i64, &mut prev_copied_input);
                self.stashed_input.copy_from(&self.stft.input);
                if self.split_computation {
                    self.stashed_output.copy_from(&self.stft.output);
                    self.stft.move_output(interval);
                }

                self.block_process.new_spectrum = self.did_seek || input_interval > 0;
                self.block_process.mapped_frequencies =
                    self.custom_freq_map.is_some() || self.freq_multiplier != T::one();
                if self.block_process.new_spectrum {
                    self.block_process.reanalyse_prev =
                        self.did_seek || (input_interval - interval as i32).abs() > 1;
                    if self.block_process.reanalyse_prev {
                        self.block_process.steps += self.stft.analyse_steps() + 1;
                    }
                    self.block_process.steps += self.stft.analyse_steps() + 1;
                }

                self.block_process.process_formants = self.formant_multiplier != T::one()
                    || (self.formant_compensation && self.block_process.mapped_frequencies);
                self.block_process.time_factor = if self.did_seek {
                    self.seek_time_factor
                } else {
                    T::from_f64_lossy(interval as f64)
                        / T::from_f64_lossy(input_interval.max(1) as f64)
                };
                self.did_seek = false;

                self.update_process_spectrum_steps();
                self.block_process.steps += self.process_spectrum_steps;
                self.block_process.steps += self.stft.synthesise_steps() + 1;
            }

            let mut process_to_step = if new_block {
                self.block_process.steps
            } else {
                0
            };
            if self.split_computation {
                let process_ratio =
                    T::from_f64_lossy((self.block_process.samples_since_last + 1) as f64)
                        / T::from_f64_lossy(interval as f64);
                let steps_plus =
                    T::from_f64_lossy((self.block_process.steps as f32 + 0.999f32) as f64);
                process_to_step = self
                    .block_process
                    .steps
                    .min((steps_plus * process_ratio).to_f64_lossy() as usize);
            }

            while self.block_process.step < process_to_step {
                let mut step = self.block_process.step;
                self.block_process.step += 1;
                if self.block_process.new_spectrum {
                    if self.block_process.reanalyse_prev {
                        if step < self.stft.analyse_steps() {
                            self.stashed_input.swap(&mut self.stft.input);
                            self.stft.analyse_step(step, interval);
                            self.stashed_input.swap(&mut self.stft.input);
                            continue;
                        }
                        step -= self.stft.analyse_steps();
                        if step < 1 {
                            for c in 0..self.channels {
                                let bands =
                                    &mut self.channel_bands[c * self.bands..(c + 1) * self.bands];
                                let spectrum = self.stft.spectrum(c);
                                for b in 0..self.bands {
                                    bands[b].prev_input = spectrum[b];
                                }
                            }
                            continue;
                        }
                        step -= 1;
                    }

                    if step < self.stft.analyse_steps() {
                        self.stashed_input.swap(&mut self.stft.input);
                        self.stft.analyse_step(step, 0);
                        self.stashed_input.swap(&mut self.stft.input);
                        continue;
                    }
                    step -= self.stft.analyse_steps();
                    if step < 1 {
                        for c in 0..self.channels {
                            let bands =
                                &mut self.channel_bands[c * self.bands..(c + 1) * self.bands];
                            let spectrum = self.stft.spectrum(c);
                            for b in 0..self.bands {
                                bands[b].input = spectrum[b];
                            }
                        }
                        continue;
                    }
                    step -= 1;
                }

                if step < self.process_spectrum_steps {
                    self.process_spectrum(step);
                    continue;
                }
                step -= self.process_spectrum_steps;

                if step < 1 {
                    for c in 0..self.channels {
                        let bands = &self.channel_bands[c * self.bands..(c + 1) * self.bands];
                        let spectrum = self.stft.spectrum(c);
                        for b in 0..self.bands {
                            spectrum[b] = bands[b].output;
                        }
                    }
                    continue;
                }
                step -= 1;

                if step < self.stft.synthesise_steps() {
                    self.stft.synthesise_step(step);
                    continue;
                }
            }

            self.block_process.samples_since_last += 1;
            if self.split_computation {
                self.stashed_output.swap(&mut self.stft.output);
            }
            for c in 0..self.channels {
                let mut value = T::zero();
                self.stft
                    .read_output(c, 1, std::slice::from_mut(&mut value));
                outputs.set_sample(c, output_index, value);
            }
            self.stft.move_output(1);
            if self.split_computation {
                self.stashed_output.swap(&mut self.stft.output);
            }
        }

        self.copy_input_to_stft(inputs, input_samples as i64, &mut prev_copied_input);
        self.prev_input_offset -= input_samples as i32;
    }

    #[cfg_attr(feature = "rtsan", rtsan_standalone::nonblocking)]
    pub fn flush<O: AudioOutput<T> + ?Sized>(&mut self, outputs: &mut O, output_samples: usize) {
        self.flush_with_rate_impl(outputs, output_samples, T::zero());
    }

    #[cfg_attr(feature = "rtsan", rtsan_standalone::nonblocking)]
    pub fn flush_with_rate<O: AudioOutput<T> + ?Sized>(
        &mut self,
        outputs: &mut O,
        output_samples: usize,
        playback_rate: T,
    ) {
        self.flush_with_rate_impl(outputs, output_samples, playback_rate);
    }

    fn flush_with_rate_impl<O: AudioOutput<T> + ?Sized>(
        &mut self,
        outputs: &mut O,
        output_samples: usize,
        playback_rate: T,
    ) {
        let zeros = ZeroInput {
            channels: self.channels,
        };
        let output_block = output_samples.saturating_sub(self.stft.default_interval());
        if output_block > 0 {
            let input_samples =
                (T::from_f64_lossy(output_block as f64) * playback_rate).to_f64_lossy() as usize;
            self.process_impl(&zeros, input_samples, outputs, output_block);
        }

        let tail_samples = output_samples - output_block;
        self.tmp_process_buffer.resize(tail_samples, T::zero());
        self.stft.finish_output(T::one(), 0);
        for c in 0..self.channels {
            self.stft
                .read_output(c, tail_samples, &mut self.tmp_process_buffer);
            for i in 0..tail_samples {
                outputs.set_sample(c, output_block + i, self.tmp_process_buffer[i]);
            }
            self.stft.read_output_offset(
                c,
                tail_samples,
                tail_samples,
                &mut self.tmp_process_buffer,
            );
            for i in 0..tail_samples {
                let index = output_block + tail_samples - 1 - i;
                outputs.set_sample(
                    c,
                    index,
                    outputs.sample(c, index) - self.tmp_process_buffer[i],
                );
            }
        }
        self.stft.reset(T::from_f64_lossy(0.1f32 as f64));
        for c in 0..self.channels {
            let bands = &mut self.channel_bands[c * self.bands..(c + 1) * self.bands];
            for band in bands {
                band.prev_input = Complex::new(T::zero(), T::zero());
                band.output = Complex::new(T::zero(), T::zero());
            }
        }
    }

    #[cfg_attr(feature = "rtsan", rtsan_standalone::nonblocking)]
    pub fn exact<I: AudioInput<T> + ?Sized, O: AudioOutput<T> + ?Sized>(
        &mut self,
        inputs: &I,
        input_samples: usize,
        outputs: &mut O,
        output_samples: usize,
    ) -> bool {
        self.exact_impl(inputs, input_samples, outputs, output_samples)
    }

    fn exact_impl<I: AudioInput<T> + ?Sized, O: AudioOutput<T> + ?Sized>(
        &mut self,
        inputs: &I,
        input_samples: usize,
        outputs: &mut O,
        output_samples: usize,
    ) -> bool {
        let playback_rate =
            T::from_f64_lossy(input_samples as f64) / T::from_f64_lossy(output_samples as f64);
        let seek_length = self.output_seek_length(playback_rate);
        if input_samples < seek_length {
            for c in 0..self.channels {
                for i in 0..output_samples {
                    outputs.set_sample(c, i, T::zero());
                }
            }
            return false;
        }

        self.output_seek_impl(inputs, seek_length);
        let output_index = (T::from_f64_lossy(output_samples as f64)
            - T::from_f64_lossy(seek_length as f64) / playback_rate)
            .to_f64_lossy() as usize;
        let offset_input = OffsetInput {
            input: inputs,
            offset: seek_length,
        };
        self.process_impl(
            &offset_input,
            input_samples - seek_length,
            outputs,
            output_index,
        );

        let mut offset_output = OffsetOutput {
            output: outputs,
            offset: output_index,
        };
        self.flush_with_rate_impl(
            &mut offset_output,
            output_samples - output_index,
            playback_rate,
        );
        true
    }

    fn update_process_spectrum_steps(&mut self) {
        self.process_spectrum_steps = 0;
        if self.block_process.new_spectrum {
            self.process_spectrum_steps += self.channels;
        }
        if self.block_process.mapped_frequencies {
            self.process_spectrum_steps += 3;
            self.process_spectrum_steps += 1;
        }
        self.process_spectrum_steps += 1;
        self.process_spectrum_steps += self.channels;
        self.process_spectrum_steps += SPLIT_MAIN_PREDICTION;
        if self.block_process.new_spectrum {
            self.process_spectrum_steps += 1;
        }
        if self.block_process.process_formants {
            self.process_spectrum_steps += 3;
        }
    }

    fn process_spectrum(&mut self, mut step: usize) {
        let mut time_factor = self.block_process.time_factor;
        let smoothing_bins = T::from_f64_lossy(self.stft.fft_samples() as f64)
            / T::from_f64_lossy(self.stft.default_interval() as f64);
        let long_vertical_step = smoothing_bins.round().to_f64_lossy() as i32;
        time_factor = time_factor.max(T::from_f64_lossy(1.0 / MAX_CLEAN_STRETCH));
        let random_time_factor = time_factor > T::from_f64_lossy(MAX_CLEAN_STRETCH);
        let random_low = if random_time_factor {
            T::from_f64_lossy(MAX_CLEAN_STRETCH * 2.0) - time_factor
        } else {
            -time_factor
        };
        let random_high = time_factor;

        if self.block_process.new_spectrum {
            if step < self.channels {
                let channel = step;
                let interval = T::from_f64_lossy(self.stft.default_interval() as f64);
                let two_pi = T::from_f64_lossy(2.0 * std::f64::consts::PI);
                let band_zero = self.band_to_freq(T::zero());
                let mut rot = Complex::from_polar(T::one(), band_zero * interval * two_pi);
                let freq_step = self.band_to_freq(T::one()) - band_zero;
                let rot_step = Complex::from_polar(T::one(), freq_step * interval * two_pi);
                let bins = self.bands_for_channel_mut(channel);
                for bin in bins {
                    bin.output = mul(bin.output, rot);
                    bin.prev_input = mul(bin.prev_input, rot);
                    rot = mul(rot, rot_step);
                }
                return;
            }
            step -= self.channels;
        }

        if self.block_process.mapped_frequencies {
            if step < 3 {
                self.smooth_energy(step, smoothing_bins);
                return;
            }
            step -= 3;
            if step == 0 {
                self.find_peaks();
                return;
            }
            step -= 1;
        }

        if step == 0 {
            if self.block_process.mapped_frequencies {
                self.update_output_map();
            } else {
                for c in 0..self.channels {
                    let bands = self.bands_for_channel_mut(c);
                    for band in bands {
                        band.input_energy = norm(band.input);
                    }
                }
                for (b, point) in self.output_map.iter_mut().enumerate() {
                    *point = PitchMapPoint {
                        input_bin: T::from_f64_lossy(b as f64),
                        freq_grad: T::one(),
                    };
                }
            }
            return;
        } else {
            step -= 1;
        }

        if self.block_process.process_formants {
            if step < 3 {
                self.update_formants(step);
                return;
            }
            step -= 3;
        }

        if step < self.channels {
            let c = step;
            let band_count = self.bands;
            let bands = &mut self.channel_bands[c * band_count..(c + 1) * band_count];
            let predictions = &mut self.channel_predictions[c * band_count..(c + 1) * band_count];
            for b in 0..band_count {
                let map_point = self.output_map[b];
                let low_index = map_point.input_bin.floor().to_f64_lossy() as i32;
                let frac_index = map_point.input_bin - T::from_f64_lossy(low_index as f64);

                let prev_energy = predictions[b].energy;
                let mut energy = fractional_energy(bands, band_count, low_index, frac_index);
                energy = energy * map_point.freq_grad.max(T::zero());
                let input =
                    fractional_complex(bands, band_count, low_index, frac_index, BandMember::Input);
                let prev_input = fractional_complex(
                    bands,
                    band_count,
                    low_index,
                    frac_index,
                    BandMember::PrevInput,
                );
                predictions[b].energy = energy;
                predictions[b].input = input;

                let freq_twist = mul_conj(input, prev_input);
                let phase = mul(bands[b].output, freq_twist);
                bands[b].output =
                    phase / (prev_energy.max(energy) + T::from_f64_lossy(NOISE_FLOOR));
            }
            return;
        }
        step -= self.channels;

        if step < SPLIT_MAIN_PREDICTION {
            let chunk = step;
            let start_b = self.bands * chunk / SPLIT_MAIN_PREDICTION;
            let end_b = self.bands * (chunk + 1) / SPLIT_MAIN_PREDICTION;
            for b in start_b..end_b {
                let mut max_channel = 0;
                let mut max_energy = self.channel_predictions[b].energy;
                for c in 1..self.channels {
                    let e = self.channel_predictions[c * self.bands + b].energy;
                    if e > max_energy {
                        max_channel = c;
                        max_energy = e;
                    }
                }

                let prediction = self.channel_predictions[max_channel * self.bands + b];
                let map_point = self.output_map[b];
                let mut phase = Complex::new(T::zero(), T::zero());

                if b > 0 {
                    let bin_time_factor = if random_time_factor {
                        self.random_engine.uniform(random_low, random_high)
                    } else {
                        time_factor
                    };
                    let down_input = self.get_fractional_complex_at(
                        max_channel,
                        map_point.input_bin - bin_time_factor,
                        BandMember::Input,
                    );
                    let short_vertical_twist = mul_conj(prediction.input, down_input);
                    let down_output = self.channel_bands[max_channel * self.bands + b - 1].output;
                    phase = phase + mul(down_output, short_vertical_twist);

                    if b >= long_vertical_step as usize {
                        let long_down_input = self.get_fractional_complex_at(
                            max_channel,
                            map_point.input_bin
                                - T::from_f64_lossy(long_vertical_step as f64) * bin_time_factor,
                            BandMember::Input,
                        );
                        let long_vertical_twist = mul_conj(prediction.input, long_down_input);
                        let long_down_output = self.channel_bands
                            [max_channel * self.bands + b - long_vertical_step as usize]
                            .output;
                        phase = phase + mul(long_down_output, long_vertical_twist);
                    }
                }

                if b < self.bands - 1 {
                    let up_prediction = self.channel_predictions[max_channel * self.bands + b + 1];
                    let up_map_point = self.output_map[b + 1];
                    let bin_time_factor = if random_time_factor {
                        self.random_engine.uniform(random_low, random_high)
                    } else {
                        time_factor
                    };
                    let down_input = self.get_fractional_complex_at(
                        max_channel,
                        up_map_point.input_bin - bin_time_factor,
                        BandMember::Input,
                    );
                    let short_vertical_twist = mul_conj(up_prediction.input, down_input);
                    let up_output = self.channel_bands[max_channel * self.bands + b + 1].output;
                    phase = phase + mul_conj(up_output, short_vertical_twist);

                    if b < self.bands - long_vertical_step as usize {
                        let long_up_prediction = self.channel_predictions
                            [max_channel * self.bands + b + long_vertical_step as usize];
                        let long_up_map_point = self.output_map[b + long_vertical_step as usize];
                        let long_down_input = self.get_fractional_complex_at(
                            max_channel,
                            long_up_map_point.input_bin
                                - T::from_f64_lossy(long_vertical_step as f64) * bin_time_factor,
                            BandMember::Input,
                        );
                        let long_vertical_twist =
                            mul_conj(long_up_prediction.input, long_down_input);
                        let long_up_output = self.channel_bands
                            [max_channel * self.bands + b + long_vertical_step as usize]
                            .output;
                        phase = phase + mul_conj(long_up_output, long_vertical_twist);
                    }
                }

                let new_output = prediction_make_output(prediction, phase);
                self.channel_bands[max_channel * self.bands + b].output = new_output;

                for c in 0..self.channels {
                    if c != max_channel {
                        let channel_prediction = self.channel_predictions[c * self.bands + b];
                        let channel_twist = mul_conj(channel_prediction.input, prediction.input);
                        let channel_phase = mul(new_output, channel_twist);
                        self.channel_bands[c * self.bands + b].output =
                            prediction_make_output(channel_prediction, channel_phase);
                    }
                }
            }
            return;
        }
        step -= SPLIT_MAIN_PREDICTION;

        if self.block_process.new_spectrum && step == 0 {
            for band in &mut self.channel_bands {
                band.prev_input = band.input;
            }
        }
    }

    fn smooth_energy(&mut self, step: usize, smoothing_bins: T) {
        let smoothing_slew = T::one() / (T::one() + smoothing_bins * T::from_f64_lossy(0.5));
        if step == 0 {
            self.energy.fill(T::zero());
            for c in 0..self.channels {
                let start = c * self.bands;
                let end = start + self.bands;
                for (b, band) in self.channel_bands[start..end].iter_mut().enumerate() {
                    let e = norm(band.input);
                    band.input_energy = e;
                    self.energy[b] = self.energy[b] + e;
                }
            }
            self.smoothed_energy.copy_from_slice(&self.energy);
            self.smooth_energy_state = T::zero();
            return;
        }
        let mut e = self.smooth_energy_state;
        for b in (0..self.bands).rev() {
            e = e + (self.smoothed_energy[b] - e) * smoothing_slew;
            self.smoothed_energy[b] = e;
        }
        for b in 0..self.bands {
            e = e + (self.smoothed_energy[b] - e) * smoothing_slew;
            self.smoothed_energy[b] = e;
        }
        self.smooth_energy_state = e;
    }

    fn map_freq(&self, freq: T) -> T {
        if let Some(map) = &self.custom_freq_map {
            return map(freq);
        }
        if freq > self.freq_tonality_limit {
            freq + (self.freq_multiplier - T::one()) * self.freq_tonality_limit
        } else {
            freq * self.freq_multiplier
        }
    }

    fn find_peaks(&mut self) {
        self.peaks.clear();
        let mut start = 0;
        while start < self.bands {
            if self.energy[start] > self.smoothed_energy[start] {
                let mut end = start;
                let mut band_sum = T::zero();
                let mut energy_sum = T::zero();
                while end < self.bands && self.energy[end] > self.smoothed_energy[end] {
                    band_sum = band_sum + T::from_f64_lossy(end as f64) * self.energy[end];
                    energy_sum = energy_sum + self.energy[end];
                    end += 1;
                }
                let avg_band = band_sum / energy_sum;
                let avg_freq = self.band_to_freq(avg_band);
                self.peaks.push(Peak {
                    input: avg_band,
                    output: self.freq_to_band(self.map_freq(avg_freq)),
                });
                start = end;
            }
            start += 1;
        }
    }

    fn update_output_map(&mut self) {
        if self.peaks.is_empty() {
            for (b, point) in self.output_map.iter_mut().enumerate() {
                *point = PitchMapPoint {
                    input_bin: T::from_f64_lossy(b as f64),
                    freq_grad: T::one(),
                };
            }
            return;
        }

        let bottom_offset = self.peaks[0].input - self.peaks[0].output;
        let bottom_end = self
            .bands
            .min(self.peaks[0].output.ceil().to_f64_lossy().max(0.0) as usize);
        for b in 0..bottom_end {
            self.output_map[b] = PitchMapPoint {
                input_bin: T::from_f64_lossy(b as f64) + bottom_offset,
                freq_grad: T::one(),
            };
        }

        for p in 1..self.peaks.len() {
            let prev = self.peaks[p - 1];
            let next = self.peaks[p];
            let range_scale = T::one() / (next.output - prev.output);
            let out_offset = prev.input - prev.output;
            let out_scale = next.input - next.output - prev.input + prev.output;
            let grad_scale = out_scale * range_scale;
            let start_bin = 0.max(prev.output.ceil().to_f64_lossy() as i32) as usize;
            let end_bin = self
                .bands
                .min(next.output.ceil().to_f64_lossy().max(0.0) as usize);
            for b in start_bin..end_bin {
                let r = (T::from_f64_lossy(b as f64) - prev.output) * range_scale;
                let h = r * r * (T::from_f64_lossy(3.0) - T::from_f64_lossy(2.0) * r);
                let out_b = T::from_f64_lossy(b as f64) + out_offset + h * out_scale;
                let grad_h = T::from_f64_lossy(6.0) * r * (T::one() - r);
                let grad_b = T::one() + grad_h * grad_scale;
                self.output_map[b] = PitchMapPoint {
                    input_bin: out_b,
                    freq_grad: grad_b,
                };
            }
        }

        let top_offset =
            self.peaks[self.peaks.len() - 1].input - self.peaks[self.peaks.len() - 1].output;
        let top_start =
            0.max(self.peaks[self.peaks.len() - 1].output.to_f64_lossy() as i32) as usize;
        for b in top_start..self.bands {
            self.output_map[b] = PitchMapPoint {
                input_bin: T::from_f64_lossy(b as f64) + top_offset,
                freq_grad: T::one(),
            };
        }
    }

    fn inv_map_formant(&self, freq: T) -> T {
        if freq * self.inv_formant_multiplier > self.freq_tonality_limit {
            freq + (T::one() - self.formant_multiplier) * self.freq_tonality_limit
        } else {
            freq * self.inv_formant_multiplier
        }
    }

    fn estimate_frequency(&mut self) -> T {
        let mut peak_indices = [0usize; 3];
        for b in 1..self.bands - 1 {
            let e = self.formant_metric[b];
            if e < self.formant_metric[b - 1] || e <= self.formant_metric[b + 1] {
                continue;
            }
            if e > self.formant_metric[peak_indices[0]] {
                if e > self.formant_metric[peak_indices[1]] {
                    if e > self.formant_metric[peak_indices[2]] {
                        peak_indices = [peak_indices[1], peak_indices[2], b];
                    } else {
                        peak_indices = [peak_indices[1], b, peak_indices[2]];
                    }
                } else {
                    peak_indices[0] = b;
                }
            }
        }

        let mut peak_estimate = peak_indices[2];
        if self.formant_metric[peak_indices[1]]
            > self.formant_metric[peak_indices[2]] * T::from_f64_lossy(0.1)
        {
            let mut diff = peak_estimate.abs_diff(peak_indices[1]);
            if diff > peak_estimate / 8 && diff < peak_estimate * 7 / 8 {
                peak_estimate %= diff;
            }
            if self.formant_metric[peak_indices[0]]
                > self.formant_metric[peak_indices[2]] * T::from_f64_lossy(0.01)
            {
                diff = peak_estimate.abs_diff(peak_indices[0]);
                if diff > peak_estimate / 8 && diff < peak_estimate * 7 / 8 {
                    peak_estimate %= diff;
                }
            }
        }
        let weight = self.formant_metric[peak_indices[2]];
        self.freq_estimate_weighted = self.freq_estimate_weighted
            + (T::from_f64_lossy(peak_estimate as f64) * weight - self.freq_estimate_weighted)
                * T::from_f64_lossy(0.25);
        self.freq_estimate_weight = self.freq_estimate_weight
            + (weight - self.freq_estimate_weight) * T::from_f64_lossy(0.25);
        self.freq_estimate_weighted / (self.freq_estimate_weight + T::from_f64_lossy(1e-30))
    }

    fn update_formants(&mut self, mut step: usize) {
        if step == 0 {
            self.formant_metric.fill(T::zero());
            for c in 0..self.channels {
                let bands = &self.channel_bands[c * self.bands..(c + 1) * self.bands];
                for (b, band) in bands.iter().enumerate() {
                    self.formant_metric[b] = self.formant_metric[b] + band.input_energy;
                }
            }
            self.freq_estimate = self.freq_to_band(self.formant_base_freq);
            if self.formant_base_freq <= T::zero() {
                self.freq_estimate = self.estimate_frequency();
            }
        } else {
            step -= 1;
            if step == 0 {
                let mut decay = T::one() / (self.freq_estimate * T::from_f64_lossy(0.5) + T::one());
                decay = T::one() - decay;
                let mut e = T::zero();
                for _ in 0..2 {
                    for b in (0..self.bands).rev() {
                        e = self.formant_metric[b].max(e * decay);
                        self.formant_metric[b] = e;
                    }
                    for b in 0..self.bands {
                        e = self.formant_metric[b].max(e * decay);
                        self.formant_metric[b] = e;
                    }
                }
                decay = T::one() / decay;
                for _ in 0..2 {
                    for b in (0..self.bands).rev() {
                        e = self.formant_metric[b].min(e * decay);
                        self.formant_metric[b] = e;
                    }
                    for b in 0..self.bands {
                        e = self.formant_metric[b].min(e * decay);
                        self.formant_metric[b] = e;
                    }
                }
            } else {
                let get_formant = |this: &Self, band: T| -> T {
                    if band < T::zero() {
                        return T::zero();
                    }
                    let band = band.min(T::from_f64_lossy(this.bands as f64));
                    let floor_band = band.floor().to_f64_lossy() as usize;
                    let frac_band = band - T::from_f64_lossy(floor_band as f64);
                    let low = this.formant_metric[floor_band];
                    let high = this.formant_metric[floor_band + 1];
                    low + (high - low) * frac_band
                };

                for b in 0..self.bands {
                    let input_f = self.band_to_freq(T::from_f64_lossy(b as f64));
                    let output_f = if self.formant_compensation {
                        self.map_freq(input_f)
                    } else {
                        input_f
                    };
                    let output_f = self.inv_map_formant(output_f);
                    let input_e = self.formant_metric[b];
                    let target_e = get_formant(self, self.freq_to_band(output_f));
                    let formant_ratio = target_e / (input_e + T::from_f64_lossy(1e-30));
                    let energy_ratio = formant_ratio;
                    for c in 0..self.channels {
                        self.channel_bands[c * self.bands + b].input_energy =
                            self.channel_bands[c * self.bands + b].input_energy * energy_ratio;
                    }
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
enum BandMember {
    Input,
    PrevInput,
}

fn fractional_complex<T: Sample>(
    bands: &[Band<T>],
    band_count: usize,
    low_index: i32,
    fractional: T,
    member: BandMember,
) -> Complex<T> {
    let get = |index: i32| -> Complex<T> {
        if index < 0 || index >= band_count as i32 {
            return Complex::new(T::zero(), T::zero());
        }
        let band = &bands[index as usize];
        match member {
            BandMember::Input => band.input,
            BandMember::PrevInput => band.prev_input,
        }
    };
    let low = get(low_index);
    let high = get(low_index + 1);
    low + (high - low) * fractional
}

fn fractional_energy<T: Sample>(
    bands: &[Band<T>],
    band_count: usize,
    low_index: i32,
    fractional: T,
) -> T {
    let get = |index: i32| -> T {
        if index < 0 || index >= band_count as i32 {
            T::zero()
        } else {
            bands[index as usize].input_energy
        }
    };
    let low = get(low_index);
    let high = get(low_index + 1);
    low + (high - low) * fractional
}

fn prediction_make_output<T: Sample>(prediction: Prediction<T>, phase: Complex<T>) -> Complex<T> {
    let mut phase = phase;
    let mut phase_norm = norm(phase);
    if phase_norm <= T::from_f64_lossy(NOISE_FLOOR) {
        phase = prediction.input;
        phase_norm = norm(prediction.input) + T::from_f64_lossy(NOISE_FLOOR);
    }
    phase * (prediction.energy / phase_norm).sqrt()
}

impl<T: Sample> AudioStretch<T> {
    /// Convenience for interleaved audio. Primarily useful for simple tests;
    /// the main API accepts planar buffers.
    #[cfg_attr(feature = "rtsan", rtsan_standalone::nonblocking)]
    pub fn process_interleaved(
        &mut self,
        input: &[T],
        input_frames: usize,
        output: &mut [T],
        output_frames: usize,
    ) {
        let channels = self.channels;
        // Deinterleave through a small wrapper.
        struct InterleavedInput<'a, T> {
            data: &'a [T],
            channels: usize,
            _marker: std::marker::PhantomData<T>,
        }
        impl<'a, T: Sample> AudioInput<T> for InterleavedInput<'a, T> {
            fn channels(&self) -> usize {
                self.channels
            }
            fn sample(&self, channel: usize, index: usize) -> T {
                self.data[index * self.channels + channel]
            }
        }
        struct InterleavedOutput<'a, T> {
            data: &'a mut [T],
            channels: usize,
            _marker: std::marker::PhantomData<T>,
        }
        impl<'a, T: Sample> AudioOutput<T> for InterleavedOutput<'a, T> {
            fn channels(&self) -> usize {
                self.channels
            }
            fn sample(&self, channel: usize, index: usize) -> T {
                self.data[index * self.channels + channel]
            }
            fn set_sample(&mut self, channel: usize, index: usize, value: T) {
                self.data[index * self.channels + channel] = value;
            }
        }
        let input_wrapper = InterleavedInput {
            data: input,
            channels,
            _marker: std::marker::PhantomData,
        };
        let mut output_wrapper = InterleavedOutput {
            data: output,
            channels,
            _marker: std::marker::PhantomData,
        };
        self.process_impl(
            &input_wrapper,
            input_frames,
            &mut output_wrapper,
            output_frames,
        );
    }
}
