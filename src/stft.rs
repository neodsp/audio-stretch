//! Short-time Fourier transform used by the stretcher.
//!
//! This is intentionally specialised to the stretcher's configuration:
//! a modified (half-bin-shifted), packed spectrum and non-split FFT steps.

use num_complex::Complex;

use crate::fft::ModifiedRealFft;
use crate::sample::Sample;

const ALMOST_ZERO: f64 = 1e-30;

#[derive(Debug)]
pub(crate) struct StftInput<T: Sample> {
    pub(crate) pos: usize,
    pub(crate) buffer: Vec<T>,
}

impl<T: Sample> StftInput<T> {
    pub(crate) fn new() -> Self {
        Self {
            pos: 0,
            buffer: Vec::new(),
        }
    }

    pub(crate) fn swap(&mut self, other: &mut Self) {
        std::mem::swap(&mut self.pos, &mut other.pos);
        std::mem::swap(&mut self.buffer, &mut other.buffer);
    }

    pub(crate) fn copy_from(&mut self, other: &Self) {
        self.pos = other.pos;
        self.buffer.clear();
        self.buffer.extend_from_slice(&other.buffer);
    }
}

#[derive(Debug)]
pub(crate) struct StftOutput<T: Sample> {
    pub(crate) pos: usize,
    pub(crate) buffer: Vec<T>,
    pub(crate) window_products: Vec<T>,
}

impl<T: Sample> StftOutput<T> {
    pub(crate) fn new() -> Self {
        Self {
            pos: 0,
            buffer: Vec::new(),
            window_products: Vec::new(),
        }
    }

    pub(crate) fn swap(&mut self, other: &mut Self) {
        std::mem::swap(&mut self.pos, &mut other.pos);
        std::mem::swap(&mut self.buffer, &mut other.buffer);
        std::mem::swap(&mut self.window_products, &mut other.window_products);
    }

    pub(crate) fn copy_from(&mut self, other: &Self) {
        self.pos = other.pos;
        self.buffer.clear();
        self.buffer.extend_from_slice(&other.buffer);
        self.window_products.clear();
        self.window_products
            .extend_from_slice(&other.window_products);
    }
}

#[derive(Clone, Copy)]
enum WindowShape {
    Acg,
    Kaiser,
}

pub(crate) struct Stft<T: Sample> {
    fft: Option<ModifiedRealFft<T>>,
    analysis_channels: usize,
    synthesis_channels: usize,
    input_length_samples: usize,
    block_samples: usize,
    fft_samples: usize,
    fft_bins: usize,
    default_interval: usize,

    pub(crate) input: StftInput<T>,
    pub(crate) output: StftOutput<T>,
    spectrum_buffer: Vec<Complex<T>>,
    time_buffer: Vec<T>,

    analysis_window: Vec<T>,
    synthesis_window: Vec<T>,
    analysis_offset: usize,
    synthesis_offset: usize,

    samples_since_analysis: usize,
    samples_since_synthesis: usize,
}

impl<T: Sample> Stft<T> {
    pub(crate) fn new() -> Self {
        Self {
            fft: None,
            analysis_channels: 0,
            synthesis_channels: 0,
            input_length_samples: 0,
            block_samples: 0,
            fft_samples: 0,
            fft_bins: 0,
            default_interval: 0,
            input: StftInput::new(),
            output: StftOutput::new(),
            spectrum_buffer: Vec::new(),
            time_buffer: Vec::new(),
            analysis_window: Vec::new(),
            synthesis_window: Vec::new(),
            analysis_offset: 0,
            synthesis_offset: 0,
            samples_since_analysis: 0,
            samples_since_synthesis: 0,
        }
    }

    pub(crate) fn configure(
        &mut self,
        analysis_channels: usize,
        synthesis_channels: usize,
        block_samples: usize,
        extra_input_history: usize,
    ) {
        self.analysis_channels = analysis_channels;
        self.synthesis_channels = synthesis_channels;
        self.block_samples = block_samples;
        self.fft_samples = ModifiedRealFft::<T>::stft_size_for_block(block_samples);
        self.fft = Some(ModifiedRealFft::new(self.fft_samples));
        self.fft_bins = self.fft_samples / 2;
        self.input_length_samples = block_samples + extra_input_history;
        self.input.buffer = vec![T::zero(); self.input_length_samples * analysis_channels];
        self.output.buffer = vec![T::zero(); block_samples * synthesis_channels];
        self.output.window_products = vec![T::zero(); block_samples];
        self.spectrum_buffer = vec![
            Complex::new(T::zero(), T::zero());
            self.fft_bins * analysis_channels.max(synthesis_channels)
        ];
        self.time_buffer = vec![T::zero(); self.fft_samples.max(block_samples)];
        self.analysis_window = vec![T::zero(); block_samples];
        self.synthesis_window = vec![T::zero(); block_samples];
        self.set_interval_with_shape(block_samples / 4, WindowShape::Acg, T::zero());
        self.reset(T::one());
    }

    pub(crate) fn block_samples(&self) -> usize {
        self.block_samples
    }

    pub(crate) fn fft_samples(&self) -> usize {
        self.fft_samples
    }

    pub(crate) fn default_interval(&self) -> usize {
        self.default_interval
    }

    pub(crate) fn bands(&self) -> usize {
        self.fft_bins
    }

    pub(crate) fn analysis_latency(&self) -> usize {
        self.block_samples - self.analysis_offset
    }

    pub(crate) fn synthesis_latency(&self) -> usize {
        self.synthesis_offset
    }

    pub(crate) fn bin_to_freq(&self, bin: T) -> T {
        (bin + T::from_f64_lossy(0.5)) / T::from_f64_lossy(self.fft_samples as f64)
    }

    pub(crate) fn freq_to_bin(&self, freq: T) -> T {
        freq * T::from_f64_lossy(self.fft_samples as f64) - T::from_f64_lossy(0.5)
    }

    pub(crate) fn reset(&mut self, product_weight: T) {
        self.input.pos = self.block_samples;
        self.output.pos = 0;
        self.input.buffer.fill(T::zero());
        self.output.buffer.fill(T::zero());
        self.spectrum_buffer
            .fill(Complex::new(T::zero(), T::zero()));
        self.output.window_products.fill(T::zero());

        self.add_window_product();
        if self.block_samples > self.default_interval {
            for i in (0..=self.block_samples - self.default_interval - 1).rev() {
                self.output.window_products[i] = self.output.window_products[i]
                    + self.output.window_products[i + self.default_interval];
            }
        }
        let almost_zero = T::from_f64_lossy(ALMOST_ZERO);
        for value in &mut self.output.window_products {
            *value = *value * product_weight + almost_zero;
        }
        self.move_output(self.default_interval);
    }

    pub(crate) fn write_input(&mut self, channel: usize, length: usize, input_array: &[T]) {
        self.write_input_offset(channel, 0, length, input_array);
    }

    fn write_input_offset(
        &mut self,
        channel: usize,
        offset: usize,
        length: usize,
        input_array: &[T],
    ) {
        let buffer = &mut self.input.buffer
            [channel * self.input_length_samples..(channel + 1) * self.input_length_samples];
        let offset_pos = (self.input.pos + offset) % self.input_length_samples;
        let input_wrap_index = self.input_length_samples - offset_pos;
        let chunk1 = length.min(input_wrap_index);
        for i in 0..chunk1 {
            buffer[offset_pos + i] = input_array[i];
        }
        for i in chunk1..length {
            buffer[i + offset_pos - self.input_length_samples] = input_array[i];
        }
    }

    pub(crate) fn move_input(&mut self, samples: usize) {
        self.input.pos = (self.input.pos + samples) % self.input_length_samples;
        self.samples_since_analysis += samples;
    }

    pub(crate) fn finish_output(&mut self, strength: T, offset: usize) {
        let mut max_window_product = T::zero();
        let chunk1 = offset.max(self.block_samples.min(self.block_samples - self.output.pos));
        for i in offset..chunk1 {
            let i2 = self.output.pos + i;
            let wp = &mut self.output.window_products[i2];
            max_window_product = max_window_product.max(*wp);
            *wp = *wp + (max_window_product - *wp) * strength;
        }
        for i in chunk1..self.block_samples {
            let i2 = i + self.output.pos - self.block_samples;
            let wp = &mut self.output.window_products[i2];
            max_window_product = max_window_product.max(*wp);
            *wp = *wp + (max_window_product - *wp) * strength;
        }
    }

    pub(crate) fn read_output(&mut self, channel: usize, length: usize, output_array: &mut [T]) {
        self.read_output_offset(channel, 0, length, output_array);
    }

    pub(crate) fn read_output_offset(
        &mut self,
        channel: usize,
        offset: usize,
        length: usize,
        output_array: &mut [T],
    ) {
        let buffer =
            &self.output.buffer[channel * self.block_samples..(channel + 1) * self.block_samples];
        let offset_pos = (self.output.pos + offset) % self.block_samples;
        let output_wrap_index = self.block_samples - offset_pos;
        let chunk1 = length.min(output_wrap_index);
        for i in 0..chunk1 {
            let i2 = offset_pos + i;
            output_array[i] = buffer[i2] / self.output.window_products[i2];
        }
        for i in chunk1..length {
            let i2 = i + offset_pos - self.block_samples;
            output_array[i] = buffer[i2] / self.output.window_products[i2];
        }
    }

    pub(crate) fn add_output(&mut self, channel: usize, length: usize, new_output: &[T]) {
        let length = length.min(self.block_samples);
        let buffer = &mut self.output.buffer
            [channel * self.block_samples..(channel + 1) * self.block_samples];
        let offset_pos = self.output.pos % self.block_samples;
        let output_wrap_index = self.block_samples - offset_pos;
        let chunk1 = length.min(output_wrap_index);
        for i in 0..chunk1 {
            let i2 = offset_pos + i;
            buffer[i2] = buffer[i2] + new_output[i] * self.output.window_products[i2];
        }
        for i in chunk1..length {
            let i2 = i + offset_pos - self.block_samples;
            buffer[i2] = buffer[i2] + new_output[i] * self.output.window_products[i2];
        }
    }

    pub(crate) fn move_output(&mut self, samples: usize) {
        if samples == 1 {
            for c in 0..self.synthesis_channels {
                self.output.buffer[self.output.pos + c * self.block_samples] = T::zero();
            }
            self.output.window_products[self.output.pos] = T::from_f64_lossy(ALMOST_ZERO);
            self.output.pos += 1;
            if self.output.pos >= self.block_samples {
                self.output.pos = 0;
            }
            return;
        }

        let output_wrap_index = self.block_samples - self.output.pos;
        let chunk1 = samples.min(output_wrap_index);
        for c in 0..self.synthesis_channels {
            let buffer =
                &mut self.output.buffer[c * self.block_samples..(c + 1) * self.block_samples];
            for i in 0..chunk1 {
                buffer[self.output.pos + i] = T::zero();
            }
            for i in chunk1..samples {
                buffer[i + self.output.pos - self.block_samples] = T::zero();
            }
        }
        for i in 0..chunk1 {
            self.output.window_products[self.output.pos + i] = T::from_f64_lossy(ALMOST_ZERO);
        }
        for i in chunk1..samples {
            self.output.window_products[i + self.output.pos - self.block_samples] =
                T::from_f64_lossy(ALMOST_ZERO);
        }
        self.output.pos = (self.output.pos + samples) % self.block_samples;
        self.samples_since_synthesis += samples;
    }

    pub(crate) fn spectrum(&mut self, channel: usize) -> &mut [Complex<T>] {
        &mut self.spectrum_buffer[channel * self.fft_bins..(channel + 1) * self.fft_bins]
    }

    pub(crate) fn analyse_steps(&self) -> usize {
        self.analysis_channels
    }

    pub(crate) fn synthesise_steps(&self) -> usize {
        self.synthesis_channels
    }

    pub(crate) fn analyse_step(&mut self, step: usize, samples_in_past: usize) {
        let channel = step;
        let offset_pos =
            (self.input_length_samples * 2 + self.input.pos - self.block_samples - samples_in_past)
                % self.input_length_samples;
        let input_wrap_index = self.input_length_samples - offset_pos;
        let chunk1 = self.analysis_offset.min(input_wrap_index);
        let chunk2 = self
            .analysis_offset
            .max(self.block_samples.min(input_wrap_index));

        self.samples_since_analysis = samples_in_past;
        let buffer_size = self.time_buffer.len();
        let buffer = &self.input.buffer
            [channel * self.input_length_samples..(channel + 1) * self.input_length_samples];

        for i in 0..chunk1 {
            let w = -self.analysis_window[i];
            let ti = i + (buffer_size - self.analysis_offset);
            let bi = offset_pos + i;
            self.time_buffer[ti] = buffer[bi] * w;
        }
        for i in chunk1..self.analysis_offset {
            let w = -self.analysis_window[i];
            let ti = i + (buffer_size - self.analysis_offset);
            let bi = i + offset_pos - self.input_length_samples;
            self.time_buffer[ti] = buffer[bi] * w;
        }
        for i in self.analysis_offset..chunk2 {
            let w = self.analysis_window[i];
            let ti = i - self.analysis_offset;
            let bi = offset_pos + i;
            self.time_buffer[ti] = buffer[bi] * w;
        }
        for i in chunk2..self.block_samples {
            let w = self.analysis_window[i];
            let ti = i - self.analysis_offset;
            let bi = i + offset_pos - self.input_length_samples;
            self.time_buffer[ti] = buffer[bi] * w;
        }

        if self.fft_samples >= self.block_samples {
            for i in
                self.block_samples - self.analysis_offset..self.fft_samples - self.analysis_offset
            {
                self.time_buffer[i] = T::zero();
            }
        } else {
            let delta = self.block_samples - self.fft_samples;
            for i in
                self.fft_samples - self.analysis_offset..self.block_samples - self.analysis_offset
            {
                self.time_buffer[i] = self.time_buffer[i] + self.time_buffer[delta + i];
            }
            for i in self.block_samples - self.analysis_offset..self.fft_samples {
                self.time_buffer[i] = self.time_buffer[delta + i];
            }
        }

        let fft = self.fft.as_mut().unwrap();
        let spectrum =
            &mut self.spectrum_buffer[channel * self.fft_bins..(channel + 1) * self.fft_bins];
        fft.fft(&self.time_buffer, spectrum);
    }

    pub(crate) fn synthesise_step(&mut self, step: usize) {
        if step == 0 {
            self.add_window_product();
        }
        let channel = step;

        let fft = self.fft.as_mut().unwrap();
        let spectrum =
            &self.spectrum_buffer[channel * self.fft_bins..(channel + 1) * self.fft_bins];
        fft.ifft(spectrum, &mut self.time_buffer);

        let output_wrap_index = self.block_samples - self.output.pos;
        let chunk1 = self.synthesis_offset.min(output_wrap_index);
        let chunk2 = self
            .block_samples
            .min(self.synthesis_offset.max(output_wrap_index));
        let buffer = &mut self.output.buffer
            [channel * self.block_samples..(channel + 1) * self.block_samples];

        for i in 0..chunk1 {
            let w = -self.synthesis_window[i];
            let ti = i + (self.fft_samples - self.synthesis_offset);
            let bi = self.output.pos + i;
            buffer[bi] = buffer[bi] + self.time_buffer[ti] * w;
        }
        for i in chunk1..self.synthesis_offset {
            let w = -self.synthesis_window[i];
            let ti = i + (self.fft_samples - self.synthesis_offset);
            let bi = i + self.output.pos - self.block_samples;
            buffer[bi] = buffer[bi] + self.time_buffer[ti] * w;
        }
        for i in self.synthesis_offset..chunk2 {
            let w = self.synthesis_window[i];
            let ti = i - self.synthesis_offset;
            let bi = self.output.pos + i;
            buffer[bi] = buffer[bi] + self.time_buffer[ti] * w;
        }
        for i in chunk2..self.block_samples {
            let w = self.synthesis_window[i];
            let ti = i - self.synthesis_offset;
            let bi = i + self.output.pos - self.block_samples;
            buffer[bi] = buffer[bi] + self.time_buffer[ti] * w;
        }
    }

    fn set_interval(&mut self, interval: usize) {
        self.set_interval_with_shape(interval, WindowShape::Kaiser, T::zero());
    }

    fn set_interval_with_shape(&mut self, interval: usize, shape: WindowShape, asymmetry: T) {
        self.default_interval = interval;
        match shape {
            WindowShape::Acg => {
                let bandwidth = self.block_samples as f64 / interval as f64;
                let sigma = 0.3 / bandwidth.sqrt();
                let gaussian_factor = 0.0625 / (sigma * sigma);
                let gaussian = |x: f64| (-x * x * gaussian_factor).exp();
                let offset_scale = gaussian(1.0) / (gaussian(3.0) + gaussian(-1.0));
                let norm = 1.0 / (gaussian(0.0) - 2.0 * offset_scale * gaussian(2.0));
                let inv_size = 1.0 / self.block_samples as f64;
                let offset_i = if self.block_samples & 1 == 1 {
                    1
                } else {
                    0 // synthesis fill
                };
                for i in 0..self.block_samples {
                    let mut r = (2 * i + offset_i) as f64 * inv_size - 1.0;
                    r = (r + asymmetry.to_f64_lossy()) / (1.0 + r * asymmetry.to_f64_lossy());
                    self.synthesis_window[i] = T::from_f64_lossy(
                        norm * (gaussian(r)
                            - offset_scale * (gaussian(r - 2.0) + gaussian(r + 2.0))),
                    );
                }
            }
            WindowShape::Kaiser => {
                let bandwidth = self.block_samples as f64 / interval as f64;
                let bandwidth = bandwidth
                    + 8.0 / ((bandwidth + 3.0) * (bandwidth + 3.0))
                    + 0.25 * (3.0 - bandwidth).max(0.0);
                let bandwidth = bandwidth.max(2.0);
                let alpha = (bandwidth * bandwidth * 0.25 - 1.0).sqrt();
                let beta = alpha * std::f64::consts::PI;
                let inv_b0 = 1.0 / bessel0(beta);
                let inv_size = 1.0 / self.block_samples as f64;
                let offset_i = if self.block_samples & 1 == 1 {
                    1
                } else {
                    0 // synthesis fill
                };
                let warp = asymmetry.to_f64_lossy();
                for i in 0..self.block_samples {
                    let mut r = (2 * i + offset_i) as f64 * inv_size - 1.0;
                    r = (r + warp) / (1.0 + r * warp);
                    let arg = (1.0 - r * r).sqrt();
                    self.synthesis_window[i] = T::from_f64_lossy(bessel0(beta * arg) * inv_b0);
                }
                if warp != 0.0 {
                    for value in &mut self.synthesis_window {
                        let v = value.to_f64_lossy();
                        *value = T::from_f64_lossy(
                            v * ((warp + 1.0) / (1.0 + warp * (2.0 * v - 1.0))).sqrt(),
                        );
                    }
                }
            }
        }

        self.analysis_offset = self.block_samples / 2;
        self.synthesis_offset = self.block_samples / 2;
        if self.analysis_channels == 0 {
            self.analysis_window.fill(T::one());
        } else if asymmetry == T::zero() {
            force_perfect_reconstruction(
                &mut self.synthesis_window,
                self.block_samples,
                self.default_interval,
            );
            self.analysis_window.clone_from(&self.synthesis_window);
        } else {
            for i in 0..self.block_samples {
                self.analysis_window[i] = self.synthesis_window[self.block_samples - 1 - i];
            }
        }

        for i in 0..self.block_samples {
            if self.analysis_window[i] > self.analysis_window[self.analysis_offset] {
                self.analysis_offset = i;
            }
            if self.synthesis_window[i] > self.synthesis_window[self.synthesis_offset] {
                self.synthesis_offset = i;
            }
        }
    }

    fn add_window_product(&mut self) {
        self.samples_since_synthesis = 0;
        let window_shift = self.synthesis_offset as isize - self.analysis_offset as isize;
        let w_min = window_shift.max(0) as usize;
        let w_max = (self.block_samples as isize + window_shift)
            .min(self.block_samples as isize)
            .max(0) as usize;
        let output_wrap_index = self.block_samples - self.output.pos;
        let chunk1 = w_max.min(w_min.max(output_wrap_index));
        let scaling = T::from_f64_lossy(self.fft_samples as f64);

        for i in w_min..chunk1 {
            let wa = self.analysis_window[(i as isize - window_shift) as usize];
            let ws = self.synthesis_window[i];
            let bi = self.output.pos + i;
            self.output.window_products[bi] = self.output.window_products[bi] + wa * ws * scaling;
        }
        for i in chunk1..w_max {
            let wa = self.analysis_window[(i as isize - window_shift) as usize];
            let ws = self.synthesis_window[i];
            let bi = i + self.output.pos - self.block_samples;
            self.output.window_products[bi] = self.output.window_products[bi] + wa * ws * scaling;
        }
    }
}

fn bessel0(x: f64) -> f64 {
    let significance_limit = 1e-4;
    let mut result = 0.0;
    let mut term = 1.0;
    let mut m = 0.0;
    while term > significance_limit {
        result += term;
        m += 1.0;
        term *= (x * x) / (4.0 * m * m);
    }
    result
}

fn force_perfect_reconstruction<T: Sample>(data: &mut [T], window_length: usize, interval: usize) {
    for i in 0..interval {
        let mut sum2: f64 = 0.0;
        let mut index = i;
        while index < window_length {
            let sample = data[index];
            sum2 += (sample * sample).to_f64_lossy();
            index += interval;
        }
        let factor = 1.0 / sum2.sqrt();
        let mut index = i;
        while index < window_length {
            data[index] = T::from_f64_lossy(data[index].to_f64_lossy() * factor);
            index += interval;
        }
    }
}

// Used by the stretcher's `configure`, which knows the interval only after
// constructing the STFT.
impl<T: Sample> Stft<T> {
    pub(crate) fn set_kaiser_interval(&mut self, interval: usize) {
        self.set_interval(interval);
    }
}
