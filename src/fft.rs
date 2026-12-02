//! Real FFT with a half-bin-shifted spectrum.
//!
//! This module mirrors the reference wrapper's packing/twiddling steps while
//! delegating the inner complex FFT to RustFFT. Using `realfft` here would not
//! help: it is a standard real-FFT wrapper over RustFFT, whereas the stretcher
//! needs bins at `(k + 0.5) / N`. That requires the same N/2-point complex FFT
//! plus a small amount of custom packing/twiddling. Expressing the shifted
//! spectrum with standard real FFTs would need a 2N-point transform or two
//! N-point transforms, both more expensive.

use num_complex::Complex;
use rustfft::{Fft, FftPlanner};

use crate::sample::Sample;

pub(crate) struct ModifiedRealFft<T: Sample> {
    size: usize,
    half_size: usize,
    fft: std::sync::Arc<dyn Fft<T>>,
    ifft: std::sync::Arc<dyn Fft<T>>,
    scratch: Vec<Complex<T>>,
    tmp_freq: Vec<Complex<T>>,
    twiddles: Vec<Complex<T>>,
    half_bin_twists: Vec<Complex<T>>,
}

impl<T: Sample> ModifiedRealFft<T> {
    /// Matches the reference `SplitFFT::fastSizeAbove`.
    pub(crate) fn fast_size_above(size: usize) -> usize {
        let mut pow2 = 1;
        while pow2 < 16 && pow2 < size {
            pow2 *= 2;
        }
        while pow2 * 8 < size {
            pow2 *= 2;
        }
        let mut multiple = size.div_ceil(pow2);
        if multiple == 7 {
            multiple += 1;
        }
        multiple * pow2
    }

    /// Matches the composition of fast-size calculations used by
    /// `DynamicSTFT::configure` (including `RealFFT::fastSizeAbove`).
    pub(crate) fn stft_size_for_block(block_samples: usize) -> usize {
        // DynamicSTFT calls RealFFT::fastSizeAbove((block + 1)/2) and
        // doubles it. RealFFT::fastSizeAbove in turn asks the complex FFT
        // for a fast size above (size + 1)/2 and doubles that as well.
        let real_arg = block_samples.div_ceil(2);
        let complex_arg = real_arg.div_ceil(2);
        Self::fast_size_above(complex_arg) * 4
    }

    pub(crate) fn new(size: usize) -> Self {
        assert!(
            size >= 2 && size % 2 == 0,
            "modified real FFT size must be even"
        );
        let half_size = size / 2;
        let mut planner = FftPlanner::<T>::new();
        let fft = planner.plan_fft_forward(half_size);
        let ifft = planner.plan_fft_inverse(half_size);
        let scratch_len = fft
            .get_inplace_scratch_len()
            .max(ifft.get_inplace_scratch_len());

        let mut twiddles = Vec::with_capacity(half_size / 2 + 1);
        for i in 0..half_size / 2 + 1 {
            let phase = (i as f64 + 0.5) * (-2.0 * std::f64::consts::PI / size as f64)
                - std::f64::consts::FRAC_PI_2;
            let (sin, cos) = phase.sin_cos();
            twiddles.push(Complex::new(T::from_f64_lossy(cos), T::from_f64_lossy(sin)));
        }

        let mut half_bin_twists = Vec::with_capacity(half_size);
        for i in 0..half_size {
            let phase = (i as f64) * (-2.0 * std::f64::consts::PI / size as f64);
            let (sin, cos) = phase.sin_cos();
            half_bin_twists.push(Complex::new(T::from_f64_lossy(cos), T::from_f64_lossy(sin)));
        }

        Self {
            size,
            half_size,
            fft,
            ifft,
            scratch: vec![Complex::new(T::zero(), T::zero()); scratch_len],
            tmp_freq: vec![Complex::new(T::zero(), T::zero()); half_size],
            twiddles,
            half_bin_twists,
        }
    }

    /// Real time samples -> modified complex spectrum.
    pub(crate) fn fft(&mut self, time: &[T], freq: &mut [Complex<T>]) {
        debug_assert!(time.len() >= self.size);
        debug_assert!(freq.len() >= self.half_size);
        let h = self.half_size;
        let half = T::from_f64_lossy(0.5);

        for i in 0..h {
            let tr = time[2 * i];
            let ti = time[2 * i + 1];
            let twist = self.half_bin_twists[i];
            self.tmp_freq[i] =
                Complex::new(tr * twist.re - ti * twist.im, ti * twist.re + tr * twist.im);
        }

        self.fft
            .process_with_scratch(&mut self.tmp_freq, &mut self.scratch);

        let end_i = h / 2 + 1;
        for i in 0..end_i {
            let conj_i = h - 1 - i;
            let twiddle = self.twiddles[i];
            let a = self.tmp_freq[i];
            let b = self.tmp_freq[conj_i];

            let odd_r = (a.re + b.re) * half;
            let odd_i = (a.im - b.im) * half;
            let even_i_r = (a.re - b.re) * half;
            let even_i_i = (a.im + b.im) * half;
            let even_rot_minus_i_r = even_i_r * twiddle.re - even_i_i * twiddle.im;
            let even_rot_minus_i_i = even_i_i * twiddle.re + even_i_r * twiddle.im;

            freq[i] = Complex::new(odd_r + even_rot_minus_i_r, odd_i + even_rot_minus_i_i);
            freq[conj_i] = Complex::new(odd_r - even_rot_minus_i_r, even_rot_minus_i_i - odd_i);
        }
    }

    /// Modified complex spectrum -> real time samples.
    pub(crate) fn ifft(&mut self, freq: &[Complex<T>], time: &mut [T]) {
        debug_assert!(freq.len() >= self.half_size);
        debug_assert!(time.len() >= self.size);
        let h = self.half_size;

        for value in &mut self.tmp_freq {
            *value = Complex::new(T::zero(), T::zero());
        }

        let end_i = h / 2 + 1;
        for i in 0..end_i {
            let conj_i = h - 1 - i;
            let twiddle = self.twiddles[i];
            let f = freq[i];
            let fc = freq[conj_i];

            let odd = Complex::new(f.re + fc.re, f.im - fc.im);
            let even_rot_minus_i = Complex::new(f.re - fc.re, f.im + fc.im);
            let even_i = Complex::new(
                even_rot_minus_i.re * twiddle.re + even_rot_minus_i.im * twiddle.im,
                even_rot_minus_i.im * twiddle.re - even_rot_minus_i.re * twiddle.im,
            );

            self.tmp_freq[i] = Complex::new(odd.re + even_i.re, odd.im + even_i.im);
            self.tmp_freq[conj_i] = Complex::new(odd.re - even_i.re, even_i.im - odd.im);
        }

        self.ifft
            .process_with_scratch(&mut self.tmp_freq, &mut self.scratch);

        for i in 0..h {
            let tr = self.tmp_freq[i].re;
            let ti = self.tmp_freq[i].im;
            let twist = self.half_bin_twists[i];
            time[2 * i] = tr * twist.re + ti * twist.im;
            time[2 * i + 1] = ti * twist.re - tr * twist.im;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_impulse_has_expected_normalisation() {
        let size = 64;
        let mut fft = ModifiedRealFft::<f64>::new(size);
        let mut time = vec![0.0; size];
        time[0] = 1.0;
        let mut spectrum = vec![Complex::new(0.0, 0.0); size / 2];
        fft.fft(&time, &mut spectrum);
        let mut roundtrip = vec![0.0; size];
        fft.ifft(&spectrum, &mut roundtrip);
        // The reference inverse FFT is unnormalised; the STFT applies
        // the 1/N scaling through its window-product normalisation.
        assert!(
            (roundtrip[0] - size as f64).abs() < 1e-9,
            "{}",
            roundtrip[0]
        );
        for value in &roundtrip[1..] {
            assert!(value.abs() < 1e-9);
        }
    }
}
