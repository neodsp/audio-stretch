use num_traits::{Float, FromPrimitive, ToPrimitive};
use rustfft::FftNum;

/// Sample type supported by the stretcher.
///
/// This is implemented for `f32` and `f64` (the same types normally used with
/// the C++ template).
pub trait Sample: FftNum + Float + FromPrimitive + ToPrimitive + 'static {
    fn from_f64_lossy(value: f64) -> Self {
        Self::from_f64(value).expect("sample type must represent finite f64 values")
    }

    fn to_f64_lossy(self) -> f64 {
        self.to_f64().expect("sample type must convert to f64")
    }
}

impl<T> Sample for T where T: FftNum + Float + FromPrimitive + ToPrimitive + 'static {}
