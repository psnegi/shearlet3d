use ndarray::ScalarOperand;
use num_traits::{Float, FromPrimitive, ToPrimitive};
use rustfft::FftNum;

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
}

pub trait Real:
    sealed::Sealed + FftNum + Float + FromPrimitive + ToPrimitive + ScalarOperand + std::fmt::Display
{
    const DTYPE: &'static str;
}
impl Real for f32 {
    const DTYPE: &'static str = "float32";
}
impl Real for f64 {
    const DTYPE: &'static str = "float64";
}

#[inline]
pub fn cast<T: Real>(value: f64) -> T {
    T::from_f64(value).expect("Real is sealed to f32 and f64")
}
