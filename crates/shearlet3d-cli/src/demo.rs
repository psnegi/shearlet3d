//! Original, deterministic synthetic motion scene; no assets or external executables.
use ndarray::Array3;
use shearlet3d_core::{Error, Real, Result};

pub fn synthetic_clean(shape: [usize; 3]) -> Result<Array3<f64>> {
    synthetic_clean_typed(shape)
}

pub fn synthetic_clean_typed<T: Real>(shape: [usize; 3]) -> Result<Array3<T>> {
    if shape.contains(&0) {
        return Err(Error::InvalidInput(
            "demo shape axes must be positive".into(),
        ));
    }
    let n = shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or_else(|| Error::Overflow("synthetic volume size".into()))?;
    if n.checked_mul(std::mem::size_of::<T>()).is_none() {
        return Err(Error::Overflow("synthetic volume bytes".into()));
    }
    let [h, w, frames] = shape;
    Ok(Array3::from_shape_fn(shape, |(row, column, frame)| {
        let u = (row as f64 + 0.5) / h as f64;
        let v = (column as f64 + 0.5) / w as f64;
        let t = frame as f64 / (frames.saturating_sub(1).max(1)) as f64;
        let mut x = 25.0 + 35.0 * u + 20.0 * v;
        let center = (
            0.25 + 0.45 * t,
            0.35 + 0.1 * (2.0 * std::f64::consts::PI * t).sin(),
        );
        if (u - center.0).powi(2) + (v - center.1).powi(2) < 0.14f64.powi(2) {
            x += 100.0;
        }
        if (v - (0.2 + 0.4 * u + 0.15 * t)).abs() < 0.035 {
            x += 60.0;
        }
        if u > 0.55 && u < 0.9 && v > 0.55 && v < 0.9 {
            x += 25.0 * (2.0 * std::f64::consts::PI * (12.0 * u + t)).sin();
        }
        T::from_f64(x.clamp(0.0, 255.0)).unwrap()
    }))
}
