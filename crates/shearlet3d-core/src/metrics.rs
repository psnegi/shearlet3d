//! Metrics convert each operand to f64 before subtraction; integer arithmetic never wraps.
use crate::{Error, Result};
use ndarray::ArrayViewD;
use num_traits::ToPrimitive;
use serde::{Serialize, Serializer};
use serde_json::{Map, Value};

#[derive(Clone, Copy, Debug)]
pub struct Metrics {
    pub mse: f64,
    pub rmse: f64,
    pub psnr: f64,
    pub snr_db: f64,
    pub snr_linear: f64,
    pub frobenius_error: f64,
}
impl Metrics {
    pub fn to_json(&self) -> Value {
        let fields = [
            ("mse", self.mse),
            ("rmse", self.rmse),
            ("psnr", self.psnr),
            ("snr_db", self.snr_db),
            ("snr_linear", self.snr_linear),
            ("frobenius_error", self.frobenius_error),
        ];
        let mut values = Map::new();
        let mut statuses = Map::new();
        for (key, value) in fields {
            values.insert(
                key.into(),
                if value.is_finite() {
                    Value::from(value)
                } else {
                    Value::Null
                },
            );
            statuses.insert(
                key.into(),
                Value::from(if value.is_nan() {
                    "undefined"
                } else if value == f64::INFINITY {
                    "pos_inf"
                } else if value == f64::NEG_INFINITY {
                    "neg_inf"
                } else {
                    "finite"
                }),
            );
        }
        values.insert("status".into(), Value::Object(statuses));
        Value::Object(values)
    }
}
impl Serialize for Metrics {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        self.to_json().serialize(serializer)
    }
}

fn sums<T: ToPrimitive + Copy, U: ToPrimitive + Copy>(
    reference: ArrayViewD<'_, T>,
    estimate: ArrayViewD<'_, U>,
) -> Result<(f64, f64, usize)> {
    if reference.is_empty() || reference.shape() != estimate.shape() {
        return Err(Error::InvalidInput(
            "metrics require matching nonempty real shapes".into(),
        ));
    }
    let mut error = 0.0;
    let mut signal = 0.0;
    for (&x, &y) in reference.iter().zip(estimate.iter()) {
        let x = x.to_f64().ok_or_else(|| {
            Error::InvalidInput("reference sample cannot be converted to f64".into())
        })?;
        let y = y.to_f64().ok_or_else(|| {
            Error::InvalidInput("estimate sample cannot be converted to f64".into())
        })?;
        if !x.is_finite() || !y.is_finite() {
            return Err(Error::InvalidInput("metric samples must be finite".into()));
        }
        let delta = x - y;
        error += delta * delta;
        signal += x * x;
    }
    Ok((error, signal, reference.len()))
}

pub fn measure<T: ToPrimitive + Copy, U: ToPrimitive + Copy>(
    reference: ArrayViewD<'_, T>,
    estimate: ArrayViewD<'_, U>,
    data_range: f64,
) -> Result<Metrics> {
    if !data_range.is_finite() || data_range <= 0.0 {
        return Err(Error::InvalidInput(
            "data_range must be positive and finite".into(),
        ));
    }
    let (error, signal, n) = sums(reference, estimate)?;
    let mse = error / (n as f64);
    let rmse = mse.sqrt();
    let snr_linear = signal / error;
    Ok(Metrics {
        mse,
        rmse,
        psnr: 20.0 * (data_range / rmse).log10(),
        snr_db: 10.0 * snr_linear.log10(),
        snr_linear,
        frobenius_error: error.sqrt(),
    })
}
pub fn psnr<T: ToPrimitive + Copy, U: ToPrimitive + Copy>(
    reference: ArrayViewD<'_, T>,
    estimate: ArrayViewD<'_, U>,
    data_range: f64,
) -> Result<f64> {
    Ok(measure(reference, estimate, data_range)?.psnr)
}
pub fn rmse<T: ToPrimitive + Copy, U: ToPrimitive + Copy>(
    reference: ArrayViewD<'_, T>,
    estimate: ArrayViewD<'_, U>,
) -> Result<f64> {
    let (e, _, n) = sums(reference, estimate)?;
    Ok((e / n as f64).sqrt())
}
pub fn frobenius_error<T: ToPrimitive + Copy, U: ToPrimitive + Copy>(
    reference: ArrayViewD<'_, T>,
    estimate: ArrayViewD<'_, U>,
) -> Result<f64> {
    Ok(sums(reference, estimate)?.0.sqrt())
}
pub fn snr<T: ToPrimitive + Copy, U: ToPrimitive + Copy>(
    reference: ArrayViewD<'_, T>,
    estimate: ArrayViewD<'_, U>,
    db: bool,
) -> Result<f64> {
    let (e, s, _) = sums(reference, estimate)?;
    let ratio = s / e;
    Ok(if db { 10.0 * ratio.log10() } else { ratio })
}
