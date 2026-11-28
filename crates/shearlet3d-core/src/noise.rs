//! Stable setup noise and sym4 highpass MAD noise estimation.
//! Symlet coefficients/phase are independently checked against PyWavelets (MIT).
use crate::TransformMetadata;
use crate::error::{checked_bytes, checked_product};
use crate::{Backend, Error, ExecutionOptions, Real, Result, scalar::cast};
use ndarray::{Array3, ArrayD, ArrayViewD, IxDyn};
use rand::{SeedableRng, distr::Distribution};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Gain<T> {
    pub cone: usize,
    pub level: usize,
    pub l2: usize,
    pub l1: usize,
    pub value: T,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NoiseCalibration<T> {
    pub metadata: TransformMetadata,
    pub gains: Vec<Gain<T>>,
    pub lowpass_gain: T,
    pub noise_hash: String,
    pub origin: String,
    pub seed: Option<u64>,
    pub stream: Option<u64>,
}
impl<T: Real> NoiseCalibration<T> {
    pub fn validate(&self, metadata: &TransformMetadata) -> Result<()> {
        metadata.matches(&self.metadata, true)?;
        if self.metadata.dtype != T::DTYPE
            || !self.lowpass_gain.is_finite()
            || self.lowpass_gain < T::zero()
        {
            return Err(Error::Metadata(
                "calibration precision or lowpass gain is invalid".into(),
            ));
        }
        let expected = metadata
            .options
            .directions
            .iter()
            .try_fold(0usize, |n, d| {
                d[0].checked_mul(d[1])
                    .and_then(|v| v.checked_mul(3))
                    .and_then(|v| n.checked_add(v))
                    .ok_or_else(|| Error::Overflow("calibration gain count".into()))
            })?;
        if self.gains.len() != expected {
            return Err(Error::Metadata(
                "calibration gain count differs from the plan".into(),
            ));
        }
        let mut seen = std::collections::HashSet::with_capacity(expected);
        for g in &self.gains {
            let Some(&[n2, n1]) = metadata.options.directions.get(g.level) else {
                return Err(Error::Metadata("calibration level out of range".into()));
            };
            if g.cone >= 3
                || g.l2 >= n2
                || g.l1 >= n1
                || !g.value.is_finite()
                || g.value < T::zero()
                || !seen.insert((g.cone, g.level, g.l2, g.l1))
            {
                return Err(Error::Metadata(
                    "calibration contains invalid or duplicate gains".into(),
                ));
            }
        }
        if self.noise_hash.is_empty() || self.origin.is_empty() {
            return Err(Error::Metadata(
                "calibration lacks noise identity or origin".into(),
            ));
        }
        Ok(())
    }
    pub fn gain(&self, cone: usize, level: usize, l2: usize, l1: usize) -> Result<T> {
        self.gains
            .iter()
            .find(|g| (g.cone, g.level, g.l2, g.l1) == (cone, level, l2, l1))
            .map(|g| g.value)
            .ok_or_else(|| Error::Metadata("calibration gain is missing".into()))
    }
}
use rand_distr::StandardNormal;
use sha2::{Digest, Sha256};

pub const GENERATOR: &str =
    "rand_chacha-0.9/ChaCha8;rand_distr-0.5/StandardNormal;f64-cast;linear-C";
pub const CALIBRATION_REVISION: &str = "centered-mad-0.6745/terminal-padding/v1";

pub fn normal_noise<T: Real>(shape: [usize; 3], seed: u64, stream: u64) -> Result<Array3<T>> {
    let n = checked_product(&shape)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(stream);
    let mut data = allocate(n)?;
    for value in &mut data {
        let z: f64 = StandardNormal.sample(&mut rng);
        *value = cast(z);
    }
    Ok(Array3::from_shape_vec(shape, data)?)
}

pub fn hash_tensor<T: Real>(input: ArrayViewD<'_, T>) -> String {
    let mut hash = Sha256::new();
    hash.update(T::DTYPE.as_bytes());
    for &axis in input.shape() {
        hash.update((axis as u64).to_le_bytes());
    }
    for &value in input.iter() {
        if T::DTYPE == "float32" {
            hash.update(value.to_f32().unwrap().to_le_bytes());
        } else {
            hash.update(value.to_f64().unwrap().to_le_bytes());
        }
    }
    format!("{:x}", hash.finalize())
}

pub fn validate_samples<T: Real>(input: ArrayViewD<'_, T>) -> Result<()> {
    checked_product(input.shape())?;
    if input.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidInput("samples must all be finite".into()));
    }
    Ok(())
}

fn allocate<T: Real>(n: usize) -> Result<Vec<T>> {
    let required = checked_bytes(n, std::mem::size_of::<T>())?;
    let mut data = Vec::new();
    data.try_reserve_exact(n).map_err(|_| Error::Memory {
        required,
        available: 0,
        context: "noise workspace allocation".into(),
    })?;
    data.resize(n, T::zero());
    Ok(data)
}

fn median_in_place<T: Real>(values: &mut [T]) -> T {
    let n = values.len();
    let middle = n / 2;
    let (left, hi, _) = values.select_nth_unstable_by(middle, |a, b| a.partial_cmp(b).unwrap());
    if n % 2 == 1 {
        *hi
    } else {
        let lo = left
            .iter()
            .copied()
            .fold(T::neg_infinity(), |a, b| a.max(b));
        // Halving before addition avoids overflow for large, finite observations.
        lo / cast(2.0) + *hi / cast(2.0)
    }
}

pub fn mad<T: Real>(input: ArrayViewD<'_, T>) -> Result<T> {
    checked_product(input.shape())?;
    let mut values = allocate(input.len())?;
    for (out, &value) in values.iter_mut().zip(input.iter()) {
        *out = value;
    }
    mad_in_place(&mut values)
}

/// Consume scratch values while calculating exact median-centered MAD.
pub fn mad_in_place<T: Real>(values: &mut [T]) -> Result<T> {
    if values.is_empty() || values.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidInput(
            "MAD requires nonempty finite samples".into(),
        ));
    }
    let center = median_in_place(values);
    for value in values.iter_mut() {
        *value = (*value - center).abs();
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidInput(
            "MAD overflow for the supplied sample range".into(),
        ));
    }
    Ok(median_in_place(values) / cast(0.6745))
}

pub fn sym4_details<T: Real>(input: ArrayViewD<'_, T>) -> Result<ArrayD<T>> {
    validate_samples(input.view())?;
    if input.shape().iter().all(|&n| n == 1) {
        return Err(Error::InvalidInput(
            "a single sample cannot identify noise; provide sigma explicitly".into(),
        ));
    }
    let r = [
        0.032223100604042702,
        -0.012603967262037833,
        -0.099219543576847216,
        0.29785779560527736,
        0.80373875180591614,
        0.49761866763201545,
        -0.02963552764599851,
        -0.075765714789273325,
    ];
    let h: [T; 8] = std::array::from_fn(|j| cast(if (7 - j) % 2 == 0 { r[j] } else { -r[j] }));
    let mut shape = input.shape().to_vec();
    let mut current = allocate(input.len())?;
    for (dst, &src) in current.iter_mut().zip(input.iter()) {
        *dst = src;
    }
    for axis in 0..shape.len() {
        let n = shape[axis];
        if n == 1 {
            continue;
        }
        let out_n = n
            .checked_add(7)
            .ok_or_else(|| Error::Overflow("sym4 axis length".into()))?
            / 2;
        let stride = shape[axis + 1..].iter().product::<usize>();
        let outer = current.len() / (n * stride);
        let out_len = outer
            .checked_mul(out_n)
            .and_then(|v| v.checked_mul(stride))
            .ok_or_else(|| Error::Overflow("sym4 output shape".into()))?;
        let mut next = allocate(out_len)?;
        let period = (n as i128) * 2;
        for block in 0..outer {
            for k in 0..out_n {
                for inner in 0..stride {
                    let mut sum = T::zero();
                    for (j, &weight) in h.iter().enumerate() {
                        let u = (2 * (k as i128) + 1 - j as i128).rem_euclid(period);
                        let reflected = if u < n as i128 { u } else { period - 1 - u } as usize;
                        sum = sum + weight * current[(block * n + reflected) * stride + inner];
                    }
                    next[(block * out_n + k) * stride + inner] = sum;
                }
            }
        }
        shape[axis] = out_n;
        current = next;
    }
    Ok(ArrayD::from_shape_vec(IxDyn(&shape), current)?)
}

pub fn estimate_sigma<T: Real>(input: ArrayViewD<'_, T>) -> Result<T> {
    let mut details = sym4_details(input)?;
    mad_in_place(
        details
            .as_slice_mut()
            .ok_or_else(|| Error::Backend("sym4 detail workspace is not contiguous".into()))?,
    )
}

pub fn estimate_sigma_with_execution<T: Real>(
    input: ArrayViewD<'_, T>,
    execution: &ExecutionOptions,
) -> Result<T> {
    execution.validate()?;
    match execution.backend {
        Backend::Cpu => estimate_sigma(input),
        Backend::Cuda(_) => {
            #[cfg(cuda_backend)]
            {
                crate::backend::cuda::estimate_sigma(input, execution)
            }
            #[cfg(not(cuda_backend))]
            {
                Err(Error::Backend("this build has no CUDA executor; install a CUDA-capable build or request backend=cpu".into()))
            }
        }
    }
}
