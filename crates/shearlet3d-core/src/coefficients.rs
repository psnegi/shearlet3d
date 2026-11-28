use crate::error::{checked_bytes, checked_product};
use crate::noise::validate_samples;
use crate::shape::ShapePlan;
use crate::{Error, Real, Result, TransformOptions};
use ndarray::Array3;
#[cfg(cuda_backend)]
use ndarray::Ix3;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

pub const BOUNDARY: &str =
    "pyramid=periodic;directional=zero-linear-same-floor(k/2);padding=terminal-high";
pub const FORMAT_VERSION: u32 = 1;
pub const IMPLEMENTATION_ID: &str = concat!(
    "shearlet3d-",
    env!("CARGO_PKG_VERSION"),
    ";finite-cartesian/v1;pyramid/v1;linear-r2c/v1;rustfft6.4.1;realfft3.5.1;cudarc0.19.10"
);

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransformMetadata {
    pub format_version: u32,
    pub original_shape: [usize; 3],
    pub padded_shape: [usize; 3],
    pub shape_ladder: Vec<Vec<usize>>,
    pub dtype: String,
    pub options: TransformOptions,
    pub fingerprint: String,
    pub backend: String,
    pub boundary: String,
    pub implementation: String,
}
impl TransformMetadata {
    pub fn new<T: Real>(
        shape: [usize; 3],
        options: TransformOptions,
        backend: String,
    ) -> Result<Self> {
        options.validate()?;
        let shapes = ShapePlan::new(&shape, options.levels, options.pyramid_mode)?;
        let mut metadata = Self {
            format_version: FORMAT_VERSION,
            original_shape: shape,
            padded_shape: shapes
                .padded_shape
                .as_slice()
                .try_into()
                .map_err(|_| Error::Metadata("transform must have three axes".into()))?,
            shape_ladder: shapes.shape_ladder,
            dtype: T::DTYPE.into(),
            options,
            fingerprint: String::new(),
            backend,
            boundary: BOUNDARY.into(),
            implementation: IMPLEMENTATION_ID.into(),
        };
        metadata.fingerprint = metadata.compute_fingerprint()?;
        Ok(metadata)
    }
    fn compute_fingerprint(&self) -> Result<String> {
        let encoded = serde_json::to_vec(&(
            self.format_version,
            self.original_shape,
            self.padded_shape,
            &self.shape_ladder,
            &self.dtype,
            &self.options,
            &self.boundary,
            &self.implementation,
        ))?;
        Ok(format!("{:x}", Sha256::digest(encoded)))
    }
    pub fn validate(&self) -> Result<()> {
        if self.format_version != FORMAT_VERSION || self.boundary != BOUNDARY {
            return Err(Error::Metadata(
                "unsupported coefficient format or boundary rules".into(),
            ));
        }
        if self.implementation != IMPLEMENTATION_ID {
            return Err(Error::Metadata("numerical implementation differs; regenerate coefficients/calibration with this build".into()));
        }
        if self.dtype != "float32" && self.dtype != "float64" {
            return Err(Error::Metadata("unsupported coefficient precision".into()));
        }
        self.backend
            .parse::<crate::Backend>()
            .map_err(|error| Error::Metadata(error.to_string()))?;
        self.options.validate()?;
        let shapes = ShapePlan::new(
            &self.original_shape,
            self.options.levels,
            self.options.pyramid_mode,
        )?;
        if self.padded_shape.as_slice() != shapes.padded_shape
            || self.shape_ladder != shapes.shape_ladder
            || self.fingerprint != self.compute_fingerprint()?
        {
            return Err(Error::Metadata(
                "shape ladder or configuration fingerprint is inconsistent".into(),
            ));
        }
        Ok(())
    }
    pub fn matches(&self, other: &Self, backend: bool) -> Result<()> {
        self.validate()?;
        other.validate()?;
        if self.fingerprint != other.fingerprint || (backend && self.backend != other.backend) {
            return Err(Error::Metadata(
                "shape, precision, transform configuration, or numerical backend does not match"
                    .into(),
            ));
        }
        Ok(())
    }
}

pub(crate) fn coefficient_storage_bytes<T: Real>(
    shape_ladder: &[Vec<usize>],
    directions: &[[usize; 2]],
) -> Result<usize> {
    let (approximation, details) = shape_ladder
        .split_last()
        .ok_or_else(|| Error::Metadata("coefficient shape ladder is empty".into()))?;
    if details.len() != directions.len() {
        return Err(Error::Metadata(
            "coefficient shape ladder does not match direction levels".into(),
        ));
    }
    let mut samples = checked_product(approximation)?;
    for (shape, &[n2, n1]) in details.iter().zip(directions) {
        let count = n2
            .checked_mul(n1)
            .and_then(|n| n.checked_mul(3))
            .ok_or_else(|| Error::Overflow("coefficient direction count".into()))?;
        let block = checked_product(shape)?
            .checked_mul(count)
            .ok_or_else(|| Error::Overflow("coefficient samples".into()))?;
        samples = samples
            .checked_add(block)
            .ok_or_else(|| Error::Overflow("all coefficients".into()))?;
    }
    checked_bytes(samples, std::mem::size_of::<T>())
}

#[derive(Clone, Debug)]
pub struct DetailBlock<T: Real> {
    pub cone: usize,
    pub level: usize,
    pub l2: usize,
    pub l1: usize,
    pub data: Array3<T>,
}

pub enum CoefficientStorage<T: Real> {
    Cpu {
        approximation: Array3<T>,
        details: Vec<DetailBlock<T>>,
    },
    #[cfg(cuda_backend)]
    Cuda(crate::backend::cuda::CudaCoefficients<T>),
}
pub struct Coefficients<T: Real> {
    pub metadata: TransformMetadata,
    pub storage: CoefficientStorage<T>,
}
impl<T: Real> Coefficients<T> {
    pub fn metadata(&self) -> &TransformMetadata {
        &self.metadata
    }
    pub fn cpu_parts(&self) -> Result<(&Array3<T>, &[DetailBlock<T>])> {
        match &self.storage {
            CoefficientStorage::Cpu {
                approximation,
                details,
            } => Ok((approximation, details)),
            #[cfg(cuda_backend)]
            CoefficientStorage::Cuda(_) => Err(Error::Backend(
                "device coefficients require explicit to_host() before borrowing CPU bands".into(),
            )),
        }
    }
    pub fn detail_ref(
        &self,
        cone: usize,
        level: usize,
        l2: usize,
        l1: usize,
    ) -> Result<&Array3<T>> {
        let (_, details) = self.cpu_parts()?;
        details
            .iter()
            .find(|d| (d.cone, d.level, d.l2, d.l1) == (cone, level, l2, l1))
            .map(|d| &d.data)
            .ok_or_else(|| Error::InvalidInput("detail index is out of range".into()))
    }
    pub fn detail(&self, cone: usize, level: usize, l2: usize, l1: usize) -> Result<Array3<T>> {
        match &self.storage {
            CoefficientStorage::Cpu { .. } => Ok(self.detail_ref(cone, level, l2, l1)?.clone()),
            #[cfg(cuda_backend)]
            CoefficientStorage::Cuda(c) => c
                .details
                .iter()
                .find(|d| (d.cone, d.level, d.l2, d.l1) == (cone, level, l2, l1))
                .ok_or_else(|| Error::InvalidInput("detail index is out of range".into()))?
                .data
                .to_host()?
                .into_dimensionality::<Ix3>()
                .map_err(Into::into),
        }
    }
    pub fn approximation(&self) -> Result<Array3<T>> {
        match &self.storage {
            CoefficientStorage::Cpu { approximation, .. } => Ok(approximation.clone()),
            #[cfg(cuda_backend)]
            CoefficientStorage::Cuda(c) => {
                Ok(c.approximation.to_host()?.into_dimensionality::<Ix3>()?)
            }
        }
    }
    pub fn validate(&self) -> Result<()> {
        self.metadata.validate()?;
        if self.metadata.dtype != T::DTYPE {
            return Err(Error::Metadata(
                "coefficient precision does not match storage".into(),
            ));
        }
        match &self.storage {
            CoefficientStorage::Cpu {
                approximation,
                details,
            } => {
                if self.metadata.backend != "cpu" {
                    return Err(Error::Metadata(
                        "CPU coefficient storage has a non-CPU device identity".into(),
                    ));
                }
                let expected =
                    self.metadata
                        .options
                        .directions
                        .iter()
                        .try_fold(0usize, |sum, &[a, b]| {
                            a.checked_mul(b)
                                .and_then(|v| v.checked_mul(3))
                                .and_then(|v| sum.checked_add(v))
                                .ok_or_else(|| Error::Overflow("coefficient block count".into()))
                        })?;
                if details.len() != expected
                    || approximation.shape()
                        != self.metadata.shape_ladder.last().unwrap().as_slice()
                {
                    return Err(Error::Metadata(
                        "wrong coefficient count or approximation shape".into(),
                    ));
                }
                validate_samples(approximation.view().into_dyn())?;
                let mut seen = HashSet::with_capacity(details.len());
                for d in details {
                    let Some(&[n2, n1]) = self.metadata.options.directions.get(d.level) else {
                        return Err(Error::Metadata("detail level out of range".into()));
                    };
                    if d.cone >= 3
                        || d.l2 >= n2
                        || d.l1 >= n1
                        || !seen.insert((d.cone, d.level, d.l2, d.l1))
                        || d.data.shape() != self.metadata.shape_ladder[d.level].as_slice()
                    {
                        return Err(Error::Metadata(
                            "invalid, duplicate, or misshaped detail block".into(),
                        ));
                    }
                    validate_samples(d.data.view().into_dyn())?;
                }
            }
            #[cfg(cuda_backend)]
            CoefficientStorage::Cuda(c) => {
                let expected = self
                    .metadata
                    .options
                    .directions
                    .iter()
                    .map(|d| 3 * d[0] * d[1])
                    .sum::<usize>();
                if c.details.len() != expected {
                    return Err(Error::Metadata("wrong device coefficient count".into()));
                }
            }
        }
        Ok(())
    }
    pub fn copy(&self) -> Result<Self> {
        self.validate()?;
        let storage = match &self.storage {
            CoefficientStorage::Cpu {
                approximation,
                details,
            } => CoefficientStorage::Cpu {
                approximation: approximation.clone(),
                details: details.clone(),
            },
            #[cfg(cuda_backend)]
            CoefficientStorage::Cuda(c) => CoefficientStorage::Cuda(c.copy()?),
        };
        Ok(Self {
            metadata: self.metadata.clone(),
            storage,
        })
    }
    pub fn filled_like(&self, value: T) -> Result<Self> {
        if !value.is_finite() {
            return Err(Error::InvalidInput(
                "coefficient fill must be finite".into(),
            ));
        }
        self.validate()?;
        let storage = match &self.storage {
            CoefficientStorage::Cpu {
                approximation,
                details,
            } => CoefficientStorage::Cpu {
                approximation: Array3::from_elem(approximation.raw_dim(), value),
                details: details
                    .iter()
                    .map(|d| DetailBlock {
                        cone: d.cone,
                        level: d.level,
                        l2: d.l2,
                        l1: d.l1,
                        data: Array3::from_elem(d.data.raw_dim(), value),
                    })
                    .collect(),
            },
            #[cfg(cuda_backend)]
            CoefficientStorage::Cuda(c) => CoefficientStorage::Cuda(c.filled_like(value)?),
        };
        Ok(Self {
            metadata: self.metadata.clone(),
            storage,
        })
    }
    pub fn axpby(&self, other: &Self, alpha: T, beta: T) -> Result<Self> {
        if !alpha.is_finite() || !beta.is_finite() {
            return Err(Error::InvalidInput(
                "coefficient weights must be finite".into(),
            ));
        }
        self.validate()?;
        other.validate()?;
        self.metadata.matches(&other.metadata, true)?;
        let storage = match (&self.storage, &other.storage) {
            (
                CoefficientStorage::Cpu {
                    approximation: a,
                    details: ad,
                },
                CoefficientStorage::Cpu {
                    approximation: b,
                    details: bd,
                },
            ) => {
                let mut approximation = a.clone();
                for (out, &b) in approximation.iter_mut().zip(b.iter()) {
                    *out = alpha * (*out) + beta * b;
                }
                let mut details = Vec::with_capacity(ad.len());
                for a in ad {
                    let b = bd
                        .iter()
                        .find(|b| (a.cone, a.level, a.l2, a.l1) == (b.cone, b.level, b.l2, b.l1))
                        .ok_or_else(|| Error::Metadata("detail coordinates differ".into()))?;
                    let mut data = a.data.clone();
                    for (out, &b) in data.iter_mut().zip(b.data.iter()) {
                        *out = alpha * (*out) + beta * b;
                    }
                    details.push(DetailBlock {
                        cone: a.cone,
                        level: a.level,
                        l2: a.l2,
                        l1: a.l1,
                        data,
                    });
                }
                CoefficientStorage::Cpu {
                    approximation,
                    details,
                }
            }
            #[cfg(cuda_backend)]
            (CoefficientStorage::Cuda(a), CoefficientStorage::Cuda(b)) => {
                CoefficientStorage::Cuda(a.axpby(b, alpha, beta)?)
            }
            #[cfg(cuda_backend)]
            _ => return Err(Error::Metadata("coefficient storage devices differ".into())),
        };
        let result = Self {
            metadata: self.metadata.clone(),
            storage,
        };
        result.validate()?;
        Ok(result)
    }
    pub fn to_host(&self) -> Result<Self> {
        match &self.storage {
            CoefficientStorage::Cpu { .. } => self.copy(),
            #[cfg(cuda_backend)]
            CoefficientStorage::Cuda(c) => {
                let approximation = c.approximation.to_host()?.into_dimensionality::<Ix3>()?;
                let details = c
                    .details
                    .iter()
                    .map(|d| {
                        Ok(DetailBlock {
                            cone: d.cone,
                            level: d.level,
                            l2: d.l2,
                            l1: d.l1,
                            data: d.data.to_host()?.into_dimensionality::<Ix3>()?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let mut metadata = self.metadata.clone();
                metadata.backend = "cpu".into();
                Ok(Self {
                    metadata,
                    storage: CoefficientStorage::Cpu {
                        approximation,
                        details,
                    },
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_bytes_count_every_direction_and_final_approximation() {
        let shapes = vec![vec![6, 8, 4], vec![4, 4, 2], vec![2, 2, 1]];
        let directions = [[2, 3], [4, 2]];
        let samples = 6 * 8 * 4 * 3 * 2 * 3 + 4 * 4 * 2 * 3 * 4 * 2 + 2 * 2;
        assert_eq!(
            coefficient_storage_bytes::<f32>(&shapes, &directions).unwrap(),
            samples * 4
        );
        assert_eq!(
            coefficient_storage_bytes::<f64>(&shapes, &directions).unwrap(),
            samples * 8
        );
    }

    #[test]
    fn storage_bytes_reject_mismatched_ladders_and_checked_overflows() {
        assert!(matches!(
            coefficient_storage_bytes::<f64>(&[], &[]),
            Err(Error::Metadata(_))
        ));
        assert!(matches!(
            coefficient_storage_bytes::<f64>(&[vec![1, 1, 1]], &[[2, 2]]),
            Err(Error::Metadata(_))
        ));
        assert!(matches!(
            coefficient_storage_bytes::<f64>(&[vec![usize::MAX]], &[]),
            Err(Error::Overflow(_))
        ));
        assert!(matches!(
            coefficient_storage_bytes::<f64>(&[vec![1], vec![1]], &[[usize::MAX, 2]]),
            Err(Error::Overflow(_))
        ));
        assert!(matches!(
            coefficient_storage_bytes::<f64>(&[vec![usize::MAX / 3], vec![1]], &[[1, 1]]),
            Err(Error::Overflow(_))
        ));
    }
}
