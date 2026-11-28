// SPDX-License-Identifier: MIT OR Apache-2.0
//! Dynamically loaded NVIDIA executor. Construction uploads canonical host
//! filters/factors; numerical bands, thresholds, MAD selection and coefficient
//! arithmetic stay on the retained device stream until explicit extraction.
#[path = "convolution.rs"]
mod convolution;
#[path = "device.rs"]
mod device;
#[path = "fft.rs"]
mod fft;
#[path = "median.rs"]
mod median;
#[path = "pyramid.rs"]
mod pyramid;
#[path = "runtime.rs"]
mod runtime;
use crate::{
    Error, ExecutionOptions, MemoryEstimate, Real, Result, TransformOptions,
    coefficients::DetailBlock, convolution::ConvolutionShape, filters::FilterBank, pyramid::Domain,
};
use convolution::Convolution;
pub use convolution::{convolve, convolve_complex, convolve_separable};
pub use device::CudaArray;
use device::{Arg, Device, add, backend, bytes, memory, product};
use median::MadScratch;
pub use median::estimate_sigma;
use ndarray::{Array3, ArrayView3, Ix3};
pub use pyramid::{CudaPyramid, CudaPyramidPlan};
pub use runtime::{configure_library_paths, diagnostics};
use std::sync::{Arc, Mutex, atomic::Ordering};
#[cfg(test)]
#[path = "tests.rs"]
mod tests;

#[derive(Debug)]
pub struct CudaDetail<T: Real> {
    pub cone: usize,
    pub level: usize,
    pub l2: usize,
    pub l1: usize,
    pub data: CudaArray<T>,
}
/// Resident coefficient ownership is independent of the lifetime of the plan.
/// Copy/fill/weighted-add create new device buffers; they never download bands.
#[derive(Debug)]
pub struct CudaCoefficients<T: Real> {
    pub approximation: CudaArray<T>,
    pub details: Vec<CudaDetail<T>>,
    device: Arc<Device>,
}
impl<T: Real> CudaCoefficients<T> {
    fn byte_count(&self) -> Result<usize> {
        self.details
            .iter()
            .try_fold(self.approximation.buffer.len, |n, d| {
                add(n, d.data.buffer.len)
            })
    }
    pub fn copy(&self) -> Result<Self> {
        let _guard = self.device.guard()?;
        self.device
            .check(self.byte_count()?, "resident coefficient copy")?;
        let approximation = self.approximation.deep_copy()?;
        let mut details = Vec::with_capacity(self.details.len());
        for d in &self.details {
            details.push(CudaDetail {
                cone: d.cone,
                level: d.level,
                l2: d.l2,
                l1: d.l1,
                data: d.data.deep_copy()?,
            });
        }
        Ok(Self {
            approximation,
            details,
            device: self.device.clone(),
        })
    }
    pub fn filled_like(&self, value: T) -> Result<Self> {
        if !value.is_finite() {
            return Err(Error::InvalidInput(
                "coefficient fill must be finite".into(),
            ));
        }
        let _guard = self.device.guard()?;
        self.device
            .check(self.byte_count()?, "resident coefficient fill")?;
        let approximation = CudaArray::zeros(&self.device, self.approximation.shape(), false)?;
        approximation.fill_inplace(value)?;
        let mut details = Vec::with_capacity(self.details.len());
        for d in &self.details {
            let data = CudaArray::zeros(&self.device, d.data.shape(), false)?;
            data.fill_inplace(value)?;
            details.push(CudaDetail {
                cone: d.cone,
                level: d.level,
                l2: d.l2,
                l1: d.l1,
                data,
            });
        }
        Ok(Self {
            approximation,
            details,
            device: self.device.clone(),
        })
    }
    pub fn axpby(&self, other: &Self, alpha: T, beta: T) -> Result<Self> {
        if self.details.len() != other.details.len() || self.device.ordinal != other.device.ordinal
        {
            return Err(Error::Metadata(
                "CUDA coefficient counts/devices differ".into(),
            ));
        }
        if !Arc::ptr_eq(&self.device, &other.device) {
            other.device.sync()?;
        }
        let _guard = self.device.guard()?;
        self.device
            .check(self.byte_count()?, "resident coefficient weighted addition")?;
        let approximation = self
            .approximation
            .axpby_unlocked(&other.approximation, alpha, beta)?;
        let mut details = Vec::with_capacity(self.details.len());
        for d in &self.details {
            let b = other
                .details
                .iter()
                .find(|b| (d.cone, d.level, d.l2, d.l1) == (b.cone, b.level, b.l2, b.l1))
                .ok_or_else(|| Error::Metadata("CUDA coefficient indices differ".into()))?;
            details.push(CudaDetail {
                cone: d.cone,
                level: d.level,
                l2: d.l2,
                l1: d.l1,
                data: d.data.axpby_unlocked(&b.data, alpha, beta)?,
            });
        }
        Ok(Self {
            approximation,
            details,
            device: self.device.clone(),
        })
    }
}
struct Kernel<T: Real> {
    cone: usize,
    l2: usize,
    l1: usize,
    data: CudaArray<T>,
}
struct State<T: Real> {
    convolutions: Vec<Convolution<T>>,
    sums: Vec<CudaArray<T>>,
    cones: Vec<CudaArray<T>>,
    mad: MadScratch<T>,
}
/// f32/f64 NVIDIA implementation of the original finite Cartesian directional
/// transform and rational spectral pyramid. There is no CPU fallback.
pub struct CudaPlan<T: Real> {
    device: Arc<Device>,
    pyramid: CudaPyramidPlan<T>,
    options: TransformOptions,
    filters: Vec<Vec<Kernel<T>>>,
    state: Mutex<State<T>>,
    base_persistent_bytes: usize,
    transient_bytes: usize,
    materialized_bytes: usize,
    coefficient_bytes: usize,
    host_bytes: usize,
}
impl<T: Real> std::fmt::Debug for CudaPlan<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaPlan")
            .field("device", &self.device)
            .field("options", &self.options)
            .finish()
    }
}
impl<T: Real> CudaPlan<T> {
    pub fn new(
        shape: [usize; 3],
        options: &TransformOptions,
        execution: &ExecutionOptions,
        filters: &FilterBank<T>,
    ) -> Result<Self> {
        options.validate()?;
        execution.validate()?;
        if filters.levels.len() != options.levels {
            return Err(Error::InvalidConfig(
                "canonical filter bank level count does not match CUDA plan".into(),
            ));
        }
        let device = Device::new::<T>(execution)?;
        let pyramid = CudaPyramidPlan::with_device(
            device.clone(),
            &shape,
            options.levels,
            options.pyramid_mode,
            None,
            execution,
        )?;
        let shapes = &pyramid.shapes().shape_ladder;
        let mut coefficient_samples = product(shapes.last().unwrap())?;
        let mut filter_bytes = 0usize;
        let mut canonical_peak = 0usize;
        for (level, bank) in filters.levels.iter().enumerate() {
            let directions = options.directions[level];
            let count = directions[0]
                .checked_mul(directions[1])
                .and_then(|n| n.checked_mul(3))
                .ok_or_else(|| Error::Overflow("CUDA direction count".into()))?;
            if bank.kernels.len() != count {
                return Err(Error::InvalidConfig(
                    "canonical filter bank direction count does not match CUDA plan".into(),
                ));
            }
            coefficient_samples =
                add(coefficient_samples, bytes(product(&shapes[level])?, count)?)?;
            for k in &bank.kernels {
                filter_bytes = add(filter_bytes, bytes(k.data.len(), device.width)?)?;
            }
            canonical_peak = canonical_peak.max(bytes(
                bytes(
                    bank.support
                        .checked_pow(3)
                        .ok_or_else(|| Error::Overflow("filter support product".into()))?,
                    add(count, 12)?,
                )?,
                8,
            )?);
        }
        let coefficient_bytes = bytes(coefficient_samples, device.width)?;
        let samples = shapes[..options.levels]
            .iter()
            .try_fold(0usize, |sum, sh| add(sum, product(sh)?))?;
        let maxband = shapes
            .iter()
            .try_fold(0usize, |n, sh| Ok::<_, Error>(n.max(product(sh)?)))?;
        let sum_bytes = bytes(samples, device.width * 2)?;
        let mad_bytes = MadScratch::<T>::required(maxband, device.width)?;
        let approximation_bytes = bytes(product(shapes.last().unwrap())?, device.width)?;
        let transient_bytes = pyramid
            .core
            .transient_bytes
            .max(add(approximation_bytes, pyramid.core.reconstruction_bytes)?);
        let materialized_bytes = pyramid
            .core
            .transient_bytes
            .max(add(coefficient_bytes, bytes(samples, device.width)?)?);
        let canonical_cache = bytes(filter_bytes / device.width, 8)?.min(64 * 1024 * 1024);
        let staging = bytes(product(&shape)?, device.width * 2)?;
        let host_bytes = add(
            add(filter_bytes, canonical_cache)?,
            add(pyramid.core.host_bytes, staging)?,
        )?
        .max(add(filter_bytes, canonical_peak)?);
        crate::error::check_memory(
            host_bytes,
            execution.memory_limit_bytes,
            "CUDA canonical filter/factor construction, bounded host cache, and input/output staging",
        )?;
        let reserve = add(
            add(filter_bytes, sum_bytes)?,
            add(mad_bytes, transient_bytes)?,
        )?;
        device.check(
            reserve,
            "resident filters, ordered sums, calibration scratch, and global pyramid staging",
        )?;
        let _guard = device.guard()?;
        let mut uploaded = Vec::with_capacity(filters.levels.len());
        for bank in &filters.levels {
            let mut kernels = Vec::with_capacity(bank.kernels.len());
            for k in &bank.kernels {
                kernels.push(Kernel {
                    cone: k.cone,
                    l2: k.l2,
                    l1: k.l1,
                    data: CudaArray::upload(&device, k.data.view().into_dyn())?,
                });
            }
            uploaded.push(kernels);
        }
        let mut sums = Vec::with_capacity(options.levels);
        let mut cones = Vec::with_capacity(options.levels);
        for sh in &shapes[..options.levels] {
            sums.push(CudaArray::zeros(&device, sh, false)?);
            cones.push(CudaArray::zeros(&device, sh, false)?);
        }
        let mad = MadScratch::<T>::new(&device, maxband)?;
        let mut convolutions = Vec::with_capacity(options.levels);
        for level in 0..options.levels {
            let current = device.allocated.load(Ordering::Acquire);
            let required = add(current, transient_bytes)?;
            let available = device.budget.checked_sub(required).ok_or_else(|| {
                memory(required, device.budget, "minimum resident CUDA execution")
            })?;
            let limit = available / (options.levels - level);
            convolutions.push(Convolution::new(
                &device,
                &shapes[level],
                &[filters.levels[level].support; 3],
                ConvolutionShape::Same,
                &[true; 3],
                false,
                limit,
            )?);
        }
        let cache_bytes = convolutions
            .iter()
            .try_fold(0usize, |sum, c| add(sum, c.allocated_bytes))?;
        let base_persistent_bytes = device
            .allocated
            .load(Ordering::Acquire)
            .checked_sub(cache_bytes)
            .ok_or_else(|| {
                backend(
                    "memory accounting",
                    "convolution cache exceeds tracked allocation",
                )
            })?;
        drop(_guard);
        Ok(Self {
            device,
            pyramid,
            options: options.clone(),
            filters: uploaded,
            state: Mutex::new(State {
                convolutions,
                sums,
                cones,
                mad,
            }),
            base_persistent_bytes,
            transient_bytes,
            materialized_bytes,
            coefficient_bytes,
            host_bytes,
        })
    }
    /// Loaded numerical backend identity for calibration/cache provenance.
    pub fn numerical_identity(&self) -> String {
        self.device.numerical_identity()
    }
    pub fn estimate_memory(&self, materialize: bool) -> Result<MemoryEstimate> {
        let state = self
            .state
            .lock()
            .map_err(|_| backend("memory estimate", "plan lock poisoned"))?;
        let cache = state
            .convolutions
            .iter()
            .try_fold(0usize, |sum, c| add(sum, c.allocated_bytes))?;
        Ok(MemoryEstimate {
            host_bytes: self.host_bytes,
            device_bytes: add(
                add(self.base_persistent_bytes, cache)?,
                if materialize {
                    self.materialized_bytes
                } else {
                    self.transient_bytes
                },
            )?,
            coefficient_bytes: self.coefficient_bytes,
            padded_shape: self.pyramid.shapes().padded_shape.clone(),
            shape_ladder: self.pyramid.shapes().shape_ladder.clone(),
        })
    }
    // A materialized call can need smaller exact tiles than a streaming call.
    // Replan once at this boundary, never inside a direction loop. Inverse may
    // evict unused convolution caches entirely to make room for its global FFT.
    fn ensure_working(&self, additional: usize, need_convolutions: bool) -> Result<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| backend("memory preflight", "plan lock poisoned"))?;
        if self
            .device
            .check(additional, "resident execution footprint")
            .is_ok()
            && (!need_convolutions || state.convolutions.len() == self.options.levels)
        {
            return Ok(());
        }
        let _guard = self.device.guard()?;
        state.convolutions.clear();
        self.device.check(
            additional,
            "global FFT and required resident bands before convolution tiling",
        )?;
        if !need_convolutions {
            return Ok(());
        }
        for level in 0..self.options.levels {
            let current = self.device.allocated.load(Ordering::Acquire);
            let required = add(current, additional)?;
            let available = self.device.budget.checked_sub(required).ok_or_else(|| {
                memory(
                    required,
                    self.device.budget,
                    "resident arrays leave no exact convolution tile",
                )
            })?;
            state.convolutions.push(Convolution::new(
                &self.device,
                &self.pyramid.shapes().shape_ladder[level],
                &[self.options.filter_sizes[level]; 3],
                ConvolutionShape::Same,
                &[true; 3],
                false,
                available / (self.options.levels - level),
            )?);
        }
        Ok(())
    }
    fn preflight(&self, materialize: bool) -> Result<()> {
        self.ensure_working(
            if materialize {
                self.materialized_bytes
            } else {
                self.transient_bytes
            },
            true,
        )
    }
    fn check_input(&self, input: ArrayView3<T>) -> Result<()> {
        if input.shape() != self.pyramid.shapes().original_shape {
            return Err(Error::InvalidInput(
                "CUDA transform input shape differs from plan".into(),
            ));
        }
        Ok(())
    }
    pub fn forward(&self, input: ArrayView3<T>) -> Result<CudaCoefficients<T>> {
        self.check_input(input)?;
        self.preflight(true)?;
        let pyramid = self.pyramid.decompose(input.into_dyn(), Domain::Spatial)?;
        let mut state = self
            .state
            .lock()
            .map_err(|_| backend("directional plan", "lock poisoned"))?;
        let _guard = self.device.guard()?;
        self.device.check(
            self.coefficient_bytes - pyramid.approximation.buffer.len,
            "materialized directional coefficient storage",
        )?;
        let mut details = Vec::with_capacity(self.filters.iter().map(Vec::len).sum());
        for (level, kernels) in self.filters.iter().enumerate() {
            let start = details.len();
            for k in kernels {
                details.push(CudaDetail {
                    cone: k.cone,
                    level,
                    l2: k.l2,
                    l1: k.l1,
                    data: CudaArray::zeros(
                        &self.device,
                        &self.pyramid.shapes().shape_ladder[level],
                        false,
                    )?,
                });
            }
            let conv = &mut state.convolutions[level];
            conv.invalidate();
            conv.reset_tiles();
            loop {
                conv.prepare_current(&pyramid.details[level])?;
                for (kernel, detail) in kernels.iter().zip(&details[start..]) {
                    conv.apply_current(&kernel.data, &detail.data, false, None)?;
                }
                if !conv.next_tile() {
                    break;
                }
            }
        }
        Ok(CudaCoefficients {
            approximation: pyramid.approximation,
            details,
            device: self.device.clone(),
        })
    }
    fn validate_coefficients(&self, c: &CudaCoefficients<T>) -> Result<()> {
        let expected = self.filters.iter().map(Vec::len).sum::<usize>();
        if c.details.len() != expected
            || c.approximation.shape()
                != self
                    .pyramid
                    .shapes()
                    .shape_ladder
                    .last()
                    .unwrap()
                    .as_slice()
            || c.device.ordinal != self.device.ordinal
        {
            return Err(Error::Metadata(
                "CUDA coefficient shape/count/device mismatch".into(),
            ));
        }
        for (level, kernels) in self.filters.iter().enumerate() {
            for k in kernels {
                let mut found = c
                    .details
                    .iter()
                    .filter(|d| (d.cone, d.level, d.l2, d.l1) == (k.cone, level, k.l2, k.l1));
                let d = found
                    .next()
                    .ok_or_else(|| Error::Metadata("missing CUDA coefficient index".into()))?;
                if found.next().is_some()
                    || d.data.shape() != self.pyramid.shapes().shape_ladder[level]
                    || d.data.complex
                {
                    return Err(Error::Metadata(
                        "duplicate or misshaped CUDA coefficient".into(),
                    ));
                }
            }
        }
        Ok(())
    }
    pub fn inverse(&self, c: &CudaCoefficients<T>) -> Result<Array3<T>> {
        self.validate_coefficients(c)?;
        self.ensure_working(self.pyramid.core.reconstruction_bytes, false)?;
        if !Arc::ptr_eq(&self.device, &c.device) {
            c.device.sync()?;
        }
        let state = self
            .state
            .lock()
            .map_err(|_| backend("directional plan", "lock poisoned"))?;
        {
            let _guard = self.device.guard()?;
            for level in 0..self.options.levels {
                let sum = &state.sums[level];
                let cone_sum = &state.cones[level];
                sum.fill_inplace(T::zero())?;
                for cone in 0..3 {
                    cone_sum.fill_inplace(T::zero())?;
                    let [n2, n1] = self.options.directions[level];
                    for l1 in 0..n1 {
                        for l2 in 0..n2 {
                            let detail = c
                                .details
                                .iter()
                                .find(|d| (d.cone, d.level, d.l2, d.l1) == (cone, level, l2, l1))
                                .ok_or_else(|| Error::Metadata("missing CUDA direction".into()))?;
                            accumulate(&self.device, cone_sum, &detail.data)?;
                        }
                    }
                    accumulate(&self.device, sum, cone_sum)?;
                }
            }
        }
        let output =
            self.pyramid
                .reconstruct_device(&state.sums, &c.approximation, Domain::Spatial)?;
        drop(state);
        output
            .to_host()?
            .into_dimensionality::<Ix3>()
            .map_err(Into::into)
    }
    pub fn upload_coefficients(
        &self,
        approximation: ArrayView3<T>,
        details: &[DetailBlock<T>],
    ) -> Result<CudaCoefficients<T>> {
        if approximation.shape()
            != self
                .pyramid
                .shapes()
                .shape_ladder
                .last()
                .unwrap()
                .as_slice()
            || details.len() != self.filters.iter().map(Vec::len).sum::<usize>()
        {
            return Err(Error::Metadata(
                "host coefficients have the wrong approximation shape or direction count".into(),
            ));
        }
        for (level, kernels) in self.filters.iter().enumerate() {
            for kernel in kernels {
                let mut found = details.iter().filter(|d| {
                    (d.cone, d.level, d.l2, d.l1) == (kernel.cone, level, kernel.l2, kernel.l1)
                });
                let detail = found
                    .next()
                    .ok_or_else(|| Error::Metadata("missing host coefficient direction".into()))?;
                if found.next().is_some()
                    || detail.data.shape() != self.pyramid.shapes().shape_ladder[level]
                {
                    return Err(Error::Metadata(
                        "duplicate or misshaped host coefficient direction".into(),
                    ));
                }
            }
        }
        self.ensure_working(
            add(
                self.coefficient_bytes,
                self.pyramid.core.reconstruction_bytes,
            )?,
            false,
        )?;
        let _guard = self.device.guard()?;
        let approximation = CudaArray::upload(&self.device, approximation.into_dyn())?;
        let mut output = Vec::with_capacity(details.len());
        for d in details {
            output.push(CudaDetail {
                cone: d.cone,
                level: d.level,
                l2: d.l2,
                l1: d.l1,
                data: CudaArray::upload(&self.device, d.data.view().into_dyn())?,
            });
        }
        let c = CudaCoefficients {
            approximation,
            details: output,
            device: self.device.clone(),
        };
        self.validate_coefficients(&c)?;
        Ok(c)
    }
    pub fn calibrate(&self, input: ArrayView3<T>) -> Result<(T, Vec<T>)> {
        self.check_input(input)?;
        self.preflight(false)?;
        let pyramid = self.pyramid.decompose(input.into_dyn(), Domain::Spatial)?;
        let mut state = self
            .state
            .lock()
            .map_err(|_| backend("calibration", "plan lock poisoned"))?;
        let _guard = self.device.guard()?;
        let lowpass = state.mad.mad(&pyramid.approximation)?;
        let mut gains = Vec::with_capacity(self.filters.iter().map(Vec::len).sum());
        // Calibration needs a complete individual band for its exact order
        // statistic, but reuses one existing cone buffer rather than all details.
        let State {
            convolutions,
            cones,
            mad,
            ..
        } = &mut *state;
        for (level, kernels) in self.filters.iter().enumerate() {
            let conv = &mut convolutions[level];
            conv.invalidate();
            for kernel in kernels {
                conv.apply(
                    &pyramid.details[level],
                    &kernel.data,
                    &cones[level],
                    false,
                    None,
                )?;
                gains.push(mad.mad(&cones[level])?);
            }
        }
        Ok((lowpass, gains))
    }
    pub fn denoise(
        &self,
        input: ArrayView3<T>,
        sigma: T,
        multipliers: &[T],
        gains: &[T],
    ) -> Result<Array3<T>> {
        self.check_input(input)?;
        if !sigma.is_finite() || sigma < T::zero() {
            return Err(Error::InvalidInput(
                "sigma must be finite and nonnegative".into(),
            ));
        }
        if sigma == T::zero() {
            crate::noise::validate_samples(input.into_dyn())?;
            return Ok(input.to_owned());
        }
        if multipliers.len() != self.options.levels
            || multipliers.iter().any(|x| !x.is_finite() || *x < T::zero())
            || gains.len() != self.filters.iter().map(Vec::len).sum::<usize>()
            || gains.iter().any(|x| !x.is_finite() || *x < T::zero())
        {
            return Err(Error::InvalidConfig(
                "CUDA threshold multipliers/gains do not match the transform".into(),
            ));
        }
        self.preflight(false)?;
        let pyramid = self.pyramid.decompose(input.into_dyn(), Domain::Spatial)?;
        let mut state = self
            .state
            .lock()
            .map_err(|_| backend("streaming denoiser", "plan lock poisoned"))?;
        {
            let _guard = self.device.guard()?;
            let State {
                convolutions,
                sums,
                cones,
                ..
            } = &mut *state;
            let mut gain_offset = 0;
            for (level, kernels) in self.filters.iter().enumerate() {
                let conv = &mut convolutions[level];
                conv.invalidate();
                sums[level].fill_inplace(T::zero())?;
                conv.reset_tiles();
                loop {
                    conv.prepare_current(&pyramid.details[level])?;
                    for cone in 0..3 {
                        conv.combine_current(&cones[level], &cones[level], 0.0, 0.0)?;
                        for (index, kernel) in
                            kernels.iter().enumerate().filter(|(_, k)| k.cone == cone)
                        {
                            let threshold = multipliers[level] * sigma * gains[gain_offset + index];
                            conv.apply_current(&kernel.data, &cones[level], true, Some(threshold))?;
                        }
                        conv.combine_current(&sums[level], &cones[level], 1.0, 1.0)?;
                    }
                    if !conv.next_tile() {
                        break;
                    }
                }
                gain_offset += kernels.len();
            }
        }
        let approximation = pyramid.approximation;
        drop(pyramid.details);
        let output =
            self.pyramid
                .reconstruct_device(&state.sums, &approximation, Domain::Spatial)?;
        drop(state);
        output
            .to_host()?
            .into_dimensionality::<Ix3>()
            .map_err(Into::into)
    }
    pub fn selected_coefficients(
        &self,
        input: ArrayView3<T>,
        indices: &[(usize, usize, usize, usize)],
    ) -> Result<(Array3<T>, Vec<DetailBlock<T>>)> {
        self.check_input(input)?;
        for &(cone, level, l2, l1) in indices {
            if self
                .filters
                .get(level)
                .and_then(|ks| ks.iter().find(|k| (k.cone, k.l2, k.l1) == (cone, l2, l1)))
                .is_none()
            {
                return Err(Error::InvalidInput(
                    "selected CUDA coefficient index is out of range".into(),
                ));
            }
        }
        let selected_bytes = indices.iter().try_fold(0usize, |sum, &(_, level, _, _)| {
            add(
                sum,
                bytes(
                    product(&self.pyramid.shapes().shape_ladder[level])?,
                    self.device.width,
                )?,
            )
        })?;
        let band_bytes = self
            .pyramid
            .shapes()
            .shape_ladder
            .iter()
            .try_fold(0usize, |sum, sh| {
                add(sum, bytes(product(sh)?, self.device.width)?)
            })?;
        self.ensure_working(
            self.pyramid
                .core
                .transient_bytes
                .max(add(band_bytes, selected_bytes)?),
            true,
        )?;
        let pyramid = self.pyramid.decompose(input.into_dyn(), Domain::Spatial)?;
        let mut output = Vec::with_capacity(indices.len());
        {
            let mut state = self
                .state
                .lock()
                .map_err(|_| backend("selected coefficients", "plan lock poisoned"))?;
            let _guard = self.device.guard()?;
            for &(cone, level, l2, l1) in indices {
                output.push(CudaDetail {
                    cone,
                    level,
                    l2,
                    l1,
                    data: CudaArray::zeros(
                        &self.device,
                        &self.pyramid.shapes().shape_ladder[level],
                        false,
                    )?,
                });
            }
            for level in 0..self.options.levels {
                if !indices.iter().any(|i| i.1 == level) {
                    continue;
                }
                let conv = &mut state.convolutions[level];
                conv.invalidate();
                conv.reset_tiles();
                loop {
                    conv.prepare_current(&pyramid.details[level])?;
                    for detail in output.iter().filter(|d| d.level == level) {
                        let kernel = self.filters[level]
                            .iter()
                            .find(|k| (k.cone, k.l2, k.l1) == (detail.cone, detail.l2, detail.l1))
                            .unwrap();
                        conv.apply_current(&kernel.data, &detail.data, false, None)?;
                    }
                    if !conv.next_tile() {
                        break;
                    }
                }
            }
        }
        let approximation = pyramid
            .approximation
            .to_host()?
            .into_dimensionality::<Ix3>()?;
        let details = output
            .into_iter()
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
        Ok((approximation, details))
    }
    pub fn pyramid_coefficients(
        &self,
        input: ArrayView3<T>,
    ) -> Result<(Vec<Array3<T>>, Array3<T>)> {
        self.check_input(input)?;
        self.preflight(false)?;
        let pyramid = self.pyramid.decompose(input.into_dyn(), Domain::Spatial)?;
        let details = pyramid
            .details
            .iter()
            .map(|d| {
                d.to_host()?
                    .into_dimensionality::<Ix3>()
                    .map_err(Into::into)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((
            details,
            pyramid
                .approximation
                .to_host()?
                .into_dimensionality::<Ix3>()?,
        ))
    }
}
fn accumulate<T: Real>(
    device: &Arc<Device>,
    sum: &CudaArray<T>,
    value: &CudaArray<T>,
) -> Result<()> {
    let n = sum.n()?;
    device.launch(
        "axpby",
        n,
        &[
            Arg::U(sum.ptr()),
            Arg::U(value.ptr()),
            Arg::U(sum.ptr()),
            Arg::U(n as u64),
            Arg::F(1.0),
            Arg::F(1.0),
        ],
    )
}
