// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{
    device::{Arg, Buffer, CudaArray, Device, add, as_bytes, backend, bytes, product},
    fft::{FftLayout, FftNd},
};
use crate::{
    Error, Result,
    options::ExecutionOptions,
    pyramid::{Domain, PyramidMetadata, transition_factor_bytes, transition_levels},
    scalar::Real,
    shape::ShapePlan,
};
use ndarray::{ArrayD, ArrayViewD};
use num_complex::Complex;
use std::sync::{Arc, Mutex};

struct Transition {
    offsets: Buffer,
    factors: Buffer,
    scale: f64,
}
pub(super) struct PyramidEngine<T: Real> {
    pub fft: Vec<FftNd<T>>,
    pub dimensions: Vec<Buffer>,
    original: Buffer,
    transitions: Vec<Transition>,
}
pub(super) struct PyramidCore<T: Real> {
    pub device: Arc<Device>,
    pub metadata: PyramidMetadata,
    pub engine: Mutex<PyramidEngine<T>>,
    pub persistent_bytes: usize,
    pub transient_bytes: usize,
    pub reconstruction_bytes: usize,
    pub host_bytes: usize,
}

/// Generic N-dimensional device-resident pyramid. Fourier bands remain packed
/// internally and are expanded only for explicit full-Fourier extraction.
pub struct CudaPyramid<T: Real> {
    pub metadata: PyramidMetadata,
    pub(super) details: Vec<CudaArray<T>>,
    pub(super) approximation: CudaArray<T>,
    pub(super) core: Arc<PyramidCore<T>>,
}
pub struct CudaPyramidPlan<T: Real> {
    pub(super) core: Arc<PyramidCore<T>>,
}
impl<T: Real> std::fmt::Debug for CudaPyramidPlan<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaPyramidPlan")
            .field("metadata", &self.core.metadata)
            .finish()
    }
}
impl<T: Real> CudaPyramidPlan<T> {
    pub fn new(
        shape: &[usize],
        levels: usize,
        mode: f64,
        transition: Option<&dyn Fn(f64) -> f64>,
        execution: &ExecutionOptions,
    ) -> Result<Self> {
        let device = Device::new::<T>(execution)?;
        Self::with_device(device, shape, levels, mode, transition, execution)
    }
    pub(super) fn with_device(
        device: Arc<Device>,
        shape: &[usize],
        levels: usize,
        mode: f64,
        transition: Option<&dyn Fn(f64) -> f64>,
        execution: &ExecutionOptions,
    ) -> Result<Self> {
        execution.validate()?;
        let shapes = ShapePlan::new(shape, levels, mode)?;
        let factor_bytes = transition_factor_bytes(&shapes, mode)?;
        let mut metadata = PyramidMetadata {
            domain: Domain::Spatial,
            mode,
            shapes,
            transitions: Vec::new(),
        };
        let rank = shape.len();
        let selected = vec![true; rank];
        let mut spatial_sizes = Vec::with_capacity(levels + 1);
        let mut spectral_sizes = Vec::with_capacity(levels + 1);
        for sh in &metadata.shapes.shape_ladder {
            for &n in sh {
                if i32::try_from(n).is_err() {
                    return Err(Error::InvalidConfig(format!(
                        "cuFFT axis {n} exceeds its signed 32-bit dimension limit"
                    )));
                }
            }
            let mut packed = sh.clone();
            let last = packed.len() - 1;
            packed[last] = packed[last] / 2 + 1;
            spectral_sizes.push(bytes(product(&packed)?, device.width * 2)?);
            spatial_sizes.push(bytes(product(sh)?, device.width)?);
        }
        let shape_descriptor_bytes = bytes(bytes(rank, add(levels, 2)?)?, 8)?;
        let host_bytes = add(shape_descriptor_bytes, factor_bytes)?;
        let descriptor_bytes = add(
            shape_descriptor_bytes,
            add(bytes(bytes(add(rank, 1)?, levels)?, 8)?, factor_bytes)?,
        )?;
        let mut persistent = descriptor_bytes;
        // Peaks follow actual buffer lifetimes, rather than an arbitrary FFT
        // multiplier. Fourier output retains packed spectra, not full arrays.
        let original_bytes = bytes(product(shape)?, device.width)?;
        let mut transient = add(original_bytes, add(spatial_sizes[0], spectral_sizes[0])?)?;
        let mut spatial_prefix = 0usize;
        let mut spectral_prefix = 0usize;
        let mut reconstruction_bytes =
            add(spectral_sizes[0], add(spatial_sizes[0], original_bytes)?)?;
        for level in 0..levels {
            let remap = add(bytes(spectral_sizes[level], 2)?, spectral_sizes[level + 1])?;
            transient = transient
                .max(add(spatial_prefix, add(remap, spatial_sizes[level])?)?)
                .max(add(spectral_prefix, remap)?);
            reconstruction_bytes = reconstruction_bytes.max(remap);
            spatial_prefix = add(spatial_prefix, spatial_sizes[level])?;
            spectral_prefix = add(spectral_prefix, spectral_sizes[level])?;
        }
        transient = transient.max(add(
            spatial_prefix,
            add(spectral_sizes[levels], spatial_sizes[levels])?,
        )?);
        device.check(add(persistent,transient)?,"global periodic pyramid arrays/staging before FFT planning (cannot be independently tiled)")?;
        crate::error::check_memory(
            add(host_bytes, bytes(product(shape)?, device.width * 2)?)?,
            execution.memory_limit_bytes,
            "CUDA canonical factors and host input/output staging",
        )?;
        let mut layouts = Vec::with_capacity(levels + 1);
        for sh in &metadata.shapes.shape_ladder {
            let layout = FftLayout::<T>::query(&device, sh, true, &selected)?;
            persistent = add(persistent, layout.required()?)?;
            layouts.push(layout);
        }
        device.check(
            add(persistent, transient)?,
            "global periodic pyramid including queried FFT workspace and pencil scratch",
        )?;
        metadata.transitions = transition_levels(&metadata.shapes, mode, transition)?;
        let _guard = device.guard()?;
        let mut fft = Vec::with_capacity(layouts.len());
        let mut dimensions = Vec::with_capacity(layouts.len());
        for (layout, sh) in layouts.into_iter().zip(&metadata.shapes.shape_ladder) {
            fft.push(layout.allocate()?);
            dimensions.push(device.dimensions(sh)?);
        }
        let original = device.dimensions(shape)?;
        let mut factors = Vec::with_capacity(levels);
        for transition in &metadata.transitions {
            let mut offsets = Vec::with_capacity(rank + 1);
            offsets.push(0u64);
            for axis in &transition.axes {
                offsets.push(
                    offsets
                        .last()
                        .copied()
                        .unwrap()
                        .checked_add(axis.factors.len() as u64)
                        .ok_or_else(|| Error::Overflow("CUDA factor offsets".into()))?,
                );
            }
            let mut uploaded = device.alloc(bytes(*offsets.last().unwrap() as usize, 8)?)?;
            for (axis, range) in transition.axes.iter().zip(offsets.windows(2)) {
                let start = bytes(range[0] as usize, 8)?;
                let end = bytes(range[1] as usize, 8)?;
                let mut target = uploaded.data.slice_mut(start..end);
                device
                    .stream
                    .memcpy_htod(as_bytes(&axis.factors), &mut target)
                    .map_err(|e| backend("canonical axis factor upload", e))?;
            }
            factors.push(Transition {
                offsets: device.upload(as_bytes(&offsets))?,
                factors: uploaded,
                scale: transition.downsampling.powf(-(rank as f64) / 2.0),
            });
        }
        drop(_guard);
        Ok(Self {
            core: Arc::new(PyramidCore {
                device,
                metadata,
                engine: Mutex::new(PyramidEngine {
                    fft,
                    dimensions,
                    original,
                    transitions: factors,
                }),
                persistent_bytes: persistent,
                transient_bytes: transient,
                reconstruction_bytes,
                host_bytes,
            }),
        })
    }
    pub fn shapes(&self) -> &ShapePlan {
        &self.core.metadata.shapes
    }
    pub fn metadata(&self, domain: Domain) -> PyramidMetadata {
        let mut result = self.core.metadata.clone();
        result.domain = domain;
        result
    }
    pub fn estimate_memory(&self, domain: Domain) -> Result<crate::options::MemoryEstimate> {
        let coefficient_bytes =
            self.shapes()
                .shape_ladder
                .iter()
                .try_fold(0usize, |sum, shape| {
                    let mut sh = shape.clone();
                    let width = if domain == Domain::Fourier {
                        let n = sh.len() - 1;
                        sh[n] = sh[n] / 2 + 1;
                        self.core.device.width * 2
                    } else {
                        self.core.device.width
                    };
                    add(sum, bytes(product(&sh)?, width)?)
                })?;
        Ok(crate::options::MemoryEstimate {
            host_bytes: add(
                self.core.host_bytes,
                bytes(
                    product(&self.shapes().original_shape)?,
                    self.core.device.width * 2,
                )?,
            )?,
            device_bytes: add(
                self.core.persistent_bytes,
                self.core
                    .transient_bytes
                    .max(add(coefficient_bytes, self.core.reconstruction_bytes)?),
            )?,
            coefficient_bytes,
            padded_shape: self.shapes().padded_shape.clone(),
            shape_ladder: self.shapes().shape_ladder.clone(),
        })
    }
    pub fn decompose(&self, input: ArrayViewD<T>, domain: Domain) -> Result<CudaPyramid<T>> {
        if input.shape() != self.shapes().original_shape {
            return Err(Error::InvalidInput(
                "CUDA pyramid input does not match planned original shape".into(),
            ));
        }
        let engine = self
            .core
            .engine
            .lock()
            .map_err(|_| backend("pyramid", "plan lock poisoned"))?;
        let _guard = self.core.device.guard()?;
        self.core
            .device
            .check(self.core.transient_bytes, "pyramid execution preflight")?;
        let rank = input.ndim();
        let upload = CudaArray::upload(&self.core.device, input)?;
        let padded = CudaArray::<T>::zeros(&self.core.device, &self.shapes().padded_shape, false)?;
        self.core.device.launch(
            "pad_crop",
            padded.n()?,
            &[
                Arg::U(upload.ptr()),
                Arg::U(padded.ptr()),
                Arg::U(padded.n()? as u64),
                Arg::U(engine.original.ptr()),
                Arg::U(engine.dimensions[0].ptr()),
                Arg::U(rank as u64),
                Arg::U(1),
                Arg::U(1),
            ],
        )?;
        let mut current =
            CudaArray::zeros(&self.core.device, engine.fft[0].spectrum_shape(), true)?;
        engine.fft[0].forward(padded.ptr(), current.ptr())?;
        drop(upload);
        drop(padded);
        let mut details = Vec::with_capacity(self.core.metadata.transitions.len());
        for (level, transition) in engine.transitions.iter().enumerate() {
            let high =
                CudaArray::zeros(&self.core.device, engine.fft[level].spectrum_shape(), true)?;
            let low = CudaArray::zeros(
                &self.core.device,
                engine.fft[level + 1].spectrum_shape(),
                true,
            )?;
            self.core.device.launch(
                "pyramid_split",
                current.n()?,
                &[
                    Arg::U(current.ptr()),
                    Arg::U(high.ptr()),
                    Arg::U(low.ptr()),
                    Arg::U(current.n()? as u64),
                    Arg::U(engine.dimensions[level].ptr()),
                    Arg::U(engine.dimensions[level + 1].ptr()),
                    Arg::U(transition.offsets.ptr()),
                    Arg::U(transition.factors.ptr()),
                    Arg::U(rank as u64),
                    Arg::F(transition.scale),
                ],
            )?;
            if domain == Domain::Spatial {
                let spatial =
                    CudaArray::zeros(&self.core.device, &self.shapes().shape_ladder[level], false)?;
                engine.fft[level].inverse(high.ptr(), spatial.ptr())?;
                details.push(spatial);
            } else {
                details.push(high);
            }
            current = low;
        }
        let last = engine.fft.len() - 1;
        let approximation = if domain == Domain::Spatial {
            let spatial =
                CudaArray::zeros(&self.core.device, &self.shapes().shape_ladder[last], false)?;
            engine.fft[last].inverse(current.ptr(), spatial.ptr())?;
            spatial
        } else {
            current
        };
        Ok(CudaPyramid {
            metadata: self.metadata(domain),
            details,
            approximation,
            core: self.core.clone(),
        })
    }
    pub(super) fn reconstruct_device(
        &self,
        details: &[CudaArray<T>],
        approximation: &CudaArray<T>,
        domain: Domain,
    ) -> Result<CudaArray<T>> {
        let engine = self
            .core
            .engine
            .lock()
            .map_err(|_| backend("pyramid", "plan lock poisoned"))?;
        let _guard = self.core.device.guard()?;
        self.core
            .device
            .check(self.core.reconstruction_bytes, "pyramid reconstruction")?;
        self.reconstruct_unlocked(&engine, details, approximation, domain)
    }
    pub(super) fn reconstruct_unlocked(
        &self,
        engine: &PyramidEngine<T>,
        details: &[CudaArray<T>],
        approximation: &CudaArray<T>,
        domain: Domain,
    ) -> Result<CudaArray<T>> {
        let levels = self.core.metadata.transitions.len();
        if details.len() != levels {
            return Err(Error::Metadata("CUDA pyramid detail count mismatch".into()));
        }
        let expected = if domain == Domain::Spatial {
            self.shapes().shape_ladder[levels].as_slice()
        } else {
            engine.fft[levels].spectrum_shape()
        };
        if approximation.shape() != expected
            || approximation.complex != (domain == Domain::Fourier)
            || approximation.buffer.device.ordinal != self.core.device.ordinal
        {
            return Err(Error::Metadata(
                "CUDA pyramid approximation shape/domain/device mismatch".into(),
            ));
        }
        let mut low = if domain == Domain::Spatial {
            let spectrum =
                CudaArray::zeros(&self.core.device, engine.fft[levels].spectrum_shape(), true)?;
            engine.fft[levels].forward(approximation.ptr(), spectrum.ptr())?;
            spectrum
        } else {
            approximation.deep_copy()?
        };
        for level in (0..levels).rev() {
            let expected = if domain == Domain::Spatial {
                self.shapes().shape_ladder[level].as_slice()
            } else {
                engine.fft[level].spectrum_shape()
            };
            if details[level].shape() != expected
                || !Arc::ptr_eq(&details[level].buffer.device, &self.core.device)
            {
                return Err(Error::Metadata(
                    "CUDA pyramid band shape/context mismatch".into(),
                ));
            }
            let high = if domain == Domain::Spatial {
                let s =
                    CudaArray::zeros(&self.core.device, engine.fft[level].spectrum_shape(), true)?;
                engine.fft[level].forward(details[level].ptr(), s.ptr())?;
                s
            } else {
                details[level].deep_copy()?
            };
            let joined =
                CudaArray::zeros(&self.core.device, engine.fft[level].spectrum_shape(), true)?;
            let transition = &engine.transitions[level];
            self.core.device.launch(
                "pyramid_join",
                joined.n()?,
                &[
                    Arg::U(high.ptr()),
                    Arg::U(low.ptr()),
                    Arg::U(joined.ptr()),
                    Arg::U(joined.n()? as u64),
                    Arg::U(engine.dimensions[level].ptr()),
                    Arg::U(engine.dimensions[level + 1].ptr()),
                    Arg::U(transition.offsets.ptr()),
                    Arg::U(transition.factors.ptr()),
                    Arg::U(self.shapes().original_shape.len() as u64),
                    Arg::F(1.0 / transition.scale),
                ],
            )?;
            low = joined;
        }
        let padded = CudaArray::<T>::zeros(&self.core.device, &self.shapes().padded_shape, false)?;
        engine.fft[0].inverse(low.ptr(), padded.ptr())?;
        let output = CudaArray::zeros(&self.core.device, &self.shapes().original_shape, false)?;
        self.core.device.launch(
            "pad_crop",
            output.n()?,
            &[
                Arg::U(padded.ptr()),
                Arg::U(output.ptr()),
                Arg::U(output.n()? as u64),
                Arg::U(engine.dimensions[0].ptr()),
                Arg::U(engine.original.ptr()),
                Arg::U(self.shapes().original_shape.len() as u64),
                Arg::U(1),
                Arg::U(0),
            ],
        )?;
        Ok(output)
    }
    pub fn reconstruct(&self, pyramid: &CudaPyramid<T>) -> Result<ArrayD<T>> {
        if pyramid.metadata != self.metadata(pyramid.metadata.domain)
            || !Arc::ptr_eq(&pyramid.core, &self.core)
        {
            return Err(Error::Metadata(
                "CUDA pyramid metadata/execution context mismatch".into(),
            ));
        }
        let output = self.reconstruct_device(
            &pyramid.details,
            &pyramid.approximation,
            pyramid.metadata.domain,
        )?;
        output.to_host()
    }
}
impl<T: Real> CudaPyramid<T> {
    fn spatial(&self, band: &CudaArray<T>, level: usize) -> Result<ArrayD<T>> {
        if !band.complex {
            return band.to_host();
        }
        let output = {
            let engine = self
                .core
                .engine
                .lock()
                .map_err(|_| backend("pyramid", "plan lock poisoned"))?;
            let _guard = self.core.device.guard()?;
            let spectrum = band.deep_copy()?;
            let output = CudaArray::zeros(
                &self.core.device,
                &self.metadata.shapes.shape_ladder[level],
                false,
            )?;
            engine.fft[level].inverse(spectrum.ptr(), output.ptr())?;
            output
        };
        output.to_host()
    }
    fn fourier(&self, band: &CudaArray<T>, level: usize) -> Result<ArrayD<Complex<T>>> {
        let output = {
            let engine = self
                .core
                .engine
                .lock()
                .map_err(|_| backend("pyramid", "plan lock poisoned"))?;
            let _guard = self.core.device.guard()?;
            let temporary = if band.complex {
                None
            } else {
                let s =
                    CudaArray::zeros(&self.core.device, engine.fft[level].spectrum_shape(), true)?;
                engine.fft[level].forward(band.ptr(), s.ptr())?;
                Some(s)
            };
            let packed = temporary.as_ref().unwrap_or(band);
            let output = CudaArray::zeros(
                &self.core.device,
                &self.metadata.shapes.shape_ladder[level],
                true,
            )?;
            self.core.device.launch(
                "expand_full",
                output.n()?,
                &[
                    Arg::U(packed.ptr()),
                    Arg::U(output.ptr()),
                    Arg::U(output.n()? as u64),
                    Arg::U(engine.dimensions[level].ptr()),
                    Arg::U(output.shape.len() as u64),
                ],
            )?;
            output
        };
        output.to_host_complex()
    }
    pub fn detail_spatial(&self, level: usize) -> Result<ArrayD<T>> {
        self.spatial(
            self.details
                .get(level)
                .ok_or_else(|| Error::InvalidInput("pyramid level out of range".into()))?,
            level,
        )
    }
    pub fn detail_fourier(&self, level: usize) -> Result<ArrayD<Complex<T>>> {
        self.fourier(
            self.details
                .get(level)
                .ok_or_else(|| Error::InvalidInput("pyramid level out of range".into()))?,
            level,
        )
    }
    pub fn approximation_spatial(&self) -> Result<ArrayD<T>> {
        self.spatial(&self.approximation, self.details.len())
    }
    pub fn approximation_fourier(&self) -> Result<ArrayD<Complex<T>>> {
        self.fourier(&self.approximation, self.details.len())
    }
}
