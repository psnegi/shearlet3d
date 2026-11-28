//! Cartesian complementary spectral pyramid, implemented from its analysis/synthesis equations.
use crate::error::{
    Error, Result, check_memory, checked_bytes, checked_product, effective_host_limit,
};
use crate::fft::{FftEngine, expand_hermitian};
use crate::options::{Backend, ExecutionOptions};
use crate::scalar::{Real, cast};
use crate::shape::{ShapePlan, filled, reserve, validate_mode};
use ndarray::{ArrayD, ArrayViewD, IxDyn};
use num_complex::Complex;
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Domain {
    Spatial,
    Fourier,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AxisTransition {
    pub cutoff_start: usize,
    pub cutoff_end: usize,
    /// Actual sqrt(theta) samples indexed by absolute frequency, including the endpoint.
    pub factors: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LevelTransition {
    pub input_shape: Vec<usize>,
    pub output_shape: Vec<usize>,
    pub downsampling: f64,
    pub cutoff: f64,
    pub transition_width: f64,
    pub axes: Vec<AxisTransition>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PyramidMetadata {
    pub domain: Domain,
    pub mode: f64,
    pub shapes: ShapePlan,
    pub transitions: Vec<LevelTransition>,
}

enum Bands<T: Real> {
    Spatial {
        details: Vec<ArrayD<T>>,
        approximation: ArrayD<T>,
    },
    Fourier {
        details: Vec<ArrayD<Complex<T>>>,
        approximation: ArrayD<Complex<T>>,
    },
}

pub struct Pyramid<T: Real> {
    pub metadata: PyramidMetadata,
    bands: Bands<T>,
    fft: Arc<Mutex<FftEngine<T>>>,
}

impl<T: Real> Pyramid<T> {
    pub fn into_spatial(self) -> Result<(Vec<ArrayD<T>>, ArrayD<T>)> {
        match self.bands {
            Bands::Spatial {
                details,
                approximation,
            } => Ok((details, approximation)),
            _ => Err(domain_error()),
        }
    }

    pub fn spatial_details(&self) -> Result<&[ArrayD<T>]> {
        match &self.bands {
            Bands::Spatial { details, .. } => Ok(details),
            _ => Err(domain_error()),
        }
    }
    pub fn spatial_details_mut(&mut self) -> Result<&mut [ArrayD<T>]> {
        match &mut self.bands {
            Bands::Spatial { details, .. } => Ok(details),
            _ => Err(domain_error()),
        }
    }
    pub fn spatial_approximation(&self) -> Result<&ArrayD<T>> {
        match &self.bands {
            Bands::Spatial { approximation, .. } => Ok(approximation),
            _ => Err(domain_error()),
        }
    }
    pub fn replace_spatial_approximation(&mut self, value: ArrayD<T>) -> Result<()> {
        let expected = self
            .metadata
            .shapes
            .shape_ladder
            .last()
            .ok_or_else(|| Error::Metadata("missing shape ladder".into()))?;
        if value.shape() != expected {
            return Err(Error::Metadata(
                "replacement approximation has wrong full shape".into(),
            ));
        }
        match &mut self.bands {
            Bands::Spatial { approximation, .. } => {
                *approximation = value;
                Ok(())
            }
            _ => Err(domain_error()),
        }
    }
    pub fn detail_spatial(&self, level: usize) -> Result<ArrayD<T>> {
        match &self.bands {
            Bands::Spatial { details, .. } => {
                copy_real(details.get(level).ok_or_else(level_error)?.view())
            }
            Bands::Fourier { details, .. } => {
                let band = details.get(level).ok_or_else(level_error)?;
                let shape = self
                    .metadata
                    .shapes
                    .shape_ladder
                    .get(level)
                    .ok_or_else(level_error)?;
                self.fft
                    .lock()
                    .map_err(|_| fft_lock_error())?
                    .inverse_real(band.view(), shape)
            }
        }
    }
    pub fn approximation_spatial(&self) -> Result<ArrayD<T>> {
        match &self.bands {
            Bands::Spatial { approximation, .. } => copy_real(approximation.view()),
            Bands::Fourier { approximation, .. } => {
                let shape = self
                    .metadata
                    .shapes
                    .shape_ladder
                    .last()
                    .ok_or_else(|| Error::Metadata("missing shape ladder".into()))?;
                self.fft
                    .lock()
                    .map_err(|_| fft_lock_error())?
                    .inverse_real(approximation.view(), shape)
            }
        }
    }
    pub fn detail_fourier(&self, level: usize) -> Result<ArrayD<Complex<T>>> {
        match &self.bands {
            Bands::Spatial { details, .. } => self
                .fft
                .lock()
                .map_err(|_| fft_lock_error())?
                .forward_full(details.get(level).ok_or_else(level_error)?.view()),
            Bands::Fourier { details, .. } => expand_hermitian(
                details.get(level).ok_or_else(level_error)?.view(),
                self.metadata
                    .shapes
                    .shape_ladder
                    .get(level)
                    .ok_or_else(level_error)?,
            ),
        }
    }
    pub fn approximation_fourier(&self) -> Result<ArrayD<Complex<T>>> {
        match &self.bands {
            Bands::Spatial { approximation, .. } => self
                .fft
                .lock()
                .map_err(|_| fft_lock_error())?
                .forward_full(approximation.view()),
            Bands::Fourier { approximation, .. } => expand_hermitian(
                approximation.view(),
                self.metadata
                    .shapes
                    .shape_ladder
                    .last()
                    .ok_or_else(|| Error::Metadata("missing shape ladder".into()))?,
            ),
        }
    }
}

fn domain_error() -> Error {
    Error::InvalidInput(
        "spatial mutable access is unavailable for Fourier-domain pyramid bands".into(),
    )
}
fn level_error() -> Error {
    Error::InvalidInput("pyramid detail level out of range (levels are zero-based)".into())
}
fn fft_lock_error() -> Error {
    Error::Backend("pyramid FFT mutex poisoned".into())
}

pub struct PyramidPlan<T: Real> {
    shapes: ShapePlan,
    mode: f64,
    transitions: Vec<LevelTransition>,
    execution: ExecutionOptions,
    memory: PyramidMemory,
    fft: Arc<Mutex<FftEngine<T>>>,
}

impl<T: Real> PyramidPlan<T> {
    pub fn new(
        shape: &[usize],
        levels: usize,
        mode: f64,
        transition: Option<&dyn Fn(f64) -> f64>,
        execution: ExecutionOptions,
    ) -> Result<Self> {
        if execution.backend != Backend::Cpu {
            return Err(Error::Backend(
                "CPU PyramidPlan cannot execute CUDA; use the explicit CUDA pyramid executor"
                    .into(),
            ));
        }
        let shapes = ShapePlan::new(shape, levels, mode)?;
        // Check the known volume buffers before asking opaque FFT planners to allocate.
        let mut memory = buffer_memory::<T>(&shapes, mode)?;
        check_memory(
            memory.peak_bytes,
            effective_host_limit(execution.memory_limit_bytes),
            "padded spectral pyramid buffers",
        )?;
        let mut fft = FftEngine::new(execution.threads)?;
        let workspace =
            fft.real_workspace_bytes_for_shapes(shapes.shape_ladder.iter().map(Vec::as_slice))?;
        memory.peak_bytes = memory_add(memory.peak_bytes, workspace)?;
        memory.retained_bytes = memory_add(memory.retained_bytes, workspace)?;
        check_memory(
            memory.peak_bytes,
            effective_host_limit(execution.memory_limit_bytes),
            "padded spectral pyramid workspace",
        )?;
        let transitions = transition_levels(&shapes, mode, transition)?;
        Ok(Self {
            shapes,
            mode,
            transitions,
            execution,
            memory,
            fft: Arc::new(Mutex::new(fft)),
        })
    }

    pub fn shapes(&self) -> &ShapePlan {
        &self.shapes
    }
    pub fn memory_bytes(&self) -> usize {
        self.memory.peak_bytes
    }
    pub(crate) fn memory_accounting(&self) -> &PyramidMemory {
        &self.memory
    }
    pub fn transitions(&self) -> &[LevelTransition] {
        &self.transitions
    }
    pub fn metadata(&self, domain: Domain) -> PyramidMetadata {
        PyramidMetadata {
            domain,
            mode: self.mode,
            shapes: self.shapes.clone(),
            transitions: self.transitions.clone(),
        }
    }

    /// Assemble existing spatial bands without performing a dummy decomposition.
    pub fn from_spatial(
        &self,
        details: Vec<ArrayD<T>>,
        approximation: ArrayD<T>,
    ) -> Result<Pyramid<T>> {
        if details.len() != self.transitions.len() {
            return Err(Error::Metadata(
                "pyramid detail count differs from level count".into(),
            ));
        }
        for (detail, transition) in details.iter().zip(&self.transitions) {
            validate_band_shape(detail.shape(), &transition.input_shape)?;
        }
        validate_band_shape(
            approximation.shape(),
            self.shapes.shape_ladder.last().unwrap(),
        )?;
        Ok(Pyramid {
            metadata: self.metadata(Domain::Spatial),
            bands: Bands::Spatial {
                details,
                approximation,
            },
            fft: self.fft.clone(),
        })
    }

    pub fn decompose(&self, input: ArrayViewD<'_, T>, domain: Domain) -> Result<Pyramid<T>> {
        if input.shape() != self.shapes.original_shape {
            return Err(Error::InvalidInput(
                "input shape differs from pyramid plan".into(),
            ));
        }
        check_memory(
            self.memory.peak_bytes,
            effective_host_limit(self.execution.memory_limit_bytes),
            "padded spectral pyramid workspace",
        )?;
        let mut fft = self.fft.lock().map_err(|_| fft_lock_error())?;
        let mut lowpass = if self.shapes.original_shape == self.shapes.padded_shape {
            fft.forward_real(input)?
        } else {
            let padded = self.shapes.pad_terminal(input)?;
            fft.forward_real(padded.view())?
        };
        let mut spatial = Vec::with_capacity(if domain == Domain::Spatial {
            self.transitions.len()
        } else {
            0
        });
        let mut fourier = Vec::with_capacity(if domain == Domain::Fourier {
            self.transitions.len()
        } else {
            0
        });
        for transition in &self.transitions {
            let (next, detail) = analyze(lowpass.view(), transition)?;
            match domain {
                Domain::Spatial => {
                    spatial.push(fft.inverse_real(detail.view(), &transition.input_shape)?)
                }
                Domain::Fourier => fourier.push(detail),
            }
            lowpass = next;
        }
        let final_shape = self
            .shapes
            .shape_ladder
            .last()
            .ok_or_else(|| Error::Metadata("missing shape ladder".into()))?;
        let bands = match domain {
            Domain::Spatial => Bands::Spatial {
                details: spatial,
                approximation: fft.inverse_real(lowpass.view(), final_shape)?,
            },
            Domain::Fourier => Bands::Fourier {
                details: fourier,
                approximation: lowpass,
            },
        };
        Ok(Pyramid {
            metadata: self.metadata(domain),
            bands,
            fft: self.fft.clone(),
        })
    }

    pub fn reconstruct(&self, pyramid: &Pyramid<T>) -> Result<ArrayD<T>> {
        if pyramid.metadata.mode != self.mode
            || pyramid.metadata.shapes != self.shapes
            || pyramid.metadata.transitions != self.transitions
        {
            return Err(Error::Metadata(
                "pyramid transition factors, shapes, or mode differ from reconstruction plan"
                    .into(),
            ));
        }
        check_memory(
            self.memory.peak_bytes,
            effective_host_limit(self.execution.memory_limit_bytes),
            "padded spectral pyramid reconstruction",
        )?;
        let mut fft = self.fft.lock().map_err(|_| fft_lock_error())?;
        let (mut lowpass, count) = match &pyramid.bands {
            Bands::Spatial {
                details,
                approximation,
            } => {
                if pyramid.metadata.domain != Domain::Spatial {
                    return Err(Error::Metadata(
                        "pyramid domain differs from band storage".into(),
                    ));
                }
                validate_band_shape(
                    approximation.shape(),
                    self.shapes.shape_ladder.last().unwrap(),
                )?;
                (fft.forward_real(approximation.view())?, details.len())
            }
            Bands::Fourier {
                details,
                approximation,
            } => {
                if pyramid.metadata.domain != Domain::Fourier {
                    return Err(Error::Metadata(
                        "pyramid domain differs from band storage".into(),
                    ));
                }
                validate_band_shape(
                    approximation.shape(),
                    &packed_shape(self.shapes.shape_ladder.last().unwrap()),
                )?;
                (copy_complex(approximation.view())?, details.len())
            }
        };
        if count != self.transitions.len() {
            return Err(Error::Metadata(
                "pyramid detail count differs from level count".into(),
            ));
        }
        for level in (0..count).rev() {
            let transition = &self.transitions[level];
            lowpass = match &pyramid.bands {
                Bands::Spatial { details, .. } => {
                    validate_band_shape(details[level].shape(), &transition.input_shape)?;
                    let detail = fft.forward_real(details[level].view())?;
                    synthesize(lowpass.view(), detail.view(), transition)?
                }
                Bands::Fourier { details, .. } => {
                    validate_band_shape(
                        details[level].shape(),
                        &packed_shape(&transition.input_shape),
                    )?;
                    synthesize(lowpass.view(), details[level].view(), transition)?
                }
            };
        }
        let padded = fft.inverse_real(lowpass.view(), &self.shapes.padded_shape)?;
        if self.shapes.original_shape == self.shapes.padded_shape {
            Ok(padded)
        } else {
            self.shapes.crop(padded.view())
        }
    }
}

fn validate_band_shape(actual: &[usize], expected: &[usize]) -> Result<()> {
    if actual != expected {
        return Err(Error::Metadata(
            "pyramid band full shape differs from saved shape ladder".into(),
        ));
    }
    Ok(())
}

/// Peak numerical payload for one pyramid operation and one extracted band.
/// No volume arrays are allocated; FFT plans are built to query their actual scratch.
/// See `buffer_memory` for lifetimes and `FftEngine` for the opaque-plan allowance.
pub fn estimate_memory_bytes<T: Real>(
    shapes: &ShapePlan,
    mode: f64,
    threads: Option<usize>,
) -> Result<usize> {
    let memory = buffer_memory::<T>(shapes, mode)?;
    check_memory(
        memory.peak_bytes,
        crate::error::effective_host_limit(None),
        "pyramid buffer estimate before FFT planning",
    )?;
    let mut fft = FftEngine::<T>::new(threads)?;
    memory_add(
        memory.peak_bytes,
        fft.real_workspace_bytes_for_shapes(shapes.shape_ladder.iter().map(Vec::as_slice))?,
    )
}

pub(crate) struct PyramidMemory {
    pub peak_bytes: usize,
    /// Two metadata/factor copies (plan and live pyramid), plus retained FFT storage.
    pub retained_bytes: usize,
    pub spatial_bytes: usize,
    pub original_bytes: usize,
    pub largest_band_bytes: usize,
}

fn memory_add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| Error::Overflow("pyramid peak memory".into()))
}

fn memory_sum(values: &[usize]) -> Result<usize> {
    values
        .iter()
        .try_fold(0, |sum, &bytes| memory_add(sum, bytes))
}

fn buffer_memory<T: Real>(shapes: &ShapePlan, mode: f64) -> Result<PyramidMemory> {
    let levels = shapes
        .shape_ladder
        .len()
        .checked_sub(1)
        .ok_or_else(|| Error::Metadata("empty shape ladder".into()))?;
    let rank = shapes.original_shape.len();
    let original = checked_bytes(
        checked_product(&shapes.original_shape)?,
        std::mem::size_of::<T>(),
    )?;
    let mut real = Vec::with_capacity(shapes.shape_ladder.len());
    let mut packed = Vec::with_capacity(shapes.shape_ladder.len());
    for shape in &shapes.shape_ladder {
        real.push(checked_bytes(
            checked_product(shape)?,
            std::mem::size_of::<T>(),
        )?);
        packed.push(checked_bytes(
            checked_product(&packed_shape(shape))?,
            std::mem::size_of::<Complex<T>>(),
        )?);
    }
    let spatial = memory_sum(&real)?;
    let fourier = memory_sum(&packed)?;
    // O: caller input, R_i: full real band, P_i: packed complex band.
    // Keep O even during reconstruction: streaming callers still borrow their input.
    let mut peak = memory_sum(&[real[0], packed[0]])?; // terminal padding + forward FFT
    let (mut spatial_prefix, mut fourier_prefix) = (0, 0);
    for level in 0..levels {
        let (r, p, next) = (real[level], packed[level], packed[level + 1]);
        // Spatial analysis: old lowpass + next + detail + inverse copy + real output.
        peak = peak.max(memory_sum(&[spatial_prefix, p, next, p, p, r])?);
        // Fourier analysis retains earlier packed details instead of real details.
        peak = peak.max(memory_sum(&[fourier_prefix, p, next, p])?);
        // Synthesis keeps all source bands. Spatial detail FFT is an extra P_i;
        // Fourier synthesis borrows the stored highpass directly.
        peak = peak.max(memory_sum(&[spatial, next, p, p])?);
        peak = peak.max(memory_sum(&[fourier, next, p])?);
        spatial_prefix = memory_add(spatial_prefix, r)?;
        fourier_prefix = memory_add(fourier_prefix, p)?;
    }
    peak = peak.max(memory_sum(&[
        spatial_prefix,
        packed[levels],
        packed[levels],
        real[levels],
    ])?);
    for bands in [spatial, fourier] {
        // Final inverse owns a packed copy and padded real output. A later crop
        // overlaps padded output and original-sized output, but not that copy.
        peak = peak.max(memory_sum(&[bands, packed[0], packed[0], real[0]])?);
        if shapes.original_shape != shapes.padded_shape {
            peak = peak.max(memory_sum(&[bands, packed[0], real[0], original])?);
        }
    }
    for (&r, &p) in real.iter().zip(&packed) {
        // Spatial -> full Fourier temporarily holds packed + expanded (2 R_i).
        // Fourier -> spatial needs an inverse copy. Other extraction paths are smaller.
        peak = peak.max(memory_sum(&[spatial, p, r, r])?);
        peak = peak.max(memory_sum(&[fourier, p, r])?);
        peak = peak.max(memory_sum(&[fourier, r, r])?);
    }
    // Metadata owns canonical f64 transition factors independently of T. Count both
    // the plan and returned pyramid, their shape/axis vectors and band descriptors.
    let shape_words = checked_bytes(rank, memory_add(3, shapes.shape_ladder.len())?)?;
    let transition_words = checked_bytes(checked_bytes(levels, rank)?, 2)?;
    let mut metadata = checked_bytes(
        memory_add(shape_words, transition_words)?,
        std::mem::size_of::<usize>(),
    )?;
    metadata = memory_add(
        metadata,
        checked_bytes(shapes.shape_ladder.len(), std::mem::size_of::<Vec<usize>>())?,
    )?;
    metadata = memory_add(
        metadata,
        checked_bytes(levels, std::mem::size_of::<LevelTransition>())?,
    )?;
    metadata = memory_add(
        metadata,
        checked_bytes(
            checked_bytes(levels, rank)?,
            std::mem::size_of::<AxisTransition>(),
        )?,
    )?;
    metadata = memory_add(metadata, transition_factor_bytes(shapes, mode)?)?;
    let retained = memory_sum(&[
        metadata,
        metadata,
        checked_bytes(
            shapes.shape_ladder.len(),
            std::mem::size_of::<ArrayD<Complex<T>>>(),
        )?,
        checked_bytes(rank, 4 * std::mem::size_of::<usize>())?,
    ])?;
    Ok(PyramidMemory {
        peak_bytes: memory_sum(&[original, peak, retained])?,
        retained_bytes: retained,
        spatial_bytes: spatial,
        original_bytes: original,
        largest_band_bytes: *real.iter().max().unwrap(),
    })
}

/// The default raised cosine, including its exact zero endpoint.
pub fn raised_cosine(t: f64) -> f64 {
    if t <= 0.0 {
        0.0
    } else if t >= 1.0 {
        1.0
    } else {
        (1.0 - (std::f64::consts::PI * t).cos()) / 2.0
    }
}

/// Bytes occupied by canonical f64 transition-factor elements, without creating
/// factor vectors or FFT plans. Device executors use this before setup allocation.
pub fn transition_factor_bytes(shapes: &ShapePlan, mode: f64) -> Result<usize> {
    validate_mode(mode)?;
    if shapes.shape_ladder.is_empty() {
        return Err(Error::Metadata("empty shape ladder".into()));
    }
    let mut samples = 0usize;
    for (level, shape) in shapes.shape_ladder[..shapes.shape_ladder.len() - 1]
        .iter()
        .enumerate()
    {
        checked_product(shape)?;
        let (_, _, _, k_num, k_den, a_num, a_den) = parameters(mode, level);
        for &n in shape {
            let k = ratio(n, k_num, k_den, true)?;
            let a = ratio(n, a_num, a_den, false)?;
            if k <= a || k > n / 2 {
                return Err(Error::InvalidConfig(format!(
                    "invalid lowpass cutoff/support K={k}, A={a}, n={n}"
                )));
            }
            samples = samples
                .checked_add(
                    k.checked_add(1)
                        .ok_or_else(|| Error::Overflow("transition support".into()))?,
                )
                .ok_or_else(|| Error::Overflow("transition factor count".into()))?;
        }
    }
    checked_bytes(samples, std::mem::size_of::<f64>())
}

/// Canonical setup shared with explicit device executors. No numerical data FFT occurs here.
pub fn transition_levels(
    shapes: &ShapePlan,
    mode: f64,
    transition: Option<&dyn Fn(f64) -> f64>,
) -> Result<Vec<LevelTransition>> {
    validate_mode(mode)?;
    let theta = transition.unwrap_or(&raised_cosine);
    if shapes.shape_ladder.is_empty() {
        return Err(Error::Metadata("empty shape ladder".into()));
    }
    let levels = shapes.shape_ladder.len() - 1;
    if ShapePlan::new(&shapes.original_shape, levels, mode)? != *shapes {
        return Err(Error::Metadata(
            "shape plan is not the canonical padding/shape ladder for this mode".into(),
        ));
    }
    let mut result = Vec::with_capacity(levels);
    for level in 0..levels {
        let (w, tbw, d, k_num, k_den, a_num, a_den) = parameters(mode, level);
        let input_shape = shapes.shape_ladder[level].clone();
        let output_shape = shapes.shape_ladder[level + 1].clone();
        let mut axes = Vec::with_capacity(input_shape.len());
        for (&n, &m) in input_shape.iter().zip(&output_shape) {
            let k = ratio(n, k_num, k_den, true)?;
            let a = ratio(n, a_num, a_den, false)?;
            if k <= a || k > n / 2 {
                return Err(Error::InvalidConfig(format!(
                    "invalid lowpass cutoff/support K={k}, A={a}, n={n}"
                )));
            }
            let mut factors = reserve(
                k.checked_add(1)
                    .ok_or_else(|| Error::Overflow("transition support".into()))?,
                "transition factors",
            )?;
            for frequency in 0..=k {
                let t = (k - frequency) as f64 / (k - a) as f64;
                let value = theta(t);
                if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                    return Err(Error::InvalidConfig(format!(
                        "transition at t={t} must be finite and in [0,1]"
                    )));
                }
                factors.push(value.sqrt());
            }
            if factors[k] != 0.0 {
                return Err(Error::InvalidConfig(
                    "transition must vanish exactly at the lowpass support endpoint".into(),
                ));
            }
            // Every nonzero source frequency must have a unique destination. In particular,
            // +/- lowpass Nyquist endpoints must both vanish, not be silently overwritten.
            let mut destinations = std::collections::HashSet::new();
            for frequency in 0..=k {
                if factors[frequency] == 0.0 {
                    continue;
                }
                let positive = frequency % m;
                if !destinations.insert(positive) {
                    return Err(Error::InvalidConfig(
                        "nonzero lowpass frequencies collide during remapping".into(),
                    ));
                }
                if frequency != 0 && !(n % 2 == 0 && frequency == n / 2) {
                    let negative = (m - frequency % m) % m;
                    if !destinations.insert(negative) {
                        return Err(Error::InvalidConfig(
                            "nonzero lowpass Nyquist endpoint or colliding frequency remap".into(),
                        ));
                    }
                }
                if frequency > m / 2 {
                    return Err(Error::InvalidConfig(
                        "nonzero lowpass support exceeds output Nyquist cutoff".into(),
                    ));
                }
            }
            axes.push(AxisTransition {
                cutoff_start: a,
                cutoff_end: k,
                factors,
            });
        }
        result.push(LevelTransition {
            input_shape,
            output_shape,
            downsampling: d,
            cutoff: w,
            transition_width: tbw,
            axes,
        });
    }
    Ok(result)
}

fn parameters(mode: f64, level: usize) -> (f64, f64, f64, usize, usize, usize, usize) {
    if mode == 1.0 && level == 0 {
        (0.5, 1.0 / 6.0, 1.0, 1, 3, 1, 6)
    } else if mode == 1.0 {
        (0.25, 1.0 / 12.0, 2.0, 1, 6, 1, 12)
    } else if mode == 1.5 && level == 0 {
        (0.5, 1.0 / 7.0, 1.5, 9, 28, 5, 28)
    } else if mode == 1.5 {
        (3.0 / 8.0, 1.0 / 9.0, 2.0, 35, 144, 19, 144)
    } else {
        (1.0 / 3.0, 1.0 / 7.0, 2.0, 5, 21, 2, 21)
    }
}

fn ratio(n: usize, numerator: usize, denominator: usize, ceil: bool) -> Result<usize> {
    let base = (n / denominator)
        .checked_mul(numerator)
        .ok_or_else(|| Error::Overflow("spectral cutoff".into()))?;
    let remainder = (n % denominator)
        .checked_mul(numerator)
        .ok_or_else(|| Error::Overflow("spectral cutoff remainder".into()))?;
    base.checked_add(remainder / denominator)
        .and_then(|value| value.checked_add(usize::from(ceil && remainder % denominator != 0)))
        .ok_or_else(|| Error::Overflow("spectral cutoff".into()))
}

fn packed_shape(shape: &[usize]) -> Vec<usize> {
    let mut result = shape.to_vec();
    let last = result.len() - 1;
    result[last] = result[last] / 2 + 1;
    result
}

fn lowpass_weight(index: &IxDyn, transition: &LevelTransition, destination: &mut [usize]) -> f64 {
    let mut weight = 1.0;
    for axis in 0..transition.input_shape.len() {
        let n = transition.input_shape[axis];
        let m = transition.output_shape[axis];
        let k = index[axis];
        let magnitude = k.min(n - k);
        let factors = &transition.axes[axis].factors;
        if magnitude >= factors.len() {
            return 0.0;
        }
        weight *= factors[magnitude];
        if weight == 0.0 {
            return 0.0;
        }
        destination[axis] = if k <= n / 2 { k } else { m - (n - k) };
    }
    weight
}

fn highpass_weight(low: f64) -> Result<f64> {
    let remainder = 1.0 - low * low;
    if remainder < -8.0 * f64::EPSILON {
        return Err(Error::InvalidConfig(
            "negative complementary highpass square".into(),
        ));
    }
    Ok(remainder.max(0.0).sqrt())
}

fn analyze<T: Real>(
    input: ArrayViewD<'_, Complex<T>>,
    transition: &LevelTransition,
) -> Result<(ArrayD<Complex<T>>, ArrayD<Complex<T>>)> {
    validate_band_shape(input.shape(), &packed_shape(&transition.input_shape))?;
    let mut low = filled(
        &packed_shape(&transition.output_shape),
        Complex::new(T::zero(), T::zero()),
        "pyramid lowpass spectrum",
    )?;
    let mut high = filled(
        input.shape(),
        Complex::new(T::zero(), T::zero()),
        "pyramid highpass spectrum",
    )?;
    let scale = transition
        .downsampling
        .powf(-(transition.input_shape.len() as f64) / 2.0);
    let mut destination = vec![0; transition.input_shape.len()];
    for (index, out) in high.indexed_iter_mut() {
        let l = lowpass_weight(&index, transition, &mut destination);
        let value = input[index];
        *out = value * cast::<T>(highpass_weight(l)?);
        if l != 0.0 {
            low[IxDyn(&destination)] = value * cast::<T>(scale * l);
        }
    }
    Ok((low, high))
}

fn synthesize<T: Real>(
    low: ArrayViewD<'_, Complex<T>>,
    high: ArrayViewD<'_, Complex<T>>,
    transition: &LevelTransition,
) -> Result<ArrayD<Complex<T>>> {
    validate_band_shape(low.shape(), &packed_shape(&transition.output_shape))?;
    validate_band_shape(high.shape(), &packed_shape(&transition.input_shape))?;
    let mut output = filled(
        high.shape(),
        Complex::new(T::zero(), T::zero()),
        "synthesized pyramid spectrum",
    )?;
    let scale = transition
        .downsampling
        .powf(transition.input_shape.len() as f64 / 2.0);
    let mut destination = vec![0; transition.input_shape.len()];
    for (index, out) in output.indexed_iter_mut() {
        let l = lowpass_weight(&index, transition, &mut destination);
        *out = high[index] * cast::<T>(highpass_weight(l)?);
        if l != 0.0 {
            *out = *out + low[IxDyn(&destination)] * cast::<T>(scale * l);
        }
    }
    Ok(output)
}

fn copy_real<T: Real>(input: ArrayViewD<'_, T>) -> Result<ArrayD<T>> {
    let mut output = filled(input.shape(), T::zero(), "spatial pyramid extraction")?;
    for (out, &value) in output.iter_mut().zip(input.iter()) {
        *out = value;
    }
    Ok(output)
}
fn copy_complex<T: Real>(input: ArrayViewD<'_, Complex<T>>) -> Result<ArrayD<Complex<T>>> {
    let mut output = filled(
        input.shape(),
        Complex::new(T::zero(), T::zero()),
        "Fourier pyramid extraction",
    )?;
    for (out, &value) in output.iter_mut().zip(input.iter()) {
        *out = value;
    }
    Ok(output)
}
