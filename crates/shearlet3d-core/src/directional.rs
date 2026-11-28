//! One pyramid band against many directional kernels, in parallel on the CPU.
//!
//! A level of the default transform convolves the same band with 48-192 small
//! kernels. Those convolutions are independent, so the useful parallelism is
//! *across directions*: every worker owns its FFT plans and scratch, and all of
//! them read one shared input spectrum.
//!
//! ```text
//!                    band ──FFT──► spectrum (shared, read-only)
//!                                     │
//!        kernel 0 ──► worker 0 ──► coefficient 0 ─┐
//!        kernel 1 ──► worker 1 ──► coefficient 1 ─┼─► sink, strictly in kernel order
//!        kernel 2 ──► worker 2 ──► coefficient 2 ─┘
//! ```
//!
//! Results are handed to the caller in kernel order, so sums are accumulated in
//! the order of the serial algorithm and the output does not depend on the
//! worker count.
//!
//! # Why the convolution is written out by hand
//!
//! The FFT volume of one direction (tens to hundreds of MB) does not fit in a
//! core's cache, so a textbook "pad, FFT, multiply, inverse FFT, crop" sweeps
//! main memory about twenty times per direction and a multicore machine stalls
//! on memory bandwidth rather than arithmetic. [`KernelConvolution`] does the
//! same mathematics in two sweeps by exploiting what is special here:
//!
//! * the kernel is tiny (24³ inside e.g. 216³), so its transform along the last
//!   two axes only touches a small corner;
//! * along the first axis, "finish the kernel transform, multiply by the input
//!   spectrum, start the inverse" happens lane by lane while the lane is in cache;
//! * only the rows that survive the final crop are ever written back;
//! * each remaining slab is small enough to finish (inverse along the other two
//!   axes, crop, scale) without leaving cache.
//!
//! # Memory
//!
//! Each worker holds roughly one packed spectrum and one coefficient. The worker
//! count is the smaller of the requested thread count and what fits: inside
//! `memory_limit_bytes` when the caller set one, otherwise inside half of the
//! memory the OS reports as available. When not even one full-size FFT fits, the
//! generic overlap-save convolution runs alone, as before.
use crate::convolution::{ConvolutionShape, Convolver, InputSpectrum, PreparedConvolution};
use crate::shape::{filled, reserve};
use crate::{Error, ExecutionOptions, Real, Result};
use ndarray::{ArrayD, ArrayView3, ArrayViewD, Ix3};
use num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// Complex samples gathered per block of strided lanes (64 KiB of f64 pairs).
const BLOCK_SAMPLES: usize = 4096;

/// Threads to use when the caller did not say. Directional filtering is bound by
/// memory bandwidth well before it runs out of cores, so more than this only
/// costs memory.
pub(crate) fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(16)
}

fn zeros<A: Clone>(count: usize, value: A, context: &str) -> Result<Vec<A>> {
    let mut values = reserve(count, context)?;
    values.resize(count, value);
    Ok(values)
}

/// Linear "same" convolution of a shared 3-D input spectrum with one small kernel.
struct KernelConvolution<T: Real> {
    n: [usize; 3],
    /// Packed length of the last axis, `n[2] / 2 + 1`.
    m: usize,
    kernel: [usize; 3],
    crop: [usize; 3],
    out: [usize; 3],
    forward: [Arc<dyn Fft<T>>; 2],
    inverse: [Arc<dyn Fft<T>>; 2],
    real_forward: Arc<dyn RealToComplex<T>>,
    real_inverse: Arc<dyn ComplexToReal<T>>,
    /// Kernel after the last-axis transform: `[k0][k1][m]`.
    corner: Vec<Complex<T>>,
    /// Kernel after the last two transforms: `[k0][n1][m]`.
    slabs: Vec<Complex<T>>,
    /// Product spectrum, already inverted along axis 0 and cropped to `out[0]` rows.
    product: Vec<Complex<T>>,
    pencil: Vec<Complex<T>>,
    scratch: Vec<Complex<T>>,
    real: Vec<T>,
}

impl<T: Real> KernelConvolution<T> {
    fn new(spectrum: &InputSpectrum<T>, support: usize) -> Result<Self> {
        let n = [
            spectrum.fft_shape[0],
            spectrum.fft_shape[1],
            spectrum.fft_shape[2],
        ];
        let m = n[2] / 2 + 1;
        let out = [spectrum.output[0], spectrum.output[1], spectrum.output[2]];
        let crop = [spectrum.crop[0], spectrum.crop[1], spectrum.crop[2]];
        let mut planner = FftPlanner::<T>::new();
        let mut real_planner = RealFftPlanner::<T>::new();
        let forward = [
            planner.plan_fft_forward(n[0]),
            planner.plan_fft_forward(n[1]),
        ];
        let inverse = [
            planner.plan_fft_inverse(n[0]),
            planner.plan_fft_inverse(n[1]),
        ];
        let real_forward = real_planner.plan_fft_forward(n[2]);
        let real_inverse = real_planner.plan_fft_inverse(n[2]);
        let zero = Complex::new(T::zero(), T::zero());
        let longest = n[0].max(n[1]);
        let scratch_len = forward
            .iter()
            .chain(&inverse)
            .map(|plan| plan.get_inplace_scratch_len())
            .chain([
                real_forward.get_scratch_len(),
                real_inverse.get_scratch_len(),
            ])
            .max()
            .unwrap_or(0);
        Ok(Self {
            n,
            m,
            kernel: [support; 3],
            crop,
            out,
            forward,
            inverse,
            real_forward,
            real_inverse,
            corner: zeros(support * support * m, zero, "kernel last-axis spectrum")?,
            slabs: zeros(support * n[1] * m, zero, "kernel slab spectrum")?,
            product: zeros(out[0] * n[1] * m, zero, "directional product spectrum")?,
            pencil: zeros(BLOCK_SAMPLES.max(longest), zero, "FFT lane block")?,
            scratch: zeros(scratch_len, zero, "FFT scratch")?,
            real: zeros(n[2], T::zero(), "real FFT lane")?,
        })
    }

    fn apply(
        &mut self,
        spectrum: &[Complex<T>],
        kernel: ArrayView3<'_, T>,
        output: &mut [T],
    ) -> Result<()> {
        let [n0, n1, n2] = self.n;
        let [k0, k1, k2] = self.kernel;
        let [c0, c1, c2] = self.crop;
        let [o0, o1, o2] = self.out;
        let m = self.m;
        let zero = Complex::new(T::zero(), T::zero());
        if kernel.dim() != (k0, k1, k2)
            || output.len() != o0 * o1 * o2
            || spectrum.len() != n0 * n1 * m
        {
            return Err(Error::InvalidInput(
                "directional kernel, spectrum or output shape changed".into(),
            ));
        }
        let fft_error = |error: realfft::FftError| Error::Backend(format!("real FFT: {error}"));

        // 1. Last axis: only the k0 x k1 lanes that hold kernel samples are nonzero.
        for i0 in 0..k0 {
            for i1 in 0..k1 {
                for (dst, &src) in self.real[..k2]
                    .iter_mut()
                    .zip(kernel.slice(ndarray::s![i0, i1, ..]).iter())
                {
                    *dst = src;
                }
                self.real[k2..].fill(T::zero());
                let lane = &mut self.corner[(i0 * k1 + i1) * m..][..m];
                self.real_forward
                    .process_with_scratch(&mut self.real, lane, &mut self.scratch)
                    .map_err(fft_error)?;
            }
        }

        // 2. Middle axis: k0 slabs of n1 x m, each from k1 nonzero rows.
        let block = (BLOCK_SAMPLES / n1).clamp(1, m);
        for i0 in 0..k0 {
            let slab = &mut self.slabs[i0 * n1 * m..][..n1 * m];
            for first in (0..m).step_by(block) {
                let lanes = block.min(m - first);
                let pencil = &mut self.pencil[..lanes * n1];
                pencil.fill(zero);
                for i1 in 0..k1 {
                    let row = &self.corner[(i0 * k1 + i1) * m + first..][..lanes];
                    for (lane, &value) in row.iter().enumerate() {
                        pencil[lane * n1 + i1] = value;
                    }
                }
                self.forward[1].process_with_scratch(pencil, &mut self.scratch);
                for i1 in 0..n1 {
                    let row = &mut slab[i1 * m + first..][..lanes];
                    for (lane, value) in row.iter_mut().enumerate() {
                        *value = pencil[lane * n1 + i1];
                    }
                }
            }
        }

        // 3. First axis, one block of lanes at a time and entirely in cache: finish
        //    the kernel transform, multiply by the input spectrum, invert, and keep
        //    only the rows inside the output crop.
        let plane = n1 * m;
        let block = (BLOCK_SAMPLES / n0).clamp(1, plane);
        for first in (0..plane).step_by(block) {
            let lanes = block.min(plane - first);
            let pencil = &mut self.pencil[..lanes * n0];
            pencil.fill(zero);
            for i0 in 0..k0 {
                let row = &self.slabs[i0 * plane + first..][..lanes];
                for (lane, &value) in row.iter().enumerate() {
                    pencil[lane * n0 + i0] = value;
                }
            }
            self.forward[0].process_with_scratch(pencil, &mut self.scratch);
            for i0 in 0..n0 {
                let row = &spectrum[i0 * plane + first..][..lanes];
                for (lane, &value) in row.iter().enumerate() {
                    pencil[lane * n0 + i0] = pencil[lane * n0 + i0] * value;
                }
            }
            self.inverse[0].process_with_scratch(pencil, &mut self.scratch);
            for r in 0..o0 {
                let row = &mut self.product[r * plane + first..][..lanes];
                for (lane, value) in row.iter_mut().enumerate() {
                    *value = pencil[lane * n0 + r + c0];
                }
            }
        }

        // 4. Each surviving slab: invert the middle axis, then the real last axis
        //    for the rows inside the crop, scale once, and write the coefficient.
        let scale = T::one()
            / T::from_usize(n0 * n1 * n2)
                .ok_or_else(|| Error::Overflow("FFT normalization precision".into()))?;
        let block = (BLOCK_SAMPLES / n1).clamp(1, m);
        for r in 0..o0 {
            let slab = &mut self.product[r * plane..][..plane];
            for first in (0..m).step_by(block) {
                let lanes = block.min(m - first);
                let pencil = &mut self.pencil[..lanes * n1];
                for i1 in 0..n1 {
                    let row = &slab[i1 * m + first..][..lanes];
                    for (lane, &value) in row.iter().enumerate() {
                        pencil[lane * n1 + i1] = value;
                    }
                }
                self.inverse[1].process_with_scratch(pencil, &mut self.scratch);
                for i1 in c1..c1 + o1 {
                    let row = &mut slab[i1 * m + first..][..lanes];
                    for (lane, value) in row.iter_mut().enumerate() {
                        *value = pencil[lane * n1 + i1];
                    }
                }
            }
            for j in 0..o1 {
                let lane = &mut slab[(j + c1) * m..][..m];
                // A real signal has real DC and Nyquist bins; rounding leaves dust there.
                lane[0].im = T::zero();
                if n2 % 2 == 0 {
                    lane[n2 / 2].im = T::zero();
                }
                self.real_inverse
                    .process_with_scratch(lane, &mut self.real, &mut self.scratch)
                    .map_err(fft_error)?;
                let row = &mut output[(r * o1 + j) * o2..][..o2];
                for (dst, &src) in row.iter_mut().zip(&self.real[c2..c2 + o2]) {
                    *dst = src * scale;
                }
            }
        }
        Ok(())
    }
}

enum Engine<T: Real> {
    Direct(KernelConvolution<T>),
    /// Memory-limited fallback: the generic overlap-save convolution, alone.
    OverlapSave(PreparedConvolution<T>),
}

struct Worker<T: Real> {
    engine: Engine<T>,
    coefficient: ArrayD<T>,
}

pub(crate) struct DirectionalBand<T: Real> {
    spectrum: Option<Arc<ArrayD<Complex<T>>>>,
    workers: Vec<Worker<T>>,
}

impl<T: Real> DirectionalBand<T> {
    /// `execution.memory_limit_bytes` is the budget for this band's convolutions
    /// alone (resident pyramid and filter arrays already subtracted by the plan).
    /// `caller_limited` says whether that budget is the caller's own cap (use all of
    /// it) or merely what the OS reports as free (use half, leave the rest alone).
    pub(crate) fn new(
        band: ArrayViewD<'_, T>,
        support: usize,
        kernels: usize,
        execution: &ExecutionOptions,
        caller_limited: bool,
    ) -> Result<Self> {
        let threads = execution.threads.unwrap_or_else(default_threads);
        let mut single = execution.clone();
        single.threads = Some(1);
        // The generic planner decides, with its audited accounting, whether a
        // full-size FFT fits the budget at all.
        let planned =
            Convolver::new(single)?.prepare(band.view(), &[support; 3], ConvolutionShape::Same)?;
        let coefficient = || filled(band.shape(), T::zero(), "directional coefficient workspace");
        if planned.workspace().tiled || band.ndim() != 3 || band.is_empty() {
            return Ok(Self {
                spectrum: None,
                workers: vec![Worker {
                    engine: Engine::OverlapSave(planned),
                    coefficient: coefficient()?,
                }],
            });
        }
        // One worker never needs more than the generic plan it replaces, so the
        // plan's own figures bound how many fit.
        let workspace = planned.workspace().clone();
        let per_worker = workspace
            .workspace_bytes
            .saturating_sub(workspace.cached_spectrum_bytes)
            .max(1);
        let spare = match execution.memory_limit_bytes {
            Some(limit) => {
                limit.saturating_sub(workspace.workspace_bytes) / if caller_limited { 1 } else { 2 }
            }
            None => usize::MAX,
        };
        let count = 1 + threads
            .min(kernels)
            .saturating_sub(1)
            .min(spare / per_worker);
        let spectrum = planned.into_input_spectrum().ok_or_else(|| {
            Error::Backend("full-size convolution plan retained no input spectrum".into())
        })?;
        let mut workers = Vec::with_capacity(count);
        for _ in 0..count {
            workers.push(Worker {
                engine: Engine::Direct(KernelConvolution::new(&spectrum, support)?),
                coefficient: coefficient()?,
            });
        }
        Ok(Self {
            spectrum: Some(Arc::new(spectrum.data)),
            workers,
        })
    }

    pub(crate) fn workers(&self) -> usize {
        self.workers.len()
    }

    /// Convolve the band with every kernel, one batch of `workers()` kernels at a
    /// time. `map(index, coefficient)` runs on the worker that produced the
    /// coefficient (an order statistic, say). `sink(first_index, mapped,
    /// coefficients)` then runs on the calling thread with the whole batch, batches
    /// and their members in kernel order.
    pub(crate) fn run<R, M, S>(
        &mut self,
        kernels: &[ArrayViewD<'_, T>],
        map: M,
        mut sink: S,
    ) -> Result<()>
    where
        R: Send,
        M: Fn(usize, &mut ArrayD<T>) -> Result<R> + Sync,
        S: FnMut(usize, Vec<R>, &[&ArrayD<T>]) -> Result<()>,
    {
        let width = self.workers.len();
        let spectrum = self
            .spectrum
            .as_deref()
            .and_then(|spectrum| spectrum.as_slice());
        for (chunk, batch) in kernels.chunks(width).enumerate() {
            let start = chunk * width;
            let map = &map;
            let job = move |offset: usize, worker: &mut Worker<T>| -> Result<R> {
                let kernel = batch[offset].view();
                match &mut worker.engine {
                    Engine::Direct(convolution) => {
                        let spectrum = spectrum.ok_or_else(|| {
                            Error::Backend("shared input spectrum is not contiguous".into())
                        })?;
                        let output = worker.coefficient.as_slice_mut().ok_or_else(|| {
                            Error::Backend("coefficient workspace is not contiguous".into())
                        })?;
                        convolution.apply(
                            spectrum,
                            kernel.into_dimensionality::<Ix3>()?,
                            output,
                        )?;
                    }
                    Engine::OverlapSave(convolution) => {
                        convolution.apply_into(kernel, worker.coefficient.view_mut())?
                    }
                }
                map(start + offset, &mut worker.coefficient)
            };
            let results: Vec<Result<R>> = std::thread::scope(|scope| {
                let mut active = self.workers[..batch.len()].iter_mut().enumerate();
                let (_, own) = active.next().expect("a batch is never empty");
                let handles: Vec<_> = active
                    .map(|(offset, worker)| scope.spawn(move || job(offset, worker)))
                    .collect();
                let mut results = vec![job(0, own)];
                results.extend(handles.into_iter().map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                }));
                results
            });
            let mapped = results.into_iter().collect::<Result<Vec<R>>>()?;
            let coefficients: Vec<_> = self.workers[..batch.len()]
                .iter()
                .map(|worker| &worker.coefficient)
                .collect();
            sink(start, mapped, &coefficients)?;
        }
        Ok(())
    }
}

/// `target += sources[0] + sources[1] + ...`, each voxel adding its sources in
/// the given order, so the rounding is that of a plain serial loop. With
/// `thresholds`, source `i` contributes zero wherever `|value| <= thresholds[i]`
/// (hard thresholding without a separate pass over the coefficient).
///
/// The volume is split between threads by position, and each thread walks its
/// share in cache-sized blocks so the running sum stays in cache while every
/// source is streamed through once.
pub(crate) fn add_in_order<T: Real>(
    target: &mut [T],
    sources: &[&[T]],
    thresholds: Option<&[T]>,
    threads: usize,
) {
    const BLOCK: usize = 4096;
    let share = target.len().div_ceil(threads.max(1)).max(1);
    let add = |first: usize, part: &mut [T]| {
        for begin in (0..part.len()).step_by(BLOCK) {
            let end = (begin + BLOCK).min(part.len());
            for (index, source) in sources.iter().enumerate() {
                let values = &source[first + begin..first + end];
                match thresholds {
                    Some(thresholds) => {
                        let threshold = thresholds[index];
                        for (sum, &value) in part[begin..end].iter_mut().zip(values) {
                            *sum = *sum
                                + if value.abs() <= threshold {
                                    T::zero()
                                } else {
                                    value
                                };
                        }
                    }
                    None => {
                        for (sum, &value) in part[begin..end].iter_mut().zip(values) {
                            *sum = *sum + value;
                        }
                    }
                }
            }
        }
    };
    if share >= target.len() {
        return add(0, target);
    }
    std::thread::scope(|scope| {
        for (index, part) in target.chunks_mut(share).enumerate() {
            let add = &add;
            scope.spawn(move || add(index * share, part));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convolution::convolve;
    use crate::scalar::cast;
    use ndarray::Array3;

    fn wave<T: Real>(shape: (usize, usize, usize), seed: f64) -> ArrayD<T> {
        Array3::from_shape_fn(shape, |(r, c, t)| {
            cast::<T>(((r * 31 + c * 17 + t * 7) as f64 * 0.37 + seed).sin())
        })
        .into_dyn()
    }

    /// The hand-written convolution against the generic one, for even and odd
    /// supports, non-cubic bands and every worker count.
    fn matches_generic<T: Real>(tolerance: f64) {
        for (shape, support) in [
            ((13, 10, 7), 4),
            ((9, 12, 5), 5),
            ((6, 6, 6), 8),
            ((3, 2, 1), 2),
        ] {
            let band = wave::<T>(shape, 0.0);
            let kernels: Vec<ArrayD<T>> = (0..5)
                .map(|index| wave::<T>((support, support, support), 1.0 + index as f64))
                .collect();
            let views: Vec<_> = kernels.iter().map(|kernel| kernel.view()).collect();
            let expected: Vec<_> = views
                .iter()
                .map(|kernel| {
                    convolve(
                        band.view(),
                        kernel.view(),
                        ConvolutionShape::Same,
                        None,
                        &ExecutionOptions::default(),
                    )
                    .unwrap()
                })
                .collect();
            let mut previous: Option<Vec<ArrayD<T>>> = None;
            for threads in [1, 2, 5] {
                let execution = ExecutionOptions {
                    threads: Some(threads),
                    ..Default::default()
                };
                let mut workers =
                    DirectionalBand::new(band.view(), support, views.len(), &execution, false)
                        .unwrap();
                assert_eq!(workers.workers(), threads);
                let mut actual = Vec::new();
                workers
                    .run(
                        &views,
                        |index, _| Ok(index),
                        |first, indices, coefficients| {
                            assert_eq!(
                                indices,
                                (first..first + coefficients.len()).collect::<Vec<_>>()
                            );
                            actual.extend(
                                coefficients.iter().map(|&coefficient| coefficient.clone()),
                            );
                            Ok(())
                        },
                    )
                    .unwrap();
                for (got, want) in actual.iter().zip(&expected) {
                    assert_eq!(got.shape(), want.shape());
                    let error = got
                        .iter()
                        .zip(want.iter())
                        .map(|(a, b)| (*a - *b).abs().to_f64().unwrap())
                        .fold(0.0, f64::max);
                    assert!(
                        error <= tolerance,
                        "shape {shape:?} support {support}: error {error}"
                    );
                }
                if let Some(previous) = &previous {
                    assert_eq!(previous, &actual, "result depends on the worker count");
                }
                previous = Some(actual);
            }
        }
    }

    #[test]
    fn direct_convolution_matches_generic_f64() {
        matches_generic::<f64>(1e-12);
    }

    #[test]
    fn direct_convolution_matches_generic_f32() {
        matches_generic::<f32>(1e-4);
    }

    #[test]
    fn a_tight_budget_falls_back_to_one_overlap_save_worker() {
        let band = wave::<f64>((16, 16, 16), 0.0);
        let kernel = wave::<f64>((4, 4, 4), 1.0);
        let expected = convolve(
            band.view(),
            kernel.view(),
            ConvolutionShape::Same,
            None,
            &ExecutionOptions::default(),
        )
        .unwrap();
        let roomy = crate::convolution::convolution_workspace::<f64>(
            &[16, 16, 16],
            &[4, 4, 4],
            ConvolutionShape::Same,
            None,
            &ExecutionOptions {
                threads: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        let execution = ExecutionOptions {
            threads: Some(4),
            memory_limit_bytes: Some(roomy.workspace_bytes - 1),
            ..Default::default()
        };
        let mut workers = DirectionalBand::new(band.view(), 4, 1, &execution, true).unwrap();
        assert_eq!(workers.workers(), 1);
        assert!(workers.spectrum.is_none());
        workers
            .run(
                &[kernel.view()],
                |_, _| Ok(()),
                |_, _, coefficients| {
                    let error = coefficients[0]
                        .iter()
                        .zip(expected.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f64::max);
                    assert!(error <= 1e-12, "error {error}");
                    Ok(())
                },
            )
            .unwrap();
        // A caller's cap bounds the number of full-size workers, too.
        let execution = ExecutionOptions {
            threads: Some(4),
            memory_limit_bytes: Some(roomy.workspace_bytes),
            ..Default::default()
        };
        assert_eq!(
            DirectionalBand::new(band.view(), 4, 8, &execution, true)
                .unwrap()
                .workers(),
            1
        );
    }

    #[test]
    fn ordered_accumulation_is_the_serial_sum() {
        let count = 3 * 4096 + 17;
        let sources: Vec<Vec<f64>> = (0..4)
            .map(|index| {
                (0..count)
                    .map(|i| {
                        ((i * (index + 3)) as f64 * 0.1).sin() * 10f64.powi(index as i32 * 4 - 6)
                    })
                    .collect()
            })
            .collect();
        let views: Vec<&[f64]> = sources.iter().map(Vec::as_slice).collect();
        let thresholds = [0.0, 1e-3, 0.5, 2e3];
        for limits in [None, Some(&thresholds[..])] {
            let mut serial = vec![0.25; count];
            for (index, source) in sources.iter().enumerate() {
                for (sum, &value) in serial.iter_mut().zip(source) {
                    *sum += if limits.is_some_and(|limits| value.abs() <= limits[index]) {
                        0.0
                    } else {
                        value
                    };
                }
            }
            for threads in [1, 3, 8] {
                let mut parallel = vec![0.25; count];
                add_in_order(&mut parallel, &views, limits, threads);
                assert_eq!(parallel, serial);
            }
        }
    }
}
