//! Reusable unnormalized forward FFTs and once-normalized inverse FFTs.
//! Real transforms pack only the last axis; every other axis remains explicit.
use crate::error::{Error, Result, checked_bytes, checked_product};
use crate::scalar::Real;
use crate::shape::{filled, reserve};
use ndarray::{ArrayD, ArrayViewD, Axis, IxDyn};
use num_complex::Complex;
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

type ComplexPlan<T> = Arc<dyn Fft<T>>;

struct WorkerScratch<T: Real> {
    pencil: Vec<Complex<T>>,
    scratch: Vec<Complex<T>>,
    real: Vec<T>,
}

/// Complex samples gathered per block of strided lanes (64 KiB of f64 pairs).
const BLOCKED_LANE_SAMPLES: usize = 4096;

/// Run `f(worker_index, lane)` over every lane. A one-thread engine stays on the
/// calling thread: directional convolutions are parallelised one level up, across
/// directions, where each worker owns such an engine (see `directional.rs`).
fn for_each_lane<I, F>(pool: &rayon::ThreadPool, serial: bool, lanes: I, f: F) -> Result<()>
where
    I: Iterator + Send,
    I::Item: Send,
    F: Fn(usize, I::Item) -> Result<()> + Sync + Send,
{
    if serial {
        for lane in lanes {
            f(0, lane)?;
        }
        return Ok(());
    }
    pool.install(|| {
        lanes
            .par_bridge()
            .try_for_each(|lane| f(rayon::current_thread_index().unwrap_or(0), lane))
    })
}

/// Plans and per-worker pencil/scratch allocations survive successive calls.
pub struct FftEngine<T: Real> {
    planner: FftPlanner<T>,
    real_planner: RealFftPlanner<T>,
    complex: HashMap<(usize, bool), ComplexPlan<T>>,
    real_forward: HashMap<usize, Arc<dyn RealToComplex<T>>>,
    real_inverse: HashMap<usize, Arc<dyn ComplexToReal<T>>>,
    pool: rayon::ThreadPool,
    workers: Vec<Mutex<WorkerScratch<T>>>,
}

impl<T: Real> FftEngine<T> {
    pub fn new(threads: Option<usize>) -> Result<Self> {
        let count = threads.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map_or(1, usize::from)
                .min(8)
        });
        if count == 0 {
            return Err(Error::InvalidConfig(
                "FFT thread count must be nonzero".into(),
            ));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .build()
            .map_err(|error| {
                Error::Backend(format!("cannot create bounded FFT thread pool: {error}"))
            })?;
        let workers = (0..count)
            .map(|_| {
                Mutex::new(WorkerScratch {
                    pencil: Vec::new(),
                    scratch: Vec::new(),
                    real: Vec::new(),
                })
            })
            .collect();
        Ok(Self {
            planner: FftPlanner::new(),
            real_planner: RealFftPlanner::new(),
            complex: HashMap::new(),
            real_forward: HashMap::new(),
            real_inverse: HashMap::new(),
            pool,
            workers,
        })
    }

    fn complex_plan(&mut self, length: usize, inverse: bool) -> ComplexPlan<T> {
        self.complex
            .entry((length, inverse))
            .or_insert_with(|| {
                if inverse {
                    self.planner.plan_fft_inverse(length)
                } else {
                    self.planner.plan_fft_forward(length)
                }
            })
            .clone()
    }

    fn real_forward_plan(&mut self, length: usize) -> Arc<dyn RealToComplex<T>> {
        self.real_forward
            .entry(length)
            .or_insert_with(|| self.real_planner.plan_fft_forward(length))
            .clone()
    }

    fn real_inverse_plan(&mut self, length: usize) -> Arc<dyn ComplexToReal<T>> {
        self.real_inverse
            .entry(length)
            .or_insert_with(|| self.real_planner.plan_fft_inverse(length))
            .clone()
    }

    fn prepare_workers(
        &self,
        pencil_len: usize,
        scratch_len: usize,
        real_len: usize,
    ) -> Result<()> {
        for worker in &self.workers {
            let mut worker = worker
                .lock()
                .map_err(|_| Error::Backend("FFT worker mutex poisoned".into()))?;
            if worker.pencil.len() < pencil_len {
                worker.pencil = reserve(pencil_len, "FFT pencil")?;
                worker
                    .pencil
                    .resize(pencil_len, Complex::new(T::zero(), T::zero()));
            }
            if worker.scratch.len() < scratch_len {
                worker.scratch = reserve(scratch_len, "FFT scratch")?;
                worker
                    .scratch
                    .resize(scratch_len, Complex::new(T::zero(), T::zero()));
            }
            if worker.real.len() < real_len {
                worker.real = reserve(real_len, "real FFT pencil")?;
                worker.real.resize(real_len, T::zero());
            }
        }
        Ok(())
    }

    /// Conservative retained plan, pencil and scratch storage after planning these axes.
    /// RustFFT exposes scratch lengths, but not heap sizes of its opaque plans or
    /// planner caches. The existing allowance of sixteen complex values per plan
    /// sample (plus its scratch length) covers twiddles/underlying FFT storage; it
    /// is an engineering allowance, not a RustFFT-provided bound or an RSS guarantee.
    /// Application volume buffers still use fallible allocation and preserve errors.
    pub fn workspace_bytes(&mut self, shape: &[usize], axes: &[usize]) -> Result<usize> {
        checked_product(shape)?;
        validate_axes(shape, axes)?;
        let mut length = 0;
        let mut scratch = 0;
        for &axis in axes {
            length = length.max(shape[axis]);
            for inverse in [false, true] {
                scratch = scratch.max(
                    self.complex_plan(shape[axis], inverse)
                        .get_inplace_scratch_len(),
                );
            }
        }
        self.retained_workspace_bytes(length, scratch, 0)
    }

    /// Plan a packed-last-axis real round trip without allocating volume buffers.
    /// Includes both real plans, the remaining complex-axis plans, and the maximum
    /// per-worker storage needed even when caller-owned arrays have strided pencils.
    pub fn real_workspace_bytes(&mut self, full_shape: &[usize]) -> Result<usize> {
        self.real_workspace_bytes_for_shapes(std::iter::once(full_shape))
    }

    /// Account for all retained ladder plans together. Scratch and pencils survive
    /// shape changes, so their independent maxima must not be reset at each level.
    pub(crate) fn real_workspace_bytes_for_shapes<'a>(
        &mut self,
        shapes: impl IntoIterator<Item = &'a [usize]>,
    ) -> Result<usize> {
        let (mut pencil, mut scratch, mut real) = (0, 0, 0);
        for shape in shapes {
            let (next_pencil, next_scratch, next_real) = self.plan_real_workspace(shape)?;
            pencil = pencil.max(next_pencil);
            scratch = scratch.max(next_scratch);
            real = real.max(next_real);
        }
        self.retained_workspace_bytes(pencil, scratch, real)
    }

    fn plan_real_workspace(&mut self, full_shape: &[usize]) -> Result<(usize, usize, usize)> {
        let samples = checked_product(full_shape)?;
        let last = full_shape.len() - 1;
        let real_len = full_shape[last];
        checked_bytes(samples, std::mem::size_of::<T>())?;
        let packed_samples = (samples / real_len)
            .checked_mul(real_len / 2 + 1)
            .ok_or_else(|| Error::Overflow("packed FFT shape".into()))?;
        checked_bytes(packed_samples, std::mem::size_of::<Complex<T>>())?;
        for &length in full_shape {
            let plan_elements = length
                .checked_mul(16)
                .ok_or_else(|| Error::Overflow("real FFT retained plans".into()))?;
            checked_bytes(plan_elements, std::mem::size_of::<Complex<T>>())?;
        }
        let mut pencil_len = real_len / 2 + 1;
        let mut scratch_len = self
            .real_forward_plan(real_len)
            .get_scratch_len()
            .max(self.real_inverse_plan(real_len).get_scratch_len());
        for &length in &full_shape[..last] {
            pencil_len = pencil_len.max(length);
            for inverse in [false, true] {
                scratch_len =
                    scratch_len.max(self.complex_plan(length, inverse).get_inplace_scratch_len());
            }
        }
        Ok((pencil_len, scratch_len, real_len))
    }

    fn retained_workspace_bytes(
        &self,
        pencil_len: usize,
        scratch_len: usize,
        real_len: usize,
    ) -> Result<usize> {
        // Planner internals are opaque. Keep the existing conservative plan-storage
        // allowance, including real-plan twiddles and their underlying complex FFTs.
        let plan_bytes = |length: usize, scratch: usize| -> Result<usize> {
            let elements = length
                .checked_mul(16)
                .and_then(|n| n.checked_add(scratch))
                .ok_or_else(|| Error::Overflow("FFT retained plans".into()))?;
            checked_bytes(elements, std::mem::size_of::<Complex<T>>())
        };
        let mut bytes = 0usize;
        for (&(length, _), plan) in &self.complex {
            bytes = bytes
                .checked_add(plan_bytes(length, plan.get_inplace_scratch_len())?)
                .ok_or_else(|| Error::Overflow("FFT retained plan bytes".into()))?;
        }
        for (&length, plan) in &self.real_forward {
            bytes = bytes
                .checked_add(plan_bytes(length, plan.get_scratch_len())?)
                .ok_or_else(|| Error::Overflow("real FFT retained plan bytes".into()))?;
        }
        for (&length, plan) in &self.real_inverse {
            bytes = bytes
                .checked_add(plan_bytes(length, plan.get_scratch_len())?)
                .ok_or_else(|| Error::Overflow("real FFT retained plan bytes".into()))?;
        }
        // A growing worker Vec allocates its replacement before freeing the old
        // buffer. Workers resize serially, so at most one such old buffer overlaps.
        let mut growth_bytes = 0;
        for worker in &self.workers {
            let worker = worker
                .lock()
                .map_err(|_| Error::Backend("FFT worker mutex poisoned".into()))?;
            growth_bytes = growth_bytes
                .max(checked_bytes(
                    worker
                        .pencil
                        .capacity()
                        .max(pencil_len)
                        .max(worker.scratch.capacity().max(scratch_len)),
                    std::mem::size_of::<Complex<T>>(),
                )?)
                .max(checked_bytes(
                    worker.real.capacity().max(real_len),
                    std::mem::size_of::<T>(),
                )?);
            let elements = worker
                .pencil
                .capacity()
                .max(pencil_len)
                .checked_add(worker.scratch.capacity().max(scratch_len))
                .ok_or_else(|| Error::Overflow("FFT worker elements".into()))?;
            let worker_bytes = checked_bytes(elements, std::mem::size_of::<Complex<T>>())?
                .checked_add(checked_bytes(
                    worker.real.capacity().max(real_len),
                    std::mem::size_of::<T>(),
                )?)
                .ok_or_else(|| Error::Overflow("FFT worker bytes".into()))?;
            bytes = bytes
                .checked_add(worker_bytes)
                .ok_or_else(|| Error::Overflow("FFT workspace bytes".into()))?;
        }
        bytes
            .checked_add(growth_bytes)
            .ok_or_else(|| Error::Overflow("FFT worker growth overlap".into()))
    }

    pub fn transform_complex(
        &mut self,
        data: &mut ArrayD<Complex<T>>,
        inverse: bool,
    ) -> Result<()> {
        let axes: Vec<_> = (0..data.ndim()).collect();
        self.transform_complex_axes(data, &axes, inverse)
    }

    pub fn transform_complex_axes(
        &mut self,
        data: &mut ArrayD<Complex<T>>,
        axes: &[usize],
        inverse: bool,
    ) -> Result<()> {
        checked_product(data.shape())?;
        validate_axes(data.shape(), axes)?;
        for &axis in axes {
            self.transform_axis(data, axis, inverse)?;
        }
        if inverse {
            let count = axes.iter().try_fold(1usize, |n, &axis| {
                n.checked_mul(data.shape()[axis])
                    .ok_or_else(|| Error::Overflow("FFT normalization".into()))
            })?;
            let scale = T::one()
                / T::from_usize(count)
                    .ok_or_else(|| Error::Overflow("FFT normalization precision".into()))?;
            data.mapv_inplace(|value| value * scale);
        }
        Ok(())
    }

    fn transform_axis(
        &mut self,
        data: &mut ArrayD<Complex<T>>,
        axis: usize,
        inverse: bool,
    ) -> Result<()> {
        let length = data.shape()[axis];
        let plan = self.complex_plan(length, inverse);
        let scratch_len = plan.get_inplace_scratch_len();
        if self.workers.len() == 1 && axis + 1 < data.ndim() && data.is_standard_layout() {
            // Lanes along a leading axis are strided: one cache miss per sample if
            // walked one lane at a time. Gather a block of neighbouring lanes with
            // contiguous row reads, transform them back to back, scatter them home.
            // Each lane still goes through the same plan, so results are unchanged.
            let inner: usize = data.shape()[axis + 1..].iter().product();
            let block = (BLOCKED_LANE_SAMPLES / length).clamp(1, inner);
            self.prepare_workers(block * length, scratch_len, 0)?;
            let mut worker = self.workers[0]
                .lock()
                .map_err(|_| Error::Backend("FFT worker mutex poisoned".into()))?;
            let WorkerScratch {
                pencil, scratch, ..
            } = &mut *worker;
            let samples = data.as_slice_mut().ok_or_else(|| {
                Error::Backend("standard-layout FFT data is not contiguous".into())
            })?;
            for outer in samples.chunks_exact_mut(length * inner) {
                for first in (0..inner).step_by(block) {
                    let lanes = block.min(inner - first);
                    for k in 0..length {
                        let row = &outer[k * inner + first..k * inner + first + lanes];
                        for (lane, &value) in row.iter().enumerate() {
                            pencil[lane * length + k] = value;
                        }
                    }
                    plan.process_with_scratch(
                        &mut pencil[..lanes * length],
                        &mut scratch[..scratch_len],
                    );
                    for k in 0..length {
                        let row = &mut outer[k * inner + first..k * inner + first + lanes];
                        for (lane, value) in row.iter_mut().enumerate() {
                            *value = pencil[lane * length + k];
                        }
                    }
                }
            }
            return Ok(());
        }
        let pencil_len = if data.strides()[axis] == 1 { 0 } else { length };
        self.prepare_workers(pencil_len, scratch_len, 0)?;
        let workers = &self.workers;
        for_each_lane(
            &self.pool,
            workers.len() == 1,
            data.lanes_mut(Axis(axis)).into_iter(),
            |index, mut lane| -> Result<()> {
                let mut worker = workers[index]
                    .lock()
                    .map_err(|_| Error::Backend("FFT worker mutex poisoned".into()))?;
                let WorkerScratch {
                    pencil, scratch, ..
                } = &mut *worker;
                if let Some(slice) = lane.as_slice_mut() {
                    plan.process_with_scratch(slice, &mut scratch[..scratch_len]);
                } else {
                    for (out, &value) in pencil[..length].iter_mut().zip(lane.iter()) {
                        *out = value;
                    }
                    plan.process_with_scratch(&mut pencil[..length], &mut scratch[..scratch_len]);
                    for (out, &value) in lane.iter_mut().zip(&pencil[..length]) {
                        *out = value;
                    }
                }
                Ok(())
            },
        )
    }

    pub fn forward_real(&mut self, input: ArrayViewD<'_, T>) -> Result<ArrayD<Complex<T>>> {
        checked_product(input.shape())?;
        let last = input.ndim() - 1;
        let length = input.shape()[last];
        let mut shape = input.shape().to_vec();
        shape[last] = length / 2 + 1;
        let mut output = filled(
            &shape,
            Complex::new(T::zero(), T::zero()),
            "packed real FFT",
        )?;
        self.forward_real_into(input, &mut output)?;
        Ok(output)
    }

    /// Fill a caller-owned packed-last-axis spectrum, preserving the real input.
    /// Only per-worker pencils are copied; no volume-sized staging array is made.
    pub fn forward_real_into(
        &mut self,
        input: ArrayViewD<'_, T>,
        output: &mut ArrayD<Complex<T>>,
    ) -> Result<()> {
        validate_packed(output.shape(), input.shape())?;
        let last = input.ndim() - 1;
        let length = input.shape()[last];
        let packed_len = length / 2 + 1;
        let plan = self.real_forward_plan(length);
        let scratch_len = plan.get_scratch_len();
        let pencil_len = if output.strides()[last] == 1 {
            0
        } else {
            packed_len
        };
        self.prepare_workers(pencil_len, scratch_len, length)?;
        let workers = &self.workers;
        for_each_lane(
            &self.pool,
            workers.len() == 1,
            input
                .lanes(Axis(last))
                .into_iter()
                .zip(output.lanes_mut(Axis(last))),
            |index, (lane, mut out)| -> Result<()> {
                let mut worker = workers[index]
                    .lock()
                    .map_err(|_| Error::Backend("FFT worker mutex poisoned".into()))?;
                let WorkerScratch {
                    pencil,
                    real,
                    scratch,
                } = &mut *worker;
                for (dst, &src) in real[..length].iter_mut().zip(lane.iter()) {
                    *dst = src;
                }
                if let Some(slice) = out.as_slice_mut() {
                    plan.process_with_scratch(
                        &mut real[..length],
                        slice,
                        &mut scratch[..scratch_len],
                    )
                    .map_err(|error| Error::Backend(format!("real forward FFT: {error}")))?;
                } else {
                    plan.process_with_scratch(
                        &mut real[..length],
                        &mut pencil[..packed_len],
                        &mut scratch[..scratch_len],
                    )
                    .map_err(|error| Error::Backend(format!("real forward FFT: {error}")))?;
                    for (dst, &src) in out.iter_mut().zip(&pencil[..packed_len]) {
                        *dst = src;
                    }
                }
                Ok(())
            },
        )?;
        for axis in 0..last {
            self.transform_axis(output, axis, false)?;
        }
        Ok(())
    }

    pub fn inverse_real(
        &mut self,
        input: ArrayViewD<'_, Complex<T>>,
        full_shape: &[usize],
    ) -> Result<ArrayD<T>> {
        validate_packed(input.shape(), full_shape)?;
        let mut packed = filled(
            input.shape(),
            Complex::new(T::zero(), T::zero()),
            "inverse packed FFT copy",
        )?;
        for (out, &value) in packed.iter_mut().zip(input.iter()) {
            *out = value;
        }
        let mut output = filled(full_shape, T::zero(), "inverse real FFT")?;
        self.inverse_real_into(&mut packed, &mut output)?;
        Ok(output)
    }

    /// Destructively invert packed data into a reused full real array.
    /// The output shape retains the odd/even last-axis distinction, and the full
    /// multidimensional normalization is applied exactly once after the real FFT.
    pub fn inverse_real_into(
        &mut self,
        packed: &mut ArrayD<Complex<T>>,
        output: &mut ArrayD<T>,
    ) -> Result<()> {
        validate_packed(packed.shape(), output.shape())?;
        let last = output.ndim() - 1;
        let length = output.shape()[last];
        let packed_len = length / 2 + 1;
        let scale = T::one()
            / T::from_usize(checked_product(output.shape())?)
                .ok_or_else(|| Error::Overflow("real inverse normalization precision".into()))?;
        for axis in 0..last {
            self.transform_axis(packed, axis, true)?;
        }
        let plan = self.real_inverse_plan(length);
        let scratch_len = plan.get_scratch_len();
        let pencil_len = if packed.strides()[last] == 1 {
            0
        } else {
            packed_len
        };
        let real_len = if output.strides()[last] == 1 {
            0
        } else {
            length
        };
        self.prepare_workers(pencil_len, scratch_len, real_len)?;
        let workers = &self.workers;
        for_each_lane(
            &self.pool,
            workers.len() == 1,
            packed
                .lanes_mut(Axis(last))
                .into_iter()
                .zip(output.lanes_mut(Axis(last))),
            |index, (mut lane, mut out)| -> Result<()> {
                let mut worker = workers[index]
                    .lock()
                    .map_err(|_| Error::Backend("FFT worker mutex poisoned".into()))?;
                let WorkerScratch {
                    pencil,
                    real,
                    scratch,
                } = &mut *worker;
                let packed = if lane.is_standard_layout() {
                    lane.as_slice_mut().ok_or_else(|| {
                        Error::Backend("inverse packed pencil is not contiguous".into())
                    })?
                } else {
                    for (dst, &src) in pencil[..packed_len].iter_mut().zip(lane.iter()) {
                        *dst = src;
                    }
                    &mut pencil[..packed_len]
                };
                // Enforce real boundary bins only after undoing every other
                // axis: their multidimensional spectra are not individually real.
                packed[0].im = T::zero();
                if length % 2 == 0 {
                    packed[length / 2].im = T::zero();
                }
                if let Some(slice) = out.as_slice_mut() {
                    plan.process_with_scratch(packed, slice, &mut scratch[..scratch_len])
                        .map_err(|error| Error::Backend(format!("real inverse FFT: {error}")))?;
                    for value in slice {
                        *value = *value * scale;
                    }
                } else {
                    plan.process_with_scratch(
                        packed,
                        &mut real[..length],
                        &mut scratch[..scratch_len],
                    )
                    .map_err(|error| Error::Backend(format!("real inverse FFT: {error}")))?;
                    for (dst, &src) in out.iter_mut().zip(&real[..length]) {
                        *dst = src * scale;
                    }
                }
                Ok(())
            },
        )
    }

    pub fn forward_full(&mut self, input: ArrayViewD<'_, T>) -> Result<ArrayD<Complex<T>>> {
        let shape = input.shape().to_vec();
        expand_hermitian(self.forward_real(input)?.view(), &shape)
    }
}

fn validate_axes(shape: &[usize], axes: &[usize]) -> Result<()> {
    for (position, &axis) in axes.iter().enumerate() {
        if axis >= shape.len() || axes[..position].contains(&axis) {
            return Err(Error::InvalidInput(
                "FFT axes must be unique and within rank".into(),
            ));
        }
    }
    Ok(())
}

fn validate_packed(packed: &[usize], full: &[usize]) -> Result<()> {
    checked_product(full)?;
    if packed.len() != full.len()
        || packed[..full.len() - 1] != full[..full.len() - 1]
        || packed[full.len() - 1] != full[full.len() - 1] / 2 + 1
    {
        return Err(Error::Metadata(
            "packed FFT dimensions do not match stored full shape".into(),
        ));
    }
    Ok(())
}

/// Expand by negating *every* frequency coordinate before conjugation.
pub fn expand_hermitian<T: Real>(
    packed: ArrayViewD<'_, Complex<T>>,
    full_shape: &[usize],
) -> Result<ArrayD<Complex<T>>> {
    validate_packed(packed.shape(), full_shape)?;
    let last = full_shape.len() - 1;
    let mut output = filled(
        full_shape,
        Complex::new(T::zero(), T::zero()),
        "full Hermitian spectrum",
    )?;
    let mut source = vec![0; full_shape.len()];
    for (index, out) in output.indexed_iter_mut() {
        if index[last] <= full_shape[last] / 2 {
            *out = packed[index.clone()];
        } else {
            for axis in 0..full_shape.len() {
                source[axis] = (full_shape[axis] - index[axis]) % full_shape[axis];
            }
            *out = packed[IxDyn(&source)].conj();
        }
    }
    Ok(output)
}

pub fn pack_full<T: Real>(full: ArrayViewD<'_, Complex<T>>) -> Result<ArrayD<Complex<T>>> {
    checked_product(full.shape())?;
    let mut shape = full.shape().to_vec();
    let last = shape.len() - 1;
    shape[last] = shape[last] / 2 + 1;
    let mut packed = filled(
        &shape,
        Complex::new(T::zero(), T::zero()),
        "packed Fourier band",
    )?;
    for (index, out) in packed.indexed_iter_mut() {
        *out = full[index];
    }
    Ok(packed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_workspace_preflight_plans_without_allocating_worker_buffers() {
        let mut fft = FftEngine::<f64>::new(Some(2)).unwrap();
        assert!(fft.real_workspace_bytes(&[3, 5, 8]).unwrap() > 0);
        assert_eq!(fft.real_forward.len(), 1);
        assert_eq!(fft.real_inverse.len(), 1);
        assert!(fft.real_forward.contains_key(&8));
        assert!(fft.real_inverse.contains_key(&8));
        assert_eq!(fft.complex.len(), 4);
        for &length in &[3, 5] {
            assert!(fft.complex.contains_key(&(length, false)));
            assert!(fft.complex.contains_key(&(length, true)));
        }
        for worker in &fft.workers {
            let worker = worker.lock().unwrap();
            assert_eq!(worker.pencil.capacity(), 0);
            assert_eq!(worker.scratch.capacity(), 0);
            assert_eq!(worker.real.capacity(), 0);
        }
    }

    #[test]
    fn ladder_preflight_retains_independent_worker_maxima_and_all_plans() {
        let shapes = [vec![17, 8], vec![3, 15]];
        let mut fft = FftEngine::<f64>::new(Some(2)).unwrap();
        let required = fft
            .real_workspace_bytes_for_shapes(shapes.iter().map(Vec::as_slice))
            .unwrap();
        for worker in &fft.workers {
            let worker = worker.lock().unwrap();
            assert!(
                worker.pencil.is_empty() && worker.scratch.is_empty() && worker.real.is_empty()
            );
        }
        for shape in &shapes {
            let input = ArrayD::from_elem(IxDyn(shape), 1.0);
            let spectrum = fft.forward_real(input.view()).unwrap();
            fft.inverse_real(spectrum.view(), shape).unwrap();
        }
        assert_eq!(
            fft.real_workspace_bytes_for_shapes(shapes.iter().map(Vec::as_slice))
                .unwrap(),
            required
        );
        assert_eq!(fft.real_forward.len(), 2);
        assert_eq!(fft.real_inverse.len(), 2);
        assert_eq!(fft.complex.len(), 4);
    }
}
