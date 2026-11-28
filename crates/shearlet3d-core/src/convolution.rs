//! Zero-extended linear convolution, with MATLAB-compatible output crops.
//!
//! This uses the convolution theorem, not circular convolution on the input lattice.
//! Prepared full transforms retain the input spectrum across
//! filters. All-axis real transforms use packed spectra and reusable real staging;
//! `apply_into` also reuses the caller's possibly strided output. When full storage
//! cannot fit, overlap-save retains a spatial input copy and bounded FFT buffers;
//! its input tile FFTs must then be repeated for each filter.
use crate::error::{checked_bytes, checked_product};
use crate::fft::FftEngine;
use crate::options::{Backend, ExecutionOptions};
use crate::scalar::Real;
use crate::{Error, Result};
use ndarray::{
    Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD, ArrayViewMutD, Ix2, IxDyn, Slice, Zip,
};
use num_complex::Complex;
use std::mem::size_of;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ConvolutionShape {
    #[default]
    Full,
    Same,
    Valid,
}

/// Conservative numerical workspace, including output, retained FFT plans and
/// scratch, but excluding the caller's input/kernel and other transform stages.
#[derive(Clone, Debug)]
pub struct ConvolutionWorkspace {
    pub workspace_bytes: usize,
    /// Full-path requirement, or the irreducible full/tile minimum after fallback.
    pub minimum_bytes: usize,
    pub output_bytes: usize,
    pub fft_shape: Vec<usize>,
    /// Number of retained overlap-save samples per axis (not including halos).
    pub tile_shape: Vec<usize>,
    pub tiled: bool,
    /// Retained input-spectrum bytes; zero when tile input FFTs are repeated.
    pub cached_spectrum_bytes: usize,
    pub input_fft_reused: bool,
}

/// Smallest integer at least `minimum` whose prime factors are only 2, 3 and 5.
pub fn next_smooth_len(minimum: usize) -> Result<usize> {
    if minimum == 0 {
        return Err(Error::InvalidInput("FFT length must be positive".into()));
    }
    let mut best = None;
    let mut p2 = 1usize;
    loop {
        if best.is_some_and(|limit| p2 >= limit) {
            break;
        }
        let mut p3 = p2;
        loop {
            if best.is_some_and(|limit| p3 >= limit) {
                break;
            }
            let mut p5 = p3;
            loop {
                if p5 >= minimum {
                    best = Some(best.map_or(p5, |old: usize| old.min(p5)));
                    break;
                }
                match p5.checked_mul(5) {
                    Some(next) => p5 = next,
                    None => break,
                }
            }
            match p3.checked_mul(3) {
                Some(next) => p3 = next,
                None => break,
            }
        }
        match p2.checked_mul(2) {
            Some(next) => p2 = next,
            None => break,
        }
    }
    best.ok_or_else(|| Error::Overflow("no representable 2/3/5-smooth FFT length".into()))
}

#[derive(Clone)]
struct Geometry {
    input: Vec<usize>,
    kernel: Vec<usize>,
    axes: Vec<usize>,
    selected: Vec<bool>,
    full: Vec<usize>,
    output: Vec<usize>,
    crop: Vec<usize>,
}

impl Geometry {
    fn new(
        input: &[usize],
        kernel: &[usize],
        shape: ConvolutionShape,
        axes: Option<&[usize]>,
    ) -> Result<Self> {
        checked_product(input)?;
        checked_product(kernel)?;
        if input.len() != kernel.len() {
            return Err(Error::InvalidInput(
                "convolution operands must have equal rank".into(),
            ));
        }
        let axes = axes.map_or_else(|| (0..input.len()).collect(), |axes| axes.to_vec());
        let mut selected = vec![false; input.len()];
        for &axis in &axes {
            if axis >= input.len() || selected[axis] {
                return Err(Error::InvalidInput(
                    "convolution axes must be unique and in range".into(),
                ));
            }
            selected[axis] = true;
        }
        let mut full = input.to_vec();
        let mut output = input.to_vec();
        let mut crop = vec![0; input.len()];
        for axis in 0..input.len() {
            if selected[axis] {
                full[axis] = input[axis]
                    .checked_add(kernel[axis] - 1)
                    .ok_or_else(|| Error::Overflow("linear convolution length".into()))?;
                match shape {
                    ConvolutionShape::Full => output[axis] = full[axis],
                    ConvolutionShape::Same => crop[axis] = kernel[axis] / 2,
                    ConvolutionShape::Valid => {
                        crop[axis] = kernel[axis] - 1;
                        output[axis] = input[axis].checked_sub(kernel[axis] - 1).unwrap_or(0);
                    }
                }
            } else if input[axis] != kernel[axis] {
                return Err(Error::InvalidInput(format!(
                    "nonselected axis {axis} must match between operands"
                )));
            }
        }
        Ok(Self {
            input: input.to_vec(),
            kernel: kernel.to_vec(),
            axes,
            selected,
            full,
            output,
            crop,
        })
    }
}

fn add_bytes(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| Error::Overflow("convolution workspace".into()))
}

fn product(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |n, &axis| {
        n.checked_mul(axis)
            .ok_or_else(|| Error::Overflow("convolution shape product".into()))
    })
}

fn allocate<A: Clone>(shape: &[usize], value: A, context: &str) -> Result<ArrayD<A>> {
    let count = product(shape)?;
    let mut values = crate::shape::reserve(count, context)?;
    values.resize(count, value);
    Ok(ArrayD::from_shape_vec(IxDyn(shape), values)?)
}

fn own_view<A: Clone>(view: ArrayViewD<'_, A>) -> Result<ArrayD<A>> {
    let mut values = crate::shape::reserve(view.len(), "retained convolution input")?;
    values.extend(view.iter().cloned());
    Ok(ArrayD::from_shape_vec(IxDyn(view.shape()), values)?)
}

fn cpu_execution(execution: &ExecutionOptions) -> Result<()> {
    execution.validate()?;
    if execution.backend != Backend::Cpu {
        return Err(Error::Backend("prepared CPU convolution requires backend=cpu; use the backend-dispatched convolve functions for CUDA".into()));
    }
    Ok(())
}

struct Selection<T: Real> {
    workspace: ConvolutionWorkspace,
    engine: FftEngine<T>,
}

fn candidate<T: Real>(
    geometry: &Geometry,
    fft_shape: Vec<usize>,
    tiled: bool,
    complex: bool,
    execution: &ExecutionOptions,
) -> Result<Selection<T>> {
    let mut engine = FftEngine::<T>::new(execution.threads)?;
    let packed_real = !complex && geometry.axes.len() == geometry.input.len();
    let mut spectrum_shape = fft_shape.clone();
    if packed_real {
        let last = spectrum_shape.last_mut().expect("validated positive rank");
        *last = *last / 2 + 1;
    }
    let fft_bytes = checked_bytes(checked_product(&spectrum_shape)?, size_of::<Complex<T>>())?;
    let staging_bytes = if packed_real {
        checked_bytes(checked_product(&fft_shape)?, size_of::<T>())?
    } else {
        0
    };
    let output_bytes = checked_bytes(
        product(&geometry.output)?,
        if complex {
            size_of::<Complex<T>>()
        } else {
            size_of::<T>()
        },
    )?;
    let input_bytes = if tiled {
        checked_bytes(
            checked_product(&geometry.input)?,
            if complex {
                size_of::<Complex<T>>()
            } else {
                size_of::<T>()
            },
        )?
    } else {
        0
    };
    let scratch = if packed_real {
        engine.real_workspace_bytes(&fft_shape)?
    } else {
        engine.workspace_bytes(&fft_shape, &geometry.axes)?
    };
    let mut workspace_bytes = add_bytes(add_bytes(fft_bytes, fft_bytes)?, staging_bytes)?;
    workspace_bytes = add_bytes(add_bytes(workspace_bytes, output_bytes)?, input_bytes)?;
    workspace_bytes = add_bytes(workspace_bytes, scratch)?;
    // Shape/stride metadata and the reusable integer-coordinate buffers.
    workspace_bytes = add_bytes(
        workspace_bytes,
        checked_bytes(geometry.input.len(), 32 * size_of::<usize>())?,
    )?;
    let tile_shape = fft_shape
        .iter()
        .enumerate()
        .map(|(axis, &n)| {
            if geometry.selected[axis] {
                n - geometry.kernel[axis] + 1
            } else {
                n
            }
        })
        .collect();
    Ok(Selection {
        workspace: ConvolutionWorkspace {
            workspace_bytes,
            minimum_bytes: workspace_bytes,
            output_bytes,
            fft_shape,
            tile_shape,
            tiled,
            cached_spectrum_bytes: if tiled { 0 } else { fft_bytes },
            input_fft_reused: !tiled,
        },
        engine,
    })
}

fn tiled_fft_shape(geometry: &Geometry, candidate: &[usize]) -> Result<Vec<usize>> {
    candidate
        .iter()
        .enumerate()
        .map(|(axis, &n)| {
            if geometry.selected[axis] {
                let linear = n
                    .checked_add(geometry.kernel[axis] - 1)
                    .ok_or_else(|| Error::Overflow("overlap-save FFT length".into()))?;
                next_smooth_len(linear)
            } else {
                Ok(n)
            }
        })
        .collect()
}

fn select_workspace<T: Real>(
    geometry: &Geometry,
    complex: bool,
    execution: &ExecutionOptions,
) -> Result<Selection<T>> {
    cpu_execution(execution)?;
    if geometry.output.contains(&0) {
        return Ok(Selection {
            workspace: ConvolutionWorkspace {
                workspace_bytes: 0,
                minimum_bytes: 0,
                output_bytes: 0,
                fft_shape: Vec::new(),
                tile_shape: Vec::new(),
                tiled: false,
                cached_spectrum_bytes: 0,
                input_fft_reused: true,
            },
            engine: FftEngine::new(execution.threads)?,
        });
    }
    let full_fft = geometry
        .full
        .iter()
        .enumerate()
        .map(|(axis, &n)| {
            if geometry.selected[axis] {
                next_smooth_len(n)
            } else {
                Ok(n)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let full = candidate::<T>(geometry, full_fft, false, complex, execution)?;
    if execution
        .memory_limit_bytes
        .is_none_or(|limit| full.workspace.workspace_bytes <= limit)
    {
        return Ok(full);
    }
    // Dropping each rejected engine also drops plans for the rejected lengths.
    let full_bytes = full.workspace.workspace_bytes;
    drop(full);
    let minimum = candidate::<T>(
        geometry,
        tiled_fft_shape(geometry, &vec![1; geometry.input.len()])?,
        true,
        complex,
        execution,
    )?;
    let minimum_bytes = minimum.workspace.workspace_bytes.min(full_bytes);
    let limit = execution
        .memory_limit_bytes
        .expect("full workspace only rejected with a limit");
    if minimum.workspace.workspace_bytes > limit {
        return Err(Error::Memory {
            required: minimum_bytes, available: limit,
            context: "linear convolution irreducible workspace (minimum of full and halo-complete overlap-save storage, including output and FFT scratch)".into(),
        });
    }
    drop(minimum);
    let mut tile = geometry.input.clone();
    loop {
        let longest = tile
            .iter()
            .enumerate()
            .filter(|(_, n)| **n > 1)
            .max_by_key(|&(axis, n)| (*n, std::cmp::Reverse(axis)))
            .map(|(axis, _)| axis)
            .ok_or_else(|| Error::Memory {
                required: minimum_bytes,
                available: limit,
                context: "linear convolution irreducible workspace".into(),
            })?;
        tile[longest] = tile[longest].div_ceil(2);
        let mut selected = candidate::<T>(
            geometry,
            tiled_fft_shape(geometry, &tile)?,
            true,
            complex,
            execution,
        )?;
        if selected.workspace.workspace_bytes <= limit {
            selected.workspace.minimum_bytes = minimum_bytes;
            return Ok(selected);
        }
        drop(selected);
    }
}

pub fn convolution_workspace<T: Real>(
    input_shape: &[usize],
    kernel_shape: &[usize],
    shape: ConvolutionShape,
    axes: Option<&[usize]>,
    execution: &ExecutionOptions,
) -> Result<ConvolutionWorkspace> {
    let geometry = Geometry::new(input_shape, kernel_shape, shape, axes)?;
    Ok(select_workspace::<T>(&geometry, false, execution)?.workspace)
}

pub fn convolution_workspace_complex<T: Real>(
    input_shape: &[usize],
    kernel_shape: &[usize],
    shape: ConvolutionShape,
    axes: Option<&[usize]>,
    execution: &ExecutionOptions,
) -> Result<ConvolutionWorkspace> {
    let geometry = Geometry::new(input_shape, kernel_shape, shape, axes)?;
    Ok(select_workspace::<T>(&geometry, true, execution)?.workspace)
}

pub struct Convolver<T: Real> {
    execution: ExecutionOptions,
    marker: std::marker::PhantomData<T>,
}

impl<T: Real> Convolver<T> {
    pub fn new(execution: ExecutionOptions) -> Result<Self> {
        cpu_execution(&execution)?;
        Ok(Self {
            execution,
            marker: std::marker::PhantomData,
        })
    }

    pub fn prepare(
        &mut self,
        input: ArrayViewD<'_, T>,
        kernel_shape: &[usize],
        shape: ConvolutionShape,
    ) -> Result<PreparedConvolution<T>> {
        self.prepare_axes(input, kernel_shape, shape, None)
    }

    pub fn prepare_axes(
        &mut self,
        input: ArrayViewD<'_, T>,
        kernel_shape: &[usize],
        shape: ConvolutionShape,
        axes: Option<&[usize]>,
    ) -> Result<PreparedConvolution<T>> {
        Ok(PreparedConvolution {
            inner: CorePrepared::new(
                InputView::Real(input),
                kernel_shape,
                shape,
                axes,
                &self.execution,
            )?,
        })
    }
}

/// Packed (last axis halved) spectrum of a zero-extended real input.
pub(crate) struct InputSpectrum<T: Real> {
    pub data: ArrayD<Complex<T>>,
    pub fft_shape: Vec<usize>,
    pub crop: Vec<usize>,
    pub output: Vec<usize>,
}

pub struct PreparedConvolution<T: Real> {
    inner: CorePrepared<T>,
}

impl<T: Real> PreparedConvolution<T> {
    pub fn apply(&mut self, kernel: ArrayViewD<'_, T>) -> Result<ArrayD<T>> {
        self.inner
            .apply(InputView::Real(kernel), T::zero(), |value| value.re)
    }

    /// Fill an exactly shaped output view without allocating an output or repeating
    /// the full-path input FFT. Both kernel and output may be arbitrarily strided.
    pub fn apply_into(
        &mut self,
        kernel: ArrayViewD<'_, T>,
        output: ArrayViewMutD<'_, T>,
    ) -> Result<()> {
        self.inner
            .apply_into(InputView::Real(kernel), output, |value| value.re)
    }

    pub fn workspace(&self) -> &ConvolutionWorkspace {
        &self.inner.workspace
    }

    /// Give up this plan and keep only what a set of parallel workers needs: the
    /// packed input spectrum with its FFT shape and output crop. `None` for the
    /// overlap-save path, which retains no whole-input spectrum.
    pub(crate) fn into_input_spectrum(self) -> Option<InputSpectrum<T>> {
        let inner = self.inner;
        if inner.workspace.tiled || inner.real_work.is_none() {
            return None;
        }
        Some(InputSpectrum {
            data: inner.spectrum,
            fft_shape: inner.workspace.fft_shape,
            crop: inner.geometry.crop,
            output: inner.geometry.output,
        })
    }
    pub fn output_shape(&self) -> &[usize] {
        &self.inner.geometry.output
    }
}

enum InputView<'a, T: Real> {
    Real(ArrayViewD<'a, T>),
    Complex(ArrayViewD<'a, Complex<T>>),
}

impl<T: Real> InputView<'_, T> {
    fn shape(&self) -> &[usize] {
        match self {
            Self::Real(a) => a.shape(),
            Self::Complex(a) => a.shape(),
        }
    }
    fn get(&self, index: &[usize]) -> Complex<T> {
        match self {
            Self::Real(a) => Complex::new(a[index], T::zero()),
            Self::Complex(a) => a[index],
        }
    }
    fn own(&self) -> Result<OwnedInput<T>> {
        match self {
            Self::Real(a) => Ok(OwnedInput::Real(own_view(a.view())?)),
            Self::Complex(a) => Ok(OwnedInput::Complex(own_view(a.view())?)),
        }
    }
}

enum OwnedInput<T: Real> {
    Real(ArrayD<T>),
    Complex(ArrayD<Complex<T>>),
}

impl<T: Real> OwnedInput<T> {
    fn view(&self) -> InputView<'_, T> {
        match self {
            Self::Real(a) => InputView::Real(a.view()),
            Self::Complex(a) => InputView::Complex(a.view()),
        }
    }
}

struct Indices {
    local: Vec<usize>,
    source: Vec<usize>,
    destination: Vec<usize>,
    extent: Vec<usize>,
}

impl Indices {
    fn new(rank: usize) -> Self {
        Self {
            local: vec![0; rank],
            source: vec![0; rank],
            destination: vec![0; rank],
            extent: vec![0; rank],
        }
    }
}

struct CorePrepared<T: Real> {
    geometry: Geometry,
    workspace: ConvolutionWorkspace,
    engine: FftEngine<T>,
    spectrum: ArrayD<Complex<T>>,
    work: ArrayD<Complex<T>>,
    real_work: Option<ArrayD<T>>,
    spatial: Option<OwnedInput<T>>,
    indices: Indices,
    origin: Vec<usize>,
    global: Vec<usize>,
    last_batch: Vec<usize>,
}

impl<T: Real> CorePrepared<T> {
    fn new(
        input: InputView<'_, T>,
        kernel_shape: &[usize],
        shape: ConvolutionShape,
        axes: Option<&[usize]>,
        execution: &ExecutionOptions,
    ) -> Result<Self> {
        let geometry = Geometry::new(input.shape(), kernel_shape, shape, axes)?;
        let complex = matches!(&input, InputView::Complex(_));
        let Selection {
            workspace,
            mut engine,
        } = select_workspace::<T>(&geometry, complex, execution)?;
        let empty = geometry.output.contains(&0);
        let packed_real = !empty && !complex && geometry.axes.len() == geometry.input.len();
        let zero = Complex::new(T::zero(), T::zero());
        let mut storage_shape = if empty {
            vec![0; geometry.input.len()]
        } else {
            workspace.fft_shape.clone()
        };
        if packed_real {
            let last = storage_shape.last_mut().expect("validated positive rank");
            *last = *last / 2 + 1;
        }
        let mut spectrum = allocate(&storage_shape, zero, "convolution input/kernel spectrum")?;
        let work = allocate(
            &storage_shape,
            zero,
            "convolution product/inverse workspace",
        )?;
        let mut real_work = if packed_real {
            Some(allocate(
                &workspace.fft_shape,
                T::zero(),
                "convolution real staging",
            )?)
        } else {
            None
        };
        let mut indices = Indices::new(geometry.input.len());
        let origin = vec![0; geometry.input.len()];
        let spatial = if empty {
            None
        } else if workspace.tiled {
            Some(input.own()?)
        } else {
            if let Some(real) = real_work.as_mut() {
                let InputView::Real(input) = &input else {
                    unreachable!("real staging requires a real input")
                };
                fill_real_unshifted(real, &workspace.fft_shape, input.view(), &mut indices);
                engine.forward_real_into(real.view(), &mut spectrum)?;
            } else {
                fill_unshifted(
                    &mut spectrum,
                    &workspace.fft_shape,
                    &input,
                    &origin,
                    &geometry.selected,
                    &mut indices,
                );
                engine.transform_complex_axes(&mut spectrum, &geometry.axes, false)?;
            }
            None
        };
        let global = origin.clone();
        let last_batch = origin.clone();
        Ok(Self {
            geometry,
            workspace,
            engine,
            spectrum,
            work,
            real_work,
            spatial,
            indices,
            origin,
            global,
            last_batch,
        })
    }

    fn apply<O: Clone>(
        &mut self,
        kernel: InputView<'_, T>,
        zero: O,
        project: impl Fn(Complex<T>) -> O,
    ) -> Result<ArrayD<O>> {
        if kernel.shape() != self.geometry.kernel {
            return Err(Error::InvalidInput(
                "prepared convolution kernel shape changed".into(),
            ));
        }
        let mut output = allocate(&self.geometry.output, zero, "convolution output")?;
        self.apply_into(kernel, output.view_mut(), project)?;
        Ok(output)
    }

    fn apply_into<O>(
        &mut self,
        kernel: InputView<'_, T>,
        mut output: ArrayViewMutD<'_, O>,
        project: impl Fn(Complex<T>) -> O,
    ) -> Result<()> {
        if kernel.shape() != self.geometry.kernel {
            return Err(Error::InvalidInput(
                "prepared convolution kernel shape changed".into(),
            ));
        }
        if output.shape() != self.geometry.output {
            return Err(Error::InvalidInput(
                "prepared convolution output shape changed".into(),
            ));
        }
        if output.is_empty() {
            return Ok(());
        }
        let rank = self.geometry.input.len();
        self.origin.fill(0);
        if let Some(real) = self.real_work.as_mut() {
            let InputView::Real(kernel) = kernel else {
                unreachable!("real staging requires a real kernel")
            };
            let real_project = |value| project(Complex::new(value, T::zero()));
            if !self.workspace.tiled {
                fill_real_unshifted(real, &self.workspace.fft_shape, kernel, &mut self.indices);
                self.engine.forward_real_into(real.view(), &mut self.work)?;
                for (value, &input) in self.work.iter_mut().zip(self.spectrum.iter()) {
                    *value = *value * input;
                }
                self.engine.inverse_real_into(&mut self.work, real)?;
                copy_crop(
                    real,
                    &mut output,
                    &self.geometry.output,
                    &self.geometry.crop,
                    &real_project,
                    &mut self.indices,
                );
                return Ok(());
            }
            // All axes are selected, so one kernel spectrum serves every tile.
            fill_real_unshifted(real, &self.workspace.fft_shape, kernel, &mut self.indices);
            self.engine
                .forward_real_into(real.view(), &mut self.spectrum)?;
            let OwnedInput::Real(input) = self.spatial.as_ref().expect("tiled input is retained")
            else {
                unreachable!("real staging requires a real retained input")
            };
            loop {
                for axis in 0..rank {
                    self.global[axis] = self.origin[axis] + self.geometry.crop[axis];
                }
                fill_real_overlap(
                    real,
                    &self.workspace.fft_shape,
                    input.view(),
                    &self.global,
                    &self.geometry,
                    &mut self.indices,
                );
                self.engine.forward_real_into(real.view(), &mut self.work)?;
                for (value, &filter) in self.work.iter_mut().zip(self.spectrum.iter()) {
                    *value = *value * filter;
                }
                self.engine.inverse_real_into(&mut self.work, real)?;
                copy_tile(
                    real,
                    &mut output,
                    &self.origin,
                    &self.workspace.tile_shape,
                    &self.geometry,
                    &real_project,
                    &mut self.indices,
                );
                if !advance_tile(
                    &mut self.origin,
                    &self.geometry.output,
                    &self.workspace.tile_shape,
                ) {
                    break;
                }
            }
            return Ok(());
        }
        if !self.workspace.tiled {
            fill_unshifted(
                &mut self.work,
                &self.workspace.fft_shape,
                &kernel,
                &self.origin,
                &self.geometry.selected,
                &mut self.indices,
            );
            self.engine
                .transform_complex_axes(&mut self.work, &self.geometry.axes, false)?;
            for (value, &input) in self.work.iter_mut().zip(self.spectrum.iter()) {
                *value = *value * input;
            }
            self.engine
                .transform_complex_axes(&mut self.work, &self.geometry.axes, true)?;
            copy_crop(
                &self.work,
                &mut output,
                &self.geometry.output,
                &self.geometry.crop,
                &project,
                &mut self.indices,
            );
            return Ok(());
        }
        let input = self
            .spatial
            .as_ref()
            .expect("tiled input is retained")
            .view();
        let origin = &mut self.origin;
        let global = &mut self.global;
        let mut first_batch = true;
        loop {
            for axis in 0..rank {
                global[axis] = origin[axis] + self.geometry.crop[axis];
            }
            // Along nonconvolved axes each batch has its own kernel. Reuse its
            // kernel spectrum for successive tiles whenever that batch is unchanged.
            let batch_changed = first_batch
                || (0..rank).any(|axis| {
                    !self.geometry.selected[axis] && self.last_batch[axis] != origin[axis]
                });
            if batch_changed {
                fill_unshifted(
                    &mut self.spectrum,
                    &self.workspace.fft_shape,
                    &kernel,
                    origin,
                    &self.geometry.selected,
                    &mut self.indices,
                );
                self.engine.transform_complex_axes(
                    &mut self.spectrum,
                    &self.geometry.axes,
                    false,
                )?;
                self.last_batch.copy_from_slice(origin);
                first_batch = false;
            }
            fill_overlap(
                &mut self.work,
                &self.workspace.fft_shape,
                &input,
                global,
                &self.geometry,
                &mut self.indices,
            );
            self.engine
                .transform_complex_axes(&mut self.work, &self.geometry.axes, false)?;
            for (value, &filter) in self.work.iter_mut().zip(self.spectrum.iter()) {
                *value = *value * filter;
            }
            self.engine
                .transform_complex_axes(&mut self.work, &self.geometry.axes, true)?;
            copy_tile(
                &self.work,
                &mut output,
                origin,
                &self.workspace.tile_shape,
                &self.geometry,
                &project,
                &mut self.indices,
            );
            if !advance_tile(origin, &self.geometry.output, &self.workspace.tile_shape) {
                break;
            }
        }
        Ok(())
    }
}

// All traversal is logical C order and accepts arbitrarily strided operand views.
fn increment(index: &mut [usize], shape: &[usize]) {
    for axis in (0..index.len()).rev() {
        index[axis] += 1;
        if index[axis] < shape[axis] {
            return;
        }
        index[axis] = 0;
    }
}

fn fill_real_unshifted<T: Real>(
    target: &mut ArrayD<T>,
    _shape: &[usize],
    source: ArrayViewD<'_, T>,
    _indices: &mut Indices,
) {
    // Zero-extend: the source occupies the low corner of the FFT volume.
    target.fill(T::zero());
    target
        .slice_each_axis_mut(|axis| Slice::from(0..source.len_of(axis.axis)))
        .assign(&source);
}

fn fill_real_overlap<T: Real>(
    target: &mut ArrayD<T>,
    shape: &[usize],
    source: ArrayViewD<'_, T>,
    global: &[usize],
    geometry: &Geometry,
    indices: &mut Indices,
) {
    let Indices {
        local,
        source: index,
        ..
    } = indices;
    local.fill(0);
    for value in target.iter_mut() {
        let mut inside = true;
        for axis in 0..shape.len() {
            let halo = geometry.kernel[axis] - 1;
            let coordinate = if local[axis] < halo {
                global[axis].checked_sub(halo - local[axis])
            } else {
                global[axis].checked_add(local[axis] - halo)
            };
            if let Some(coordinate) = coordinate.filter(|&n| n < geometry.input[axis]) {
                index[axis] = coordinate;
            } else {
                inside = false;
            }
        }
        *value = if inside {
            source[&index[..]]
        } else {
            T::zero()
        };
        increment(local, shape);
    }
}

fn fill_unshifted<T: Real>(
    target: &mut ArrayD<Complex<T>>,
    shape: &[usize],
    source: &InputView<'_, T>,
    batch_origin: &[usize],
    selected: &[bool],
    indices: &mut Indices,
) {
    let Indices {
        local,
        source: index,
        ..
    } = indices;
    local.fill(0);
    for value in target.iter_mut() {
        let mut inside = true;
        for axis in 0..shape.len() {
            index[axis] = if selected[axis] {
                local[axis]
            } else {
                batch_origin[axis] + local[axis]
            };
            inside &= index[axis] < source.shape()[axis];
        }
        *value = if inside {
            source.get(index)
        } else {
            Complex::new(T::zero(), T::zero())
        };
        increment(local, shape);
    }
}

fn fill_overlap<T: Real>(
    target: &mut ArrayD<Complex<T>>,
    shape: &[usize],
    source: &InputView<'_, T>,
    global: &[usize],
    geometry: &Geometry,
    indices: &mut Indices,
) {
    let Indices {
        local,
        source: index,
        ..
    } = indices;
    local.fill(0);
    for value in target.iter_mut() {
        let mut inside = true;
        for axis in 0..shape.len() {
            let halo = if geometry.selected[axis] {
                geometry.kernel[axis] - 1
            } else {
                0
            };
            let coordinate = if local[axis] < halo {
                global[axis].checked_sub(halo - local[axis])
            } else {
                global[axis].checked_add(local[axis] - halo)
            };
            if let Some(coordinate) = coordinate.filter(|&n| n < geometry.input[axis]) {
                index[axis] = coordinate;
            } else {
                inside = false;
            }
        }
        *value = if inside {
            source.get(index)
        } else {
            Complex::new(T::zero(), T::zero())
        };
        increment(local, shape);
    }
}

fn copy_crop<A: Copy, O>(
    source: &ArrayD<A>,
    output: &mut ArrayViewMutD<'_, O>,
    shape: &[usize],
    crop: &[usize],
    project: &impl Fn(A) -> O,
    _indices: &mut Indices,
) {
    let window = source.slice_each_axis(|axis| {
        Slice::from(crop[axis.axis.index()]..crop[axis.axis.index()] + shape[axis.axis.index()])
    });
    Zip::from(output)
        .and(&window)
        .for_each(|value, &sample| *value = project(sample));
}

fn copy_tile<A: Copy, O>(
    source: &ArrayD<A>,
    output: &mut ArrayViewMutD<'_, O>,
    origin: &[usize],
    tile: &[usize],
    geometry: &Geometry,
    project: &impl Fn(A) -> O,
    indices: &mut Indices,
) {
    let Indices {
        local,
        source: src,
        destination: dst,
        extent,
    } = indices;
    local.fill(0);
    for axis in 0..origin.len() {
        extent[axis] = tile[axis].min(geometry.output[axis] - origin[axis]);
    }
    loop {
        for axis in 0..origin.len() {
            src[axis] = local[axis]
                + if geometry.selected[axis] {
                    geometry.kernel[axis] - 1
                } else {
                    0
                };
            dst[axis] = origin[axis] + local[axis];
        }
        output[&dst[..]] = project(source[&src[..]]);
        increment(local, extent);
        if local.iter().all(|&n| n == 0) {
            break;
        }
    }
}

fn advance_tile(origin: &mut [usize], shape: &[usize], tile: &[usize]) -> bool {
    for axis in (0..origin.len()).rev() {
        // Avoid adding a full step past the representable shape boundary.
        if tile[axis] < shape[axis] - origin[axis] {
            origin[axis] += tile[axis];
            return true;
        }
        origin[axis] = 0;
    }
    false
}

pub fn convolve<T: Real>(
    a: ArrayViewD<'_, T>,
    b: ArrayViewD<'_, T>,
    shape: ConvolutionShape,
    axes: Option<&[usize]>,
    execution: &ExecutionOptions,
) -> Result<ArrayD<T>> {
    if matches!(execution.backend, Backend::Cuda(_)) {
        #[cfg(feature = "cuda")]
        {
            return crate::backend::cuda::convolve(a, b, shape, axes, execution);
        }
        #[cfg(not(feature = "cuda"))]
        {
            return Err(Error::Backend(
                "CUDA convolution requires building with the cuda feature and a CUDA runtime"
                    .into(),
            ));
        }
    }
    let mut prepared = CorePrepared::new(InputView::Real(a), b.shape(), shape, axes, execution)?;
    prepared.apply(InputView::Real(b), T::zero(), |value| value.re)
}

pub fn convolve_complex<T: Real>(
    a: ArrayViewD<'_, Complex<T>>,
    b: ArrayViewD<'_, Complex<T>>,
    shape: ConvolutionShape,
    axes: Option<&[usize]>,
    execution: &ExecutionOptions,
) -> Result<ArrayD<Complex<T>>> {
    if matches!(execution.backend, Backend::Cuda(_)) {
        #[cfg(feature = "cuda")]
        {
            return crate::backend::cuda::convolve_complex(a, b, shape, axes, execution);
        }
        #[cfg(not(feature = "cuda"))]
        {
            return Err(Error::Backend(
                "CUDA convolution requires building with the cuda feature and a CUDA runtime"
                    .into(),
            ));
        }
    }
    let mut prepared = CorePrepared::new(InputView::Complex(a), b.shape(), shape, axes, execution)?;
    prepared.apply(
        InputView::Complex(b),
        Complex::new(T::zero(), T::zero()),
        |value| value,
    )
}

/// Apply the column kernel and then the row kernel, with the current image as
/// the first operand in *both* passes. In particular, even-kernel `same` crops
/// cannot be implemented by exchanging the image and filter operands.
pub fn convolve_separable<T: Real>(
    a: ArrayView2<'_, T>,
    h0: ArrayView1<'_, T>,
    h1: ArrayView1<'_, T>,
    shape: ConvolutionShape,
    execution: &ExecutionOptions,
) -> Result<Array2<T>> {
    if matches!(execution.backend, Backend::Cuda(_)) {
        #[cfg(feature = "cuda")]
        {
            return crate::backend::cuda::convolve_separable(a, h0, h1, shape, execution);
        }
        #[cfg(not(feature = "cuda"))]
        {
            return Err(Error::Backend(
                "CUDA convolution requires building with the cuda feature and a CUDA runtime"
                    .into(),
            ));
        }
    }
    checked_product(a.shape())?;
    checked_product(h0.shape())?;
    checked_product(h1.shape())?;
    let rows = a.nrows();
    let cols = a.ncols();
    let column_len = h0.len();
    let row_len = h1.len();
    // Singleton support on the other axis allows both passes to use the exact
    // N-D implementation without materializing replicated per-batch kernels.
    let column = h0.insert_axis(ndarray::Axis(1));
    let row = h1.insert_axis(ndarray::Axis(0));
    let intermediate = convolve(a.into_dyn(), column.into_dyn(), shape, None, execution)?;
    if intermediate.is_empty() {
        let rows = match shape {
            ConvolutionShape::Full => rows
                .checked_add(column_len - 1)
                .ok_or_else(|| Error::Overflow("separable output rows".into()))?,
            ConvolutionShape::Same => rows,
            ConvolutionShape::Valid => rows.checked_sub(column_len - 1).unwrap_or(0),
        };
        let cols = match shape {
            ConvolutionShape::Full => cols
                .checked_add(row_len - 1)
                .ok_or_else(|| Error::Overflow("separable output columns".into()))?,
            ConvolutionShape::Same => cols,
            ConvolutionShape::Valid => cols.checked_sub(row_len - 1).unwrap_or(0),
        };
        return Ok(Array2::from_elem((rows, cols), T::zero()));
    }
    Ok(
        convolve(intermediate.view(), row.into_dyn(), shape, None, execution)?
            .into_dimensionality::<Ix2>()?,
    )
}
