// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{
    device::{Arg, Buffer, CudaArray, Device, add, as_bytes, backend, bytes, memory, product},
    fft::{FftLayout, FftNd},
};
use crate::{
    Error, Result, convolution::ConvolutionShape, options::ExecutionOptions, scalar::Real,
};
use ndarray::{Array2, ArrayD, ArrayView1, ArrayView2, ArrayViewD, Ix2, IxDyn};
use num_complex::Complex;
use std::sync::Arc;

fn smooth(n: usize) -> Result<usize> {
    let mut best = usize::MAX;
    let mut a = 1usize;
    loop {
        let mut b = a;
        loop {
            let mut c = b;
            loop {
                if c >= n {
                    best = best.min(c);
                    break;
                }
                let Some(v) = c.checked_mul(5) else { break };
                c = v;
            }
            let Some(v) = b.checked_mul(3) else { break };
            if v >= best {
                break;
            }
            b = v;
        }
        let Some(v) = a.checked_mul(2) else { break };
        if v >= best {
            break;
        }
        a = v;
    }
    if best == usize::MAX {
        Err(Error::Overflow("5-smooth CUDA FFT length".into()))
    } else {
        Ok(best)
    }
}
fn axes(rank: usize, selected: Option<&[usize]>) -> Result<Vec<bool>> {
    let mut result = vec![false; rank];
    if let Some(indices) = selected {
        for &a in indices {
            if a >= rank || result[a] {
                return Err(Error::InvalidInput(
                    "convolution axes must be unique and in range".into(),
                ));
            }
            result[a] = true;
        }
    } else {
        result.fill(true);
    }
    Ok(result)
}
fn output_shape(
    a: &[usize],
    b: &[usize],
    kind: ConvolutionShape,
    selected: &[bool],
) -> Result<(Vec<usize>, Vec<usize>)> {
    if a.is_empty() || a.len() != b.len() || a.contains(&0) || b.contains(&0) {
        return Err(Error::InvalidInput(
            "convolution requires nonempty operands with equal positive rank".into(),
        ));
    }
    let mut output = Vec::with_capacity(a.len());
    let mut crop = Vec::with_capacity(a.len());
    for axis in 0..a.len() {
        let (x, k) = (a[axis], b[axis]);
        if !selected[axis] {
            if x != k {
                return Err(Error::InvalidInput(
                    "unselected convolution dimensions must match".into(),
                ));
            }
            output.push(x);
            crop.push(0);
        } else {
            let full = x
                .checked_add(k - 1)
                .ok_or_else(|| Error::Overflow("CUDA full convolution shape".into()))?;
            match kind {
                ConvolutionShape::Full => {
                    output.push(full);
                    crop.push(0);
                }
                ConvolutionShape::Same => {
                    output.push(x);
                    crop.push(k / 2);
                }
                ConvolutionShape::Valid => {
                    output.push(if x >= k { x - k + 1 } else { 0 });
                    crop.push(k - 1);
                }
            }
        }
    }
    product(&output)?;
    Ok((output, crop))
}
fn shrink_tile(candidate: &mut [usize], minimum: &[usize]) -> Result<bool> {
    let Some(d) = (0..candidate.len())
        .filter(|&d| candidate[d] > minimum[d])
        .max_by_key(|&d| candidate[d])
    else {
        return Ok(false);
    };
    let next = smooth((candidate[d] / 2).max(minimum[d]))?;
    candidate[d] = if next < candidate[d] {
        next
    } else {
        minimum[d]
    };
    Ok(true)
}

/// One bounded overlap-save workspace. Input spectra are reused across every
/// direction of a tile. Spatial kernels remain small resident plan constants;
/// the large product/inverse and kernel-spectrum buffers are overwritten.
pub(super) struct Convolution<T: Real> {
    device: Arc<Device>,
    pub output_shape: Vec<usize>,
    input_shape: Vec<usize>,
    kernel_shape: Vec<usize>,
    fft_shape: Vec<usize>,
    keep: Vec<usize>,
    packed: bool,
    complex: bool,
    descriptor: Buffer,
    origin: Buffer,
    cursor: Vec<u64>,
    cached_origin: Vec<u64>,
    cached_input: u64,
    fft: FftNd<T>,
    tile: Option<CudaArray<T>>,
    data: CudaArray<T>,
    work: CudaArray<T>,
    pub allocated_bytes: usize,
}
impl<T: Real> Convolution<T> {
    pub fn new(
        device: &Arc<Device>,
        a: &[usize],
        b: &[usize],
        kind: ConvolutionShape,
        selected: &[bool],
        complex: bool,
        scratch_limit: usize,
    ) -> Result<Self> {
        let (output_shape, crop) = output_shape(a, b, kind, selected)?;
        let rank = a.len();
        let packed = !complex && selected.iter().all(|&x| x);
        let mut candidate = Vec::with_capacity(rank);
        let mut minimum = Vec::with_capacity(rank);
        for d in 0..rank {
            candidate.push(if selected[d] {
                smooth(
                    a[d].checked_add(b[d] - 1)
                        .ok_or_else(|| Error::Overflow("convolution FFT axis".into()))?,
                )?
            } else {
                a[d]
            });
            minimum.push(if selected[d] { smooth(b[d])? } else { 1 });
        }
        if minimum.iter().any(|&n| n > i32::MAX as usize) {
            return Err(Error::InvalidConfig(
                "minimum CUDA convolution FFT axis exceeds the signed cuFFT dimension limit".into(),
            ));
        }
        let descriptor_bytes = bytes(bytes(rank, 7)?, 8)?;
        let layout = loop {
            let n = match product(&candidate) {
                Ok(n) => n,
                Err(e) => {
                    if shrink_tile(&mut candidate, &minimum)? {
                        continue;
                    }
                    return Err(e);
                }
            };
            let mut spectral = candidate.clone();
            if packed {
                let last = rank - 1;
                spectral[last] = spectral[last] / 2 + 1;
            }
            let cn = product(&spectral)?;
            let direct = rank == 3 && selected.iter().all(|&x| x);
            let invalid_batch = !direct
                && ((packed && n / candidate[rank - 1] > i32::MAX as usize)
                    || selected.iter().enumerate().any(|(axis, &yes)| {
                        yes && spectral[axis] > 1
                            && (!packed || axis + 1 < rank)
                            && cn / spectral[axis] > i32::MAX as usize
                    }));
            if candidate.iter().any(|&v| v > i32::MAX as usize) || invalid_batch {
                if shrink_tile(&mut candidate, &minimum)? {
                    continue;
                }
                return Err(Error::InvalidConfig(
                    "minimum CUDA convolution tile exceeds signed cuFFT axis/batch limits".into(),
                ));
            }
            let arraybytes = add(
                if packed { bytes(n, device.width)? } else { 0 },
                bytes(cn, device.width * 4)?,
            )?;
            if add(arraybytes, descriptor_bytes)? > scratch_limit
                && candidate != minimum
                && shrink_tile(&mut candidate, &minimum)?
            {
                continue;
            }
            let layout = match FftLayout::<T>::query(device, &candidate, packed, selected) {
                Ok(plan) => plan,
                Err(e @ Error::Memory { .. }) => {
                    if shrink_tile(&mut candidate, &minimum)? {
                        continue;
                    }
                    return Err(e);
                }
                Err(e) => return Err(e),
            };
            let needed = add(add(layout.required()?, arraybytes)?, descriptor_bytes)?;
            if needed <= scratch_limit {
                break (layout, needed);
            }
            if !shrink_tile(&mut candidate, &minimum)? {
                return Err(memory(
                    needed,
                    scratch_limit,
                    "minimum exact overlap-save tile including queried cuFFT workspace",
                ));
            }
        };
        let (layout, allocated_bytes) = layout;
        device.check(allocated_bytes, "linear convolution workspace")?;
        let keep: Vec<usize> = (0..rank)
            .map(|d| {
                if selected[d] {
                    candidate[d] - b[d] + 1
                } else {
                    candidate[d]
                }
            })
            .collect();
        let mut desc = Vec::with_capacity(rank * 6);
        for sh in [
            a,
            b,
            candidate.as_slice(),
            output_shape.as_slice(),
            crop.as_slice(),
        ] {
            desc.extend(sh.iter().map(|&x| x as u64));
        }
        desc.extend(selected.iter().map(|&x| u64::from(x)));
        let descriptor = device.upload(as_bytes(&desc))?;
        let cursor = vec![0u64; rank];
        let origin = device.upload(as_bytes(&cursor))?;
        let tile = if packed {
            Some(CudaArray::zeros(device, &candidate, false)?)
        } else {
            None
        };
        let data = CudaArray::zeros(device, &layout.spectrum_shape, true)?;
        let work = CudaArray::zeros(device, &layout.spectrum_shape, true)?;
        let fft = layout.allocate()?;
        Ok(Self {
            device: device.clone(),
            output_shape,
            input_shape: a.to_vec(),
            kernel_shape: b.to_vec(),
            fft_shape: candidate,
            keep,
            packed,
            complex,
            descriptor,
            origin,
            cursor,
            cached_origin: vec![u64::MAX; rank],
            cached_input: 0,
            fft,
            tile,
            data,
            work,
            allocated_bytes,
        })
    }
    pub fn reset_tiles(&mut self) {
        self.cursor.fill(0);
    }
    pub fn next_tile(&mut self) -> bool {
        for d in (0..self.cursor.len()).rev() {
            self.cursor[d] += self.keep[d] as u64;
            if self.cursor[d] < self.output_shape[d] as u64 {
                return true;
            }
            self.cursor[d] = 0;
        }
        false
    }
    pub fn prepare_current(&mut self, input: &CudaArray<T>) -> Result<()> {
        if input.shape() != self.input_shape || input.complex != self.complex {
            return Err(Error::InvalidInput(
                "prepared CUDA convolution input shape/precision mismatch".into(),
            ));
        }
        if self.cached_input == input.ptr() && self.cached_origin == self.cursor {
            return Ok(());
        }
        self.device
            .stream
            .memcpy_htod(as_bytes(&self.cursor), &mut self.origin.data)
            .map_err(|e| backend("tile-origin upload", e))?;
        let n = product(&self.fft_shape)?;
        let lanes = if self.packed { 1 } else { 2 };
        let destination = self
            .tile
            .as_ref()
            .map(CudaArray::ptr)
            .unwrap_or(self.data.ptr());
        self.device.launch(
            "tile_input",
            n,
            &[
                Arg::U(input.ptr()),
                Arg::U(destination),
                Arg::U(n as u64),
                Arg::U(self.descriptor.ptr()),
                Arg::U(self.origin.ptr()),
                Arg::U(self.cursor.len() as u64),
                Arg::U(lanes),
                Arg::U(if self.complex { 2 } else { 1 }),
                Arg::U(0),
            ],
        )?;
        self.fft.forward(destination, self.data.ptr())?;
        self.cached_origin.copy_from_slice(&self.cursor);
        self.cached_input = input.ptr();
        Ok(())
    }
    pub fn apply_current(
        &self,
        kernel: &CudaArray<T>,
        output: &CudaArray<T>,
        accumulate: bool,
        threshold: Option<T>,
    ) -> Result<()> {
        if kernel.shape() != self.kernel_shape
            || kernel.complex != self.complex
            || output.shape() != self.output_shape
            || output.complex != self.complex
        {
            return Err(Error::InvalidInput(
                "CUDA convolution kernel/output shape mismatch".into(),
            ));
        }
        let n = product(&self.fft_shape)?;
        let lanes = if self.packed { 1 } else { 2 };
        let kernel_destination = self
            .tile
            .as_ref()
            .map(CudaArray::ptr)
            .unwrap_or(self.work.ptr());
        self.device.launch(
            "tile_input",
            n,
            &[
                Arg::U(kernel.ptr()),
                Arg::U(kernel_destination),
                Arg::U(n as u64),
                Arg::U(self.descriptor.ptr()),
                Arg::U(self.origin.ptr()),
                Arg::U(self.cursor.len() as u64),
                Arg::U(lanes),
                Arg::U(if self.complex { 2 } else { 1 }),
                Arg::U(1),
            ],
        )?;
        self.fft.forward(kernel_destination, self.work.ptr())?;
        self.device.launch(
            "multiply",
            self.work.n()?,
            &[
                Arg::U(self.data.ptr()),
                Arg::U(self.work.ptr()),
                Arg::U(self.work.ptr()),
                Arg::U(self.work.n()? as u64),
            ],
        )?;
        let spatial = self
            .tile
            .as_ref()
            .map(CudaArray::ptr)
            .unwrap_or(self.work.ptr());
        self.fft.inverse(self.work.ptr(), spatial)?;
        let kept = product(&self.keep)?;
        self.device.launch(
            "tile_scatter",
            kept,
            &[
                Arg::U(spatial),
                Arg::U(output.ptr()),
                Arg::U(kept as u64),
                Arg::U(self.descriptor.ptr()),
                Arg::U(self.origin.ptr()),
                Arg::U(self.cursor.len() as u64),
                Arg::U(lanes),
                Arg::U(if self.complex { 2 } else { 1 }),
                Arg::U(u64::from(accumulate)),
                Arg::F(threshold.map(|t| t.to_f64().unwrap()).unwrap_or(-1.0)),
            ],
        )
    }
    pub fn combine_current(
        &self,
        destination: &CudaArray<T>,
        source: &CudaArray<T>,
        alpha: f64,
        beta: f64,
    ) -> Result<()> {
        if destination.shape() != self.output_shape
            || source.shape() != self.output_shape
            || destination.complex != self.complex
            || source.complex != self.complex
        {
            return Err(Error::InvalidInput(
                "CUDA ordered tile arithmetic shape mismatch".into(),
            ));
        }
        let kept = product(&self.keep)?;
        self.device.launch(
            "tile_axpby",
            kept,
            &[
                Arg::U(source.ptr()),
                Arg::U(destination.ptr()),
                Arg::U(kept as u64),
                Arg::U(self.descriptor.ptr()),
                Arg::U(self.origin.ptr()),
                Arg::U(self.cursor.len() as u64),
                Arg::U(if self.complex { 2 } else { 1 }),
                Arg::F(alpha),
                Arg::F(beta),
            ],
        )
    }
    pub fn invalidate(&mut self) {
        self.cached_input = 0;
        self.cached_origin.fill(u64::MAX);
    }
    pub fn apply(
        &mut self,
        input: &CudaArray<T>,
        kernel: &CudaArray<T>,
        output: &CudaArray<T>,
        accumulate: bool,
        threshold: Option<T>,
    ) -> Result<()> {
        if self.output_shape.contains(&0) {
            return Ok(());
        }
        self.reset_tiles();
        loop {
            self.prepare_current(input)?;
            self.apply_current(kernel, output, accumulate, threshold)?;
            if !self.next_tile() {
                break;
            }
        }
        Ok(())
    }
}

pub fn convolve<T: Real>(
    a: ArrayViewD<T>,
    b: ArrayViewD<T>,
    kind: ConvolutionShape,
    selected: Option<&[usize]>,
    execution: &ExecutionOptions,
) -> Result<ArrayD<T>> {
    execution.validate()?;
    let selected = axes(a.ndim(), selected)?;
    let (shape, _) = output_shape(a.shape(), b.shape(), kind, &selected)?;
    if shape.contains(&0) {
        return Ok(ArrayD::from_shape_vec(IxDyn(&shape), Vec::new())?);
    }
    let device = Device::new::<T>(execution)?;
    let host = bytes(add(a.len(), add(b.len(), product(&shape)?)?)?, device.width)?;
    crate::error::check_memory(
        host,
        execution.memory_limit_bytes,
        "CUDA convolution host staging",
    )?;
    let output = {
        let _guard = device.guard()?;
        let resident = bytes(add(a.len(), add(b.len(), product(&shape)?)?)?, device.width)?;
        device.check(resident, "convolution operands and output")?;
        let limit = device
            .budget
            .checked_sub(resident)
            .ok_or_else(|| memory(resident, device.budget, "convolution operands"))?;
        let mut plan =
            Convolution::<T>::new(&device, a.shape(), b.shape(), kind, &selected, false, limit)?;
        let input = CudaArray::upload(&device, a)?;
        let kernel = CudaArray::upload(&device, b)?;
        let output = CudaArray::zeros(&device, &shape, false)?;
        plan.apply(&input, &kernel, &output, false, None)?;
        output
    };
    output.to_host()
}
pub fn convolve_complex<T: Real>(
    a: ArrayViewD<Complex<T>>,
    b: ArrayViewD<Complex<T>>,
    kind: ConvolutionShape,
    selected: Option<&[usize]>,
    execution: &ExecutionOptions,
) -> Result<ArrayD<Complex<T>>> {
    execution.validate()?;
    let selected = axes(a.ndim(), selected)?;
    let (shape, _) = output_shape(a.shape(), b.shape(), kind, &selected)?;
    if shape.contains(&0) {
        return Ok(ArrayD::from_shape_vec(IxDyn(&shape), Vec::new())?);
    }
    let device = Device::new::<T>(execution)?;
    let resident = bytes(
        add(a.len(), add(b.len(), product(&shape)?)?)?,
        device.width * 2,
    )?;
    crate::error::check_memory(
        resident,
        execution.memory_limit_bytes,
        "CUDA complex convolution host staging",
    )?;
    let output = {
        let _guard = device.guard()?;
        device.check(resident, "complex convolution operands/output")?;
        let limit = device
            .budget
            .checked_sub(resident)
            .ok_or_else(|| memory(resident, device.budget, "complex convolution operands"))?;
        let mut plan =
            Convolution::<T>::new(&device, a.shape(), b.shape(), kind, &selected, true, limit)?;
        let input = CudaArray::upload_complex(&device, a)?;
        let kernel = CudaArray::upload_complex(&device, b)?;
        let output = CudaArray::zeros(&device, &shape, true)?;
        plan.apply(&input, &kernel, &output, false, None)?;
        output
    };
    output.to_host_complex()
}
/// Both separable passes remain resident, with the image as the first operand.
pub fn convolve_separable<T: Real>(
    a: ArrayView2<T>,
    h0: ArrayView1<T>,
    h1: ArrayView1<T>,
    kind: ConvolutionShape,
    execution: &ExecutionOptions,
) -> Result<Array2<T>> {
    if a.shape().contains(&0) || h0.is_empty() || h1.is_empty() {
        return Err(Error::InvalidInput(
            "separable convolution operands must be nonempty".into(),
        ));
    }
    execution.validate()?;
    let first_kernel = [h0.len(), 1];
    let second_kernel = [1, h1.len()];
    let all = [true, true];
    let (first_shape, _) = output_shape(a.shape(), &first_kernel, kind, &all)?;
    let (output_shape, _) = output_shape(a.shape(), &[h0.len(), h1.len()], kind, &all)?;
    if output_shape.contains(&0) {
        return Ok(Array2::from_shape_vec(
            (output_shape[0], output_shape[1]),
            Vec::new(),
        )?);
    }
    let device = Device::new::<T>(execution)?;
    let resident = bytes(
        add(
            add(a.len(), product(&first_shape)?)?,
            add(product(&output_shape)?, add(h0.len(), h1.len())?)?,
        )?,
        device.width,
    )?;
    crate::error::check_memory(
        bytes(add(a.len(), product(&output_shape)?)?, device.width)?,
        execution.memory_limit_bytes,
        "separable CUDA convolution staging",
    )?;
    let output = {
        let _guard = device.guard()?;
        device.check(resident, "separable convolution operands and intermediate")?;
        let input = CudaArray::upload(&device, a.into_dyn())?;
        let k0 = CudaArray::upload(&device, h0.insert_axis(ndarray::Axis(1)).into_dyn())?;
        let k1 = CudaArray::upload(&device, h1.insert_axis(ndarray::Axis(0)).into_dyn())?;
        let middle = CudaArray::zeros(&device, &first_shape, false)?;
        let output = CudaArray::zeros(&device, &output_shape, false)?;
        {
            let limit = device.budget - device.allocated.load(std::sync::atomic::Ordering::Acquire);
            let mut plan = Convolution::<T>::new(
                &device,
                input.shape(),
                &first_kernel,
                kind,
                &all,
                false,
                limit,
            )?;
            plan.apply(&input, &k0, &middle, false, None)?;
        }
        {
            let limit = device.budget - device.allocated.load(std::sync::atomic::Ordering::Acquire);
            let mut plan = Convolution::<T>::new(
                &device,
                middle.shape(),
                &second_kernel,
                kind,
                &all,
                false,
                limit,
            )?;
            plan.apply(&middle, &k1, &output, false, None)?;
        }
        output
    };
    output
        .to_host()?
        .into_dimensionality::<Ix2>()
        .map_err(Into::into)
}
