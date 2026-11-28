// SPDX-License-Identifier: MIT OR Apache-2.0
use super::device::{Arg, Buffer, CudaArray, Device, add, backend, bytes, product};
use crate::{Error, Result, options::ExecutionOptions, scalar::Real};
use ndarray::ArrayViewD;
use std::{marker::PhantomData, sync::Arc};

pub(super) struct MadScratch<T: Real> {
    deviations: Buffer,
    state: Buffer,
    histogram: Buffer,
    median: Buffer,
    capacity: usize,
    device: Arc<Device>,
    marker: PhantomData<T>,
}
impl<T: Real> MadScratch<T> {
    pub fn required(capacity: usize, width: usize) -> Result<usize> {
        add(bytes(capacity, width)?, add(4 * 8 + 512 * 8, width)?)
    }
    pub fn new(device: &Arc<Device>, capacity: usize) -> Result<Self> {
        device.check(
            Self::required(capacity, device.width)?,
            "exact radix median/MAD scratch",
        )?;
        Ok(Self {
            deviations: device.alloc(bytes(capacity, device.width)?)?,
            state: device.alloc(4 * 8)?,
            histogram: device.alloc(512 * 8)?,
            median: device.alloc(device.width)?,
            capacity,
            device: device.clone(),
            marker: PhantomData,
        })
    }
    fn select(&self, values: u64, n: usize) -> Result<()> {
        if n == 0 || n > self.capacity {
            return Err(Error::InvalidInput(
                "exact device median needs a nonempty array within planned scratch capacity".into(),
            ));
        }
        self.device.launch(
            "radix_init",
            1,
            &[Arg::U(self.state.ptr()), Arg::U(n as u64)],
        )?;
        for byte in (0..self.device.width).rev() {
            let shift = (byte * 8) as u64;
            self.device
                .launch("radix_clear", 512, &[Arg::U(self.histogram.ptr())])?;
            self.device.launch(
                "radix_hist",
                n,
                &[
                    Arg::U(values),
                    Arg::U(n as u64),
                    Arg::U(self.state.ptr()),
                    Arg::U(self.histogram.ptr()),
                    Arg::U(shift),
                ],
            )?;
            self.device.launch(
                "radix_choose",
                2,
                &[
                    Arg::U(self.state.ptr()),
                    Arg::U(self.histogram.ptr()),
                    Arg::U(shift),
                ],
            )?;
        }
        self.device.launch(
            "radix_finish",
            1,
            &[Arg::U(self.state.ptr()), Arg::U(self.median.ptr())],
        )
    }
    /// Median centering and both radix selections stay on device. Only the
    /// final scalar gain crosses the host boundary, never the coefficient band.
    pub fn mad(&self, values: &CudaArray<T>) -> Result<T> {
        let n = values.n()?;
        if values.complex {
            return Err(Error::InvalidInput("MAD requires real coefficients".into()));
        }
        self.select(values.ptr(), n)?;
        self.device.launch(
            "abs_deviation",
            n,
            &[
                Arg::U(values.ptr()),
                Arg::U(self.deviations.ptr()),
                Arg::U(n as u64),
                Arg::U(self.median.ptr()),
            ],
        )?;
        self.select(self.deviations.ptr(), n)?;
        self.device.launch(
            "normalize",
            1,
            &[Arg::U(self.median.ptr()), Arg::U(1), Arg::F(1.0 / 0.6745)],
        )?;
        let mut scalar = [0u8; 8];
        self.device
            .stream
            .memcpy_dtoh(&self.median.data, &mut scalar[..self.device.width])
            .map_err(|e| backend("MAD scalar extraction", e))?;
        let value = if self.device.width == 4 {
            f32::from_ne_bytes(
                scalar[..4]
                    .try_into()
                    .map_err(|_| backend("MAD scalar", "invalid f32 scalar length"))?,
            ) as f64
        } else {
            f64::from_ne_bytes(scalar)
        };
        T::from_f64(value).ok_or_else(|| backend("MAD scalar", "unsupported scalar conversion"))
    }
}

/// Sym4 HH/HHH highpass and exact median-centered MAD on the selected NVIDIA
/// device. This is not a host wavelet transform or approximate histogram MAD.
pub fn estimate_sigma<T: Real>(input: ArrayViewD<T>, execution: &ExecutionOptions) -> Result<T> {
    if input.ndim() == 0 || input.shape().contains(&0) {
        return Err(Error::InvalidInput(
            "noise estimation requires nonempty array axes".into(),
        ));
    }
    if input.len() == 1 {
        return Err(Error::InvalidInput(
            "a single sample cannot identify noise; provide sigma explicitly".into(),
        ));
    }
    execution.validate()?;
    let device = Device::new::<T>(execution)?;
    let mut shape = input.shape().to_vec();
    let mut max_count = input.len();
    for axis in 0..shape.len() {
        if shape[axis] > 1 {
            shape[axis] = shape[axis]
                .checked_add(7)
                .ok_or_else(|| Error::Overflow("sym4 axis length".into()))?
                / 2;
            max_count = max_count.max(product(&shape)?);
        }
    }
    device.check(
        add(
            bytes(max_count, device.width * 2)?,
            MadScratch::<T>::required(product(&shape)?, device.width)?,
        )?,
        "sym4 arrays and exact noise estimator scratch",
    )?;
    crate::error::check_memory(
        bytes(input.len(), device.width)?,
        execution.memory_limit_bytes,
        "CUDA sigma input staging",
    )?;
    let _guard = device.guard()?;
    let mut current = CudaArray::upload(&device, input)?;
    let mut current_shape = current.shape.clone();
    for axis in 0..current_shape.len() {
        let n = current_shape[axis];
        if n <= 1 {
            continue;
        }
        let stride = product(&current_shape[axis + 1..])?;
        current_shape[axis] = (n + 7) / 2;
        let output = CudaArray::zeros(&device, &current_shape, false)?;
        device.launch(
            "sym4",
            output.n()?,
            &[
                Arg::U(current.ptr()),
                Arg::U(output.ptr()),
                Arg::U(output.n()? as u64),
                Arg::U(n as u64),
                Arg::U(stride as u64),
            ],
        )?;
        current = output;
    }
    let scratch = MadScratch::<T>::new(&device, current.n()?)?;
    scratch.mad(&current)
}
