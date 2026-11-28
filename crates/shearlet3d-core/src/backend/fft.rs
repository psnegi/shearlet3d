// SPDX-License-Identifier: MIT OR Apache-2.0
use super::device::{Arg, Buffer, Device, add, backend, bytes, product};
use crate::{Error, Result, scalar::Real};
use cudarc::cufft::sys as fft;
use std::{marker::PhantomData, sync::Arc};

fn check(
    status: fft::cufftResult,
    operation: &str,
    device: &Device,
    pending_workspace: usize,
) -> Result<()> {
    if status == fft::cufftResult::CUFFT_SUCCESS {
        Ok(())
    } else if status == fft::cufftResult::CUFFT_ALLOC_FAILED {
        let known = add(
            device.allocated.load(std::sync::atomic::Ordering::Acquire),
            pending_workspace,
        )?;
        Err(Error::Memory {
            required: known,
            available: device.budget,
            context: format!(
                "cuFFT internal allocation failed during {operation}; reported footprint is the known buffers/queried workspace and excludes unreported vendor planning metadata; reduce plan size or select backend=cpu"
            ),
        })
    } else {
        Err(backend("cuFFT", format!("{operation}: {status:?}")))
    }
}
fn signed(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| {
        Error::InvalidConfig(format!(
            "cuFFT dimension/batch {value} exceeds its signed 32-bit limit"
        ))
    })
}
struct Handle {
    handle: fft::cufftHandle,
    workspace: usize,
    device: Arc<Device>,
    kind: fft::cufftType,
}
impl Drop for Handle {
    fn drop(&mut self) {
        let _ = self.device.context.bind_to_thread();
        let _ = self.device.sync();
        unsafe {
            fft::cufftDestroy(self.handle);
        }
    }
}
impl Handle {
    fn new(
        device: &Arc<Device>,
        shape: &[usize],
        kind: fft::cufftType,
        batch: usize,
    ) -> Result<Self> {
        let mut handle = 0;
        check(
            unsafe { fft::cufftCreate(&mut handle) },
            "create plan",
            device,
            0,
        )?;
        let mut result = Self {
            handle,
            workspace: 0,
            device: device.clone(),
            kind,
        };
        check(
            unsafe { fft::cufftSetAutoAllocation(handle, 0) },
            "disable hidden workspace allocation",
            device,
            0,
        )?;
        match shape {
            [a, b, c] if batch == 1 => check(
                unsafe {
                    fft::cufftMakePlan3d(
                        handle,
                        signed(*a)?,
                        signed(*b)?,
                        signed(*c)?,
                        kind,
                        &mut result.workspace,
                    )
                },
                "query 3D workspace",
                device,
                result.workspace,
            )?,
            [n] => check(
                unsafe {
                    fft::cufftMakePlan1d(
                        handle,
                        signed(*n)?,
                        kind,
                        signed(batch)?,
                        &mut result.workspace,
                    )
                },
                "query batched 1D workspace",
                device,
                result.workspace,
            )?,
            _ => {
                return Err(Error::InvalidConfig(
                    "internal CUDA FFT planner expects a 3D or batched 1D layout".into(),
                ));
            }
        }
        // Query the actual finalized plan, not only the estimate returned while
        // planning. Every handle uses its owner's explicitly allocated buffer.
        check(
            unsafe { fft::cufftGetSize(handle, &mut result.workspace) },
            "query finalized workspace",
            device,
            result.workspace,
        )?;
        check(
            unsafe { fft::cufftSetStream(handle, device.stream.cu_stream().cast()) },
            "set retained stream",
            device,
            result.workspace,
        )?;
        Ok(result)
    }
    fn bind(&self, workspace: Option<&Buffer>) -> Result<()> {
        check(
            unsafe {
                fft::cufftSetWorkArea(
                    self.handle,
                    workspace.map(Buffer::ptr).unwrap_or(0) as *mut std::ffi::c_void,
                )
            },
            "bind caller-owned workspace",
            &self.device,
            0,
        )
    }
    fn execute(&self, input: u64, output: u64, inverse: bool) -> Result<()> {
        let direction = if inverse { 1 } else { -1 };
        check(
            unsafe {
                match self.kind {
                    fft::cufftType::CUFFT_R2C => {
                        fft::cufftExecR2C(self.handle, input as *mut _, output as *mut _)
                    }
                    fft::cufftType::CUFFT_C2R => {
                        fft::cufftExecC2R(self.handle, input as *mut _, output as *mut _)
                    }
                    fft::cufftType::CUFFT_D2Z => {
                        fft::cufftExecD2Z(self.handle, input as *mut _, output as *mut _)
                    }
                    fft::cufftType::CUFFT_Z2D => {
                        fft::cufftExecZ2D(self.handle, input as *mut _, output as *mut _)
                    }
                    fft::cufftType::CUFFT_C2C => {
                        fft::cufftExecC2C(self.handle, input as *mut _, output as *mut _, direction)
                    }
                    fft::cufftType::CUFFT_Z2Z => {
                        fft::cufftExecZ2Z(self.handle, input as *mut _, output as *mut _, direction)
                    }
                }
            },
            "execute transform",
            &self.device,
            0,
        )
    }
}

/// Query-only plan: cuFFT auto-allocation is disabled before planning.
pub(super) struct FftLayout<T: Real> {
    device: Arc<Device>,
    shape: Vec<usize>,
    pub spectrum_shape: Vec<usize>,
    packed: bool,
    direct: bool,
    forward: Option<Handle>,
    inverse: Option<Handle>,
    axes: Vec<(usize, Handle)>,
    pub workspace_bytes: usize,
    pub scratch_bytes: usize,
    marker: PhantomData<T>,
}
impl<T: Real> FftLayout<T> {
    pub fn query(
        device: &Arc<Device>,
        shape: &[usize],
        packed: bool,
        selected: &[bool],
    ) -> Result<Self> {
        if shape.is_empty() || shape.contains(&0) || shape.len() != selected.len() {
            return Err(Error::InvalidInput(
                "CUDA FFT requires nonempty compatible dimensions".into(),
            ));
        }
        for &n in shape {
            signed(n)?;
        }
        let n = product(shape)?;
        let mut spectrum_shape = shape.to_vec();
        if packed {
            if !selected[shape.len() - 1] {
                return Err(Error::InvalidConfig(
                    "packed FFT must transform its last axis".into(),
                ));
            }
            *spectrum_shape.last_mut().unwrap() = shape[shape.len() - 1] / 2 + 1;
        }
        let cn = product(&spectrum_shape)?;
        let double = device.width == 8;
        let ckind = if double {
            fft::cufftType::CUFFT_Z2Z
        } else {
            fft::cufftType::CUFFT_C2C
        };
        let rkind = if double {
            fft::cufftType::CUFFT_D2Z
        } else {
            fft::cufftType::CUFFT_R2C
        };
        let ikind = if double {
            fft::cufftType::CUFFT_Z2D
        } else {
            fft::cufftType::CUFFT_C2R
        };
        let direct = shape.len() == 3 && selected.iter().all(|&x| x);
        let mut forward = None;
        let mut inverse = None;
        let mut axes = Vec::new();
        if direct {
            forward = Some(Handle::new(
                device,
                shape,
                if packed { rkind } else { ckind },
                1,
            )?);
            if packed {
                inverse = Some(Handle::new(device, shape, ikind, 1)?);
            }
        } else {
            if packed {
                let last = shape[shape.len() - 1];
                forward = Some(Handle::new(device, &[last], rkind, n / last)?);
                inverse = Some(Handle::new(device, &[last], ikind, n / last)?);
            }
            for (axis, &yes) in selected.iter().enumerate() {
                if yes && spectrum_shape[axis] > 1 && (!packed || axis + 1 < shape.len()) {
                    let len = spectrum_shape[axis];
                    axes.push((axis, Handle::new(device, &[len], ckind, cn / len)?));
                }
            }
        }
        let workspace_bytes = forward
            .iter()
            .chain(inverse.iter())
            .chain(axes.iter().map(|(_, h)| h))
            .map(|h| h.workspace)
            .max()
            .unwrap_or(0);
        let needs_transpose = axes
            .iter()
            .any(|(axis, _)| spectrum_shape[axis + 1..].iter().any(|&n| n > 1));
        let scratch_bytes = if needs_transpose {
            bytes(cn, device.width * 2)?
        } else {
            0
        };
        Ok(Self {
            device: device.clone(),
            shape: shape.to_vec(),
            spectrum_shape,
            packed,
            direct,
            forward,
            inverse,
            axes,
            workspace_bytes,
            scratch_bytes,
            marker: PhantomData,
        })
    }
    pub fn required(&self) -> Result<usize> {
        add(self.workspace_bytes, self.scratch_bytes)
    }
    pub fn allocate(self) -> Result<FftNd<T>> {
        self.device.check(
            self.required()?,
            "queried FFT workspace and transpose scratch",
        )?;
        let workspace = if self.workspace_bytes == 0 {
            None
        } else {
            Some(self.device.alloc(self.workspace_bytes)?)
        };
        for h in self
            .forward
            .iter()
            .chain(self.inverse.iter())
            .chain(self.axes.iter().map(|(_, h)| h))
        {
            h.bind(workspace.as_ref())?;
        }
        let scratch = if self.scratch_bytes == 0 {
            None
        } else {
            Some(self.device.alloc(self.scratch_bytes)?)
        };
        Ok(FftNd {
            layout: self,
            _workspace: workspace,
            scratch,
        })
    }
}
pub(super) struct FftNd<T: Real> {
    layout: FftLayout<T>,
    _workspace: Option<Buffer>,
    scratch: Option<Buffer>,
}
impl<T: Real> FftNd<T> {
    pub fn spectrum_shape(&self) -> &[usize] {
        &self.layout.spectrum_shape
    }
    fn complex_axes(&self, spectrum: u64, inverse: bool) -> Result<()> {
        let n = product(&self.layout.spectrum_shape)?;
        for &(axis, ref plan) in &self.layout.axes {
            let len = self.layout.spectrum_shape[axis];
            let stride = product(&self.layout.spectrum_shape[axis + 1..])?;
            if stride == 1 {
                plan.execute(spectrum, spectrum, inverse)?;
                continue;
            }
            let scratch = self
                .scratch
                .as_ref()
                .expect("queried pencil scratch for noncontiguous FFT axes");
            self.layout.device.launch(
                "axis_gather",
                n,
                &[
                    Arg::U(spectrum),
                    Arg::U(scratch.ptr()),
                    Arg::U(n as u64),
                    Arg::U(len as u64),
                    Arg::U(stride as u64),
                    Arg::U(0),
                ],
            )?;
            plan.execute(scratch.ptr(), scratch.ptr(), inverse)?;
            self.layout.device.launch(
                "axis_gather",
                n,
                &[
                    Arg::U(scratch.ptr()),
                    Arg::U(spectrum),
                    Arg::U(n as u64),
                    Arg::U(len as u64),
                    Arg::U(stride as u64),
                    Arg::U(1),
                ],
            )?;
        }
        Ok(())
    }
    pub fn forward(&self, input: u64, spectrum: u64) -> Result<()> {
        if self.layout.direct {
            self.layout
                .forward
                .as_ref()
                .unwrap()
                .execute(input, spectrum, false)
        } else {
            if self.layout.packed {
                self.layout
                    .forward
                    .as_ref()
                    .unwrap()
                    .execute(input, spectrum, false)?;
            } else if input != spectrum {
                return Err(Error::InvalidConfig(
                    "generic complex CUDA FFT is in-place".into(),
                ));
            }
            self.complex_axes(spectrum, false)
        }
    }
    pub fn inverse(&self, spectrum: u64, output: u64) -> Result<()> {
        if self.layout.direct {
            self.layout
                .inverse
                .as_ref()
                .or(self.layout.forward.as_ref())
                .unwrap()
                .execute(spectrum, output, true)?;
        } else {
            self.complex_axes(spectrum, true)?;
            if self.layout.packed {
                self.layout
                    .inverse
                    .as_ref()
                    .unwrap()
                    .execute(spectrum, output, true)?;
            } else if spectrum != output {
                return Err(Error::InvalidConfig(
                    "generic complex CUDA FFT is in-place".into(),
                ));
            }
        }
        // For selected-axis convolution the normalization excludes batch axes.
        let transformed = if self.layout.direct {
            product(&self.layout.shape)?
        } else {
            let mut n = if self.layout.packed {
                *self.layout.shape.last().unwrap()
            } else {
                1
            };
            for (a, _) in &self.layout.axes {
                n = n
                    .checked_mul(self.layout.shape[*a])
                    .ok_or_else(|| Error::Overflow("CUDA FFT normalization".into()))?;
            }
            n
        };
        if transformed == 1 {
            return Ok(());
        }
        let lanes = if self.layout.packed { 1 } else { 2 };
        let n = bytes(product(&self.layout.shape)?, lanes)?;
        self.layout.device.launch(
            "normalize",
            n,
            &[
                Arg::U(output),
                Arg::U(n as u64),
                Arg::F(1.0 / transformed as f64),
            ],
        )
    }
}
