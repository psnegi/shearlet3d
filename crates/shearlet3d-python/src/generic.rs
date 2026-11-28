use crate::convert::{self, error};
use ndarray::{Ix1, Ix2};
use pyo3::{exceptions::PyValueError, prelude::*};
use shearlet3d_core::{
    convolution::{self, ConvolutionShape},
    options::Backend,
    pyramid::{Domain, Pyramid as NativePyramid, PyramidPlan},
};
use std::cell::RefCell;

#[allow(clippy::large_enum_variant)]
enum Storage {
    F32 {
        plan: PyramidPlan<f32>,
        data: NativePyramid<f32>,
    },
    F64 {
        plan: PyramidPlan<f64>,
        data: NativePyramid<f64>,
    },
    #[cfg(cuda_backend)]
    CudaF32 {
        plan: shearlet3d_core::backend::cuda::CudaPyramidPlan<f32>,
        data: shearlet3d_core::backend::cuda::CudaPyramid<f32>,
    },
    #[cfg(cuda_backend)]
    CudaF64 {
        plan: shearlet3d_core::backend::cuda::CudaPyramidPlan<f64>,
        data: shearlet3d_core::backend::cuda::CudaPyramid<f64>,
    },
}

#[pyclass(module = "shearlet3d")]
pub struct Pyramid {
    inner: Storage,
    fourier: bool,
}
#[pymethods]
impl Pyramid {
    #[getter]
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner {
            Storage::F32 { data, .. } => convert::json(py, &data.metadata),
            Storage::F64 { data, .. } => convert::json(py, &data.metadata),
            #[cfg(cuda_backend)]
            Storage::CudaF32 { data, .. } => convert::json(py, &data.metadata),
            #[cfg(cuda_backend)]
            Storage::CudaF64 { data, .. } => convert::json(py, &data.metadata),
        }
    }
    fn detail(&self, py: Python<'_>, level: usize) -> PyResult<Py<PyAny>> {
        macro_rules! detail {
            ($data:ident) => {
                if self.fourier {
                    Ok(convert::owned(
                        py,
                        py.detach(|| $data.detail_fourier(level)).map_err(error)?,
                    ))
                } else {
                    Ok(convert::owned(
                        py,
                        py.detach(|| $data.detail_spatial(level)).map_err(error)?,
                    ))
                }
            };
        }
        match &self.inner {
            Storage::F32 { data, .. } => detail!(data),
            Storage::F64 { data, .. } => detail!(data),
            #[cfg(cuda_backend)]
            Storage::CudaF32 { data, .. } => detail!(data),
            #[cfg(cuda_backend)]
            Storage::CudaF64 { data, .. } => detail!(data),
        }
    }
    fn approximation(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        macro_rules! approximation {
            ($data:ident) => {
                if self.fourier {
                    Ok(convert::owned(
                        py,
                        py.detach(|| $data.approximation_fourier()).map_err(error)?,
                    ))
                } else {
                    Ok(convert::owned(
                        py,
                        py.detach(|| $data.approximation_spatial()).map_err(error)?,
                    ))
                }
            };
        }
        match &self.inner {
            Storage::F32 { data, .. } => approximation!(data),
            Storage::F64 { data, .. } => approximation!(data),
            #[cfg(cuda_backend)]
            Storage::CudaF32 { data, .. } => approximation!(data),
            #[cfg(cuda_backend)]
            Storage::CudaF64 { data, .. } => approximation!(data),
        }
    }
}

#[pyfunction]
#[pyo3(signature = (x, levels, *, mode=1.5, domain="spatial", transition=None, backend="cpu", threads=None, memory_limit_bytes=None, gpu_memory_limit_bytes=None, dtype="float64"))]
pub fn pyramid_decompose(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    levels: usize,
    mode: f64,
    domain: &str,
    transition: Option<&Bound<'_, PyAny>>,
    backend: &str,
    threads: Option<usize>,
    memory_limit_bytes: Option<usize>,
    gpu_memory_limit_bytes: Option<usize>,
    dtype: &str,
) -> PyResult<Pyramid> {
    let (domain, fourier) = match domain {
        "spatial" => (Domain::Spatial, false),
        "fourier" => (Domain::Fourier, true),
        _ => {
            return Err(PyValueError::new_err(
                "domain must be 'spatial' or 'fourier'",
            ));
        }
    };
    let execution = convert::execution(
        py,
        backend,
        threads,
        memory_limit_bytes,
        gpu_memory_limit_bytes,
    )?;
    let callback_error = RefCell::new(None);
    let callback = |value: f64| -> f64 {
        match transition
            .expect("callback present")
            .call1((value,))
            .and_then(|v| v.extract::<f64>())
        {
            Ok(value) => value,
            Err(e) => {
                if callback_error.borrow().is_none() {
                    *callback_error.borrow_mut() = Some(e);
                }
                f64::NAN
            }
        }
    };
    let transition = if transition.is_some() {
        Some(&callback as &dyn Fn(f64) -> f64)
    } else {
        None
    };
    macro_rules! decompose {
        ($ty:ty,$cpu:ident,$cuda:ident) => {{
            let x = convert::real_array::<$ty>(x)?;
            match execution.backend {
                Backend::Cpu => {
                    let built = PyramidPlan::<$ty>::new(x.shape(),levels,mode,transition,execution);
                    if let Some(e) = callback_error.borrow_mut().take() { return Err(e); }
                    let plan = built.map_err(error)?;
                    let data = py.detach(|| plan.decompose(x.view(),domain)).map_err(error)?;
                    Storage::$cpu { plan,data }
                },
                Backend::Cuda(_) => {
                    #[cfg(cuda_backend)]
                    {
                        let built = shearlet3d_core::backend::cuda::CudaPyramidPlan::<$ty>::new(x.shape(),levels,mode,transition,&execution);
                        if let Some(e) = callback_error.borrow_mut().take() { return Err(e); }
                        let plan = built.map_err(error)?;
                        let data = py.detach(|| plan.decompose(x.view(),domain)).map_err(error)?;
                        Storage::$cuda { plan,data }
                    }
                    #[cfg(not(cuda_backend))]
                    { return Err(error(shearlet3d_core::Error::Backend("this extension was built without CUDA; install a CUDA-capable artifact or select backend='cpu'".into()))); }
                },
            }
        }};
    }
    let inner = match dtype {
        "float32" => decompose!(f32, F32, CudaF32),
        "float64" => decompose!(f64, F64, CudaF64),
        _ => {
            return Err(PyValueError::new_err(
                "dtype must be 'float32' or 'float64'",
            ));
        }
    };
    Ok(Pyramid { inner, fourier })
}

#[pyfunction]
pub fn pyramid_reconstruct(py: Python<'_>, pyramid: &Pyramid) -> PyResult<Py<PyAny>> {
    match &pyramid.inner {
        Storage::F32 { plan, data } => Ok(convert::owned(
            py,
            py.detach(|| plan.reconstruct(data)).map_err(error)?,
        )),
        Storage::F64 { plan, data } => Ok(convert::owned(
            py,
            py.detach(|| plan.reconstruct(data)).map_err(error)?,
        )),
        #[cfg(cuda_backend)]
        Storage::CudaF32 { plan, data } => Ok(convert::owned(
            py,
            py.detach(|| plan.reconstruct(data)).map_err(error)?,
        )),
        #[cfg(cuda_backend)]
        Storage::CudaF64 { plan, data } => Ok(convert::owned(
            py,
            py.detach(|| plan.reconstruct(data)).map_err(error)?,
        )),
    }
}

fn shape(value: &str) -> PyResult<ConvolutionShape> {
    match value {
        "full" => Ok(ConvolutionShape::Full),
        "same" => Ok(ConvolutionShape::Same),
        "valid" => Ok(ConvolutionShape::Valid),
        _ => Err(PyValueError::new_err(
            "shape must be 'full', 'same', or 'valid'",
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (a,b, *, shape="full", axes=None, dtype="float64", backend="cpu", threads=None, memory_limit_bytes=None, gpu_memory_limit_bytes=None))]
pub fn convolve(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    shape: &str,
    axes: Option<Vec<usize>>,
    dtype: &str,
    backend: &str,
    threads: Option<usize>,
    memory_limit_bytes: Option<usize>,
    gpu_memory_limit_bytes: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let shape = self::shape(shape)?;
    let execution = convert::execution(
        py,
        backend,
        threads,
        memory_limit_bytes,
        gpu_memory_limit_bytes,
    )?;
    let complex = convert::is_complex(a)? || convert::is_complex(b)?;
    macro_rules! convolve {
        ($ty:ty) => {{
            if complex {
                let a = convert::complex_array::<$ty>(a)?;
                let b = convert::complex_array::<$ty>(b)?;
                Ok(convert::owned(
                    py,
                    py.detach(|| {
                        convolution::convolve_complex(
                            a.view(),
                            b.view(),
                            shape,
                            axes.as_deref(),
                            &execution,
                        )
                    })
                    .map_err(error)?,
                ))
            } else {
                let a = convert::real_array::<$ty>(a)?;
                let b = convert::real_array::<$ty>(b)?;
                Ok(convert::owned(
                    py,
                    py.detach(|| {
                        convolution::convolve(
                            a.view(),
                            b.view(),
                            shape,
                            axes.as_deref(),
                            &execution,
                        )
                    })
                    .map_err(error)?,
                ))
            }
        }};
    }
    match dtype {
        "float32" => convolve!(f32),
        "float64" => convolve!(f64),
        _ => Err(PyValueError::new_err(
            "dtype must be 'float32' or 'float64'",
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (a,h0,h1, *, shape="full", backend="cpu", dtype="float64", threads=None, memory_limit_bytes=None, gpu_memory_limit_bytes=None))]
pub fn convolve_separable(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    h0: &Bound<'_, PyAny>,
    h1: &Bound<'_, PyAny>,
    shape: &str,
    backend: &str,
    dtype: &str,
    threads: Option<usize>,
    memory_limit_bytes: Option<usize>,
    gpu_memory_limit_bytes: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let shape = self::shape(shape)?;
    let execution = convert::execution(
        py,
        backend,
        threads,
        memory_limit_bytes,
        gpu_memory_limit_bytes,
    )?;
    macro_rules! convolve {
        ($ty:ty) => {{
            let a = convert::real_array::<$ty>(a)?
                .into_dimensionality::<Ix2>()
                .map_err(|_| PyValueError::new_err("a must have rank 2"))?;
            let h0 = convert::real_array::<$ty>(h0)?
                .into_dimensionality::<Ix1>()
                .map_err(|_| PyValueError::new_err("h0 must have rank 1"))?;
            let h1 = convert::real_array::<$ty>(h1)?
                .into_dimensionality::<Ix1>()
                .map_err(|_| PyValueError::new_err("h1 must have rank 1"))?;
            Ok(convert::owned(
                py,
                py.detach(|| {
                    convolution::convolve_separable(
                        a.view(),
                        h0.view(),
                        h1.view(),
                        shape,
                        &execution,
                    )
                })
                .map_err(error)?,
            ))
        }};
    }
    match dtype {
        "float32" => convolve!(f32),
        "float64" => convolve!(f64),
        _ => Err(PyValueError::new_err(
            "dtype must be 'float32' or 'float64'",
        )),
    }
}
