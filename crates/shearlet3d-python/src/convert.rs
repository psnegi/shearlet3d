use ndarray::{Array3, ArrayD, Ix3, IxDyn};
use numpy::{IntoPyArray, PyArrayDyn, PyArrayMethods};
use pyo3::{
    exceptions::{PyMemoryError, PyOSError, PyRuntimeError, PyValueError},
    prelude::*,
};
use shearlet3d_core::{
    error::Error,
    options::{Backend, ExecutionOptions},
    scalar::Real,
};

pub fn error(error: Error) -> PyErr {
    let message = error.to_string();
    match error {
        Error::Memory { .. } => PyMemoryError::new_err(message),
        Error::Backend(_) | Error::Cache(_) => PyRuntimeError::new_err(message),
        Error::Io(_) => PyOSError::new_err(message),
        _ => PyValueError::new_err(message),
    }
}

/// The sole ownership boundary: iterate logical indices once into a C-order Rust allocation.
/// No NumPy borrow survives this function, and detached execution cannot observe input mutation.
pub fn real_array<T: Real>(input: &Bound<'_, PyAny>) -> PyResult<ArrayD<T>> {
    let py = input.py();
    let array = py.import("numpy")?.call_method1("asarray", (input,))?;
    let dtype = array.getattr("dtype")?;
    let kind: String = dtype.getattr("kind")?.extract()?;
    let itemsize: usize = dtype.getattr("itemsize")?.extract()?;
    let native: bool = dtype.getattr("isnative")?.extract()?;
    // NumPy's byte-order normalization is a representation conversion, never an axis permutation.
    let array = if native {
        array
    } else {
        let native_dtype = dtype.call_method1("newbyteorder", ("=",))?;
        array.call_method1("astype", (native_dtype,))?
    };
    macro_rules! copy {
        ($source:ty, $convert:ident) => {{
            let typed = array.cast::<PyArrayDyn<$source>>()?;
            let borrow = typed.readonly();
            let view = borrow.as_array();
            let count = shearlet3d_core::error::checked_product(view.shape()).map_err(error)?;
            let mut values = Vec::new();
            values
                .try_reserve_exact(count)
                .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
            for &value in view.iter() {
                let value = T::$convert(value as _).ok_or_else(|| {
                    PyValueError::new_err("sample cannot be represented in requested precision")
                })?;
                if !value.is_finite() {
                    return Err(PyValueError::new_err("input contains nonfinite samples"));
                }
                values.push(value);
            }
            ArrayD::from_shape_vec(IxDyn(view.shape()), values)
                .map_err(|e| PyValueError::new_err(e.to_string()))
        }};
    }
    match (kind.as_str(), itemsize) {
        ("f", 4) => copy!(f32, from_f64),
        ("f", 8) => copy!(f64, from_f64),
        ("i", 1) => copy!(i8, from_i64),
        ("i", 2) => copy!(i16, from_i64),
        ("i", 4) => copy!(i32, from_i64),
        ("i", 8) => copy!(i64, from_i64),
        ("u", 1) => copy!(u8, from_u64),
        ("u", 2) => copy!(u16, from_u64),
        ("u", 4) => copy!(u32, from_u64),
        ("u", 8) => copy!(u64, from_u64),
        _ => Err(PyValueError::new_err(
            "expected a real float32/float64 or integer array; complex, object, boolean and unsupported floating types are not spatial input",
        )),
    }
}

pub fn volume<T: Real>(input: &Bound<'_, PyAny>) -> PyResult<Array3<T>> {
    real_array(input)?
        .into_dimensionality::<Ix3>()
        .map_err(|_| PyValueError::new_err("transform input must have rank 3 [row,column,frame]"))
}

pub fn owned<T: numpy::Element, D: ndarray::Dimension>(
    py: Python<'_>,
    array: ndarray::Array<T, D>,
) -> Py<PyAny> {
    array.into_pyarray(py).into_any().unbind()
}

pub fn is_complex(input: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(input
        .py()
        .import("numpy")?
        .call_method1("asarray", (input,))?
        .getattr("dtype")?
        .getattr("kind")?
        .extract::<String>()?
        == "c")
}

pub fn complex_array<T: Real>(
    input: &Bound<'_, PyAny>,
) -> PyResult<ArrayD<num_complex::Complex<T>>> {
    if !is_complex(input)? {
        return Ok(real_array::<T>(input)?.mapv(|x| num_complex::Complex::new(x, T::zero())));
    }
    let array = input
        .py()
        .import("numpy")?
        .call_method1("asarray", (input,))?;
    let dtype = array.getattr("dtype")?;
    let native: bool = dtype.getattr("isnative")?.extract()?;
    let array = if native {
        array
    } else {
        array.call_method1("astype", (dtype.call_method1("newbyteorder", ("=",))?,))?
    };
    let size: usize = dtype.getattr("itemsize")?.extract()?;
    macro_rules! copy {
        ($ty:ty) => {{
            let typed = array.cast::<PyArrayDyn<num_complex::Complex<$ty>>>()?;
            let borrow = typed.readonly();
            let view = borrow.as_array();
            let count = shearlet3d_core::error::checked_product(view.shape()).map_err(error)?;
            let mut values = Vec::new();
            values
                .try_reserve_exact(count)
                .map_err(|e| PyMemoryError::new_err(e.to_string()))?;
            for value in view.iter() {
                let re = T::from_f64(value.re as f64)
                    .ok_or_else(|| PyValueError::new_err("unrepresentable complex sample"))?;
                let im = T::from_f64(value.im as f64)
                    .ok_or_else(|| PyValueError::new_err("unrepresentable complex sample"))?;
                if !re.is_finite() || !im.is_finite() {
                    return Err(PyValueError::new_err("input contains nonfinite samples"));
                }
                values.push(num_complex::Complex::new(re, im));
            }
            ArrayD::from_shape_vec(IxDyn(view.shape()), values)
                .map_err(|e| PyValueError::new_err(e.to_string()))
        }};
    }
    match size {
        8 => copy!(f32),
        16 => copy!(f64),
        _ => Err(PyValueError::new_err("expected complex64 or complex128")),
    }
}

pub fn json(py: Python<'_>, value: &impl serde::Serialize) -> PyResult<Py<PyAny>> {
    let text = serde_json::to_string(value).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(py.import("json")?.call_method1("loads", (text,))?.unbind())
}

pub fn execution(
    py: Python<'_>,
    backend: &str,
    threads: Option<usize>,
    memory_limit_bytes: Option<usize>,
    gpu_memory_limit_bytes: Option<usize>,
) -> PyResult<ExecutionOptions> {
    let selected: Backend = backend.parse().map_err(error)?;
    if matches!(selected, Backend::Cuda(_)) {
        py.import("shearlet3d._cuda")?.call_method0("prepare")?;
    }
    Ok(ExecutionOptions {
        backend: selected,
        threads,
        memory_limit_bytes,
        gpu_memory_limit_bytes,
    })
}
