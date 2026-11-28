//! Python owns argument conversion only; all numerical work and CLI execution remain native.
mod convert;
mod generic;
mod plan;

use crate::convert::error;
use pyo3::prelude::*;
use shearlet3d_cli::io::VolumeData;
use std::path::PathBuf;

#[pyfunction]
#[pyo3(signature = (x, *, backend="cpu"))]
fn estimate_sigma(py: Python<'_>, x: &Bound<'_, PyAny>, backend: &str) -> PyResult<f64> {
    let x = convert::real_array::<f64>(x)?;
    let execution = convert::execution(py, backend, None, None, None)?;
    py.detach(|| shearlet3d_core::noise::estimate_sigma_with_execution(x.view(), &execution))
        .map_err(error)
}

fn measured(
    py: Python<'_>,
    reference: &Bound<'_, PyAny>,
    estimate: &Bound<'_, PyAny>,
    data_range: f64,
) -> PyResult<shearlet3d_core::metrics::Metrics> {
    // Convert before subtraction: integer metrics must never wrap at the input dtype.
    let a = convert::real_array::<f64>(reference)?;
    let b = convert::real_array::<f64>(estimate)?;
    py.detach(|| shearlet3d_core::metrics::measure(a.view(), b.view(), data_range))
        .map_err(error)
}

#[pyfunction]
#[pyo3(signature = (reference, estimate, *, data_range))]
fn psnr(
    py: Python<'_>,
    reference: &Bound<'_, PyAny>,
    estimate: &Bound<'_, PyAny>,
    data_range: f64,
) -> PyResult<f64> {
    Ok(measured(py, reference, estimate, data_range)?.psnr)
}
#[pyfunction]
#[pyo3(signature = (reference, estimate, *, db=true))]
fn snr(
    py: Python<'_>,
    reference: &Bound<'_, PyAny>,
    estimate: &Bound<'_, PyAny>,
    db: bool,
) -> PyResult<f64> {
    let m = measured(py, reference, estimate, 1.0)?;
    Ok(if db { m.snr_db } else { m.snr_linear })
}
#[pyfunction]
fn rmse(
    py: Python<'_>,
    reference: &Bound<'_, PyAny>,
    estimate: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    Ok(measured(py, reference, estimate, 1.0)?.rmse)
}
#[pyfunction]
fn frobenius_error(
    py: Python<'_>,
    reference: &Bound<'_, PyAny>,
    estimate: &Bound<'_, PyAny>,
) -> PyResult<f64> {
    Ok(measured(py, reference, estimate, 1.0)?.frobenius_error)
}

#[pyclass(module = "shearlet3d")]
struct Volume {
    #[pyo3(get)]
    data: Py<PyAny>,
    #[pyo3(get)]
    frame_rate: Option<f64>,
    #[pyo3(get)]
    metadata: Py<PyAny>,
}

#[pyfunction]
#[pyo3(signature = (path, *, key="X", rgb="error"))]
fn read_volume(py: Python<'_>, path: PathBuf, key: &str, rgb: &str) -> PyResult<Volume> {
    let volume = py
        .detach(|| shearlet3d_cli::io::read_volume(&path, key, rgb))
        .map_err(error)?;
    let data = match volume.data {
        VolumeData::U8(x) => convert::owned(py, x),
        VolumeData::U16(x) => convert::owned(py, x),
        VolumeData::F32(x) => convert::owned(py, x),
        VolumeData::F64(x) => convert::owned(py, x),
        VolumeData::I8(x) => convert::owned(py, x),
        VolumeData::I16(x) => convert::owned(py, x),
        VolumeData::I32(x) => convert::owned(py, x),
        VolumeData::U32(x) => convert::owned(py, x),
        VolumeData::I64(x) => convert::owned(py, x),
        VolumeData::U64(x) => convert::owned(py, x),
    };
    Ok(Volume {
        data,
        frame_rate: volume.frame_rate,
        metadata: convert::json(py, &volume.metadata)?,
    })
}

#[pyfunction]
fn run_cli(py: Python<'_>, args: Vec<String>) -> i32 {
    py.detach(|| shearlet3d_cli::run_cli(args))
}

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_class::<plan::Plan>()?;
    module.add_class::<plan::PyCoefficients>()?;
    module.add_class::<plan::PyNoiseCalibration>()?;
    module.add_class::<generic::Pyramid>()?;
    module.add_class::<Volume>()?;
    module.add_function(wrap_pyfunction!(estimate_sigma, module)?)?;
    module.add_function(wrap_pyfunction!(psnr, module)?)?;
    module.add_function(wrap_pyfunction!(plan::denoise_zero, module)?)?;
    module.add_function(wrap_pyfunction!(snr, module)?)?;
    module.add_function(wrap_pyfunction!(rmse, module)?)?;
    module.add_function(wrap_pyfunction!(frobenius_error, module)?)?;
    module.add_function(wrap_pyfunction!(read_volume, module)?)?;
    module.add_function(wrap_pyfunction!(run_cli, module)?)?;
    module.add_function(wrap_pyfunction!(generic::pyramid_decompose, module)?)?;
    module.add_function(wrap_pyfunction!(generic::pyramid_reconstruct, module)?)?;
    module.add_function(wrap_pyfunction!(generic::convolve, module)?)?;
    module.add_function(wrap_pyfunction!(generic::convolve_separable, module)?)?;
    Ok(())
}
