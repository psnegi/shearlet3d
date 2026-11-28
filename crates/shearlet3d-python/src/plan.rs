use crate::convert::{self, error};
use pyo3::{exceptions::PyValueError, prelude::*};
use shearlet3d_core::{
    coefficients::Coefficients, noise::NoiseCalibration, options::TransformOptions,
    plan::ShearletPlan, serialization,
};
use std::path::PathBuf;

enum PlanStorage {
    F32(ShearletPlan<f32>),
    F64(ShearletPlan<f64>),
}
pub enum CoefficientStorage {
    F32(Coefficients<f32>),
    F64(Coefficients<f64>),
}
pub enum CalibrationStorage {
    F32(NoiseCalibration<f32>),
    F64(NoiseCalibration<f64>),
}

fn options(
    levels: usize,
    directions: Option<Vec<[usize; 2]>>,
    filter_sizes: Option<Vec<usize>>,
    filter_kind: &str,
    pyramid_mode: f64,
) -> PyResult<TransformOptions> {
    let kind = filter_kind.parse().map_err(error)?;
    let mut options = if let Some(directions) = directions {
        if directions.len() != levels || levels == 0 {
            return Err(PyValueError::new_err(
                "directions must contain one pair per positive level",
            ));
        }
        TransformOptions {
            levels,
            directions,
            filter_sizes: filter_sizes.unwrap_or_else(|| {
                vec![
                    match kind {
                        shearlet3d_core::options::FilterKind::Weighted => 24,
                        shearlet3d_core::options::FilterKind::Inclusive => 25,
                        shearlet3d_core::options::FilterKind::Characteristic => 8,
                    };
                    levels
                ]
            }),
            filter_kind: kind,
            pyramid_mode,
        }
    } else {
        let mut defaults = TransformOptions::for_levels(levels, kind).map_err(error)?;
        if let Some(sizes) = filter_sizes {
            defaults.filter_sizes = sizes;
        }
        defaults
    };
    options.pyramid_mode = pyramid_mode;
    options.validate().map_err(error)?;
    Ok(options)
}

#[pyfunction]
#[pyo3(signature = (x, *, multipliers=None, levels=3, directions=None, filter_sizes=None, filter_kind="weighted", pyramid_mode=1.5, dtype="float64", backend="cpu", threads=None, memory_limit_bytes=None, gpu_memory_limit_bytes=None))]
pub fn denoise_zero(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    multipliers: Option<Vec<f64>>,
    levels: usize,
    directions: Option<Vec<[usize; 2]>>,
    filter_sizes: Option<Vec<usize>>,
    filter_kind: &str,
    pyramid_mode: f64,
    dtype: &str,
    backend: &str,
    threads: Option<usize>,
    memory_limit_bytes: Option<usize>,
    gpu_memory_limit_bytes: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let options = options(levels, directions, filter_sizes, filter_kind, pyramid_mode)?;
    let execution = convert::execution(
        py,
        backend,
        threads,
        memory_limit_bytes,
        gpu_memory_limit_bytes,
    )?;
    execution.validate().map_err(error)?;
    match dtype {
        "float32" => unchanged::<f32>(py, x, multipliers, &options, &execution),
        "float64" => unchanged::<f64>(py, x, multipliers, &options, &execution),
        _ => Err(PyValueError::new_err(
            "dtype must be 'float32' or 'float64'",
        )),
    }
}

fn unchanged<T: shearlet3d_core::Real + numpy::Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    multipliers: Option<Vec<f64>>,
    options: &TransformOptions,
    execution: &shearlet3d_core::ExecutionOptions,
) -> PyResult<Py<PyAny>> {
    let array = py.import("numpy")?.call_method1("asarray", (x,))?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    if shape.len() != 3 {
        return Err(PyValueError::new_err(
            "transform input must have rank 3 [row,column,frame]",
        ));
    }
    shearlet3d_core::shape::ShapePlan::new(&shape, options.levels, options.pyramid_mode)
        .map_err(error)?;
    let bytes = shearlet3d_core::error::checked_bytes(
        shearlet3d_core::error::checked_product(&shape).map_err(error)?,
        std::mem::size_of::<T>(),
    )
    .map_err(error)?;
    shearlet3d_core::error::check_memory(
        bytes,
        execution.memory_limit_bytes,
        "owned zero-noise output",
    )
    .map_err(error)?;
    let multipliers: Vec<T> = multipliers
        .map(|values| {
            values
                .into_iter()
                .map(shearlet3d_core::scalar::cast)
                .collect()
        })
        .unwrap_or_else(|| shearlet3d_core::denoise::default_multipliers(options.levels));
    shearlet3d_core::denoise::validate_parameters(T::zero(), &multipliers, options.levels)
        .map_err(error)?;
    Ok(convert::owned(py, convert::volume::<T>(&array)?))
}

#[pyclass(module = "shearlet3d", name = "Plan")]
pub struct Plan {
    inner: PlanStorage,
}

#[pymethods]
impl Plan {
    #[new]
    #[pyo3(signature = (shape, *, levels=3, directions=None, filter_sizes=None, filter_kind="weighted", pyramid_mode=1.5, dtype="float64", backend="cpu", threads=None, memory_limit_bytes=None, gpu_memory_limit_bytes=None))]
    fn new(
        py: Python<'_>,
        shape: [usize; 3],
        levels: usize,
        directions: Option<Vec<[usize; 2]>>,
        filter_sizes: Option<Vec<usize>>,
        filter_kind: &str,
        pyramid_mode: f64,
        dtype: &str,
        backend: &str,
        threads: Option<usize>,
        memory_limit_bytes: Option<usize>,
        gpu_memory_limit_bytes: Option<usize>,
    ) -> PyResult<Self> {
        let options = options(levels, directions, filter_sizes, filter_kind, pyramid_mode)?;
        let execution = convert::execution(
            py,
            backend,
            threads,
            memory_limit_bytes,
            gpu_memory_limit_bytes,
        )?;
        let inner = match dtype {
            "float32" => PlanStorage::F32(
                py.detach(|| ShearletPlan::new(shape, options, execution))
                    .map_err(error)?,
            ),
            "float64" => PlanStorage::F64(
                py.detach(|| ShearletPlan::new(shape, options, execution))
                    .map_err(error)?,
            ),
            _ => {
                return Err(PyValueError::new_err(
                    "dtype must be 'float32' or 'float64'",
                ));
            }
        };
        Ok(Self { inner })
    }

    #[getter]
    fn shape(&self) -> [usize; 3] {
        match &self.inner {
            PlanStorage::F32(p) => p.shape(),
            PlanStorage::F64(p) => p.shape(),
        }
    }
    #[getter]
    fn dtype(&self) -> &'static str {
        match &self.inner {
            PlanStorage::F32(_) => "float32",
            PlanStorage::F64(_) => "float64",
        }
    }
    #[getter]
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner {
            PlanStorage::F32(p) => convert::json(py, p.metadata()),
            PlanStorage::F64(p) => convert::json(py, p.metadata()),
        }
    }

    fn forward(&mut self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<PyCoefficients> {
        let inner = match &mut self.inner {
            PlanStorage::F32(p) => {
                let x = convert::volume(x)?;
                CoefficientStorage::F32(py.detach(|| p.forward(x.view())).map_err(error)?)
            }
            PlanStorage::F64(p) => {
                let x = convert::volume(x)?;
                CoefficientStorage::F64(py.detach(|| p.forward(x.view())).map_err(error)?)
            }
        };
        Ok(PyCoefficients { inner })
    }

    fn inverse(&mut self, py: Python<'_>, coefficients: &PyCoefficients) -> PyResult<Py<PyAny>> {
        match (&mut self.inner, &coefficients.inner) {
            (PlanStorage::F32(p), CoefficientStorage::F32(c)) => Ok(convert::owned(
                py,
                py.detach(|| p.inverse(c)).map_err(error)?,
            )),
            (PlanStorage::F64(p), CoefficientStorage::F64(c)) => Ok(convert::owned(
                py,
                py.detach(|| p.inverse(c)).map_err(error)?,
            )),
            _ => Err(PyValueError::new_err(
                "coefficient precision does not match plan",
            )),
        }
    }

    #[pyo3(signature = (noise=None, *, seed=0, recalibrate=false))]
    fn calibrate(
        &mut self,
        py: Python<'_>,
        noise: Option<&Bound<'_, PyAny>>,
        seed: u64,
        recalibrate: bool,
    ) -> PyResult<PyNoiseCalibration> {
        let inner = match &mut self.inner {
            PlanStorage::F32(p) => CalibrationStorage::F32(if let Some(noise) = noise {
                let x = convert::volume(noise)?;
                py.detach(|| p.calibrate(x.view())).map_err(error)?
            } else {
                py.detach(|| serialization::cache_calibration(p, seed, recalibrate))
                    .map_err(error)?
            }),
            PlanStorage::F64(p) => CalibrationStorage::F64(if let Some(noise) = noise {
                let x = convert::volume(noise)?;
                py.detach(|| p.calibrate(x.view())).map_err(error)?
            } else {
                py.detach(|| serialization::cache_calibration(p, seed, recalibrate))
                    .map_err(error)?
            }),
        };
        Ok(PyNoiseCalibration { inner })
    }

    #[pyo3(signature = (x, *, sigma=None, multipliers=None, calibration=None))]
    fn denoise(
        &mut self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        sigma: Option<f64>,
        multipliers: Option<Vec<f64>>,
        calibration: Option<&PyNoiseCalibration>,
    ) -> PyResult<Py<PyAny>> {
        if sigma.is_some_and(|s| !s.is_finite() || s < 0.0) {
            return Err(PyValueError::new_err(
                "sigma must be finite and nonnegative",
            ));
        }
        macro_rules! denoise {
            ($p:ident, $ty:ty, $variant:ident) => {{
                let x = convert::volume::<$ty>(x)?;
                if x.shape() != $p.shape() {
                    return Err(PyValueError::new_err("input shape does not match plan"));
                }
                let sigma = match sigma {
                    Some(v) => v as $ty,
                    None => py
                        .detach(|| {
                            shearlet3d_core::noise::estimate_sigma_with_execution(
                                x.view().into_dyn(),
                                $p.execution(),
                            )
                        })
                        .map_err(error)?,
                };
                if !sigma.is_finite() {
                    return Err(PyValueError::new_err(
                        "sigma is not finite in the requested precision",
                    ));
                }
                let multipliers: Vec<$ty> = multipliers
                    .map(|m| m.into_iter().map(|x| x as $ty).collect())
                    .unwrap_or_else(|| {
                        shearlet3d_core::denoise::default_multipliers($p.options().levels)
                    });
                shearlet3d_core::denoise::validate_parameters(
                    sigma,
                    &multipliers,
                    $p.options().levels,
                )
                .map_err(error)?;
                if sigma == 0.0 {
                    return Ok(convert::owned(py, x));
                }
                let generated;
                let calibration = match calibration {
                    Some(PyNoiseCalibration {
                        inner: CalibrationStorage::$variant(c),
                    }) => c,
                    Some(_) => {
                        return Err(PyValueError::new_err(
                            "calibration precision does not match plan",
                        ));
                    }
                    None => {
                        generated = py
                            .detach(|| serialization::cache_calibration($p, 0, false))
                            .map_err(error)?;
                        &generated
                    }
                };
                let result = py
                    .detach(|| $p.denoise(x.view(), sigma, &multipliers, calibration))
                    .map_err(error)?;
                Ok(convert::owned(py, result))
            }};
        }
        match &mut self.inner {
            PlanStorage::F32(p) => denoise!(p, f32, F32),
            PlanStorage::F64(p) => denoise!(p, f64, F64),
        }
    }

    #[pyo3(signature = (*, materialize=false))]
    fn estimate_memory(&self, py: Python<'_>, materialize: bool) -> PyResult<Py<PyAny>> {
        match &self.inner {
            PlanStorage::F32(p) => convert::json(
                py,
                &py.detach(|| p.estimate_memory(materialize))
                    .map_err(error)?,
            ),
            PlanStorage::F64(p) => convert::json(
                py,
                &py.detach(|| p.estimate_memory(materialize))
                    .map_err(error)?,
            ),
        }
    }
}

#[pyclass(module = "shearlet3d", name = "Coefficients")]
pub struct PyCoefficients {
    pub inner: CoefficientStorage,
}
#[pymethods]
impl PyCoefficients {
    #[getter]
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner {
            CoefficientStorage::F32(c) => convert::json(py, c.metadata()),
            CoefficientStorage::F64(c) => convert::json(py, c.metadata()),
        }
    }
    fn detail(
        &self,
        py: Python<'_>,
        cone: usize,
        level: usize,
        l2: usize,
        l1: usize,
    ) -> PyResult<Py<PyAny>> {
        match &self.inner {
            CoefficientStorage::F32(c) => Ok(convert::owned(
                py,
                py.detach(|| c.detail(cone, level, l2, l1)).map_err(error)?,
            )),
            CoefficientStorage::F64(c) => Ok(convert::owned(
                py,
                py.detach(|| c.detail(cone, level, l2, l1)).map_err(error)?,
            )),
        }
    }
    fn approximation(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner {
            CoefficientStorage::F32(c) => Ok(convert::owned(
                py,
                py.detach(|| c.approximation()).map_err(error)?,
            )),
            CoefficientStorage::F64(c) => Ok(convert::owned(
                py,
                py.detach(|| c.approximation()).map_err(error)?,
            )),
        }
    }
    fn copy(&self, py: Python<'_>) -> PyResult<Self> {
        Ok(Self {
            inner: match &self.inner {
                CoefficientStorage::F32(c) => {
                    CoefficientStorage::F32(py.detach(|| c.copy()).map_err(error)?)
                }
                CoefficientStorage::F64(c) => {
                    CoefficientStorage::F64(py.detach(|| c.copy()).map_err(error)?)
                }
            },
        })
    }
    fn to_host(&self, py: Python<'_>) -> PyResult<Self> {
        Ok(Self {
            inner: match &self.inner {
                CoefficientStorage::F32(c) => {
                    CoefficientStorage::F32(py.detach(|| c.to_host()).map_err(error)?)
                }
                CoefficientStorage::F64(c) => {
                    CoefficientStorage::F64(py.detach(|| c.to_host()).map_err(error)?)
                }
            },
        })
    }
    fn filled_like(&self, py: Python<'_>, value: f64) -> PyResult<Self> {
        Ok(Self {
            inner: match &self.inner {
                CoefficientStorage::F32(c) => CoefficientStorage::F32(
                    py.detach(|| c.filled_like(value as f32)).map_err(error)?,
                ),
                CoefficientStorage::F64(c) => {
                    CoefficientStorage::F64(py.detach(|| c.filled_like(value)).map_err(error)?)
                }
            },
        })
    }
    fn axpby(&self, py: Python<'_>, other: &Self, alpha: f64, beta: f64) -> PyResult<Self> {
        let inner = match (&self.inner, &other.inner) {
            (CoefficientStorage::F32(a), CoefficientStorage::F32(b)) => CoefficientStorage::F32(
                py.detach(|| a.axpby(b, alpha as f32, beta as f32))
                    .map_err(error)?,
            ),
            (CoefficientStorage::F64(a), CoefficientStorage::F64(b)) => {
                CoefficientStorage::F64(py.detach(|| a.axpby(b, alpha, beta)).map_err(error)?)
            }
            _ => return Err(PyValueError::new_err("coefficient precisions do not match")),
        };
        Ok(Self { inner })
    }
    #[pyo3(signature = (path, *, overwrite=false))]
    fn save(&self, py: Python<'_>, path: PathBuf, overwrite: bool) -> PyResult<()> {
        match &self.inner {
            CoefficientStorage::F32(c) => py
                .detach(|| serialization::save_coefficients(&path, c, overwrite))
                .map_err(error),
            CoefficientStorage::F64(c) => py
                .detach(|| serialization::save_coefficients(&path, c, overwrite))
                .map_err(error),
        }
    }
    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let metadata = py
            .detach(|| serialization::read_coefficient_metadata(&path))
            .map_err(error)?;
        let inner = match metadata.dtype.as_str() {
            "float32" => CoefficientStorage::F32(
                py.detach(|| serialization::load_coefficients(&path, None))
                    .map_err(error)?,
            ),
            "float64" => CoefficientStorage::F64(
                py.detach(|| serialization::load_coefficients(&path, None))
                    .map_err(error)?,
            ),
            _ => {
                return Err(PyValueError::new_err(
                    "unsupported saved coefficient precision",
                ));
            }
        };
        Ok(Self { inner })
    }
}

#[pyclass(module = "shearlet3d", name = "NoiseCalibration")]
pub struct PyNoiseCalibration {
    pub inner: CalibrationStorage,
}
#[pymethods]
impl PyNoiseCalibration {
    #[getter]
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner {
            CalibrationStorage::F32(c) => convert::json(py, &c.metadata),
            CalibrationStorage::F64(c) => convert::json(py, &c.metadata),
        }
    }
    #[getter]
    fn gains(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.inner {
            CalibrationStorage::F32(c) => convert::json(py, &c.gains),
            CalibrationStorage::F64(c) => convert::json(py, &c.gains),
        }
    }
    #[getter]
    fn lowpass_gain(&self) -> f64 {
        match &self.inner {
            CalibrationStorage::F32(c) => c.lowpass_gain as f64,
            CalibrationStorage::F64(c) => c.lowpass_gain,
        }
    }
    #[getter]
    fn origin(&self) -> &str {
        match &self.inner {
            CalibrationStorage::F32(c) => &c.origin,
            CalibrationStorage::F64(c) => &c.origin,
        }
    }
    #[getter]
    fn noise_hash(&self) -> &str {
        match &self.inner {
            CalibrationStorage::F32(c) => &c.noise_hash,
            CalibrationStorage::F64(c) => &c.noise_hash,
        }
    }
    #[getter]
    fn seed(&self) -> Option<u64> {
        match &self.inner {
            CalibrationStorage::F32(c) => c.seed,
            CalibrationStorage::F64(c) => c.seed,
        }
    }
    #[getter]
    fn stream(&self) -> Option<u64> {
        match &self.inner {
            CalibrationStorage::F32(c) => c.stream,
            CalibrationStorage::F64(c) => c.stream,
        }
    }
    #[pyo3(signature = (path, *, overwrite=false))]
    fn save(&self, py: Python<'_>, path: PathBuf, overwrite: bool) -> PyResult<()> {
        match &self.inner {
            CalibrationStorage::F32(c) => py
                .detach(|| serialization::save_calibration(&path, c, overwrite))
                .map_err(error),
            CalibrationStorage::F64(c) => py
                .detach(|| serialization::save_calibration(&path, c, overwrite))
                .map_err(error),
        }
    }
    #[staticmethod]
    fn load(py: Python<'_>, path: PathBuf) -> PyResult<Self> {
        let metadata = py
            .detach(|| serialization::read_calibration_metadata(&path))
            .map_err(error)?;
        let inner = match metadata.dtype.as_str() {
            "float32" => CalibrationStorage::F32(
                py.detach(|| serialization::load_calibration(&path))
                    .map_err(error)?,
            ),
            "float64" => CalibrationStorage::F64(
                py.detach(|| serialization::load_calibration(&path))
                    .map_err(error)?,
            ),
            _ => {
                return Err(PyValueError::new_err(
                    "unsupported saved calibration precision",
                ));
            }
        };
        Ok(Self { inner })
    }
}
