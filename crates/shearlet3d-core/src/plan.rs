use crate::coefficients::coefficient_storage_bytes;
use crate::convolution::{ConvolutionShape, convolution_workspace};
use crate::directional::DirectionalBand;
use crate::error::{check_memory, checked_bytes, checked_product, effective_host_limit};
use crate::filters::FilterBank;
use crate::noise::validate_samples;
use crate::pyramid::{Domain, PyramidMemory, PyramidPlan};
use crate::shape::{ShapePlan, filled};
use crate::{
    Backend, CoefficientStorage, Coefficients, DetailBlock, Error, ExecutionOptions,
    MemoryEstimate, Real, Result, TransformMetadata, TransformOptions,
};
use ndarray::{Array3, ArrayD, ArrayView3, Ix3};

pub struct ShearletPlan<T: Real> {
    pub(crate) metadata: TransformMetadata,
    pub(crate) options: TransformOptions,
    pub(crate) execution: ExecutionOptions,
    pub(crate) filters: FilterBank<T>,
    pub(crate) pyramid: Option<PyramidPlan<T>>,
    #[cfg(cuda_backend)]
    pub(crate) cuda: Option<crate::backend::cuda::CudaPlan<T>>,
}

impl<T: Real> ShearletPlan<T> {
    pub fn new(
        shape: [usize; 3],
        options: TransformOptions,
        execution: ExecutionOptions,
    ) -> Result<Self> {
        options.validate()?;
        execution.validate()?;
        let shapes = ShapePlan::new(&shape, options.levels, options.pyramid_mode)?;
        let metadata =
            TransformMetadata::new::<T>(shape, options.clone(), execution.backend.to_string())?;
        if matches!(execution.backend, Backend::Cuda(_)) {
            #[cfg(not(cuda_backend))]
            return Err(Error::Backend("this build has no CUDA executor; install a CUDA-capable build or request backend=cpu".into()));
        }
        check_memory(
            estimate_setup_host_bytes::<T>(&shapes, &options)?,
            effective_host_limit(execution.memory_limit_bytes),
            "filter setup before FFT planning",
        )?;
        // Build only bounded axis plans and factors before filter/volume allocations.
        let pyramid = if execution.backend == Backend::Cpu {
            Some(PyramidPlan::new(
                &shape,
                options.levels,
                options.pyramid_mode,
                None,
                execution.clone(),
            )?)
        } else {
            None
        };
        let host_bytes = match execution.backend {
            Backend::Cpu => {
                estimate_cpu_memory::<T>(
                    &shapes,
                    pyramid.as_ref().unwrap().memory_accounting(),
                    &options,
                    &execution,
                    false,
                )?
                .host_bytes
            }
            Backend::Cuda(_) => estimate_setup_host_bytes::<T>(&shapes, &options)?,
        };
        check_memory(
            host_bytes,
            effective_host_limit(execution.memory_limit_bytes),
            "shearlet padded working memory",
        )?;
        let filters = FilterBank::new(&options)?;
        match execution.backend {
            Backend::Cpu => Ok(Self {
                metadata,
                options,
                execution,
                filters,
                pyramid,
                #[cfg(cuda_backend)]
                cuda: None,
            }),
            Backend::Cuda(_) => {
                #[cfg(cuda_backend)]
                {
                    let cuda =
                        crate::backend::cuda::CudaPlan::new(shape, &options, &execution, &filters)?;
                    Ok(Self {
                        metadata,
                        options,
                        execution,
                        filters,
                        pyramid: None,
                        cuda: Some(cuda),
                    })
                }
                #[cfg(not(cuda_backend))]
                {
                    unreachable!("CUDA-disabled path rejected before allocation")
                }
            }
        }
    }
    pub fn shape(&self) -> [usize; 3] {
        self.metadata.original_shape
    }
    pub fn options(&self) -> &TransformOptions {
        &self.options
    }
    pub fn execution(&self) -> &ExecutionOptions {
        &self.execution
    }
    pub fn metadata(&self) -> &TransformMetadata {
        &self.metadata
    }
    pub fn calibration_identity(&self) -> String {
        #[cfg(cuda_backend)]
        if let Some(cuda) = &self.cuda {
            return cuda.numerical_identity();
        }
        format!(
            "{};dtype={};backend=cpu;math=precise",
            crate::coefficients::IMPLEMENTATION_ID,
            T::DTYPE
        )
    }
    pub fn estimate_memory(&self, materialize: bool) -> Result<MemoryEstimate> {
        #[cfg(cuda_backend)]
        if let Some(cuda) = &self.cuda {
            return cuda.estimate_memory(materialize);
        }
        let pyramid = self
            .pyramid
            .as_ref()
            .ok_or_else(|| Error::Backend("CPU pyramid is unavailable".into()))?;
        estimate_cpu_memory::<T>(
            pyramid.shapes(),
            pyramid.memory_accounting(),
            &self.options,
            &self.execution,
            materialize,
        )
    }
    pub(crate) fn validate_input(&self, input: ArrayView3<'_, T>) -> Result<()> {
        if input.shape() != self.shape() {
            return Err(Error::InvalidInput(format!(
                "input shape {:?} differs from plan {:?}",
                input.shape(),
                self.shape()
            )));
        }
        validate_samples(input.into_dyn())
    }
    pub(crate) fn preflight(&self, materialize: bool) -> Result<()> {
        let estimate = self.estimate_memory(materialize)?;
        check_memory(
            estimate.host_bytes,
            effective_host_limit(self.execution.memory_limit_bytes),
            if materialize {
                "materialized shearlet coefficients"
            } else {
                "streaming shearlet workspace"
            },
        )
    }
    pub(crate) fn convolution_execution(
        &self,
        materialized_bytes: usize,
    ) -> Result<ExecutionOptions> {
        let mut execution = self.execution.clone();
        // The convolution's budget is additional to the resident pyramid/filter/coefficient arrays.
        if let Some(limit) = effective_host_limit(execution.memory_limit_bytes) {
            let pyramid = self
                .pyramid
                .as_ref()
                .ok_or_else(|| Error::Backend("CPU pyramid is unavailable".into()))?;
            let resident = resident_bytes::<T>(pyramid.memory_accounting(), &self.options)?
                .checked_add(materialized_bytes)
                .ok_or_else(|| Error::Overflow("resident materialized bytes".into()))?;
            if resident >= limit {
                return Err(Error::Memory {
                    required: resident.saturating_add(1),
                    available: limit,
                    context: "resident pyramid/filter arrays leave no convolution workspace".into(),
                });
            }
            execution.memory_limit_bytes = Some(limit - resident);
        }
        Ok(execution)
    }
    pub fn forward(&mut self, input: ArrayView3<'_, T>) -> Result<Coefficients<T>> {
        self.validate_input(input)?;
        self.preflight(true)?;
        #[cfg(cuda_backend)]
        if let Some(cuda) = &mut self.cuda {
            return Ok(Coefficients {
                metadata: self.metadata.clone(),
                storage: CoefficientStorage::Cuda(cuda.forward(input)?),
            });
        }
        let pyramid = self
            .pyramid
            .as_ref()
            .ok_or_else(|| Error::Backend("CPU pyramid is unavailable".into()))?
            .decompose(input.into_dyn(), Domain::Spatial)?;
        let (bands, approximation) = pyramid.into_spatial()?;
        let mut details = Vec::new();
        let execution =
            self.convolution_execution(self.estimate_memory(true)?.coefficient_bytes)?;
        for (level, band) in bands.iter().enumerate() {
            let filters = &self.filters.levels[level];
            let kernels: Vec<_> = filters
                .kernels
                .iter()
                .map(|kernel| kernel.data.view().into_dyn())
                .collect();
            let mut workers = DirectionalBand::new(
                band.view(),
                filters.support,
                kernels.len(),
                &execution,
                self.execution.memory_limit_bytes.is_some(),
            )?;
            workers.run(
                &kernels,
                |_, _| Ok(()),
                |first, _, coefficients| {
                    for (kernel, &coefficient) in filters.kernels[first..].iter().zip(coefficients)
                    {
                        details.push(DetailBlock {
                            cone: kernel.cone,
                            level,
                            l2: kernel.l2,
                            l1: kernel.l1,
                            data: coefficient.clone().into_dimensionality::<Ix3>()?,
                        });
                    }
                    Ok(())
                },
            )?;
        }
        Ok(Coefficients {
            metadata: self.metadata.clone(),
            storage: CoefficientStorage::Cpu {
                approximation: approximation.into_dimensionality::<Ix3>()?,
                details,
            },
        })
    }
    pub fn inverse(&mut self, coefficients: &Coefficients<T>) -> Result<Array3<T>> {
        coefficients.validate()?;
        self.metadata.matches(&coefficients.metadata, false)?;
        #[cfg(cuda_backend)]
        if self.cuda.is_some() {
            self.preflight(false)?;
            let cuda = self.cuda.as_mut().unwrap();
            return match &coefficients.storage {
                CoefficientStorage::Cuda(c) => cuda.inverse(c),
                CoefficientStorage::Cpu {
                    approximation,
                    details,
                } => {
                    let uploaded = cuda.upload_coefficients(approximation.view(), details)?;
                    cuda.inverse(&uploaded)
                }
            };
        }
        let (approximation, details) = coefficients.cpu_parts()?;
        // Supplied coefficients already occupy physical memory, but must still fit
        // inside an explicit total working-set budget. Inverse needs no convolution.
        let memory = self
            .pyramid
            .as_ref()
            .ok_or_else(|| Error::Backend("CPU pyramid is unavailable".into()))?
            .memory_accounting();
        let coefficient_bytes =
            coefficient_storage_bytes::<T>(&self.metadata.shape_ladder, &self.options.directions)?;
        let inverse_bytes = add(
            add(
                memory.peak_bytes,
                filter_bytes::<T>(&self.options)?,
                "inverse pyramid and filters",
            )?,
            coefficient_bytes,
            "inverse resident coefficients",
        )?;
        check_resident_memory(
            inverse_bytes,
            coefficient_bytes,
            self.execution.memory_limit_bytes,
            effective_host_limit(None),
            "materialized inverse working memory",
        )?;
        let mut bands = Vec::<ArrayD<T>>::with_capacity(self.options.levels);
        for level in 0..self.options.levels {
            let shape = &self.metadata.shape_ladder[level];
            let mut sum = filled(shape, T::zero(), "directional reconstruction sum")?;
            for cone in 0..3 {
                let mut cone_sum = filled(shape, T::zero(), "directional cone sum")?;
                let [n2, n1] = self.options.directions[level];
                for l1 in 0..n1 {
                    for l2 in 0..n2 {
                        let detail = details
                            .iter()
                            .find(|d| (d.cone, d.level, d.l2, d.l1) == (cone, level, l2, l1))
                            .ok_or_else(|| {
                                Error::Metadata("missing directional coefficient".into())
                            })?;
                        for (dst, &value) in cone_sum.iter_mut().zip(detail.data.iter()) {
                            *dst = *dst + value;
                        }
                    }
                }
                for (dst, &value) in sum.iter_mut().zip(cone_sum.iter()) {
                    *dst = *dst + value;
                }
            }
            bands.push(sum);
        }
        let plan = self
            .pyramid
            .as_ref()
            .ok_or_else(|| Error::Backend("CPU pyramid is unavailable".into()))?;
        let pyramid = plan.from_spatial(bands, approximation.clone().into_dyn())?;
        Ok(plan.reconstruct(&pyramid)?.into_dimensionality::<Ix3>()?)
    }
}

fn add(a: usize, b: usize, context: &str) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| Error::Overflow(context.into()))
}
fn mul(a: usize, b: usize, context: &str) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| Error::Overflow(context.into()))
}
fn check_resident_memory(
    total: usize,
    resident: usize,
    configured: Option<usize>,
    physical: Option<usize>,
    context: &str,
) -> Result<()> {
    check_memory(total, configured, context)?;
    let additional = total
        .checked_sub(resident)
        .ok_or_else(|| Error::Overflow("resident memory exceeds total working set".into()))?;
    check_memory(additional, physical, context)
}
fn filter_bytes<T: Real>(options: &TransformOptions) -> Result<usize> {
    let mut samples = 0;
    for (&n, &[n2, n1]) in options.filter_sizes.iter().zip(&options.directions) {
        samples = add(
            samples,
            mul(
                mul(
                    n.checked_pow(3)
                        .ok_or_else(|| Error::Overflow("filter support product".into()))?,
                    n2,
                    "filter directions",
                )?,
                mul(n1, 3, "filter cones")?,
                "filter samples",
            )?,
            "filter bank samples",
        )?;
    }
    checked_bytes(samples, std::mem::size_of::<T>())
}
fn resident_bytes<T: Real>(memory: &PyramidMemory, options: &TransformOptions) -> Result<usize> {
    // At directional convolution the input, all real pyramid bands and retained
    // pyramid FFT plans/factors coexist. Denoising additionally keeps level and
    // cone sums. The convolution workspace already includes its coefficient output
    // (also used by in-place MAD), so do not count a third sum here. Using the
    // largest band for every level is conservative, without multiplying the ladder.
    let arrays = add(
        add(
            memory.original_bytes,
            memory.spatial_bytes,
            "input and pyramid bands",
        )?,
        mul(memory.largest_band_bytes, 2, "ordered level and cone sums")?,
        "resident streaming arrays",
    )?;
    add(
        add(
            arrays,
            memory.retained_bytes,
            "retained pyramid FFT and metadata",
        )?,
        filter_bytes::<T>(options)?,
        "resident filters",
    )
}
fn estimate_cpu_memory<T: Real>(
    shapes: &ShapePlan,
    memory: &PyramidMemory,
    options: &TransformOptions,
    execution: &ExecutionOptions,
    materialize: bool,
) -> Result<MemoryEstimate> {
    let coefficient_bytes =
        coefficient_storage_bytes::<T>(&shapes.shape_ladder, &options.directions)?;
    let mut base = add(
        memory.peak_bytes,
        filter_bytes::<T>(options)?,
        "pyramid and filters",
    )?;
    if materialize {
        base = add(base, coefficient_bytes, "materialized coefficient memory")?;
    }
    let resident = add(
        resident_bytes::<T>(memory, options)?,
        if materialize { coefficient_bytes } else { 0 },
        "resident plan memory",
    )?;
    let mut peak = base.max(resident);
    for (level, &support) in options.filter_sizes.iter().enumerate() {
        let mut conv_execution = execution.clone();
        conv_execution.backend = Backend::Cpu;
        let limit = effective_host_limit(execution.memory_limit_bytes);
        if let Some(limit) = limit {
            if resident >= limit {
                return Err(Error::Memory {
                    required: resident.saturating_add(1),
                    available: limit,
                    context: "padded pyramid and filter memory before convolution".into(),
                });
            }
            conv_execution.memory_limit_bytes = Some(limit - resident);
        }
        let workspace = convolution_workspace::<T>(
            &shapes.shape_ladder[level],
            &[support; 3],
            ConvolutionShape::Same,
            None,
            &conv_execution,
        )?;
        peak = peak.max(add(
            resident,
            workspace.workspace_bytes,
            "convolution plus resident plan memory",
        )?);
    }
    // Canonical f64 masks/geometry are constructed before numerical execution.
    peak = peak.max(add(
        estimate_setup_host_bytes::<T>(shapes, options)?,
        memory.retained_bytes,
        "filter setup and retained pyramid plans",
    )?);
    Ok(MemoryEstimate {
        host_bytes: peak,
        device_bytes: 0,
        coefficient_bytes,
        padded_shape: shapes.padded_shape.clone(),
        shape_ladder: shapes.shape_ladder.clone(),
    })
}

impl<T: Real> ShearletPlan<T> {
    /// Materialize only explicitly requested directions, plus the final approximation.
    pub fn selected_coefficients(
        &mut self,
        input: ArrayView3<'_, T>,
        indices: &[(usize, usize, usize, usize)],
    ) -> Result<(Array3<T>, Vec<DetailBlock<T>>)> {
        self.validate_input(input)?;
        self.preflight(false)?;
        for &(cone, level, l2, l1) in indices {
            let Some(&[n2, n1]) = self.options.directions.get(level) else {
                return Err(Error::InvalidInput(
                    "selected coefficient level out of range".into(),
                ));
            };
            if cone >= 3 || l2 >= n2 || l1 >= n1 {
                return Err(Error::InvalidInput(
                    "selected coefficient index out of range".into(),
                ));
            }
        }
        #[cfg(cuda_backend)]
        if let Some(cuda) = &mut self.cuda {
            return cuda.selected_coefficients(input, indices);
        }
        let plan = self
            .pyramid
            .as_ref()
            .ok_or_else(|| Error::Backend("CPU pyramid is unavailable".into()))?;
        let (bands, approximation) = plan
            .decompose(input.into_dyn(), Domain::Spatial)?
            .into_spatial()?;
        let mut selected = Vec::with_capacity(indices.len());
        let selected_bytes = indices
            .iter()
            .try_fold(0usize, |bytes, &(_, level, _, _)| {
                bytes
                    .checked_add(checked_bytes(
                        checked_product(&self.metadata.shape_ladder[level])?,
                        std::mem::size_of::<T>(),
                    )?)
                    .ok_or_else(|| Error::Overflow("selected coefficient storage".into()))
            })?;
        let execution = self.convolution_execution(selected_bytes)?;
        for (level, band) in bands.iter().enumerate() {
            if !indices.iter().any(|index| index.1 == level) {
                continue;
            }
            let filters = &self.filters.levels[level];
            let wanted: Vec<_> = indices.iter().filter(|index| index.1 == level).collect();
            let kernels = wanted
                .iter()
                .map(|&&(cone, _, l2, l1)| Ok(filters.kernel(cone, l2, l1)?.view().into_dyn()))
                .collect::<Result<Vec<_>>>()?;
            let mut workers = DirectionalBand::new(
                band.view(),
                filters.support,
                kernels.len(),
                &execution,
                self.execution.memory_limit_bytes.is_some(),
            )?;
            workers.run(
                &kernels,
                |_, _| Ok(()),
                |first, _, coefficients| {
                    for (&&(cone, _, l2, l1), &coefficient) in
                        wanted[first..].iter().zip(coefficients)
                    {
                        selected.push(DetailBlock {
                            cone,
                            level,
                            l2,
                            l1,
                            data: coefficient.clone().into_dimensionality::<Ix3>()?,
                        });
                    }
                    Ok(())
                },
            )?;
        }
        selected.sort_by_key(|d| {
            indices
                .iter()
                .position(|&i| i == (d.cone, d.level, d.l2, d.l1))
                .unwrap()
        });
        Ok((approximation.into_dimensionality::<Ix3>()?, selected))
    }
}

impl<T: Real> ShearletPlan<T> {
    /// Explicit host extraction of the pre-directional pyramid for numerical reference work.
    pub fn pyramid_coefficients(
        &mut self,
        input: ArrayView3<'_, T>,
    ) -> Result<(Vec<Array3<T>>, Array3<T>)> {
        self.validate_input(input)?;
        self.preflight(false)?;
        #[cfg(cuda_backend)]
        if let Some(cuda) = &mut self.cuda {
            return cuda.pyramid_coefficients(input);
        }
        let plan = self
            .pyramid
            .as_ref()
            .ok_or_else(|| Error::Backend("CPU pyramid is unavailable".into()))?;
        let (bands, approximation) = plan
            .decompose(input.into_dyn(), Domain::Spatial)?
            .into_spatial()?;
        let bands = bands
            .into_iter()
            .map(|band| band.into_dimensionality::<Ix3>().map_err(Into::into))
            .collect::<Result<Vec<_>>>()?;
        Ok((bands, approximation.into_dimensionality::<Ix3>()?))
    }
}

fn estimate_setup_host_bytes<T: Real>(
    shapes: &ShapePlan,
    options: &TransformOptions,
) -> Result<usize> {
    let staging = checked_bytes(
        mul(
            checked_product(&shapes.original_shape)?,
            2,
            "CUDA input/output staging",
        )?,
        std::mem::size_of::<T>(),
    )?;
    let canonical = options
        .filter_sizes
        .iter()
        .zip(&options.directions)
        .try_fold(0usize, |peak, (&n, &[a, b])| {
            let count = n
                .checked_pow(3)
                .ok_or_else(|| Error::Overflow("canonical filter support".into()))?;
            let arrays = add(
                mul(
                    mul(a, b, "canonical directions")?,
                    6,
                    "canonical masks and kernels",
                )?,
                12,
                "canonical construction arrays",
            )?;
            Ok::<_, Error>(peak.max(checked_bytes(
                mul(count, arrays, "canonical mask storage")?,
                8,
            )?))
        })?;
    add(
        add(
            staging,
            filter_bytes::<T>(options)?,
            "CUDA host filters and staging",
        )?,
        canonical,
        "CUDA canonical filter setup",
    )
}

#[cfg(test)]
mod memory_tests {
    use super::*;

    #[test]
    fn source_default_full_volume_streaming_fits_but_materialized_storage_does_not() {
        // Exercise source-default directions/support and the real convolution
        // planner, without generating filters or any 192^3 numerical arrays.
        let options = TransformOptions::default();
        let execution = ExecutionOptions {
            threads: Some(2),
            memory_limit_bytes: Some(1024 * 1024 * 1024),
            ..Default::default()
        };
        let pyramid = PyramidPlan::<f64>::new(
            &[192, 192, 192],
            options.levels,
            options.pyramid_mode,
            None,
            execution.clone(),
        )
        .unwrap();
        let memory = estimate_cpu_memory::<f64>(
            pyramid.shapes(),
            pyramid.memory_accounting(),
            &options,
            &execution,
            false,
        )
        .unwrap();
        check_memory(
            memory.host_bytes,
            execution.memory_limit_bytes,
            "full-volume streaming regression",
        )
        .unwrap();
        assert!(memory.coefficient_bytes > execution.memory_limit_bytes.unwrap());
        assert!(matches!(
            estimate_cpu_memory::<f64>(
                pyramid.shapes(),
                pyramid.memory_accounting(),
                &options,
                &execution,
                true
            ),
            Err(Error::Memory { .. })
        ));
        let mut insufficient = execution;
        insufficient.memory_limit_bytes = Some(192usize.pow(3) * std::mem::size_of::<f64>());
        assert!(matches!(
            estimate_cpu_memory::<f64>(
                pyramid.shapes(),
                pyramid.memory_accounting(),
                &options,
                &insufficient,
                false
            ),
            Err(Error::Memory { .. })
        ));
    }

    #[test]
    fn resident_coefficients_count_against_configured_but_not_free_physical_memory() {
        // 700 resident coefficient bytes are already absent from free physical
        // memory. Only the remaining 300 bytes must fit that incremental bound.
        check_resident_memory(1000, 700, Some(1000), Some(300), "inverse").unwrap();
        assert!(matches!(
            check_resident_memory(1000, 700, Some(999), Some(300), "inverse"),
            Err(Error::Memory {
                required: 1000,
                available: 999,
                ..
            })
        ));
        assert!(matches!(
            check_resident_memory(1000, 700, Some(1000), Some(299), "inverse"),
            Err(Error::Memory {
                required: 300,
                available: 299,
                ..
            })
        ));
        check_resident_memory(1000, 700, None, Some(300), "inverse").unwrap();
    }

    #[test]
    fn inverse_enforces_total_budget_including_supplied_coefficients() {
        let options = TransformOptions {
            levels: 1,
            directions: vec![[2, 2]],
            filter_sizes: vec![4],
            ..Default::default()
        };
        let execution = ExecutionOptions {
            threads: Some(2),
            ..Default::default()
        };
        let mut plan = ShearletPlan::<f64>::new([5, 7, 3], options, execution).unwrap();
        let input = Array3::from_elem((5, 7, 3), 1.0);
        let coefficients = plan.forward(input.view()).unwrap();
        let memory = plan.pyramid.as_ref().unwrap().memory_accounting();
        let coefficient_bytes =
            coefficient_storage_bytes::<f64>(&plan.metadata.shape_ladder, &plan.options.directions)
                .unwrap();
        let required =
            memory.peak_bytes + filter_bytes::<f64>(&plan.options).unwrap() + coefficient_bytes;
        plan.execution.memory_limit_bytes = Some(required - 1);
        assert!(
            matches!(plan.inverse(&coefficients),Err(Error::Memory{required:bytes,available,..}) if bytes==required&&available==required-1)
        );
        plan.execution.memory_limit_bytes = Some(required);
        let reconstructed = plan.inverse(&coefficients).unwrap();
        assert!(
            reconstructed
                .iter()
                .zip(&input)
                .all(|(&a, &b)| (a - b).abs() < 1e-12)
        );
    }
}
