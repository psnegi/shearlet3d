//! Canonical finite Cartesian directional filters of Negi and Labate.
//!
//! `Weighted` names the actually observed flat angular masks; it is not the
//! unused smooth Meyer window. Inclusive and characteristic bins are distinct
//! families. Geometry, coverage, full complex inverse FFT, and real projection
//! are always evaluated in f64 before any requested f32 conversion.
//!
//! Source-observed rasterization and constructor semantics remain subject to the
//! source-derived release gate recorded in the project's provenance inventory.

use std::collections::VecDeque;
use std::sync::{Arc, LazyLock, Mutex};

use ndarray::{Array3, ArrayView3, Ix3};
use num_complex::Complex;

use crate::error::{Error, Result, checked_bytes, checked_product};
use crate::fft::FftEngine;
use crate::geometry::{RayCoordinates, filled_cube, generate_pyramid_sections, rasterize_with};
use crate::options::{FilterKind, TransformOptions};
use crate::scalar::{Real, cast};

#[derive(Clone, Debug)]
pub struct DirectionalKernel<T: Real> {
    pub cone: usize,
    pub l2: usize,
    pub l1: usize,
    pub data: Array3<T>,
}

#[derive(Clone, Debug)]
pub struct LevelFilters<T: Real> {
    pub support: usize,
    /// Angular counts `[l2_count, l1_count]` (not Cartesian axis order).
    pub directions: [usize; 2],
    /// Cone first, then l1 outer and l2 inner: the inverse's addition order.
    pub kernels: Vec<DirectionalKernel<T>>,
}

#[derive(Clone, Debug)]
pub struct FilterBank<T: Real> {
    pub levels: Vec<LevelFilters<T>>,
}

/// The historical constructor shifts both before and after the full IFFT.
/// For odd support the inner `fftshift` is *not* `ifftshift`: changing it alters
/// individual filters. Nevertheless, a constant summed frequency partition
/// still becomes an impulse at `[support/2; 3]`, so no inverse correction is due.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KernelShiftConvention {
    SourceDoubleFftShift,
}

/// Diagnostic frequency masks, after coverage normalization and before shifts.
#[derive(Clone, Debug)]
pub struct MaskBank {
    pub support: usize,
    pub directions: [usize; 2],
    pub coverage: Array3<f64>,
    pub masks: Vec<DirectionalKernel<f64>>,
}

impl<T: Real> FilterBank<T> {
    pub fn new(options: &TransformOptions) -> Result<Self> {
        options.validate()?;
        let mut levels = Vec::with_capacity(options.levels);
        for level in 0..options.levels {
            levels.push(LevelFilters::new(
                options.filter_sizes[level],
                options.directions[level],
                options.filter_kind,
            )?);
        }
        Ok(Self { levels })
    }
}

impl<T: Real> LevelFilters<T> {
    pub fn new(support: usize, directions: [usize; 2], kind: FilterKind) -> Result<Self> {
        let canonical = canonical_level(support, directions, kind)?;
        let kernels = canonical
            .kernels
            .iter()
            .map(|kernel| DirectionalKernel {
                cone: kernel.cone,
                l2: kernel.l2,
                l1: kernel.l1,
                data: kernel.data.mapv(cast::<T>),
            })
            .collect();
        Ok(Self {
            support,
            directions,
            kernels,
        })
    }

    pub fn kernel(&self, cone: usize, l2: usize, l1: usize) -> Result<&Array3<T>> {
        if cone >= 3 || l2 >= self.directions[0] || l1 >= self.directions[1] {
            return Err(Error::InvalidInput(format!(
                "filter index ({cone},{l2},{l1}) outside cone/angular dimensions (3,{},{})",
                self.directions[0], self.directions[1]
            )));
        }
        let index = (cone * self.directions[1] + l1) * self.directions[0] + l2;
        self.kernels
            .get(index)
            .map(|kernel| &kernel.data)
            .ok_or_else(|| {
                Error::InvalidInput("filter bank has inconsistent kernel storage".into())
            })
    }

    pub fn shift_convention(&self) -> KernelShiftConvention {
        KernelShiftConvention::SourceDoubleFftShift
    }

    pub fn partition_center(&self) -> [usize; 3] {
        [self.support / 2; 3]
    }
}

/// Validate each exact constructor's domain, including rectangular angular grids.
pub fn validate_family(support: usize, directions: [usize; 2], kind: FilterKind) -> Result<()> {
    if support < 2 || directions.contains(&0) {
        return Err(Error::InvalidConfig(
            "filter support must be >=2 and direction counts positive".into(),
        ));
    }
    checked_product(&[support; 3])?;
    checked_product(&[3, directions[0], directions[1]])?;
    match kind {
        FilterKind::Weighted => {
            if directions
                .iter()
                .any(|&count| count < 2 || support % count != 0)
            {
                return Err(Error::InvalidConfig(
                    "weighted direction counts must each be >=2 and divide the support".into(),
                ));
            }
        }
        FilterKind::Inclusive => {
            if directions
                .iter()
                .any(|&count| count < 2 || (support - 1) % count != 0)
            {
                return Err(Error::InvalidConfig(
                    "inclusive direction counts must each be >=2 and divide support-1".into(),
                ));
            }
        }
        FilterKind::Characteristic => {
            if support != 8 || directions.iter().any(|&count| 8 % count != 0) {
                return Err(Error::InvalidConfig(
                    "characteristic filters require support 8 and direction counts dividing 8"
                        .into(),
                ));
            }
        }
    }
    Ok(())
}

/// `(l2,l1)` order in which the weighted/inclusive source adds each cone to
/// coverage: first corner, interior, side/corner groups, final corner.
fn weighted_coverage_order([d2, d1]: [usize; 2]) -> Vec<[usize; 2]> {
    let mut order = Vec::with_capacity(d2 * d1);
    order.push([0, 0]);
    for l2 in 1..d2 - 1 {
        for l1 in 1..d1 - 1 {
            order.push([l2, l1]);
        }
    }
    order.push([0, d1 - 1]);
    for l2 in 1..d2 - 1 {
        order.push([l2, d1 - 1]);
    }
    for l2 in 1..d2 - 1 {
        order.push([l2, 0]);
    }
    order.push([d2 - 1, 0]);
    for l1 in 1..d1 - 1 {
        order.push([d2 - 1, l1]);
    }
    for l1 in 1..d1 - 1 {
        order.push([0, l1]);
    }
    order.push([d2 - 1, d1 - 1]);
    order
}

fn angular_range(support: usize, count: usize, bin: usize, kind: FilterKind) -> [usize; 2] {
    let shift = match kind {
        FilterKind::Inclusive => (support - 1) / count,
        _ => support / count,
    };
    let start = bin * shift;
    let end = match kind {
        FilterKind::Inclusive => (bin + 1) * shift,
        FilterKind::Weighted if bin + 1 < count => (bin + 1) * shift,
        _ => (bin + 1) * shift - 1,
    };
    [start, end]
}

fn directional_mask(
    coordinates: &RayCoordinates,
    directions: [usize; 2],
    l2: usize,
    l1: usize,
    kind: FilterKind,
) -> Result<Array3<f64>> {
    let n = coordinates.support;
    let i_range = angular_range(n, directions[1], l1, kind);
    let j_range = angular_range(n, directions[0], l2, kind);
    rasterize_with(coordinates, [i_range, [0, n - 1], j_range], |i, _, j| {
        if kind == FilterKind::Characteristic {
            return 1.0;
        }
        let i_outer = (l1 == 0 && i == i_range[0]) || (l1 + 1 == directions[1] && i == i_range[1]);
        let j_outer = (l2 == 0 && j == j_range[0]) || (l2 + 1 == directions[0] && j == j_range[1]);
        if i_outer && j_outer {
            return 1.0 / 3.0;
        }
        // Assigning the second boundary plane overwrites the first; their
        // intersection is 1/2, never a separable product of 1/4.
        if i == i_range[0] || i == i_range[1] || j == j_range[0] || j == j_range[1] {
            0.5
        } else {
            1.0
        }
    })
}

/// Build exact normalized Cartesian frequency masks and source-ordered coverage.
/// Returned masks use final cone order (source cones 2,1,3), then l1/l2 order.
/// Multiplicity is deliberately absent from the normalization.
pub fn normalized_masks(
    support: usize,
    directions: [usize; 2],
    kind: FilterKind,
) -> Result<MaskBank> {
    validate_family(support, directions, kind)?;
    let coordinates = generate_pyramid_sections(support)?;
    let count = checked_product(&[3, directions[0], directions[1]])?;
    let mut source_masks: Vec<Option<Array3<f64>>> = (0..count).map(|_| None).collect();
    let mut coverage = filled_cube(support, 0.0)?;
    let index =
        |cone: usize, l2: usize, l1: usize| (cone * directions[1] + l1) * directions[0] + l2;
    let mut add_mask = |source_cone: usize, l2: usize, l1: usize| -> Result<()> {
        // `coordinates` is already in final returned order, while coverage
        // accumulation must still follow the unswapped source cone order.
        let returned_cone = [1, 0, 2][source_cone];
        let mask = directional_mask(&coordinates[returned_cone], directions, l2, l1, kind)?;
        for (total, &value) in coverage.iter_mut().zip(mask.iter()) {
            *total += value;
        }
        source_masks[index(source_cone, l2, l1)] = Some(mask);
        Ok(())
    };
    match kind {
        FilterKind::Characteristic => {
            for l2 in 0..directions[0] {
                for l1 in 0..directions[1] {
                    for cone in 0..3 {
                        add_mask(cone, l2, l1)?;
                    }
                }
            }
        }
        _ => {
            let order = weighted_coverage_order(directions);
            for cone in 0..3 {
                for &[l2, l1] in &order {
                    add_mask(cone, l2, l1)?;
                }
            }
        }
    }
    if coverage
        .iter()
        .any(|&value| !value.is_finite() || value <= 0.0)
    {
        return Err(Error::InvalidConfig(
            "directional masks leave zero or nonfinite Cartesian coverage".into(),
        ));
    }
    let mut masks = Vec::with_capacity(count);
    for (cone, source_cone) in [1, 0, 2].into_iter().enumerate() {
        for l1 in 0..directions[1] {
            for l2 in 0..directions[0] {
                let mut data =
                    source_masks[index(source_cone, l2, l1)]
                        .take()
                        .ok_or_else(|| {
                            Error::InvalidConfig(
                                "source angular ordering left an unfilled mask".into(),
                            )
                        })?;
                for (value, &total) in data.iter_mut().zip(coverage.iter()) {
                    *value /= total;
                }
                masks.push(DirectionalKernel { cone, l2, l1, data });
            }
        }
    }
    Ok(MaskBank {
        support,
        directions,
        coverage,
        masks,
    })
}

/// `real(fftshift(ifftn(fftshift(mask))))`, including the odd-support source phase.
/// A full complex inverse is required: individual masks need not be Hermitian.
pub fn source_spatial_kernel(
    mask: ArrayView3<'_, f64>,
    fft: &mut FftEngine<f64>,
) -> Result<Array3<f64>> {
    let shape = mask.shape();
    if shape[0] < 2 || shape[1] != shape[0] || shape[2] != shape[0] {
        return Err(Error::InvalidInput(
            "directional frequency mask must have cubic support >=2".into(),
        ));
    }
    let n = shape[0];
    let shift = n.div_ceil(2);
    let mut spectrum = filled_cube(n, Complex::new(0.0, 0.0))?;
    for ((i, j, k), value) in spectrum.indexed_iter_mut() {
        *value = Complex::new(
            mask[[(i + shift) % n, (j + shift) % n, (k + shift) % n]],
            0.0,
        );
    }
    let mut spectrum = spectrum.into_dyn();
    fft.transform_complex(&mut spectrum, true)?;
    let spectrum = spectrum.into_dimensionality::<Ix3>()?;
    let mut spatial = filled_cube(n, 0.0)?;
    for ((i, j, k), value) in spatial.indexed_iter_mut() {
        *value = spectrum[[(i + shift) % n, (j + shift) % n, (k + shift) % n]].re;
    }
    Ok(spatial)
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct FilterKey {
    support: usize,
    directions: [usize; 2],
    family: u8,
}

const CANONICAL_CACHE_BYTES: usize = 64 * 1024 * 1024;
static CANONICAL_CACHE: LazyLock<Mutex<VecDeque<(FilterKey, Arc<LevelFilters<f64>>)>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));

fn level_bytes(level: &LevelFilters<f64>) -> usize {
    level
        .kernels
        .iter()
        .map(|kernel| kernel.data.len() * std::mem::size_of::<f64>())
        .sum()
}

/// Shared f64 constructor, also suitable for uploading canonical CPU-generated
/// kernels to CUDA. The small spatial-filter LRU is bounded to 64 MiB; a larger
/// requested level remains usable without retaining it in the cache.
pub fn canonical_level(
    support: usize,
    directions: [usize; 2],
    kind: FilterKind,
) -> Result<Arc<LevelFilters<f64>>> {
    validate_family(support, directions, kind)?;
    let key = FilterKey {
        support,
        directions,
        family: match kind {
            FilterKind::Weighted => 0,
            FilterKind::Inclusive => 1,
            FilterKind::Characteristic => 2,
        },
    };
    let mut cache = CANONICAL_CACHE
        .lock()
        .map_err(|_| Error::Cache("canonical filter cache lock poisoned".into()))?;
    if let Some(position) = cache.iter().position(|(stored, _)| *stored == key) {
        let entry = cache
            .remove(position)
            .ok_or_else(|| Error::Cache("canonical filter cache entry disappeared".into()))?;
        let result = Arc::clone(&entry.1);
        cache.push_back(entry);
        return Ok(result);
    }
    // Preflight the complete persistent level size with checked arithmetic.
    let samples = checked_product(&[support, support, support, 3, directions[0], directions[1]])?;
    let bytes = checked_bytes(samples, std::mem::size_of::<f64>())?;
    let MaskBank { masks, .. } = normalized_masks(support, directions, kind)?;
    let mut fft = FftEngine::<f64>::new(None)?;
    let mut kernels = Vec::with_capacity(masks.len());
    for mask in masks {
        let data = source_spatial_kernel(mask.data.view(), &mut fft)?;
        kernels.push(DirectionalKernel {
            cone: mask.cone,
            l2: mask.l2,
            l1: mask.l1,
            data,
        });
    }
    let result = Arc::new(LevelFilters {
        support,
        directions,
        kernels,
    });
    if bytes <= CANONICAL_CACHE_BYTES {
        let mut retained: usize = cache.iter().map(|(_, level)| level_bytes(level)).sum();
        while retained > CANONICAL_CACHE_BYTES - bytes {
            if let Some((_, level)) = cache.pop_front() {
                retained -= level_bytes(&level);
            } else {
                break;
            }
        }
        cache.push_back((key, Arc::clone(&result)));
    }
    Ok(result)
}
