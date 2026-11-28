//! Discrete pseudo-spherical ray geometry for the finite Negi–Labate 3-D transform.
//!
//! Coordinates are native, **zero-based** Cartesian indices. Radial arrays have
//! logical axes `[i, k, j]`, where `k` travels along a ray. Cone permutations share
//! their coordinate arrays; they do not resample or copy the rays. The arithmetic,
//! reflections, and half-away-from-zero conversion are source-observed semantics
//! whose redistribution clearance remains a release gate (see provenance records).

use std::sync::Arc;

use ndarray::{Array3, ArrayView3};

use crate::error::{Error, Result, checked_bytes, checked_product};
use num_traits::ToPrimitive;

#[derive(Clone, Debug)]
pub struct RayCoordinates {
    pub support: usize,
    pub x: Arc<Array3<usize>>,
    pub y: Arc<Array3<usize>>,
    pub z: Arc<Array3<usize>>,
}

/// Checked allocation used for the small canonical geometry and filter cubes.
pub(crate) fn filled_cube<T: Clone>(support: usize, value: T) -> Result<Array3<T>> {
    let count = checked_product(&[support; 3])?;
    let required = checked_bytes(count, std::mem::size_of::<T>())?;
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::Memory {
        required,
        available: 0,
        context: "allocating canonical filter/geometry cube".into(),
    })?;
    values.resize(count, value);
    Ok(Array3::from_shape_vec((support, support, support), values)?)
}

/// MATLAB integer assignment rounds half ties away from zero, not to even.
/// Unlike `uint16`, this conversion never clips an out-of-range coordinate.
pub fn round_coordinate(value: f64, support: usize) -> Result<usize> {
    let rounded = value.round();
    let integer = rounded
        .to_usize()
        .filter(|&integer| integer >= 1 && integer <= support);
    integer.map(|integer| integer - 1).ok_or_else(|| {
        Error::InvalidInput(format!(
            "ray coordinate {value} rounds outside one-based support 1..={support}"
        ))
    })
}

/// Construct the original first cone before the constructor's final cone swap.
///
/// The order of floating-point ray calculations is intentional: replacing these
/// expressions by algebraically equivalent linear interpolation can alter integer
/// coordinates near rounding boundaries. Reflected coordinates are rounded
/// independently, just as integer assignments in `GenerateXYZ` are.
pub fn generate_xyz(support: usize) -> Result<RayCoordinates> {
    if support < 2 {
        return Err(Error::InvalidConfig(
            "ray support must be at least two".into(),
        ));
    }
    checked_product(&[support; 3])?;
    let mut x = filled_cube(support, usize::MAX)?;
    let mut y = filled_cube(support, usize::MAX)?;
    let mut z = filled_cube(support, usize::MAX)?;
    let n = support as f64;
    let midpoint = support.div_ceil(2);
    for j in 0..midpoint {
        let j_one = (j + 1) as f64;
        let reflected_j = support - j - 1;
        for i in 0..midpoint {
            let i_one = (i + 1) as f64;
            let reflected_i = support - i - 1;
            let dx = n - 1.0;
            let dy = n - i_one + 1.0 - i_one;
            let diagonal_l2_squared = dx * dx + dy * dy;
            let dz = n - j_one + 1.0 - j_one;
            let diagonal_l3 = (diagonal_l2_squared + dz * dz).sqrt();
            let diagonal_l2 = diagonal_l2_squared.sqrt();
            let sin_alpha = dz / diagonal_l3;
            let cos_alpha = diagonal_l2 / diagonal_l3;
            let sin_beta = dy / diagonal_l2;
            let cos_beta = (n - 1.0) / diagonal_l2;
            let delta_l3 = diagonal_l3 / (n - 1.0);
            for k in 0..support {
                let length = delta_l3 * k as f64;
                let axial_z = length * sin_alpha;
                let near_z = round_coordinate(j_one + axial_z, support)?;
                let far_z = round_coordinate(n - j_one + 1.0 - axial_z, support)?;
                z[[i, k, j]] = near_z;
                z[[reflected_i, k, j]] = near_z;
                z[[i, k, reflected_j]] = far_z;
                z[[reflected_i, k, reflected_j]] = far_z;

                let planar = length * cos_alpha;
                let axial_y = planar * sin_beta;
                let near_y = round_coordinate(i_one + axial_y, support)?;
                let far_y = round_coordinate(n - i_one + 1.0 - axial_y, support)?;
                y[[i, k, j]] = near_y;
                y[[reflected_i, k, j]] = far_y;

                let axial_x = round_coordinate(1.0 + planar * cos_beta, support)?;
                x[[i, k, j]] = axial_x;
                x[[reflected_i, k, j]] = axial_x;
                x[[i, k, reflected_j]] = axial_x;
                x[[reflected_i, k, reflected_j]] = axial_x;
                y[[i, k, reflected_j]] = near_y;
                y[[reflected_i, k, reflected_j]] = far_y;
            }
        }
    }
    if x.iter()
        .chain(y.iter())
        .chain(z.iter())
        .any(|&v| v >= support)
    {
        return Err(Error::InvalidInput(
            "ray geometry contains an unfilled coordinate".into(),
        ));
    }
    Ok(RayCoordinates {
        support,
        x: Arc::new(x),
        y: Arc::new(y),
        z: Arc::new(z),
    })
}

/// Returned filter cone order: dominant Cartesian axes **2, 1, 3** (one-based).
/// Cone 3 has angular order `(axis2, axis1)`, not `(axis1, axis2)`.
/// The source `GeneratePyramidSection` order is obtained with indices `[1,0,2]`.
pub fn generate_pyramid_sections(support: usize) -> Result<[RayCoordinates; 3]> {
    let first = generate_xyz(support)?;
    let second = RayCoordinates {
        support,
        x: Arc::clone(&first.y),
        y: Arc::clone(&first.x),
        z: Arc::clone(&first.z),
    };
    let third = RayCoordinates {
        support,
        x: Arc::clone(&first.z),
        y: Arc::clone(&first.y),
        z: Arc::clone(&first.x),
    };
    Ok([second, first, third])
}

fn validate_coordinates(coordinates: &RayCoordinates) -> Result<()> {
    let shape = [coordinates.support; 3];
    if coordinates.support < 2
        || coordinates.x.shape() != shape
        || coordinates.y.shape() != shape
        || coordinates.z.shape() != shape
    {
        return Err(Error::InvalidInput(
            "coordinate arrays must share their cubic support".into(),
        ));
    }
    Ok(())
}

/// Deterministic last-sample rasterization in `j → i → k` order.
/// Ranges are inclusive, zero-based bounds on the radial `[i,k,j]` axes.
pub fn polar_to_cartesian(
    coordinates: &RayCoordinates,
    ranges: [[usize; 2]; 3],
    radial: ArrayView3<'_, f64>,
) -> Result<Array3<f64>> {
    let expected = ranges.map(|[start, end]| end.checked_sub(start).and_then(|v| v.checked_add(1)));
    if expected.iter().any(Option::is_none) {
        return Err(Error::InvalidInput(
            "radial ranges must be increasing inclusive intervals".into(),
        ));
    }
    let expected = expected.map(Option::unwrap);
    if radial.shape() != expected {
        return Err(Error::InvalidInput(format!(
            "radial values must have shape {expected:?}"
        )));
    }
    rasterize_with(coordinates, ranges, |i, k, j| {
        radial[[i - ranges[0][0], k - ranges[1][0], j - ranges[2][0]]]
    })
}

pub(crate) fn rasterize_with(
    coordinates: &RayCoordinates,
    ranges: [[usize; 2]; 3],
    mut value: impl FnMut(usize, usize, usize) -> f64,
) -> Result<Array3<f64>> {
    validate_coordinates(coordinates)?;
    let n = coordinates.support;
    if ranges.iter().any(|&[start, end]| start > end || end >= n) {
        return Err(Error::InvalidInput(
            "radial range lies outside the coordinate support".into(),
        ));
    }
    let mut result = filled_cube(n, 0.0)?;
    for j in ranges[2][0]..=ranges[2][1] {
        for i in ranges[0][0]..=ranges[0][1] {
            for k in ranges[1][0]..=ranges[1][1] {
                let target = [
                    coordinates.x[[i, k, j]],
                    coordinates.y[[i, k, j]],
                    coordinates.z[[i, k, j]],
                ];
                let destination = result.get_mut(target).ok_or_else(|| {
                    Error::InvalidInput("Cartesian ray coordinate lies outside its support".into())
                })?;
                *destination = value(i, k, j);
            }
        }
    }
    Ok(result)
}

/// Count all radial samples reaching each Cartesian voxel. This is diagnostic
/// only: the active filter construction does **not** divide by these counts.
pub fn multiplicity(coordinates: &RayCoordinates) -> Result<Array3<usize>> {
    validate_coordinates(coordinates)?;
    let n = coordinates.support;
    let mut result = filled_cube(n, 0usize)?;
    for j in 0..n {
        for i in 0..n {
            for k in 0..n {
                let target = [
                    coordinates.x[[i, k, j]],
                    coordinates.y[[i, k, j]],
                    coordinates.z[[i, k, j]],
                ];
                let count = result.get_mut(target).ok_or_else(|| {
                    Error::InvalidInput("Cartesian ray coordinate lies outside its support".into())
                })?;
                *count += 1;
            }
        }
    }
    Ok(result)
}
