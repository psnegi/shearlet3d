use std::sync::Arc;

use ndarray::Array3;
use shearlet3d_core::fft::FftEngine;
use shearlet3d_core::filters::{
    KernelShiftConvention, LevelFilters, normalized_masks, source_spatial_kernel, validate_family,
};
use shearlet3d_core::geometry::{
    RayCoordinates, generate_pyramid_sections, generate_xyz, multiplicity, polar_to_cartesian,
    round_coordinate,
};
use shearlet3d_core::options::FilterKind;

#[test]
fn integer_coordinate_conversion_is_checked_half_away_rounding() {
    assert_eq!(round_coordinate(1.5, 4).unwrap(), 1);
    assert_eq!(round_coordinate(2.5, 4).unwrap(), 2);
    assert_eq!(round_coordinate(3.499999999, 4).unwrap(), 2);
    assert!(round_coordinate(-0.5, 4).is_err());
    assert!(round_coordinate(0.0, 4).is_err());
    assert!(round_coordinate(4.5, 4).is_err());
    assert!(round_coordinate(f64::NAN, 4).is_err());
}

#[test]
fn small_even_rays_match_the_cartesian_coordinate_fixture() {
    // Hand-computed four-sample rays: each angular endpoint moves to its
    // reflection while the dominant coordinate visits all four integer planes.
    let coordinates = generate_xyz(4).unwrap();
    let angular = [[0, 1, 2, 3], [1, 1, 2, 2], [2, 2, 1, 1], [3, 2, 1, 0]];
    for i in 0..4 {
        for k in 0..4 {
            for j in 0..4 {
                assert_eq!(coordinates.x[[i, k, j]], k);
                assert_eq!(coordinates.y[[i, k, j]], angular[i][k]);
                assert_eq!(coordinates.z[[i, k, j]], angular[j][k]);
            }
        }
    }
}

#[test]
fn returned_cones_preserve_the_noninterchangeable_third_cone_angles() {
    let cones = generate_pyramid_sections(4).unwrap();
    for i in 0..4 {
        for k in 0..4 {
            for j in 0..4 {
                assert_eq!(cones[0].y[[i, k, j]], k);
                assert_eq!(cones[1].x[[i, k, j]], k);
                assert_eq!(cones[2].z[[i, k, j]], k);
                assert_eq!(cones[2].y[[i, k, j]], cones[1].y[[i, k, j]]);
                assert_eq!(cones[2].x[[i, k, j]], cones[1].z[[i, k, j]]);
            }
        }
    }
    for cone in &cones {
        assert_eq!(
            multiplicity(cone).unwrap().iter().sum::<usize>(),
            4usize.pow(3)
        );
    }
}

#[test]
fn rasterization_uses_last_eligible_sample_not_a_sum_or_first_writer() {
    let all_origin = Arc::new(Array3::zeros((2, 2, 2)));
    let coordinates = RayCoordinates {
        support: 2,
        x: Arc::clone(&all_origin),
        y: Arc::clone(&all_origin),
        z: all_origin,
    };
    let radial = Array3::from_shape_fn((2, 2, 2), |(i, k, j)| (100 * j + 10 * i + k) as f64);
    let result = polar_to_cartesian(&coordinates, [[0, 1]; 3], radial.view()).unwrap();
    assert_eq!(result[[0, 0, 0]], 111.0);
    assert_eq!(result.sum(), 111.0);
    assert_eq!(multiplicity(&coordinates).unwrap()[[0, 0, 0]], 8);
    let restricted = Array3::from_shape_fn((2, 2, 1), |(i, k, _)| (10 * i + k) as f64);
    let result =
        polar_to_cartesian(&coordinates, [[0, 1], [0, 1], [0, 0]], restricted.view()).unwrap();
    assert_eq!(result[[0, 0, 0]], 11.0);
}

#[test]
fn raster_collision_winners_distinguish_j_then_i_then_k_traversal() {
    let radial = Array3::from_shape_fn((2, 2, 2), |(i, k, j)| (100 * j + 10 * i + k) as f64);
    for (first, second, expected) in [
        ([1, 1, 0], [0, 0, 1], 100.0), // j must dominate both i and k
        ([0, 1, 0], [1, 0, 0], 10.0),  // i must dominate k within one j
        ([0, 0, 0], [0, 1, 0], 1.0),   // k increases within one (j,i)
    ] {
        let mut positions = Array3::ones((2, 2, 2));
        positions[first] = 0;
        positions[second] = 0;
        let positions = Arc::new(positions);
        let coordinates = RayCoordinates {
            support: 2,
            x: Arc::clone(&positions),
            y: Arc::clone(&positions),
            z: positions,
        };
        let result = polar_to_cartesian(&coordinates, [[0, 1]; 3], radial.view()).unwrap();
        assert_eq!(result[[0, 0, 0]], expected);
    }
}

#[test]
fn exact_families_reject_incompatible_angular_endpoints() {
    assert!(validate_family(12, [3, 4], FilterKind::Weighted).is_ok());
    assert!(validate_family(12, [1, 4], FilterKind::Weighted).is_err());
    assert!(validate_family(12, [5, 4], FilterKind::Weighted).is_err());
    assert!(validate_family(25, [8, 6], FilterKind::Inclusive).is_ok());
    assert!(validate_family(24, [8, 6], FilterKind::Inclusive).is_err());
    assert!(validate_family(25, [1, 6], FilterKind::Inclusive).is_err());
    assert!(validate_family(8, [1, 4], FilterKind::Characteristic).is_ok());
    assert!(validate_family(12, [3, 4], FilterKind::Characteristic).is_err());
    assert!(validate_family(8, [3, 4], FilterKind::Characteristic).is_err());
}

#[test]
fn weighted_rectangular_masks_preserve_plane_and_corner_assignments() {
    let bank = normalized_masks(12, [3, 4], FilterKind::Weighted).unwrap();
    let first = bank
        .masks
        .iter()
        .find(|mask| (mask.cone, mask.l2, mask.l1) == (1, 0, 0))
        .unwrap();
    let raw = |point| first.data[point] * bank.coverage[point];
    // At dominant plane k=0 each angular sample has a unique Cartesian voxel.
    assert!((raw([0, 1, 1]) - 1.0).abs() < 1e-14);
    assert!((raw([0, 0, 1]) - 0.5).abs() < 1e-14);
    assert!((raw([0, 3, 4]) - 0.5).abs() < 1e-14); // not 1/4
    assert!((raw([0, 0, 0]) - 1.0 / 3.0).abs() < 1e-14);
    let neighbor = bank
        .masks
        .iter()
        .find(|mask| (mask.cone, mask.l2, mask.l1) == (1, 0, 1))
        .unwrap();
    assert!((neighbor.data[[0, 3, 1]] * bank.coverage[[0, 3, 1]] - 0.5).abs() < 1e-14);
    let last = bank
        .masks
        .iter()
        .find(|mask| (mask.cone, mask.l2, mask.l1) == (1, 2, 3))
        .unwrap();
    assert!((last.data[[0, 11, 11]] * bank.coverage[[0, 11, 11]] - 1.0 / 3.0).abs() < 1e-14);
}

#[test]
fn inclusive_last_bins_include_the_final_angular_plane() {
    let bank = normalized_masks(7, [2, 3], FilterKind::Inclusive).unwrap();
    let last = bank
        .masks
        .iter()
        .find(|mask| (mask.cone, mask.l2, mask.l1) == (1, 1, 2))
        .unwrap();
    assert!((last.data[[0, 6, 6]] * bank.coverage[[0, 6, 6]] - 1.0 / 3.0).abs() < 1e-14);
    let first = bank
        .masks
        .iter()
        .find(|mask| (mask.cone, mask.l2, mask.l1) == (1, 0, 0))
        .unwrap();
    let next = bank
        .masks
        .iter()
        .find(|mask| (mask.cone, mask.l2, mask.l1) == (1, 0, 1))
        .unwrap();
    assert!(first.data[[0, 2, 1]] > 0.0 && next.data[[0, 2, 1]] > 0.0);
}

#[test]
fn characteristic_bins_are_disjoint_before_cartesian_cone_overlap() {
    let bank = normalized_masks(8, [2, 4], FilterKind::Characteristic).unwrap();
    let first = bank
        .masks
        .iter()
        .find(|mask| (mask.cone, mask.l2, mask.l1) == (1, 0, 0))
        .unwrap();
    let next = bank
        .masks
        .iter()
        .find(|mask| (mask.cone, mask.l2, mask.l1) == (1, 0, 1))
        .unwrap();
    assert!((first.data[[0, 1, 1]] * bank.coverage[[0, 1, 1]] - 1.0).abs() < 1e-14);
    assert_eq!(next.data[[0, 1, 1]], 0.0);
    assert_eq!(first.data[[0, 2, 1]], 0.0);
    assert!((next.data[[0, 2, 1]] * bank.coverage[[0, 2, 1]] - 1.0).abs() < 1e-14);
}

#[test]
fn all_families_cover_cartesian_space_and_partition_at_the_source_center() {
    for (support, directions, kind) in [
        (12, [3, 4], FilterKind::Weighted),
        (7, [2, 3], FilterKind::Inclusive),
        (8, [2, 4], FilterKind::Characteristic),
        (8, [1, 1], FilterKind::Characteristic),
    ] {
        let masks = normalized_masks(support, directions, kind).unwrap();
        assert!(
            masks
                .coverage
                .iter()
                .all(|value| value.is_finite() && *value > 0.0)
        );
        let mut frequency_sum = Array3::<f64>::zeros((support, support, support));
        for mask in &masks.masks {
            frequency_sum += &mask.data;
        }
        assert!(
            frequency_sum
                .iter()
                .all(|value| (value - 1.0).abs() < 2e-14)
        );

        let level = LevelFilters::<f64>::new(support, directions, kind).unwrap();
        assert_eq!(
            level.shift_convention(),
            KernelShiftConvention::SourceDoubleFftShift
        );
        assert_eq!(level.partition_center(), [support / 2; 3]);
        let mut spatial_sum = Array3::<f64>::zeros((support, support, support));
        for (index, kernel) in level.kernels.iter().enumerate() {
            assert_eq!(kernel.l2, index % directions[0]);
            assert_eq!(kernel.l1, (index / directions[0]) % directions[1]);
            assert_eq!(kernel.cone, index / (directions[0] * directions[1]));
            assert!(kernel.data.iter().all(|value| value.is_finite()));
            assert!(kernel.data.iter().any(|&value| value != 0.0));
            spatial_sum += &kernel.data;
        }
        for ((i, j, k), &value) in spatial_sum.indexed_iter() {
            let expected = if [i, j, k] == level.partition_center() {
                1.0
            } else {
                0.0
            };
            assert!(
                (value - expected).abs() < 2e-13,
                "{kind:?} n={support} at [{i},{j},{k}]: {value}"
            );
        }
        assert!(level.kernel(3, 0, 0).is_err());
        assert!(level.kernel(0, directions[0], 0).is_err());
    }
}

#[test]
fn odd_source_shift_has_a_phase_but_does_not_move_the_partition_impulse() {
    let n = 5;
    let mut fft = FftEngine::<f64>::new(Some(1)).unwrap();
    let mut centered_frequency_impulse = Array3::zeros((n, n, n));
    centered_frequency_impulse[[n / 2; 3]] = 1.0;
    let kernel = source_spatial_kernel(centered_frequency_impulse.view(), &mut fft).unwrap();
    for ((i, j, k), &value) in kernel.indexed_iter() {
        let shifted_sum =
            (i + n.div_ceil(2)) % n + (j + n.div_ceil(2)) % n + (k + n.div_ceil(2)) % n;
        let expected =
            (std::f64::consts::TAU * shifted_sum as f64 / n as f64).cos() / (n * n * n) as f64;
        assert!((value - expected).abs() < 1e-14);
    }
    // A conventional inner ifftshift would make the preceding kernel constant;
    // the source convention does not. Its full partition still has no shift.
    assert!((kernel[[0, 0, 0]] - kernel[[n / 2; 3]]).abs() > 1e-4);
    let all_frequencies = Array3::ones((n, n, n));
    let partition = source_spatial_kernel(all_frequencies.view(), &mut fft).unwrap();
    for ((i, j, k), &value) in partition.indexed_iter() {
        let expected = if [i, j, k] == [n / 2; 3] { 1.0 } else { 0.0 };
        assert!((value - expected).abs() < 1e-14);
    }
}

#[test]
fn f32_kernels_are_the_single_cast_of_the_canonical_f64_construction() {
    let double = LevelFilters::<f64>::new(8, [2, 4], FilterKind::Weighted).unwrap();
    let single = LevelFilters::<f32>::new(8, [2, 4], FilterKind::Weighted).unwrap();
    for (left, right) in double.kernels.iter().zip(&single.kernels) {
        for (&a, &b) in left.data.iter().zip(right.data.iter()) {
            assert_eq!(a as f32, b);
        }
    }
}
