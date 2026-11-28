use ndarray::{ArrayD, Dimension, IxDyn};
use num_complex::Complex;
use shearlet3d_core::error::Error;
use shearlet3d_core::fft::{FftEngine, expand_hermitian};
use shearlet3d_core::options::ExecutionOptions;
use shearlet3d_core::pyramid::{Domain, PyramidMetadata, PyramidPlan, raised_cosine};
use shearlet3d_core::shape::{ShapePlan, pad_terminal};

fn execution() -> ExecutionOptions {
    ExecutionOptions {
        threads: Some(2),
        ..Default::default()
    }
}
fn signal(shape: &[usize]) -> ArrayD<f64> {
    ArrayD::from_shape_fn(IxDyn(shape), |index| {
        index
            .slice()
            .iter()
            .enumerate()
            .map(|(axis, &k)| ((k * (axis + 3) + axis) as f64 * 0.37).sin())
            .sum::<f64>()
            + 0.13
    })
}
fn close(actual: &ArrayD<f64>, expected: &ArrayD<f64>, tolerance: f64) {
    assert_eq!(actual.shape(), expected.shape());
    let error = actual
        .iter()
        .zip(expected)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(error < tolerance, "maximum absolute error {error}");
}

#[test]
fn lattice_padding_and_all_mode_shape_ladders() {
    let plan = ShapePlan::new(&[23, 37, 5], 3, 1.5).unwrap();
    assert_eq!(plan.padding, [1, 11, 19]);
    assert_eq!(
        plan.shape_ladder,
        [
            vec![24, 48, 24],
            vec![16, 32, 16],
            vec![8, 16, 8],
            vec![4, 8, 4]
        ]
    );
    assert_eq!(
        ShapePlan::new(&[48, 72, 24], 3, 1.5).unwrap().padding,
        [0, 0, 0]
    );
    assert_eq!(
        ShapePlan::new(&[17, 9], 3, 1.0).unwrap().shape_ladder,
        [vec![24, 16], vec![24, 16], vec![12, 8], vec![6, 4]]
    );
    assert_eq!(
        ShapePlan::new(&[9, 5], 2, 2.0).unwrap().shape_ladder,
        [vec![16, 8], vec![8, 4], vec![4, 2]]
    );
    assert_eq!(
        ShapePlan::new(&[1, 1, 1], 2, 1.5).unwrap().padding,
        [11, 11, 11]
    );
}

#[test]
fn padding_repeats_each_axis_terminal_sample_and_crops_once() {
    let input = ArrayD::from_shape_fn(IxDyn(&[2, 1, 3]), |i| (100 * i[0] + i[2]) as f64);
    let padded = pad_terminal(input.view(), &[4, 2, 4]).unwrap();
    assert_eq!(padded[[3, 1, 3]], input[[1, 0, 2]]);
    assert_eq!(padded[[0, 1, 3]], input[[0, 0, 2]]);
    let plan = ShapePlan::new(input.shape(), 1, 1.0).unwrap();
    let actual = plan.pad_terminal(input.view()).unwrap();
    assert_eq!(plan.crop(actual.view()).unwrap(), input);
}

#[test]
fn packed_fft_full_expansion_matches_multidimensional_dft() {
    let input = signal(&[3, 4, 5]);
    let mut fft = FftEngine::<f64>::new(Some(2)).unwrap();
    let packed = fft.forward_real(input.view()).unwrap();
    assert_eq!(packed.shape(), [3, 4, 3]);
    let full = expand_hermitian(packed.view(), input.shape()).unwrap();
    for (frequency, &actual) in full.indexed_iter() {
        let mut expected = Complex::new(0.0, 0.0);
        for (position, &value) in input.indexed_iter() {
            let phase: f64 = (0..input.ndim())
                .map(|a| frequency[a] as f64 * position[a] as f64 / input.shape()[a] as f64)
                .sum();
            expected += Complex::from_polar(value, -2.0 * std::f64::consts::PI * phase);
        }
        assert!(
            (actual - expected).norm() < 2e-12,
            "frequency {frequency:?}: {actual:?} != {expected:?}"
        );
    }
    close(
        &fft.inverse_real(packed.view(), input.shape()).unwrap(),
        &input,
        2e-14,
    );
    // Reusing the same plans and worker scratch must not change arithmetic ordering.
    assert_eq!(fft.forward_real(input.view()).unwrap(), packed);
}

#[test]
fn fft_preserves_odd_even_singleton_shapes_and_arbitrary_rank() {
    let mut fft = FftEngine::<f64>::new(Some(2)).unwrap();
    for shape in [
        vec![1],
        vec![7],
        vec![2, 1, 5],
        vec![1, 3, 2, 1],
        vec![3, 4, 6],
    ] {
        let input = signal(&shape);
        let packed = fft.forward_real(input.view()).unwrap();
        close(
            &fft.inverse_real(packed.view(), &shape).unwrap(),
            &input,
            2e-13,
        );
        let mut complex = input.mapv(|v| Complex::new(v, v * 0.25));
        let original = complex.clone();
        fft.transform_complex(&mut complex, false).unwrap();
        fft.transform_complex(&mut complex, true).unwrap();
        assert!(
            complex
                .iter()
                .zip(&original)
                .all(|(&a, &b)| (a - b).norm() < 2e-13)
        );
    }
}

#[test]
fn selected_complex_axes_leave_batches_independent() {
    let input = signal(&[2, 3, 5]).mapv(|v| Complex::new(v, -v));
    let mut transformed = input.clone();
    let mut fft = FftEngine::<f64>::new(Some(2)).unwrap();
    assert!(fft.workspace_bytes(input.shape(), &[1, 2]).unwrap() > 0);
    fft.transform_complex_axes(&mut transformed, &[1, 2], false)
        .unwrap();
    fft.transform_complex_axes(&mut transformed, &[1, 2], true)
        .unwrap();
    assert!(
        transformed
            .iter()
            .zip(&input)
            .all(|(&a, &b)| (a - b).norm() < 2e-13)
    );
    fft.transform_complex_axes(&mut transformed, &[], true)
        .unwrap();
    assert!(
        fft.transform_complex_axes(&mut transformed, &[1, 1], false)
            .is_err()
    );
}

fn reusable_real_fft_round_trip<T: shearlet3d_core::scalar::Real>(tolerance: f64) {
    let mut fft = FftEngine::<T>::new(Some(2)).unwrap();
    for shape in [
        vec![1],
        vec![7],
        vec![8],
        vec![2, 1, 5],
        vec![1, 3, 2, 1],
        vec![3, 4, 6],
    ] {
        let input = signal(&shape).mapv(|value| T::from_f64(value).unwrap());
        let expected = fft.forward_real(input.view()).unwrap();
        let mut packed = ArrayD::from_elem(expected.raw_dim(), Complex::new(T::zero(), T::zero()));
        let mut output = ArrayD::from_elem(input.raw_dim(), T::zero());
        let packed_pointer = packed.as_ptr();
        let output_pointer = output.as_ptr();
        let workspace = fft.real_workspace_bytes(&shape).unwrap();
        for scale in [1.0, -0.75, 2.5] {
            let scaled = input.mapv(|value| value * T::from_f64(scale).unwrap());
            fft.forward_real_into(scaled.view(), &mut packed).unwrap();
            if scale == 1.0 {
                assert_eq!(packed, expected);
            }
            fft.inverse_real_into(&mut packed, &mut output).unwrap();
            assert!(output.iter().zip(&scaled).all(|(&actual, &wanted)| {
                (actual - wanted).abs().to_f64().unwrap() < tolerance
            }));
            assert_eq!(packed.as_ptr(), packed_pointer);
            assert_eq!(output.as_ptr(), output_pointer);
            assert_eq!(fft.real_workspace_bytes(&shape).unwrap(), workspace);
        }
    }
}

#[test]
fn preallocated_real_fft_reuses_buffers_for_both_precisions_and_parities() {
    reusable_real_fft_round_trip::<f64>(3e-13);
    reusable_real_fft_round_trip::<f32>(5e-6);
}

#[test]
fn preallocated_real_fft_supports_strided_input_and_output_pencils() {
    let mut fft = FftEngine::<f64>::new(Some(2)).unwrap();
    for last_length in [3, 4] {
        let input = signal(&[last_length, 5, 4]).reversed_axes();
        let mut packed =
            ArrayD::from_elem(IxDyn(&[last_length / 2 + 1, 5, 4]), Complex::new(0.0, 0.0))
                .reversed_axes();
        let mut output = ArrayD::zeros(IxDyn(&[last_length, 5, 4])).reversed_axes();
        assert!(!input.is_standard_layout());
        assert!(!packed.is_standard_layout());
        assert!(!output.is_standard_layout());
        fft.forward_real_into(input.view(), &mut packed).unwrap();
        assert_eq!(packed, fft.forward_real(input.view()).unwrap());
        fft.inverse_real_into(&mut packed, &mut output).unwrap();
        close(&output, &input, 2e-13);
    }
}

#[test]
fn preallocated_real_fft_rejects_mismatched_shapes_before_mutating_buffers() {
    let mut fft = FftEngine::<f64>::new(Some(1)).unwrap();
    let input = signal(&[2, 5]);
    let mut packed = ArrayD::from_elem(IxDyn(&[2, 4]), Complex::new(7.0, -3.0));
    let original_packed = packed.clone();
    assert!(fft.forward_real_into(input.view(), &mut packed).is_err());
    assert_eq!(packed, original_packed);
    let mut output = ArrayD::from_elem(IxDyn(&[3, 5]), 11.0);
    assert!(fft.inverse_real_into(&mut packed, &mut output).is_err());
    assert_eq!(packed, original_packed);
    assert!(output.iter().all(|&value| value == 11.0));
    assert!(fft.real_workspace_bytes(&[]).is_err());
    assert!(fft.real_workspace_bytes(&[2, 0]).is_err());
    assert!(fft.real_workspace_bytes(&[usize::MAX]).is_err());
}

#[test]
fn every_pyramid_mode_reconstructs_consumer_patterns_in_both_domains() {
    for mode in [1.0, 1.5, 2.0] {
        for shape in [vec![7], vec![5, 7], vec![3, 5, 1], vec![1, 2, 1, 3]] {
            let plan = PyramidPlan::<f64>::new(&shape, 2, mode, None, execution()).unwrap();
            let patterns = [
                signal(&shape),
                ArrayD::from_elem(IxDyn(&shape), 3.25),
                ArrayD::from_shape_fn(IxDyn(&shape), |i| {
                    if i.slice().iter().all(|&k| k == 0) {
                        1.0
                    } else {
                        0.0
                    }
                }),
                ArrayD::from_shape_fn(IxDyn(&shape), |i| {
                    if i.slice().iter().sum::<usize>() % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                }),
            ];
            for input in patterns {
                for domain in [Domain::Spatial, Domain::Fourier] {
                    let pyramid = plan.decompose(input.view(), domain).unwrap();
                    close(&plan.reconstruct(&pyramid).unwrap(), &input, 2e-12);
                    assert_eq!(
                        pyramid.detail_fourier(0).unwrap().shape(),
                        plan.shapes().padded_shape
                    );
                    assert_eq!(
                        pyramid.approximation_fourier().unwrap().shape(),
                        plan.shapes().shape_ladder.last().unwrap()
                    );
                }
            }
        }
    }
}

#[test]
fn fourier_and_spatial_extraction_agree_without_cropping_details() {
    let input = signal(&[5, 7, 3]);
    let plan = PyramidPlan::<f64>::new(input.shape(), 2, 1.5, None, execution()).unwrap();
    let spatial = plan.decompose(input.view(), Domain::Spatial).unwrap();
    let fourier = plan.decompose(input.view(), Domain::Fourier).unwrap();
    for level in 0..2 {
        close(
            &spatial.detail_spatial(level).unwrap(),
            &fourier.detail_spatial(level).unwrap(),
            1e-13,
        );
        let a = spatial.detail_fourier(level).unwrap();
        let b = fourier.detail_fourier(level).unwrap();
        assert!(a.iter().zip(&b).all(|(&a, &b)| (a - b).norm() < 2e-12));
        assert_eq!(a.shape(), plan.shapes().shape_ladder[level]);
    }
    close(
        &spatial.approximation_spatial().unwrap(),
        &fourier.approximation_spatial().unwrap(),
        1e-13,
    );
    assert!(fourier.spatial_details().is_err());
}

#[test]
fn valid_nonunit_custom_passband_and_saved_factors_reconstruct() {
    let callback = |t| 0.5 * raised_cosine(t);
    let input = signal(&[23, 5]);
    let plan =
        PyramidPlan::<f64>::new(input.shape(), 2, 1.5, Some(&callback), execution()).unwrap();
    let pyramid = plan.decompose(input.view(), Domain::Fourier).unwrap();
    close(&plan.reconstruct(&pyramid).unwrap(), &input, 2e-12);
    let saved = serde_json::to_string(&pyramid.metadata).unwrap();
    let metadata: PyramidMetadata = serde_json::from_str(&saved).unwrap();
    assert_eq!(metadata, pyramid.metadata);
    assert!((metadata.transitions[0].axes[0].factors[0] - 0.5f64.sqrt()).abs() < 1e-15);
    let other = PyramidPlan::<f64>::new(input.shape(), 2, 1.5, None, execution()).unwrap();
    assert!(matches!(
        other.reconstruct(&pyramid),
        Err(Error::Metadata(_))
    ));
}

#[test]
fn lost_nyquist_constant_transition_is_rejected_not_silently_overwritten() {
    let invalid = |_t| 0.5;
    assert!(matches!(
        PyramidPlan::<f64>::new(&[24], 1, 1.5, Some(&invalid), execution()),
        Err(Error::InvalidConfig(_))
    ));
    let input = ArrayD::from_shape_fn(IxDyn(&[24]), |i| {
        (2.0 * std::f64::consts::PI * 8.0 * i[0] as f64 / 24.0).cos()
    });
    let plan = PyramidPlan::<f64>::new(&[24], 1, 1.5, None, execution()).unwrap();
    let pyramid = plan.decompose(input.view(), Domain::Spatial).unwrap();
    close(&plan.reconstruct(&pyramid).unwrap(), &input, 2e-14);
}

#[test]
fn final_lowpass_is_nonzero_and_is_included_in_synthesis() {
    let input = ArrayD::from_elem(IxDyn(&[5, 3, 1]), 7.0);
    let plan = PyramidPlan::<f64>::new(input.shape(), 2, 1.5, None, execution()).unwrap();
    let pyramid = plan.decompose(input.view(), Domain::Spatial).unwrap();
    assert!(
        pyramid
            .spatial_approximation()
            .unwrap()
            .iter()
            .any(|&v| v.abs() > 1.0)
    );
    let (details, approximation) = pyramid.into_spatial().unwrap();
    let assembled = plan.from_spatial(details, approximation).unwrap();
    close(&plan.reconstruct(&assembled).unwrap(), &input, 1e-12);
}

#[test]
fn f32_path_is_numerical_and_retains_native_precision() {
    let input = signal(&[7, 3, 1]).mapv(|v| v as f32);
    for mode in [1.0, 1.5, 2.0] {
        let plan = PyramidPlan::<f32>::new(input.shape(), 2, mode, None, execution()).unwrap();
        let pyramid = plan.decompose(input.view(), Domain::Spatial).unwrap();
        let output = plan.reconstruct(&pyramid).unwrap();
        assert!(
            output
                .iter()
                .zip(&input)
                .all(|(&a, &b)| (a - b).abs() < 3e-5)
        );
    }
}

#[test]
fn invalid_cutoffs_overflow_and_memory_are_reported_before_bulk_allocation() {
    assert!(ShapePlan::new(&[0, 7], 1, 1.5).is_err());
    assert!(ShapePlan::new(&[], 1, 1.5).is_err());
    assert!(matches!(
        ShapePlan::new(&[usize::MAX], 3, 1.5),
        Err(Error::Overflow(_))
    ));
    assert!(matches!(
        ShapePlan::new(&[1], usize::BITS as usize, 1.0),
        Err(Error::Overflow(_))
    ));
    assert!(PyramidPlan::<f64>::new(&[24], 1, f64::NAN, None, execution()).is_err());
    let invalid = |_t| f64::NAN;
    assert!(PyramidPlan::<f64>::new(&[24], 1, 1.5, Some(&invalid), execution()).is_err());
    let invalid = |_t| 1.1;
    assert!(PyramidPlan::<f64>::new(&[24], 1, 1.5, Some(&invalid), execution()).is_err());
    let mut options = execution();
    options.memory_limit_bytes = Some(1);
    match PyramidPlan::<f64>::new(&[1, 1, 1], 3, 1.5, None, options) {
        Err(Error::Memory {
            required,
            available,
            ..
        }) => {
            assert!(required > 1);
            assert_eq!(available, 1);
        }
        _ => panic!("expected a structured padded-workspace memory error"),
    }
}

#[test]
fn full_volume_f64_pyramid_is_admitted_without_allocating_volume_buffers() {
    let mut options = execution();
    options.memory_limit_bytes = Some(512 * 1024 * 1024);
    let plan = PyramidPlan::<f64>::new(&[192, 192, 192], 3, 1.5, None, options.clone()).unwrap();
    assert_eq!(plan.shapes().padded_shape, [192, 192, 192]);
    assert!(plan.memory_bytes() <= options.memory_limit_bytes.unwrap());
    // Even the caller input alone exhausts this budget: reject before factors/data.
    options.memory_limit_bytes = Some(192usize.pow(3) * std::mem::size_of::<f64>());
    let transition = |_t| panic!("insufficient volume budget must fail before transition setup");
    assert!(matches!(
        PyramidPlan::<f64>::new(&[192, 192, 192], 3, 1.5, Some(&transition), options),
        Err(Error::Memory { .. })
    ));
}

#[test]
fn exact_pyramid_budget_covers_both_domains_and_rejects_one_byte_less() {
    for mode in [1.0, 1.5, 2.0] {
        let input = signal(&[5, 7, 3]);
        let shapes = ShapePlan::new(input.shape(), 2, mode).unwrap();
        let required =
            shearlet3d_core::pyramid::estimate_memory_bytes::<f64>(&shapes, mode, Some(2)).unwrap();
        let mut options = execution();
        options.memory_limit_bytes = Some(required);
        let plan = PyramidPlan::<f64>::new(input.shape(), 2, mode, None, options.clone()).unwrap();
        assert_eq!(plan.memory_bytes(), required);
        for domain in [Domain::Spatial, Domain::Fourier] {
            let bands = plan.decompose(input.view(), domain).unwrap();
            close(&plan.reconstruct(&bands).unwrap(), &input, 2e-12);
            assert_eq!(
                bands.detail_fourier(0).unwrap().shape(),
                shapes.padded_shape
            );
        }
        options.memory_limit_bytes = Some(required - 1);
        assert!(
            matches!(PyramidPlan::<f64>::new(input.shape(), 2, mode, None, options),
            Err(Error::Memory {required: bytes,available,..}) if bytes == required && available == required - 1)
        );
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn giant_axis_is_rejected_before_rustfft_can_plan_it() {
    let mut options = execution();
    options.memory_limit_bytes = Some(1024 * 1024);
    assert!(matches!(
        PyramidPlan::<f64>::new(&[1usize << 32], 0, 1.0, None, options),
        Err(Error::Memory {
            available: 1048576,
            ..
        })
    ));
}

#[test]
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn public_memory_query_rejects_impossible_axis_before_rustfft_planning() {
    let shapes = ShapePlan::new(&[1usize << 40], 0, 1.0).unwrap();
    assert!(matches!(
        shearlet3d_core::pyramid::estimate_memory_bytes::<f64>(&shapes, 1.0, Some(2)),
        Err(Error::Memory { .. })
    ));
}
