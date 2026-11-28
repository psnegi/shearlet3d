use ndarray::{Array, ArrayD, Dimension, IxDyn, array, s};
use num_complex::Complex64;
use shearlet3d_core::Error;
use shearlet3d_core::convolution::{
    ConvolutionShape, Convolver, convolution_workspace, convolution_workspace_complex, convolve,
    convolve_complex, convolve_separable, next_smooth_len,
};
use shearlet3d_core::options::ExecutionOptions;

fn execution() -> ExecutionOptions {
    ExecutionOptions {
        threads: Some(1),
        ..ExecutionOptions::default()
    }
}

// Deliberately independent quadratic spatial summation, including independent
// crop arithmetic. Nonconvolved dimensions identify separate batch problems.
fn direct(
    a: &ArrayD<Complex64>,
    b: &ArrayD<Complex64>,
    shape: ConvolutionShape,
    axes: &[usize],
) -> ArrayD<Complex64> {
    let mut selected = vec![false; a.ndim()];
    for &axis in axes {
        selected[axis] = true;
    }
    let full_shape: Vec<_> = (0..a.ndim())
        .map(|d| {
            if selected[d] {
                a.shape()[d] + b.shape()[d] - 1
            } else {
                a.shape()[d]
            }
        })
        .collect();
    let mut full = ArrayD::from_elem(IxDyn(&full_shape), Complex64::new(0.0, 0.0));
    for (ai, &av) in a.indexed_iter() {
        for (bi, &bv) in b.indexed_iter() {
            if (0..a.ndim()).any(|d| !selected[d] && ai[d] != bi[d]) {
                continue;
            }
            let index: Vec<_> = (0..a.ndim())
                .map(|d| if selected[d] { ai[d] + bi[d] } else { ai[d] })
                .collect();
            full[IxDyn(&index)] += av * bv;
        }
    }
    let mut out_shape = a.shape().to_vec();
    let mut start = vec![0; a.ndim()];
    for d in 0..a.ndim() {
        if !selected[d] {
            continue;
        }
        match shape {
            ConvolutionShape::Full => out_shape[d] = full_shape[d],
            ConvolutionShape::Same => start[d] = b.shape()[d] / 2,
            ConvolutionShape::Valid => {
                start[d] = b.shape()[d] - 1;
                out_shape[d] = a.shape()[d].checked_sub(b.shape()[d] - 1).unwrap_or(0);
            }
        }
    }
    ArrayD::from_shape_fn(IxDyn(&out_shape), |index| {
        let source: Vec<_> = index
            .slice()
            .iter()
            .zip(&start)
            .map(|(&i, &s)| i + s)
            .collect();
        full[IxDyn(&source)]
    })
}

fn complex(a: &ArrayD<f64>) -> ArrayD<Complex64> {
    a.mapv(|v| Complex64::new(v, 0.0))
}

fn close(a: &ArrayD<Complex64>, b: &ArrayD<Complex64>) {
    assert_eq!(a.shape(), b.shape());
    for (&actual, &expected) in a.iter().zip(b.iter()) {
        assert!(
            (actual - expected).norm() <= 2e-10 * (1.0 + expected.norm()),
            "actual={actual}, expected={expected}"
        );
    }
}

#[test]
fn real_full_same_valid_match_direct_for_even_and_larger_kernels() {
    for (input, kernel) in [
        (vec![3, 4], vec![2, 4]),
        (vec![2, 3], vec![5, 2]),
        (vec![4, 3, 2], vec![2, 2, 3]),
    ] {
        let a = ArrayD::from_shape_fn(IxDyn(&input), |i| {
            i.slice()
                .iter()
                .enumerate()
                .map(|(d, &v)| (v + 1) as f64 * (d + 1) as f64)
                .sum::<f64>()
                - 4.0
        });
        let b = ArrayD::from_shape_fn(IxDyn(&kernel), |i| {
            0.3 + i.slice().iter().map(|&v| v as f64).sum::<f64>() * -0.2
        });
        let axes: Vec<_> = (0..input.len()).collect();
        for shape in [
            ConvolutionShape::Full,
            ConvolutionShape::Same,
            ConvolutionShape::Valid,
        ] {
            let result = convolve(a.view(), b.view(), shape, None, &execution()).unwrap();
            close(
                &complex(&result),
                &direct(&complex(&a), &complex(&b), shape, &axes),
            );
        }
    }
}

#[test]
fn complex_convolution_multiplies_without_conjugating() {
    let a = array![
        Complex64::new(1.0, 2.0),
        Complex64::new(-3.0, 0.5),
        Complex64::new(2.0, -4.0)
    ]
    .into_dyn();
    let b = array![
        Complex64::new(2.0, -1.0),
        Complex64::new(0.5, 3.0),
        Complex64::new(-1.0, 0.3),
        Complex64::new(0.7, -0.2)
    ]
    .into_dyn();
    for shape in [
        ConvolutionShape::Full,
        ConvolutionShape::Same,
        ConvolutionShape::Valid,
    ] {
        let result = convolve_complex(a.view(), b.view(), shape, None, &execution()).unwrap();
        close(&result, &direct(&a, &b, shape, &[0]));
    }
}

#[test]
fn selected_axes_convolve_independent_matched_batches() {
    let a = ArrayD::from_shape_fn(IxDyn(&[4, 2, 3]), |i| {
        Complex64::new((i[0] + 3 * i[1] + i[2]) as f64, i[1] as f64 - 0.3)
    });
    let b = ArrayD::from_shape_fn(IxDyn(&[2, 2, 2]), |i| {
        Complex64::new((i[0] + i[1]) as f64 - 0.7, i[2] as f64)
    });
    for shape in [
        ConvolutionShape::Full,
        ConvolutionShape::Same,
        ConvolutionShape::Valid,
    ] {
        let result =
            convolve_complex(a.view(), b.view(), shape, Some(&[2, 0]), &execution()).unwrap();
        close(&result, &direct(&a, &b, shape, &[0, 2]));
    }
    let pointwise = convolve_complex(
        a.view(),
        a.view(),
        ConvolutionShape::Full,
        Some(&[]),
        &execution(),
    )
    .unwrap();
    close(&pointwise, &a.mapv(|v| v * v));
}

#[test]
fn matlab_same_even_kernel_crop_is_floor_half_kernel() {
    let a = array![1.0, 2.0, 3.0].into_dyn();
    let b = array![1.0, 10.0].into_dyn();
    let result = convolve(
        a.view(),
        b.view(),
        ConvolutionShape::Same,
        None,
        &execution(),
    )
    .unwrap();
    close(
        &complex(&result),
        &complex(&array![12.0, 23.0, 30.0].into_dyn()),
    );
}

#[test]
fn strided_views_have_logical_array_semantics() {
    let source = Array::from_shape_fn((7, 8), |(i, j)| (i * 3 + j) as f64 - 4.0);
    let a = source.slice(s![..;-1, ..;2]);
    let b = array![[0.1, 0.2], [-0.3, 0.7]];
    let result = convolve(
        a.view().into_dyn(),
        b.view().into_dyn(),
        ConvolutionShape::Same,
        None,
        &execution(),
    )
    .unwrap();
    close(
        &complex(&result),
        &direct(
            &complex(&a.to_owned().into_dyn()),
            &complex(&b.into_dyn()),
            ConvolutionShape::Same,
            &[0, 1],
        ),
    );
}

#[test]
fn separable_uses_image_as_first_operand_in_both_passes() {
    let a = Array::from_shape_fn((4, 5), |(i, j)| (i * 2 + j) as f64 - 2.0);
    let h0 = array![0.2, -0.5];
    let h1 = array![0.3, -0.1, 0.6, 0.4];
    let outer = Array::from_shape_fn((h0.len(), h1.len()), |(i, j)| h0[i] * h1[j]).into_dyn();
    for shape in [
        ConvolutionShape::Full,
        ConvolutionShape::Same,
        ConvolutionShape::Valid,
    ] {
        let result = convolve_separable(a.view(), h0.view(), h1.view(), shape, &execution())
            .unwrap()
            .into_dyn();
        close(
            &complex(&result),
            &direct(
                &complex(&a.clone().into_dyn()),
                &complex(&outer),
                shape,
                &[0, 1],
            ),
        );
    }
    let long = Array::from_elem(7, 1.0);
    let empty = convolve_separable(
        a.view(),
        long.view(),
        h1.view(),
        ConvolutionShape::Valid,
        &execution(),
    )
    .unwrap();
    assert_eq!(empty.shape(), &[0, 2]);
}

#[test]
fn prepared_input_spectrum_is_retained_across_directions() {
    let a = Array::from_shape_fn((7, 5, 3), |(i, j, k)| (i + 2 * j + k) as f64 * 0.2).into_dyn();
    let b = ArrayD::from_shape_fn(IxDyn(&[2, 3, 2]), |i| (i[0] + i[1] + i[2]) as f64 - 0.4);
    let mut convolver = Convolver::new(execution()).unwrap();
    let mut prepared = convolver
        .prepare(a.view(), b.shape(), ConvolutionShape::Same)
        .unwrap();
    assert!(prepared.workspace().input_fft_reused);
    assert!(prepared.workspace().cached_spectrum_bytes > 0);
    assert_eq!(prepared.output_shape(), a.shape());
    let alternate = b.mapv(|v| v * -0.3 + 0.4);
    for kernel in [&b, &alternate, &b] {
        let result = prepared.apply(kernel.view()).unwrap();
        close(
            &complex(&result),
            &direct(
                &complex(&a),
                &complex(kernel),
                ConvolutionShape::Same,
                &[0, 1, 2],
            ),
        );
    }
    assert!(
        prepared
            .apply(ArrayD::<f64>::zeros(IxDyn(&[1, 1, 1])).view())
            .is_err()
    );
}

#[test]
fn forced_overlap_save_matches_full_for_every_crop() {
    let a =
        Array::from_shape_fn((31, 23), |(i, j)| ((i * 13 + j * 7) as f64 * 0.07).sin()).into_dyn();
    let b = Array::from_shape_fn((6, 4), |(i, j)| ((i + j * 3) as f64 - 4.0) * 0.1).into_dyn();
    for shape in [
        ConvolutionShape::Full,
        ConvolutionShape::Same,
        ConvolutionShape::Valid,
    ] {
        let full =
            convolution_workspace::<f64>(a.shape(), b.shape(), shape, None, &execution()).unwrap();
        let mut bounded = execution();
        bounded.memory_limit_bytes = Some(full.workspace_bytes - 1);
        let tiled =
            convolution_workspace::<f64>(a.shape(), b.shape(), shape, None, &bounded).unwrap();
        assert!(tiled.tiled);
        assert!(!tiled.input_fft_reused);
        assert!(tiled.workspace_bytes <= bounded.memory_limit_bytes.unwrap());
        let expected = convolve(a.view(), b.view(), shape, None, &execution()).unwrap();
        let actual = convolve(a.view(), b.view(), shape, None, &bounded).unwrap();
        close(&complex(&actual), &complex(&expected));
    }
}

#[test]
fn tiled_complex_selected_axes_include_batch_offsets_and_halos() {
    let a = ArrayD::from_shape_fn(IxDyn(&[19, 23, 11]), |i| {
        Complex64::new((i[0] + i[1]) as f64 * 0.03, (i[2] + i[0]) as f64 * -0.02)
    });
    let b = ArrayD::from_shape_fn(IxDyn(&[19, 4, 2]), |i| {
        Complex64::new((i[0] + i[1] + i[2]) as f64 * -0.07, i[0] as f64 * 0.01)
    });
    let mut bounded = execution();
    bounded.memory_limit_bytes = Some(1);
    let minimum = match convolution_workspace_complex::<f64>(
        a.shape(),
        b.shape(),
        ConvolutionShape::Same,
        Some(&[1, 2]),
        &bounded,
    ) {
        Err(Error::Memory { required, .. }) => required,
        other => panic!("expected irreducible memory error, got {other:?}"),
    };
    bounded.memory_limit_bytes = Some(minimum + 2048);
    let workspace = convolution_workspace_complex::<f64>(
        a.shape(),
        b.shape(),
        ConvolutionShape::Same,
        Some(&[1, 2]),
        &bounded,
    )
    .unwrap();
    assert!(workspace.tiled);
    assert!(workspace.tile_shape[0] < a.shape()[0]);
    let expected = convolve_complex(
        a.view(),
        b.view(),
        ConvolutionShape::Same,
        Some(&[1, 2]),
        &execution(),
    )
    .unwrap();
    let actual = convolve_complex(
        a.view(),
        b.view(),
        ConvolutionShape::Same,
        Some(&[1, 2]),
        &bounded,
    )
    .unwrap();
    close(&actual, &expected);
}

#[test]
fn empty_valid_is_a_shaped_empty_without_workspace() {
    let a = ArrayD::<f64>::ones(IxDyn(&[2, 4]));
    let b = ArrayD::<f64>::ones(IxDyn(&[5, 2]));
    let mut bounded = execution();
    bounded.memory_limit_bytes = Some(1);
    let workspace = convolution_workspace::<f64>(
        a.shape(),
        b.shape(),
        ConvolutionShape::Valid,
        None,
        &bounded,
    )
    .unwrap();
    assert_eq!(workspace.workspace_bytes, 0);
    assert_eq!(
        convolve(a.view(), b.view(), ConvolutionShape::Valid, None, &bounded)
            .unwrap()
            .shape(),
        &[0, 3]
    );
}

#[test]
fn rejects_empty_operands_invalid_axes_batch_mismatches_and_memory() {
    let a = ArrayD::<f64>::ones(IxDyn(&[3, 4]));
    let b = ArrayD::<f64>::ones(IxDyn(&[2, 2]));
    for axes in [&[0, 0][..], &[2][..], &[0][..]] {
        assert!(
            convolve(
                a.view(),
                b.view(),
                ConvolutionShape::Full,
                Some(axes),
                &execution()
            )
            .is_err()
        );
    }
    let empty = ArrayD::<f64>::zeros(IxDyn(&[0, 4]));
    assert!(
        convolve(
            empty.view(),
            b.view(),
            ConvolutionShape::Full,
            None,
            &execution()
        )
        .is_err()
    );
    let mut bounded = execution();
    bounded.memory_limit_bytes = Some(1);
    match convolve(a.view(), b.view(), ConvolutionShape::Full, None, &bounded) {
        Err(Error::Memory {
            required,
            available: 1,
            context,
        }) => {
            assert!(required > 1);
            assert!(context.contains("irreducible"));
        }
        other => panic!("expected memory rejection, got {other:?}"),
    }
}

#[test]
fn single_precision_is_preserved() {
    let a = array![1.0f32, -2.0, 3.0, 0.25].into_dyn();
    let b = array![0.2f32, -0.3].into_dyn();
    let result: ArrayD<f32> = convolve(
        a.view(),
        b.view(),
        ConvolutionShape::Same,
        None,
        &execution(),
    )
    .unwrap();
    let expected = [-0.7f32, 1.2, -0.85, -0.075];
    for (&a, &b) in result.iter().zip(&expected) {
        assert!((a - b).abs() < 2e-6);
    }
}

fn packed_real_into_oracles<T: shearlet3d_core::scalar::Real>(tolerance: f64) {
    for (input_shape, kernel_shape) in [((31, 23), (6, 4)), ((31, 23), (4, 3)), ((3, 67), (6, 4))] {
        let source = Array::from_shape_fn(input_shape, |(i, j)| {
            T::from_f64(((i * 13 + j * 7) as f64 * 0.07).sin()).unwrap()
        });
        let input = source.slice(s![..;-1, ..]);
        let input64 = input.mapv(|v| v.to_f64().unwrap()).into_dyn();
        let base = Array::from_shape_fn(kernel_shape, |(i, j)| {
            T::from_f64(((i + j * 3) as f64 - 4.0) * 0.1).unwrap()
        });
        let alternate = base.mapv(|v| v * T::from_f64(-0.3).unwrap() + T::from_f64(0.4).unwrap());
        for shape in [
            ConvolutionShape::Full,
            ConvolutionShape::Same,
            ConvolutionShape::Valid,
        ] {
            let full = convolution_workspace::<T>(
                input.shape(),
                base.shape(),
                shape,
                Some(&[1, 0]),
                &execution(),
            )
            .unwrap();
            if full.output_bytes != 0 {
                let packed_samples = full.fft_shape[0] * (full.fft_shape[1] / 2 + 1);
                assert_eq!(
                    full.cached_spectrum_bytes,
                    packed_samples * std::mem::size_of::<num_complex::Complex<T>>()
                );
                assert!(full.input_fft_reused);
            }
            for bounded in [false, true] {
                let mut options = execution();
                if bounded {
                    options.memory_limit_bytes =
                        Some(full.workspace_bytes.saturating_sub(1).max(1));
                }
                let mut convolver = Convolver::<T>::new(options).unwrap();
                let mut prepared = convolver
                    .prepare_axes(input.view().into_dyn(), base.shape(), shape, Some(&[1, 0]))
                    .unwrap();
                if full.output_bytes != 0 {
                    assert_eq!(prepared.workspace().tiled, bounded);
                    assert_eq!(prepared.workspace().input_fft_reused, !bounded);
                    if bounded {
                        assert_eq!(prepared.workspace().cached_spectrum_bytes, 0);
                    }
                }
                let output_shape = prepared.output_shape().to_vec();
                let sentinel = T::from_f64(123.0).unwrap();
                let mut storage =
                    Array::from_elem((output_shape[0], output_shape[1] * 2), sentinel);
                for values in [&base, &alternate, &base] {
                    let kernel = values.slice(s![..;-1, ..;-1]);
                    let kernel64 = kernel.mapv(|v| v.to_f64().unwrap()).into_dyn();
                    let expected = direct(&complex(&input64), &complex(&kernel64), shape, &[0, 1]);
                    let c2c = convolve_complex(
                        complex(&input64).view(),
                        complex(&kernel64).view(),
                        shape,
                        Some(&[1, 0]),
                        &execution(),
                    )
                    .unwrap();
                    prepared
                        .apply_into(
                            kernel.into_dyn(),
                            storage.slice_mut(s![..;-1, ..;2]).into_dyn(),
                        )
                        .unwrap();
                    let actual = storage.slice(s![..;-1, ..;2]);
                    assert_eq!(actual.shape(), expected.shape());
                    for ((&actual, &expected), &c2c) in
                        actual.iter().zip(expected.iter()).zip(c2c.iter())
                    {
                        let actual = actual.to_f64().unwrap();
                        assert!(
                            (actual - expected.re).abs() <= tolerance * (1.0 + expected.norm()),
                            "actual={actual}, direct={expected}"
                        );
                        assert!(
                            (actual - c2c.re).abs() <= tolerance * (1.0 + c2c.norm()),
                            "actual={actual}, c2c={c2c}"
                        );
                    }
                    assert!(
                        storage
                            .slice(s![.., 1..;2])
                            .iter()
                            .all(|&value| value == sentinel)
                    );
                }
                let mut wrong_shape =
                    Array::from_elem((output_shape[0], output_shape[1] + 1), sentinel);
                assert!(
                    prepared
                        .apply_into(base.view().into_dyn(), wrong_shape.view_mut().into_dyn())
                        .is_err()
                );
                assert!(wrong_shape.iter().all(|&value| value == sentinel));
            }
        }
    }
}

#[test]
fn packed_real_f64_full_and_tiled_into_match_direct_and_c2c() {
    packed_real_into_oracles::<f64>(2e-10);
}

#[test]
fn packed_real_f32_full_and_tiled_into_match_direct_and_c2c() {
    packed_real_into_oracles::<f32>(2e-5);
}

#[test]
fn selected_axis_real_into_keeps_batch_and_stride_semantics() {
    let input = Array::from_shape_fn((3, 19), |(i, j)| (i + j * 3) as f64 * 0.2).into_dyn();
    let kernel = Array::from_shape_fn((3, 4), |(i, j)| (i * 2 + j) as f64 * -0.07).into_dyn();
    for shape in [
        ConvolutionShape::Full,
        ConvolutionShape::Same,
        ConvolutionShape::Valid,
    ] {
        let full = convolution_workspace::<f64>(
            input.shape(),
            kernel.shape(),
            shape,
            Some(&[1]),
            &execution(),
        )
        .unwrap();
        for bounded in [false, true] {
            let mut options = execution();
            if bounded {
                options.memory_limit_bytes = Some(full.workspace_bytes - 1);
            }
            let mut convolver = Convolver::new(options).unwrap();
            let mut prepared = convolver
                .prepare_axes(input.view(), kernel.shape(), shape, Some(&[1]))
                .unwrap();
            assert_eq!(prepared.workspace().tiled, bounded);
            let expected = direct(&complex(&input), &complex(&kernel), shape, &[1]);
            let mut storage =
                Array::from_elem((expected.shape()[1] * 2, expected.shape()[0]), 123.0);
            prepared
                .apply_into(
                    kernel.view(),
                    storage
                        .slice_mut(s![..;2, ..;-1])
                        .reversed_axes()
                        .into_dyn(),
                )
                .unwrap();
            let actual = storage
                .slice(s![..;2, ..;-1])
                .reversed_axes()
                .to_owned()
                .into_dyn();
            close(&complex(&actual), &expected);
            assert!(
                storage
                    .slice(s![1..;2, ..])
                    .iter()
                    .all(|&value| value == 123.0)
            );
        }
    }
}

#[test]
fn fft_lengths_are_smallest_smooth_lengths_not_powers_of_two() {
    for minimum in 1..512 {
        let chosen = next_smooth_len(minimum).unwrap();
        let smooth = |mut n: usize| {
            for p in [2, 3, 5] {
                while n % p == 0 {
                    n /= p;
                }
            }
            n == 1
        };
        assert!(chosen >= minimum && smooth(chosen));
        assert!((minimum..chosen).all(|n| !smooth(n)));
    }
    assert_eq!(next_smooth_len(17).unwrap(), 18);
    assert_eq!(next_smooth_len(26).unwrap(), 27);
    assert_eq!(next_smooth_len(49).unwrap(), 50);
    assert!(next_smooth_len(0).is_err());
}
