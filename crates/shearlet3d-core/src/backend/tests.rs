// SPDX-License-Identifier: MIT OR Apache-2.0
// These are deliberately ignored on ordinary CPU CI. Run on a real NVIDIA
// device with `cargo test -p shearlet3d-core --features cuda -- --ignored`.
use super::*;
use crate::{Backend, FilterKind, scalar::cast};
use ndarray::{Array, ArrayD, IxDyn};

fn execution() -> ExecutionOptions {
    ExecutionOptions {
        backend: Backend::Cuda(0),
        ..Default::default()
    }
}
fn close<T: Real>(actual: &ArrayD<T>, expected: &ArrayD<T>, tolerance: f64) {
    assert_eq!(actual.shape(), expected.shape());
    let scale = expected
        .iter()
        .map(|x| x.to_f64().unwrap().abs())
        .fold(1.0, f64::max);
    let error = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| (a.to_f64().unwrap() - b.to_f64().unwrap()).abs())
        .fold(0.0, f64::max)
        / scale;
    assert!(
        error <= tolerance,
        "peak-normalized error {error} exceeds {tolerance}"
    );
}
fn transform_contract<T: Real>(tolerance: f64) {
    let options = TransformOptions {
        levels: 1,
        directions: vec![[2, 2]],
        filter_sizes: vec![4],
        filter_kind: FilterKind::Weighted,
        pyramid_mode: 1.5,
    };
    let filters = FilterBank::<T>::new(&options).unwrap();
    let plan = CudaPlan::<T>::new([5, 7, 3], &options, &execution(), &filters).unwrap();
    let input = Array::from_shape_fn((5, 7, 3), |(r, c, t)| {
        cast::<T>((r * 7 + c) as f64 * 0.17 - t as f64)
    });
    let coefficients = plan.forward(input.view()).unwrap();
    let copy = coefficients.copy().unwrap();
    let mixed = coefficients.axpby(&copy, cast(2.0), cast(-1.0)).unwrap();
    let reconstructed = plan.inverse(&mixed).unwrap();
    close(
        &reconstructed.into_dyn(),
        &input.clone().into_dyn(),
        tolerance,
    );
    let zero = coefficients.filled_like(T::zero()).unwrap();
    assert!(
        zero.approximation
            .to_host()
            .unwrap()
            .iter()
            .all(|&x| x == T::zero())
    );
    for detail in &zero.details {
        assert!(
            detail
                .data
                .to_host()
                .unwrap()
                .iter()
                .all(|&x| x == T::zero())
        );
    }
    let mut cpu =
        crate::ShearletPlan::<T>::new([5, 7, 3], options, ExecutionOptions::default()).unwrap();
    let calibration = cpu.calibrate(input.view()).unwrap();
    let (lowpass, gains) = plan.calibrate(input.view()).unwrap();
    assert!(
        (lowpass.to_f64().unwrap() - calibration.lowpass_gain.to_f64().unwrap()).abs()
            < tolerance * 10.0
    );
    for (a, b) in gains.iter().zip(&calibration.gains) {
        assert!((a.to_f64().unwrap() - b.value.to_f64().unwrap()).abs() < tolerance * 10.0);
    }
    let multipliers = vec![cast(1.7)];
    let sigma = cast(0.3);
    let observed = plan
        .denoise(input.view(), sigma, &multipliers, &gains)
        .unwrap();
    let expected = cpu
        .denoise(input.view(), sigma, &multipliers, &calibration)
        .unwrap();
    close(&observed.into_dyn(), &expected.into_dyn(), tolerance * 10.0);
}
#[test]
#[ignore = "requires working NVIDIA driver, CUDA 12.x runtime/NVRTC/cuFFT and real device"]
fn resident_transform_f64() {
    transform_contract::<f64>(1e-8);
}
#[test]
#[ignore = "requires working NVIDIA driver, CUDA 12.x runtime/NVRTC/cuFFT and real device"]
fn resident_transform_f32() {
    transform_contract::<f32>(1e-4);
}

fn median_contract<T: Real>(tolerance: f64) {
    let device = Device::new::<T>(&execution()).unwrap();
    let _guard = device.guard().unwrap();
    let scratch = MadScratch::<T>::new(&device, 8).unwrap();
    let even = Array::from_vec(
        [-9.0, -2.0, -1.0, 0.0, 1.0, 2.0, 12.0, 20.0]
            .map(cast::<T>)
            .to_vec(),
    )
    .into_dyn();
    let values = CudaArray::upload(&device, even.view()).unwrap();
    assert!((scratch.mad(&values).unwrap().to_f64().unwrap() - 2.0 / 0.6745).abs() < tolerance);
    let odd = Array::from_vec([-4.0, -3.0, 20.0, 30.0, 31.0].map(cast::<T>).to_vec()).into_dyn();
    let values = CudaArray::upload(&device, odd.view()).unwrap();
    assert!((scratch.mad(&values).unwrap().to_f64().unwrap() - 11.0 / 0.6745).abs() < tolerance);
    let ties = Array::from_vec([-2.0, 2.0, 2.1].map(cast::<T>).to_vec()).into_dyn();
    let values = CudaArray::upload(&device, ties.view()).unwrap();
    device
        .launch(
            "threshold",
            3,
            &[Arg::U(values.ptr()), Arg::U(3), Arg::F(2.0)],
        )
        .unwrap();
    drop(_guard);
    let actual = values.to_host().unwrap();
    assert_eq!(actual[IxDyn(&[0])], T::zero());
    assert_eq!(actual[IxDyn(&[1])], T::zero());
    assert_eq!(actual[IxDyn(&[2])], cast(2.1));
}
#[test]
#[ignore = "requires real NVIDIA device; exact radix/MAD and threshold tie test"]
fn exact_device_order_statistics() {
    median_contract::<f64>(1e-12);
    median_contract::<f32>(1e-5);
}

#[test]
#[ignore = "requires real NVIDIA device; forces minimum exact overlap-save scratch"]
fn forced_tiles_match_global_same() {
    let device = Device::new::<f64>(&execution()).unwrap();
    let input = Array::from_shape_fn(17, |i| i as f64 - 7.0).into_dyn();
    let kernel = Array::from_vec(vec![0.5, -1.0, 2.0, 0.25]).into_dyn();
    let result = {
        let _guard = device.guard().unwrap();
        let layout = fft::FftLayout::<f64>::query(&device, &[4], true, &[true]).unwrap();
        let limit = layout.required().unwrap() + 4 * 8 + 3 * 8 * 4 + 7 * 8;
        drop(layout);
        let mut plan = Convolution::<f64>::new(
            &device,
            &[17],
            &[4],
            ConvolutionShape::Same,
            &[true],
            false,
            limit,
        )
        .unwrap();
        assert!(plan.allocated_bytes <= limit);
        let input = CudaArray::upload(&device, input.view()).unwrap();
        let kernel = CudaArray::upload(&device, kernel.view()).unwrap();
        let output = CudaArray::zeros(&device, &[17], false).unwrap();
        plan.apply(&input, &kernel, &output, false, None).unwrap();
        output
    };
    let expected = Array::from_shape_fn(17, |i| {
        let full = i + 2;
        kernel
            .iter()
            .enumerate()
            .filter_map(|(j, &v)| {
                full.checked_sub(j)
                    .filter(|&k| k < 17)
                    .map(|k| v * input[IxDyn(&[k])])
            })
            .sum()
    })
    .into_dyn();
    close(&result.to_host().unwrap(), &expected, 1e-12);
}

#[test]
#[ignore = "requires real NVIDIA device; generic axis pencils, modes and full Fourier extraction"]
fn generic_pyramid_and_sym4() {
    let input = Array::from_shape_fn(IxDyn(&[3, 5, 2, 1]), |i| {
        ((i[0] * 13 + i[1] * 3 + i[2]) as f64).sin()
    });
    for mode in [1.0, 1.5, 2.0] {
        for domain in [Domain::Spatial, Domain::Fourier] {
            let cuda =
                CudaPyramidPlan::<f64>::new(input.shape(), 2, mode, None, &execution()).unwrap();
            let bands = cuda.decompose(input.view(), domain).unwrap();
            let cpu = crate::pyramid::PyramidPlan::<f64>::new(
                input.shape(),
                2,
                mode,
                None,
                ExecutionOptions::default(),
            )
            .unwrap();
            let expected = cpu.decompose(input.view(), domain).unwrap();
            for level in 0..2 {
                close(
                    &bands.detail_spatial(level).unwrap(),
                    &expected.detail_spatial(level).unwrap(),
                    1e-8,
                );
                let a = bands.detail_fourier(level).unwrap();
                let b = expected.detail_fourier(level).unwrap();
                let scale = b.iter().map(|z| z.norm()).fold(1.0, f64::max);
                assert!(
                    a.iter()
                        .zip(&b)
                        .map(|(x, y)| (*x - *y).norm() / scale)
                        .fold(0.0, f64::max)
                        < 1e-8
                );
            }
            close(&cuda.reconstruct(&bands).unwrap(), &input, 1e-9);
        }
    }
    let expected = crate::noise::estimate_sigma(input.view()).unwrap();
    let actual = estimate_sigma(input.view(), &execution()).unwrap();
    assert!((expected - actual).abs() < 1e-9);
    let input32 = input.mapv(|v| v as f32);
    let expected = crate::noise::estimate_sigma(input32.view()).unwrap();
    let actual = estimate_sigma(input32.view(), &execution()).unwrap();
    assert!((expected - actual).abs() < 1e-4);
}

#[test]
#[ignore = "requires real NVIDIA device; selected-axis real/complex linear convolution"]
fn selected_axis_linear_convolutions() {
    use num_complex::Complex;
    let a = Array::from_shape_fn((2, 3), |(r, c)| {
        Complex::new((r * 3 + c + 1) as f64, (r + c) as f64 * 0.25)
    })
    .into_dyn();
    let b = Array::from_shape_fn((2, 2), |(r, c)| {
        Complex::new(
            if c == 0 { r as f64 + 1.0 } else { -0.5 },
            (r + c) as f64 * 0.1,
        )
    })
    .into_dyn();
    let full = Array::from_shape_fn((2, 4), |(r, k)| {
        let mut sum = Complex::new(0.0, 0.0);
        for j in 0..2 {
            if let Some(i) = k.checked_sub(j) {
                if i < 3 {
                    sum += a[IxDyn(&[r, i])] * b[IxDyn(&[r, j])];
                }
            }
        }
        sum
    })
    .into_dyn();
    for (shape, start, length) in [
        (ConvolutionShape::Full, 0, 4),
        (ConvolutionShape::Same, 1, 3),
        (ConvolutionShape::Valid, 1, 2),
    ] {
        let actual = convolve_complex(a.view(), b.view(), shape, Some(&[1]), &execution()).unwrap();
        assert_eq!(actual.shape(), &[2, length]);
        for r in 0..2 {
            for k in 0..length {
                assert!((actual[IxDyn(&[r, k])] - full[IxDyn(&[r, start + k])]).norm() < 1e-10);
            }
        }
        let ar = a.mapv(|z| z.re);
        let br = b.mapv(|z| z.re);
        let actual = convolve(ar.view(), br.view(), shape, Some(&[1]), &execution()).unwrap();
        for r in 0..2 {
            for k in 0..length {
                let global = k + start;
                let expected = (0..2)
                    .filter_map(|j| {
                        global
                            .checked_sub(j)
                            .filter(|&i| i < 3)
                            .map(|i| ar[IxDyn(&[r, i])] * br[IxDyn(&[r, j])])
                    })
                    .sum::<f64>();
                assert!((actual[IxDyn(&[r, k])] - expected).abs() < 1e-10);
            }
        }
    }
    let longer = ArrayD::zeros(IxDyn(&[2, 4]));
    let empty = convolve(
        a.mapv(|z| z.re).view(),
        longer.view(),
        ConvolutionShape::Valid,
        Some(&[1]),
        &execution(),
    )
    .unwrap();
    assert_eq!(empty.shape(), &[2, 0]);
    let image = Array::from_shape_fn((2, 3), |(r, c)| (r * 3 + c) as f64 - 2.0);
    let h0 = Array::from_vec(vec![1.0, -0.5, 0.25, 2.0]);
    let h1 = Array::from_vec(vec![0.5, -1.0]);
    let actual = convolve_separable(
        image.view(),
        h0.view(),
        h1.view(),
        ConvolutionShape::Same,
        &execution(),
    )
    .unwrap();
    for r in 0..2 {
        for c in 0..3 {
            let mut expected = 0.0;
            for i in 0..4 {
                for j in 0..2 {
                    if let (Some(x), Some(y)) =
                        ((r + 2usize).checked_sub(i), (c + 1usize).checked_sub(j))
                    {
                        if x < 2 && y < 3 {
                            expected += image[[x, y]] * h0[i] * h1[j];
                        }
                    }
                }
            }
            assert!((actual[[r, c]] - expected).abs() < 1e-10);
        }
    }
    let empty = convolve_separable(
        image.view(),
        h0.view(),
        h1.view(),
        ConvolutionShape::Valid,
        &execution(),
    )
    .unwrap();
    assert_eq!(empty.shape(), &[0, 2]);
}

#[test]
#[ignore = "requires real NVIDIA device; f32 batched pencils and complex convolution"]
fn generic_f32_paths() {
    use num_complex::Complex;
    let input = Array::from_shape_fn((5, 7), |(r, c)| ((r * 7 + c) as f32 * 0.2).sin()).into_dyn();
    let plan = CudaPyramidPlan::<f32>::new(input.shape(), 2, 1.5, None, &execution()).unwrap();
    let pyramid = plan.decompose(input.view(), Domain::Fourier).unwrap();
    close(&plan.reconstruct(&pyramid).unwrap(), &input, 1e-4);
    let a = Array::from_shape_fn((2, 3), |(r, c)| {
        Complex::new((r * 3 + c) as f32, 0.25 * c as f32)
    })
    .into_dyn();
    let b = Array::from_shape_fn((2, 2), |(r, c)| {
        Complex::new(r as f32 + 1.0, -0.5 * c as f32)
    })
    .into_dyn();
    let actual = convolve_complex(
        a.view(),
        b.view(),
        ConvolutionShape::Same,
        Some(&[1]),
        &execution(),
    )
    .unwrap();
    for r in 0..2 {
        for k in 0..3 {
            let mut expected = Complex::new(0.0f32, 0.0);
            for j in 0..2 {
                if let Some(i) = (k + 1usize).checked_sub(j) {
                    if i < 3 {
                        expected += a[IxDyn(&[r, i])] * b[IxDyn(&[r, j])];
                    }
                }
            }
            assert!((actual[IxDyn(&[r, k])] - expected).norm() < 1e-4);
        }
    }
}

/// The transform people actually run: three levels, 8x8/6x6/4x4 directions,
/// support 24, on a non-cubic volume that needs padding. GPU against CPU.
fn default_schedule_contract<T: Real>(tolerance: f64, denoise_rms: f64) {
    let options = TransformOptions::default();
    let shape = [40, 36, 20];
    let input = Array::from_shape_fn((40, 36, 20), |(r, c, t)| {
        cast::<T>(
            100.0
                + 40.0 * ((r as f64 * 0.31).sin() * (c as f64 * 0.23).cos())
                + 25.0 * ((r + 2 * c + 3 * t) as f64 * 0.9).sin(),
        )
    });
    let noise = Array::from_shape_fn((40, 36, 20), |(r, c, t)| {
        cast::<T>((((r * 7919 + c * 104729 + t * 1299709) % 1000) as f64 / 500.0 - 1.0) * 1.7)
    });
    let mut cpu =
        crate::ShearletPlan::<T>::new(shape, options.clone(), ExecutionOptions::default()).unwrap();
    let mut gpu = crate::ShearletPlan::<T>::new(shape, options, execution()).unwrap();
    let calibration = cpu.calibrate(noise.view()).unwrap();
    let device_calibration = gpu.calibrate(noise.view()).unwrap();
    for (a, b) in calibration.gains.iter().zip(&device_calibration.gains) {
        assert!((a.value.to_f64().unwrap() - b.value.to_f64().unwrap()).abs() <= tolerance * 10.0);
    }
    let multipliers = crate::denoise::default_multipliers::<T>(3);
    let sigma = cast(20.0);
    let expected = cpu
        .denoise(input.view(), sigma, &multipliers, &calibration)
        .unwrap();
    // A calibration is bound to the backend that measured it.
    let observed = gpu
        .denoise(input.view(), sigma, &multipliers, &device_calibration)
        .unwrap();
    // Hard thresholding is discontinuous: in f32 a coefficient within rounding
    // of its threshold can be kept on one backend and dropped on the other, which
    // moves a few voxels by about one threshold. Compare denoised volumes in RMS;
    // the linear transform below is still compared sample by sample.
    let scale = expected
        .iter()
        .map(|x| x.to_f64().unwrap().abs())
        .fold(1.0, f64::max);
    let rms = (observed
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a.to_f64().unwrap() - b.to_f64().unwrap()).powi(2))
        .sum::<f64>()
        / expected.len() as f64)
        .sqrt()
        / scale;
    assert!(
        rms <= denoise_rms,
        "peak-normalized RMS difference {rms} exceeds {denoise_rms}"
    );
    let coefficients = gpu.forward(input.view()).unwrap();
    let reconstructed = gpu.inverse(&coefficients).unwrap();
    close(&reconstructed.into_dyn(), &input.into_dyn(), tolerance);
}
#[test]
#[ignore = "requires real NVIDIA device; default three-level schedule against the CPU"]
fn default_schedule_matches_cpu_f64() {
    default_schedule_contract::<f64>(1e-10, 1e-12);
}
#[test]
#[ignore = "requires real NVIDIA device; default three-level schedule against the CPU"]
fn default_schedule_matches_cpu_f32() {
    default_schedule_contract::<f32>(2e-4, 5e-4);
}
