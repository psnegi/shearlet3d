use ndarray::{Array3, arr1};
use shearlet3d_core::{
    Error, ExecutionOptions, FilterKind, NoiseCalibration, ShearletPlan, TransformOptions,
};
use shearlet3d_core::{denoise, metrics, noise, serialization};
use std::sync::atomic::{AtomicU64, Ordering};

fn options(kind: FilterKind, levels: usize) -> TransformOptions {
    TransformOptions {
        levels,
        directions: vec![[2, 2]; levels],
        filter_sizes: vec![
            match kind {
                FilterKind::Weighted => 4,
                FilterKind::Inclusive => 5,
                FilterKind::Characteristic => 8,
            };
            levels
        ],
        filter_kind: kind,
        pyramid_mode: 1.5,
    }
}
fn temporary(name: &str) -> std::path::PathBuf {
    static ID: AtomicU64 = AtomicU64::new(0);
    std::env::temp_dir().join(format!(
        "shearlet3d-contract-{}-{}-{name}",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ))
}
fn max_error(a: &Array3<f64>, b: &Array3<f64>) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

#[test]
fn final_lowpass_survives_materialized_and_streamed_reconstruction() {
    let x = Array3::from_elem((7, 11, 3), 17.0f64);
    let mut plan = ShearletPlan::new(
        [7, 11, 3],
        options(FilterKind::Weighted, 3),
        ExecutionOptions::default(),
    )
    .unwrap();
    let coefficients = plan.forward(x.view()).unwrap();
    assert!(
        coefficients
            .approximation()
            .unwrap()
            .iter()
            .any(|&v| v != 0.0)
    );
    let reconstructed = plan.inverse(&coefficients).unwrap();
    assert!(max_error(&x, &reconstructed) < 1e-10);
    let z = noise::normal_noise([7, 11, 3], 1729, 1).unwrap();
    let calibration = plan.calibrate(z.view()).unwrap();
    let output = plan
        .denoise(x.view(), 1.0, &[3.3, 3.0, 3.0], &calibration)
        .unwrap();
    assert!(max_error(&x, &output) < 1e-9);
}

#[test]
fn arbitrary_shapes_all_families_modes_and_precisions() {
    for kind in [
        FilterKind::Weighted,
        FilterKind::Inclusive,
        FilterKind::Characteristic,
    ] {
        for mode in [1.0, 1.5, 2.0] {
            for shape in [[1, 1, 1], [1, 17, 5], [23, 7, 5]] {
                let mut opts = options(kind, 3);
                opts.pyramid_mode = mode;
                let x = Array3::from_shape_fn(shape, |(r, c, t)| {
                    ((r * 17 + c * 7 + t) as f64 * 0.19).sin() + 0.3
                });
                let mut plan =
                    ShearletPlan::new(shape, opts.clone(), ExecutionOptions::default()).unwrap();
                let coeff = plan.forward(x.view()).unwrap();
                assert_eq!(plan.inverse(&coeff).unwrap().shape(), &shape);
                assert!(
                    max_error(&x, &plan.inverse(&coeff).unwrap()) < 1e-9,
                    "{kind:?}, {mode}, {shape:?}"
                );
                let x32 = x.mapv(|v| v as f32);
                let mut plan32 =
                    ShearletPlan::new(shape, opts, ExecutionOptions::default()).unwrap();
                let coeff32 = plan32.forward(x32.view()).unwrap();
                let y32 = plan32.inverse(&coeff32).unwrap();
                assert!(
                    x32.iter().zip(&y32).all(|(&x, &y)| (x - y).abs() < 2e-5),
                    "f32 {kind:?}, {mode}, {shape:?}"
                );
            }
        }
    }
}

#[test]
fn threshold_ties_and_zero_noise_are_exact() {
    let mut x = arr1(&[-2.0, -1.0, 0.0, 1.0, 2.0]);
    denoise::hard_threshold_in_place(x.view_mut().into_dyn(), 1.0).unwrap();
    assert_eq!(x, arr1(&[-2.0, 0.0, 0.0, 0.0, 2.0]));
    let x = Array3::from_shape_fn((2, 3, 1), |(r, c, _)| (r * 3 + c) as f64 - 2.0);
    let mut plan = ShearletPlan::new(
        [2, 3, 1],
        options(FilterKind::Weighted, 1),
        ExecutionOptions::default(),
    )
    .unwrap();
    let unusable = NoiseCalibration {
        metadata: plan.metadata().clone(),
        gains: vec![],
        lowpass_gain: 0.0,
        noise_hash: "not-used".into(),
        origin: "not-used".into(),
        seed: None,
        stream: None,
    };
    assert_eq!(plan.denoise(x.view(), 0.0, &[3.3], &unusable).unwrap(), x);
}

#[test]
fn rectangular_calibration_metadata_and_coefficient_arithmetic() {
    let opts = TransformOptions {
        levels: 1,
        directions: vec![[3, 4]],
        filter_sizes: vec![12],
        filter_kind: FilterKind::Weighted,
        pyramid_mode: 1.5,
    };
    let mut plan =
        ShearletPlan::<f64>::new([5, 7, 3], opts.clone(), ExecutionOptions::default()).unwrap();
    let x = noise::normal_noise([5, 7, 3], 0, 0).unwrap();
    let calibration = plan.calibrate(x.view()).unwrap();
    assert_eq!(calibration.gains.len(), 36);
    for cone in 0..3 {
        for l2 in 0..3 {
            for l1 in 0..4 {
                assert!(calibration.gain(cone, 0, l2, l1).unwrap().is_finite());
            }
        }
    }
    let coeff = plan.forward(x.view()).unwrap();
    let mixed = coeff.axpby(&coeff, 2.0, -1.0).unwrap();
    assert!(max_error(&x, &plan.inverse(&mixed).unwrap()) < 1e-10);
    let zeros = coeff.filled_like(0.0).unwrap();
    assert!(plan.inverse(&zeros).unwrap().iter().all(|&x| x == 0.0));
    let mut bad = calibration.clone();
    bad.metadata.options.pyramid_mode = 2.0;
    assert!(matches!(
        plan.denoise(x.view(), 1.0, &[3.3], &bad),
        Err(Error::Metadata(_))
    ));
    let mut duplicated = calibration;
    duplicated.gains[1] = duplicated.gains[0].clone();
    assert!(matches!(
        plan.denoise(x.view(), 1.0, &[3.3], &duplicated),
        Err(Error::Metadata(_))
    ));
}

#[test]
fn unsigned_metrics_and_nonfinite_json_states() {
    let a = Array3::from_elem((2, 3, 4), 1u8);
    let b = Array3::from_elem((2, 3, 4), 2u8);
    let m = metrics::measure(a.view().into_dyn(), b.view().into_dyn(), 255.0).unwrap();
    assert_eq!(m.rmse, 1.0);
    assert!((m.frobenius_error - 24.0f64.sqrt()).abs() < 1e-12);
    assert_eq!(m.snr_db, 0.0);
    assert!((m.psnr - 48.1308036086791).abs() < 1e-12);
    let zero = Array3::<f64>::zeros((1, 1, 1));
    let m = metrics::measure(zero.view().into_dyn(), zero.view().into_dyn(), 255.0).unwrap();
    assert!(m.psnr.is_infinite());
    assert!(m.snr_db.is_nan());
    let json = serde_json::to_value(m).unwrap();
    assert!(json["psnr"].is_null());
    assert_eq!(json["status"]["snr_db"], "undefined");
    assert!(metrics::psnr(a.view().into_dyn(), b.view().into_dyn(), 0.0).is_err());
}

#[test]
fn padded_workspace_rejected_before_filter_allocation() {
    let mut exec = ExecutionOptions::default();
    exec.memory_limit_bytes = Some(1024);
    assert!(matches!(
        ShearletPlan::<f64>::new([1, 1, 1], options(FilterKind::Weighted, 3), exec),
        Err(Error::Memory { .. })
    ));
    assert!(
        ShearletPlan::<f64>::new(
            [usize::MAX, 1, 1],
            options(FilterKind::Weighted, 3),
            ExecutionOptions::default()
        )
        .is_err()
    );
}

#[test]
fn numeric_serialization_preserves_configuration_and_rejects_bad_metadata() {
    let x = noise::normal_noise([3, 5, 2], 0, 0).unwrap();
    let mut plan = ShearletPlan::new(
        [3, 5, 2],
        options(FilterKind::Weighted, 1),
        ExecutionOptions::default(),
    )
    .unwrap();
    let coeff = plan.forward(x.view()).unwrap();
    let path = temporary("coeff.npz");
    serialization::save_coefficients(&path, &coeff, false).unwrap();
    assert!(serialization::save_coefficients(&path, &coeff, false).is_err());
    let (approximation, details) = coeff.cpu_parts().unwrap();
    let coefficient_bytes = (approximation.len()
        + details.iter().map(|d| d.data.len()).sum::<usize>())
        * std::mem::size_of::<f64>();
    assert_eq!(
        plan.estimate_memory(false).unwrap().coefficient_bytes,
        coefficient_bytes
    );
    let limit = coefficient_bytes - 1;
    assert!(approximation.len() * std::mem::size_of::<f64>() <= limit);
    assert!(
        details
            .iter()
            .all(|d| d.data.len() * std::mem::size_of::<f64>() <= limit)
    );
    let error = serialization::load_coefficients::<f64>(&path, Some(limit))
        .err()
        .unwrap();
    assert!(
        matches!(error,Error::Memory{required,available,..} if required==coefficient_bytes&&available<=limit),
        "{error}"
    );
    assert_eq!(
        serialization::load_coefficients::<f64>(&path, Some(coefficient_bytes))
            .unwrap()
            .metadata(),
        coeff.metadata()
    );
    let loaded = serialization::load_coefficients::<f64>(&path, None).unwrap();
    assert!(max_error(&x, &plan.inverse(&loaded).unwrap()) < 1e-10);
    let mut invalid = loaded.copy().unwrap();
    invalid.metadata.original_shape[0] += 1;
    assert!(serialization::save_coefficients(&temporary("bad.npz"), &invalid, false).is_err());
    let z = noise::normal_noise([3, 5, 2], 1729, 1).unwrap();
    let calibration = plan.calibrate(z.view()).unwrap();
    let calibration_path = temporary("calibration.npz");
    serialization::save_calibration(&calibration_path, &calibration, false).unwrap();
    let loaded = serialization::load_calibration::<f64>(&calibration_path).unwrap();
    assert_eq!(loaded.noise_hash, calibration.noise_hash);
    for (g, h) in loaded.gains.iter().zip(&calibration.gains) {
        assert_eq!(g.value, h.value);
    }
    std::fs::remove_file(path).unwrap();
    std::fs::remove_file(calibration_path).unwrap();
}

#[test]
fn serialized_storage_budget_precedes_missing_payloads_but_not_invalid_metadata() {
    let mut metadata = shearlet3d_core::TransformMetadata::new::<f64>(
        [512, 512, 512],
        options(FilterKind::Weighted, 1),
        "cpu".into(),
    )
    .unwrap();
    for valid in [true, false] {
        if !valid {
            metadata.shape_ladder[0][0] += 1;
        }
        let path = temporary("metadata-only.npz");
        let mut archive = ndarray_npy::NpzWriter::new(std::fs::File::create(&path).unwrap());
        let header =
            serde_json::json!({"kind":"coefficients","transform":metadata,"origin_backend":"cpu"});
        archive
            .add_array(
                "metadata",
                &ndarray::Array1::from_vec(serde_json::to_vec(&header).unwrap()),
            )
            .unwrap();
        archive.finish().unwrap();
        let error = serialization::load_coefficients::<f64>(&path, Some(1))
            .err()
            .unwrap();
        if valid {
            assert!(
                matches!(error,Error::Memory{available,..} if available<=1),
                "{error}"
            );
        } else {
            assert!(matches!(error, Error::Metadata(_)), "{error}");
        }
        std::fs::remove_file(path).unwrap();
    }
}

#[test]
fn centered_mad_reuses_scratch_without_losing_even_medians() {
    let mut even = [-4.0f64, -2.0, 7.0, 9.0];
    let value = noise::mad_in_place(&mut even).unwrap();
    assert!((value - 5.5 / 0.6745).abs() < 1e-14);
    let mut offset = [5.0f64, 5.0, 5.0, 1000.0];
    assert_eq!(noise::mad_in_place(&mut offset).unwrap(), 0.0);
    assert!(noise::mad_in_place::<f64>(&mut []).is_err());
    assert!(noise::mad_in_place(&mut [f64::NAN]).is_err());
}
