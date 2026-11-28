use ndarray::Array3;
use shearlet3d_cli::{
    io::{self, VolumeData},
    report,
};
use shearlet3d_core::{
    Error, ExecutionOptions, FilterKind, ShearletPlan, TransformMetadata, TransformOptions,
};
use std::{
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
};
use zip::{ZipWriter, write::SimpleFileOptions};
static ID: AtomicU64 = AtomicU64::new(0);
struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "shearlet3d-input-safety-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn npy(descriptor: &str, shape: &str, fortran: bool, payload: &[u8]) -> Vec<u8> {
    let mut dict = format!(
        "{{'descr': '{descriptor}', 'fortran_order': {}, 'shape': {shape}, }}",
        if fortran { "True" } else { "False" }
    );
    while (10 + dict.len() + 1) % 64 != 0 {
        dict.push(' ');
    }
    dict.push('\n');
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    bytes.extend_from_slice(dict.as_bytes());
    bytes.extend_from_slice(payload);
    bytes
}
fn npz(path: &Path, key: &str, bytes: &[u8]) {
    let mut writer = ZipWriter::new(File::create(path).unwrap());
    writer
        .start_file(
            format!("{key}.npy"),
            SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated),
        )
        .unwrap();
    writer.write_all(bytes).unwrap();
    writer.finish().unwrap();
}
fn fails_normally(parts: &[&str]) {
    let output = Command::new(env!("CARGO_BIN_EXE_shearlet3d"))
        .args(parts)
        .output()
        .unwrap();
    assert!(
        output.status.code().is_some(),
        "CLI aborted: {:?}",
        output.status
    );
    assert!(!output.status.success());
}

#[test]
fn forged_huge_npy_and_npz_volumes_fail_in_subprocesses() {
    let temp = Scratch::new();
    for (descriptor, shape) in [
        ("<f8", "(72057594037927936, 1, 1)"),
        ("|u1", "(1152921504606846976, 1)"),
    ] {
        let bytes = npy(descriptor, shape, false, &[]);
        let standalone = temp.0.join("forged.npy");
        std::fs::write(&standalone, &bytes).unwrap();
        fails_normally(&["inspect", standalone.to_str().unwrap()]);
        let archive = temp.0.join("forged.npz");
        npz(&archive, "X", &bytes);
        fails_normally(&["inspect", archive.to_str().unwrap()]);
    }
}

#[test]
fn forged_shared_metadata_and_volume_members_fail_in_subprocesses() {
    let temp = Scratch::new();
    let output = temp.0.join("output");
    let input = temp.0.join("shared.npz");
    for (key, bytes) in [
        (
            "metadata_json",
            npy("|u1", "(1152921504606846976,)", false, &[]),
        ),
        ("clean", npy("<f8", "(72057594037927936, 1, 1)", false, &[])),
    ] {
        npz(&input, key, &bytes);
        fails_normally(&[
            "validate-case",
            "--input",
            input.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--protocol",
            "recalibrated",
            "--sigma",
            "0",
        ]);
    }
}

fn serialized_inverse_input(path: &Path, metadata: &TransformMetadata, corrupt_payload: bool) {
    let header = serde_json::to_vec(
        &serde_json::json!({"kind":"coefficients","transform":metadata,"origin_backend":"cpu"}),
    )
    .unwrap();
    let mut writer = ZipWriter::new(File::create(path).unwrap());
    writer
        .start_file("metadata.npy", SimpleFileOptions::default())
        .unwrap();
    writer
        .write_all(&npy("|u1", &format!("({},)", header.len()), false, &header))
        .unwrap();
    if corrupt_payload {
        let shape = metadata.shape_ladder.last().unwrap();
        writer
            .start_file("approximation.npy", SimpleFileOptions::default())
            .unwrap();
        writer
            .write_all(&npy(
                "<f8",
                &format!("({}, {}, {})", shape[0], shape[1], shape[2]),
                false,
                &[],
            ))
            .unwrap();
    }
    writer.finish().unwrap();
}
fn inverse_error(input: &Path, output: &Path, extra: &[&str]) -> Error {
    let mut args = vec![
        "shearlet3d".into(),
        "inverse".into(),
        input.to_str().unwrap().into(),
        "--output".into(),
        output.to_str().unwrap().into(),
    ];
    args.extend(extra.iter().map(|s| (*s).to_owned()));
    shearlet3d_cli::run(args).unwrap_err()
}

#[test]
fn serialized_inverse_rejects_memory_backend_and_config_before_payloads() {
    let temp = Scratch::new();
    let output = temp.0.join("inverse.npy");
    let options = TransformOptions {
        levels: 1,
        directions: vec![[2, 2]],
        filter_sizes: vec![4],
        filter_kind: FilterKind::Weighted,
        pyramid_mode: 1.5,
    };
    let metadata = TransformMetadata::new::<f64>([512, 512, 512], options, "cpu".into()).unwrap();
    for corrupt in [false, true] {
        let input = temp.0.join(format!("coefficients-{corrupt}.npz"));
        serialized_inverse_input(&input, &metadata, corrupt);
        let error = inverse_error(&input, &output, &["--memory-limit-bytes", "1"]);
        assert!(matches!(error, Error::Memory { .. }), "{error}");
        for extra in [
            ["--memory-limit-bytes", "0"],
            ["--threads", "0"],
            ["--backend", "not-a-backend"],
        ] {
            let error = inverse_error(&input, &output, &extra);
            assert!(matches!(error, Error::InvalidConfig(_)), "{error}");
        }
        let error = inverse_error(&input, &output, &["--pyramid-mode", "2"]);
        assert!(matches!(error, Error::Metadata(_)), "{error}");
        #[cfg(not(cuda_backend))]
        {
            let error = inverse_error(&input, &output, &["--backend", "cuda:0"]);
            assert!(matches!(error, Error::Backend(_)), "{error}");
        }
        assert!(!output.exists());
    }
}

#[test]
fn serialized_inverse_reserves_plan_workspace_before_loading_coefficients() {
    let temp = Scratch::new();
    let input = temp.0.join("coefficients.npz");
    let output = temp.0.join("inverse.npy");
    let options = TransformOptions {
        levels: 1,
        directions: vec![[2, 2]],
        filter_sizes: vec![4],
        filter_kind: FilterKind::Weighted,
        pyramid_mode: 1.5,
    };
    let plan = ShearletPlan::<f64>::new([3, 5, 2], options, ExecutionOptions::default()).unwrap();
    let estimate = plan.estimate_memory(false).unwrap();
    serialized_inverse_input(&input, plan.metadata(), false);
    drop(plan);
    let limit = (estimate.host_bytes + estimate.coefficient_bytes - 1).to_string();
    let error = inverse_error(&input, &output, &["--memory-limit-bytes", &limit]);
    assert!(
        matches!(&error,Error::Memory{required,available,..} if *required==estimate.coefficient_bytes&&*available<*required),
        "{error}"
    );
    assert!(!output.exists());
}

#[test]
fn big_endian_fortran_integer_volumes_keep_logical_axes_and_dtype() {
    let temp = Scratch::new();
    let payload: Vec<u8> = [1u16, 4, 2, 5, 3, 6]
        .into_iter()
        .flat_map(u16::to_be_bytes)
        .collect();
    let bytes = npy(">u2", "(2, 3)", true, &payload);
    let standalone = temp.0.join("fortran.npy");
    std::fs::write(&standalone, &bytes).unwrap();
    let archive = temp.0.join("fortran.npz");
    npz(&archive, "X", &bytes);
    for path in [&standalone, &archive] {
        match io::read_volume(path, "X", "error").unwrap().data {
            VolumeData::U16(array) => {
                assert_eq!(array.shape(), &[2, 3, 1]);
                assert!(array.is_standard_layout());
                assert_eq!(
                    array.iter().copied().collect::<Vec<_>>(),
                    vec![1, 2, 3, 4, 5, 6]
                );
            }
            _ => panic!("integer input lost its dtype"),
        }
    }
}

#[test]
fn signed_and_floating_big_endian_payloads_remain_supported() {
    let temp = Scratch::new();
    let path = temp.0.join("signed.npy");
    std::fs::write(
        &path,
        npy(
            ">i8",
            "(1, 2, 1)",
            false,
            &[-7i64, 9]
                .into_iter()
                .flat_map(i64::to_be_bytes)
                .collect::<Vec<_>>(),
        ),
    )
    .unwrap();
    match io::read_volume(&path, "X", "error").unwrap().data {
        VolumeData::I64(a) => assert_eq!(a[[0, 0, 0]], -7),
        _ => panic!("signed dtype lost"),
    }
    let path = temp.0.join("single.npy");
    std::fs::write(
        &path,
        npy(
            ">f4",
            "(1, 2, 1)",
            false,
            &[1.25f32, -2.5]
                .into_iter()
                .flat_map(f32::to_be_bytes)
                .collect::<Vec<_>>(),
        ),
    )
    .unwrap();
    match io::read_volume(&path, "X", "error").unwrap().data {
        VolumeData::F32(a) => assert_eq!(a[[0, 1, 0]], -2.5),
        _ => panic!("single dtype lost"),
    }
    let path = temp.0.join("double.npy");
    std::fs::write(
        &path,
        npy(
            ">f8",
            "(1, 2, 1)",
            false,
            &[1.25f64, -2.5]
                .into_iter()
                .flat_map(f64::to_be_bytes)
                .collect::<Vec<_>>(),
        ),
    )
    .unwrap();
    match io::read_volume(&path, "X", "error").unwrap().data {
        VolumeData::F64(a) => assert_eq!(a[[0, 1, 0]], -2.5),
        _ => panic!("double dtype lost"),
    }
}

#[cfg(target_os = "linux")]
#[test]
fn buffered_json_flush_failure_is_returned_and_overwrite_stays_explicit() {
    let temp = Scratch::new();
    let path = temp.0.join("json");
    std::os::unix::fs::symlink("/dev/full", &path).unwrap();
    assert!(io::write_json(&path, &serde_json::json!({"small":"buffered"}), false).is_err());
    let error = io::write_json(&path, &serde_json::json!({"small":"buffered"}), true).unwrap_err();
    assert!(matches!(error, shearlet3d_core::Error::Io(_)), "{error}");
}

#[cfg(target_os = "linux")]
#[test]
fn png_and_gif_write_failures_reach_report_consumers() {
    let temp = Scratch::new();
    let array = Array3::from_elem((1, 1, 1), 0.0f64);
    for name in ["frame-0001.png", "comparison.gif"] {
        let dir = temp.0.join(name);
        std::fs::create_dir(&dir).unwrap();
        std::os::unix::fs::symlink("/dev/full", dir.join(name)).unwrap();
        assert!(
            report::generate(
                &dir,
                &array,
                &array,
                &array,
                None,
                &serde_json::json!({}),
                "",
                255.0,
                None,
                true
            )
            .is_err(),
            "{name} output failure was ignored"
        );
    }
}

#[test]
fn calibration_rejects_configuration_before_allocating_setup_noise() {
    let temp = Scratch::new();
    let output = temp.0.join("calibration.npz");
    for extra in [
        ["--backend", "invalid"],
        ["--threads", "0"],
        ["--memory-limit-bytes", "0"],
    ] {
        let mut args = vec![
            "shearlet3d".into(),
            "calibrate".into(),
            "--shape".into(),
            "65536,65536,65536".into(),
            "--output".into(),
            output.to_str().unwrap().into(),
        ];
        args.extend(extra.iter().map(|value| (*value).to_owned()));
        let error = shearlet3d_cli::run(args).unwrap_err();
        assert!(matches!(error, Error::InvalidConfig(_)), "{error}");
    }
    assert!(!output.exists());
}
