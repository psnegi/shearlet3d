use ndarray::{Array2, Array3};
use ndarray_npy::WriteNpyExt;
use shearlet3d_cli::{
    demo,
    io::{self, VolumeData},
    run,
};
use std::{
    fs::File,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
static SERIAL: AtomicU64 = AtomicU64::new(0);
struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "shearlet3d-cli-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn args(parts: &[&str]) -> Vec<String> {
    std::iter::once("shearlet3d")
        .chain(parts.iter().copied())
        .map(str::to_owned)
        .collect()
}

#[test]
fn npy_preserves_uint16_layout_and_promotes_images() {
    let tmp = Scratch::new();
    let path = tmp.0.join("image.npy");
    let a = Array2::from_shape_fn((3, 5), |(r, c)| ((r * 5 + c) * 3000) as u16);
    a.write_npy(File::create(&path).unwrap()).unwrap();
    let v = io::read_volume(&path, "X", "error").unwrap();
    assert_eq!(v.data.shape(), [3, 5, 1]);
    match v.data {
        VolumeData::U16(x) => {
            assert_eq!(x[[2, 4, 0]], 42000);
            assert!(x.is_standard_layout());
        }
        _ => panic!("integer input was reinterpreted"),
    }
}
#[test]
fn multipage_uint16_tiff_keeps_all_frames() {
    let tmp = Scratch::new();
    let path = tmp.0.join("stack.tiff");
    {
        let mut enc = tiff::encoder::TiffEncoder::new(File::create(&path).unwrap()).unwrap();
        enc.write_image::<tiff::encoder::colortype::Gray16>(
            3,
            2,
            &[0, 256, 65535, 1000, 2000, 3000],
        )
        .unwrap();
        enc.write_image::<tiff::encoder::colortype::Gray16>(
            3,
            2,
            &[4000, 5000, 6000, 7000, 8000, 9000],
        )
        .unwrap();
    }
    let v = io::read_volume(&path, "X", "error").unwrap();
    match v.data {
        VolumeData::U16(a) => {
            assert_eq!(a.shape(), [2, 3, 2]);
            assert_eq!(a[[0, 2, 0]], 65535);
            assert_eq!(a[[1, 2, 1]], 9000);
        }
        _ => panic!("TIFF precision lost"),
    }
}
#[test]
fn rgb_tiff_is_explicit_and_integer_luma_is_rounded() {
    let tmp = Scratch::new();
    let path = tmp.0.join("rgb.tif");
    {
        let mut enc = tiff::encoder::TiffEncoder::new(File::create(&path).unwrap()).unwrap();
        enc.write_image::<tiff::encoder::colortype::RGB8>(1, 1, &[255, 0, 0])
            .unwrap();
    }
    assert!(io::read_volume(&path, "X", "error").is_err());
    let v = io::read_volume(&path, "X", "luma").unwrap();
    match v.data {
        VolumeData::U8(a) => assert_eq!(a[[0, 0, 0]], 76),
        _ => panic!("RGB integer output lost"),
    }
}
#[test]
fn odd_noncubic_cli_inverse_uses_saved_configuration() {
    let tmp = Scratch::new();
    let input = tmp.0.join("input.npy");
    let coefficients = tmp.0.join("coefficients.npz");
    let output = tmp.0.join("restored.npy");
    let x = Array3::from_shape_fn((5, 7, 3), |(r, c, t)| ((r * 21 + c * 3 + t) as f64).sin());
    io::write_npy(&input, &x, false).unwrap();
    run(args(&[
        "transform",
        input.to_str().unwrap(),
        "--output",
        coefficients.to_str().unwrap(),
        "--levels",
        "1",
        "--directions",
        "2",
        "--filter-size",
        "4",
    ]))
    .unwrap();
    assert!(
        run(args(&[
            "inverse",
            coefficients.to_str().unwrap(),
            "--output",
            output.to_str().unwrap(),
            "--levels",
            "2"
        ]))
        .is_err()
    );
    run(args(&[
        "inverse",
        coefficients.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
    ]))
    .unwrap();
    let restored = io::read_volume(&output, "X", "error")
        .unwrap()
        .data
        .to_f64();
    assert_eq!(restored.shape(), x.shape());
    let error = restored
        .iter()
        .zip(&x)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(error < 1e-10, "max absolute reconstruction error {error}");
    assert!(
        run(args(&[
            "inverse",
            coefficients.to_str().unwrap(),
            "--output",
            output.to_str().unwrap()
        ]))
        .is_err()
    );
}
#[test]
fn demo_is_headless_and_retains_every_gif_frame_with_strict_json() {
    use image::AnimationDecoder;
    let tmp = Scratch::new();
    let dir = tmp.0.join("demo");
    run(args(&[
        "demo",
        "--output",
        dir.to_str().unwrap(),
        "--shape",
        "5,7,3",
        "--sigma",
        "0",
        "--levels",
        "1",
        "--directions",
        "2",
        "--filter-size",
        "4",
    ]))
    .unwrap();
    let clean = io::read_volume(&dir.join("clean.npy"), "X", "error")
        .unwrap()
        .data
        .to_f64();
    let noisy = io::read_volume(&dir.join("noisy.npy"), "X", "error")
        .unwrap()
        .data
        .to_f64();
    assert_eq!(clean, noisy);
    let json: serde_json::Value =
        serde_json::from_reader(File::open(dir.join("metrics.json")).unwrap()).unwrap();
    assert!(json["denoised"]["volume"]["psnr"].is_null());
    assert_eq!(json["denoised"]["volume"]["status"]["psnr"], "pos_inf");
    let gif = image::codecs::gif::GifDecoder::new(std::io::BufReader::new(
        File::open(dir.join("comparison.gif")).unwrap(),
    ))
    .unwrap();
    assert_eq!(gif.into_frames().collect_frames().unwrap().len(), 3);
    assert!(dir.join("report.html").exists());
    assert!(dir.join("frame-0003.png").exists());
    assert!(
        run(args(&[
            "demo",
            "--output",
            dir.to_str().unwrap(),
            "--shape",
            "5,7,3"
        ]))
        .is_err()
    );
}
#[test]
fn synthetic_formula_has_expected_single_voxel_background() {
    let x = demo::synthetic_clean([1, 1, 1]).unwrap();
    assert_eq!(x[[0, 0, 0]], 52.5);
    assert!(demo::synthetic_clean([0, 2, 3]).is_err());
}
#[test]
fn unsupported_formats_and_missing_keys_are_explicit() {
    let tmp = Scratch::new();
    let path = tmp.0.join("arrays.npz");
    let mut npz = ndarray_npy::NpzWriter::new(File::create(&path).unwrap());
    npz.add_array("actual", &Array3::<u8>::zeros((2, 3, 1)))
        .unwrap();
    npz.finish().unwrap();
    let error = io::read_volume(&path, "X", "error")
        .unwrap_err()
        .to_string();
    assert!(error.contains("actual"));
    assert!(error.contains("key"));
    assert!(
        io::read_volume(&tmp.0.join("input.h5"), "X", "error")
            .unwrap_err()
            .to_string()
            .contains("NPY")
    );
}
#[test]
fn zero_sigma_denoise_does_not_read_calibration_or_invent_reference_metrics() {
    let tmp = Scratch::new();
    let input = tmp.0.join("input.npy");
    let output = tmp.0.join("output.npy");
    io::write_npy(&input, &Array3::from_elem((1, 1, 1), 123u16), false).unwrap();
    run(args(&[
        "denoise",
        "--input",
        input.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
        "--sigma",
        "0",
        "--precision",
        "float32",
        "--calibration",
        tmp.0.join("does-not-exist.npz").to_str().unwrap(),
        "--levels",
        "1",
        "--directions",
        "2",
        "--filter-size",
        "4",
    ]))
    .unwrap();
    let volume = io::read_volume(&output, "X", "error").unwrap();
    assert_eq!(volume.data.dtype(), "float32");
    assert_eq!(volume.data.to_f64()[[0, 0, 0]], 123.0);
    let metadata: serde_json::Value =
        serde_json::from_reader(File::open(tmp.0.join("output.npy.json")).unwrap()).unwrap();
    assert!(metadata["quality"].is_null());
}
#[test]
fn native_npy_sidecar_preserves_video_frame_rate() {
    let tmp = Scratch::new();
    let path = tmp.0.join("video.npy");
    io::write_npy(&path, &Array3::<u8>::zeros((2, 3, 4)), false).unwrap();
    io::write_json(
        &tmp.0.join("video.npy.json"),
        &serde_json::json!({"frame_rate":25.0,"transform":{"original_shape":[2,3,4]}}),
        false,
    )
    .unwrap();
    assert_eq!(
        io::read_volume(&path, "X", "error").unwrap().frame_rate,
        Some(25.0)
    );
}

#[test]
fn cli_generated_calibration_is_reusable_in_the_seeded_cache() {
    use shearlet3d_core::{
        ExecutionOptions, FilterKind, ShearletPlan, TransformOptions, serialization,
    };
    let tmp = Scratch::new();
    let cache = tmp.0.join("cache");
    std::fs::create_dir(&cache).unwrap();
    let options = TransformOptions {
        levels: 1,
        directions: vec![[2, 2]],
        filter_sizes: vec![6],
        filter_kind: FilterKind::Weighted,
        pyramid_mode: 1.5,
    };
    let plan = ShearletPlan::<f64>::new([3, 5, 2], options, ExecutionOptions::default()).unwrap();
    let key = serialization::calibration_cache_key(&plan, 1729).unwrap();
    let calibration = cache.join(format!("calibration-{key}.npz"));
    run(args(&[
        "calibrate",
        "--shape",
        "3,5,2",
        "--levels",
        "1",
        "--directions",
        "2",
        "--filter-size",
        "6",
        "--seed",
        "1729",
        "--output",
        calibration.to_str().unwrap(),
    ]))
    .unwrap();
    let input = tmp.0.join("input.npy");
    let output = tmp.0.join("denoised.npy");
    let clean = Array3::from_elem((3, 5, 2), 2.5f64);
    io::write_npy(&input, &clean, false).unwrap();
    let child = std::process::Command::new(env!("CARGO_BIN_EXE_shearlet3d"))
        .env("SHEARLET3D_CACHE_DIR", &cache)
        .args([
            "denoise",
            input.to_str().unwrap(),
            "--sigma",
            "1",
            "--levels",
            "1",
            "--directions",
            "2",
            "--filter-size",
            "6",
            "--calibration-seed",
            "1729",
            "--output",
            output.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        child.status.success(),
        "{}",
        String::from_utf8_lossy(&child.stderr)
    );
    let restored = io::read_volume(&output, "X", "error")
        .unwrap()
        .data
        .to_f64();
    assert_eq!(restored.shape(), clean.shape());
    let error = restored
        .iter()
        .zip(&clean)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        error < 1e-10,
        "cached calibration changed the constant signal by {error}"
    );
}
