//! Numeric-only NPZ archives. JSON metadata is UTF-8 encoded as uint8, never pickle.
use crate::coefficients::coefficient_storage_bytes;
use crate::error::{check_memory, effective_host_limit};
use crate::noise::{CALIBRATION_REVISION, GENERATOR, normal_noise};
use crate::numpy_io::NpzReader;
use crate::{
    CoefficientStorage, Coefficients, DetailBlock, Error, Gain, NoiseCalibration, Real, Result,
    ShearletPlan, TransformMetadata,
};
use ndarray::{Array0, Array1, Array2, Array3, arr0};
use ndarray_npy::{NpzWriter, ReadableElement, WritableElement};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions},
    io::{Read, Seek},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

#[derive(Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Header {
    Coefficients {
        transform: TransformMetadata,
        origin_backend: String,
    },
    Calibration {
        transform: TransformMetadata,
        noise_hash: String,
        origin: String,
        seed: Option<u64>,
        stream: Option<u64>,
        algorithm_revision: String,
        generator: String,
    },
}
impl Header {
    fn transform(&self) -> &TransformMetadata {
        match self {
            Self::Coefficients { transform, .. } | Self::Calibration { transform, .. } => transform,
        }
    }
}
fn serial(error: impl std::fmt::Display) -> Error {
    Error::Serialization(error.to_string())
}

static TEMP_ID: AtomicU64 = AtomicU64::new(0);
fn atomic_archive(
    path: &Path,
    overwrite: bool,
    write: impl FnOnce(&mut NpzWriter<File>) -> Result<()>,
) -> Result<()> {
    if path.exists() && !overwrite {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!("{} exists; use --overwrite explicitly", path.display()),
        )));
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let name = path
        .file_name()
        .ok_or_else(|| Error::InvalidInput("output path must name a file".into()))?
        .to_string_lossy();
    let temporary = parent.join(format!(
        ".{name}.tmp-{}-{}",
        std::process::id(),
        TEMP_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let result = (|| {
        let mut archive = NpzWriter::new_compressed(file);
        write(&mut archive)?;
        archive.finish().map_err(serial)?.sync_all()?;
        if overwrite {
            std::fs::rename(&temporary, path)?;
        } else {
            std::fs::hard_link(&temporary, path)?;
            std::fs::remove_file(&temporary)?;
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}
fn write_header(archive: &mut NpzWriter<File>, header: &Header) -> Result<()> {
    archive
        .add_array("metadata", &Array1::from_vec(serde_json::to_vec(header)?))
        .map_err(serial)
}
fn read_header<R: Read + Seek>(archive: &mut NpzReader<R>) -> Result<Header> {
    let bytes: Array1<u8> = archive.read_array("metadata", None)?;
    let header: Header = serde_json::from_slice(
        bytes
            .as_slice()
            .ok_or_else(|| Error::Metadata("metadata must be contiguous uint8 JSON".into()))?,
    )?;
    header.transform().validate()?;
    Ok(header)
}
pub fn read_coefficient_metadata(path: &Path) -> Result<TransformMetadata> {
    let mut archive = NpzReader::new(File::open(path)?)?;
    match read_header(&mut archive)? {
        Header::Coefficients { transform, .. } => Ok(transform),
        _ => Err(Error::Metadata(
            "archive contains calibration, not coefficients".into(),
        )),
    }
}
pub fn read_calibration_metadata(path: &Path) -> Result<TransformMetadata> {
    let mut archive = NpzReader::new(File::open(path)?)?;
    match read_header(&mut archive)? {
        Header::Calibration { transform, .. } => Ok(transform),
        _ => Err(Error::Metadata(
            "archive contains coefficients, not calibration".into(),
        )),
    }
}

pub fn save_coefficients<T: Real + WritableElement>(
    path: &Path,
    coefficients: &Coefficients<T>,
    overwrite: bool,
) -> Result<()> {
    coefficients.validate()?;
    let extracted = match &coefficients.storage {
        CoefficientStorage::Cpu { .. } => None,
        #[cfg(cuda_backend)]
        CoefficientStorage::Cuda(_) => Some(coefficients.to_host()?),
    };
    let host = extracted.as_ref().unwrap_or(coefficients);
    let (approximation, details) = host.cpu_parts()?;
    atomic_archive(path, overwrite, |archive| {
        write_header(
            archive,
            &Header::Coefficients {
                transform: host.metadata.clone(),
                origin_backend: coefficients.metadata.backend.clone(),
            },
        )?;
        archive
            .add_array("approximation", approximation)
            .map_err(serial)?;
        for d in details {
            archive
                .add_array(
                    format!("detail_c{}_l{}_l2_{}_l1_{}", d.cone, d.level, d.l2, d.l1),
                    &d.data,
                )
                .map_err(serial)?;
        }
        Ok(())
    })
}
/// Load host coefficients after validating metadata and checking their total storage.
/// `None` uses best-effort physical/cgroup availability without a caller-imposed cap.
/// A configured budget covers all coefficient arrays together, not each block separately.
pub fn load_coefficients<T: Real + ReadableElement>(
    path: &Path,
    memory_limit_bytes: Option<usize>,
) -> Result<Coefficients<T>> {
    let mut archive = NpzReader::new(File::open(path)?)?;
    let mut metadata = match read_header(&mut archive)? {
        Header::Coefficients { transform, .. } => transform,
        _ => return Err(Error::Metadata("expected coefficient archive".into())),
    };
    if metadata.dtype != T::DTYPE {
        return Err(Error::Metadata(
            "requested precision does not match serialized coefficients".into(),
        ));
    }
    check_memory(
        coefficient_storage_bytes::<T>(&metadata.shape_ladder, &metadata.options.directions)?,
        effective_host_limit(memory_limit_bytes),
        "serialized coefficient storage",
    )?;
    let approximation_shape = metadata.shape_ladder.last().unwrap().as_slice();
    archive.validate_array::<T, ndarray::Ix3>("approximation", Some(approximation_shape))?;
    for (level, &[n2, n1]) in metadata.options.directions.iter().enumerate() {
        for cone in 0..3 {
            for l1 in 0..n1 {
                for l2 in 0..n2 {
                    archive.validate_array::<T, ndarray::Ix3>(
                        &format!("detail_c{cone}_l{level}_l2_{l2}_l1_{l1}"),
                        Some(&metadata.shape_ladder[level]),
                    )?;
                }
            }
        }
    }
    let approximation: Array3<T> =
        archive.read_array("approximation", Some(approximation_shape))?;
    let block_count = metadata
        .options
        .directions
        .iter()
        .try_fold(0usize, |sum, &[a, b]| {
            a.checked_mul(b)
                .and_then(|n| n.checked_mul(3))
                .and_then(|n| sum.checked_add(n))
                .ok_or_else(|| Error::Overflow("serialized detail block count".into()))
        })?;
    let mut details = crate::shape::reserve(block_count, "serialized coefficient descriptors")?;
    for (level, &[n2, n1]) in metadata.options.directions.iter().enumerate() {
        for cone in 0..3 {
            for l1 in 0..n1 {
                for l2 in 0..n2 {
                    let data: Array3<T> = archive.read_array(
                        &format!("detail_c{cone}_l{level}_l2_{l2}_l1_{l1}"),
                        Some(&metadata.shape_ladder[level]),
                    )?;
                    details.push(DetailBlock {
                        cone,
                        level,
                        l2,
                        l1,
                        data,
                    });
                }
            }
        }
    }
    metadata.backend = "cpu".into();
    let coefficients = Coefficients {
        metadata,
        storage: CoefficientStorage::Cpu {
            approximation,
            details,
        },
    };
    coefficients.validate()?;
    Ok(coefficients)
}

pub fn save_calibration<T: Real + WritableElement>(
    path: &Path,
    calibration: &NoiseCalibration<T>,
    overwrite: bool,
) -> Result<()> {
    calibration.validate(&calibration.metadata)?;
    atomic_archive(path, overwrite, |archive| {
        let generator = if calibration.seed.is_some() && calibration.origin.contains(GENERATOR) {
            GENERATOR
        } else if calibration.origin.contains("unknown-historical") {
            "unknown-historical"
        } else {
            "supplied-tensor"
        };
        write_header(
            archive,
            &Header::Calibration {
                transform: calibration.metadata.clone(),
                noise_hash: calibration.noise_hash.clone(),
                origin: calibration.origin.clone(),
                seed: calibration.seed,
                stream: calibration.stream,
                algorithm_revision: CALIBRATION_REVISION.into(),
                generator: generator.into(),
            },
        )?;
        archive
            .add_array("lowpass_gain", &arr0(calibration.lowpass_gain))
            .map_err(serial)?;
        for (level, &[n2, n1]) in calibration.metadata.options.directions.iter().enumerate() {
            for cone in 0..3 {
                let mut values = Array2::zeros((n2, n1));
                for l1 in 0..n1 {
                    for l2 in 0..n2 {
                        values[[l2, l1]] = calibration.gain(cone, level, l2, l1)?;
                    }
                }
                archive
                    .add_array(format!("gain_c{cone}_l{level}"), &values)
                    .map_err(serial)?;
            }
        }
        Ok(())
    })
}
pub fn load_calibration<T: Real + ReadableElement>(path: &Path) -> Result<NoiseCalibration<T>> {
    let mut archive = NpzReader::new(File::open(path)?)?;
    let (metadata, noise_hash, origin, seed, stream) = match read_header(&mut archive)? {
        Header::Calibration {
            transform,
            noise_hash,
            origin,
            seed,
            stream,
            algorithm_revision,
            ..
        } => {
            if algorithm_revision != CALIBRATION_REVISION {
                return Err(Error::Metadata(
                    "unsupported calibration algorithm revision; regenerate calibration".into(),
                ));
            }
            (transform, noise_hash, origin, seed, stream)
        }
        _ => return Err(Error::Metadata("expected calibration archive".into())),
    };
    if metadata.dtype != T::DTYPE {
        return Err(Error::Metadata(
            "calibration precision does not match requested precision".into(),
        ));
    }
    archive.validate_array::<T, ndarray::Ix0>("lowpass_gain", Some(&[]))?;
    for (level, &[n2, n1]) in metadata.options.directions.iter().enumerate() {
        for cone in 0..3 {
            archive.validate_array::<T, ndarray::Ix2>(
                &format!("gain_c{cone}_l{level}"),
                Some(&[n2, n1]),
            )?;
        }
    }
    let lowpass: Array0<T> = archive.read_array("lowpass_gain", Some(&[]))?;
    let mut gains = Vec::new();
    for (level, &[n2, n1]) in metadata.options.directions.iter().enumerate() {
        for cone in 0..3 {
            let values: Array2<T> =
                archive.read_array(&format!("gain_c{cone}_l{level}"), Some(&[n2, n1]))?;
            gains.try_reserve(values.len()).map_err(serial)?;
            for l1 in 0..n1 {
                for l2 in 0..n2 {
                    gains.push(Gain {
                        cone,
                        level,
                        l2,
                        l1,
                        value: values[[l2, l1]],
                    });
                }
            }
        }
    }
    let calibration = NoiseCalibration {
        metadata,
        gains,
        lowpass_gain: lowpass[()],
        noise_hash,
        origin,
        seed,
        stream,
    };
    calibration.validate(&calibration.metadata)?;
    Ok(calibration)
}

pub fn cache_directory() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("SHEARLET3D_CACHE_DIR") {
        return Ok(PathBuf::from(path));
    }
    if let Some(path) = std::env::var_os("XDG_CACHE_HOME") {
        return Ok(PathBuf::from(path).join("shearlet3d"));
    }
    if cfg!(target_os = "windows") {
        if let Some(path) = std::env::var_os("LOCALAPPDATA") {
            return Ok(PathBuf::from(path).join("shearlet3d"));
        }
    }
    let home = std::env::var_os("HOME")
        .ok_or_else(|| Error::Cache("no user cache directory; set SHEARLET3D_CACHE_DIR".into()))?;
    Ok(PathBuf::from(home).join(if cfg!(target_os = "macos") {
        "Library/Caches/shearlet3d"
    } else {
        ".cache/shearlet3d"
    }))
}
pub fn calibration_cache_key<T: Real>(plan: &ShearletPlan<T>, seed: u64) -> Result<String> {
    let bytes = serde_json::to_vec(&(
        plan.metadata(),
        plan.calibration_identity(),
        seed,
        1u64,
        GENERATOR,
        CALIBRATION_REVISION,
    ))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}
pub fn cache_calibration<T: Real + ReadableElement + WritableElement>(
    plan: &mut ShearletPlan<T>,
    seed: u64,
    recalibrate: bool,
) -> Result<NoiseCalibration<T>> {
    let key = calibration_cache_key(plan, seed)?;
    let path = cache_directory()?.join(format!("calibration-{key}.npz"));
    let expected_origin = format!(
        "{GENERATOR};{CALIBRATION_REVISION};{}",
        plan.calibration_identity()
    );
    if path.exists() && !recalibrate {
        let calibration = load_calibration::<T>(&path).map_err(|error| {
            Error::Cache(format!(
                "{}: {error}; regenerate with --recalibrate",
                path.display()
            ))
        })?;
        calibration.validate(plan.metadata()).map_err(|error| {
            Error::Cache(format!(
                "{}: {error}; regenerate with --recalibrate",
                path.display()
            ))
        })?;
        if calibration.seed != Some(seed)
            || calibration.stream != Some(1)
            || calibration.origin != expected_origin
        {
            return Err(Error::Cache(format!(
                "{} has the wrong generator/seed/stream or numerical implementation; regenerate with --recalibrate",
                path.display()
            )));
        }
        return Ok(calibration);
    }
    let noise = normal_noise(plan.shape(), seed, 1)?;
    let mut calibration = plan.calibrate(noise.view())?;
    calibration.seed = Some(seed);
    calibration.stream = Some(1);
    calibration.origin = expected_origin;
    save_calibration(&path, &calibration, recalibrate)?;
    Ok(calibration)
}
