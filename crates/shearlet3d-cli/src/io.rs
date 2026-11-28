//! Native, dtype-preserving volume I/O. Logical axes are always row, column, frame.
use ndarray::{Array3, ArrayD, Ix3};
use ndarray_npy::WriteNpyExt;
use serde_json::{Value, json};
use shearlet3d_core::numpy_io::{NpyReader, NpzReader, NumericDtype};
use shearlet3d_core::{Error, Result};
use std::{
    fs::{File, OpenOptions},
    io::{BufReader, BufWriter, Read, Write},
    path::Path,
    process::Command,
};

#[derive(Debug)]
pub enum VolumeData {
    U8(Array3<u8>),
    U16(Array3<u16>),
    F32(Array3<f32>),
    F64(Array3<f64>),
    I8(Array3<i8>),
    I16(Array3<i16>),
    I32(Array3<i32>),
    U32(Array3<u32>),
    I64(Array3<i64>),
    U64(Array3<u64>),
}
macro_rules! volume_match {
    ($self:expr, $a:ident, $body:expr) => {
        match $self {
            VolumeData::U8($a) => $body,
            VolumeData::U16($a) => $body,
            VolumeData::F32($a) => $body,
            VolumeData::F64($a) => $body,
            VolumeData::I8($a) => $body,
            VolumeData::I16($a) => $body,
            VolumeData::I32($a) => $body,
            VolumeData::U32($a) => $body,
            VolumeData::I64($a) => $body,
            VolumeData::U64($a) => $body,
        }
    };
}
impl VolumeData {
    pub fn shape(&self) -> [usize; 3] {
        volume_match!(self, a, [a.shape()[0], a.shape()[1], a.shape()[2]])
    }
    pub fn to_f64(&self) -> Array3<f64> {
        volume_match!(self, a, a.mapv(|v| v as f64))
    }
    pub fn dtype(&self) -> &'static str {
        match self {
            Self::U8(_) => "uint8",
            Self::U16(_) => "uint16",
            Self::F32(_) => "float32",
            Self::F64(_) => "float64",
            Self::I8(_) => "int8",
            Self::I16(_) => "int16",
            Self::I32(_) => "int32",
            Self::U32(_) => "uint32",
            Self::I64(_) => "int64",
            Self::U64(_) => "uint64",
        }
    }
}
#[derive(Debug)]
pub struct Volume {
    pub data: VolumeData,
    pub frame_rate: Option<f64>,
    pub metadata: Value,
}
fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidInput(message.into())
}
fn serial(message: impl std::fmt::Display) -> Error {
    Error::Serialization(message.to_string())
}
fn shape3<T>(a: ArrayD<T>) -> Result<Array3<T>> {
    match a.ndim() {
        2 => {
            let axis = ndarray::Axis(2);
            Ok(a.insert_axis(axis)
                .into_dimensionality::<Ix3>()
                .map_err(serial)?)
        }
        3 => a.into_dimensionality::<Ix3>().map_err(serial),
        n => Err(invalid(format!(
            "expected a 2D image or [row,column,frame] array, got rank {n}; convert to a numeric NPY volume"
        ))),
    }
}
fn read_numpy(path: &Path, key: &str, npz: bool) -> Result<VolumeData> {
    let mut archive = if npz {
        Some(NpzReader::new(BufReader::new(File::open(path)?))?)
    } else {
        None
    };
    let mut standalone = if npz {
        None
    } else {
        Some(NpyReader::new(BufReader::new(File::open(path)?))?)
    };
    let info = if let Some(reader) = archive.as_mut() {
        let names = reader.names()?;
        if !names
            .iter()
            .any(|n| n == key.strip_suffix(".npy").unwrap_or(key))
        {
            return Err(invalid(format!(
                "NPZ key {key:?} not found; available keys: {}",
                names.join(", ")
            )));
        }
        reader.info(key)?
    } else {
        standalone.as_ref().unwrap().info().clone()
    };
    if !(2..=3).contains(&info.shape.len()) || info.shape.contains(&0) {
        return Err(invalid(format!(
            "expected a nonempty 2D image or [row,column,frame] array, got shape {:?}",
            info.shape
        )));
    }
    macro_rules! load_type {
        ($t:ty,$v:ident) => {{
            let a: ArrayD<$t> = if let Some(reader) = archive.as_mut() {
                reader.read_array(key, None)?
            } else {
                standalone.take().unwrap().read_array(None)?
            };
            let a = shape3(a)?;
            let a = if a.is_standard_layout() {
                a
            } else {
                let bytes =
                    shearlet3d_core::error::checked_bytes(a.len(), std::mem::size_of::<$t>())?;
                let available = shearlet3d_core::error::effective_host_limit(None);
                shearlet3d_core::error::check_memory(
                    bytes,
                    available,
                    "NPY C-order normalization",
                )?;
                let mut values = Vec::new();
                values
                    .try_reserve_exact(a.len())
                    .map_err(|_| Error::Memory {
                        required: bytes,
                        available: available.unwrap_or(0),
                        context: "NPY C-order normalization".into(),
                    })?;
                values.extend(a.iter().copied());
                Array3::from_shape_vec(a.raw_dim(), values).map_err(serial)?
            };
            Ok(VolumeData::$v(a))
        }};
    }
    match info.dtype {
        NumericDtype::U8 => load_type!(u8, U8),
        NumericDtype::U16 => load_type!(u16, U16),
        NumericDtype::F32 => load_type!(f32, F32),
        NumericDtype::F64 => load_type!(f64, F64),
        NumericDtype::I8 => load_type!(i8, I8),
        NumericDtype::I16 => load_type!(i16, I16),
        NumericDtype::I32 => load_type!(i32, I32),
        NumericDtype::U32 => load_type!(u32, U32),
        NumericDtype::I64 => load_type!(i64, I64),
        NumericDtype::U64 => load_type!(u64, U64),
    }
}
fn read_mat(path: &Path, key: &str) -> Result<VolumeData> {
    let mat=matfile::MatFile::parse(File::open(path)?).map_err(|e|invalid(format!("unsupported/malformed MAT v5 input: {e}; MAT v7.3/HDF5, objects, cells and sparse arrays must be converted to numeric NPY")))?;
    let a = mat.find_by_name(key).ok_or_else(|| {
        invalid(format!(
            "MAT key {key:?} not found; available numeric keys: {}",
            mat.arrays()
                .iter()
                .map(|a| a.name())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    })?;
    let dims = a.size();
    if !(2..=3).contains(&dims.len()) || dims.iter().any(|&v| v == 0) {
        return Err(invalid(format!(
            "MAT {key:?} must have nonempty rank 2 or 3, got {dims:?}; convert to NPY"
        )));
    }
    let shape = [dims[0], dims[1], *dims.get(2).unwrap_or(&1)];
    macro_rules! mat_variant {
        ($real:ident,$imag:ident,$v:ident) => {{
            if $imag.is_some() {
                return Err(invalid(
                    "complex MAT spatial input is unsupported; convert to real numeric NPY",
                ));
            }
            let out =
                Array3::from_shape_fn(shape, |(r, c, t)| $real[r + shape[0] * (c + shape[1] * t)]);
            VolumeData::$v(out)
        }};
    }
    use matfile::NumericData::*;
    Ok(match a.data() {
        UInt8 { real, imag } => mat_variant!(real, imag, U8),
        UInt16 { real, imag } => mat_variant!(real, imag, U16),
        Single { real, imag } => mat_variant!(real, imag, F32),
        Double { real, imag } => mat_variant!(real, imag, F64),
        Int8 { real, imag } => mat_variant!(real, imag, I8),
        Int16 { real, imag } => mat_variant!(real, imag, I16),
        Int32 { real, imag } => mat_variant!(real, imag, I32),
        UInt32 { real, imag } => mat_variant!(real, imag, U32),
        Int64 { real, imag } => mat_variant!(real, imag, I64),
        UInt64 { real, imag } => mat_variant!(real, imag, U64),
    })
}
const LUMA: [f64; 3] = [0.298936021293775, 0.587043074451121, 0.114020904255103];
fn read_tiff(path: &Path, rgb: &str) -> Result<VolumeData> {
    use tiff::{
        ColorType,
        decoder::{Decoder, DecodingResult},
    };
    let mut dec = Decoder::new(BufReader::new(File::open(path)?)).map_err(serial)?;
    let mut pages = Vec::new();
    let mut dims = None;
    let mut kind = None;
    loop {
        let (w, h) = dec.dimensions().map_err(serial)?;
        if w == 0 || h == 0 {
            return Err(invalid("TIFF contains an empty page"));
        }
        if dims.is_some_and(|d| d != (w, h)) {
            return Err(invalid("TIFF pages have inconsistent dimensions"));
        }
        dims = Some((w, h));
        let color = dec.colortype().map_err(serial)?;
        let channels = match color {
            ColorType::Gray(_) => 1,
            ColorType::RGB(_) if rgb == "luma" => 3,
            ColorType::RGB(_) => {
                return Err(invalid(
                    "RGB TIFF requires explicit rgb=\"luma\" / --rgb luma",
                ));
            }
            _ => {
                return Err(invalid(format!(
                    "unsupported TIFF color format {color:?}; convert to grayscale numeric NPY"
                )));
            }
        };
        let raw = dec.read_image().map_err(serial)?;
        let page = match raw {
            DecodingResult::U8(v) => {
                let v = page_luma(v, w, h, channels, |x| x.round() as u8)?;
                VolumeData::U8(
                    Array3::from_shape_vec((h as usize, w as usize, 1), v).map_err(serial)?,
                )
            }
            DecodingResult::U16(v) => {
                let v = page_luma(v, w, h, channels, |x| x.round() as u16)?;
                VolumeData::U16(
                    Array3::from_shape_vec((h as usize, w as usize, 1), v).map_err(serial)?,
                )
            }
            DecodingResult::F32(v) => {
                let v = page_luma(v, w, h, channels, |x| x as f32)?;
                VolumeData::F32(
                    Array3::from_shape_vec((h as usize, w as usize, 1), v).map_err(serial)?,
                )
            }
            DecodingResult::F64(v) => {
                let v = page_luma(v, w, h, channels, |x| x)?;
                VolumeData::F64(
                    Array3::from_shape_vec((h as usize, w as usize, 1), v).map_err(serial)?,
                )
            }
            _ => {
                return Err(invalid(
                    "unsupported TIFF sample format; supported samples are uint8, uint16, float32 and float64; convert to numeric NPY",
                ));
            }
        };
        if kind.is_some_and(|k| k != page.dtype()) {
            return Err(invalid("TIFF pages have inconsistent sample formats"));
        }
        kind = Some(page.dtype());
        pages.push(page);
        if !dec.more_images() {
            break;
        }
        dec.next_image().map_err(serial)?;
    }
    let (w, h) = dims.ok_or_else(|| invalid("TIFF has no pages"))?;
    macro_rules! stack {
        ($v:ident,$t:ty) => {{
            let mut out = Array3::<$t>::zeros((h as usize, w as usize, pages.len()));
            for (t, p) in pages.into_iter().enumerate() {
                if let VolumeData::$v(a) = p {
                    out.index_axis_mut(ndarray::Axis(2), t)
                        .assign(&a.index_axis(ndarray::Axis(2), 0));
                }
            }
            VolumeData::$v(out)
        }};
    }
    Ok(match kind.unwrap_or("") {
        "uint8" => stack!(U8, u8),
        "uint16" => stack!(U16, u16),
        "float32" => stack!(F32, f32),
        "float64" => stack!(F64, f64),
        _ => unreachable!(),
    })
}
fn page_luma<T: Copy + Into<f64>>(
    v: Vec<T>,
    w: u32,
    h: u32,
    channels: usize,
    convert: impl Fn(f64) -> T,
) -> Result<Vec<T>> {
    let count = (w as usize)
        .checked_mul(h as usize)
        .and_then(|n| n.checked_mul(channels))
        .ok_or_else(|| Error::Overflow("TIFF page sample count".into()))?;
    if v.len() != count {
        return Err(invalid("TIFF decoder returned inconsistent sample count"));
    }
    if channels == 1 {
        return Ok(v);
    }
    Ok(v.chunks_exact(3)
        .map(|p| convert(LUMA[0] * p[0].into() + LUMA[1] * p[1].into() + LUMA[2] * p[2].into()))
        .collect())
}
fn media_output(program: &str, args: &[&std::ffi::OsStr]) -> Result<std::process::Output> {
    let out=Command::new(program).args(args).output().map_err(|e|Error::Io(std::io::Error::new(e.kind(),format!("{program} required only for encoded video I/O; install a user-provided executable on PATH: {e}"))))?;
    if !out.status.success() {
        return Err(invalid(format!(
            "{program} failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        )));
    }
    Ok(out)
}
fn read_video(path: &Path, rgb: &str) -> Result<(VolumeData, Option<f64>, Value)> {
    use std::ffi::OsStr;
    if rgb != "luma" {
        return Err(invalid(
            "encoded RGB video requires explicit --rgb luma / rgb=\"luma\"",
        ));
    }
    let probe = media_output(
        "ffprobe",
        &[
            OsStr::new("-v"),
            OsStr::new("error"),
            OsStr::new("-select_streams"),
            OsStr::new("v:0"),
            OsStr::new("-show_entries"),
            OsStr::new("stream=width,height,pix_fmt,avg_frame_rate,bits_per_raw_sample,nb_frames"),
            OsStr::new("-of"),
            OsStr::new("json"),
            path.as_os_str(),
        ],
    )?;
    let meta: Value = serde_json::from_slice(&probe.stdout).map_err(serial)?;
    let s = meta["streams"]
        .as_array()
        .and_then(|a| a.first())
        .ok_or_else(|| invalid("video has no decodable video stream"))?;
    let w = s["width"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| invalid("video width missing/overflowed"))?;
    let h = s["height"]
        .as_u64()
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| invalid("video height missing/overflowed"))?;
    let bits = s["bits_per_raw_sample"]
        .as_str()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(8);
    let pixel = s["pix_fmt"].as_str().unwrap_or("");
    if pixel.contains("f64") {
        return Err(invalid(
            "float64 encoded video has no lossless ffmpeg raw pixel format; convert to a float64 numeric NPY volume",
        ));
    }
    let floating = pixel.contains("f32");
    let high = bits > 8
        || ["10", "12", "14", "16", "rgb48", "bgr48", "rgba64", "bgra64"]
            .iter()
            .any(|v| pixel.contains(v));
    let fmt = if floating {
        "gbrpf32le"
    } else if high {
        "rgb48le"
    } else {
        "rgb24"
    };
    let output = media_output(
        "ffmpeg",
        &[
            OsStr::new("-v"),
            OsStr::new("error"),
            OsStr::new("-i"),
            path.as_os_str(),
            OsStr::new("-map"),
            OsStr::new("0:v:0"),
            OsStr::new("-vsync"),
            OsStr::new("0"),
            OsStr::new("-f"),
            OsStr::new("rawvideo"),
            OsStr::new("-pix_fmt"),
            OsStr::new(fmt),
            OsStr::new("pipe:1"),
        ],
    )?;
    let stride = w
        .checked_mul(h)
        .and_then(|n| {
            n.checked_mul(if floating {
                12
            } else if high {
                6
            } else {
                3
            })
        })
        .filter(|&n| n > 0)
        .ok_or_else(|| Error::Overflow("video frame size".into()))?;
    if output.stdout.is_empty() || output.stdout.len() % stride != 0 {
        return Err(invalid("video decoder produced an empty or partial frame"));
    }
    let frames = output.stdout.len() / stride;
    if let Some(expected) = s["nb_frames"]
        .as_str()
        .and_then(|v| v.parse::<usize>().ok())
    {
        if expected != frames {
            return Err(invalid(format!(
                "decoded {frames} frames but container declares {expected}; refusing silent frame loss"
            )));
        }
    }
    let data = if floating {
        let plane = w * h * 4;
        VolumeData::F32(Array3::from_shape_fn((h, w, frames), |(r, c, t)| {
            let i = t * stride + (r * w + c) * 4;
            let sample = |plane_index: usize| {
                let p = &output.stdout[i + plane_index * plane..i + plane_index * plane + 4];
                f32::from_le_bytes([p[0], p[1], p[2], p[3]]) as f64
            };
            (LUMA[0] * sample(2) + LUMA[1] * sample(0) + LUMA[2] * sample(1)) as f32
        }))
    } else if high {
        VolumeData::U16(Array3::from_shape_fn((h, w, frames), |(r, c, t)| {
            let i = t * stride + (r * w + c) * 6;
            let p = &output.stdout[i..i + 6];
            (LUMA[0] * u16::from_le_bytes([p[0], p[1]]) as f64
                + LUMA[1] * u16::from_le_bytes([p[2], p[3]]) as f64
                + LUMA[2] * u16::from_le_bytes([p[4], p[5]]) as f64)
                .round() as u16
        }))
    } else {
        VolumeData::U8(Array3::from_shape_fn((h, w, frames), |(r, c, t)| {
            let i = t * stride + (r * w + c) * 3;
            let p = &output.stdout[i..i + 3];
            (LUMA[0] * p[0] as f64 + LUMA[1] * p[1] as f64 + LUMA[2] * p[2] as f64).round() as u8
        }))
    };
    let fps = s["avg_frame_rate"]
        .as_str()
        .and_then(|v| v.split_once('/'))
        .and_then(|(a, b)| Some(a.parse::<f64>().ok()? / b.parse::<f64>().ok()?))
        .filter(|v| v.is_finite() && *v > 0.0);
    Ok((
        data,
        fps,
        json!({"decoder":"user-installed ffmpeg","probe":meta,"decoded_frames":frames,"decoded_pixel_format":fmt,"luma_weights":LUMA,"integer_rounding":if floating{None}else{Some("nearest, half away from zero")}}),
    ))
}
pub fn read_volume(path: &Path, key: &str, rgb: &str) -> Result<Volume> {
    if rgb != "error" && rgb != "luma" {
        return Err(invalid("rgb must be error or luma"));
    }
    let ext = path
        .extension()
        .and_then(|v| v.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let (data, mut frame_rate, mut extra) = match ext.as_str() {
        "npy" => (read_numpy(path, key, false)?, None, json!({})),
        "npz" => (read_numpy(path, key, true)?, None, json!({"key":key})),
        "mat" => (
            read_mat(path, key)?,
            None,
            json!({"key":key,"mat_layout":"column-major input converted to logical C-order"}),
        ),
        "tif" | "tiff" => (read_tiff(path, rgb)?, None, json!({"rgb":rgb})),
        "avi" | "mp4" | "mov" | "mkv" | "webm" | "mpeg" | "mpg" | "m4v" => read_video(path, rgb)?,
        _ => {
            return Err(invalid(format!(
                "unsupported volume extension {ext:?}; supported: MAT v5, NPY, NPZ, TIFF/BigTIFF, or explicit RGB encoded video; convert to numeric NPY"
            )));
        }
    };
    if data.shape().contains(&0) {
        return Err(invalid("volume axes must be nonempty"));
    }
    if ext == "npy" {
        let mut name = path.as_os_str().to_os_string();
        name.push(".json");
        let sidecar = std::path::PathBuf::from(name);
        if sidecar.exists() {
            let saved: Value = serde_json::from_reader(BufReader::new(File::open(&sidecar)?))
                .map_err(|e| {
                    invalid(format!(
                        "native NPY sidecar {} is invalid: {e}",
                        sidecar.display()
                    ))
                })?;
            if let Some(shape) = saved.pointer("/transform/original_shape") {
                let shape: Vec<usize> = serde_json::from_value(shape.clone()).map_err(serial)?;
                if shape.as_slice() != data.shape() {
                    return Err(Error::Metadata(
                        "NPY sidecar shape differs from numeric volume".into(),
                    ));
                }
            }
            frame_rate = saved
                .get("frame_rate")
                .or_else(|| saved.pointer("/source/frame_rate"))
                .and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v > 0.0);
            extra["saved_metadata"] = saved;
        }
    }
    let metadata = json!({"source":path.to_string_lossy(),"format":ext,"axis_order":["row","column","frame"],"shape":data.shape(),"dtype":data.dtype(),"frame_rate":frame_rate,"details":extra});
    Ok(Volume {
        data,
        frame_rate,
        metadata,
    })
}
pub fn open_output(path: &Path, overwrite: bool) -> Result<File> {
    Ok(OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(overwrite)
        .create_new(!overwrite)
        .open(path)
        .map_err(|e| {
            Error::Io(std::io::Error::new(
                e.kind(),
                format!(
                    "{}: {e}; use --overwrite only when replacement is intended",
                    path.display()
                ),
            ))
        })?)
}
pub fn ensure_outputs(paths: &[&Path], overwrite: bool) -> Result<()> {
    for path in paths {
        if path.exists() && !overwrite {
            return Err(invalid(format!(
                "output exists: {}; use --overwrite",
                path.display()
            )));
        }
    }
    Ok(())
}
pub fn write_npy<T: ndarray_npy::WritableElement>(
    path: &Path,
    data: &Array3<T>,
    overwrite: bool,
) -> Result<()> {
    data.write_npy(BufWriter::new(open_output(path, overwrite)?))
        .map_err(serial)
}
pub fn write_json(path: &Path, value: &Value, overwrite: bool) -> Result<()> {
    let mut writer = BufWriter::new(open_output(path, overwrite)?);
    serde_json::to_writer_pretty(&mut writer, value).map_err(serial)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}
pub fn file_sha256(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut reader = BufReader::new(File::open(path)?);
    let mut hash = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}
