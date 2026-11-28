//! One native command parser/engine shared by the standalone binary and Python.
//!
//! Inputs accept a positional path or `--input`; all outputs require `--output`.
//! Existing files are never replaced unless `--overwrite` is explicit. Inverse
//! defaults come from the coefficient archive, not current transform defaults.
//! Denoise/benchmark PSNR and SNR require a clean `--reference` and use raw
//! floating samples. `demo` needs no media programs; encoded video alone calls
//! user-installed ffprobe/ffmpeg and requires `--rgb luma`.
pub mod demo;
pub mod io;
pub mod report;
use clap::{Args, Parser, Subcommand};
use ndarray::{Array1, Array2, Array3};
use ndarray_npy::{NpzWriter, ReadableElement, WritableElement};
use serde_json::{Value, json};
use shearlet3d_core::numpy_io::NpzReader;
use shearlet3d_core::{
    Backend, Error, ExecutionOptions, FilterKind, NoiseCalibration, Real, Result, ShearletPlan,
    TransformOptions,
};
use shearlet3d_core::{denoise, noise, serialization};
use std::{
    fs::File,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Parser)]
#[command(
    name = "shearlet3d",
    version,
    about = "3-D shearlet transform and video/volume denoising",
    after_help = "Try it:  shearlet3d demo --output results/demo\nHelp on one command:  shearlet3d <COMMAND> --help"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    /// Show the shape, type and metadata of a volume or coefficient file
    Inspect(Input),
    /// Compute all shearlet coefficients of a volume and save them (.npz)
    Transform(Transform),
    /// Rebuild a volume from saved coefficients
    Inverse(Inverse),
    /// Measure and save the per-band noise gains used for denoising
    Calibrate(Calibrate),
    /// Denoise a video or volume by shearlet thresholding
    Denoise(Denoise),
    /// Denoise a built-in synthetic video and write a visual report
    Demo(Demo),
    /// Time denoising on a volume, optionally scoring it against a clean reference
    Benchmark(Benchmark),
    /// Build PNG/GIF/HTML comparison figures from saved volumes
    Report(Report),
    /// Report the CPU, memory and GPU/CUDA setup shearlet3d sees
    Diagnostics(Diagnostics),
    #[command(hide = true)]
    ValidateCase(ValidateCase),
}
#[derive(Args, Clone, Default)]
struct PlanArgs {
    /// Number of detail levels (default 3)
    #[arg(long)]
    levels: Option<usize>,
    /// Directions per cone for each level, finest first, e.g. 8,6,4 or 8x8,6x6,4x4 (default)
    #[arg(long)]
    directions: Option<String>,
    /// Directional filter support per level, e.g. 24 (default)
    #[arg(long)]
    filter_size: Option<String>,
    /// Directional filter construction: weighted (default), inclusive or characteristic
    #[arg(long)]
    filter_kind: Option<String>,
    /// Pyramid downsampling mode (default 1.5, as in the original code)
    #[arg(long)]
    pyramid_mode: Option<f64>,
    /// Where to compute: cpu (default) or cuda:0
    #[arg(long)]
    backend: Option<String>,
    /// Floating-point precision: f64 (default) or f32
    #[arg(long, alias = "dtype")]
    precision: Option<String>,
    /// Number of CPU threads (default: all, up to 16)
    #[arg(long)]
    threads: Option<usize>,
    /// Cap on host memory use, in bytes
    #[arg(long)]
    memory_limit_bytes: Option<usize>,
    /// Cap on GPU memory use, in bytes
    #[arg(long)]
    gpu_memory_limit_bytes: Option<usize>,
    /// Extra directory to search for CUDA libraries (repeatable)
    #[arg(long)]
    cuda_library_path: Vec<PathBuf>,
}
#[derive(Args, Clone)]
struct Input {
    /// Input file (same as the positional INPUT)
    #[arg(short, long, conflicts_with = "positional_input")]
    input: Option<PathBuf>,
    /// Volume [row, column, frame]: .npy, .npz, .mat, .tif, or a video file if FFmpeg is installed
    #[arg(index = 1, value_name = "INPUT", required_unless_present = "input")]
    positional_input: Option<PathBuf>,
    /// Array name inside .npz or .mat files
    #[arg(long, default_value = "X")]
    key: String,
    /// Colour input: "error" refuses it, "luma" converts it to grey
    #[arg(long, default_value = "error")]
    rgb: String,
}
impl Input {
    fn path(&self) -> Result<&Path> {
        self.input
            .as_deref()
            .or(self.positional_input.as_deref())
            .ok_or_else(|| invalid("an input path is required"))
    }
}
#[derive(Args)]
struct Transform {
    #[command(flatten)]
    input: Input,
    #[arg(short, long)]
    output: PathBuf,
    #[command(flatten)]
    plan: PlanArgs,
    #[arg(long)]
    overwrite: bool,
}
#[derive(Args)]
struct Inverse {
    #[arg(short, long, conflicts_with = "positional_input")]
    input: Option<PathBuf>,
    #[arg(index = 1, value_name = "INPUT", required_unless_present = "input")]
    positional_input: Option<PathBuf>,
    #[arg(short, long)]
    output: PathBuf,
    #[command(flatten)]
    plan: PlanArgs,
    #[arg(long)]
    overwrite: bool,
}
impl Inverse {
    fn path(&self) -> Result<&Path> {
        self.input
            .as_deref()
            .or(self.positional_input.as_deref())
            .ok_or_else(|| invalid("a coefficient input path is required"))
    }
}
#[derive(Args)]
struct Calibrate {
    #[arg(long)]
    input: Option<PathBuf>,
    #[arg(long, default_value = "X")]
    key: String,
    #[arg(long)]
    shape: Option<String>,
    #[arg(long, default_value_t = 0)]
    seed: u64,
    #[arg(short, long)]
    output: PathBuf,
    #[command(flatten)]
    plan: PlanArgs,
    #[arg(long)]
    overwrite: bool,
}
#[derive(Args)]
struct Denoise {
    #[command(flatten)]
    input: Input,
    /// Where to write the denoised volume (.npy); metadata goes to <OUTPUT>.json
    #[arg(short, long)]
    output: PathBuf,
    /// Noise standard deviation in data units (e.g. 30 for 0-255 data); estimated if omitted
    #[arg(long)]
    sigma: Option<f64>,
    /// Threshold multipliers k per level, finest first (default 3.3,3,3)
    #[arg(long)]
    multipliers: Option<String>,
    /// Calibration file from `shearlet3d calibrate` (default: computed once and cached)
    #[arg(long)]
    calibration: Option<PathBuf>,
    /// Clean version of the input; if given, PSNR/SNR are reported
    #[arg(long)]
    reference: Option<PathBuf>,
    /// Peak value used for PSNR
    #[arg(long, default_value_t = 255.0)]
    data_range: f64,
    /// Seed for the calibration noise
    #[arg(long, default_value_t = 0)]
    calibration_seed: u64,
    /// Recompute the calibration instead of using the cache
    #[arg(long)]
    recalibrate: bool,
    #[command(flatten)]
    plan: PlanArgs,
    /// Replace existing output files
    #[arg(long)]
    overwrite: bool,
    /// Print the full metadata as JSON instead of a short summary
    #[arg(long)]
    json: bool,
}
#[derive(Args)]
struct Demo {
    /// Directory for the report, GIF, arrays and metrics.json
    #[arg(short, long)]
    output: PathBuf,
    /// Size of the synthetic video: rows,columns,frames
    #[arg(long, default_value = "96,96,48")]
    shape: String,
    /// Noise standard deviation on the 0-255 scale
    #[arg(long, default_value_t = 30.0)]
    sigma: f64,
    /// Seed for the added noise
    #[arg(long, default_value_t = 0)]
    seed: u64,
    /// Seed for the calibration noise
    #[arg(long, default_value_t = 0)]
    calibration_seed: u64,
    /// Recompute the calibration instead of using the cache
    #[arg(long)]
    recalibrate: bool,
    /// Threshold multipliers k per level, finest first (default 3.3,3,3)
    #[arg(long)]
    multipliers: Option<String>,
    #[command(flatten)]
    plan: PlanArgs,
    /// Replace existing output files
    #[arg(long)]
    overwrite: bool,
    /// Print the full metrics as JSON instead of a short summary
    #[arg(long)]
    json: bool,
}
#[derive(Args)]
struct Benchmark {
    #[command(flatten)]
    input: Input,
    #[arg(short, long)]
    output: PathBuf,
    #[arg(long)]
    reference: Option<PathBuf>,
    #[arg(long)]
    sigma: Option<f64>,
    #[arg(long)]
    calibration: Option<PathBuf>,
    #[arg(long)]
    multipliers: Option<String>,
    #[arg(long, default_value_t = 0)]
    calibration_seed: u64,
    #[arg(long)]
    recalibrate: bool,
    #[arg(long, default_value_t = 255.0)]
    data_range: f64,
    #[arg(long, default_value_t = 3)]
    warm_repeats: usize,
    #[command(flatten)]
    plan: PlanArgs,
    #[arg(long)]
    overwrite: bool,
}
#[derive(Args)]
struct Report {
    #[arg(short, long)]
    input: PathBuf,
    #[arg(short, long)]
    output: Option<PathBuf>,
    #[arg(long)]
    clean: Option<PathBuf>,
    #[arg(long)]
    noisy: Option<PathBuf>,
    #[arg(long)]
    denoised: Option<PathBuf>,
    #[arg(long)]
    reference: Option<PathBuf>,
    #[arg(long, default_value_t = 255.0)]
    data_range: f64,
    #[arg(long)]
    fps: Option<f64>,
    #[arg(long, default_value = "Native shearlet3d report")]
    label: String,
    #[arg(long)]
    overwrite: bool,
}
#[derive(Args)]
struct Diagnostics {
    #[arg(long)]
    json: bool,
    #[arg(long)]
    memory_limit_bytes: Option<usize>,
    #[arg(long)]
    gpu_memory_limit_bytes: Option<usize>,
}
#[derive(Args)]
struct ValidateCase {
    #[arg(short, long)]
    input: PathBuf,
    #[arg(short, long)]
    output: PathBuf,
    #[arg(long,value_parser=["repository-cached","recalibrated"])]
    protocol: String,
    #[arg(long)]
    sigma: f64,
    #[arg(long, default_value_t = 3)]
    warm_repeats: usize,
    #[arg(long)]
    multipliers: Option<String>,
    #[command(flatten)]
    plan: PlanArgs,
    #[arg(long)]
    overwrite: bool,
}
fn invalid(s: impl Into<String>) -> Error {
    Error::InvalidInput(s.into())
}
fn serial(e: impl std::fmt::Display) -> Error {
    Error::Serialization(e.to_string())
}
fn numbers<T: std::str::FromStr>(s: &str, name: &str) -> Result<Vec<T>> {
    s.split(',')
        .map(|v| {
            v.trim()
                .parse::<T>()
                .map_err(|_| invalid(format!("invalid {name} item {v:?}")))
        })
        .collect()
}
fn parse_shape(s: &str) -> Result<[usize; 3]> {
    let v = numbers::<usize>(s, "shape")?;
    if v.len() != 3 || v.contains(&0) {
        return Err(invalid(
            "shape must be three nonzero comma-separated axis lengths",
        ));
    }
    Ok([v[0], v[1], v[2]])
}
fn precision(p: &PlanArgs) -> Result<&str> {
    match p.precision.as_deref().unwrap_or("float64") {
        "float64" | "f64" => Ok("float64"),
        "float32" | "f32" => Ok("float32"),
        v => Err(invalid(format!(
            "precision must be float32 or float64, not {v:?}"
        ))),
    }
}
fn options(p: &PlanArgs, saved: Option<&TransformOptions>) -> Result<TransformOptions> {
    let kind = p
        .filter_kind
        .as_deref()
        .unwrap_or("weighted")
        .parse::<FilterKind>()?;
    let levels = p.levels.unwrap_or(3);
    let explicit_directions = p
        .directions
        .as_ref()
        .map(|v| {
            v.split(',')
                .map(|item| {
                    if let Some((a, b)) = item.trim().split_once('x') {
                        Ok([
                            a.parse()
                                .map_err(|_| invalid("invalid l2xl1 direction count"))?,
                            b.parse()
                                .map_err(|_| invalid("invalid l2xl1 direction count"))?,
                        ])
                    } else {
                        let n = item.trim().parse().map_err(|_| {
                            invalid(
                                "directions must be comma-separated square counts or l2xl1 pairs",
                            )
                        })?;
                        Ok([n, n])
                    }
                })
                .collect::<Result<Vec<_>>>()
        })
        .transpose()?;
    let mut o = if let Some(s) = saved {
        s.clone()
    } else if let Some(directions) = explicit_directions.as_ref() {
        if levels == 0 || directions.len() != levels {
            return Err(invalid(
                "directions must have exactly one pair per positive level",
            ));
        }
        let support = match kind {
            FilterKind::Weighted => 24,
            FilterKind::Inclusive => 25,
            FilterKind::Characteristic => 8,
        };
        TransformOptions {
            levels,
            directions: Vec::new(),
            filter_sizes: vec![support; levels],
            filter_kind: kind,
            pyramid_mode: 1.5,
        }
    } else {
        TransformOptions::for_levels(levels, kind)?
    };
    if let Some(levels) = p.levels {
        o.levels = levels;
    }
    if let Some(v) = &p.filter_kind {
        o.filter_kind = v.parse()?;
    }
    if let Some(v) = p.pyramid_mode {
        o.pyramid_mode = v;
    }
    if let Some(directions) = explicit_directions {
        o.directions = directions;
    }
    if let Some(v) = &p.filter_size {
        let sizes = numbers::<usize>(v, "filter-size")?;
        o.filter_sizes = if sizes.len() == 1 {
            vec![sizes[0]; o.levels]
        } else {
            sizes
        };
    }
    o.validate()?;
    if saved.is_some_and(|s| s != &o) {
        return Err(Error::Metadata("explicit inverse plan overrides differ from saved mathematical metadata; omit overrides or use the exact saved values".into()));
    }
    Ok(o)
}
fn execution(p: &PlanArgs) -> Result<ExecutionOptions> {
    if !p.cuda_library_path.is_empty() {
        configure_cuda_paths(&p.cuda_library_path)?;
    }
    Ok(ExecutionOptions {
        backend: p.backend.as_deref().unwrap_or("cpu").parse::<Backend>()?,
        threads: p.threads,
        memory_limit_bytes: p.memory_limit_bytes,
        gpu_memory_limit_bytes: p.gpu_memory_limit_bytes,
    })
}
fn configure_cuda_paths(paths: &[PathBuf]) -> Result<()> {
    #[cfg(cuda_backend)]
    {
        shearlet3d_core::backend::cuda::configure_library_paths(paths)
    }
    #[cfg(not(cuda_backend))]
    {
        let _ = paths;
        Err(Error::Backend("--cuda-library-path requires a CUDA-enabled shearlet3d build; CPU use requires no NVIDIA libraries".into()))
    }
}
fn sidecar(p: &Path) -> PathBuf {
    let mut name = p.as_os_str().to_os_string();
    name.push(".json");
    PathBuf::from(name)
}
fn volume(i: &Input) -> Result<io::Volume> {
    io::read_volume(i.path()?, &i.key, &i.rgb)
}
fn print_json(v: &Value) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(v).map_err(serial)?);
    Ok(())
}
fn multipliers<T: Real>(p: Option<&str>, levels: usize) -> Result<Vec<T>> {
    let v = if let Some(s) = p {
        numbers::<f64>(s, "multiplier")?
    } else {
        return Ok(denoise::default_multipliers(levels));
    };
    if v.len() != levels || v.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(invalid(
            "multipliers require one finite nonnegative value per level",
        ));
    }
    Ok(v.into_iter().map(|v| T::from_f64(v).unwrap()).collect())
}
fn cast_volume<T: Real>(v: &io::Volume) -> Array3<T> {
    macro_rules! cv {
        ($a:expr) => {
            $a.mapv(|v| T::from_f64(v as f64).unwrap())
        };
    }
    match &v.data {
        io::VolumeData::U8(a) => cv!(a),
        io::VolumeData::U16(a) => cv!(a),
        io::VolumeData::F32(a) => cv!(a),
        io::VolumeData::F64(a) => cv!(a),
        io::VolumeData::I8(a) => cv!(a),
        io::VolumeData::I16(a) => cv!(a),
        io::VolumeData::I32(a) => cv!(a),
        io::VolumeData::U32(a) => cv!(a),
        io::VolumeData::I64(a) => cv!(a),
        io::VolumeData::U64(a) => cv!(a),
    }
}
fn f64_array<T: Real>(v: &Array3<T>) -> Array3<f64> {
    v.mapv(|v| v.to_f64().unwrap())
}
fn sigma_value<T: Real>(x: &Array3<T>, given: Option<f64>, exec: &ExecutionOptions) -> Result<T> {
    if let Some(s) = given {
        if !s.is_finite() || s < 0.0 {
            return Err(invalid("sigma must be finite and nonnegative"));
        }
        Ok(T::from_f64(s).unwrap())
    } else {
        noise::estimate_sigma_with_execution(x.view().into_dyn(), exec)
    }
}
fn load_calibration<T: Real + ReadableElement + WritableElement>(
    plan: &mut ShearletPlan<T>,
    path: Option<&Path>,
    seed: u64,
    recalibrate: bool,
) -> Result<NoiseCalibration<T>> {
    if let Some(path) = path {
        serialization::load_calibration(path)
    } else {
        serialization::cache_calibration(plan, seed, recalibrate)
    }
}
pub fn run_cli(args: Vec<String>) -> i32 {
    let cli = match Cli::try_parse_from(args) {
        Ok(c) => c,
        Err(e) => {
            let code = e.exit_code();
            let _ = e.print();
            return code;
        }
    };
    match execute(cli) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("shearlet3d: {e}");
            1
        }
    }
}
pub fn run(args: Vec<String>) -> Result<()> {
    let cli = Cli::try_parse_from(args).map_err(|e| invalid(e.to_string()))?;
    execute(cli)
}
fn execute(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Inspect(i) => inspect(i),
        Command::Transform(a) => dispatch_transform(a),
        Command::Inverse(a) => inverse(a),
        Command::Calibrate(a) => {
            if precision(&a.plan)? == "float32" {
                calibrate::<f32>(a)
            } else {
                calibrate::<f64>(a)
            }
        }
        Command::Denoise(a) => {
            if precision(&a.plan)? == "float32" {
                denoise_command::<f32>(a)
            } else {
                denoise_command::<f64>(a)
            }
        }
        Command::Demo(a) => {
            if precision(&a.plan)? == "float32" {
                demo_command::<f32>(a)
            } else {
                demo_command::<f64>(a)
            }
        }
        Command::Benchmark(a) => {
            if precision(&a.plan)? == "float32" {
                benchmark::<f32>(a)
            } else {
                benchmark::<f64>(a)
            }
        }
        Command::Report(a) => report_command(a),
        Command::Diagnostics(a) => diagnostics(a),
        Command::ValidateCase(a) => {
            if precision(&a.plan)? == "float32" {
                validate_case::<f32>(a)
            } else {
                validate_case::<f64>(a)
            }
        }
    }
}
fn dispatch_transform(a: Transform) -> Result<()> {
    if precision(&a.plan)? == "float32" {
        transform::<f32>(a)
    } else {
        transform::<f64>(a)
    }
}
fn transform<T: Real + WritableElement>(a: Transform) -> Result<()> {
    let side = sidecar(&a.output);
    io::ensure_outputs(&[&a.output, &side], a.overwrite)?;
    let v = volume(&a.input)?;
    let x = cast_volume::<T>(&v);
    let mut plan =
        ShearletPlan::<T>::new(v.data.shape(), options(&a.plan, None)?, execution(&a.plan)?)?;
    let coeff = plan.forward(x.view())?;
    serialization::save_coefficients(&a.output, &coeff, a.overwrite)?;
    let metadata = json!({"output":a.output,"metadata":coeff.metadata(),"source":v.metadata});
    io::write_json(&side, &metadata, a.overwrite)?;
    print_json(&metadata)
}
fn inverse(a: Inverse) -> Result<()> {
    let meta = serialization::read_coefficient_metadata(a.path()?)?;
    if a.plan.precision.is_some() && precision(&a.plan)? != meta.dtype {
        return Err(Error::Metadata(
            "inverse precision override must match serialized coefficients".into(),
        ));
    }
    options(&a.plan, Some(&meta.options))?;
    match meta.dtype.as_str() {
        "float32" => inverse_typed::<f32>(a, meta),
        "float64" => inverse_typed::<f64>(a, meta),
        s => Err(Error::Metadata(format!("unsupported saved precision {s}"))),
    }
}
fn inverse_typed<T: Real + ReadableElement + WritableElement>(
    a: Inverse,
    meta: shearlet3d_core::TransformMetadata,
) -> Result<()> {
    let side = sidecar(&a.output);
    io::ensure_outputs(&[&a.output, &side], a.overwrite)?;
    let mut plan = ShearletPlan::<T>::new(
        meta.original_shape,
        meta.options.clone(),
        execution(&a.plan)?,
    )?;
    let reserved = plan.estimate_memory(false)?.host_bytes;
    shearlet3d_core::error::check_memory(
        reserved,
        a.plan.memory_limit_bytes,
        "serialized inverse plan/workspace reservation",
    )?;
    let loading_limit = a.plan.memory_limit_bytes.map(|limit| limit - reserved);
    let coeff = serialization::load_coefficients::<T>(a.path()?, loading_limit)?;
    let source_sidecar = sidecar(a.path()?);
    let saved_source = if source_sidecar.exists() {
        let saved: Value = serde_json::from_reader(File::open(source_sidecar)?).map_err(serial)?;
        saved.get("source").cloned().unwrap_or(Value::Null)
    } else {
        Value::Null
    };
    let out = plan.inverse(&coeff)?;
    io::write_npy(&a.output, &out, a.overwrite)?;
    let metadata = json!({"transform":meta,"axis_order":["row","column","frame"],"source":a.path()?,"source_volume":saved_source,"frame_rate":saved_source.get("frame_rate"),"operation":"inverse","backend":plan.execution()});
    io::write_json(&side, &metadata, a.overwrite)?;
    print_json(&metadata)
}
fn calibrate<T: Real + ReadableElement + WritableElement>(a: Calibrate) -> Result<()> {
    io::ensure_outputs(&[&a.output], a.overwrite)?;
    let configuration = options(&a.plan, None)?;
    let execution = execution(&a.plan)?;
    let input = if let Some(p) = a.input.as_ref() {
        Some(io::read_volume(p, &a.key, "error")?)
    } else {
        None
    };
    let shape = if let Some(v) = &input {
        if let Some(s) = &a.shape {
            if parse_shape(s)? != v.data.shape() {
                return Err(invalid(
                    "--shape does not match supplied calibration tensor",
                ));
            }
        }
        v.data.shape()
    } else {
        parse_shape(a.shape.as_deref().ok_or_else(|| {
            invalid("calibrate requires --input unit-noise tensor or --shape H,W,T")
        })?)?
    };
    let mut plan = ShearletPlan::<T>::new(shape, configuration, execution)?;
    let x = if let Some(v) = input {
        cast_volume::<T>(&v)
    } else {
        noise::normal_noise::<T>(shape, a.seed, 1)?
    };
    let mut cal = plan.calibrate(x.view())?;
    if a.input.is_none() {
        cal.seed = Some(a.seed);
        cal.stream = Some(1);
        cal.origin = format!(
            "{};{};{}",
            noise::GENERATOR,
            noise::CALIBRATION_REVISION,
            plan.calibration_identity()
        );
    }
    serialization::save_calibration(&a.output, &cal, a.overwrite)?;
    print_json(
        &json!({"output":a.output,"metadata":cal.metadata,"origin":cal.origin,"noise_hash":cal.noise_hash,"seed":cal.seed,"stream":cal.stream}),
    )
}
fn denoise_command<T: Real + ReadableElement + WritableElement>(a: Denoise) -> Result<()> {
    let side = sidecar(&a.output);
    io::ensure_outputs(&[&a.output, &side], a.overwrite)?;
    let v = volume(&a.input)?;
    let x = cast_volume::<T>(&v);
    let exec = execution(&a.plan)?;
    let sigma = sigma_value(&x, a.sigma, &exec)?;
    let mut plan = ShearletPlan::<T>::new(v.data.shape(), options(&a.plan, None)?, exec)?;
    let mult = multipliers(a.multipliers.as_deref(), plan.options().levels)?;
    let (out, origin) = if sigma == T::zero() {
        (
            x.clone(),
            json!({"origin":"sigma=0; unchanged owned input; no calibration"}),
        )
    } else {
        let cal = load_calibration(
            &mut plan,
            a.calibration.as_deref(),
            a.calibration_seed,
            a.recalibrate,
        )?;
        let out = plan.denoise(x.view(), sigma, &mult, &cal)?;
        (
            out,
            json!({"origin":cal.origin,"noise_hash":cal.noise_hash,"seed":cal.seed,"stream":cal.stream}),
        )
    };
    let quality = if let Some(p) = &a.reference {
        let clean = io::read_volume(p, &a.input.key, &a.input.rgb)?
            .data
            .to_f64();
        Some(report::quality(&clean, &f64_array(&out), a.data_range)?)
    } else {
        None
    };
    let metadata = json!({"transform":plan.metadata(),"source":v.metadata,"sigma":sigma.to_f64(),"sigma_origin":if a.sigma.is_some(){"supplied"}else{"native sym4 MAD"},"multipliers":mult.iter().map(|v|v.to_f64()).collect::<Vec<_>>(),"calibration":origin,"reference":a.reference,"quality":quality,"metrics_note":if a.reference.is_some(){"raw floating output compared with supplied clean reference"}else{"PSNR/SNR omitted: no clean --reference supplied"},"output_dtype":T::DTYPE,"axis_order":["row","column","frame"]});
    io::write_npy(&a.output, &out, a.overwrite)?;
    io::write_json(&side, &metadata, a.overwrite)?;
    if a.json {
        return print_json(&metadata);
    }
    println!(
        "shearlet3d denoise: {} ({}), σ = {}, {} {}",
        a.input.path()?.display(),
        shape_text(&v.data.shape()),
        match a.sigma {
            Some(s) => format!("{s} (supplied)"),
            None => format!("{:.2} (estimated)", sigma.to_f64().unwrap_or(f64::NAN)),
        },
        a.plan.backend.as_deref().unwrap_or("cpu"),
        T::DTYPE
    );
    if let (Some(q), Some(r)) = (&quality, &a.reference) {
        println!(
            "  PSNR      {} against {}",
            psnr_text(&q["volume"]),
            r.display()
        );
    }
    println!("  output    {}", a.output.display());
    println!("  metadata  {}  (print it with --json)", side.display());
    Ok(())
}
fn shape_text(shape: &[usize]) -> String {
    shape
        .iter()
        .map(|n| n.to_string())
        .collect::<Vec<_>>()
        .join("×")
}
fn psnr_text(metrics: &Value) -> String {
    match metrics["psnr"].as_f64() {
        Some(v) => format!("{v:.2} dB"),
        None => metrics["psnr"].to_string(),
    }
}
fn demo_command<T: Real + ReadableElement + WritableElement>(a: Demo) -> Result<()> {
    let shape = parse_shape(&a.shape)?;
    if !a.sigma.is_finite() || a.sigma < 0.0 {
        return Err(invalid("demo sigma must be finite and nonnegative"));
    }
    let files = [
        "clean.npy",
        "noisy.npy",
        "denoised.npy",
        "metrics.json",
        "calibration.npz",
        "comparison.gif",
        "report.html",
    ];
    check_directory_outputs(&a.output, &files, a.overwrite)?;
    let start = Instant::now();
    let mut plan = ShearletPlan::<T>::new(shape, options(&a.plan, None)?, execution(&a.plan)?)?;
    let construction = start.elapsed().as_secs_f64();
    let clean = demo::synthetic_clean_typed::<T>(shape)?;
    let observation_noise = noise::normal_noise::<T>(shape, a.seed, 0)?;
    let sigma = T::from_f64(a.sigma).unwrap();
    let mut noisy = clean.clone();
    ndarray::Zip::from(&mut noisy)
        .and(&observation_noise)
        .for_each(|x, &z| *x = *x + sigma * z);
    let mult = multipliers(a.multipliers.as_deref(), plan.options().levels)?;
    let start = Instant::now();
    let cal = if sigma == T::zero() {
        None
    } else {
        Some(serialization::cache_calibration(
            &mut plan,
            a.calibration_seed,
            a.recalibrate,
        )?)
    };
    let prepared = construction + start.elapsed().as_secs_f64();
    let start = Instant::now();
    let out = if let Some(c) = &cal {
        plan.denoise(noisy.view(), sigma, &mult, c)?
    } else {
        noisy.clone()
    };
    let compute = start.elapsed().as_secs_f64();
    std::fs::create_dir_all(&a.output)?;
    io::write_npy(&a.output.join("clean.npy"), &clean, a.overwrite)?;
    io::write_npy(&a.output.join("noisy.npy"), &noisy, a.overwrite)?;
    io::write_npy(&a.output.join("denoised.npy"), &out, a.overwrite)?;
    if let Some(c) = &cal {
        serialization::save_calibration(&a.output.join("calibration.npz"), c, a.overwrite)?;
    }
    let clean = f64_array(&clean);
    let noisy = f64_array(&noisy);
    let out = f64_array(&out);
    let metrics = json!({"workflow":"original deterministic synthetic demo","transform":plan.metadata(),"shape":shape,"sigma":a.sigma,"observation":{"generator":"rand_chacha ChaCha8 + rand_distr StandardNormal; locked Cargo dependency versions","seed":a.seed,"stream":0,"clipped":false,"quantized":false,"tensor_hash":array_hash(&observation_noise)},"calibration":cal.as_ref().map(|c|json!({"origin":c.origin,"seed":c.seed,"stream":c.stream,"noise_hash":c.noise_hash})),"noisy":report::quality(&clean,&noisy,255.0)?,"denoised":report::quality(&clean,&out,255.0)?,"timing":{"construction_and_calibration_seconds":prepared,"denoise_transfer_inclusive_seconds":compute},"hashes":{"clean":io::file_sha256(&a.output.join("clean.npy"))?,"observation":io::file_sha256(&a.output.join("noisy.npy"))?,"output":io::file_sha256(&a.output.join("denoised.npy"))?},"environment":environment(&plan.execution().backend)});
    io::write_json(&a.output.join("metrics.json"), &metrics, a.overwrite)?;
    let label = format!(
        "SIGMA={} SEED={} {} {}",
        a.sigma,
        a.seed,
        T::DTYPE,
        a.plan.backend.as_deref().unwrap_or("cpu")
    );
    report::generate(
        &a.output,
        &clean,
        &noisy,
        &out,
        None,
        &metrics,
        &label,
        255.0,
        None,
        a.overwrite,
    )?;
    if a.json {
        return print_json(&metrics);
    }
    let dir = a.output.display();
    println!(
        "shearlet3d demo: {} synthetic video, noise σ = {}, {} {}",
        shape_text(&shape),
        a.sigma,
        a.plan.backend.as_deref().unwrap_or("cpu"),
        T::DTYPE
    );
    println!(
        "  PSNR      {} → {}",
        psnr_text(&metrics["noisy"]["volume"]),
        psnr_text(&metrics["denoised"]["volume"])
    );
    println!("  time      {compute:.2} s denoising ({prepared:.2} s plan + calibration)");
    println!("  report    {dir}/report.html   animation: {dir}/comparison.gif");
    println!("  metrics   {dir}/metrics.json  (print it with --json)");
    Ok(())
}
fn check_directory_outputs(dir: &Path, names: &[&str], overwrite: bool) -> Result<()> {
    if dir.exists() && !dir.is_dir() {
        return Err(invalid(format!(
            "output directory is not a directory: {}",
            dir.display()
        )));
    }
    if dir.exists() && !overwrite && std::fs::read_dir(dir)?.next().is_some() {
        return Err(invalid(format!(
            "output directory is not empty: {}; use --overwrite",
            dir.display()
        )));
    }
    let paths = names.iter().map(|n| dir.join(n)).collect::<Vec<_>>();
    io::ensure_outputs(
        &paths.iter().map(|p| p.as_path()).collect::<Vec<_>>(),
        overwrite,
    )
}
fn array_hash<T: Real>(a: &Array3<T>) -> String {
    noise::hash_tensor(a.view().into_dyn())
}
fn environment(backend: &Backend) -> Value {
    let cpu = std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|s| {
        s.lines()
            .find(|line| line.starts_with("model name"))
            .and_then(|line| line.split_once(':'))
            .map(|(_, v)| v.trim().to_owned())
    });
    json!({"package_version":env!("CARGO_PKG_VERSION"),"commit":option_env!("SHEARLET3D_COMMIT"),"commit_kind":"checkout HEAD; not a clean-tree claim","source_tree_sha256":env!("SHEARLET3D_SOURCE_TREE_SHA256"),"source_hash_rule":"sorted production workspace paths UTF8 + NUL + u64 LE byte length + source bytes; excludes tests/docs/data","rustc":option_env!("SHEARLET3D_RUSTC_VERSION"),"dependency_versions":option_env!("SHEARLET3D_DEPENDENCY_VERSIONS"),"fft_backend":if *backend==Backend::Cpu{"RustFFT / RealFFT"}else{"NVIDIA cuFFT; canonical filter construction uses host RustFFT"},"fft_version_source":"resolved Cargo.lock embedded at build; explicit GPU runtime diagnostics below","tensor_hash_definition":"core hash_tensor: SHA256(dtype UTF8 + each axis u64 LE + C-order precision-preserving float bytes)","os":std::env::consts::OS,"arch":std::env::consts::ARCH,"cpu_model":cpu,"available_threads":std::thread::available_parallelism().ok().map(|n|n.get()),"peak_rss_bytes":peak_rss(),"cuda":if *backend==Backend::Cpu{json!({"compiled":cfg!(cuda_backend),"status":"not probed for CPU execution"})}else{cuda_diagnostics()}})
}
fn peak_rss() -> Option<u64> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find(|s| s.starts_with("VmHWM:"))?
        .split_whitespace()
        .nth(1)?
        .parse::<u64>()
        .ok()?
        .checked_mul(1024)
}
fn cuda_diagnostics() -> Value {
    #[cfg(cuda_backend)]
    {
        shearlet3d_core::backend::cuda::diagnostics()
    }
    #[cfg(not(cuda_backend))]
    {
        json!({"compiled":false,"available":false,"status":"CPU-only build; request an explicitly CUDA-enabled package for GPU use"})
    }
}
fn diagnostics(a: Diagnostics) -> Result<()> {
    let value = json!({"version":env!("CARGO_PKG_VERSION"),"precisions":["float32","float64"],"backends":if cfg!(cuda_backend){vec!["cpu","cuda:N"]}else{vec!["cpu"]},"cuda":cuda_diagnostics(),"allocation_limits":{"host_bytes":a.memory_limit_bytes,"device_bytes":a.gpu_memory_limit_bytes,"device_default":"80% of queried free device memory","host_default":"no caller-imposed cap; allocation failures remain errors"},"telemetry":false});
    if a.json {
        print_json(&value)
    } else {
        println!(
            "shearlet3d {}\n{}",
            env!("CARGO_PKG_VERSION"),
            serde_json::to_string_pretty(&value).map_err(serial)?
        );
        Ok(())
    }
}
struct Timing {
    cold: f64,
    construction: f64,
    calibration: f64,
    cold_compute: f64,
    warm: Vec<f64>,
    io: f64,
    output_io: f64,
}
fn timing_json(t: &Timing, cpu: bool) -> Value {
    let mut sorted = t.warm.clone();
    sorted.sort_by(f64::total_cmp);
    let median = if sorted.len() % 2 == 0 {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    } else {
        sorted[sorted.len() / 2]
    };
    json!({"cold_seconds":t.cold,"cold_includes":"plan/filter construction, calibration acquisition/computation and one denoise; input/output I/O excluded","construction_seconds":t.construction,"calibration_seconds":t.calibration,"cold_transfer_inclusive_seconds":t.cold_compute,"warmup_runs":1,"warm_repeats_seconds":t.warm,"warm_median_seconds":median,"warm_min_seconds":sorted[0],"warm_max_seconds":sorted[sorted.len()-1],"warm_spread_seconds":sorted[sorted.len()-1]-sorted[0],"transfer_inclusive_seconds":median,"compute_only_seconds":if cpu{Some(median)}else{None},"compute_only_status":if cpu{"measured; CPU has no host/device transfers"}else{"unavailable; host-returning API combines synchronized device execution and transfers"},"input_io_seconds":t.io,"output_volume_and_calibration_io_seconds":t.output_io,"total_one_cold_run_including_io_seconds":t.io+t.cold+t.output_io,"total_excludes":"warmups/repeats, metric computation, selected developer exports and visualization","io_included_in_compute":false,"peak_rss_bytes":peak_rss(),"peak_device_bytes":Value::Null,"peak_device_status":"not exposed by core API"})
}
fn timed_denoise<T: Real>(
    plan: &mut ShearletPlan<T>,
    x: &Array3<T>,
    sigma: T,
    mult: &[T],
    cal: &NoiseCalibration<T>,
    repeats: usize,
) -> Result<(Array3<T>, f64, Vec<f64>)> {
    if repeats == 0 {
        return Err(invalid("warm-repeats must be at least one"));
    }
    let start = Instant::now();
    let mut out = plan.denoise(x.view(), sigma, mult, cal)?;
    let cold = start.elapsed().as_secs_f64();
    drop(plan.denoise(x.view(), sigma, mult, cal)?); // One deliberately untimed warmup.
    let mut warm = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        out = plan.denoise(x.view(), sigma, mult, cal)?;
        warm.push(start.elapsed().as_secs_f64());
    }
    Ok((out, cold, warm))
}
fn benchmark<T: Real + ReadableElement + WritableElement>(a: Benchmark) -> Result<()> {
    check_directory_outputs(
        &a.output,
        &[
            "denoised.npy",
            "metrics.json",
            "metrics.csv",
            "metrics.npz",
            "calibration.npz",
        ],
        a.overwrite,
    )?;
    let io_start = Instant::now();
    let volume = volume(&a.input)?;
    let x = cast_volume::<T>(&volume);
    let clean = if let Some(p) = &a.reference {
        Some(
            io::read_volume(p, &a.input.key, &a.input.rgb)?
                .data
                .to_f64(),
        )
    } else {
        None
    };
    let io_time = io_start.elapsed().as_secs_f64();
    let start = Instant::now();
    let exec = execution(&a.plan)?;
    let sigma = sigma_value(&x, a.sigma, &exec)?;
    let mut plan = ShearletPlan::<T>::new(volume.data.shape(), options(&a.plan, None)?, exec)?;
    let construction = start.elapsed().as_secs_f64();
    let mult = multipliers(a.multipliers.as_deref(), plan.options().levels)?;
    let cal_start = Instant::now();
    let cal = load_calibration(
        &mut plan,
        a.calibration.as_deref(),
        a.calibration_seed,
        a.recalibrate,
    )?;
    let calibration = cal_start.elapsed().as_secs_f64();
    let (out, cold_compute, warm) =
        timed_denoise(&mut plan, &x, sigma, &mult, &cal, a.warm_repeats)?;
    let output_start = Instant::now();
    std::fs::create_dir_all(&a.output)?;
    io::write_npy(&a.output.join("denoised.npy"), &out, a.overwrite)?;
    serialization::save_calibration(&a.output.join("calibration.npz"), &cal, a.overwrite)?;
    let times = Timing {
        cold: construction + calibration + cold_compute,
        construction,
        calibration,
        cold_compute,
        warm,
        io: io_time,
        output_io: output_start.elapsed().as_secs_f64(),
    };
    let out64 = f64_array(&out);
    let quality = if let Some(c) = &clean {
        Some(report::quality(c, &out64, a.data_range)?)
    } else {
        None
    };
    let metrics = json!({"workflow":"native benchmark","protocol":"explicit-supplied-calibration or native-generated; not a claim of repository reproduction","transform":plan.metadata(),"execution":plan.execution(),"sigma":sigma.to_f64(),"multipliers":mult.iter().map(|v|v.to_f64()).collect::<Vec<_>>(),"calibration":{"origin":cal.origin,"noise_hash":cal.noise_hash,"seed":cal.seed,"stream":cal.stream},"quality":quality,"reference":a.reference,"quality_status":if clean.is_some(){"measured against supplied clean reference"}else{"not measured: supply --reference for PSNR/SNR"},"peak_definition":{"data_range":a.data_range,"legacy_peak_256_reported_separately":false},"timing":timing_json(&times,plan.execution().backend==Backend::Cpu),"hashes":{"source":io::file_sha256(a.input.path()?)?,"observation":array_hash(&x),"calibration_tensor":cal.noise_hash,"output":io::file_sha256(&a.output.join("denoised.npy"))?,"reference":a.reference.as_ref().map(|p|io::file_sha256(p)).transpose()?},"environment":environment(&plan.execution().backend)});
    save_metrics(
        &a.output,
        &metrics,
        clean.as_ref(),
        &out64,
        a.data_range,
        a.overwrite,
    )?;
    if let Some(c) = &clean {
        report::generate(
            &a.output,
            c,
            &f64_array(&x),
            &out64,
            None,
            &metrics,
            &format!("BENCHMARK SIGMA={} {}", sigma, T::DTYPE),
            a.data_range,
            volume.frame_rate,
            a.overwrite,
        )?;
    }
    print_json(&metrics)
}
fn save_metrics(
    dir: &Path,
    value: &Value,
    clean: Option<&Array3<f64>>,
    out: &Array3<f64>,
    range: f64,
    overwrite: bool,
) -> Result<()> {
    use std::io::Write;
    io::write_json(&dir.join("metrics.json"), value, overwrite)?;
    let mut csv = io::open_output(&dir.join("metrics.csv"), overwrite)?;
    writeln!(
        csv,
        "frame,mse,rmse,psnr,psnr_status,snr_db,snr_db_status,frobenius_error"
    )?;
    let mut rows = Vec::new();
    if let Some(clean) = clean {
        for f in 0..clean.shape()[2] {
            let m = shearlet3d_core::metrics::measure(
                clean.index_axis(ndarray::Axis(2), f).into_dyn(),
                out.index_axis(ndarray::Axis(2), f).into_dyn(),
                range,
            )?;
            writeln!(
                csv,
                "{},{},{},{},{},{},{},{}",
                f + 1,
                m.mse,
                m.rmse,
                finite_csv(m.psnr),
                metric_status(m.psnr),
                finite_csv(m.snr_db),
                metric_status(m.snr_db),
                m.frobenius_error
            )?;
            rows.extend([
                f as f64 + 1.0,
                m.mse,
                m.rmse,
                m.psnr,
                m.snr_db,
                m.frobenius_error,
            ]);
        }
    }
    let a = Array2::from_shape_vec((rows.len() / 6, 6), rows).map_err(serial)?;
    let mut npz = NpzWriter::new(io::open_output(&dir.join("metrics.npz"), overwrite)?);
    npz.add_array("per_frame", &a).map_err(serial)?;
    npz.add_array(
        "metadata_json",
        &Array1::from(serde_json::to_vec(value).map_err(serial)?),
    )
    .map_err(serial)?;
    npz.finish().map_err(serial)?;
    Ok(())
}
fn metric_status(v: f64) -> &'static str {
    if v.is_finite() {
        "finite"
    } else if v.is_nan() {
        "undefined"
    } else if v.is_sign_positive() {
        "pos_inf"
    } else {
        "neg_inf"
    }
}
fn finite_csv(v: f64) -> String {
    if v.is_finite() {
        v.to_string()
    } else {
        String::new()
    }
}
fn report_command(a: Report) -> Result<()> {
    let dir = if a.input.is_dir() {
        a.input.clone()
    } else {
        a.input.parent().unwrap_or(Path::new(".")).to_owned()
    };
    let metrics_path = if a.input.is_dir() {
        a.input.join("metrics.json")
    } else {
        a.input.clone()
    };
    let metrics: Value = serde_json::from_reader(File::open(&metrics_path)?).map_err(serial)?;
    let clean = io::read_volume(
        &a.clean.unwrap_or_else(|| dir.join("clean.npy")),
        "X",
        "error",
    )?
    .data
    .to_f64();
    let noisy = io::read_volume(
        &a.noisy.unwrap_or_else(|| dir.join("noisy.npy")),
        "X",
        "error",
    )?
    .data
    .to_f64();
    let out = io::read_volume(
        &a.denoised.unwrap_or_else(|| dir.join("denoised.npy")),
        "X",
        "error",
    )?
    .data
    .to_f64();
    let reference = a
        .reference
        .as_ref()
        .map(|p| io::read_volume(p, "X", "error").map(|v| v.data.to_f64()))
        .transpose()?;
    report::generate(
        a.output.as_deref().unwrap_or(&dir),
        &clean,
        &noisy,
        &out,
        reference.as_ref(),
        &metrics,
        &a.label,
        a.data_range,
        a.fps,
        a.overwrite,
    )
}
fn npz_f64(
    reader: &mut NpzReader<File>,
    key: &str,
    expected: Option<&[usize]>,
) -> Result<Array3<f64>> {
    reader
        .read_array(key, expected)
        .map_err(|e| invalid(format!("shared reference archive array {key:?}: {e}")))
}
fn validate_case<T: Real + ReadableElement + WritableElement>(a: ValidateCase) -> Result<()> {
    check_directory_outputs(
        &a.output,
        &[
            "clean.npy",
            "noisy.npy",
            "denoised.npy",
            "metrics.json",
            "metrics.csv",
            "metrics.npz",
            "calibration.npz",
            "native_coefficients.npz",
            "thresholds.npz",
        ],
        a.overwrite,
    )?;
    if !a.sigma.is_finite() || a.sigma < 0.0 {
        return Err(invalid("sigma must be finite and nonnegative"));
    }
    let io_start = Instant::now();
    let mut reader = NpzReader::new(File::open(&a.input)?)?;
    let names = reader.names()?;
    let provenance = if names.iter().any(|n| n == "metadata_json") {
        let bytes: Array1<u8> = reader.read_array("metadata_json", None)?;
        serde_json::from_slice::<Value>(
            bytes
                .as_slice()
                .ok_or_else(|| invalid("shared metadata_json must be contiguous uint8"))?,
        )
        .map_err(serial)?
    } else {
        json!({"status":"shared archive provides no provenance metadata"})
    };
    let clean_shape = reader.info("clean")?.shape;
    for key in [
        "clean",
        "observation",
        "observation_noise",
        "calibration_noise",
    ] {
        reader.validate_array::<f64, ndarray::Ix3>(key, Some(&clean_shape))?;
    }
    let clean = npz_f64(&mut reader, "clean", Some(&clean_shape))?;
    let observation = npz_f64(&mut reader, "observation", Some(&clean_shape))?;
    let observation_noise = npz_f64(&mut reader, "observation_noise", Some(&clean_shape))?;
    let calibration_noise = npz_f64(&mut reader, "calibration_noise", Some(&clean_shape))?;
    let shape = [clean.shape()[0], clean.shape()[1], clean.shape()[2]];
    let x = observation.mapv(|v| T::from_f64(v).unwrap());
    let calibration_tensor = calibration_noise.mapv(|v| T::from_f64(v).unwrap());
    let io_time = io_start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut plan = ShearletPlan::<T>::new(shape, options(&a.plan, None)?, execution(&a.plan)?)?;
    let construction = start.elapsed().as_secs_f64();
    let mult = multipliers::<T>(a.multipliers.as_deref(), plan.options().levels)?;
    let sigma = T::from_f64(a.sigma).unwrap();
    let cal_start = Instant::now();
    let cal = if a.protocol == "recalibrated" {
        let mut cal = plan.calibrate(calibration_tensor.view())?;
        cal.origin = "external shared Octave calibration tensor; recalibrated".into();
        cal.seed = None;
        cal.stream = None;
        cal
    } else {
        let mut gains = Vec::new();
        for cone in 0..3 {
            for (level, &[d2, d1]) in plan.options().directions.iter().enumerate() {
                let key = format!("gain_c{cone}_l{level}");
                let values: Array2<f64> =
                    reader.read_array(&key, Some(&[d2, d1])).map_err(|e| {
                        invalid(format!("repository-cached requires shared {key}: {e}"))
                    })?;
                for l1 in 0..d1 {
                    for l2 in 0..d2 {
                        let value = values[[l2, l1]];
                        if !value.is_finite() || value < 0.0 {
                            return Err(invalid(format!("{key} contains invalid gain")));
                        }
                        gains.push(shearlet3d_core::Gain {
                            cone,
                            level,
                            l2,
                            l1,
                            value: T::from_f64(value).unwrap(),
                        });
                    }
                }
            }
        }
        if reader
            .info("lowpass_gain")?
            .shape
            .iter()
            .any(|&axis| axis != 1)
        {
            return Err(invalid("lowpass_gain must contain one scalar"));
        }
        let lp: ndarray::ArrayD<f64> = reader.read_array("lowpass_gain", None)?;
        let lowpass = *lp.iter().next().unwrap();
        if !lowpass.is_finite() || lowpass < 0.0 {
            return Err(invalid("invalid lowpass_gain"));
        }
        NoiseCalibration {
            metadata: plan.metadata().clone(),
            gains,
            lowpass_gain: T::from_f64(lowpass).unwrap(),
            noise_hash: "unknown-historical".into(),
            origin: "repository-cached/unknown-historical-provenance".into(),
            seed: None,
            stream: None,
        }
    };
    let calibration = cal_start.elapsed().as_secs_f64();
    let (out, cold_compute, warm) =
        timed_denoise(&mut plan, &x, sigma, &mult, &cal, a.warm_repeats)?;
    let output_start = Instant::now();
    std::fs::create_dir_all(&a.output)?;
    io::write_npy(&a.output.join("clean.npy"), &clean, a.overwrite)?;
    io::write_npy(&a.output.join("noisy.npy"), &x, a.overwrite)?;
    io::write_npy(&a.output.join("denoised.npy"), &out, a.overwrite)?;
    serialization::save_calibration(&a.output.join("calibration.npz"), &cal, a.overwrite)?;
    let timing = Timing {
        cold: construction + calibration + cold_compute,
        construction,
        calibration,
        cold_compute,
        warm,
        io: io_time,
        output_io: output_start.elapsed().as_secs_f64(),
    };
    let mut selection = Vec::new();
    for cone in 0..3 {
        for (level, &[d2, d1]) in plan.options().directions.iter().enumerate() {
            for (l2, l1) in [(0, 0), ((d2 - 1) / 2, (d1 - 1) / 2), (d2 - 1, d1 - 1)] {
                let index = (cone, level, l2, l1);
                if !selection.contains(&index) {
                    selection.push(index);
                }
            }
        }
    }
    let (approximation, details) = plan.selected_coefficients(x.view(), &selection)?;
    let mut coefficients = NpzWriter::new(io::open_output(
        &a.output.join("native_coefficients.npz"),
        a.overwrite,
    )?);
    coefficients
        .add_array("approximation", &approximation)
        .map_err(serial)?;
    let selected_meta = json!({"transform":plan.metadata(),"selection_only":true,"selection":selection,"not_a_complete_serialized_transform":true});
    coefficients
        .add_array(
            "metadata_json",
            &Array1::from(serde_json::to_vec(&selected_meta).map_err(serial)?),
        )
        .map_err(serial)?;
    for d in &details {
        coefficients
            .add_array(
                format!("detail_c{}_l{}_l2_{}_l1_{}", d.cone, d.level, d.l2, d.l1),
                &d.data,
            )
            .map_err(serial)?;
    }
    coefficients.finish().map_err(serial)?;
    let mut gains_archive = NpzWriter::new(io::open_output(
        &a.output.join("comparison_gains.npz"),
        a.overwrite,
    )?);
    for cone in 0..3 {
        for (level, &[d2, d1]) in plan.options().directions.iter().enumerate() {
            let mut values = Array2::<T>::zeros((d2, d1));
            for gain in cal
                .gains
                .iter()
                .filter(|g| g.cone == cone && g.level == level)
            {
                values[[gain.l2, gain.l1]] = gain.value;
            }
            gains_archive
                .add_array(format!("gain_c{cone}_l{level}"), &values)
                .map_err(serial)?;
        }
    }
    gains_archive
        .add_array("lowpass_gain", &ndarray::arr0(cal.lowpass_gain))
        .map_err(serial)?;
    gains_archive.finish().map_err(serial)?;
    let (pyramid, lowpass) = plan.pyramid_coefficients(x.view())?;
    let mut archive = NpzWriter::new(io::open_output(
        &a.output.join("pyramid_observation.npz"),
        a.overwrite,
    )?);
    for (level, band) in pyramid.iter().enumerate() {
        archive
            .add_array(format!("band_{level}"), band)
            .map_err(serial)?;
    }
    archive
        .add_array(format!("band_{}", pyramid.len()), &lowpass)
        .map_err(serial)?;
    archive.finish().map_err(serial)?;
    let mut thresholds = NpzWriter::new(io::open_output(
        &a.output.join("thresholds.npz"),
        a.overwrite,
    )?);
    for cone in 0..3 {
        for (level, &[d2, d1]) in plan.options().directions.iter().enumerate() {
            let mut values = Array2::<T>::zeros((d2, d1));
            for gain in cal
                .gains
                .iter()
                .filter(|g| g.cone == cone && g.level == level)
            {
                values[[gain.l2, gain.l1]] = mult[level] * sigma * gain.value;
            }
            thresholds
                .add_array(format!("threshold_c{cone}_l{level}"), &values)
                .map_err(serial)?;
        }
    }
    thresholds.finish().map_err(serial)?;
    let out64 = f64_array(&out);
    let quality = report::quality(&clean, &out64, 255.0)?;
    let metrics = json!({"workflow":"matched native/reference validation","protocol":a.protocol,"transform":plan.metadata(),"execution":plan.execution(),"sigma":a.sigma,"multipliers":mult.iter().map(|v|v.to_f64()).collect::<Vec<_>>(),"calibration":{"origin":cal.origin,"noise_hash":cal.noise_hash,"seed":cal.seed,"stream":cal.stream},"quality":quality,"noisy":report::quality(&clean,&observation,255.0)?,"peak_definition":{"data_range":255.0,"legacy_peak_256":report::quality(&clean,&out64,256.0)?},"timing":timing_json(&timing,plan.execution().backend==Backend::Cpu),"hashes":{"source":io::file_sha256(&a.input)?,"clean":array_hash(&clean),"observation":array_hash(&observation),"observation_noise":array_hash(&observation_noise),"calibration_tensor":array_hash(&calibration_noise),"output":io::file_sha256(&a.output.join("denoised.npy"))?},"noise_generator":"actual exported reference tensors; no same-seed substitution","environment":environment(&plan.execution().backend)});
    let mut metrics = metrics;
    metrics["reference_provenance"] = provenance;
    let seed_label = metrics["reference_provenance"]["observation_seed"]
        .as_u64()
        .map(|s| s.to_string())
        .unwrap_or_else(|| "EXTERNAL-UNSPECIFIED".into());
    save_metrics(
        &a.output,
        &metrics,
        Some(&clean),
        &out64,
        255.0,
        a.overwrite,
    )?;
    report::generate(
        &a.output,
        &clean,
        &observation,
        &out64,
        None,
        &metrics,
        &format!(
            "{} SIGMA={} SEED={} {}",
            a.protocol,
            a.sigma,
            seed_label,
            T::DTYPE
        ),
        255.0,
        None,
        a.overwrite,
    )?;
    print_json(&metrics)
}
fn inspect(i: Input) -> Result<()> {
    let path = i.path()?;
    if path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.eq_ignore_ascii_case("npz"))
    {
        if let Ok(metadata) = serialization::read_coefficient_metadata(path) {
            return print_json(&json!({"kind":"coefficients","path":path,"transform":metadata}));
        }
        if let Ok(metadata) = serialization::read_calibration_metadata(path) {
            return print_json(&json!({"kind":"calibration","path":path,"transform":metadata}));
        }
    }
    let v = volume(&i)?;
    print_json(&v.metadata)
}
