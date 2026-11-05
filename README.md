# shearlet3d

Native scientific library, NumPy package, and standalone CLI for the finite-filter **3-D discrete shearlet transform of Negi and Labate**. Multicore CPU execution, `float64` by default, explicit `float32`, streaming hard-threshold denoising, and optional dynamically loaded NVIDIA CUDA execution. This is not a ShearLab 3D implementation.

**Current evidence:** CPU/Octave intermediate parity passes in both precisions. Native CUDA code and both precision variants of the original kernels compile; numerical GPU execution is **unvalidated** without a working device. Publication remains blocked by source-derived rights, dependency-policy decisions, target-platform validation, and registry ownership. No PyPI release, software DOI, cross-platform binary validation, or GPU speedup is claimed.

## Install and run

From this checkout, with Rust ≥1.88 and the platform C toolchain available:

```sh
python -m pip install .
shearlet3d demo --output results/demo
```

A compatible built wheel needs neither compiler nor MATLAB/Octave. The local Linux x86-64 / CPython 3.14 validation artifact is installed with:

```sh
python -m pip install --only-binary=:all: dist/recovery-wheel/*.whl
```

`dist/` is generated build output, not committed. The local host build uses its actual manylinux tag; it is **not** evidence for the CI's intended glibc ≥2.28 floor. The [release workflow definitions](.github/workflows/wheels.yml) target CPython 3.10–3.14 on Linux x86-64/aarch64, Windows x86-64, and macOS x86-64/arm64. Those targets require their own installed-artifact proof before publication. Base installation requires NumPy only and does not install or load NVIDIA libraries.

Native-only installation:

```sh
cargo install --path crates/shearlet3d-cli --locked
shearlet3d demo --shape 23,37,5 --sigma 30 --output results/smoke
```

The no-download demo writes `clean.npy`, `noisy.npy`, `denoised.npy`, calibration and metric archives, labeled PNG comparisons/central-half crops, `comparison.gif`, and `report.html`. Open `results/demo/report.html` locally. Existing outputs require explicit `--overwrite`.

## NumPy

After the demo, this is a complete five-line numerical consumer:

```python
import numpy as np
from shearlet3d import Plan
noisy = np.load("results/demo/noisy.npy", allow_pickle=False)
plan = Plan(noisy.shape)
denoised = plan.denoise(noisy, sigma=30)
```

`Plan.forward` returns owned `Coefficients`; `Plan.inverse` reconstructs them. `Plan.calibrate(noise)` accepts the actual unit-normal tensor. Omitting it uses independently seeded native setup noise and a fingerprinted user cache. `sigma=None` uses native symmetric-extension sym4 detail MAD; a one-sample input requires explicit sigma. `sigma=0` returns an owned unchanged input without calibration/FFT work while still rejecting invalid arguments.

Coefficients support `copy`, `filled_like`, `axpby`, numeric-only NPZ save/load, and explicit `approximation()` / `detail(cone, level, l2, l1)` extraction. CUDA coefficients retain their device context and stay resident through arithmetic; `to_host()` and serialization are explicit download boundaries. Saved mathematical metadata, precision, shapes, gains, and fingerprints are checked before reuse. Loading checks aggregate coefficient storage before payload reads; CLI inverse reserves plan/workspace memory first, then applies the remaining host budget to loading.

Standalone `pyramid_decompose` / `pyramid_reconstruct`, real/complex `convolve`, and `convolve_separable` use the same Rust engine. Custom pyramid transitions are host-evaluated, finite in `[0,1]`, and must vanish exactly at the lowpass support endpoint; valid scaled passbands are not silently saturated. See [the executable script](examples/quickstart.py) and [notebook](examples/quickstart.ipynb).

## Shapes, units, and memory

Logical axes are **`[row, column, frame]`**, last axis contiguous. Strided/Fortran NumPy inputs are converted in logical order, not axis-reversed. Integer input is promoted without intensity rescaling. All reported metrics use raw floating samples, not display-clipped PNG/GIF pixels.

- Any nonempty rectangular shape is accepted subject to checked working memory and backend limits; input dimensions need not satisfy a divisibility rule.
- Internal padding repeats the terminal sample on the high side of each axis independently. Inverse and denoise crop only the final spatial result.
- Three-level mode 1.5 maps `(23,37,5)` through `(24,48,24) → (16,32,16) → (8,16,8) → (4,8,4)`. Aligned `(48,72,24)` is not padded. This is not spatial resampling.
- Use `plan.estimate_memory(materialize=False)` for denoising and `materialize=True` for a full forward transform. Full coefficient storage is deliberately much larger than streaming denoising.
- `memory_limit_bytes` limits host work; `gpu_memory_limit_bytes` limits device work. The CUDA default is 80% of queried free device memory, including explicitly managed cuFFT scratch. Exact overlap-save directional convolution is used when full scratch does not fit; an irreducible global pyramid FFT cannot be replaced by independent image tiles.
- `None` means no caller-imposed host cap, not infinite physical memory. Allocation, overflow, invalid metadata, and unavailable backends are errors; levels, samples, or precision are never silently reduced.
- Host estimates account for simultaneous real/packed/full Fourier buffers, transition factors, retained FFT plans and per-worker scratch, not a fixed multiplier over every sample. Supplied inverse coefficients count toward the configured total budget but are not charged twice against already-free physical memory. RustFFT does not expose internal plan/cache heap sizes; their documented engineering allowance is not an RSS guarantee.

Sigma is in the input's intensity units: `30` for an original `[0,255]` signal is `30/255` for a normalized `[0,1]` signal. PSNR requires an explicit positive `data_range`; the video protocol uses **255**, regardless of observed extrema. SNR is in dB by default; `db=False` requests linear SNR. RMSE and Frobenius error are distinct. Strict JSON represents infinite/undefined metrics with null plus a status field.

## CLI and media

```sh
shearlet3d inspect volume.mat --key X
shearlet3d transform results/demo/noisy.npy --output results/coefficients.npz
shearlet3d inverse results/coefficients.npz --output results/reconstructed.npy
shearlet3d denoise results/demo/noisy.npy --sigma 30 \
  --reference results/demo/clean.npy --output results/denoised.npy
shearlet3d diagnostics --json
```

Other commands: `calibrate`, `benchmark`, and `report`. `python -m shearlet3d` and the Python console entry invoke the same Rust parser as the standalone binary. Inverse derives its shape/configuration/precision from the archive; conflicting overrides fail.

Shape-based calibration validates the configuration/backend and preflights its plan before generating setup noise. Invalid options cannot trigger a large random-volume allocation first. Generated archives carry the same generator, seed/stream, algorithm, and numerical identity used by the calibration cache; externally supplied tensors remain distinct.

Shared plan options: `--levels`, `--directions` (square counts or `l2xl1` pairs), `--filter-size`, `--filter-kind`, `--pyramid-mode`, `--precision`, `--threads`, `--backend`, and host/device memory limits. The default is three levels, weighted supports `24/24/24`, directions `8×8/6×6/4×4`, mode 1.5, multipliers `3.3/3/3`.

`read_volume(path, key="X", rgb="error")` shares native MAT v5, NPY/NPZ, uint8/uint16/f32/f64 multipage TIFF and BigTIFF decoding with the CLI. A 2-D image becomes one frame. Missing keys, complex spatial input, object arrays, inconsistent TIFF pages, and unsupported MAT/HDF5 formats fail explicitly. Numeric NPY/NPZ readers validate header/payload sizes and saved shapes before bulk allocation, preserve endian and integer precision, and decode with fallible bounded scratch. Allocation failures, including Fortran-to-C normalization, remain `MemoryError` in Python.

RGB TIFF/video requires `rgb="luma"` / `--rgb luma`. Encoded video alone requires user-installed `ffprobe`/`ffmpeg`; frame order, count, rate, sample precision, luminance weights, and integer rounding are recorded. No FFmpeg binary is redistributed or downloaded. Directions remain in array-index space; anisotropic physical voxels are not resampled.

The optional Matplotlib `visual` extra provides `view(..., data_range=...)` and `plot_points(...)`; playback returns an animation without calling `show()`, accepts an RGB tuple, and uses recorded FPS or 30 FPS. Point clouds use one scatter collection. Headless callers select their own backend and save/close returned figures.

## Measured numerical evidence

The preserved reference is upstream commit `b5111438446454a9b95770c6f0da410965628409`, executed privately with GNU Octave 11.1.0. Its unsafe historical MEX product is replaced only in the isolated reference adapter by ordinary `A.*B`; no historical binary is loaded. Source and data hashes, actual observation/calibration tensors, and corrected wrapper behavior are recorded.

The initial fixture comparison covers **1,791 arrays per precision**: all-mode/spatial/Fourier pyramid bands, weighted/inclusive/characteristic filters, schedule kernels, selected coefficients, MAD gains, thresholds, and reconstruction. Maximum normalized absolute errors were `9.3133e-10` for f64 and `5.6502e-5` for f32 under the declared array-normalization gates. The streamed reference adapter reproduced all 93 shared case arrays **exactly**, while retaining one directional coefficient at a time instead of a full cone.

Local Linux x86-64 / CPython 3.14 checks: **97 core tests passed** (8 real-GPU tests ignored), **85 Python tests passed** (2 real-GPU tests skipped), including 44 experiment-recovery/deadline cases. The exact wheel and standalone binary passed **118 installed-workflow scenarios**, including 22 CLI commands, in an isolated NVIDIA-free base environment. Regression coverage includes malformed numeric input without allocator aborts, typed Fortran-layout allocation failures, total serialized-coefficient budgets before payload loading, and seeded CLI calibration reused through the real cache consumer. These checks do not establish other-platform or real-device support.

| Measured case | Calibration / observations | Noisy PSNR dB | Octave PSNR dB | Rust CPU f64 PSNR dB | Rust CPU f32 PSNR dB | CPU f64 SNR dB |
|---|---|---:|---:|---:|---:|---:|
| Public motion demo, `96×96×48` | Native ChaCha8 streams 0/1, seeds 0/0 | 18.59 | — | 31.28 | — | 20.08 |
| Shared source fixture, `48×72×24` | Recalibrated, actual Octave tensors, seeds 0/1729 | 18.58 | 32.84 | 32.84 | 32.84 | 24.66 |

These are different signals/noise realizations, not a pooled benchmark or a claim that rewriting improves PSNR. Volume PSNR uses one MSE over all voxels, never mean frame PSNR. The original source wrapper's stored approximation was the first highpass rather than the final lowpass; corrected low-level reference output is the parity oracle.

### Original synthetic visual evidence

![Original synthetic motion, frame 24 of 48: clean, noisy, denoised and shared-scale residuals](assets/demo/frame-0024.png)

Original generated signal, **442,368 samples / 48 frames**; frame 24 noisy/denoised PSNR **18.54 / 31.79 dB**. Full configuration: weighted `24/24/24`, directions `8×8/6×6/4×4`, three levels, mode 1.5, sigma 30, multipliers `3.3/3/3`, CPU f64, observation/calibration seeds 0/0, independent ChaCha8 streams. Display range `[0,255]`; noisy numerical samples are neither clipped nor quantized. [All-frame GIF](assets/demo/comparison.gif), [static gallery HTML](assets/demo/report.html) (download/open locally), [raw metrics/configuration/hashes](assets/demo/metrics.json).

Original Coastguard/Mobile2/Tempete images are not published without data permission. Aggregate numerical evidence does not grant image redistribution rights.

### Interrupted full-volume study

The 32-hour local study was stopped, not declared complete. It preserved **23 passed f32 cases** and **23 matching reference exports**. All 23 f64 attempts were rejected before transformation by the old `9,736,110,080`-byte preflight; none counts as f64 numerical evidence. Recorded completed reference processes consumed **30.09 hours**, versus **1.98 hours** for the successful native f32 processes. The runner must not continue launching expensive reference cases after such a systematic native failure.

Preserved f32 results below are means of the three whole-volume measurements for seeds 0/1/2. Protocols remain separate. The two completed Mobile2 sigma-40 seeds are not included in this three-seed table; Tempete has no completed full-volume record. These results belong to the stopped run's original artifact, not a later rebuilt binary.

| Dataset | Calibration protocol | Sigma | Mean f32 PSNR dB | Mean f32 SNR dB |
|---|---|---:|---:|---:|
| Coastguard | Recalibrated | 30 | 27.31723 | 20.25445 |
| Coastguard | Recalibrated | 40 | 26.11118 | 19.04841 |
| Coastguard | Recalibrated | 50 | 25.19317 | 18.13039 |
| Coastguard | Repository-cached | 30 | 27.31662 | 20.25384 |
| Coastguard | Repository-cached | 40 | 26.11112 | 19.04835 |
| Coastguard | Repository-cached | 50 | 25.19385 | 18.13108 |
| Mobile2 | Repository-cached | 30 | 28.84189 | 23.89751 |

Maximum observed f32 loss against the matched reference was `3.8703e-6 dB`, within the `0.05 dB` gate. **[INFERENCE]** Completing the remaining original-volume reference cases at the observed per-protocol median rates projects approximately **42 reference-only hours**, excluding pending native work, exports/comparisons and the synthetic control. This is not a completion promise. The bounded f64 recovery below passed without restarting that full study.

### Verified memory-fixed full-size recovery

A new native artifact passed Coastguard `192×192×192`, repository-cached gains, sigma 30, observation seed 0, CPU f64, eight threads, against the preserved complete Octave reference:

| Volume metric | Matched Octave | Native CPU f64 |
|---|---:|---:|
| PSNR dB | 27.3196254669 | 27.3196254669 |
| SNR dB | 20.2568491593 | 20.2568491593 |

Exported intermediate comparisons passed. Real filtered noise-free reconstruction (sigma 1, all threshold multipliers zero, **not** the sigma-zero identity shortcut) had relative L2 error `5.9249e-16` and peak-normalized maximum error `1.6997e-15`. Native warm median denoise time was **53.28 seconds**; measured process peak RSS was **1,440,755,712 bytes**, including the CLI's work outside the core estimate.

At the per-denoise warm-median level for this same case, Octave took **741.04 seconds** and the native CPU f64 implementation took **53.28 seconds**: **13.91× faster** (92.8% less time). The Octave producer's 3,903.80-second wall time includes setup, warmup/repeats, and comparison exports; it is not comparable to one native run.

The bounded invocation took **617.28 seconds**, including warm/cold repetitions, exported comparisons, and the separate noise-free prerequisite. It reused the existing reference and paused after one of two requested cases; the synthetic control remained pending. A zero-work resume then verified hashes and skipped the completed case. A [curated, data-free case summary](benchmarks/evidence-coastguard-192-sigma30-f64.json) is committed; source-video-derived arrays and raw run files remain local and uncommitted. This is one case, not the complete 108-case study.

### Bounded recovery and full-study measurements

Start with a bounded case and reuse completed verified reference exports. A changed native binary requires a **new output directory**; old native records are never silently imported as proof of the new artifact:

```sh
python benchmarks/run.py --datasets-root .reference/upstream/Data \
  --reference .reference/upstream --output results/recovery \
  --reuse-reference-from results/full-validation \
  --native-cli /absolute/path/to/memory-fixed/shearlet3d \
  --octave /absolute/path/to/octave-cli \
  --dataset coastguard --protocol repository-cached \
  --sigma 30 --seeds 0 --dtype f64 --threads 8 \
  --max-cases 1 --reference-timeout 7200 --native-timeout 900
```

`--max-cases` bounds newly attempted requested native cases; noise-free prerequisites run separately. The unchanged synthetic control is also requested, so this command pauses after one of two cases and reports `passed=false`, not a completed study. Repeat the same scientific/artifact configuration with `--resume --max-cases 0` to validate checkpoints without starting new work; a positive limit continues bounded pending work. Execution limits may change on resume. Legacy outputs without strict `state.json` cannot resume in place: preserve them and use a new output with `--reuse-reference-from`.

The runner prints flushed stage/case progress and stops at the first failure by default. `--continue-on-error` explicitly enables audit-all behavior. Native/reference deadlines terminate their POSIX process groups; attempt logs, completed evidence, and atomic checkpoints survive timeout/interruption. Resume verifies configuration, native artifact identity, file hashes, source producer parameters, numerical harness, datasets and thread settings before skipping work. Paused and failed runs never claim full completion.

The complete study remains deliberately expensive; only request it with a suitable runtime budget:

```sh
python benchmarks/run.py --datasets-root .reference/upstream/Data \
  --reference .reference/upstream --output results/validation-next \
  --reuse-reference-from results/full-validation \
  --native-cli /absolute/path/to/shearlet3d --octave /path/to/octave-cli \
  --protocol repository-cached --protocol recalibrated \
  --sigma 30 40 50 --seeds 0 1 2 --threads 8 \
  --reference-timeout 7200 --native-timeout 1800
```

Both protocols are separate: the committed gains have unknown historical shape/filter/seed provenance; recalibration consumes the exported tensor, not a supposedly matching seed from another RNG. Each protocol has 27 cases: three full 192-frame videos × three noise levels × three seeds. CPU f64/f32 run first; a CUDA comparison must explicitly request `--backend cuda:0` and a validated artifact/device. All per-seed rows, means, per-frame metrics, hashes, numerical failures, cold/warm timing and RSS evidence are written under the selected output. Missing performance evidence is explicit, never a fabricated speedup. Source-video galleries stay private unless exact dataset permissions are supplied.

## Optional CUDA: explicit and unvalidated here

A CUDA-capable Linux/Windows x86-64 wheel can use the pinned `cuda12` extra: CUDA runtime `12.9.79`, NVRTC/nvJitLink `12.9.86`, cuFFT `11.4.1.4`. NVIDIA's driver/runtime terms are separate. A source build enables the Rust `cuda` feature; no SDK headers or nvcc are required for the CPU path.

```sh
python -m pip install --only-binary=:all: 'path/to/CUDA-capable-wheel.whl[cuda12]'
shearlet3d diagnostics --json
shearlet3d demo --backend cuda:0 --output results/cuda-demo
```

Use a real compatible wheel filename in the install command. Native users provide `--cuda-library-path` or a standard CUDA installation. Missing/incompatible driver/runtime, wrong architecture, compilation, allocation, and execution failures are actionable errors, **never CPU fallback**. Initialization caches only success; compiled device/precision resources are reused without sharing caller budgets.

Both f32/f64 kernels were compiled by actual NVRTC 12.9 for an offline `compute_75` check with precise math; **that is not GPU numerical proof**. Real-device release gates exercise exact installed wheel/native bytes, full-volume comparisons, retained coefficients/arithmetic, device sigma/calibration, and constrained-memory convolutions. CUDA artifacts cannot be approved by a CPU-only report. See [deployment and gate requirements](tools/release/DEPLOYMENT.txt).

## Method and code differences

- Preserves the source's finite Cartesian ray rasterization, overwrite order, coverage normalization, twice-`fftshift` construction, and real spatial kernels. The accurate default name is **weighted**: the historical constructor does not call the smooth Meyer helper. Inclusive support-25 and characteristic support-8 families remain distinct.
- Corrects the wrapper's final-lowpass selection, forced single/uint8 precision, unnecessary cube/divisibility restrictions, terminal padding, rectangular gain indexing, even-kernel MATLAB `same` crop, separable convolution ordering, integer metric subtraction, and RMSE/Frobenius naming.
- Uses periodic global pyramid boundaries and zero-extended linear directional convolution. Even kernels crop full convolution at `floor(kernel_length/2)`, not SciPy's different even-kernel `same` convention. Internal terminal extension is a third, explicit boundary policy.
- Keeps the repository direction schedule `8×8/6×6/4×4`, not the paper's `8×8/4×4/4×4`. Fixed-multiplier hard thresholding is **not BayesShrink**. No thresholds are tuned on the evaluation frames.
- A centered-delta sum of discrete kernels establishes linear reconstruction; it does not prove the continuous Parseval theorem. Legacy peak-256 PSNR is `0.0339956976 dB` higher than peak-255 solely by definition, not better denoising.

Shared FFTs, packed spectra, bounded scratch, and streaming remove computational redundancy without changing the baseline. Paper-matched schedules, adaptive/BayesShrink thresholds, explicitly different smooth-window variants, and combined shearlet/local-DCT iterative denoising require separate controlled experiments; they are not silently implemented improvements. The paper's separate video-enhancement routine is absent from this checkout; use the [authors' published demonstrations](https://www.math.uh.edu/~dlabate/software.html).

## Attribution, licensing, and releases

Cite the software revision actually used and [Negi & Labate (2012)](https://doi.org/10.1109/TIP.2012.2183883); supporting methods are [Easley, Labate & Lim (2008)](https://doi.org/10.1016/j.acha.2007.09.003) and [Lu & Do (2007)](https://doi.org/10.1109/TIP.2007.891785). Machine-readable entries: [CITATION.cff](CITATION.cff), [BibTeX](citations.bib).

[Evidence-classified related work](THIRD_PARTY_NOTICES.md#evidence-classified-related-work) distinguishes verified toolbox adaptation (ShearCuda), method applications (medical fusion, video quality, microseismic processing), the different ShearLab 3D construction, and follow-on combined dictionaries. ShearCuda/GPUmat GPL code is prior art, not a copied dependency. No paper figures/PDFs or institutional endorsement are implied.

[MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE) covers authorized new contributions only. It does **not** retroactively license historical MATLAB, coauthor/third-party code, or data. The [component ledger](licensing/provenance.toml), [full notices](THIRD_PARTY_NOTICES.md), and generated locked dependency inventories retain those boundaries. Source-derived Negi/Labate and SurfBox rights remain unresolved; the unused Lim scalar-window helper is absent from the native engine, not relicensed. The inspected NumPy wheel bundles LGPL libquadmath, so the permissive-only closure checker correctly blocks it pending a separate distribution-policy decision; it is not mislabeled BSD.

Release automation builds checksummed platform artifacts, resolves binary dependencies at the advertised OS floor, exercises installed consumers, and requires rights, dependency, CPU/reference, and real-GPU evidence tied to exact artifacts. Protected GitHub environments and PyPI OIDC still require actual owner approval and trusted runners. No tokens, automatic driver installs, paid cloud execution, or unverified publication claims are included.
