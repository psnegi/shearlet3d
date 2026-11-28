# shearlet3d

[![CI](https://github.com/psnegi/shearlet3d/actions/workflows/ci.yml/badge.svg)](https://github.com/psnegi/shearlet3d/actions/workflows/ci.yml)
![License: MIT or Apache-2.0](https://img.shields.io/badge/license-MIT%20%7C%20Apache--2.0-blue)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab?logo=python&logoColor=white)
![Rust](https://img.shields.io/badge/core-Rust-b7410e?logo=rust&logoColor=white)
![CUDA 12](https://img.shields.io/badge/GPU-CUDA%2012-76b900?logo=nvidia&logoColor=white)

A fast implementation of the **3-D discrete shearlet transform** of Negi and Labate
([IEEE TIP 2012](https://doi.org/10.1109/TIP.2012.2183883)) for video and volume data:
a Rust core, a NumPy API, a command-line tool, and an optional NVIDIA GPU backend.

Shearlets split a volume into scales and many orientations, so that edges and moving
surfaces end up in a few large coefficients while noise spreads thinly over all of
them. Thresholding the small ones is a strong, training-free denoiser, and the
coefficients themselves are useful features for anything that cares about oriented
structure in 3-D.

<p align="center">
  <img src="assets/readme/demo.gif" width="840"
       alt="Synthetic demo video playing frame by frame: clean, noisy, and denoised">
</p>

<p align="center"><b>18.6 dB → 31.3 dB PSNR</b> on a synthetic 96×96×48 video with noise σ = 30
(0–255 scale) · <a href="assets/demo/comparison.gif">with residuals</a> · <a href="assets/demo/metrics.json">numbers</a></p>

<p align="center">
  <img src="assets/readme/speed.svg" width="880"
       alt="Denoising a 192×192×192 video: 0.49 s on the GPU, 4.4 s on the CPU (float64), 2.4 s (float32); the original MATLAB code took 741 s in Octave on an older laptop">
</p>

The float64 result matches the original code's PSNR to ten digits (see [Validation](#validation)).

## Install

**Linux, one command.** This checks for Python ≥ 3.10 and a C compiler, installs Rust if
it is missing (it asks first), builds shearlet3d into `.venv` with GPU support when an
NVIDIA driver is present, checks that it works, and runs the demo:

```sh
git clone https://github.com/psnegi/shearlet3d && cd shearlet3d
./install.sh                  # --cpu to skip the GPU, --no-demo to skip the demo
source .venv/bin/activate
```

The demo writes `results/demo/report.html` and an animated `comparison.gif`.

**By hand, any platform.** You need Python ≥ 3.10 and a Rust toolchain (the package is
compiled on install; there is no PyPI wheel yet).

```sh
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # only if you have no Rust
git clone https://github.com/psnegi/shearlet3d && cd shearlet3d
pip install .                  # CPU
pip install ".[cuda12]"        # CPU + NVIDIA GPU (Linux/Windows x86-64)
```

The `cuda12` extra pulls NVIDIA's CUDA 12 runtime wheels, so you need a recent NVIDIA
driver but no CUDA toolkit. A system CUDA 12.x install works too. Check what you got:

```sh
shearlet3d diagnostics --json     # "cuda": {"available": true, ...} if the GPU is usable
shearlet3d demo --output results/demo                      # writes PNG/GIF/HTML report
shearlet3d demo --output results/demo-gpu --backend cuda:0
```

Without Python: `cargo install --path crates/shearlet3d-cli --features cuda` gives the
same `shearlet3d` binary.

## Use

```python
import numpy as np
import shearlet3d as sh

# Any [row, column, frame] array works, e.g. video = np.load("my_video.npy").
video = 128 + 30 * np.random.default_rng(0).standard_normal((96, 96, 48))

# One call. sigma is in the units of your data; leave it out to have it estimated.
clean = sh.denoise(video, sigma=30)

# Reuse a plan when you process many volumes of the same shape.
plan = sh.Plan(video.shape)
clean = plan.denoise(video, sigma=30)

# On an NVIDIA GPU, add backend="cuda:0" (float32 is fastest):
# clean = sh.denoise(video, sigma=30, backend="cuda:0", dtype="float32")

# The transform itself. Mind the size: see "Memory" below.
volume = video[:64, :64, :32]
plan = sh.Plan(volume.shape)
coefficients = plan.forward(volume)
band = coefficients.detail(cone=0, level=0, l2=3, l1=2)     # one oriented band
restored = plan.inverse(coefficients)                        # equals volume to ~1e-13
```

From the shell, on `.npy`, `.npz`, `.mat` (v5), multipage TIFF, or a video file
(`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`; needs FFmpeg, and `--rgb luma` converts colour to grey):

```sh
shearlet3d denoise noisy.npy --sigma 30 --output clean.npy --backend cuda:0 --precision f32
shearlet3d denoise my_clip.mp4 --rgb luma --output clean.npy
shearlet3d transform volume.npy --output coefficients.npz
shearlet3d inverse coefficients.npz --output volume.npy
```

Each command prints a short summary; add `--json` for the full metadata, which is also
saved next to the output. `shearlet3d <command> --help` lists every option. [examples/quickstart.py](examples/quickstart.py)
and the [notebook](examples/quickstart.ipynb) are runnable end to end.

### Real footage

The demo video is synthetic so that every install gives the same numbers. To see the
denoiser on real camera footage, the repository includes 48 frames of an openly licensed
clip, and one script adds noise, denoises it, and writes a GIF/HTML report:

```sh
python examples/real_clip.py                    # add --backend cuda:0 for the GPU (0.12 s)
```

<p align="center">
  <img src="assets/readme/swan.webp" width="880"
       alt="Real footage of a black swan behind a wire fence, playing frame by frame: clean, noisy (PSNR 18.6 dB), and denoised (PSNR 25.9 dB)">
</p>

The clip is "Black swan (Cygnus atratus)" by The Nature Box on Wikimedia Commons,
CC BY-SA 4.0; details and the exact steps used to cut it are in `assets/clips/README.md`.

## How it works

<p align="center">
  <img src="assets/readme/transform.svg" width="880"
       alt="The volume goes through a multiscale pyramid into fine, middle and coarse detail levels and a low-pass band; the levels get 3 cones of 8×8, 6×6 and 4×4 directions: 192 + 108 + 48 = 348 oriented bands, plus one low-pass band">
</p>

The pyramid splits the volume into band-pass levels in the Fourier domain. The three
"cones" are the pyramids of frequency space around the row, column and frame axes;
within each, a grid of shear parameters picks an orientation. The directional filters of
a level sum to a delta, so **reconstruction is just adding the bands back and inverting
the pyramid**, which is why the transform is exactly invertible.

Denoising is the same pipeline with a threshold in the middle:

<p align="center">
  <img src="assets/readme/denoise.svg" width="880"
       alt="Denoising pipeline: noisy video, pyramid, then for each of 348 directions convolve, threshold and add to the level sum, then inverse pyramid, giving the denoised video">
</p>

`gain(direction)` is the response of that filter to unit white noise; it is measured once
per configuration and cached. `k` is 3.3 at the finest level and 3 elsewhere. Coefficients
are thresholded and summed one direction at a time, so denoising never holds all 348
bands in memory.

## Benchmarks

Default transform, synthetic video with σ = 30 noise, median of three warm runs,
GPU times include copying the volume to and from the device.
Intel i7-14700F (28 threads, 16 GB), NVIDIA RTX 5060 Ti 16 GB.

Denoising time in seconds (calibration not included):

| Volume | CPU float64 | CPU float32 | GPU float64 | GPU float32 | PSNR in → out (dB) |
|---|---:|---:|---:|---:|---:|
| 64³  | 0.32 | 0.17 | 0.16 | **0.033** | 18.58 → 28.22 |
| 128³ | 2.16 | 1.34 | 1.48 | **0.20**  | 18.59 → 28.45 |
| 192³ | 4.42 | 2.42 | 2.24 | **0.49**  | 18.59 → 34.81 |
| 256³ | 12.1 | 7.04 | 5.55 | **1.32**  | 18.59 → 34.86 |

All backends and precisions give the same PSNR to the digits shown.

Reproduce on your own machine (no data needed, about ten minutes):

```sh
python benchmarks/bench.py --output benchmarks/measured/my-machine.json
```

Raw numbers for the table above: [benchmarks/measured/i7-14700F_rtx5060ti.json](benchmarks/measured/i7-14700F_rtx5060ti.json).

Things worth knowing when reading these:

- **Use float32 on the GPU.** Consumer GPUs are several times slower in double precision; the
  denoised PSNR is the same to four decimals.
- **The CPU is limited by memory bandwidth, not cores.** Each direction needs an FFT volume
  that does not fit in cache. The CPU path is written to sweep it as few times as possible,
  and stops scaling beyond roughly eight threads.
- **Calibration** (the `gain` table) costs about two denoising passes the first time a
  configuration is used and is cached on disk afterwards.

### Accuracy

Measured by the same benchmark run and by the test suite:

| Check | float64 | float32 |
|---|---:|---:|
| Forward then inverse, relative L2 error (64³) | 1e-15 | 3e-7 |
| GPU vs CPU, forward coefficients, relative | 1e-15 | 6e-7 |
| GPU vs CPU, denoised volume, max difference (range 255) | 5e-13 | a few units at isolated voxels |
| GPU vs CPU, denoised PSNR | identical | within 1e-4 dB |

The float32 row is not a bug: hard thresholding is a step function, so a coefficient
that lands within rounding error of its threshold may be kept on one backend and dropped
on the other. It affects a handful of voxels and no aggregate metric. Results do not
depend on the number of CPU threads.

### Memory

| | 192³ float64 | 192³ float32 |
|---|---:|---:|
| Denoise, CPU (host RAM) | 2.7 GB | 1.4 GB |
| Denoise, GPU (device RAM) | 0.9 GB | 0.5 GB |
| All coefficients from `forward` | 12.8 GB | 6.4 GB |

The transform is about 220× redundant, so `forward` on a large volume is the expensive
operation; `plan.estimate_memory(materialize=True)` tells you before you try. The CPU uses
spare RAM for parallel workers; pass `memory_limit_bytes=` (or `threads=`) to cap it, and
`gpu_memory_limit_bytes=` for the device. When a volume does not fit, the convolutions
fall back to exact overlapping tiles rather than failing or changing the result.

## Validation

**Against the original MATLAB implementation.** The reference code was run in GNU Octave
11.1 and compared stage by stage: 1,791 intermediate arrays per precision (pyramid bands,
filters, coefficients, noise gains, thresholds, reconstructions) agree to 9.3e-10
(float64) and 5.7e-5 (float32), normalised. On the full 192×192×192 *Coastguard* sequence
at σ = 30:

| | PSNR (dB) | SNR (dB) |
|---|---:|---:|
| Original code (Octave) | 27.3196254669 | 20.2568491593 |
| shearlet3d, CPU float64 | 27.3196254669 | 20.2568491593 |

That comparison was made on the previous commit and needs the original sources and test
videos, which are not redistributed here ([summary](benchmarks/evidence-coastguard-192-sigma30-f64.json),
[runner](benchmarks/run.py)). The CPU path has since been rewritten for speed; its output
differs from that commit by at most 8.5e-14 on the demo volume (range 255).

**On every checkout.** `cargo test` (100 tests) and `pytest` (87 tests) cover the pyramid,
filters, convolutions against direct summation, SciPy and PyWavelets cross-checks, I/O
hardening and memory limits.

**On a real GPU.** Ten device tests compare the GPU against the CPU, including the full
default transform in both precisions. They passed on an RTX 5060 Ti (driver 580, CUDA
12.8 and 12.9 runtimes). That is one card on Linux; Windows and other GPUs are untested.

```sh
cargo test --release --workspace --exclude shearlet3d-python
cargo test --release -p shearlet3d-core --features cuda --lib -- --ignored --test-threads=1   # GPU
pip install ".[dev]" && SHEARLET3D_TEST_CUDA=1 pytest                                         # drop the variable without a GPU
```

## Details that matter

- **Axes** are `[row, column, frame]`. Any shape works; volumes are padded internally by
  repeating the last sample and cropped on the way out.
- **σ is in your data's units**: 30 for 0–255 data is 30/255 for 0–1 data. `sigma=None`
  estimates it from the finest wavelet scale.
- **PSNR needs an explicit peak**: `sh.psnr(clean, x, data_range=255)`. One MSE over the
  whole volume, not an average of per-frame PSNRs.
- **The GPU is never used silently, and never silently abandoned.** `backend="cuda:0"` either
  runs on the device or raises an error that says what is missing.
- **Options**: `levels`, `directions`, `filter_sizes`, `filter_kind`, `pyramid_mode`,
  `dtype`, `threads`. The defaults reproduce the original code: 3 levels, 8×8 / 6×6 / 4×4
  directions per cone, filter support 24, pyramid mode 1.5.
- **Also exported**: `pyramid_decompose` / `pyramid_reconstruct` (N-D), `convolve`,
  `convolve_separable`, `estimate_sigma`, `read_volume`, `psnr`, `snr`, `rmse`.

## Differences from the paper and the original code

- The default direction schedule is the original code's 8×8 / 6×6 / 4×4, not the paper's
  8×8 / 4×4 / 4×4. Pass `directions=` to change it.
- Thresholding is the code's fixed-multiplier hard threshold, not BayesShrink.
- Fixed in passing: the original wrapper stored the first high-pass band as its
  "approximation", forced single precision and cubic power-friendly sizes, and computed
  metrics on integer-cast data. PSNR here uses peak 255; the legacy peak-256 figure is
  0.034 dB higher by definition.
- Not included: the paper's video-enhancement routine, and the combined
  shearlet + local-DCT denoiser. See the [authors' software page](https://www.math.uh.edu/~dlabate/software.html).
- This is not ShearLab 3D, which is a different construction.

## Citing

If you use this in research, please cite the method and the software revision you ran:

```bibtex
@article{NegiLabate2012,
  author  = {Negi, Pooran Singh and Labate, Demetrio},
  title   = {3-D Discrete Shearlet Transform and Video Processing},
  journal = {IEEE Transactions on Image Processing},
  volume  = {21}, number = {6}, pages = {2944--2954}, year = {2012},
  doi     = {10.1109/TIP.2012.2183883}
}
```

More entries, including the 2-D shearlet and surfacelet-pyramid papers this builds on, are
in [citations.bib](citations.bib) and [CITATION.cff](CITATION.cff).

## License

MIT or Apache-2.0, at your option ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)).

shearlet3d is written by Pooran Singh Negi and Demetrio Labate. It builds on their original
3-D shearlet MATLAB code and on the SurfBox multiscale pyramid by Yue M. Lu and Minh N. Do.
Notices for third-party code are in `THIRD_PARTY_NOTICES.md`.

The optional GPU backend loads NVIDIA's CUDA libraries at run time. They are installed
from NVIDIA's own packages under NVIDIA's license; none are bundled with shearlet3d.
