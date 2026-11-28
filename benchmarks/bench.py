#!/usr/bin/env python3
"""Speed, accuracy and memory of shearlet3d on this machine. No downloads.

    python benchmarks/bench.py                      # CPU, plus cuda:0 if it works
    python benchmarks/bench.py --sizes 64 128       # quicker
    python benchmarks/bench.py --output benchmarks/measured/my-machine.json

Every (size, backend, precision) case runs in its own process so that peak
memory is per case. The signal is a deterministic synthetic video (moving disc,
drifting edge, texture) on a [0, 255] scale with Gaussian noise of sigma 30,
denoised with the default transform. Timings are wall-clock; "denoise" is the
median of warm repeats on an already-built plan and includes host<->device
transfers on the GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

SIGMA = 30.0


def signal(n: int):
    import numpy as np
    r, c, f = np.indices((n, n, n), dtype=np.float64) / n
    clean = 30 + 60 * r + 40 * c
    clean += 90 * (((r - 0.35 - f / 4) ** 2 + (c - 0.5) ** 2) < 0.025)      # moving disc
    clean += 60 * (np.abs(r - c + f / 2) < 0.03)                              # drifting edge
    clean += 15 * np.sin(40 * r) * np.sin(31 * c + 6 * f)                     # texture
    noise = np.random.default_rng(0).standard_normal(clean.shape)
    return clean, clean + SIGMA * noise


def case(n: int, backend: str, dtype: str, repeats: int, threads: int | None) -> dict:
    """Runs in a child process; prints one JSON object."""
    import resource
    import numpy as np
    import shearlet3d as sh

    clean, noisy = signal(n)
    observed = noisy.astype(dtype)
    start = time.perf_counter()
    plan = sh.Plan(observed.shape, backend=backend, dtype=dtype, threads=threads)
    plan_seconds = time.perf_counter() - start
    start = time.perf_counter()
    calibration = plan.calibrate(seed=0, recalibrate=True)
    calibration_seconds = time.perf_counter() - start
    denoised = plan.denoise(observed, sigma=SIGMA, calibration=calibration)   # warm-up
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        denoised = plan.denoise(observed, sigma=SIGMA, calibration=calibration)
        times.append(time.perf_counter() - start)
    memory = plan.estimate_memory()
    result = {
        "shape": [n, n, n], "backend": backend, "dtype": dtype,
        "plan_seconds": plan_seconds, "calibration_seconds": calibration_seconds,
        "denoise_seconds": statistics.median(times), "denoise_seconds_all": times,
        "megavoxels_per_second": n ** 3 / 1e6 / statistics.median(times),
        "psnr_noisy": sh.psnr(clean, noisy, data_range=255), "psnr_denoised": sh.psnr(clean, denoised, data_range=255),
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "device_bytes": memory["device_bytes"],
    }
    scratch = os.environ.get("SHEARLET3D_BENCH_SCRATCH")
    if scratch:
        np.save(Path(scratch) / f"{n}-{backend.replace(':', '')}-{dtype}.npy", denoised)
    if n <= 64:   # all coefficients of a 64^3 volume fit in memory: check analysis -> synthesis
        reconstructed = plan.inverse(plan.forward(observed))
        result["reconstruction_max_error"] = float(np.abs(reconstructed.astype(np.float64) - observed).max())
        result["reconstruction_relative_l2"] = float(np.linalg.norm(reconstructed.astype(np.float64) - observed) / np.linalg.norm(observed))
    return result


def run_case(n, backend, dtype, repeats, threads, scratch):
    command = [sys.executable, __file__, "--case", str(n), backend, dtype, "--repeats", str(repeats)]
    if threads:
        command += ["--threads", str(threads)]
    done = subprocess.run(command, capture_output=True, text=True, env={**os.environ, "SHEARLET3D_BENCH_SCRATCH": str(scratch)})
    if done.returncode:
        return {"shape": [n, n, n], "backend": backend, "dtype": dtype, "error": done.stderr.strip().splitlines()[-1]}
    return json.loads(done.stdout.splitlines()[-1])


def environment() -> dict:
    import numpy as np
    import shearlet3d as sh
    cpu = platform.processor()
    try:
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
    except (OSError, StopIteration):
        pass
    info = {"shearlet3d": sh.__version__, "numpy": np.__version__, "python": platform.python_version(),
            "os": platform.platform(), "cpu": cpu, "logical_cpus": os.cpu_count()}
    try:
        info["commit"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
        info["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                     capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    diagnostics = subprocess.run([sys.executable, "-m", "shearlet3d", "diagnostics", "--json"], capture_output=True, text=True)
    if diagnostics.returncode == 0:
        info["cuda"] = json.loads(diagnostics.stdout).get("cuda")
    return info


def table(results) -> str:
    rows = ["| Volume | Backend | Precision | Denoise (s) | Mvoxel/s | Calibrate (s) | PSNR in → out (dB) | Host RSS | GPU mem |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        shape = "×".join(map(str, r["shape"]))
        if "error" in r:
            rows.append(f"| {shape} | {r['backend']} | {r['dtype']} | failed: {r['error']} | | | | | |")
            continue
        gpu = f"{r['device_bytes'] / 2**30:.2f} GB" if r["device_bytes"] else "—"
        rows.append(f"| {shape} | {r['backend']} | {r['dtype']} | {r['denoise_seconds']:.3f} | {r['megavoxels_per_second']:.1f} | "
                    f"{r['calibration_seconds']:.2f} | {r['psnr_noisy']:.2f} → {r['psnr_denoised']:.2f} | "
                    f"{r['peak_rss_bytes'] / 2**30:.2f} GB | {gpu} |")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 192, 256])
    parser.add_argument("--backends", nargs="+", help="default: cpu, and cuda:0 when it initialises")
    parser.add_argument("--dtypes", nargs="+", default=["float64", "float32"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--output", type=Path, default=Path("results/bench.json"))
    parser.add_argument("--case", nargs=3, metavar=("N", "BACKEND", "DTYPE"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.case:
        n, backend, dtype = args.case
        print(json.dumps(case(int(n), backend, dtype, args.repeats, args.threads)))
        return

    import tempfile
    import numpy as np
    info = environment()
    backends = args.backends or (["cpu", "cuda:0"] if (info.get("cuda") or {}).get("available") else ["cpu"])
    results, agreement = [], []
    with tempfile.TemporaryDirectory() as scratch:
        for n in args.sizes:
            for backend in backends:
                for dtype in args.dtypes:
                    result = run_case(n, backend, dtype, args.repeats, args.threads, scratch)
                    results.append(result)
                    print(json.dumps({k: v for k, v in result.items() if k != "denoise_seconds_all"}), flush=True)
            # How far apart are the backends and precisions on the same input?
            reference = Path(scratch) / f"{n}-cpu-float64.npy"
            if reference.exists():
                expected = np.load(reference)
                for other in sorted(Path(scratch).glob(f"{n}-*.npy")):
                    if other != reference:
                        difference = np.load(other).astype(np.float64) - expected
                        agreement.append({"shape": [n, n, n], "case": other.stem.split("-", 1)[1], "against": "cpu-float64",
                                          "max_abs": float(np.abs(difference).max()), "rms": float(np.sqrt((difference ** 2).mean()))})
            for path in Path(scratch).glob("*.npy"):
                path.unlink()
    report = {"environment": info, "sigma": SIGMA, "data_range": 255, "repeats": args.repeats, "results": results, "agreement": agreement}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("\n" + table(results))
    print("\nDifference from CPU float64 on the same input (intensity units, signal range 255):")
    for row in agreement:
        print(f"  {'×'.join(map(str, row['shape']))} {row['case']:<16} max {row['max_abs']:.3g}  rms {row['rms']:.3g}")
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
