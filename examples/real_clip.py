#!/usr/bin/env python3
"""Denoise a piece of real video: the black swan clip in assets/clips/.

    python examples/real_clip.py                    # CPU
    python examples/real_clip.py --backend cuda:0   # NVIDIA GPU

Adds Gaussian noise (sigma 30 on the 0-255 scale) to 48 greyscale frames of real
footage, denoises them, prints the PSNR, and writes clean/noisy/denoised arrays and
a GIF/HTML report to results/black-swan/. The clip is CC BY-SA 4.0, "The Nature
Box" via Wikimedia Commons; see assets/clips/README.md.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import shearlet3d as sh

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--sigma", type=float, default=30.0, help="noise level on the 0-255 scale")
    parser.add_argument("--output", type=Path, default=ROOT / "results/black-swan")
    args = parser.parse_args()

    clean = np.load(ROOT / "assets/clips/black-swan.npz")["X"].astype(np.float64)   # [row, column, frame]
    noisy = clean + args.sigma * np.random.default_rng(0).standard_normal(clean.shape)

    dtype = "float32" if args.backend.startswith("cuda") else "float64"
    plan = sh.Plan(clean.shape, backend=args.backend, dtype=dtype)
    plan.calibrate()                                   # once per shape/configuration, then cached
    start = time.perf_counter()
    denoised = plan.denoise(noisy, sigma=args.sigma).astype(np.float64)
    seconds = time.perf_counter() - start

    before = sh.psnr(clean, noisy, data_range=255)
    after = sh.psnr(clean, denoised, data_range=255)
    rows, cols, frames = clean.shape
    print(f"black swan clip: {rows}×{cols}×{frames}, noise σ = {args.sigma:g}, {args.backend} {dtype}")
    print(f"  PSNR      {before:.2f} dB → {after:.2f} dB")
    print(f"  time      {seconds:.2f} s")

    args.output.mkdir(parents=True, exist_ok=True)
    for name, array in [("clean", clean), ("noisy", noisy), ("denoised", denoised)]:
        np.save(args.output / f"{name}.npy", array)
    metrics = {"clip": "assets/clips/black-swan.npz (CC BY-SA 4.0, The Nature Box)", "sigma": args.sigma,
               "noise_seed": 0, "backend": args.backend, "dtype": dtype, "denoise_seconds": seconds,
               "psnr_noisy": before, "psnr_denoised": after, "data_range": 255}
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    subprocess.run([sys.executable, "-m", "shearlet3d", "report", "--input", str(args.output), "--fps", "24",
                    "--label", f"BLACK SWAN SIGMA={args.sigma:g}", "--overwrite"], check=True)
    print(f"  report    {args.output / 'report.html'}   animation: {args.output / 'comparison.gif'}")


if __name__ == "__main__":
    main()
