"""Run after installing the wheel: python examples/quickstart.py.

No downloads, Matplotlib, reference runtime, or external media tool required.
Use `shearlet3d demo --output results/demo` for the full documented synthetic
motion experiment and generated HTML/PNG/GIF report.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import shearlet3d as sh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/quickstart"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    row, column, frame = np.indices((25, 29, 13), dtype=np.float64)
    clean = 25 + row + 0.5 * column + 40 * ((row - 9 - frame / 4) ** 2 + (column - 14) ** 2 < 16)
    noise = np.random.default_rng(0).standard_normal(clean.shape)
    noisy = clean + 10 * noise
    # Small explicit directional schedule for an interactive example. The full
    # three-level 8x8/6x6/4x4 schedule is used by the native public demo.
    plan = sh.Plan(clean.shape, levels=1, directions=[(2, 2)], filter_sizes=[6])
    coefficients = plan.forward(noisy)
    reconstructed = plan.inverse(coefficients)
    np.testing.assert_allclose(reconstructed, noisy, rtol=1e-10, atol=1e-10)
    calibration = plan.calibrate(noise)
    denoised = plan.denoise(noisy, sigma=10, calibration=calibration)
    coefficients.save(args.output / "coefficients.npz")
    calibration.save(args.output / "calibration.npz")
    np.save(args.output / "denoised.npy", denoised)
    metrics = {
        "noisy_psnr": sh.psnr(clean, noisy, data_range=255),
        "denoised_psnr": sh.psnr(clean, denoised, data_range=255),
        "denoised_snr_db": sh.snr(clean, denoised),
        "denoised_rmse": sh.rmse(clean, denoised),
        "configuration": coefficients.metadata,
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
