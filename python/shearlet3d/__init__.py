"""One native engine for 3D shearlets, generic pyramids and convolution.

Arrays use logical [row, column, frame] indexing and intensities are never
rescaled. Floating precision defaults to float64. CUDA is explicit, optional,
and never falls back to CPU; artifact/device validation is a release gate.
"""
from ._native import (
    __version__, Plan, Coefficients, NoiseCalibration, Pyramid, Volume,
    estimate_sigma, psnr, snr, rmse, frobenius_error, read_volume,
    pyramid_decompose, pyramid_reconstruct, convolve, convolve_separable,
)

__all__ = [
    "__version__", "Plan", "Coefficients", "NoiseCalibration", "Pyramid", "Volume",
    "denoise", "estimate_sigma", "psnr", "snr", "rmse", "frobenius_error",
    "read_volume", "pyramid_decompose", "pyramid_reconstruct", "convolve",
    "convolve_separable", "save_coefficients", "load_coefficients",
    "save_calibration", "load_calibration", "view", "plot_points",
]


def denoise(x, *, sigma=None, backend="cpu", dtype="float64", **plan_options):
    """Denoise without clipping or quantizing; sigma is in the input's units.

    ``multipliers`` and ``calibration`` may be supplied in addition to Plan's
    constructor options. Omitted sigma uses the native sym4/MAD estimator;
    omitted calibration uses the native precision/configuration-aware cache.
    """
    import numpy as np
    multipliers = plan_options.pop("multipliers", None)
    calibration = plan_options.pop("calibration", None)
    if sigma == 0:
        from ._native import denoise_zero
        return denoise_zero(x, backend=backend, dtype=dtype, multipliers=multipliers, **plan_options)
    plan = Plan(np.shape(x), backend=backend, dtype=dtype, **plan_options)
    return plan.denoise(x, sigma=sigma, multipliers=multipliers,
                        calibration=calibration)


def save_coefficients(path, coefficients, *, overwrite=False):
    """Save numeric arrays and UTF-8 metadata to NPZ; CUDA download is explicit here."""
    coefficients.save(path, overwrite=overwrite)


def load_coefficients(path):
    """Load validated NPZ coefficients into host storage; pickle is never used."""
    return Coefficients.load(path)


def save_calibration(path, calibration, *, overwrite=False):
    """Save complete native calibration provenance and gains to NPZ."""
    calibration.save(path, overwrite=overwrite)


def load_calibration(path):
    return NoiseCalibration.load(path)


def view(volume, *, data_range, fps=None):
    """Create optional Matplotlib playback; never opens a GUI implicitly."""
    from .visual import view as _view
    return _view(volume, data_range=data_range, fps=fps)


def plot_points(volume, *, threshold=0.5):
    """Create one optional Matplotlib scatter for a noncubic volume."""
    from .visual import plot_points as _plot_points
    return _plot_points(volume, threshold=threshold)
