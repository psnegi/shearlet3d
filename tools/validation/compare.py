#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare numeric fixtures with raw errors and declared report-only scaling."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

TOLERANCES = {"f64": (1e-8, 1e-9), "f32": (1e-4, 1e-5)}


def strict_value(value: Any) -> Any:
    """Represent undefined/infinite scientific values without invalid JSON NaN."""
    if isinstance(value, dict):
        return {str(key): strict_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return strict_value(value.tolist())
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return {"state": "undefined"}
        if np.isposinf(value):
            return {"state": "positive-infinity"}
        if np.isneginf(value):
            return {"state": "negative-infinity"}
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def compare_arrays(reference: np.ndarray, candidate: np.ndarray, *, input_peak: float,
                   dtype: str, fourier: bool = False, exact: bool = False) -> dict[str, Any]:
    if dtype not in TOLERANCES:
        raise ValueError(f"Unsupported comparison precision: {dtype}")
    result: dict[str, Any] = {"reference_shape": list(reference.shape),
                              "candidate_shape": list(candidate.shape), "exact": exact,
                              "fourier": fourier, "dtype_tolerance": dtype}
    if reference.shape != candidate.shape:
        return {**result, "passed": False, "reason": "shape mismatch"}
    if not np.all(np.isfinite(reference)) or not np.all(np.isfinite(candidate)):
        return {**result, "passed": False, "reason": "nonfinite tensor"}
    if reference.size == 0:
        return {**result, "passed": True, "raw_max_abs": 0.0, "raw_l2": 0.0,
                "raw_relative_l2": 0.0, "normalization": 1.0}
    # Widen integer arrays before subtraction; preserve complex spectra.
    promoted = np.complex128 if np.iscomplexobj(reference) or np.iscomplexobj(candidate) else np.float64
    a, b = reference.astype(promoted, copy=False), candidate.astype(promoted, copy=False)
    delta = a-b
    raw_l2 = float(np.linalg.norm(delta.ravel()))
    reference_l2 = float(np.linalg.norm(a.ravel()))
    scale = max(1.0, float(input_peak))
    if fourier:
        scale *= float(np.sqrt(reference.size))
    rtol, atol = TOLERANCES[dtype]
    passed = np.array_equal(reference, candidate) if exact else np.allclose(a/scale,b/scale,rtol=rtol,atol=atol)
    return strict_value({**result, "passed": bool(passed), "rtol": 0 if exact else rtol,
                         "atol": 0 if exact else atol, "normalization": scale,
                         "raw_max_abs": float(np.max(np.abs(delta))), "raw_l2": raw_l2,
                         "raw_relative_l2": raw_l2/reference_l2 if reference_l2 else (0 if raw_l2 == 0 else float("inf")),
                         "normalized_max_abs": float(np.max(np.abs(delta)))/scale})


def image_metrics(clean: np.ndarray, candidate: np.ndarray, peak: float = 255.0) -> dict[str, Any]:
    if clean.shape != candidate.shape or clean.ndim != 3 or clean.size == 0:
        raise ValueError("Metrics require nonempty equal [row,column,frame] volumes")
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Peak must be finite and positive")
    clean = clean.astype(np.float64,copy=False)
    candidate = candidate.astype(np.float64,copy=False)
    if not np.all(np.isfinite(clean)) or not np.all(np.isfinite(candidate)):
        raise ValueError("Metrics cannot conceal nonfinite volume samples")
    delta = candidate-clean
    squared = delta*delta
    signal_squared = clean*clean

    def aggregate(error_energy: float, signal_energy: float, count: int) -> dict[str, Any]:
        mse = error_energy/count
        with np.errstate(divide="ignore", invalid="ignore"):
            psnr = float(10*np.log10(peak*peak/mse)) if mse else float("inf")
            snr = float(10*np.log10(signal_energy/error_energy)) if error_energy else (float("inf") if signal_energy else float("nan"))
        return {"mse": mse, "rmse": float(np.sqrt(mse)), "frobenius_error": float(np.sqrt(error_energy)),
                "psnr_db": psnr, "snr_db": snr}

    volume = aggregate(float(np.sum(squared)),float(np.sum(signal_squared)),clean.size)
    frames = [aggregate(float(np.sum(squared[:,:,frame])),float(np.sum(signal_squared[:,:,frame])),clean.shape[0]*clean.shape[1])
              for frame in range(clean.shape[2])]
    return strict_value({"peak": peak, "peak_definition": "fixed intensity peak, not observed sample maximum",
                         "volume": volume, "per_frame": [{"frame_one_based": k+1,**row} for k,row in enumerate(frames)]})


def quality_gate(reference_metrics: dict[str, Any], native_metrics: dict[str, Any]) -> dict[str, Any]:
    expected=reference_metrics["volume"]["psnr_db"]
    actual=native_metrics["volume"]["psnr_db"]
    if isinstance(expected,(int,float)) and isinstance(actual,(int,float)):
        loss=float(expected-actual)
        roundoff=float(np.spacing(max(1.0,abs(expected),abs(actual))))
        return {"passed":loss <= 0.05+roundoff,"reference_minus_native_psnr_db":loss,
                "maximum_unexplained_loss_db":0.05,"comparison_roundoff_allowance_db":roundoff}
    if expected==actual=={"state":"positive-infinity"}:
        return {"passed":True,"reference_minus_native_psnr_db":0,"maximum_unexplained_loss_db":0.05}
    if isinstance(expected,(int,float)) and actual=={"state":"positive-infinity"}:
        return {"passed":True,"reference_minus_native_psnr_db":{"state":"negative-infinity"},"maximum_unexplained_loss_db":0.05}
    return {"passed":False,"reason":"nonfinite/undefined PSNR requires explicit review","reference":expected,"native":actual}


def compare_archives(reference: Path, candidate: Path, *, input_peak: float, dtype: str,
                     fourier: bool = False, exact: bool = False,
                     allowed_extra_keys: tuple[str, ...] = (),
                     allowed_diagnostic_prefixes: tuple[str, ...] = ()) -> dict[str, Any]:
    if not candidate.is_file():
        return {"passed": False, "reason": "candidate archive missing", "path": str(candidate)}
    comparisons = {}
    with np.load(reference,allow_pickle=False) as expected, np.load(candidate,allow_pickle=False) as observed:
        expected_keys, observed_keys = set(expected.files),set(observed.files)
        for key in sorted(expected_keys):
            if key not in observed_keys:
                comparisons[key] = {"passed": False,"reason":"candidate key missing"}
                continue
            comparisons[key] = compare_arrays(expected[key],observed[key],input_peak=input_peak,dtype=dtype,
                                               fourier=(fourier and key.startswith("band_")) or key.startswith("mask_"),exact=exact)
        extras = sorted(observed_keys-expected_keys)
    diagnostics = [key for key in extras if key.startswith(allowed_diagnostic_prefixes)]
    unexpected = [key for key in extras if key not in allowed_extra_keys and key not in diagnostics]
    return {"passed": bool(comparisons) and all(row["passed"] for row in comparisons.values()) and not unexpected,
            "arrays": comparisons,"candidate_extra_keys":extras,"unexpected_extra_keys":unexpected,
            "unpaired_diagnostics": {key:"not source-parity-proven: historical real projection prevents raw-mask recovery"
                                     for key in diagnostics}}


def compare_fixture_directories(reference: Path, candidate: Path, dtype: str) -> dict[str, Any]:
    comparisons = {}
    for path in sorted(reference.glob("*.npz")):
        name = path.name
        # Thresholded outputs have their own quality gate; no continuity claim.
        if name in ("result.npz","thresholded_coefficients.npz","wrapper.npz","shared.npz"):
            continue
        peak = 1.0
        if name.startswith("pyramid_m"):
            with np.load(path,allow_pickle=False) as arrays:
                peak = float(np.max(np.abs(arrays["input"])))
        elif (reference/"shared.npz").is_file() and (name.startswith("pyramid_observation") or name.startswith("reference_coefficients")):
            with np.load(reference/"shared.npz",allow_pickle=False) as shared:
                peak = float(np.max(np.abs(shared["observation"])))
        comparison_dtype = "f32" if "_single_" in name else "f64" if "_double_" in name else dtype
        comparisons[name] = compare_archives(path,candidate/name,input_peak=peak,dtype=comparison_dtype,
                                             fourier="_F_" in name,exact=name.startswith("geometry_"),
                                             allowed_extra_keys=("metadata_json",) if name=="reference_coefficients.npz" else (),
                                             allowed_diagnostic_prefixes=("mask_",) if name.startswith(("filter_","schedule_")) else ())
    return {"passed": bool(comparisons) and all(row["passed"] for row in comparisons.values()),
            "dtype":dtype,"tolerance_rule":"divide by max(1,max(abs(input))); full spectra additionally by sqrt(band samples)",
            "archives":comparisons}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--native",type=Path,required=True)
    parser.add_argument("--dtype",choices=TOLERANCES,default="f64")
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    result = compare_fixture_directories(args.reference,args.native,args.dtype)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(strict_value(result),indent=2,allow_nan=False)+"\n")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
