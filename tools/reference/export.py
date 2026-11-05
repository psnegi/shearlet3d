#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run the pinned, private GNU Octave oracle; never emulate it with Python.

Example: python tools/reference/export.py --reference .reference/upstream \
    --output .reference/fixtures --shape 48,72,24 --seed 0 --calibration-seed 1729

Developer-only dependencies: NumPy, SciPy, GNU Octave (jsondecode/jsonencode).
The only staged upstream numerical edit is inplaceprod(A,B) -> A=A.*B.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tools.reference.process import positive_seconds, run_logged
PIN = "b5111438446454a9b95770c6f0da410965628409"
UPSTREAM = "https://github.com/psnegi/3dshearlet"
CACHE_SHA256 = "8ad86f8e79618bc102df138f0217eac318210c9491fc20e86278724e9b8aa312"
CACHE_REL = "DenoiseDemo/nsstScalarsData3886644.mat"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def acquire_reference(reference: Path, acquire: bool = False, require_cache: bool = False) -> dict[str, Any]:
    manifest = json.loads((HERE / "pinned_sources.json").read_text(encoding="utf-8"))
    if manifest["commit"] != PIN:
        raise RuntimeError("Pinned source manifest revision disagrees with exporter")
    if not reference.exists():
        if not acquire:
            raise RuntimeError(f"Pinned private reference missing: {reference}. Supply it or use --acquire; "
                               "datasets are never downloaded by this driver.")
        reference.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--filter=blob:none", "--no-checkout", UPSTREAM, str(reference)], check=True)
        # Exact source-only sparse patterns prevent any dataset/cache/binary blob
        # from being fetched by checkout. Never use a full checkout to acquire.
        patterns = "".join("/"+relative+"\n" for relative in manifest["sha256"])
        subprocess.run(["git", "-C", str(reference), "sparse-checkout", "set", "--no-cone", "--stdin"],
                       input=patterns, text=True, check=True)
        subprocess.run(["git", "-C", str(reference), "checkout", "--detach", PIN], check=True)
    result = subprocess.run(["git", "-C", str(reference), "rev-parse", "HEAD"],
                            check=True, text=True, capture_output=True)
    if result.stdout.strip() != PIN:
        raise RuntimeError(f"Reference HEAD must be detached at {PIN}; refusing to mutate an existing checkout")
    for relative, expected in manifest["sha256"].items():
        source = reference / relative
        if source.is_symlink() or not source.is_file() or sha256(source) != expected:
            raise RuntimeError(f"Pinned SHA-256 verification failed: {relative}. Restore the pinned bytes privately.")
    cache = reference / CACHE_REL
    if cache.exists():
        if cache.is_symlink() or not cache.is_file() or sha256(cache) != CACHE_SHA256:
            raise RuntimeError(f"Pinned calibration cache SHA-256 verification failed: {cache}")
    elif require_cache:
        raise RuntimeError(f"repository-cached requires the locally supplied pinned cache: {cache}. "
                           "It is never downloaded; recalibrated synthetic validation does not require it.")
    return manifest


def octave_executable(requested: str | None) -> str:
    candidate = requested or os.environ.get("OCTAVE") or shutil.which("octave-cli") or shutil.which("octave")
    if not candidate:
        raise RuntimeError("GNU Octave is required for a genuine numerical reference. Install octave-cli "
                           "or pass --octave /path/to/private/octave-wrapper (or set OCTAVE). "
                           "No MATLAB/Python substitute or legacy binary will be executed.")
    resolved = shutil.which(candidate)
    if not resolved:
        raise RuntimeError(f"Octave executable is not executable or not found: {candidate}")
    return str(Path(resolved).resolve())


def prepare_stage(reference: Path, stage: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    stage.mkdir(mode=0o700, parents=True, exist_ok=False)
    # Positive allowlist: no MEX/OCT/object/so/DLL/archive/data artifact is copied.
    for relative in manifest["sha256"]:
        source = reference / relative
        if source.suffix != ".m":
            raise RuntimeError(f"Non-M-file in source allowlist: {relative}")
        destination = stage / relative
        destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        if sha256(destination) != manifest["sha256"][relative]:
            raise RuntimeError(f"Reference changed while staging: {relative}; no numerical invocation is safe")
    adapter = stage / "CONVNFFT_Folder/convnfft.m"
    original = adapter.read_bytes()
    needle = b"inplaceprod(A,B);"
    if original.count(needle) != 1:
        raise RuntimeError("Expected exactly one pinned CPU inplaceprod call; refusing broad adaptation")
    adapted = original.replace(needle, b"A=A.*B;")
    adapter.write_bytes(adapted)
    return {"file": "CONVNFFT_Folder/convnfft.m", "original_sha256": hashlib.sha256(original).hexdigest(),
            "adapted_sha256": hashlib.sha256(adapted).hexdigest(),
            "old": "inplaceprod(A,B);", "new": "A=A.*B;", "occurrences": 1,
            "scope": "private CPU numerical multiplication only; no upstream file modified"}


def convert_raw(raw: Path, output: Path, keep_mat: bool) -> dict[str, Any]:
    try:
        import numpy as np
        from scipy.io import loadmat
    except ImportError as exc:
        raise RuntimeError("Reference MAT conversion requires developer dependencies: python -m pip install numpy scipy") from exc
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest.pop("arrays")
    if isinstance(entries, dict):
        entries = [entries]
    groups: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        groups.setdefault(entry["group"], []).append(entry)
    archives = {}
    for group, records in groups.items():
        arrays = {}
        for entry in records:
            value = loadmat(raw / entry["file"], variable_names=["data"])["data"]
            if value.dtype.hasobject:
                raise RuntimeError(f"Non-numeric reference tensor: {entry['file']}")
            if entry["key"] == "lowpass_gain":
                arrays[entry["key"]] = np.asarray(value).reshape(())
            else:
                arrays[entry["key"]] = np.ascontiguousarray(value)
        if group == "shared":
            cfg = manifest["configuration"]
            state = manifest["shearlet"]
            provenance = {"reference_commit": PIN, "reference_engine": "GNU Octave",
                          "protocol": cfg["protocol"], "observation_seed": cfg["seed"],
                          "calibration_seed": cfg["calibration_seed"],
                          "sigma": cfg["sigma"],
                          "observation_noise_definition": "actual unit-scale Gaussian tensor; observation=clean+sigma*observation_noise without clipping",
                          "calibration_origin": state["calibration_origin"],
                          "calibration_tensor_consumed_by_gain_estimator": state["calibration_tensor_consumed_by_gain_estimator"],
                          "observation_rng_state": state["observation_rng_state"],
                          "calibration_pre_call_rng_state": state["calibration_pre_call_rng_state"],
                          "source_data_sha256": sha256(Path(cfg["input_mat"])) if cfg["input_mat"] else None,
                          "tensor_hash_rule": "SHA-256 over uncompressed C-order numeric bytes"}
            for name in ("clean", "observation", "observation_noise", "calibration_noise"):
                provenance[name+"_sha256"] = hashlib.sha256(arrays[name].tobytes(order="C")).hexdigest()
            arrays["metadata_json"] = np.frombuffer(json.dumps(provenance, allow_nan=False).encode("utf-8"), dtype=np.uint8)
        target = output / f"{group}.npz"
        np.savez_compressed(target, **arrays)
        archives[target.name] = {"sha256": sha256(target), "bytes": target.stat().st_size,
                                 "arrays": [{"key": key, "shape": list(value.shape),
                                             "dtype": str(value.dtype),
                                             "sha256_c_order_bytes": hashlib.sha256(value.tobytes(order="C")).hexdigest()}
                                            for key, value in arrays.items()]}
        if group == "result":
            np.save(output / "denoised.npy", arrays["denoised"], allow_pickle=False)
    manifest["archives"] = archives
    manifest["array_layout"] = "C-order logical [row,column,frame]; no axis reversal"
    manifest["fourier_normalization"] = "raw unnormalized forward FFT spectra; tolerance normalization is report-only"
    if not keep_mat:
        shutil.rmtree(raw)
    return manifest


def export_reference(*, reference: Path, output: Path, shape: tuple[int, int, int] = (48, 72, 24),
                     seed: int = 0, calibration_seed: int = 1729, sigma: float = 30,
                     protocol: str = "recalibrated", operation: str = "fixtures",
                     input_mat: Path | None = None, input_key: str = "X", octave: str | None = None,
                     data_class: str = "double", warm_repeats: int = 3,
                     acquire: bool = False, keep_mat: bool = False, threads: int | None = None,
                     timeout: float = 7200) -> dict[str, Any]:
    timeout = positive_seconds(timeout)
    if len(shape) != 3 or any(n <= 0 or n % 24 for n in shape):
        raise ValueError("Pinned three-level mode-1.5 reference requires three positive multiples of 24")
    if warm_repeats < 1:
        raise ValueError("At least one warm repeat is required")
    if threads is not None and threads < 1:
        raise ValueError("Threads must be positive")
    if protocol not in ("repository-cached", "recalibrated"):
        raise ValueError("Unknown calibration protocol")
    if not (sigma >= 0 and sigma < float("inf")):
        raise ValueError("Sigma must be finite and nonnegative")
    if operation not in ("fixtures", "case") or data_class not in ("single", "double"):
        raise ValueError("Unsupported reference operation or precision")
    reference = reference.resolve()
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"Output directory is nonempty: {output}; choose a fresh private destination")
    executable = octave_executable(octave)
    # Discover missing conversion dependency before launching an expensive oracle.
    try:
        import numpy  # noqa: F401
        import scipy.io  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Install reference-only developer dependencies: python -m pip install numpy scipy") from exc
    source_manifest = acquire_reference(reference, acquire, require_cache=protocol == "repository-cached")
    harness_hashes = {name: sha256(HERE / name) for name in ("export.py", "export_reference.m", "pinned_sources.json")}
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(output, 0o700)
    raw = output / "raw_mat"
    raw.mkdir(mode=0o700)
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="shearlet-private-reference-", dir=output) as temporary:
        stage = Path(temporary) / "source"
        adapter = prepare_stage(reference, stage, source_manifest)
        cfg = {"operation": operation, "stage": str(stage), "raw_output": str(raw),
               "shape": list(shape), "seed": seed, "calibration_seed": calibration_seed,
               "sigma": sigma, "protocol": protocol, "data_class": data_class,
               "warm_repeats": warm_repeats, "threads": threads, "cache_path": str(reference / CACHE_REL),
               "input_mat": str(input_mat.resolve()) if input_mat else "", "input_key": input_key}
        config_path = Path(temporary) / "config.json"
        write_json(config_path, cfg)
        # Untrusted paths are MATLAB-quoted; shell=False throughout.
        quote = lambda value: str(value).replace("'", "''")
        expression = f"addpath('{quote(HERE)}'); export_reference('{quote(config_path)}');"
        command = [executable, "--no-gui", "--quiet", "--no-init-file", "--no-site-file", "--eval", expression]
        env = os.environ.copy()
        for name in ("OCTAVE_PATH", "MATLABPATH", "OCTAVE_INITFILE", "OCTAVE_SITE_INITFILE"):
            env.pop(name, None)
        env["OCTAVE_HISTFILE"] = os.devnull
        time_exe = shutil.which("/usr/bin/time")
        rss_path = output / "process_peak_rss_kib.txt"
        invocation = ([time_exe, "-f", "%M", "-o", str(rss_path)] + command) if time_exe and sys.platform.startswith("linux") else command
        process_start = time.perf_counter()
        print(f"[reference] Octave started; deadline {timeout:g}s; logs {output}", flush=True)
        write_json(output / "execution.json", {"status": "running", "stage": "true-octave-reference", "timeout_seconds": timeout})
        try:
            execution = run_logged(invocation, cwd=temporary, env=env,
                       stdout_path=output / "octave.stdout.log", stderr_path=output / "octave.stderr.log",
                       timeout=timeout, stage="true-octave-reference")
        except BaseException as exc:
            write_json(output / "execution.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       "stage": "true-octave-reference", "error": str(exc), "process": getattr(exc, "details", None)})
            raise
        write_json(output / "execution.json", {"status": "partial", "stage": "archive-conversion", "process": execution})
        elapsed = time.perf_counter() - process_start
        peak_rss: Any = {"state": "unavailable", "reason": "per-process RSS measurement unavailable"}
        if rss_path.is_file():
            try:
                peak_rss = int(rss_path.read_text().strip()) * 1024
            except ValueError:
                peak_rss = {"state": "unavailable", "reason": "RSS measurement did not return integer KiB"}
        result = convert_raw(raw, output, keep_mat)
        # Do not preserve ephemeral absolute stage paths as executable configuration.
        result["configuration"].pop("stage", None)
        result["configuration"].pop("raw_output", None)
        result["configuration"].pop("cache_path", None)
        result["provenance"] = {"upstream": UPSTREAM, "commit": PIN,
                                "source_sha256": source_manifest["sha256"], "adapter": adapter,
                                "harness_sha256": harness_hashes,
                                "cache_expected_sha256": CACHE_SHA256,
                                "cache_sha256": CACHE_SHA256 if (reference / CACHE_REL).is_file() else None,
                                "reference_kind": "actual GNU Octave invocation",
                                "staging_policy": "verified M-files only; no historical binary artifacts",
                                "reference_process_wall_seconds": elapsed,
                                "reference_total_including_staging_and_io_seconds": time.perf_counter() - start,
                                "process_peak_rss_bytes": peak_rss,
                                "peak_device_memory_bytes": 0,
                                "backend": "GNU Octave CPU, no legacy MEX/OCT execution",
                                "input_sha256": sha256(input_mat) if input_mat else None,
                                "rights": "private validation only; upstream/data redistribution permission not implied"}
        write_json(output / "manifest.json", result)
        write_json(output / "execution.json", {"status": "completed", "stage": "complete", "process": execution,
                   "manifest_sha256": sha256(output / "manifest.json")})
        print(f"[reference] Complete: {output / 'manifest.json'}", flush=True)
        return result


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--reference", type=Path, default=Path(".reference/upstream"))
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--shape", default="48,72,24")
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--calibration-seed", type=int, default=1729)
    result.add_argument("--sigma", type=float, default=30)
    result.add_argument("--protocol", choices=["repository-cached", "recalibrated"], default="recalibrated")
    result.add_argument("--operation", choices=["fixtures", "case"], default="fixtures")
    result.add_argument("--input-mat", type=Path)
    result.add_argument("--input-key", default="X")
    result.add_argument("--octave")
    result.add_argument("--data-class", choices=["single", "double"], default="double")
    result.add_argument("--warm-repeats", type=int, default=3)
    result.add_argument("--threads", type=int, help="Set FFTW threads explicitly for matched timing")
    result.add_argument("--acquire", action="store_true", help="Acquire pinned source only when reference is absent")
    result.add_argument("--keep-mat", action="store_true", help="Retain private raw MAT tensors in addition to numeric NPZ")
    result.add_argument("--timeout", type=positive_seconds, default=7200, help="Octave process-group deadline in seconds")
    return result


def main() -> int:
    args = vars(parser().parse_args())
    def interrupt(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt(f"signal {signum}")
    previous = signal.signal(signal.SIGTERM, interrupt)
    try:
        shape = tuple(int(value) for value in args.pop("shape").split(","))
        export_reference(shape=shape, **args)
    except KeyboardInterrupt:
        print("reference export: interrupted; process group terminated, private logs retained", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"reference export: {exc}", file=sys.stderr)
        return 2
    finally:
        signal.signal(signal.SIGTERM, previous)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
