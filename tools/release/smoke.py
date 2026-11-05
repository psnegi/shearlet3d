#!/usr/bin/env python3
"""Assert installed-artifact consumer contracts; never certify an unexecuted scenario."""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

SHAPES = ((23, 37, 5), (96, 96, 48))
PRECISIONS = (("float32", 1e-4), ("float64", 1e-8))
NVIDIA = {"nvidia-cuda-runtime-cu12": "12.9.79", "nvidia-cuda-nvrtc-cu12": "12.9.86",
          "nvidia-cufft-cu12": "11.4.1.4", "nvidia-nvjitlink-cu12": "12.9.86"}


def loaded_libraries(pid=None):
    """Query actual process mappings, not guessed loader search directories."""
    if sys.platform.startswith("linux"):
        maps = Path(f"/proc/{pid}/maps") if pid is not None else Path("/proc/self/maps")
        paths = {line.split(None, 5)[-1].strip() for line in maps.read_text().splitlines()
                 if len(line.split(None, 5)) == 6 and line.split(None, 5)[-1].startswith("/")}
    elif sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        psapi.EnumProcessModules.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.HMODULE), wintypes.DWORD, ctypes.POINTER(wintypes.DWORD))
        psapi.GetModuleFileNameExW.argtypes = (wintypes.HANDLE, wintypes.HMODULE, wintypes.LPWSTR, wintypes.DWORD)
        process = kernel.OpenProcess(0x0400 | 0x0010, False, pid) if pid is not None else kernel.GetCurrentProcess()
        if not process:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            modules = (wintypes.HMODULE * 4096)()
            needed = wintypes.DWORD()
            if not psapi.EnumProcessModules(process, modules, ctypes.sizeof(modules), ctypes.byref(needed)):
                raise ctypes.WinError(ctypes.get_last_error())
            if needed.value > ctypes.sizeof(modules):
                raise RuntimeError("module enumeration overflow")
            paths = set()
            for module in modules[:needed.value // ctypes.sizeof(wintypes.HMODULE)]:
                buffer = ctypes.create_unicode_buffer(32768)
                if not psapi.GetModuleFileNameExW(process, module, buffer, len(buffer)):
                    raise ctypes.WinError(ctypes.get_last_error())
                paths.add(buffer.value)
        finally:
            if pid is not None:
                kernel.CloseHandle(process)
    else:
        raise RuntimeError("CUDA loaded-library evidence supports Linux/Windows only")
    return sorted(str(Path(p).resolve()) for p in paths
                  if any(token in Path(p).name.lower() for token in
                         ("cudart", "cufft", "nvrtc", "nvjitlink", "libcuda.", "nvcuda.dll")))


def official_libraries():
    distributions, files = [], set()
    installed = {d.metadata["Name"].lower().replace("_", "-"): d for d in importlib.metadata.distributions()
                 if d.metadata["Name"].lower().startswith("nvidia-")}
    if set(installed) != set(NVIDIA):
        raise RuntimeError(f"exact pinned cuda12 extra required, found {sorted(installed)}")
    for name, version in NVIDIA.items():
        distribution = installed[name]
        if distribution.version != version:
            raise RuntimeError(f"{name} must be pinned to {version}")
        distributions.append({"name": name, "version": version})
        for entry in distribution.files or ():
            path = Path(distribution.locate_file(entry)).resolve()
            if path.is_file() and (".so" in path.name or path.suffix.lower() == ".dll"):
                files.add(str(path))
    if not files:
        raise RuntimeError("pinned NVIDIA distributions contain no libraries")
    return distributions, files


def assert_loaded(official, paths=None):
    paths = loaded_libraries() if paths is None else sorted(paths)
    non_driver = [p for p in paths if not (Path(p).name.lower().startswith("libcuda.") or Path(p).name.lower() == "nvcuda.dll")]
    if not non_driver or set(non_driver) - official:
        raise RuntimeError(f"non-driver NVIDIA libraries are not from pinned wheels: {sorted(set(non_driver)-official)}")
    for token in ("cudart", "cufft", "nvrtc", "nvjitlink"):
        if not any(token in Path(p).name.lower() for p in non_driver):
            raise RuntimeError(f"actual loaded {token} wheel library not observed")
    return paths


def normalized(np, actual, expected, tolerance):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise AssertionError("nonfinite or mismatched numerical arrays")
    scale = max(float(np.max(np.abs(expected))), 1e-30)
    error = float(np.max(np.abs(actual - expected))) / scale
    if error > tolerance:
        raise AssertionError(f"peak-normalized error {error} exceeds {tolerance}")
    return error


def must_fail(call):
    try:
        call()
    except RuntimeError as error:
        if not any(word in str(error).lower() for word in ("cuda", "device", "driver", "backend", "runtime")):
            raise AssertionError(f"unrelated error: {error}") from error
        return str(error)
    raise AssertionError("explicit unavailable CUDA request silently succeeded/fell back")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="cpu")
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--unavailable-runtime-python", type=Path)
    parser.add_argument("--expect-unavailable-runtime", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    # Never leave a stale success proof after a failed rerun.
    args.report.unlink(missing_ok=True)
    import numpy as np
    import shearlet3d as sh
    source = Path(__file__).resolve().parents[2] / "python"
    if Path(sh.__file__).resolve().is_relative_to(source):
        raise RuntimeError("smoke must import installed wheel, not source checkout")
    if args.expect_unavailable_runtime:
        if any(d.metadata["Name"].lower().startswith("nvidia-") for d in importlib.metadata.distributions()):
            raise RuntimeError("missing-runtime proof must not have NVIDIA wheels")
        message = must_fail(lambda: sh.Plan(SHAPES[0], levels=1, backend="cuda:0"))
        paths = loaded_libraries()
        if any(not (Path(p).name.lower().startswith("libcuda.") or Path(p).name.lower() == "nvcuda.dll") for p in paths):
            raise RuntimeError("missing-runtime proof found system CUDA libraries")
        if not any(token in message.lower() for token in ("runtime", "library", "libraries", "symbol", "cuda executor", "without cuda")):
            raise RuntimeError("failure does not establish unavailable runtime")
        failures = []
        with tempfile.TemporaryDirectory(prefix="shearlet3d-no-runtime-") as temporary:
            for entry, command in (("wheel", [sys.executable, "-I", "-m", "shearlet3d"]), ("native", [str(args.native.resolve())])):
                output = Path(temporary)/entry
                failed = subprocess.run(command + ["demo", "--output", str(output), "--shape", "23,37,5", "--backend", "cuda:0"],
                                        cwd=temporary, capture_output=True, text=True)
                error = failed.stdout + failed.stderr
                if failed.returncode == 0 or (output/"denoised.npy").exists():
                    raise AssertionError("missing-runtime CLI produced a fallback result")
                if not any(token in error.lower() for token in ("runtime", "library", "libraries", "symbol", "without cuda", "cuda executor")):
                    raise AssertionError("CLI failure does not establish missing runtime")
                failures.append({"entry": entry, "returncode": failed.returncode, "error": error})
        args.report.write_text(json.dumps({"error": message, "cli_errors": failures, "loaded_nvidia_libraries": paths}) + "\n")
        return
    cuda = args.backend.startswith("cuda:")
    distributions, official = official_libraries() if cuda else ([], set())
    if not cuda and any(d.metadata["Name"].lower().startswith("nvidia-") for d in importlib.metadata.distributions()):
        raise RuntimeError("CPU artifact proof requires an environment without NVIDIA wheels")
    libraries = sorted({str(Path(p).parent) for p in official})
    scenarios, records, commands = [], [], []

    def passed(name, **evidence):
        scenarios.append({"name": name, "status": "passed", "backend": args.backend, **evidence})

    for dtype, tolerance in PRECISIONS:
        shape = SHAPES[0]
        rng = np.random.default_rng(1729)
        x = rng.normal(size=shape).astype(dtype)[:, ::-1, :]
        for kind, support in (("weighted", 4), ("inclusive", 5), ("characteristic", 8)):
            options = dict(levels=1, directions=[[2, 2]], filter_sizes=[support], dtype=dtype, filter_kind=kind)
            plan = sh.Plan(shape, backend=args.backend, **options)
            coefficients = plan.forward(x)
            error = normalized(np, plan.inverse(coefficients), x, tolerance)
            records.append({"dtype": dtype, "kind": kind, "shape": list(shape), "backend": args.backend,
                            "max_roundtrip_error": float(np.max(np.abs(plan.inverse(coefficients)-x))),
                            "normalized_roundtrip_error": error})
            passed("numerical", dtype=dtype, shape=list(shape), kind=kind, normalized_roundtrip_error=error)
            # This must retain the device context/stream independently of its plan.
            del plan
            gc.collect()
            copied = coefficients.copy()
            filled = coefficients.filled_like(2.0)
            combined = copied.axpby(filled, 0.25, -0.5)
            errors = []
            for coordinate in [None] + [(c, 0, l2, l1) for c in range(3) for l2 in range(2) for l1 in range(2)]:
                band = lambda value: value.approximation() if coordinate is None else value.detail(*coordinate)
                original = band(coefficients)
                normalized(np, band(copied), original, tolerance)
                np.testing.assert_array_equal(band(filled), np.full_like(original, 2.0))
                errors.append(normalized(np, band(combined), 0.25*original-1.0, tolerance))
                normalized(np, band(combined.to_host()), band(combined), tolerance)
            passed("retained-coefficients", dtype=dtype, kind=kind, originating_plan_destroyed=True)
            passed("coefficient-arithmetic", dtype=dtype, kind=kind, bands_asserted=len(errors), max_normalized_error=max(errors))
            plan = sh.Plan(shape, backend=args.backend, **options)
            cpu = sh.Plan(shape, backend="cpu", **options)
            reference = cpu.forward(x)
            errors = [normalized(np, coefficients.approximation(), reference.approximation(), tolerance)]
            errors += [normalized(np, coefficients.detail(c, 0, l2, l1), reference.detail(c, 0, l2, l1), tolerance)
                       for c in range(3) for l2 in range(2) for l1 in range(2)]
            passed("normalized-bands", dtype=dtype, kind=kind, bands_asserted=len(errors), max_normalized_error=max(errors))
            noise = rng.normal(size=shape).astype(dtype)
            calibration, cpu_calibration = plan.calibrate(noise), cpu.calibrate(noise)
            key = lambda gain: tuple(gain[k] for k in ("cone", "level", "l2", "l1"))
            gains = {key(g): g["value"] for g in calibration.gains}
            expected = {key(g): g["value"] for g in cpu_calibration.gains}
            if set(gains) != set(expected) or len(gains) != len(calibration.gains) or len(gains) != 12:
                raise AssertionError("calibration coordinates missing or duplicated")
            errors = [normalized(np, gains[k], expected[k], tolerance) for k in gains]
            errors.append(normalized(np, calibration.lowpass_gain, cpu_calibration.lowpass_gain, tolerance))
            noise_coefficients = cpu.forward(noise)
            def mad(values):
                values = np.asarray(values, dtype=dtype)
                return np.median(np.abs(values-np.median(values))) / np.asarray(0.6745, dtype=dtype)
            for coordinate in gains:
                errors.append(normalized(np, gains[coordinate], mad(noise_coefficients.detail(*coordinate)), tolerance))
            errors.append(normalized(np, calibration.lowpass_gain, mad(noise_coefficients.approximation()), tolerance))
            passed("gains", dtype=dtype, kind=kind, gains_asserted=len(errors), max_normalized_error=max(errors))
            sigma = sh.estimate_sigma(x, backend=args.backend)
            sigma_cpu = sh.estimate_sigma(x, backend="cpu")
            normalized(np, sigma, sigma_cpu, tolerance)
            unknown = plan.denoise(x, calibration=calibration)
            expected_output = cpu.denoise(x, calibration=cpu_calibration)
            error = normalized(np, unknown, expected_output, tolerance)
            # Unknown-sigma plan path must agree with the explicit CPU sym4 estimate.
            normalized(np, unknown, plan.denoise(x, sigma=sigma_cpu, calibration=calibration), tolerance)
            passed("unknown-sigma", dtype=dtype, kind=kind, sigma=sigma, cpu_sigma=sigma_cpu, normalized_error=error)
            np.testing.assert_array_equal(plan.denoise(x, sigma=0, calibration=calibration), x)
            normalized(np, plan.denoise(x, sigma=1, multipliers=[0], calibration=calibration), x, tolerance)
        passed("api", dtype=dtype)
        passed("f32" if dtype == "float32" else "f64", dtype=dtype)

        # Direct NumPy convolution is independent of either native FFT backend.
        a = rng.normal(size=(257, 263)).astype(dtype)
        h0 = np.asarray([0.25, -0.5, 1.0], dtype=dtype)
        h1 = np.asarray([1.0, 0.5, -0.25, 0.125], dtype=dtype)
        kernel = h0[:, None]*h1[None, :]
        for complex_input in (False, True):
            data = (a + 1j*a[::-1]).astype("complex64" if dtype == "float32" else "complex128") if complex_input else a
            expected = np.zeros((259, 266), dtype=data.dtype)
            for i in range(3):
                for j in range(4):
                    expected[i:i+257, j:j+263] += kernel[i, j]*data
            name = "convolution-complex" if complex_input else "convolution-real"
            actual = sh.convolve(data, kernel, dtype=dtype, backend=args.backend)
            error = normalized(np, actual, expected, tolerance)
            passed(name, dtype=dtype, normalized_error=error)
            # Budget is below the un-tiled arrays alone (ignoring FFT scratch):
            # real: 2 packed complex spectra + real FFT staging + output;
            # complex: 2 complex spectra + output. Includes input/output on GPU.
            width = np.dtype(dtype).itemsize
            fft_elements = 259*266
            untiled_lower_bound = (4*fft_elements*width if not complex_input else 6*fft_elements*width)
            budget = 3*data.nbytes + 8192
            if cuda:
                untiled_lower_bound += data.nbytes + expected.nbytes
            if budget >= untiled_lower_bound:
                raise AssertionError("chosen budget cannot prove tiling")
            limit = {"gpu_memory_limit_bytes" if cuda else "memory_limit_bytes": budget}
            tiled = sh.convolve(data, kernel, dtype=dtype, backend=args.backend, **limit)
            error = normalized(np, tiled, expected, tolerance)
            passed("convolution-tiled", dtype=dtype, complex=complex_input, memory_limit_bytes=budget,
                   untiled_array_lower_bound_bytes=untiled_lower_bound, normalized_error=error)
        separable = sh.convolve_separable(a, h0, h1, dtype=dtype, backend=args.backend)
        expected = sh.convolve(a, kernel, dtype=dtype, backend="cpu")
        passed("convolution-separable", dtype=dtype, normalized_error=normalized(np, separable, expected, tolerance))
        budget = 3*a.nbytes + 8192
        limit = {"gpu_memory_limit_bytes" if cuda else "memory_limit_bytes": budget}
        constrained = sh.convolve_separable(a, h0, h1, dtype=dtype, backend=args.backend, **limit)
        passed("convolution-separable", dtype=dtype, memory_limit_bytes=budget,
               normalized_error=normalized(np, constrained, expected, tolerance))
        try:
            sh.convolve(a, kernel, dtype=dtype, backend=args.backend,
                        **{"gpu_memory_limit_bytes" if cuda else "memory_limit_bytes": 1})
        except MemoryError as error:
            passed("convolution-memory-error", dtype=dtype, error=str(error))
        else:
            raise AssertionError("impossible convolution budget did not fail explicitly")
        message = must_fail(lambda: sh.Plan(shape, levels=1, dtype=dtype, backend="cuda:2147483647"))
        passed("unavailable-device", dtype=dtype, error=message)

    with tempfile.TemporaryDirectory(prefix="shearlet3d-installed-") as temporary:
        temporary = Path(temporary)
        def run(command, env=None):
            observe = cuda and command[0] == str(args.native.resolve()) and args.backend in command
            observed = set()
            stop = threading.Event()
            with subprocess.Popen(command, cwd=temporary, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env) as process:
                def sample():
                    while not stop.is_set():
                        try:
                            observed.update(loaded_libraries(process.pid))
                        except (OSError, RuntimeError):
                            # A process can exit between enumeration and lookup.
                            # Missing evidence still fails assert_loaded below.
                            pass
                        stop.wait(0.02)
                thread = threading.Thread(target=sample) if observe else None
                if thread:
                    thread.start()
                try:
                    stdout, stderr = process.communicate()
                finally:
                    stop.set()
                    if thread:
                        thread.join()
                if process.returncode:
                    raise subprocess.CalledProcessError(process.returncode, command, stdout, stderr)
            if observe:
                paths = assert_loaded(official, observed)
                passed("nvidia-wheel-discovery", entry="native", command=command, loaded_nvidia_libraries=paths)
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, stdout, stderr)
        for entry, command in (("wheel", [sys.executable, "-I", "-m", "shearlet3d"]), ("native", [str(args.native.resolve())])):
            json.loads(run(command + ["diagnostics", "--json"]).stdout)
            for dtype, _ in PRECISIONS:
                failure_output = temporary/f"unavailable-{entry}-{dtype}"
                unavailable = command + ["demo", "--output", str(failure_output), "--shape", "23,37,5",
                                         "--precision", dtype, "--backend", "cuda:2147483647"]
                if cuda and entry == "native":
                    for directory in libraries:
                        unavailable += ["--cuda-library-path", directory]
                failed = subprocess.run(unavailable, cwd=temporary, capture_output=True, text=True)
                commands.append(unavailable)
                message = failed.stdout + failed.stderr
                if failed.returncode == 0 or not any(token in message.lower() for token in ("cuda", "driver", "device", "runtime")):
                    raise AssertionError("CLI unavailable device did not fail explicitly")
                if (failure_output/"denoised.npy").exists():
                    raise AssertionError("CLI unavailable device produced a fallback result")
                passed("unavailable-device", entry=entry, dtype=dtype, returncode=failed.returncode, error=message)
            for dtype, tolerance in PRECISIONS:
                for shape in SHAPES:
                    label = "full" if shape == SHAPES[1] else "odd"
                    output = temporary / f"{entry}-{dtype}-{label}"
                    # No algorithm overrides: this is the public no-download default demo.
                    demo = command + ["demo", "--output", str(output), "--precision", dtype, "--backend", args.backend]
                    if label == "odd":
                        demo += ["--shape", ",".join(map(str, shape))]
                    if cuda and entry == "native":
                        for directory in libraries:
                            demo += ["--cuda-library-path", directory]
                    run(demo)
                    for name in ("clean.npy", "noisy.npy", "denoised.npy", "metrics.json", "report.html"):
                        if not (output/name).is_file() or not (output/name).stat().st_size:
                            raise AssertionError(f"demo missing {name}")
                    arrays = {name: np.load(output/f"{name}.npy", allow_pickle=False) for name in ("clean", "noisy", "denoised")}
                    if any(value.shape != shape or not np.isfinite(value).all() for value in arrays.values()):
                        raise AssertionError("invalid demo numerical arrays")
                    if arrays["denoised"].dtype != np.dtype(dtype):
                        raise AssertionError("demo precision not honored")
                    if not list(output.glob("*.png")) or not list(output.glob("*.gif")):
                        raise AssertionError("demo missing PNG/GIF")
                    json.loads((output/"metrics.json").read_text())
                    if cuda:
                        cpu_output = temporary/f"cpu-demo-{entry}-{dtype}-{label}"
                        cpu_demo = command + ["demo", "--output", str(cpu_output), "--precision", dtype, "--backend", "cpu"]
                        if label == "odd":
                            cpu_demo += ["--shape", ",".join(map(str, shape))]
                        run(cpu_demo)
                        for name in ("clean", "noisy"):
                            np.testing.assert_array_equal(arrays[name], np.load(cpu_output/f"{name}.npy", allow_pickle=False))
                        demo_psnr = sh.psnr(arrays["clean"], arrays["denoised"], data_range=255.0)
                        cpu_demo_psnr = sh.psnr(arrays["clean"], np.load(cpu_output/"denoised.npy", allow_pickle=False), data_range=255.0)
                        if not np.isfinite([demo_psnr, cpu_demo_psnr]).all() or demo_psnr < cpu_demo_psnr-0.05:
                            raise AssertionError("public demo matched-case PSNR loss exceeds 0.05 dB")
                        passed("matched-psnr", entry=entry, dtype=dtype, shape=list(shape), consumer="demo",
                               psnr=demo_psnr, cpu_psnr=cpu_demo_psnr, maximum_loss_db=0.05)
                    if entry == "native":
                        for name in ("clean", "noisy"):
                            np.testing.assert_array_equal(arrays[name], np.load(temporary/f"wheel-{dtype}-{label}"/f"{name}.npy", allow_pickle=False))
                        normalized(np, arrays["denoised"], np.load(temporary/f"wheel-{dtype}-{label}"/"denoised.npy", allow_pickle=False), tolerance)
                    passed(f"{label}-demo", dtype=dtype, shape=list(shape), entry=entry)
                    passed("demo", dtype=dtype, shape=list(shape), entry=entry)
                    # Public matched-consumer command exports observed bands/gains/thresholds.
                    shared = temporary / "shared.npz"
                    noise = np.random.default_rng(1729).normal(size=shape)
                    np.savez(shared, clean=arrays["clean"].astype("float64"), observation=arrays["noisy"].astype("float64"),
                             observation_noise=(arrays["noisy"]-arrays["clean"]).astype("float64"), calibration_noise=noise)
                    comparisons = {}
                    for backend in dict.fromkeys((args.backend, "cpu")):
                        directory = temporary/f"matched-{entry}-{dtype}-{label}-{backend.replace(':', '-')}"
                        validate = command + ["validate-case", "--input", str(shared), "--output", str(directory),
                                              "--precision", dtype, "--backend", backend, "--sigma", "30",
                                              "--protocol", "recalibrated", "--warm-repeats", "1"]
                        if cuda and entry == "native" and backend.startswith("cuda:"):
                            for path in libraries:
                                validate += ["--cuda-library-path", path]
                        run(validate)
                        comparisons[backend] = directory
                    actual, reference = comparisons[args.backend], comparisons["cpu"]
                    for archive, check in (("native_coefficients.npz", "normalized-bands"), ("comparison_gains.npz", "gains"),
                                           ("thresholds.npz", "thresholds"), ("pyramid_observation.npz", "normalized-bands")):
                        with np.load(actual/archive, allow_pickle=False) as observed, np.load(reference/archive, allow_pickle=False) as expected:
                            if set(observed.files) != set(expected.files):
                                raise AssertionError("matched intermediate keys differ")
                            errors = [normalized(np, observed[k], expected[k], tolerance) for k in observed.files if k != "metadata_json"]
                        passed(check, entry=entry, dtype=dtype, shape=list(shape), archive=archive,
                               arrays_asserted=len(errors), max_normalized_error=max(errors))
                    with np.load(actual/"thresholds.npz", allow_pickle=False) as thresholds, np.load(actual/"comparison_gains.npz", allow_pickle=False) as gains:
                        for key in thresholds.files:
                            # Default multipliers are 3.3 on level zero, then 3.0.
                            level = int(key.rsplit("_l", 1)[1])
                            expected = np.asarray(3.3 if level == 0 else 3.0, dtype=dtype)*np.asarray(30, dtype=dtype)*gains[key.replace("threshold_", "gain_")]
                            normalized(np, thresholds[key], expected, tolerance)
                    clean = np.load(actual/"clean.npy", allow_pickle=False)
                    actual_psnr = sh.psnr(clean, np.load(actual/"denoised.npy", allow_pickle=False), data_range=255.0)
                    cpu_psnr = sh.psnr(clean, np.load(reference/"denoised.npy", allow_pickle=False), data_range=255.0)
                    if not np.isfinite([actual_psnr, cpu_psnr]).all() or actual_psnr < cpu_psnr-0.05:
                        raise AssertionError("matched-case PSNR loss exceeds 0.05 dB")
                    passed("matched-psnr", entry=entry, dtype=dtype, shape=list(shape), psnr=actual_psnr, cpu_psnr=cpu_psnr, maximum_loss_db=0.05)
            passed("cli", entry=entry)
        loaded = assert_loaded(official) if cuda else []
        if cuda:
            if args.unavailable_runtime_python is None:
                raise RuntimeError("CUDA proof requires --unavailable-runtime-python in an isolated no-NVIDIA-wheel environment")
            report = temporary/"missing-runtime.json"
            env = dict(os.environ)
            for key in ("SHEARLET3D_CUDA_LIBRARY_PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "CUDA_PATH", "CUDA_HOME"):
                env.pop(key, None)
            run([str(args.unavailable_runtime_python.resolve()), "-I", str(Path(__file__).resolve()), "--native", str(args.native.resolve()),
                 "--report", str(report), "--expect-unavailable-runtime"], env=env)
            passed("unavailable-runtime", **json.loads(report.read_text()))
            passed("nvidia-wheel-discovery", distributions=distributions, loaded_nvidia_libraries=loaded)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"schema_version": 2, "backend": args.backend, "module": sh.__file__, "numerical": records,
                                      "commands": commands, "scenarios": scenarios, "nvidia_library_directories": libraries,
                                      "nvidia_distributions": distributions, "loaded_nvidia_libraries": loaded,
                                      "checks": {row["name"]: "passed" for row in scenarios}}, indent=2) + "\n")


if __name__ == "__main__":
    main()
