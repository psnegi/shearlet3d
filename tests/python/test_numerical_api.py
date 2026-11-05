"""Installed-artifact numerical contracts; no source inspection or wiring assertions."""
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import shearlet3d as sh


def plan(shape, dtype="float64", **kwargs):
    return sh.Plan(shape, levels=1, directions=[(2, 2)], filter_sizes=[6], dtype=dtype, **kwargs)


@pytest.mark.parametrize("dtype,atol", [("float64", 2e-10), ("float32", 4e-4)])
@pytest.mark.parametrize("layout", ["strided", "fortran", "integer"])
def test_odd_noncubic_roundtrip_and_owned_extractions(dtype, atol, layout):
    source = np.arange(13 * 17 * 9, dtype=np.int16).reshape(13, 17, 9)
    if layout == "strided":
        x = source[::-2, 1::2, ::-2]
    elif layout == "fortran":
        x = np.asfortranarray(source.astype(np.float64) / 17)
    else:
        x = source
    expected = x.astype(dtype)
    p = plan(x.shape, dtype)
    c = p.forward(x)
    # Mutating source after the call cannot alter an owned native coefficient object.
    x[...] = 0
    actual = p.inverse(c)
    np.testing.assert_allclose(actual, expected, rtol=2e-6 if dtype == "float32" else 2e-12, atol=atol)
    assert actual.dtype == np.dtype(dtype)
    detail = c.detail(0, 0, 0, 0)
    original_detail = detail.copy()
    detail[...] = 123
    np.testing.assert_array_equal(c.detail(0, 0, 0, 0), original_detail)
    approximation = c.approximation()
    approximation[...] = 0
    np.testing.assert_allclose(p.inverse(c), expected, rtol=2e-6 if dtype == "float32" else 2e-12, atol=atol)
    del p, c
    # Ownership transferred to NumPy remains valid independently of native objects.
    np.testing.assert_allclose(actual, expected, rtol=2e-6 if dtype == "float32" else 2e-12, atol=atol)


def test_coefficient_linear_algebra_and_npz(tmp_path):
    x = np.random.default_rng(42).standard_normal((11, 13, 7))
    p = plan(x.shape)
    c = p.forward(x)
    zero = c.filled_like(0)
    combined = c.axpby(c.copy(), 2.0, -0.5)
    np.testing.assert_allclose(p.inverse(zero), 0, atol=1e-12)
    np.testing.assert_allclose(p.inverse(combined), 1.5 * x, atol=2e-10)
    path = tmp_path / "coefficients.npz"
    sh.save_coefficients(path, c)
    loaded = sh.load_coefficients(path)
    np.testing.assert_allclose(p.inverse(loaded), x, atol=2e-10)
    with np.load(path, allow_pickle=False) as archive:
        assert all(archive[key].dtype.kind != "O" for key in archive.files)
    with pytest.raises(OSError):
        c.save(path)
    other = plan((12, 13, 7)).forward(np.zeros((12, 13, 7)))
    with pytest.raises(ValueError):
        c.axpby(other, 1, 1)


def test_calibration_thresholding_zero_sigma_and_serialization(tmp_path):
    rng = np.random.default_rng(19)
    x = rng.standard_normal((13, 17, 9))
    noise = rng.standard_normal(x.shape)
    p = plan(x.shape)
    calibration = p.calibrate(noise)
    assert np.isfinite(calibration.lowpass_gain)
    assert all(np.isfinite(gain["value"]) and gain["value"] >= 0 for gain in calibration.gains)
    unchanged = p.denoise(x, sigma=0)
    np.testing.assert_array_equal(unchanged, x)
    unchanged[...] = 100
    assert not np.array_equal(unchanged, x)
    unthresholded = p.denoise(x, sigma=1, multipliers=[0], calibration=calibration)
    np.testing.assert_allclose(unthresholded, x, atol=2e-10)
    filtered = p.denoise(x, sigma=1, multipliers=[1e6], calibration=calibration)
    assert np.isfinite(filtered).all()
    assert sh.rmse(x, filtered) > 0
    constant = np.full(x.shape, 7.25)
    np.testing.assert_allclose(p.denoise(constant, sigma=1, multipliers=[1e6], calibration=calibration), constant, atol=2e-10)
    np.testing.assert_array_equal(sh.denoise(x, sigma=0), x)
    path = tmp_path / "calibration.npz"
    calibration.save(path)
    loaded = sh.NoiseCalibration.load(path)
    np.testing.assert_allclose(p.denoise(x, sigma=1, calibration=loaded), p.denoise(x, sigma=1, calibration=calibration), atol=1e-12)
    mismatch = plan((14, 17, 9)).calibrate(np.zeros((14, 17, 9)))
    with pytest.raises(ValueError):
        p.denoise(x, sigma=1, calibration=mismatch)


def test_generated_calibration_cache_replays_numerical_result(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "cache"))
    x = np.random.default_rng(98).standard_normal((11, 13, 7))
    p = plan(x.shape)
    first = p.calibrate(seed=72)
    replay = p.calibrate(seed=72)
    assert first.noise_hash == replay.noise_hash
    assert first.seed == replay.seed == 72
    np.testing.assert_array_equal([g["value"] for g in first.gains], [g["value"] for g in replay.gains])
    np.testing.assert_array_equal(p.denoise(x, sigma=0.5, calibration=first), p.denoise(x, sigma=0.5, calibration=replay))


def test_mat_column_major_io_and_2d_promotion(tmp_path):
    scipy_io = pytest.importorskip("scipy.io")
    x = np.asfortranarray(np.arange(7 * 9 * 5, dtype=np.int16).reshape(7, 9, 5))
    path = tmp_path / "volume.mat"
    scipy_io.savemat(path, {"X": x})
    np.testing.assert_array_equal(sh.read_volume(path).data, x)
    image = tmp_path / "image.npy"
    np.save(image, x[:, :, 0])
    np.testing.assert_array_equal(sh.read_volume(image).data, x[:, :, :1])


def test_integer_metrics_exact_and_ieee_cases():
    reference = np.array([0, 255], dtype=np.uint8)
    estimate = np.array([255, 0], dtype=np.uint8)
    assert sh.rmse(reference, estimate) == 255
    assert sh.frobenius_error(reference, estimate) == pytest.approx(math.sqrt(2) * 255)
    assert sh.psnr(reference, estimate, data_range=255) == 0
    assert sh.snr(reference, estimate, db=False) == pytest.approx(0.5)
    assert sh.snr(reference, estimate) == pytest.approx(10 * math.log10(0.5))
    assert math.isinf(sh.psnr(reference, reference, data_range=255))
    assert sh.snr(np.zeros(2), np.ones(2)) == -math.inf
    assert math.isnan(sh.snr(np.zeros(2), np.zeros(2)))
    with pytest.raises(ValueError):
        sh.psnr(reference, estimate, data_range=0)


@pytest.mark.parametrize("shape", [(9,), (7, 11), (7, 9, 5), (3, 5, 7, 3)])
def test_sigma_matches_independent_sym4_reference(shape):
    pywt = pytest.importorskip("pywt")
    x = np.random.default_rng(72).standard_normal(shape)
    details = x
    for axis, size in enumerate(shape):
        if size > 1:
            _, details = pywt.dwt(details, "sym4", mode="symmetric", axis=axis)
    expected = np.median(np.abs(details - np.median(details))) / 0.6745
    assert sh.estimate_sigma(x) == pytest.approx(expected, rel=2e-13, abs=2e-13)


@pytest.mark.parametrize("mode", [1.0, 1.5, 2.0])
@pytest.mark.parametrize("domain", ["spatial", "fourier"])
def test_generic_pyramid_roundtrip(mode, domain):
    x = np.random.default_rng(31).standard_normal((9, 13))
    p = sh.pyramid_decompose(x[:, ::-1], 2, mode=mode, domain=domain, transition=lambda t: 0.8 * (1 - math.cos(math.pi * t)) / 2)
    np.testing.assert_allclose(sh.pyramid_reconstruct(p), x[:, ::-1], atol=2e-11, rtol=2e-11)
    detail = p.detail(0)
    assert np.iscomplexobj(detail) == (domain == "fourier")
    detail[...] = 999
    assert not np.all(p.detail(0) == 999)


def test_invalid_custom_transition_and_callback_exception():
    x = np.ones((9, 13))
    for transition in [lambda t: 0.5, lambda t: -1, lambda t: math.nan, lambda t: 2 * t]:
        with pytest.raises(ValueError):
            sh.pyramid_decompose(x, 1, transition=transition)
    def failing(t):
        raise LookupError("intentional callback failure")
    with pytest.raises(LookupError, match="intentional callback failure"):
        sh.pyramid_decompose(x, 1, transition=failing)


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("shape", ["full", "same", "valid"])
def test_linear_convolution_numeric_crops(complex_input, shape):
    a = np.array([1., -2., 4., 3., 1.])[::-1]
    b = np.array([2., 1., -1., 3.])
    if complex_input:
        a = a + 1j * np.arange(a.size)
        b = b - 1j * np.arange(b.size)
    full = np.convolve(a, b, mode="full")
    expected = {"full": full, "same": full[len(b) // 2:len(b) // 2 + len(a)], "valid": full[len(b) - 1:len(a)]}[shape]
    actual = sh.convolve(a, b, shape=shape)
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_selected_axis_and_separable_convolution():
    x = np.arange(20, dtype=float).reshape(4, 5)
    kernel = np.array([[1., 2.], [3., 4.], [5., 6.], [7., 8.]])
    expected = np.stack([np.convolve(x[i], kernel[i]) for i in range(4)])
    np.testing.assert_allclose(sh.convolve(x, kernel, axes=[1]), expected, atol=1e-12)
    h0 = np.array([1., 2.])
    h1 = np.array([3., 4., 5., 6.])
    full = np.apply_along_axis(lambda row: np.convolve(row, h0), 0, x)
    full = np.apply_along_axis(lambda row: np.convolve(row, h1), 1, full)
    expected_same = full[len(h0)//2:len(h0)//2+x.shape[0], len(h1)//2:len(h1)//2+x.shape[1]]
    np.testing.assert_allclose(sh.convolve_separable(x, h0, h1, shape="same"), expected_same, atol=1e-11)
    assert sh.convolve([1.], [1., 2., 3.], shape="valid").size == 0


def test_shared_native_volume_io_and_console_roundtrip(tmp_path):
    x = np.arange(9 * 11 * 7, dtype=np.uint16).reshape(9, 11, 7)
    path = tmp_path / "input.npy"
    coefficients = tmp_path / "coefficients.npz"
    restored = tmp_path / "restored.npy"
    np.save(path, x)
    volume = sh.read_volume(path)
    np.testing.assert_array_equal(volume.data, x)
    assert volume.data.dtype == np.uint16
    subprocess.run([sys.executable, "-m", "shearlet3d", "transform", str(path), "--output", str(coefficients), "--levels", "1", "--directions", "2", "--filter-size", "6"], check=True)
    subprocess.run(["shearlet3d", "inverse", str(coefficients), "--output", str(restored)], check=True)
    np.testing.assert_allclose(np.load(restored), x, atol=2e-10)


@pytest.mark.parametrize("bad", [np.empty((0, 2, 3)), np.ones((2, 3)), np.full((2, 3, 4), np.nan), np.ones((2, 3, 4), dtype=complex)])
def test_native_input_categories(bad):
    with pytest.raises(ValueError):
        plan((2, 3, 4)).forward(bad)


def test_memory_and_missing_io_categories(tmp_path):
    with pytest.raises(MemoryError):
        plan((9, 11, 7), memory_limit_bytes=1).forward(np.zeros((9, 11, 7)))
    with pytest.raises(OSError):
        sh.read_volume(tmp_path / "missing.npy")


@pytest.mark.skipif(os.environ.get("SHEARLET3D_TEST_CUDA") != "1", reason="requires explicit real-device installed-artifact validation")
@pytest.mark.parametrize("dtype,atol", [("float64", 2e-9), ("float32", 2e-4)])
def test_explicit_cuda_numerical_residency_paths(dtype, atol):
    x = np.random.default_rng(13).standard_normal((11, 13, 7)).astype(dtype)
    cpu = plan(x.shape, dtype)
    gpu = plan(x.shape, dtype, backend="cuda:0")
    resident = gpu.forward(x)
    np.testing.assert_allclose(gpu.inverse(resident), x, atol=atol, rtol=atol)
    np.testing.assert_allclose(gpu.inverse(resident.copy().axpby(resident.filled_like(0), 0.5, 1)), 0.5 * x, atol=atol, rtol=atol)
    np.testing.assert_allclose(cpu.inverse(resident.to_host()), x, atol=atol, rtol=atol)
    calibration = gpu.calibrate(np.random.default_rng(14).standard_normal(x.shape))
    np.testing.assert_allclose(gpu.denoise(x, sigma=1, multipliers=[0], calibration=calibration), x, atol=atol, rtol=atol)
    assert sh.estimate_sigma(x, backend="cuda:0") == pytest.approx(sh.estimate_sigma(x), rel=atol, abs=atol)
    pyramid = sh.pyramid_decompose(x, 1, domain="fourier", backend="cuda:0", dtype=dtype)
    np.testing.assert_allclose(sh.pyramid_reconstruct(pyramid), x, atol=atol, rtol=atol)
    np.testing.assert_allclose(sh.convolve(x[:, :, 0], np.ones((2, 3)), backend="cuda:0", dtype=dtype), sh.convolve(x[:, :, 0], np.ones((2, 3)), dtype=dtype), atol=atol, rtol=atol)

@pytest.mark.parametrize("multipliers", [[-1.0], [], [math.nan], [math.inf]])
def test_zero_sigma_preserves_multiplier_validation(multipliers):
    x=np.ones((2,3,1))
    with pytest.raises(ValueError):
        sh.denoise(x,sigma=0,levels=1,directions=[(2,2)],filter_sizes=[4],multipliers=multipliers)
    with pytest.raises(ValueError):
        plan(x.shape).denoise(x,sigma=0,multipliers=multipliers)


def test_zero_sigma_validates_shape_overflow_precision_and_owned_output_budget():
    x=np.ones((2,3,1))
    with pytest.raises(ValueError):
        sh.denoise(x,sigma=0,levels=100,directions=[(2,2)]*100,filter_sizes=[4]*100)
    with pytest.raises(MemoryError):
        sh.denoise(x,sigma=0,memory_limit_bytes=1)
    with pytest.raises(ValueError):
        sh.denoise(x,sigma=0,dtype="float32",levels=1,directions=[(2,2)],filter_sizes=[4],multipliers=[1e300])


@pytest.mark.skipif(sys.platform != "linux", reason="uses Linux process address-space accounting")
def test_fortran_numpy_reorder_allocation_failure_is_memory_error(tmp_path):
    path = tmp_path / "fortran.npy"
    data = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                    shape=(128, 128, 256), fortran_order=True)
    data[:] = 0.25
    data.flush()
    del data
    # One 16 MiB decode fits; the second 16 MiB C-order allocation cannot.
    program = """
import resource
import sys
import numpy as np
import shearlet3d as sh
with open('/proc/self/status') as status:
    vm_kib = int(next(line.split()[1] for line in status if line.startswith('VmSize:')))
limit = vm_kib * 1024 + 24 * 1024 * 1024
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
try:
    sh.read_volume(sys.argv[1])
except MemoryError:
    sys.exit(0)
raise AssertionError('constrained layout conversion unexpectedly succeeded')
"""
    subprocess.run([sys.executable, "-I", "-c", program, str(path)],
                   capture_output=True, text=True, timeout=30, check=True)
