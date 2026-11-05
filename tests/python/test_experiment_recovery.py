"""Small real evidence files and child processes; no Octave/native transforms."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import signal
import sys
import time

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.recovery import (checkpoint, evidence_files, fresh_attempt, open_state,
                                 validate_reference)
from benchmarks.run import native_identity, write_tables
from tools.reference.export import CACHE_SHA256, HERE, PIN, sha256, write_json
from tools.reference.process import ProcessFailure, positive_seconds, run_logged


@pytest.fixture
def oracle(tmp_path):
    """An actual NPZ/NPY evidence bundle, with historical producer provenance."""
    path = tmp_path / "producer" / "reference"
    path.mkdir(parents=True)
    expected = {"operation": "case", "shape": [2, 3, 4], "seed": 7,
                "calibration_seed": 1729, "sigma": 30, "protocol": "repository-cached",
                "data_class": "double", "warm_repeats": 3, "threads": 2, "input_key": "X"}
    pinned = json.loads((HERE / "pinned_sources.json").read_text())
    sources = {"sha256": pinned["sha256"], "adapter": {"file": "CONVNFFT_Folder/convnfft.m",
               "original_sha256": pinned["sha256"]["CONVNFFT_Folder/convnfft.m"],
               "adapted_sha256": "1e6944837248df2dd47c84465109293c740bcebcc86d305d11f09b73f553c8e0"},
               "input_sha256": "a" * 64}
    clean = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    shared = {"clean": clean, "observation": clean + 1,
              "observation_noise": np.ones_like(clean), "calibration_noise": clean / 10}
    provenance = {"source_data_sha256": sources["input_sha256"], "reference_commit": PIN,
                  "reference_engine": "GNU Octave", "protocol": expected["protocol"],
                  "observation_seed": expected["seed"], "calibration_seed": expected["calibration_seed"], "sigma": expected["sigma"]}
    provenance.update({name + "_sha256": hashlib.sha256(value.tobytes(order="C")).hexdigest() for name, value in shared.items()})
    shared["metadata_json"] = np.frombuffer(json.dumps(provenance).encode(), dtype=np.uint8)
    groups = {"shared": shared,
              "result": {"denoised": clean + 0.1},
              "reference_coefficients": {"band": clean},
              "calibration": {"gain": np.array(1.0)},
              "thresholds": {"band": np.array(3.3)},
              "pyramid_observation": {"band": clean + 1}}
    archives = {}
    for group, arrays in groups.items():
        target = path / f"{group}.npz"
        np.savez_compressed(target, **arrays)
        archives[target.name] = {"sha256": sha256(target), "bytes": target.stat().st_size,
            "arrays": [{"key": key, "shape": list(value.shape), "dtype": str(value.dtype),
                        "sha256_c_order_bytes": hashlib.sha256(value.tobytes(order="C")).hexdigest()}
                       for key, value in arrays.items()]}
    np.save(path / "denoised.npy", groups["result"]["denoised"], allow_pickle=False)
    manifest = {"configuration": expected, "interpreter_kind": "GNU Octave", "fftw_threads": 2,
                "shearlet": {"timing": {"warm_compute_seconds": [1.0, 1.1, 1.2]}},
                "archives": archives, "provenance": {"commit": PIN,
                "source_sha256": sources["sha256"], "adapter": sources["adapter"],
                "input_sha256": sources["input_sha256"], "cache_sha256": CACHE_SHA256,
                "cache_expected_sha256": CACHE_SHA256, "reference_kind": "actual GNU Octave invocation",
                "harness_sha256": {"export.py": "old-controller-identity-is-preserved",
                    **{name: sha256(HERE / name) for name in ("export_reference.m", "pinned_sources.json")}}}}
    write_json(path / "manifest.json", manifest)
    return path, expected, sources


def test_old_producer_reference_reuse_preserves_manifest_and_numeric_bytes(oracle):
    path, expected, sources = oracle
    before = evidence_files(path)
    producer = validate_reference(path, expected, sources)
    assert producer["configuration"]["seed"] == 7
    assert producer["provenance"]["harness_sha256"]["export.py"] == "old-controller-identity-is-preserved"
    assert evidence_files(path) == before


@pytest.mark.parametrize("change", ["actual-threads", "cache", "repeats", "missing-archive"])
def test_reference_reuse_requires_complete_matched_execution(oracle, change):
    path, expected, sources = oracle
    manifest = json.loads((path / "manifest.json").read_text())
    if change == "actual-threads": manifest["fftw_threads"] = 3
    if change == "cache": manifest["provenance"]["cache_sha256"] = "wrong-cache"
    if change == "repeats": manifest["shearlet"]["timing"]["warm_compute_seconds"] = [1.0, None, 2.0]
    if change == "missing-archive": del manifest["archives"]["reference_coefficients.npz"]
    write_json(path / "manifest.json", manifest)
    with pytest.raises(ValueError):
        validate_reference(path, expected, sources)


@pytest.mark.parametrize("field,value", [("shape", [2, 3, 5]), ("seed", 8), ("sigma", 40),
    ("protocol", "recalibrated"), ("data_class", "single"), ("threads", 3), ("warm_repeats", 2)])
def test_reference_reuse_rejects_configuration_mismatch(oracle, field, value):
    path, expected, sources = oracle
    expected = {**expected, field: value}
    with pytest.raises(ValueError, match="configuration mismatch"):
        validate_reference(path, expected, sources)


@pytest.mark.parametrize("name", ["shared.npz", "reference_coefficients.npz", "result.npz", "denoised.npy"])
def test_reference_reuse_rejects_corrupted_exported_bytes(oracle, name):
    path, expected, sources = oracle
    target = path / name
    data = bytearray(target.read_bytes())
    data[-1] ^= 1
    target.write_bytes(data)
    with pytest.raises(ValueError, match="mismatch"):
        validate_reference(path, expected, sources)


@pytest.mark.parametrize("field", ["input_sha256", "sha256", "adapter"])
def test_reference_reuse_rejects_dataset_and_pinned_numerical_identity(oracle, field):
    path, expected, sources = oracle
    wrong = {**sources, field: "different-source"}
    with pytest.raises(ValueError, match="mismatch"):
        validate_reference(path, expected, wrong)


def test_reference_reuse_rejects_changed_numerical_harness_and_partial_export(oracle):
    path, expected, sources = oracle
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["provenance"]["harness_sha256"]["export_reference.m"] = "changed-numerical-code"
    write_json(path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="numerical harness mismatch"):
        validate_reference(path, expected, sources)
    (path / "manifest.json").unlink()
    with pytest.raises(ValueError, match="Incomplete reference"):
        validate_reference(path, expected, sources)


@pytest.fixture
def saved_run(tmp_path):
    output = tmp_path / "run"
    configuration = {"threads": 8, "sigmas": [30, 40], "warm_repeats": 3}
    identity = {"executable_sha256": "old-binary", "release_artifact": {"sha256": "old-artifact"}}
    requested = ["coastguard/cached/30/0/cpu_f64", "coastguard/cached/40/0/cpu_f64"]
    state = open_state(output, resume=False, configuration=configuration, native_identity=identity, requested=requested)
    output.mkdir()
    record = output / "case.json"
    write_json(record, {"passed": True, "native_identity": identity})
    native = output / "denoised.npy"
    np.save(native, np.arange(12, dtype=np.float64), allow_pickle=False)
    gate = output / "noise_free.json"
    write_json(gate, {"passed": True, "relative_l2": 0.0})
    state["completed"][requested[0]] = {"record": str(record), "files": evidence_files(record, native)}
    state["noise_free"]["coastguard/cached/cpu_f64"] = {"record": str(gate), "files": evidence_files(gate)}
    checkpoint(output, state, "paused")
    return output, configuration, identity, requested, state


def test_resume_preserves_completed_work_and_honest_pending_counts(saved_run):
    output, configuration, identity, requested, original = saved_run
    before = evidence_files(output)
    state = open_state(output, resume=True, configuration=configuration, native_identity=identity, requested=requested)
    assert state["completed"] == original["completed"]
    assert state["requested_count"] == 2 and state["completed_count"] == 1 and state["pending_count"] == 1
    assert state["status"] == "paused"
    assert [case for case in requested if case not in state["completed"]] == [requested[1]]
    assert evidence_files(output) == before


def test_execution_budgets_are_mutable_without_changing_scientific_identity(saved_run):
    output, configuration, identity, requested, state = saved_run
    state["execution_controls"] = {"max_cases": 1, "reference_timeout_seconds": 7200, "native_timeout_seconds": 1800}
    checkpoint(output, state, "paused")
    resumed = open_state(output, resume=True, configuration=configuration, native_identity=identity, requested=requested)
    resumed["execution_controls"] = {"max_cases": 2, "reference_timeout_seconds": 9000, "native_timeout_seconds": 2000}
    checkpoint(output, resumed, "paused")
    again = open_state(output, resume=True, configuration=configuration, native_identity=identity, requested=requested)
    assert again["execution_controls"]["max_cases"] == 2
    assert again["completed"] == state["completed"]


@pytest.mark.parametrize("change", ["configuration", "binary", "artifact", "matrix"])
def test_resume_rejects_configuration_or_executed_artifact_changes(saved_run, change):
    output, configuration, identity, requested, _ = saved_run
    identity = copy.deepcopy(identity)
    if change == "configuration": configuration = {**configuration, "threads": 4}
    if change == "binary": identity["executable_sha256"] = "new-binary"
    if change == "artifact": identity["release_artifact"]["sha256"] = "new-artifact"
    if change == "matrix": requested = requested[:1]
    before = evidence_files(output)
    with pytest.raises(ValueError, match="mismatch"):
        open_state(output, resume=True, configuration=configuration, native_identity=identity, requested=requested)
    assert evidence_files(output) == before


@pytest.mark.parametrize("name", ["denoised.npy", "case.json", "noise_free.json"])
def test_resume_rejects_corrupted_native_or_noisefree_evidence(saved_run, name):
    output, configuration, identity, requested, _ = saved_run
    with (output / name).open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        open_state(output, resume=True, configuration=configuration, native_identity=identity, requested=requested)


def test_legacy_resume_is_explicitly_rejected_without_touching_originals(tmp_path):
    write_json(tmp_path / "environment.json", {"native_executable_sha256": "old"})
    write_json(tmp_path / "summary.json", {"cases": [], "failures": []})
    before = evidence_files(tmp_path)
    with pytest.raises(ValueError, match="NEW --output with --reuse-reference-from"):
        open_state(tmp_path, resume=True, configuration={}, native_identity={}, requested=[])
    assert evidence_files(tmp_path) == before


def test_failed_attempts_and_completed_records_are_never_overwritten(tmp_path):
    first = fresh_attempt(tmp_path, "cpu_f64")
    write_json(first / "failure.json", {"status": "failed", "stage": "native"})
    original = evidence_files(first)
    second = fresh_attempt(tmp_path, "cpu_f64")
    assert first != second and second.is_dir()
    assert evidence_files(first) == original


@pytest.mark.parametrize("status", ["partial", "paused", "failed", "interrupted"])
def test_noncomplete_summary_never_claims_full_pass(tmp_path, status):
    state = open_state(tmp_path, resume=False, configuration={}, native_identity={}, requested=["first", "second"])
    checkpoint(tmp_path, state, status)
    write_tables(tmp_path, [], {}, [], state)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["passed"] is False and summary["status"] == status
    assert summary["requested_count"] == 2 and summary["completed_count"] == 0 and summary["pending_count"] == 2


def test_native_identity_tracks_real_executable_and_artifact_bytes(tmp_path):
    binary = tmp_path / "native"
    binary.write_bytes(b"first executable payload")
    first = native_identity([str(binary)], {"sha256": "artifact-one"}, False)
    binary.write_bytes(b"second executable payload")
    assert native_identity([str(binary)], {"sha256": "artifact-one"}, False) != first
    binary.write_bytes(b"first executable payload")
    assert native_identity([str(binary)], {"sha256": "artifact-two"}, False) != first


@pytest.mark.parametrize("value", ["0", "-1", "inf", "nan"])
def test_deadlines_must_be_finite_positive(value):
    with pytest.raises(ValueError):
        positive_seconds(value)


def process_is_running(pid):
    status = Path(f"/proc/{pid}/stat")
    if not status.exists():
        return False
    try:
        return status.read_text().split(") ", 1)[1][0] not in "ZX"
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux process-group liveness evidence")
def test_timeout_terminates_native_and_descendant_and_preserves_diagnostics(tmp_path):
    pids = tmp_path / "pids.json"
    script = ("import json,os,subprocess,sys,time; from pathlib import Path; "
              "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); "
              "Path(sys.argv[1]).write_text(json.dumps([os.getpid(),child.pid])); "
              "print('real child reached blocked stage',file=sys.stderr,flush=True); time.sleep(120)")
    started = time.monotonic()
    with pytest.raises(ProcessFailure) as caught:
        command = [sys.executable, "-c", script, str(pids)]
        if Path("/usr/bin/time").is_file():
            command = ["/usr/bin/time", "-f", "%M", "-o", str(tmp_path / "rss.txt"), *command]
        run_logged(command, stdout_path=tmp_path / "stdout.log",
                   stderr_path=tmp_path / "stderr.log", timeout=1.0, stage="native")
    assert time.monotonic() - started < 10
    details = caught.value.details
    assert details["status"] == "timed-out" and details["stage"] == "native"
    assert "real child reached blocked stage" in details["stderr_tail"]
    assert (tmp_path / "stderr.log").is_file()
    parent, child = json.loads(pids.read_text())
    deadline = time.monotonic() + 3
    while (process_is_running(parent) or process_is_running(child)) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not process_is_running(parent) and not process_is_running(child)


def test_logged_failure_includes_stderr_and_does_not_replace_attempt_logs(tmp_path):
    stdout, stderr = tmp_path / "stdout.log", tmp_path / "stderr.log"
    command = [sys.executable, "-c", "import sys; sys.stderr.write('resource preflight refused\\n'); sys.exit(37)"]
    with pytest.raises(ProcessFailure) as caught:
        run_logged(command, stdout_path=stdout, stderr_path=stderr, timeout=5, stage="true-octave-reference")
    assert caught.value.details["exit_code"] == 37
    assert "resource preflight refused" in str(caught.value)
    before = evidence_files(stdout, stderr)
    with pytest.raises(FileExistsError):
        run_logged(command, stdout_path=stdout, stderr_path=stderr, timeout=5, stage="true-octave-reference")
    assert evidence_files(stdout, stderr) == before


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="POSIX process-group interruption")
def test_interruption_terminates_descendants_and_keeps_attempt_logs(tmp_path):
    pids = tmp_path / "pids.json"
    script = ("import json,os,subprocess,sys,time; from pathlib import Path; "
              "child=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); "
              "Path(sys.argv[1]).write_text(json.dumps([os.getpid(),child.pid])); time.sleep(120)")
    def interrupt(signum, frame):
        raise KeyboardInterrupt("deterministic controller interruption")
    previous = signal.signal(signal.SIGALRM, interrupt)
    try:
        signal.setitimer(signal.ITIMER_REAL, 1.0)
        with pytest.raises(KeyboardInterrupt, match="controller interruption"):
            run_logged([sys.executable, "-c", script, str(pids)], stdout_path=tmp_path / "stdout.log",
                       stderr_path=tmp_path / "stderr.log", timeout=30, stage="true-octave-reference")
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    parent, child = json.loads(pids.read_text())
    deadline = time.monotonic() + 3
    while (process_is_running(parent) or process_is_running(child)) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not process_is_running(parent) and not process_is_running(child)
    assert (tmp_path / "stdout.log").is_file() and (tmp_path / "stderr.log").is_file()


def test_noise_free_attempt_refuses_to_replace_shared_evidence(tmp_path):
    from benchmarks.run import noise_free_gate
    output = tmp_path / "native"
    shared = tmp_path / "native_shared.npz"
    np.savez_compressed(shared, clean=np.arange(4, dtype=np.float64))
    before = evidence_files(shared)
    with pytest.raises(ValueError, match="must be fresh"):
        noise_free_gate([], tmp_path / "not-needed.npz", output, dtype="f64", backend="cpu",
                        protocol="repository-cached", threads=2)
    assert evidence_files(shared) == before
