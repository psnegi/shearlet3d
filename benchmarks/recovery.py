# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verified immutable evidence reuse and atomic experiment checkpoints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from tools.reference.export import CACHE_SHA256, HERE, PIN, sha256, write_json

STATE_SCHEMA = 1
REQUIRED_ARCHIVES = {"shared.npz", "result.npz", "reference_coefficients.npz",
                     "calibration.npz", "thresholds.npz", "pyramid_observation.npz"}


def require_hash(path: Path, expected: str) -> None:
    if path.is_symlink() or not path.is_file() or sha256(path) != expected:
        raise ValueError(f"Evidence missing or SHA-256 mismatch: {path}")


def validate_reference(path: Path, expected: dict[str, Any], sources: dict[str, Any]) -> dict[str, Any]:
    """Accept old producer manifests, never rewrite their controller identity."""
    manifest_path = path / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(f"Incomplete reference (no final producer manifest): {path}")
    manifest = json.loads(manifest_path.read_text())
    if (not isinstance(manifest, dict) or any(not isinstance(manifest.get(key), dict)
            for key in ("configuration", "provenance", "archives", "shearlet"))):
        raise ValueError(f"Malformed reference producer manifest: {path}")
    if (not isinstance(manifest["provenance"].get("harness_sha256"), dict) or
            not isinstance(manifest["shearlet"].get("timing"), dict)):
        raise ValueError(f"Malformed reference provenance/timing: {path}")
    cfg = manifest["configuration"]
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"Reference configuration mismatch {key}: {path}: {cfg.get(key)!r} != {value!r}")
    provenance = manifest["provenance"]
    if (provenance.get("commit") != PIN or provenance.get("source_sha256") != sources["sha256"]
            or provenance.get("reference_kind") != "actual GNU Octave invocation"
            or manifest.get("interpreter_kind") != "GNU Octave"):
        raise ValueError(f"Reference pinned source/producer mismatch: {path}")
    # Python process-control edits are not numerical edits. Preserve, but do not
    # require equality of, the historical export.py producer hash.
    for name in ("export_reference.m", "pinned_sources.json"):
        if provenance.get("harness_sha256", {}).get(name) != sha256(HERE / name):
            raise ValueError(f"Reference numerical harness mismatch {name}: {path}")
    if provenance.get("adapter") != sources["adapter"]:
        raise ValueError(f"Reference staged numerical adapter mismatch: {path}")
    if provenance.get("input_sha256") != sources["input_sha256"]:
        raise ValueError(f"Reference dataset SHA-256 mismatch: {path}")
    if (cfg["protocol"] == "repository-cached" and
            (provenance.get("cache_sha256") != CACHE_SHA256 or provenance.get("cache_expected_sha256") != CACHE_SHA256)):
        raise ValueError(f"Reference calibration cache mismatch: {path}")
    if manifest.get("fftw_threads") != expected["threads"]:
        raise ValueError(f"Reference actual FFTW thread count mismatch: {path}")
    repeats = manifest.get("shearlet", {}).get("timing", {}).get("warm_compute_seconds")
    if (not isinstance(repeats, list) or len(repeats) != expected["warm_repeats"] or
            any(not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0 for value in repeats)):
        raise ValueError(f"Incomplete reference timing repeats: {path}")
    archives = manifest["archives"]
    if not REQUIRED_ARCHIVES <= archives.keys():
        raise ValueError(f"Incomplete reference archives: {path}")
    for name, archive in archives.items():
        if Path(name).name != name or not name.endswith(".npz"):
            raise ValueError(f"Invalid reference archive name: {name}")
        target = path / name
        require_hash(target, archive["sha256"])
        if target.stat().st_size != archive["bytes"]:
            raise ValueError(f"Reference archive size mismatch: {target}")
    # Old manifests hash result.npz, not its redundant denoised.npy convenience
    # view. Verify the latter against the recorded canonical numeric bytes.
    result_entries = {entry["key"]: entry for entry in archives["result.npz"]["arrays"]}
    result = np.load(path / "denoised.npy", allow_pickle=False, mmap_mode="r")
    entry = result_entries["denoised"]
    expected_dtype = "float64" if expected["data_class"] == "double" else "float32"
    if (list(result.shape) != expected["shape"] or list(result.shape) != entry["shape"]
            or str(result.dtype) != entry["dtype"] or str(result.dtype) != expected_dtype or
            hashlib.sha256(np.ascontiguousarray(result).data).hexdigest() != entry["sha256_c_order_bytes"]):
        raise ValueError(f"Reference denoised output mismatch: {path}")
    with np.load(path / "shared.npz", allow_pickle=False) as shared:
        metadata = json.loads(shared["metadata_json"].tobytes().decode("utf-8"))
        tensor_entries = {entry["key"]: entry for entry in archives["shared.npz"]["arrays"]}
        for key, value in {"reference_commit": PIN, "reference_engine": "GNU Octave", "protocol": expected["protocol"],
                "observation_seed": expected["seed"], "calibration_seed": expected["calibration_seed"], "sigma": expected["sigma"]}.items():
            if metadata.get(key) != value:
                raise ValueError(f"Reference actual shared provenance mismatch {key}: {path}")
        for name in ("clean", "observation", "observation_noise", "calibration_noise"):
            value = shared[name]
            if list(value.shape) != expected["shape"] or str(value.dtype) != expected_dtype:
                raise ValueError(f"Reference tensor shape/dtype mismatch {name}: {path}")
            digest = hashlib.sha256(np.ascontiguousarray(value).data).hexdigest()
            if digest != tensor_entries[name]["sha256_c_order_bytes"] or digest != metadata.get(name + "_sha256"):
                raise ValueError(f"Reference shared tensor digest mismatch {name}: {path}")
        if metadata.get("source_data_sha256") != sources["input_sha256"]:
            raise ValueError(f"Reference shared dataset identity mismatch: {path}")
    return manifest


def fresh_attempt(parent: Path, label: str) -> Path:
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    number = 1
    while True:
        candidate = parent / f"{label}.{number:04d}"
        try:
            candidate.mkdir(mode=0o700)
            return candidate
        except FileExistsError:
            number += 1


def checkpoint(output: Path, state: dict[str, Any], status: str | None = None) -> None:
    if status is not None:
        state["status"] = status
    state["requested_count"] = len(state["requested"])
    state["completed_count"] = len(state["completed"])
    state["pending_count"] = state["requested_count"] - state["completed_count"]
    write_json(output / "state.json", state)


def open_state(output: Path, *, resume: bool, configuration: dict[str, Any],
               native_identity: dict[str, Any], requested: list[str]) -> dict[str, Any]:
    if resume:
        if not (output / "state.json").is_file():
            raise ValueError("Legacy outputs have no strict configuration/artifact checkpoint and cannot be resumed in place. "
                             "Preserve this run; use a NEW --output with --reuse-reference-from " + str(output))
        state = json.loads((output / "state.json").read_text())
        if not isinstance(state, dict) or state.get("schema_version") != STATE_SCHEMA:
            raise ValueError("Unsupported experiment state schema")
        if (any(not isinstance(state.get(key), dict) for key in
                ("configuration", "native_identity", "completed", "references", "noise_free", "failed_cases"))
                or not isinstance(state.get("requested"), list) or not isinstance(state.get("failures"), list)):
            raise ValueError("Malformed experiment checkpoint schema")
        if state["configuration"] != configuration or state["requested"] != requested:
            raise ValueError("Resume experiment configuration/requested matrix mismatch")
        if state["native_identity"] != native_identity:
            raise ValueError("Resume native executable/artifact identity mismatch; use NEW --output --reuse-reference-from OLD_ROOT")
        if not set(state["completed"]) <= set(requested):
            raise ValueError("Checkpoint contains unrequested completed cases")
        for entry in state["references"].values():
            if (not isinstance(entry, dict) or not isinstance(entry.get("expected"), dict)
                    or not isinstance(entry.get("path"), str) or not isinstance(entry.get("manifest_sha256"), str)
                    or "input_sha256" not in entry):
                raise ValueError("Malformed reference evidence checkpoint")
        # Validate all committed files, not only the next selected case.
        for entry in [*state["completed"].values(), *state["noise_free"].values()]:
            if not isinstance(entry, dict) or not isinstance(entry.get("files"), dict) or not entry["files"]:
                raise ValueError("Malformed completed evidence checkpoint")
            for name, digest in entry["files"].items():
                require_hash(Path(name), digest)
        return state
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Benchmark output must be fresh unless --resume: {output}")
    return {"schema_version": STATE_SCHEMA, "status": "partial", "configuration": configuration,
            "native_identity": native_identity, "requested": requested, "completed": {},
            "references": {}, "noise_free": {}, "failures": [], "failed_cases": {}, "active": None}


def evidence_files(*paths: Path) -> dict[str, str]:
    result = {}
    for path in paths:
        for target in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if target.is_file():
                result[str(target.resolve())] = sha256(target)
    return result
