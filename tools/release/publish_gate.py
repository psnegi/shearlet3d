#!/usr/bin/env python3
"""Copy publication bytes only after exact CPU/CUDA, full-volume and rights proof.

Every final wheel and native archive needs its own installed/extracted numerical
execution. CPU-only rows and source-commit-only reports cannot prove CUDA bytes.
This program never rebuilds or amends an artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

from gate import check_scenarios, inventory, proof, rights, sha, tomllib, write_json

TARGETS = {"x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "x86_64-pc-windows-msvc",
           "x86_64-apple-darwin", "aarch64-apple-darwin"}
CUDA_TARGETS = {"x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"}
PYTHONS = {"310", "311", "312", "313", "314"}
ROOT = Path(__file__).resolve().parents[2]


def finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def reference_proof(root: Path, inventories: list[dict], commit: str) -> list[dict]:
    expected = {item["artifact"]: item for item in inventories}
    datasets = {item["name"]: item for item in tomllib.loads((ROOT / "benchmarks/datasets.toml").read_text())["datasets"]}
    observed = set()
    sealed = []
    fields = ("dataset", "protocol", "sigma", "seed", "backend", "dtype")
    for path in root.rglob("summary.json"):
        report = json.loads(path.read_text())
        identity = report.get("environment", {}).get("release_artifact") or {}
        name = identity.get("artifact")
        if name not in expected or name in observed:
            raise ValueError(f"unknown/duplicate artifact numerical proof: {name}")
        actual = expected[name]
        executed = {row["path"]: row["sha256"] for row in actual["files"]
                    if (not name.endswith(".whl") and row["path"].startswith("bin/")) or
                    (name.endswith(".whl") and not row["path"].endswith(".dist-info/RECORD"))}
        bound = {"schema_version": 2, "artifact": name, "sha256": actual["sha256"], "commit": commit,
                 "target": actual["target"], "cuda": actual["cuda"],
                 "entry": "wheel" if name.endswith(".whl") else "native", "executed_members": executed}
        if (identity != bound or report.get("schema_version") != 2 or report.get("passed") is not True or report.get("failures") or
                report.get("release_evidence_status") != "artifact-bound-pending-publication-gates"):
            raise ValueError(f"missing/failed exact installed artifact numerical binding: {name}")
        backends = ("cpu", "cuda:0") if actual["cuda"] else ("cpu",)
        wanted = {(dataset, protocol, sigma, seed, backend, dtype)
                  for dataset in datasets for protocol in ("repository-cached", "recalibrated")
                  for sigma in (30, 40, 50) for seed in (0, 1, 2)
                  for backend in backends for dtype in ("f64", "f32")}
        synthetic = {("synthetic-motion", "recalibrated", 30, 0, backend, dtype)
                     for backend in backends for dtype in ("f64", "f32")}
        rows = report.get("cases", [])
        keys = [tuple(row.get(field) for field in fields) for row in rows]
        if len(keys) != len(set(keys)) or set(keys) != wanted | synthetic:
            raise ValueError(f"exact full-volume CPU/CUDA protocol/dataset/sigma/seed/dtype proof missing: {name}")
        for row in rows:
            key = tuple(row[field] for field in fields)
            if row.get("passed") is not True or row.get("numerical_passed") is not True:
                raise ValueError(f"failed matched case: {name}: {key}")
            record_ref = row.get("case_record", {})
            record_path = (path.parent / record_ref.get("path", "")).resolve()
            if not record_path.is_relative_to(path.parent.resolve()) or not record_path.is_file():
                raise ValueError(f"missing/unsafe full numerical case record: {name}: {key}")
            if sha(record_path.read_bytes()) != record_ref.get("sha256"):
                raise ValueError(f"changed full numerical case record: {name}: {key}")
            case = json.loads(record_path.read_text())
            if tuple(case.get(field) for field in fields) != key or case.get("release_artifact") != bound or case.get("passed") is not True:
                raise ValueError(f"case artifact/backend/dtype binding mismatch: {name}: {key}")
            dataset = datasets.get(case["dataset"])
            shape = dataset["shape"] if dataset else [48, 96, 48]
            if case.get("original_shape") != shape or case.get("padded_shape") != shape:
                raise ValueError(f"cropped/non-full-volume numerical proof: {name}: {key}")
            if dataset and case.get("data_sha256") != dataset["sha256"]:
                raise ValueError(f"wrong private dataset bytes: {name}: {key}")
            process = case.get("process", {})
            transform = process.get("native_report", {}).get("transform", {})
            if (process.get("exit_code") != 0 or not process.get("command") or
                    transform.get("backend") != case["backend"] or
                    transform.get("dtype") != {"f64": "float64", "f32": "float32"}[case["dtype"]]):
                raise ValueError(f"actual execution backend/dtype mismatch: {name}: {key}")
            quality = case.get("quality_gate", {})
            reference_psnr = case.get("metrics", {}).get("reference", {}).get("volume", {}).get("psnr_db")
            native_psnr = case.get("metrics", {}).get("native", {}).get("volume", {}).get("psnr_db")
            if (quality.get("passed") is not True or quality.get("maximum_unexplained_loss_db") != 0.05 or
                    not finite(reference_psnr) or not finite(native_psnr) or reference_psnr - native_psnr > 0.05 + 1e-12):
                raise ValueError(f"matched 0.05 dB quality proof failed: {name}: {key}")
            intermediates = case.get("intermediates", {})
            comparisons = intermediates.get("comparisons", {})
            if intermediates.get("passed") is not True or set(comparisons) != {
                    "prethreshold_coefficients", "calibration_gains", "thresholds", "pyramid_bands"}:
                raise ValueError(f"missing full intermediate proof: {name}: {key}")
            for comparison in comparisons.values():
                arrays = comparison.get("arrays", {})
                if comparison.get("passed") is not True or not arrays or any(
                        value.get("passed") is not True or value.get("dtype_tolerance") != case["dtype"]
                        for value in arrays.values()):
                    raise ValueError(f"failed/wrong-precision intermediate proof: {name}: {key}")
            noisefree = case.get("noise_free_gate", {})
            limits = (1e-10, 1e-9) if case["dtype"] == "f64" else (2e-5, 2e-5)
            if (noisefree.get("passed") is not True or not finite(noisefree.get("relative_l2")) or
                    not finite(noisefree.get("peak_normalized_max_error")) or
                    noisefree["relative_l2"] > limits[0] or noisefree["peak_normalized_max_error"] > limits[1]):
                raise ValueError(f"missing/failed filtered noise-free proof: {name}: {key}")
            if not case.get("actual_tensor_hashes") or any(not re.fullmatch(r"[0-9a-f]{64}", case.get(field, ""))
                    for field in ("reference_manifest_sha256", "shared_tensors_sha256", "reference_output_sha256", "native_output_sha256")):
                raise ValueError(f"missing matched tensor/output identity: {name}: {key}")
        observed.add(name)
        sealed.append({"artifact": name, "summary_sha256": sha(path.read_bytes()), "cases": len(rows)})
    if observed != set(expected):
        raise ValueError(f"full installed CPU/CUDA numerical proofs missing: {sorted(set(expected) - observed)}")
    return sealed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--gpu", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rights(args.commit)
    artifacts = list(args.input.rglob("*.whl")) + list(args.input.rglob("*.tar.gz")) + list(args.input.rglob("*.zip"))
    seen, wheels, native, cuda = set(), set(), set(), []
    inventories = []
    for path in artifacts:
        if path.name in seen:
            raise ValueError(f"duplicate release filename: {path.name}")
        seen.add(path.name)
        actual = inventory(path, args.commit)
        approved = list(args.input.rglob(path.name + ".inventory.json"))
        if len(approved) != 1 or json.loads(approved[0].read_text()) != actual:
            raise ValueError(f"release artifact differs from approved bytes: {path.name}")
        target = actual["target"]
        if target not in TARGETS or actual["cuda"] != (target in CUDA_TARGETS and (path.suffix == ".whl" or "-cuda." in path.name)):
            raise ValueError(f"unadvertised target/CUDA variant: {path.name}")
        if path.suffix == ".whl":
            tags = re.findall(r"-cp(3\d+)-", path.name)
            if len(tags) != 1 or tags[0] not in PYTHONS or (target, tags[0]) in wheels:
                raise ValueError(f"duplicate/unsupported CPython wheel: {path.name}")
            wheels.add((target, tags[0]))
        else:
            variant = (target, actual["cuda"])
            expected_name = "shearlet3d-" + target + ("-cuda" if actual["cuda"] else "-cpu") + (".zip" if "windows" in target else ".tar.gz")
            if variant in native or path.name != expected_name:
                raise ValueError(f"duplicate/incorrect native variant: {path.name}")
            native.add(variant)
        if actual["cuda"]:
            cuda.append(path)
        inventories.append(actual)
    if (wheels != {(target, python) for target in TARGETS for python in PYTHONS} or
            native != {(target, False) for target in TARGETS} | {(target, True) for target in CUDA_TARGETS}):
        raise ValueError("release requires 25 CPython wheels, five CPU native archives and two additional CUDA archives")
    cpu = list(args.input.rglob("*cpu-smoke.json"))
    expected_hashes = {item["artifact"]: item["sha256"] for item in inventories}
    cpu_observed = {}
    if len(cpu) != 27:
        raise ValueError("25 wheel/CPU reports and two CUDA-native CPU reports are required")
    for path in cpu:
        report = json.loads(path.read_text())
        check_scenarios(report, "cpu")
        if report.get("schema_version") != 2 or not report.get("commands"):
            raise ValueError(f"missing/failed installed CPU scenarios: {path}")
        if report.get("commit") != args.commit or not report.get("artifacts"):
            raise ValueError(f"CPU proof release identity missing/mismatched: {path}")
        for name, checksum in report["artifacts"].items():
            if name in cpu_observed or expected_hashes.get(name) != checksum:
                raise ValueError(f"CPU proof artifact checksum mismatch/duplicate: {name}")
            cpu_observed[name] = checksum
    if cpu_observed != expected_hashes:
        raise ValueError("CPU proofs do not cover every final artifact byte")
    gpu_reports = list(args.gpu.rglob("*.json"))
    proof(argparse.Namespace(artifact=cuda, report=gpu_reports, commit=args.commit))
    numerical = reference_proof(args.reference, inventories, args.commit)
    if args.output.exists():
        raise ValueError("publication output must be a new directory")
    args.output.mkdir(parents=True)
    for path in artifacts:
        shutil.copyfile(path, args.output / path.name)
    write_json(args.output / "release-provenance.json", {"schema_version": 2, "commit": args.commit, "artifacts": inventories,
               "gpu_reports": [{"name": p.name, "sha256": sha(p.read_bytes())} for p in gpu_reports],
               "numerical_proofs": numerical})
    (args.output / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n" for path in sorted(args.output.iterdir()) if path.is_file()))


if __name__ == "__main__":
    main()
