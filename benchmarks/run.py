#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run true Octave/native matched-volume experiments; keep source video images private.

Default protocols each contain 27 full-volume original-data cases per backend/dtype.
A separate original synthetic-motion case supplies unconditional public visual evidence.
Actual Octave observation/calibration tensors, not cross-library seed labels, are shared.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from html import escape
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import signal
import sys
import tempfile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.reference.export import acquire_reference, export_reference, prepare_stage, sha256, write_json
from tools.reference.process import ProcessFailure, positive_seconds, run_logged, stderr_tail
from benchmarks.recovery import checkpoint, evidence_files, fresh_attempt, open_state, require_hash, validate_reference
from tools.validation.compare import compare_archives, image_metrics, quality_gate, strict_value
from tools.validation.gallery import render_case

try:
    import tomllib
except ModuleNotFoundError:
    try:
        import tomli as tomllib
    except ModuleNotFoundError as exc:
        raise SystemExit("Python 3.10 benchmark tools need developer dependency tomli (or Python >=3.11)") from exc


def command_metadata(command: list[str], timeout: float = 30) -> dict[str, Any]:
    try:
        with tempfile.TemporaryDirectory(prefix="shearlet-process-metadata-") as temporary:
            stdout=Path(temporary)/"stdout.log"; stderr=Path(temporary)/"stderr.log"
            try:
                result=run_logged(command,stdout_path=stdout,stderr_path=stderr,timeout=timeout,stage="environment-metadata")
            except ProcessFailure as exc:
                result=exc.details
            return {"command":command,"exit_code":result["exit_code"],"state":result["status"],
                "stdout":stdout.read_text(errors="replace").strip(),"stderr":stderr.read_text(errors="replace").strip()}
    except OSError as exc:
        return {"command":command,"state":"unavailable","error":str(exc)}


def environment_metadata(cli: list[str], native_timeout: float = 1800) -> dict[str, Any]:
    cpu="unavailable"
    info=Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text().splitlines():
            if line.startswith("model name"):
                cpu=line.split(":",1)[1].strip()
                break
    versions={}
    for name in ("shearlet3d","numpy","scipy","matplotlib","nvidia-cufft-cu12","nvidia-cuda-nvrtc-cu12","nvidia-nvjitlink-cu12"):
        try: versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name]={"state":"not-installed"}
    gpu=command_metadata(["nvidia-smi","--query-gpu=name,driver_version,memory.total","--format=csv,noheader"])
    return {"platform":platform.platform(),"machine":platform.machine(),"cpu_model":cpu,
            "logical_cpus":os.cpu_count(),"python":sys.version,"packages":versions,
            "compiler":command_metadata(["rustc","--version","--verbose"]),
            "source_commit":command_metadata(["git","-C",str(ROOT),"rev-parse","HEAD"]),
            "native_version":command_metadata(cli+["--version"],timeout=min(30,native_timeout)),"gpu":gpu,
            "native_executable_sha256":sha256(Path(cli[0])),
            "fft_version_location":"per-case process.native_report.environment, embedded by native build",
            "thread_environment":{key:os.environ.get(key) for key in ("OMP_NUM_THREADS","RAYON_NUM_THREADS","OPENBLAS_NUM_THREADS")}}


def release_identity(args: argparse.Namespace, cli: list[str]) -> dict[str, Any] | None:
    if args.release_artifact is None:
        return None
    if args.release_inventory is None or not args.release_commit:
        raise ValueError("Release benchmarks require final artifact, inventory and release commit")
    sys.path.insert(0,str(ROOT/"tools/release"))
    from gate import inventory, members
    artifact=args.release_artifact.resolve()
    actual=inventory(artifact,args.release_commit)
    if json.loads(args.release_inventory.read_text())!=actual:
        raise ValueError("Final benchmark artifact differs from approved inventory")
    payload=members(artifact)
    executed={}
    if artifact.suffix==".whl":
        if not args.installed_wheel:
            raise ValueError("Wheel proof must execute the installed wheel CLI")
        distributions=[importlib.metadata.distribution(name) for name in ("shearlet3d","psnegi-shearlet3d")
                       if any((dist.metadata["Name"] or "").lower().replace("_","-")==name
                              for dist in importlib.metadata.distributions())]
        if len(distributions)!=1:
            raise ValueError("One installed project distribution is required")
        distribution=distributions[0]
        for name,data in payload.items():
            if name.endswith(".dist-info/RECORD"):
                continue  # pip regenerates RECORD; all actual payload bytes are checked.
            installed=Path(distribution.locate_file(name))
            if not installed.is_file() or hashlib.sha256(installed.read_bytes()).hexdigest()!=hashlib.sha256(data).hexdigest():
                raise ValueError(f"Installed wheel member differs from final artifact: {name}")
            executed[name]=hashlib.sha256(data).hexdigest()
    else:
        if args.installed_wheel:
            raise ValueError("Native proof must execute the extracted archive binary")
        binaries={name:data for name,data in payload.items() if name.startswith("bin/")}
        if len(binaries)!=1:
            raise ValueError("Native artifact must have exactly one executable")
        name,data=next(iter(binaries.items()))
        if sha256(Path(cli[0]))!=hashlib.sha256(data).hexdigest():
            raise ValueError("Executed native binary differs from final archive")
        executed[name]=hashlib.sha256(data).hexdigest()
    return {"schema_version":2,"artifact":actual["artifact"],"sha256":actual["sha256"],
            "commit":args.release_commit,"target":actual["target"],"cuda":actual["cuda"],
            "entry":"wheel" if args.installed_wheel else "native","executed_members":executed}


def run_native(cli: list[str], shared: Path, output: Path, *, protocol: str,
               dtype: str, backend: str, sigma: float, threads: int | None,
               warm_repeats: int = 3, multipliers: tuple[float, ...] | None = None,
               timeout: float = 1800, stage: str = "native") -> dict[str, Any]:
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Native case output must be fresh: {output}")
    output.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    command=cli+["validate-case","--input",str(shared),"--output",str(output),
                 "--protocol",protocol,"--dtype",dtype,"--backend",backend,
                 "--sigma",str(sigma),"--warm-repeats",str(warm_repeats)]
    if threads is not None: command += ["--threads",str(threads)]
    if multipliers is not None: command += ["--multipliers",",".join(str(value) for value in multipliers)]
    # GNU time observes THIS process tree, unlike cumulative RUSAGE_CHILDREN.
    time_exe=shutil.which("/usr/bin/time")
    rss_path=output.parent/f"{output.name}.process_peak_rss_kib.txt"
    stdout_path=output.parent/f"{output.name}.stdout.log"
    stderr_path=output.parent/f"{output.name}.stderr.log"
    invocation=([time_exe,"-f","%M","-o",str(rss_path)]+command) if time_exe and sys.platform.startswith("linux") else command
    print(f"[{stage}] Starting {backend}/{dtype}; deadline {timeout:g}s; logs {output.parent}", flush=True)
    execution=run_logged(invocation,stdout_path=stdout_path,stderr_path=stderr_path,timeout=timeout,stage=stage)
    record={"command":command,"exit_code":execution["exit_code"],"stdout_log":str(stdout_path),"stderr_log":str(stderr_path),
            "total_including_process_startup_and_io_seconds":execution["elapsed_seconds"],
            "timeout_seconds":timeout}
    if rss_path.is_file():
        try: record["process_peak_rss_bytes"]=int(rss_path.read_text().strip())*1024
        except ValueError: record["process_peak_rss_bytes"]={"state":"unavailable"}
    else: record["process_peak_rss_bytes"]={"state":"unavailable","reason":"per-process RSS measurement unavailable"}
    for required in ("denoised.npy","metrics.json","native_coefficients.npz","calibration.npz","comparison_gains.npz","thresholds.npz","pyramid_observation.npz"):
        if not (output/required).is_file():
            raise RuntimeError(f"Native validate-case did not produce required real artifact: {output/required}")
    record["native_report"]=json.loads((output/"metrics.json").read_text())
    transform=record["native_report"].get("transform",{})
    if transform.get("backend")!=backend or transform.get("dtype")!={"f64":"float64","f32":"float32"}[dtype]:
        raise RuntimeError("Native case report backend/dtype disagrees with requested execution")
    timing=record["native_report"].get("timing",{})
    repeats=timing.get("warm_repeats_seconds")
    if not isinstance(repeats,list) or len(repeats)!=warm_repeats:
        raise RuntimeError(f"Native report must contain {warm_repeats} actual synchronized warm repeats")
    record["peak_device_memory_bytes"]=timing.get("peak_device_bytes")
    if record["peak_device_memory_bytes"] is None:
        record["peak_device_memory_bytes"]={"state":"unavailable","reason":timing.get("peak_device_status","executor did not report measured peak device allocation")}
    observed=np.load(output/"denoised.npy",allow_pickle=False,mmap_mode="r")
    if observed.dtype != np.dtype("float64" if dtype=="f64" else "float32"):
        raise RuntimeError(f"Native output dtype disagrees with requested precision: {observed.dtype}")
    record["hashes"]={path.name:sha256(path) for path in output.iterdir() if path.suffix in (".npy",".npz",".json")}
    return record


def finite_number(value: Any) -> float | None:
    return float(value) if isinstance(value,(int,float)) and np.isfinite(value) else None




def noise_free_gate(cli: list[str], shared: Path, output: Path, *, dtype: str,
                    backend: str, protocol: str, threads: int | None, timeout: float = 1800) -> dict[str, Any]:
    noisefree=output.parent/f"{output.name}_shared.npz"
    if noisefree.exists() or (output.exists() and any(output.iterdir())):
        raise ValueError(f"Noise-free attempt must be fresh: {output}")
    with np.load(shared,allow_pickle=False) as arrays:
        tensors={key:arrays[key] for key in arrays.files}
    clean=tensors["clean"]
    tensors["observation"]=clean
    tensors["observation_noise"]=np.zeros_like(clean)
    provenance=json.loads(tensors["metadata_json"].astype(np.uint8,copy=False).tobytes().decode("utf-8"))
    provenance["source_shared_archive_sha256"]=sha256(shared)
    provenance["source_observation_seed"]=provenance.get("observation_seed")
    provenance["source_observation_rng_state"]=provenance.pop("observation_rng_state",None)
    provenance["observation_seed"]=None
    provenance["case_kind"]="noise-free filtered analysis/synthesis regression; sigma1 and zero multipliers avoid identity fastpath"
    provenance["sigma"]=1.0
    provenance["multipliers"]=[0.0,0.0,0.0]
    provenance["observation_noise_definition"]="analytic zero tensor, not a random draw"
    for key in ("observation","observation_noise"):
        provenance[key+"_sha256"]=hashlib.sha256(tensors[key].tobytes(order="C")).hexdigest()
    tensors["metadata_json"]=np.frombuffer(json.dumps(provenance,allow_nan=False).encode("utf-8"),dtype=np.uint8)
    np.savez_compressed(noisefree,**tensors)
    process=run_native(cli,noisefree,output,protocol=protocol,dtype=dtype,backend=backend,sigma=1,threads=threads,
                       multipliers=(0.0,0.0,0.0),timeout=timeout,stage="noise-free-native")
    reconstruction=np.load(output/"denoised.npy",allow_pickle=False)
    delta=reconstruction.astype(np.float64)-clean.astype(np.float64)
    norm=float(np.linalg.norm(clean.ravel()))
    relative=float(np.linalg.norm(delta.ravel()))/max(norm,np.finfo(float).tiny)
    peak_error=float(np.max(np.abs(delta)))/max(1.0,float(np.max(np.abs(clean))))
    relative_limit,peak_limit=(1e-10,1e-9) if dtype=="f64" else (2e-5,2e-5)
    return {"passed":relative<=relative_limit and peak_error<=peak_limit,
            "execution_path":"filtered denoise sigma1, multipliers0/0/0; no sigma0 identity shortcut",
            "relative_l2":relative,"peak_normalized_max_error":peak_error,
            "relative_l2_limit":relative_limit,"peak_normalized_max_error_limit":peak_limit,"process":process}


def compare_case(reference: Path, native: Path, dtype: str) -> dict[str, Any]:
    with np.load(reference/"shared.npz",allow_pickle=False) as shared:
        input_peak=float(np.max(np.abs(shared["observation"])))
    reports={
      "prethreshold_coefficients":compare_archives(reference/"reference_coefficients.npz",native/"native_coefficients.npz",
          input_peak=input_peak,dtype=dtype,allowed_extra_keys=("metadata_json",)),
      "calibration_gains":compare_archives(reference/"calibration.npz",native/"comparison_gains.npz",input_peak=1,dtype=dtype),
      "thresholds":compare_archives(reference/"thresholds.npz",native/"thresholds.npz",input_peak=1,dtype=dtype),
    }
    # Native CLI exposes generic forward bands separately when available. They
    # are an independent gate, not inferred from roundtrip identity.
    reports["pyramid_bands"]=compare_archives(reference/"pyramid_observation.npz",native/"pyramid_observation.npz",
                                               input_peak=input_peak,dtype=dtype)
    return {"passed":all(report["passed"] for report in reports.values()),"comparisons":reports}


def public_image_grants(path: Path | None, datasets: list[dict[str,Any]]) -> dict[str,Any]:
    if path is None: return {}
    value=json.loads(path.read_text())
    result={}
    for dataset in datasets:
        grant=value.get(dataset["sha256"])
        if not grant: continue
        document=Path(grant.get("permission_document",""))
        if not document.is_absolute(): document=path.parent/document
        if grant.get("image_publication") is not True or not document.is_file() or document.stat().st_size==0:
            raise ValueError(f"Image grant for {dataset['name']} needs a recorded permission document and image_publication=true")
        result[dataset["sha256"]]={"document_sha256":sha256(document),"document":str(document),"scope":grant.get("scope")}
    return result


def performance_evidence(process: dict[str,Any], oracle: dict[str,Any], backend: str) -> dict[str,Any]:
    missing=[]
    timing=process["native_report"]["timing"]
    if finite_number(timing.get("compute_only_seconds")) is None:
        missing.append("native compute-only timing is not measured")
    if finite_number(process["process_peak_rss_bytes"]) is None:
        missing.append("native per-process peak RSS is not measured")
    if finite_number(oracle["provenance"].get("process_peak_rss_bytes")) is None:
        missing.append("Octave per-process peak RSS is not measured")
    if backend.startswith("cuda") and finite_number(process["peak_device_memory_bytes"]) is None:
        missing.append("CUDA device peak memory is not measured")
    return {"complete":not missing,"missing":missing,
            "rule":"no compute-only/transfer-inclusive or memory performance claim from unavailable fields"}


def write_case_metrics(path: Path, record: dict[str,Any]) -> None:
    arrays={"frame_one_based":np.arange(1,len(record["metrics"]["native"]["per_frame"])+1,dtype=np.int64)}
    def numeric(value: Any) -> float:
        if isinstance(value,(int,float)): return float(value)
        return {"positive-infinity":float("inf"),"negative-infinity":float("-inf"),"undefined":float("nan")}[value["state"]]
    for source,metrics in record["metrics"].items():
        for metric in ("psnr_db","snr_db","rmse"):
            values=[row[metric] for row in metrics["per_frame"]]
            arrays[f"{source}_{metric}"]=np.array([numeric(value) for value in values],dtype=np.float64)
            arrays[f"{source}_{metric}_state"]=np.array([value["state"] if isinstance(value,dict) else "finite" for value in values],dtype="U32")
            volume=metrics["volume"][metric]
            arrays[f"{source}_volume_{metric}"]=np.asarray(numeric(volume),dtype=np.float64)
            arrays[f"{source}_volume_{metric}_state"]=np.asarray(volume["state"] if isinstance(volume,dict) else "finite",dtype="U32")
    metadata={key:record[key] for key in ("dataset","protocol","sigma","seed","calibration_seed","backend","dtype","passed")}
    arrays["metadata_json"]=np.frombuffer(json.dumps(metadata,allow_nan=False).encode("utf-8"),dtype=np.uint8)
    np.savez_compressed(path.with_suffix(".npz"),**arrays)
    fields=["scope","frame_one_based",*metadata.keys(),*[f"{name}_{metric}" for name in record["metrics"] for metric in ("psnr_db","snr_db","rmse")]]
    with path.with_suffix(".csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for frame in [None,*range(len(arrays["frame_one_based"]))]:
            row={"scope":"volume" if frame is None else "frame","frame_one_based":"" if frame is None else frame+1,**metadata}
            for name,metrics in record["metrics"].items():
                values=metrics["volume"] if frame is None else metrics["per_frame"][frame]
                for metric in ("psnr_db","snr_db","rmse"):
                    value=values[metric]
                    row[f"{name}_{metric}"]=json.dumps(value,allow_nan=False) if isinstance(value,dict) else value
            writer.writerow(row)


def flatten_row(record: dict[str,Any]) -> dict[str,Any]:
    timing=record["process"]["native_report"]["timing"]
    return {"dataset":record["dataset"],"protocol":record["protocol"],"sigma":record["sigma"],"seed":record["seed"],
      "backend":record["backend"],"dtype":record["dtype"],"passed":record["passed"],
      "numerical_passed":record["numerical_passed"],"performance_evidence_complete":record["performance_evidence"]["complete"],
      "missing_performance_evidence":record["performance_evidence"]["missing"],
      "reference_psnr_db":record["metrics"]["reference"]["volume"]["psnr_db"],
      "native_psnr_db":record["metrics"]["native"]["volume"]["psnr_db"],
      "reference_snr_db":record["metrics"]["reference"]["volume"]["snr_db"],
      "native_snr_db":record["metrics"]["native"]["volume"]["snr_db"],
      "native_rmse":record["metrics"]["native"]["volume"]["rmse"],
      "psnr_loss_db":record["quality_gate"].get("reference_minus_native_psnr_db"),
      "native_cold_transfer_inclusive_seconds":timing.get("cold_transfer_inclusive_seconds"),
      "native_compute_only_seconds":timing.get("compute_only_seconds"),
      "native_compute_only_status":timing.get("compute_only_status"),
      "native_warm_transfer_inclusive_median_seconds":timing.get("warm_median_seconds"),
      "native_warm_spread_seconds":timing.get("warm_spread_seconds"),
      "reference_cold_compute_seconds":record["reference_timing"]["cold_compute_seconds"],
      "reference_warm_compute_median_seconds":record["reference_timing"]["warm_median_seconds"],
      "reference_warm_spread_seconds":record["reference_timing"]["warm_spread_seconds"],
      "total_including_io_seconds":record["process"]["total_including_process_startup_and_io_seconds"],
      "peak_rss_bytes":record["process"]["process_peak_rss_bytes"],
      "peak_device_memory_bytes":record["process"]["peak_device_memory_bytes"]}


def write_tables(output: Path, records: list[dict[str,Any]], environment: dict[str,Any], failures: list[dict[str,Any]],
                 state: dict[str,Any]) -> None:
    rows=[flatten_row(record) for record in records]
    for row,record in zip(rows,records):
        case=Path(record["case_record_path"])
        row["case_record"]={"path":case.as_posix(),"sha256":sha256(output/case)}
    if rows:
        with (output/"cases.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({key:json.dumps(value,allow_nan=False) if isinstance(value,(dict,list)) else value for key,value in row.items()})
    means=[]
    group_fields=("dataset","protocol","sigma","backend","dtype")
    groups={tuple(row[key] for key in group_fields) for row in rows}
    for group in sorted(groups):
        selected=[row for row in rows if tuple(row[key] for key in group_fields)==group]
        mean={**dict(zip(group_fields,group)),"cases":len(selected)}
        for metric in ("reference_psnr_db","native_psnr_db","reference_snr_db","native_snr_db"):
            numbers=[finite_number(row[metric]) for row in selected]
            mean["mean_"+metric]=float(np.mean(numbers)) if all(value is not None for value in numbers) else {"state":"undefined","reason":"nonfinite case; inspect rows"}
        means.append(mean)
    if means:
        with (output/"means.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(means[0]))
            writer.writeheader()
            for row in means:
                writer.writerow({key:json.dumps(value,allow_nan=False) if isinstance(value,dict) else value for key,value in row.items()})
    write_json(output/"summary.json",strict_value({"schema_version":2,"environment":environment,"cases":rows,"means":means,"failures":failures,
       "status":state["status"],"requested_count":state["requested_count"],"completed_count":state["completed_count"],
       "pending_count":state["pending_count"],"state_schema_version":state["schema_version"],
       "passed":state["status"]=="completed" and bool(records) and len(records)==state["requested_count"] and not failures and all(record["passed"] for record in records),
       "release_evidence_status":"artifact-bound-pending-publication-gates" if environment.get("release_artifact") else "release-ineligible-private-measurement",
       "publication_approved":False,
       "quality_gate":"no unexplained matched-case PSNR loss greater than 0.05 dB",
       "protocols_are_separate":True,"timing_rule":"native report cold/warm compute and transfer fields; process total separately includes IO",
       "original_data_images":"private unless dataset-specific image permission documented"}))
    html="<!doctype html><meta charset='utf-8'><title>Measured shearlet comparisons</title><h1>Measured matched-volume comparisons</h1>"
    html+="<p>Every row is measured from saved shared tensors. Protocols are never pooled. Raw floats determine metrics; fixed peak 255. "
    html+="Original-video imagery remains private unless dataset-specific rights documents allow publication. Unrun checks are not passes.</p>"
    for title,table in (("All cases",rows),("Means across all seeds by dataset, protocol, sigma, backend and precision",means)):
        html+=f"<h2>{escape(title)}</h2><table border='1'>"
        if table:
            fields=list(table[0]); html+="<tr>"+"".join(f"<th>{escape(key)}</th>" for key in fields)+"</tr>"
            for row in table:
                html+="<tr>"+"".join(f"<td>{escape(str(row.get(key,'')))}</td>" for key in fields)+"</tr>"
        html+="</table>"
    for path in sorted((output/"public").glob("**/index.html")):
        relative=path.relative_to(output).as_posix()
        html+=f"<p><a href='{escape(relative)}'>Public visual evidence: {escape(relative)}</a></p>"
    if failures: html+=f"<h2>Failures</h2><pre>{escape(json.dumps(failures,indent=2))}</pre>"
    (output/"index.html").write_text(html,encoding="utf-8")


def parser() -> argparse.ArgumentParser:
    result=argparse.ArgumentParser(description=__doc__)
    result.add_argument("--datasets-root",type=Path,default=Path(".reference/upstream/Data"))
    result.add_argument("--reference",type=Path,default=Path(".reference/upstream"))
    result.add_argument("--output",type=Path,required=True)
    result.add_argument("--inventory",type=Path,default=ROOT/"benchmarks/datasets.toml")
    result.add_argument("--protocol",action="append",choices=["repository-cached","recalibrated"])
    result.add_argument("--sigma",nargs="+",type=float,default=[30,40,50])
    result.add_argument("--seeds",nargs="+",type=int,default=[0,1,2])
    result.add_argument("--backend",action="append",default=None,help="cpu or cuda:N; repeat to compare devices")
    result.add_argument("--dtype",action="append",choices=["f64","f32"])
    result.add_argument("--native-cli",type=Path,default=Path("shearlet3d"))
    result.add_argument("--installed-wheel",action="store_true",help="Run this interpreter's isolated installed wheel CLI")
    result.add_argument("--release-artifact",type=Path,help="Exact finalized wheel/archive under numerical proof")
    result.add_argument("--release-inventory",type=Path,help="Previously approved final artifact inventory")
    result.add_argument("--release-commit",help="Release revision recorded by the final artifact inventory")
    result.add_argument("--octave")
    default_threads=len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else (os.cpu_count() or 1)
    result.add_argument("--threads",type=int,default=default_threads,help="Matched FFTW/native CPU worker count; default available CPU affinity")
    result.add_argument("--dataset",action="append",help="Select inventory dataset names; default all three full volumes")
    result.add_argument("--synthetic-only",action="store_true",help="Original public synthetic case only, no source videos")
    result.add_argument("--image-permissions",type=Path,help="JSON keyed by exact dataset SHA-256 with recorded permission_document")
    result.add_argument("--resume",action="store_true",help="Resume only this run's validated checkpoint and exact native identity")
    result.add_argument("--reuse-reference-from",type=Path,help="Read verified completed oracle exports from another run; never import native proof")
    result.add_argument("--max-cases",type=int,help="Bound newly attempted requested native cases (noise-free prerequisites are separate)")
    result.add_argument("--continue-on-error",action="store_true",help="Audit remaining cases after failures; default stops at first failure")
    result.add_argument("--reference-timeout",type=positive_seconds,default=7200,help="Octave process-group deadline in seconds")
    result.add_argument("--native-timeout",type=positive_seconds,default=1800,help="Per native/noise-free process-group deadline in seconds")
    return result


def native_identity(cli: list[str], artifact: dict[str,Any] | None, installed_wheel: bool) -> dict[str,Any]:
    identity={"command":cli,"executable_sha256":sha256(Path(cli[0])),"release_artifact":artifact}
    if installed_wheel:
        import importlib.util
        spec=importlib.util.find_spec("shearlet3d")
        if spec is None or spec.origin is None:
            raise RuntimeError("Installed wheel package is unavailable")
        package=Path(spec.origin).parent
        identity["installed_package_files"]={path.relative_to(package).as_posix():sha256(path)
            for path in sorted(package.rglob("*")) if path.is_file() and "__pycache__" not in path.parts and path.suffix!=".pyc"}
    return identity


def main() -> int:
    args=parser().parse_args()
    output=args.output.resolve()
    records=[]; environment={}; state=None; admitted=False
    previous_sigterm=None
    def interrupt(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt(f"signal {signum}")
    if hasattr(signal,"SIGTERM"):
        previous_sigterm=signal.signal(signal.SIGTERM,interrupt)
    def persist(status: str | None = None) -> None:
        checkpoint(output,state,status)
        write_tables(output,records,environment,list(state["failed_cases"].values()),state)
    def failure(exc: BaseException, case: str, stage: str) -> None:
        entry={"case":case,"stage":stage,"error":str(exc),"attempt":state["active"]}
        if isinstance(exc,ProcessFailure): entry["process"]=exc.details
        if state["active"] is not None:
            roots=[Path(state["active"]["path"])]
            if "noise_free_path" in state["active"]: roots.append(Path(state["active"]["noise_free_path"]))
            for root in roots:
                for path in root.glob("**/*.stderr.log"):
                    entry.setdefault("stderr",[]).append({"path":str(path),"tail":stderr_tail(path)})
        state["failures"].append(entry)
        state["failed_cases"][case]=entry
        state["active"]=None
        print(f"[failed] {case}; {stage}: {exc}",file=sys.stderr,flush=True)
        persist("failed")
    try:
        if args.resume and not (output/"state.json").is_file():
            raise ValueError(f"Legacy run cannot resume in place: no state.json configuration/artifact proof. Preserve {output}; "
                             f"use NEW --output with --reuse-reference-from {output}. No old native records will be imported.")
        if not args.resume and output.exists() and any(output.iterdir()):
            raise ValueError(f"Benchmark output must be fresh unless --resume: {output}")
        if any(not np.isfinite(sigma) or sigma<0 for sigma in args.sigma):
            raise ValueError("Noise sigmas must be finite and nonnegative")
        if len(set(args.sigma))!=len(args.sigma) or len(set(args.seeds))!=len(args.seeds):
            raise ValueError("Duplicate sigmas/seeds would repeat scientific cases")
        if args.threads is None or args.threads<1: raise ValueError("threads must be positive")
        if args.max_cases is not None and args.max_cases<0: raise ValueError("max-cases must be nonnegative")
        if args.reuse_reference_from is not None:
            args.reuse_reference_from=args.reuse_reference_from.resolve()
            if args.reuse_reference_from==output or not args.reuse_reference_from.is_dir():
                raise ValueError("reuse-reference-from must name a different existing experiment root")
        if args.installed_wheel:
            cli=[str(Path(sys.executable).resolve()),"-I","-m","shearlet3d"]
        else:
            executable=shutil.which(str(args.native_cli))
            if not executable: raise RuntimeError(f"Installed native CLI required: {args.native_cli}. No Python transform fallback.")
            cli=[str(Path(executable).resolve())]
        artifact_identity=release_identity(args,cli)
        executable_identity=native_identity(cli,artifact_identity,args.installed_wheel)
        inventory=tomllib.loads(args.inventory.read_text())
        datasets=[] if args.synthetic_only else inventory["datasets"]
        if args.dataset:
            wanted=set(args.dataset)
            unknown=wanted-{item["name"] for item in inventory["datasets"]}
            if unknown: raise ValueError(f"Unknown datasets: {sorted(unknown)}")
            datasets=[item for item in datasets if item["name"] in wanted]
        print("[preflight] Verifying requested dataset bytes and pinned numerical sources",flush=True)
        for dataset in datasets:
            path=args.datasets_root/dataset["file"]
            if not path.is_file() or path.stat().st_size!=dataset["bytes"] or sha256(path)!=dataset["sha256"]:
                raise RuntimeError(f"Dataset bytes do not match verified private inventory: {path}; supply the original local MAT, never an automatic download")
            from scipy.io import loadmat
            data=loadmat(path,variable_names=[dataset["key"]])[dataset["key"]]
            if list(data.shape)!=dataset["shape"] or str(data.dtype)!=dataset["dtype"] or [int(data.min()),int(data.max())]!=dataset["range"]:
                raise RuntimeError(f"Dataset variable/dtype/shape/range mismatch: {path}:{dataset['key']}")
            del data
        grants=public_image_grants(args.image_permissions,datasets)
        protocols=list(dict.fromkeys(args.protocol or ["repository-cached","recalibrated"]))
        backends=sorted(set(args.backend or ["cpu"]),key=lambda backend:(backend!="cpu",backend))
        dtypes=sorted(set(args.dtype or ["f64","f32"]),key=lambda dtype:dtype!="f64")
        synthetic={"name":"synthetic-motion","shape":inventory["synthetic"]["shape"],"key":"X", "sha256":None,
                   "rights":"original synthetic; MIT OR Apache-2.0","image_publication":True}
        experiments=[(dataset,protocol,sigma,seed) for dataset in datasets for protocol in protocols for sigma in args.sigma for seed in args.seeds]
        experiments.append((synthetic,"recalibrated",30.0,0))
        reference_specs={f"{dataset['name']}/{protocol}/sigma_{sigma:g}_seed_{seed}":{
            "expected":{"operation":"case","shape":dataset["shape"],"seed":seed,"calibration_seed":1729,
                "sigma":sigma,"protocol":protocol,"data_class":"double","warm_repeats":3,"threads":args.threads,"input_key":dataset["key"]},
            "input_sha256":dataset["sha256"]} for dataset,protocol,sigma,seed in experiments}
        requested=[f"{dataset['name']}/{protocol}/sigma_{sigma:g}_seed_{seed}/{backend.replace(':','_')}_{dtype}"
            for dataset,protocol,sigma,seed in experiments for backend in backends for dtype in dtypes]
        sources=acquire_reference(args.reference.resolve(),require_cache=bool(datasets) and "repository-cached" in protocols)
        with tempfile.TemporaryDirectory(prefix="shearlet-source-verification-") as temporary:
            adapter=prepare_stage(args.reference.resolve(),Path(temporary)/"source",sources)
        source_identity={"sha256":sources["sha256"],"adapter":adapter}
        configuration={"datasets":datasets,"synthetic":synthetic,"protocols":protocols,"sigmas":args.sigma,
            "seeds":args.seeds,"backends":backends,"dtypes":dtypes,"threads":args.threads,"warm_repeats":3,
            "calibration_seed":1729,"oracle_data_class":"double","source_identity":source_identity,
            "numerical_harness_sha256":sha256(ROOT/"tools/reference/export_reference.m"),
            "comparison_sha256":sha256(ROOT/"tools/validation/compare.py"),"image_grants":grants,
            "thread_environment":{key:os.environ.get(key) for key in ("OMP_NUM_THREADS","RAYON_NUM_THREADS","OPENBLAS_NUM_THREADS")}}
        state=open_state(output,resume=args.resume,configuration=configuration,native_identity=executable_identity,requested=requested)
        # All recorded references are revalidated before skipping any native case.
        for slug,entry in state["references"].items():
            if slug not in reference_specs or entry["expected"]!=reference_specs[slug]["expected"] or entry["input_sha256"]!=reference_specs[slug]["input_sha256"]:
                raise ValueError(f"Reference checkpoint is not bound to the requested experiment: {slug}")
            print(f"[resume] Verifying reference {slug}",flush=True)
            require_hash(Path(entry["path"])/"manifest.json",entry["manifest_sha256"])
            validate_reference(Path(entry["path"]),entry["expected"],{**source_identity,"input_sha256":entry["input_sha256"]})
        for case,entry in state["completed"].items():
            record=json.loads(Path(entry["record"]).read_text())
            actual_case=f"{record['dataset']}/{record['protocol']}/sigma_{record['sigma']:g}_seed_{record['seed']}/{record['backend'].replace(':','_')}_{record['dtype']}"
            reference_entry=state["references"].get(entry["reference"])
            if (actual_case!=case or record.get("passed") is not True or record.get("numerical_passed") is not True
                    or record.get("native_identity")!=executable_identity or reference_entry is None
                    or record["reference_manifest_sha256"]!=reference_entry["manifest_sha256"]):
                raise ValueError(f"Invalid completed native case identity/status/reference: {case}")
            records.append(record)
        if args.resume:
            require_hash(output/"environment.json",state["environment_sha256"])
            environment=json.loads((output/"environment.json").read_text())
        else:
            environment=environment_metadata(cli,args.native_timeout)
            environment["requested_threads"]=args.threads
            environment["release_artifact"]=artifact_identity
            environment["native_identity"]=executable_identity
            write_json(output/"environment.json",environment)
            state["environment_sha256"]=sha256(output/"environment.json")
        output.mkdir(parents=True,exist_ok=True)
        (output/"private").mkdir(mode=0o700,exist_ok=True)
        (output/"public").mkdir(exist_ok=True)
        admitted=True
        state["execution_controls"]={"max_cases":args.max_cases,"reference_timeout_seconds":args.reference_timeout,
            "native_timeout_seconds":args.native_timeout,"continue_on_error":args.continue_on_error}
        if state["active"] is not None:
            state["failures"].append({"case":state["active"]["case"],"stage":state["active"]["stage"],
                "error":"Previous controller stopped before committing this attempt; preserved without overwrite", "attempt":state["active"]})
            state["active"]=None
        persist("partial")
        print(f"[run] {len(requested)} requested; {len(records)} validated completed; new-case limit {args.max_cases}",flush=True)
        if any(backend.startswith("cuda:") for backend in backends):
            from shearlet3d._cuda import prepare
            prepare()
            directories=os.environ.get("SHEARLET3D_CUDA_LIBRARY_PATH","")
            key="PATH" if os.name=="nt" else "LD_LIBRARY_PATH"
            os.environ[key]=directories+os.pathsep+os.environ.get(key,"")
        attempted=0
        stop=False
        for dataset,protocol,sigma,seed in experiments:
            slug=f"{dataset['name']}/{protocol}/sigma_{sigma:g}_seed_{seed}"
            pending=[(backend,dtype) for backend in backends for dtype in dtypes
                     if f"{slug}/{backend.replace(':','_')}_{dtype}" not in state["completed"]]
            if not pending:
                print(f"[skip] {slug}: all requested native cases verified",flush=True)
                continue
            if args.max_cases is not None and attempted>=args.max_cases: break
            case_root=output/"private"/slug
            expected=reference_specs[slug]["expected"]
            reference_sources={**source_identity,"input_sha256":dataset["sha256"]}
            stage="true-octave-reference"
            try:
                state["active"]={"case":slug,"stage":stage,"path":str(case_root)}
                checkpoint(output,state)
                if slug in state["references"]:
                    reference=Path(state["references"][slug]["path"])
                    oracle=json.loads((reference/"manifest.json").read_text())
                    print(f"[reference] Reusing verified checkpoint {slug}",flush=True)
                else:
                    reference=None
                    if args.reuse_reference_from is not None:
                        root=args.reuse_reference_from
                        candidate=root/"private"/slug/"reference"
                        if (root/"state.json").is_file():
                            producer_state=json.loads((root/"state.json").read_text())
                            if not isinstance(producer_state,dict) or not isinstance(producer_state.get("references"),dict):
                                raise ValueError(f"Malformed reference-source checkpoint: {root/'state.json'}")
                            producer_entry=producer_state.get("references",{}).get(slug)
                            if producer_entry:
                                if not isinstance(producer_entry,dict) or not isinstance(producer_entry.get("path"),str):
                                    raise ValueError(f"Malformed reference-source entry: {slug}")
                                candidate=Path(producer_entry["path"])
                                require_hash(candidate/"manifest.json",producer_entry["manifest_sha256"])
                        if (candidate/"manifest.json").is_file(): reference=candidate
                        elif candidate.exists():
                            print(f"[reference] Interrupted/incomplete source is NOT reusable: {candidate}",flush=True)
                    # A completed export can survive interruption before checkpoint commit.
                    if reference is None:
                        candidates=sorted((case_root/"references").glob("reference.*/manifest.json"))
                        if candidates: reference=candidates[-1].parent
                    if reference is None:
                        reference=fresh_attempt(case_root/"references","reference")
                        state["active"]["path"]=str(reference)
                        checkpoint(output,state)
                        print(f"[reference] Exporting {slug}",flush=True)
                        export_reference(reference=args.reference,output=reference,shape=tuple(dataset["shape"]),seed=seed,
                            calibration_seed=1729,sigma=sigma,protocol=protocol,operation="case",octave=args.octave,
                            input_mat=args.datasets_root/dataset["file"] if "file" in dataset else None,
                            input_key=dataset["key"],warm_repeats=3,threads=args.threads,timeout=args.reference_timeout)
                    print(f"[reference] Verifying complete producer bytes {reference}",flush=True)
                    oracle=validate_reference(reference,expected,reference_sources)
                    state["references"][slug]={"path":str(reference),"manifest_sha256":sha256(reference/"manifest.json"),
                        "expected":expected,"input_sha256":dataset["sha256"]}
                    checkpoint(output,state)
                with np.load(reference/"shared.npz",allow_pickle=False) as shared:
                    clean=shared["clean"]; observation=shared["observation"]
                reference_volume=np.load(reference/"denoised.npy",allow_pickle=False)
                reference_metrics=image_metrics(clean,reference_volume)
                observation_metrics=image_metrics(clean,observation)
                state["active"]=None
                state["failed_cases"].pop(slug,None)
            except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as exc:
                failure(exc,slug,stage)
                if not args.continue_on_error:
                    stop=True
                    break
                continue
            for backend,dtype in pending:
                if args.max_cases is not None and attempted>=args.max_cases: break
                attempted+=1
                label=f"{backend.replace(':','_')}_{dtype}"
                case=f"{slug}/{label}"
                attempt=fresh_attempt(case_root/"attempts",label)
                native=attempt/"native"
                stage="native"
                state["active"]={"case":case,"stage":stage,"path":str(attempt)}
                checkpoint(output,state)
                print(f"[case] {case}; attempt {attempt.name}; {len(state['completed'])}/{len(requested)} completed",flush=True)
                try:
                    if native_identity(cli,artifact_identity,args.installed_wheel)!=executable_identity:
                        raise ValueError("Native executable/installed package changed during experiment")
                    process=run_native(cli,reference/"shared.npz",native,protocol=protocol,dtype=dtype,backend=backend,
                        sigma=sigma,threads=args.threads,timeout=args.native_timeout)
                    stage="comparison"
                    state["active"]["stage"]=stage
                    checkpoint(output,state)
                    print(f"[comparison] {case}",flush=True)
                    native_volume=np.load(native/"denoised.npy",allow_pickle=False)
                    native_metrics=image_metrics(clean,native_volume)
                    quality=quality_gate(reference_metrics,native_metrics)
                    intermediates=compare_case(reference,native,dtype)
                    if not quality["passed"] or not intermediates["passed"]:
                        write_json(attempt/"comparison_failure.json",strict_value({"quality_gate":quality,"intermediates":intermediates}))
                        raise RuntimeError(f"Matched numerical comparison failed; details {attempt/'comparison_failure.json'}")
                    stage="noise-free-native"
                    state["active"]["stage"]=stage
                    checkpoint(output,state)
                    noisefree_key=f"{dataset['name']}/{protocol}/{label}"
                    clean_hash=next(entry["sha256_c_order_bytes"] for entry in oracle["archives"]["shared.npz"]["arrays"] if entry["key"]=="clean")
                    if noisefree_key in state["noise_free"]:
                        entry=state["noise_free"][noisefree_key]
                        if entry["clean_sha256"]!=clean_hash: raise ValueError("Noise-free clean tensor identity mismatch")
                        noisefree=json.loads(Path(entry["record"]).read_text())
                        print(f"[noise-free] Reusing verified {noisefree_key}",flush=True)
                    else:
                        noise_attempt=fresh_attempt(output/"private"/dataset["name"]/"noise_free",f"{protocol}_{label}")
                        state["active"]["noise_free_path"]=str(noise_attempt)
                        checkpoint(output,state)
                        if native_identity(cli,artifact_identity,args.installed_wheel)!=executable_identity:
                            raise ValueError("Native executable/installed package changed during experiment")
                        noisefree=noise_free_gate(cli,reference/"shared.npz",noise_attempt/"native",dtype=dtype,
                            backend=backend,protocol=protocol,threads=args.threads,timeout=args.native_timeout)
                        write_json(noise_attempt/"gate.json",strict_value(noisefree))
                        if not noisefree["passed"]: raise RuntimeError(f"Noise-free comparison failed; details {noise_attempt/'gate.json'}")
                        state["noise_free"][noisefree_key]={"record":str(noise_attempt/"gate.json"),"clean_sha256":clean_hash,
                            "files":evidence_files(noise_attempt)}
                        checkpoint(output,state)
                    if noisefree.get("passed") is not True: raise ValueError("Incomplete noise-free checkpoint")
                    metrics={"observation":observation_metrics,"reference":reference_metrics,"native":native_metrics}
                    performance=performance_evidence(process,oracle,backend)
                    case_json=output/"cases"/slug/f"{attempt.name}.json"
                    record={"dataset":dataset["name"],"data_sha256":dataset["sha256"],"data_rights":dataset["rights"],
                        "protocol":protocol,"calibration_origin":oracle["shearlet"]["calibration_origin"],"sigma":sigma,"seed":seed,
                        "calibration_seed":1729,"backend":backend,"dtype":dtype,"original_shape":dataset["shape"],
                        "padded_shape":dataset["shape"],"layout":["row","column","frame"],"parameters":{
                          "directions":[[8,8],[6,6],[4,4]],"supports":[24,24,24],"multipliers":[3.3,3,3],"mode":1.5},
                        "metrics":metrics,"quality_gate":quality,"intermediates":intermediates,"noise_free_gate":noisefree,
                        "reference_timing":oracle["shearlet"]["timing"],"process":process,"performance_evidence":performance,
                        "release_artifact":artifact_identity,"native_identity":executable_identity,
                        "case_record_path":case_json.relative_to(output).as_posix(),"reference_path":str(reference),
                        "reference_runtime":{key:oracle.get(key) for key in ("interpreter","fftw_version","fftw_threads","fftw_planner")},
                        "reference_resources":{key:oracle["provenance"].get(key) for key in ("process_peak_rss_bytes","reference_process_wall_seconds","reference_total_including_staging_and_io_seconds")},
                        "reference_manifest_sha256":sha256(reference/"manifest.json"),"shared_tensors_sha256":sha256(reference/"shared.npz"),
                        "reference_output_sha256":sha256(reference/"denoised.npy"),"native_output_sha256":sha256(native/"denoised.npy"),
                        "actual_tensor_hashes":{entry["key"]:entry["sha256_c_order_bytes"] for entry in oracle["archives"]["shared.npz"]["arrays"] if entry["key"]!="metadata_json"},
                        "numerical_passed":True,"passed":True}
                    stage="case-evidence"
                    state["active"]["stage"]=stage
                    checkpoint(output,state)
                    if sigma==30 and seed==0:
                        gallery=native/"gallery"
                        synthetic_case=dataset["name"]=="synthetic-motion"
                        allowed=synthetic_case or dataset["sha256"] in grants
                        if allowed: gallery=output/"public"/slug/attempt.name
                        files=render_case(gallery,clean=clean,observation=observation,reference=reference_volume,native=native_volume,
                            metrics=metrics,label=f"{dataset['name']}; {protocol}; sigma={sigma:g}; seed={seed}; {backend}/{dtype}",synthetic=synthetic_case)
                        record["gallery"]={"visibility":"public" if allowed else "private","images":files,"permission":grants.get(dataset["sha256"])}
                    # Unique attempt names make even a crash before checkpoint commit immutable.
                    if case_json.exists(): raise ValueError(f"Refusing to overwrite case evidence: {case_json}")
                    write_json(case_json,strict_value(record))
                    write_case_metrics(case_json,record)
                    state["completed"][case]={"record":str(case_json),"reference":slug,
                        "files":evidence_files(attempt,case_json,case_json.with_suffix(".npz"),case_json.with_suffix(".csv"))}
                    records.append(record)
                    state["failed_cases"].pop(case,None)
                    state["active"]=None
                    persist("partial")
                    print(f"[passed] {case}; {len(records)}/{len(requested)} completed",flush=True)
                except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as exc:
                    failure(exc,case,stage)
                    if not args.continue_on_error:
                        stop=True
                        break
            if stop: break
        status="failed" if state["failed_cases"] else ("completed" if len(state["completed"])==len(requested) else "paused")
        state["active"]=None
        persist(status)
        print(f"[{status}] {state['completed_count']}/{state['requested_count']} completed; {state['pending_count']} pending",flush=True)
        return 1 if status=="failed" else 0
    except KeyboardInterrupt as exc:
        if admitted:
            state["failures"].append({"case":state["active"].get("case") if state["active"] else None,
                "stage":state["active"].get("stage") if state["active"] else "controller","error":f"Interrupted: {exc}","attempt":state["active"]})
            persist("interrupted")
        print("[interrupted] Process group terminated; logs/checkpoints retained",file=sys.stderr,flush=True)
        return 130
    except (OSError,ValueError,RuntimeError,KeyError,subprocess.SubprocessError) as exc:
        if admitted:
            failure(exc,state["active"]["case"] if state["active"] else "controller",
                    state["active"]["stage"] if state["active"] else "controller")
        print(f"benchmark: {exc}",file=sys.stderr,flush=True)
        return 2
    finally:
        if previous_sigterm is not None: signal.signal(signal.SIGTERM,previous_sigterm)


if __name__=="__main__":
    raise SystemExit(main())
