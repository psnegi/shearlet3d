#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Replay true reference inputs through installed native APIs, never Python transforms.

Build the native filter-exporter example once during integration, then pass that
executable here. This driver does not build, substitute, or emulate any backend.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from tools.reference.export import sha256, write_json
from tools.validation.compare import compare_fixture_directories, image_metrics, quality_gate


def scaled_raised_cosine(t: float) -> float:
    # Original scalar test passband, not a second transform implementation.
    if t<=0: return 0.0
    if t>=1: return 0.5
    return 0.25*(1-math.cos(math.pi*t))


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--dtype",choices=["f64","f32"],default="f64")
    parser.add_argument("--backend",default="cpu")
    parser.add_argument("--threads",type=int)
    parser.add_argument("--native-cli",default="shearlet3d")
    parser.add_argument("--filter-exporter",type=Path,required=True,
                        help="Built shearlet3d-core export_filters example; never a source file")
    args=parser.parse_args()
    try:
        import shearlet3d
        if args.output.exists() and any(args.output.iterdir()):
            raise ValueError(f"Native fixture output must be fresh: {args.output}")
        cli=shutil.which(args.native_cli)
        exporter=shutil.which(str(args.filter_exporter))
        if not cli or not exporter:
            raise RuntimeError("Both installed native CLI and built export_filters executable are required")
        args.output.mkdir(mode=0o700,parents=True,exist_ok=True)
        dtype="float64" if args.dtype=="f64" else "float32"
        native_options={"dtype":dtype,"backend":args.backend,"threads":args.threads}
        emitted=[]
        roundtrips={}
        for path in sorted(args.reference.glob("pyramid_m*.npz")):
            parts=path.stem.split("_")
            mode=int(parts[1][1:])/10
            domain="fourier" if parts[2]=="F" else "spatial"
            transition=scaled_raised_cosine if parts[3]=="scaled" else None
            with np.load(path,allow_pickle=False) as fixture:
                x=np.array(fixture["input"],dtype=dtype,order="C")
            pyramid=shearlet3d.pyramid_decompose(x,3,mode=mode,domain=domain,
                                               transition=transition,**native_options)
            arrays={"input":x,"reconstruction":shearlet3d.pyramid_reconstruct(pyramid)}
            for level in range(3): arrays[f"band_{level}"]=pyramid.detail(level)
            arrays["band_3"]=pyramid.approximation()
            delta=np.asarray(arrays["reconstruction"],dtype=np.float64)-x.astype(np.float64)
            relative=float(np.linalg.norm(delta.ravel()))/max(float(np.linalg.norm(x.ravel())),np.finfo(float).tiny)
            peak_error=float(np.max(np.abs(delta)))/max(1.0,float(np.max(np.abs(x))))
            relative_limit,peak_limit=(1e-10,1e-9) if args.dtype=="f64" else (2e-5,2e-5)
            roundtrips[path.name]={"passed":relative<=relative_limit and peak_error<=peak_limit,
                                  "relative_l2":relative,"peak_normalized_max_error":peak_error,
                                  "relative_l2_limit":relative_limit,"peak_normalized_max_error_limit":peak_limit}
            np.savez_compressed(args.output/path.name,**arrays)
            emitted.append(path.name)
        if not emitted: raise RuntimeError("No generic pyramid reference fixtures found")
        # Reject the invalid cutoff through the actual native API. A refusal
        # from this driver would not establish production validation behavior.
        try:
            shearlet3d.pyramid_decompose(x,3,mode=1.5,domain="spatial",
                transition=lambda t:0.1+0.9*min(1.0,max(0.0,(1-math.cos(math.pi*t))/2)),**native_options)
        except (ValueError,RuntimeError) as exc:
            rejected={"passed":True,"exception":type(exc).__name__,"message":str(exc)}
        else:
            rejected={"passed":False,"reason":"native API accepted a nonzero cutoff endpoint"}
        subprocess.run([exporter,str(args.output)],check=True)
        reference_manifest=json.loads((args.reference/"manifest.json").read_text())
        cfg=reference_manifest["configuration"]
        case_output=args.output/"matched_case"
        command=[cli,"validate-case","--input",str((args.reference/"shared.npz").resolve()),
                 "--output",str(case_output.resolve()),"--protocol",cfg["protocol"],"--sigma",str(cfg["sigma"]),
                 "--dtype",args.dtype,"--backend",args.backend,"--warm-repeats","3"]
        if args.threads is not None: command += ["--threads",str(args.threads)]
        subprocess.run(command,check=True)
        mapping={"native_coefficients.npz":"reference_coefficients.npz", "comparison_gains.npz":"calibration.npz",
                 "thresholds.npz":"thresholds.npz","pyramid_observation.npz":"pyramid_observation.npz"}
        for source,target in mapping.items():
            path=case_output/source
            if not path.is_file(): raise RuntimeError(f"Required native intermediate missing: {path}")
            shutil.copyfile(path,args.output/target)
        report=compare_fixture_directories(args.reference,args.output,args.dtype)
        report["nonzero_cutoff_endpoint"]=rejected
        report["generic_noisefree_roundtrips"]=roundtrips
        with np.load(args.reference/"shared.npz",allow_pickle=False) as shared:
            clean=shared["clean"]
        expected=image_metrics(clean,np.load(args.reference/"denoised.npy",allow_pickle=False))
        observed=image_metrics(clean,np.load(case_output/"denoised.npy",allow_pickle=False))
        report["final_quality"]={"reference":expected,"native":observed,"gate":quality_gate(expected,observed)}
        report["passed"]=(report["passed"] and rejected["passed"] and report["final_quality"]["gate"]["passed"]
                          and all(result["passed"] for result in roundtrips.values()))
        report["reference_manifest_sha256"]=sha256(args.reference/"manifest.json")
        report["backend"]=args.backend
        report["native_case_command"]=command
        write_json(args.output/"comparison.json",report)
        return 0 if report["passed"] else 1
    except (OSError,ValueError,RuntimeError,ImportError,subprocess.SubprocessError) as exc:
        print(f"native fixture validation: {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    raise SystemExit(main())
