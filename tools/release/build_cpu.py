#!/usr/bin/env python3
"""Finalize exact platform bytes, then smoke the installed wheel and CPU archive.

CUDA-capable x64 wheels still have an NVIDIA-free CPU consumer gate. --native
publishes the CPU archive and, with --cuda, a separate CUDA archive. Other Python
jobs package a private CPU support archive for their smoke without duplicating
published native filenames. No finalized byte is overwritten or rebuilt in place.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def run(command: list[str], **kwargs) -> None:
    subprocess.run(command, cwd=ROOT, check=True, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    if args.cuda and args.target not in {"x86_64-unknown-linux-gnu", "x86_64-pc-windows-msvc"}:
        raise ValueError("only Linux/Windows x64 CUDA builds are advertised")
    output = args.output.resolve()
    if output.exists():
        raise ValueError("build output must be a new directory; proven bytes must not be overwritten")
    output.mkdir(parents=True)
    raw, wheels, legal = output / "raw", output / "runtime-wheels", output / "wheel-legal"
    features = "extension-module" + (",cuda" if args.cuda else "")
    command = [args.python, "-m", "maturin", "build", "--locked", "--release", "--interpreter", args.python,
               "--target", args.target, "--out", str(raw), "--features", features]
    if "linux" in args.target:
        command += ["--compatibility", "manylinux_2_28"]
    run(command)
    built = list(raw.glob("*.whl"))
    if len(built) != 1:
        raise ValueError("exactly one freshly built wheel is required")
    wheel = built[0]
    run([args.python, "-m", "pip", "download", "--only-binary=:all:", "--dest", str(wheels),
         str(wheel) + ("[cuda12]" if args.cuda else "")])
    run([args.python, "tools/licenses/closure.py", "--package", "shearlet3d-python", "--target", args.target,
         "--features", ",".join("shearlet3d-python/" + feature for feature in features.split(",")),
         "--wheels", str(wheels), "--output", str(legal)] + (["--cuda"] if args.cuda else []))
    final = output / "final" / wheel.name
    run([args.python, "tools/release/package.py", "--kind", "wheel", "--input", str(wheel),
         "--closure", str(legal), "--output", str(final)])

    from gate import members
    executable = "shearlet3d.exe" if "windows" in args.target else "shearlet3d"
    cpu_native = None
    # Separate target dirs prevent a later CUDA build replacing even the source
    # executable used to construct the CPU archive. Final archives are exclusive.
    for cuda in ([False, True] if args.native and args.cuda else [False]):
        variant = "cuda" if cuda else "cpu"
        target_dir = output / ("native-build-" + variant)
        run(["cargo", "build", "--locked", "--release", "--package", "shearlet3d-cli", "--target", args.target,
             "--target-dir", str(target_dir)] + (["--features", "cuda"] if cuda else []))
        native_legal = output / ("native-legal-" + variant)
        run([args.python, "tools/licenses/closure.py", "--package", "shearlet3d-cli", "--target", args.target,
             "--output", str(native_legal)] + (["--features", "shearlet3d-cli/cuda", "--cuda"] if cuda else []))
        archive = (output / ("final" if args.native else "support-native") /
                   ("shearlet3d-" + args.target + "-" + variant +
                    (".zip" if "windows" in args.target else ".tar.gz")))
        run([args.python, "tools/release/package.py", "--kind", "native", "--input",
             str(target_dir / args.target / "release" / executable), "--closure", str(native_legal), "--output", str(archive)])
        run([args.python, "tools/release/gate.py", "inventory", "--artifact", str(archive),
             "--output", str(output / ("reports" if args.native else "support-native-inventory") / (archive.name + ".inventory.json"))])
        unpacked = output / ("native-installed-" + variant)
        for name, data in members(archive).items():
            target = unpacked / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        native = unpacked / "bin" / executable
        native.chmod(0o755)
        if not cuda:
            cpu_native = native
    run([args.python, "tools/release/gate.py", "inventory", "--artifact", str(final),
         "--output", str(output / "reports" / (final.name + ".inventory.json"))])
    environment = output / "installed-venv"
    run([args.python, "-m", "venv", str(environment)])
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    run([str(python), "-m", "pip", "install", "--only-binary=:all:", "--no-index", "--find-links", str(wheels), str(final)])
    report_path = output / "reports/cpu-smoke.json"
    run([str(python), "-I", str(ROOT / "tools/release/smoke.py"), "--report", str(report_path), "--native", str(cpu_native)])
    report = json.loads(report_path.read_text())
    report["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    # The CUDA native must also execute CPU smoke; do not attach its checksum to
    # assertions performed only by a different native executable.
    if args.native and args.cuda:
        cuda_report_path = output / "reports/cuda-native-cpu-smoke.json"
        run([str(python), "-I", str(ROOT / "tools/release/smoke.py"), "--report", str(cuda_report_path),
             "--native", str(output / "native-installed-cuda/bin" / executable)])
        cuda_report = json.loads(cuda_report_path.read_text())
        cuda_archive = next((output / "final").glob("*-cuda.*"))
        cuda_report["commit"] = report["commit"]
        cuda_report["artifacts"] = {cuda_archive.name: hashlib.sha256(cuda_archive.read_bytes()).hexdigest()}
        cuda_report_path.write_text(json.dumps(cuda_report, indent=2) + "\n")
    report["artifacts"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (output / "final").iterdir() if "-cuda." not in p.name}
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    (output / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted((output / "final").iterdir())))


if __name__ == "__main__":
    main()
