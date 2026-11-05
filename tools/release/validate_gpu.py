#!/usr/bin/env python3
"""Validate exact final artifacts in isolated environments on a trusted GPU runner.

No project builds, source imports, dependency bypasses, or synthetic GPU proofs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv

from gate import inventory, members, write_json

ROOT = Path(__file__).resolve().parents[2]


def interpreter(directory):
    venv.EnvBuilder(with_pip=True).create(directory)
    return directory / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.unlink(missing_ok=True)
    wheels = list(args.artifacts.rglob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("exactly one platform/interpreter wheel is required per GPU proof")
    candidates = wheels + list(args.artifacts.rglob("*.tar.gz")) + list(args.artifacts.rglob("*.zip"))
    artifacts = []
    for artifact in candidates:
        actual = inventory(artifact, args.commit)
        manifests = list(args.artifacts.rglob(artifact.name + ".inventory.json"))
        if len(manifests) != 1 or json.loads(manifests[0].read_text()) != actual:
            raise ValueError(f"pre-GPU artifact inventory changed or missing: {artifact.name}")
        if actual["cuda"]:
            artifacts.append(artifact)
        elif artifact.suffix == ".whl":
            raise ValueError("GPU proof requires a CUDA-enabled exact wheel")
    archives = [p for p in artifacts if p.suffix != ".whl"]
    if len(archives) != 1:
        raise ValueError("exactly one CUDA native archive is required; CPU archives are not GPU proof inputs")
    hardware = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,uuid", "--format=csv,noheader"], text=True).strip()
    if not hardware:
        raise ValueError("no real NVIDIA device reported")
    # Ignore ambient pip indexes and loader overrides. Official runtime wheels
    # must resolve from PyPI, not a local CUDA installation or private lookalike.
    env = dict(os.environ)
    for name in list(env):
        if name.startswith("PIP_") or name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "LD_LIBRARY_PATH", "LD_PRELOAD",
                                               "SHEARLET3D_CUDA_LIBRARY_PATH", "CUDA_PATH", "CUDA_HOME"):
            env.pop(name)
    env["PIP_CONFIG_FILE"] = os.devnull
    records = []
    with tempfile.TemporaryDirectory(prefix="shearlet3d-gpu-proof-") as temporary:
        temporary = Path(temporary)
        python = interpreter(temporary/"cuda-environment")
        bare_python = interpreter(temporary/"missing-runtime-environment")
        wheel = wheels[0].resolve()
        wheel_digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        wheel_members = members(wheel)
        closure_paths = [name for name in wheel_members if name.endswith("/dependency-closure.json")]
        if len(closure_paths) != 1:
            raise ValueError("exact wheel dependency closure is required")
        closure = json.loads(wheel_members[closure_paths[0]])
        packages = [p for p in closure["packages"] if p["ecosystem"] == "pypi"]
        if not packages:
            raise ValueError("wheel lacks exact hashed Python runtime closure")
        for extra, executable, label in ((True, python, "cuda12"), (False, bare_python, "base")):
            requirements = temporary/f"{label}-requirements.txt"
            # pip resolves the exact wheel's actual Requires-Dist/extra metadata.
            # No --no-deps, source packages, or preinstalled dependency shortcuts.
            selected = packages if extra else [p for p in packages if not p["name"].lower().startswith("nvidia-")]
            requirement = f"shearlet3d{'[cuda12]' if extra else ''} @ {wheel.as_uri()} --hash=sha256:{wheel_digest}\n"
            requirement += "".join(f"{p['name']}=={p['version']} --hash=sha256:{p['checksum']}\n" for p in selected)
            requirements.write_text(requirement)
            install_report = temporary/f"{label}-install.json"
            subprocess.run([str(executable), "-I", "-m", "pip", "install", "--only-binary=:all:", "--require-hashes",
                            "--index-url", "https://pypi.org/simple", "--report", str(install_report), "-r", str(requirements)],
                           check=True, cwd=temporary, env=env)
            installation = json.loads(install_report.read_text())
            installed = installation.get("install", [])
            expected = {p["name"].lower().replace("_", "-"): p for p in selected}
            seen = set()
            for item in installed:
                name = item["metadata"]["name"].lower().replace("_", "-")
                download = item["download_info"]
                digest = download.get("archive_info", {}).get("hashes", {}).get("sha256")
                if name == "shearlet3d":
                    if digest != wheel_digest or download["url"] != wheel.as_uri():
                        raise ValueError("pip did not install the exact final wheel")
                else:
                    package = expected.get(name)
                    if package is None or digest != package["checksum"] or item["metadata"]["version"] != package["version"]:
                        raise ValueError(f"resolved runtime bytes differ from shipped closure: {name}")
                    if not download["url"].startswith("https://files.pythonhosted.org/") or not download["url"].split("?", 1)[0].endswith(".whl"):
                        raise ValueError(f"runtime dependency is not an official PyPI binary wheel: {name}")
                seen.add(name)
            if seen != set(expected) | {"shearlet3d"}:
                raise ValueError("clean environment resolution did not install the complete exact closure")
            if extra:
                resolution = installation
        native_root = temporary/"native"
        for name, data in members(archives[0]).items():
            destination = (native_root/name).resolve()
            if not destination.is_relative_to(native_root.resolve()):
                raise ValueError("native archive path escapes extraction directory")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        binaries = list((native_root/"bin").glob("shearlet3d*"))
        if len(binaries) != 1:
            raise ValueError("native archive missing exact executable")
        native = binaries[0]
        native.chmod(0o755)
        report = temporary/"smoke.json"
        command = [str(python), "-I", str(ROOT/"tools/release/smoke.py"), "--backend", "cuda:0", "--report", str(report),
                   "--native", str(native), "--unavailable-runtime-python", str(bare_python)]
        subprocess.run(command, cwd=temporary, check=True, env=env)
        exercised = json.loads(report.read_text())
        for artifact in artifacts:
            # Re-hash after exercise; never bind proof to a substituted artifact.
            actual = inventory(artifact, args.commit)
            manifest = next(args.artifacts.rglob(artifact.name + ".inventory.json"))
            if actual != json.loads(manifest.read_text()):
                raise ValueError(f"artifact changed during GPU execution: {artifact.name}")
            records.append({"name": artifact.name, "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                            "backend": exercised["backend"], "checks": exercised["checks"], "commands": exercised["commands"],
                            "scenarios": exercised["scenarios"], "numerical": exercised["numerical"],
                            "nvidia_library_directories": exercised["nvidia_library_directories"],
                            "nvidia_distributions": exercised["nvidia_distributions"],
                            "loaded_nvidia_libraries": exercised["loaded_nvidia_libraries"],
                            "cuda12_resolution": resolution})
    write_json(args.output, {"schema_version": 2, "commit": args.commit, "backend": "cuda:0",
                            "runner": "trusted-self-hosted-real-device", "device": hardware,
                            "driver": hardware.splitlines()[0].split(",")[1].strip(), "artifacts": records})


if __name__ == "__main__":
    main()
