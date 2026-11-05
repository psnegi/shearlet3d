#!/usr/bin/env python3
"""Inventory exact archives and enforce rights/notice/evidence release gates.

inventory --artifact FILE --output FILE [--commit SHA] creates a byte-bound record.
check --artifact FILE --inventory FILE rechecks every member and required notice.
rights checks revision-scoped permission/review documents without publishing.
proof checks trusted real-device reports against every exact CUDA artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tarfile
try:
    import tomllib
except ImportError:  # Python 3.10 release tooling only.
    import tomli as tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = {"LICENSE-MIT", "LICENSE-APACHE", "THIRD_PARTY_NOTICES.md", "provenance.toml", "format-normalizations.toml",
            "CONVNFFT-1.7.0-LICENSE.txt", "PyWavelets-LICENSE.txt", "DEPENDENCY_NOTICES.txt",
            "DEPENDENCIES.spdx.json", "dependency-closure.json"}
BLOCKED_PARTS = {".reference", ".venv", ".git", "Data", "DenoiseDemo", "3DBP", "3DShearTrans",
                 "CONVNFFT_Folder", "Util", "results", "reference-fixtures", "__pycache__"}
BLOCKED_SUFFIXES = {".mat", ".m", ".mexa64", ".mexw64", ".oct", ".o", ".pyc", ".pdf",
                    ".avi", ".mp4", ".tif", ".tiff", ".png", ".gif", ".npz", ".npy"}
CPU_CHECKS = {"f32", "f64", "numerical", "api", "cli", "demo", "odd-demo", "full-demo",
              "retained-coefficients", "coefficient-arithmetic", "unknown-sigma", "convolution-real",
              "convolution-complex", "convolution-separable", "convolution-tiled", "unavailable-device"}
GPU_CHECKS = CPU_CHECKS | {"normalized-bands", "gains", "thresholds", "matched-psnr",
                           "nvidia-wheel-discovery", "unavailable-runtime"}


def check_scenarios(report: dict, backend: str) -> None:
    cuda = backend.startswith("cuda:")
    required = GPU_CHECKS if cuda else CPU_CHECKS
    checks, rows = report.get("checks", {}), report.get("scenarios", [])
    if (report.get("schema_version", 2) != 2 or report.get("backend") != backend or
            not required.issubset(checks) or any(value != "passed" for value in checks.values()) or
            not required.issubset({row.get("name") for row in rows}) or
            any(row.get("status") != "passed" or row.get("backend") != backend for row in rows)):
        raise ValueError("missing/failed actual backend scenarios")
    typed = required - {"f32", "f64", "cli", "nvidia-wheel-discovery", "unavailable-runtime"}
    for dtype in ("float32", "float64"):
        available = {row.get("name") for row in rows if row.get("dtype") == dtype}
        if not typed.issubset(available):
            raise ValueError(f"missing real scenario precision coverage: {dtype}")
        for entry in ("wheel", "native"):
            for name, shape in (("odd-demo", [23, 37, 5]), ("full-demo", [96, 96, 48])):
                if not any(row.get("name") == name and row.get("dtype") == dtype and
                           row.get("entry") == entry and row.get("shape") == shape for row in rows):
                    raise ValueError(f"missing real {entry}/{dtype}/{name} consumer assertion")
        for complex_input in (False, True):
            if not any(row.get("name") == "convolution-tiled" and row.get("dtype") == dtype and
                       row.get("complex") is complex_input and
                       0 < row.get("memory_limit_bytes", 0) < row.get("untiled_array_lower_bound_bytes", 0)
                       for row in rows):
                raise ValueError(f"missing constrained-memory real/complex assertion: {dtype}")
        if not any(row.get("name") == "convolution-separable" and row.get("dtype") == dtype and
                   row.get("memory_limit_bytes", 0) > 0 for row in rows):
            raise ValueError(f"missing constrained-memory separable assertion: {dtype}")
    if {row.get("entry") for row in rows if row.get("name") == "cli"} != {"wheel", "native"}:
        raise ValueError("both installed wheel and standalone CLI assertions are required")
    if cuda:
        missing = [row for row in rows if row.get("name") == "unavailable-runtime"]
        if not any({item.get("entry") for item in row.get("cli_errors", [])} == {"wheel", "native"}
                   and row.get("error") for row in missing):
            raise ValueError("missing real dependency-free API/wheel/native runtime failure evidence")


def native_member(name: str, data: bytes = b"") -> bool:
    magic = (b"\x7fELF", b"MZ", b"!<arch>\n", b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe",
             b"\xfe\xed\xfa\xcf", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca")
    return data.startswith(magic) or re.search(r"(?:\.so(?:\.[^/]+)?|\.dylib|\.dll|\.pyd|\.a|\.lib)$", name, re.I) is not None


def project_extension(name: str) -> bool:
    path = PurePosixPath(name)
    return (path.parent == PurePosixPath("shearlet3d") and re.fullmatch(
        r"_native(?:\.(?:cpython-[0-9]+[-\w]*|cp[0-9]+[-\w]*|abi3))?\.(?:so|pyd)", path.name) is not None)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def revision() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def members(path: Path) -> dict[str, bytes]:
    files = {}
    def add(name: str, data: bytes) -> None:
        parsed = PurePosixPath(name)
        if parsed.is_absolute() or ".." in parsed.parts or "\\" in name or ":" in name:
            raise ValueError(f"unsafe archive member: {name}")
        if name in files:
            raise ValueError(f"duplicate archive member: {name}")
        files[name] = data
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                if ((item.external_attr >> 16) & 0o170000) == 0o120000:
                    raise ValueError(f"archive symlink forbidden: {item.filename}")
                if not item.is_dir():
                    add(item.filename, archive.read(item))
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as archive:
            for item in archive:
                if item.isdir():
                    continue
                if not item.isfile():
                    raise ValueError(f"archive links/devices forbidden: {item.name}")
                add(item.name, archive.extractfile(item).read())
    else:
        raise ValueError(f"unsupported publication archive: {path}")
    return files


def inventory(path: Path, commit: str) -> dict:
    rights(commit, publication=False)
    files = members(path)
    ledger = tomllib.loads((ROOT / "licensing/provenance.toml").read_text())
    clearances = {c.get("clearance_record", {}).get("document") for c in ledger["components"] if c.get("shipped")}
    legal_paths = {"LICENSE-MIT", "LICENSE-APACHE", "THIRD_PARTY_NOTICES.md", "CITATION.cff", "citations.bib",
                   "licensing/provenance.toml", "licensing/format-normalizations.toml", "licensing/notices/CONVNFFT-1.7.0-LICENSE.txt",
                   "licensing/notices/PyWavelets-LICENSE.txt", "licensing/DEPENDENCIES.spdx.json",
                   "licensing/DEPENDENCY_NOTICES.txt", "licensing/dependency-closure.json"} | (clearances - {None})
    if path.suffix == ".whl":
        roots = {PurePosixPath(name).parts[0] for name in files}
        info = [name for name in roots if name.endswith(".dist-info")]
        if len(info) != 1 or roots - {"shearlet3d", *info, "shearlet3d.libs"}:
            raise ValueError("unexpected wheel payload root (historical/source/data leakage)")
        import base64
        import csv
        import io
        record_name = info[0] + "/RECORD"
        if record_name not in files:
            raise ValueError("final wheel missing RECORD")
        rows = list(csv.reader(io.StringIO(files[record_name].decode())))
        if len(rows) != len(files) or {row[0] for row in rows} != set(files):
            raise ValueError("final wheel RECORD is not an exact member inventory")
        for name, checksum, size in rows:
            if name == record_name:
                continue
            data = files[name]
            value = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            if checksum != "sha256=" + value or size != str(len(data)):
                raise ValueError(f"final wheel RECORD hash/size mismatch: {name}")
    elif set(files) - legal_paths - {"bin/shearlet3d", "bin/shearlet3d.exe"}:
        raise ValueError("unexpected native archive member outside exact binary/legal inventory")
    blocked_hashes = {h for c in ledger["components"] if c["redistribution"] == "permission-required"
                      for h in c.get("sha256", [])}
    for name, data in files.items():
        parsed = PurePosixPath(name)
        if set(parsed.parts) & BLOCKED_PARTS or parsed.suffix.lower() in BLOCKED_SUFFIXES:
            raise ValueError(f"private/reference/data/media payload forbidden: {name}")
        if sha(data) in blocked_hashes:
            raise ValueError(f"permission-required asset detected by bytes: {name}")
        if parsed.suffix.lower() in {".whl", ".zip", ".gz", ".tar", ".7z"}:
            raise ValueError(f"opaque nested archive forbidden: {name}")
        if parsed.name.lower().startswith(("libcufft", "libnvrtc", "libnvjitlink", "libcudart", "cufft64", "nvrtc64", "nvjitlink", "cudart64")):
            raise ValueError(f"NVIDIA SDK/runtime binary must remain external: {name}")
    names = {PurePosixPath(n).name for n in files}
    if REQUIRED - names:
        raise ValueError(f"missing shipped notices: {sorted(REQUIRED - names)}")
    closure_names = [n for n in files if PurePosixPath(n).name == "dependency-closure.json"]
    if len(closure_names) != 1:
        raise ValueError("exactly one dependency closure is required")
    closure = json.loads(files[closure_names[0]])
    if closure.get("policy_status") != "approved":
        raise ValueError("embedded dependency policy report is blocked/incomplete")
    spdx = [data for name, data in files.items() if PurePosixPath(name).name == "DEPENDENCIES.spdx.json"]
    if len(spdx) != 1 or sha(spdx[0]) != closure.get("spdx_sha256"):
        raise ValueError("SPDX inventory does not match approved dependency closure")
    if closure["cargo_lock_sha256"] != sha((ROOT / "Cargo.lock").read_bytes()):
        raise ValueError("closure does not match actual Cargo.lock")
    notices = [data for name, data in files.items() if PurePosixPath(name).name == "DEPENDENCY_NOTICES.txt"]
    if len(notices) != 1 or sha(notices[0]) != closure["notices_sha256"]:
        raise ValueError("dependency notices do not match closure")
    if not closure.get("packages"):
        raise ValueError("empty dependency closure forbidden")
    if path.suffix == ".whl":
        # A repair tool's .libs directory is not a license exemption. Every
        # non-project native member must match actual reviewed bytes and notices.
        bundled = {entry["path"]: (entry["sha256"], component["notice"])
                   for package in closure["packages"] if package.get("ecosystem") == "project-wheel"
                   for component in package.get("bundled_components", []) for entry in component["files"]}
        extensions = {name for name in files if project_extension(name)}
        if len(extensions) != 1:
            raise ValueError("exactly one canonical project extension is required")
        for name, data in files.items():
            if (native_member(name, data) and name not in extensions) or name.startswith("shearlet3d.libs/"):
                entry = bundled.get(name)
                if not entry or entry[0] != sha(data):
                    raise ValueError(f"unreviewed bundled project-wheel library: {name}")
                if entry[1] not in files or files[entry[1]] not in notices[0]:
                    raise ValueError(f"bundled library notice absent from artifact/full closure: {name}")
    # Check actual notices, not only their names; altered permission records fail.
    for relative in ["LICENSE-MIT", "LICENSE-APACHE", "THIRD_PARTY_NOTICES.md",
                     "licensing/provenance.toml", "licensing/format-normalizations.toml", "licensing/notices/CONVNFFT-1.7.0-LICENSE.txt",
                     "licensing/notices/PyWavelets-LICENSE.txt"] + sorted(clearances - {None}):
        canonical = f"{info[0]}/licenses/shearlet3d/{relative}" if path.suffix == ".whl" else relative
        if files.get(canonical) != (ROOT / relative).read_bytes():
            raise ValueError(f"shipped notice differs from reviewed source: {relative}")
    return {"schema_version": 1, "commit": commit, "artifact": path.name,
            "sha256": sha(path.read_bytes()), "bytes": path.stat().st_size,
            "target": closure["target"], "cuda": closure["cuda"],
            "files": [{"path": name, "bytes": len(data), "sha256": sha(data)}
                      for name, data in sorted(files.items())]}


def rights(commit: str | None, *, publication: bool = True) -> None:
    import datetime
    import fnmatch
    ledger = tomllib.loads((ROOT / "licensing/provenance.toml").read_text())
    failures = []
    if publication and ledger.get("publication_status") != "cleared":
        failures.append("repository publication_status is not cleared")
    for component in ledger["components"]:
        if not component.get("shipped") or not (component.get("release_gate") or
                                                  component.get("redistribution") == "permission-required"):
            continue
        identity = component["id"]
        clearance = component.get("clearance_record", {})
        if component.get("clearance") not in {"written-permission", "documented-rights-review"}:
            failures.append(f"{identity}: unresolved source-derived rights")
            continue
        required = {"document", "sha256", "reviewer", "date", "source_revision", "component_revision",
                    "paths", "source_files", "permissions"}
        if required - clearance.keys():
            failures.append(f"{identity}: incomplete clearance record")
            continue
        document = (ROOT / clearance["document"]).resolve()
        if not document.is_relative_to(ROOT / "licensing") or not document.is_file():
            failures.append(f"{identity}: missing local clearance document")
            continue
        if not document.stat().st_size or sha(document.read_bytes()) != clearance["sha256"]:
            failures.append(f"{identity}: clearance document hash mismatch/empty")
        if not str(clearance["reviewer"]).strip():
            failures.append(f"{identity}: missing reviewer")
        try:
            datetime.date.fromisoformat(clearance["date"])
        except (TypeError, ValueError):
            failures.append(f"{identity}: invalid review date")
        patterns = component.get("implementation_paths", component["paths"])
        if set(clearance["paths"]) != set(patterns) or not patterns:
            failures.append(f"{identity}: incomplete reviewed path coverage")
        if clearance["component_revision"] != component["revision"]:
            failures.append(f"{identity}: reviewed upstream identity differs from ledger")
        permissions = {"modification", "redistribution", "embedding", "commercial_use", "relicense_mit_or_apache_2_0"}
        if any(clearance["permissions"].get(key) is not True for key in permissions):
            failures.append(f"{identity}: permission/review scope insufficient")
        source_revision = clearance["source_revision"]
        release_revision = commit or "HEAD"
        if not re.fullmatch(r"[0-9a-f]{40}", source_revision):
            failures.append(f"{identity}: reviewed source revision must be an immutable Git SHA")
            continue
        try:
            subprocess.run(["git", "merge-base", "--is-ancestor", source_revision, release_revision],
                           cwd=ROOT, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            def source_files(rev: str) -> dict[str, str]:
                names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", rev], cwd=ROOT, text=True).splitlines()
                return {name: sha(subprocess.check_output(["git", "show", f"{rev}:{name}"], cwd=ROOT))
                        for name in names if any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)}
            reviewed = source_files(source_revision)
            released = source_files(release_revision)
            working = {name: sha((ROOT / name).read_bytes()) for name in released}
            if not reviewed or reviewed != clearance["source_files"] or released != reviewed or working != reviewed:
                failures.append(f"{identity}: reviewed source hashes differ from ledger/release/working bytes")
        except (OSError, subprocess.CalledProcessError):
            failures.append(f"{identity}: reviewed revision unavailable or not an ancestor of release")
    if failures:
        raise ValueError("publication/artifact rights blocked:\n" + "\n".join(failures))


def proof(args: argparse.Namespace) -> None:
    expected = {}
    closures = {}
    cuda_requirements = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["cuda12"]
    pinned_nvidia = dict(requirement.split(";", 1)[0].strip().split("==") for requirement in cuda_requirements)
    for path in args.artifact:
        data = inventory(path, args.commit)
        if not data["cuda"]:
            raise ValueError(f"GPU proof input is not a CUDA artifact: {path}")
        expected[path.name] = data["sha256"]
        closures[path.name] = json.loads(next(data for name, data in members(path).items()
                                             if PurePosixPath(name).name == "dependency-closure.json"))
    observed = {}
    if not expected or not args.report:
        raise ValueError("nonempty exact CUDA artifact/device evidence is required")
    for report_path in args.report:
        report = read_json(report_path)
        if report.get("schema_version") != 2 or not str(report.get("backend", "")).startswith("cuda:"):
            raise ValueError("GPU report requires v2 real CUDA backend evidence")
        if report["commit"] != args.commit or report.get("runner") != "trusted-self-hosted-real-device":
            raise ValueError("GPU report is not bound to trusted release commit/runner")
        if not report.get("device") or not report.get("driver"):
            raise ValueError("GPU report lacks actual device/driver evidence")
        for artifact in report["artifacts"]:
            name = artifact["name"]
            check_scenarios(artifact, report["backend"])
            if (name in observed and name.endswith(".whl")) or artifact["sha256"] != expected.get(name):
                raise ValueError(f"GPU proof checksum mismatch/duplicate: {name}")
            loaded = artifact.get("loaded_nvidia_libraries", [])
            directories = [directory.replace("\\", "/").lower().rstrip("/") + "/"
                           for directory in artifact.get("nvidia_library_directories", [])]
            non_driver = [library.replace("\\", "/").lower() for library in loaded
                          if not library.replace("\\", "/").lower().rsplit("/", 1)[-1].startswith(("libcuda.", "nvcuda.dll"))]
            if (not directories or not non_driver or any(not any(library.startswith(directory) for directory in directories)
                    for library in non_driver) or any(not any(token in library.rsplit("/", 1)[-1] for library in non_driver)
                    for token in ("cudart", "cufft", "nvrtc", "nvjitlink"))):
                raise ValueError(f"missing actual loaded pinned library path coverage: {name}")
            if not artifact.get("loaded_nvidia_libraries") or not artifact.get("nvidia_distributions"):
                raise ValueError(f"missing loaded pinned NVIDIA library evidence: {name}")
            packages = {package["name"]: package for package in closures[name]["packages"]
                        if package.get("ecosystem") == "pypi"}
            nvidia = {package: item["version"] for package, item in packages.items() if package.startswith("nvidia-")}
            if ({item["name"]: item["version"] for item in artifact["nvidia_distributions"]} != pinned_nvidia or
                    (name.endswith(".whl") and nvidia != pinned_nvidia)):
                raise ValueError(f"loaded NVIDIA distribution versions differ from exact pinned closure: {name}")
            resolution = artifact.get("cuda12_resolution", {}).get("install", [])
            resolved = {item.get("metadata", {}).get("name", "").lower().replace("_", "-"): item for item in resolution}
            if not resolution:
                raise ValueError(f"missing pinned extra resolver evidence: {name}")
            for package, item in packages.items():
                resolved_item = resolved.get(package, {})
                download = resolved_item.get("download_info", {})
                if (resolved_item.get("metadata", {}).get("version") != item["version"] or
                        download.get("archive_info", {}).get("hashes", {}).get("sha256") != item["checksum"] or
                        not download.get("url", "").startswith("https://files.pythonhosted.org/")):
                    raise ValueError(f"resolved extra package differs from exact approved wheel: {name}: {package}")
            if not artifact.get("commands"):
                raise ValueError(f"GPU proof lacks exercised commands: {name}")
            observed[name] = artifact["sha256"]
    if observed != expected:
        raise ValueError("GPU proof does not cover every exact CUDA release artifact")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("inventory", "check"):
        command = sub.add_parser(name)
        command.add_argument("--artifact", type=Path, required=True)
        command.add_argument("--commit", default=None)
        command.add_argument("--output" if name == "inventory" else "--inventory", type=Path, required=True)
    command = sub.add_parser("rights")
    command.add_argument("--commit", default=None)
    command = sub.add_parser("proof")
    command.add_argument("--commit", required=True)
    command.add_argument("--artifact", type=Path, action="append", required=True)
    command.add_argument("--report", type=Path, action="append", required=True)
    args = parser.parse_args()
    if args.command == "proof":
        proof(args)
    elif args.command == "rights":
        rights(args.commit or revision())
    else:
        commit = args.commit or revision()
        actual = inventory(args.artifact, commit)
        if args.command == "inventory":
            write_json(args.output, actual)
        elif actual != read_json(args.inventory):
            raise ValueError("artifact/member inventory changed after approval")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(1)
