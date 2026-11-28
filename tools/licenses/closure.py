#!/usr/bin/env python3
"""Fail-closed, offline license inventory for actual Cargo and wheel closures.

Generate before packaging; pass --embed-root to copy notices into a staging tree.
The artifact checker subsequently binds the packaged bytes to the inventory.
No network access or package installation is performed by this program.
"""
from __future__ import annotations

import argparse
import csv
import email.parser
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
try:
    import tomllib
except ImportError:  # Python 3.10 release tooling only; not a runtime dependency.
    import tomli as tomllib
import zipfile

ROOT = Path(__file__).resolve().parents[2]
ALLOWED = {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib",
           "BSL-1.0", "CC0-1.0", "MIT-0", "Unlicense", "Unicode-3.0", "Unicode-DFS-2016",
           "0BSD", "Python-2.0", "PSF-2.0", "BSD-3-Clause-Open-MPI"}
ALIASES = {"BSD": "BSD-3-Clause", "BSD License": "BSD-3-Clause",
           "MIT License": "MIT", "Apache Software License": "Apache-2.0"}
NVIDIA = {"nvidia-cufft-cu12", "nvidia-cuda-nvrtc-cu12", "nvidia-nvjitlink-cu12", "nvidia-cuda-runtime-cu12"}
sys.path.insert(0, str(ROOT / "tools/release"))
from gate import native_member, project_extension, rights


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def expression(value: str, *, nvidia: bool = False) -> str:
    value = ALIASES.get(value.strip(), value.strip())
    if nvidia:
        return "LicenseRef-NVIDIA-Proprietary"
    tokens = re.findall(r"[A-Za-z0-9.+-]+|[()]", value)
    if not tokens or "".join(tokens) != re.sub(r"\s+", "", value):
        raise ValueError(f"missing or malformed SPDX license: {value!r}")
    # Deliberately fail even an OR branch containing an unknown/restricted license.
    # A maintainer must explicitly document a selection, never silently waive it.
    position = 0

    def atom() -> None:
        nonlocal position
        if position >= len(tokens):
            raise ValueError(f"incomplete license expression: {value}")
        token = tokens[position]
        position += 1
        if token == "(":
            term()
            if position >= len(tokens) or tokens[position] != ")":
                raise ValueError(f"unbalanced license expression: {value}")
            position += 1
        elif token == "Apache-2.0" and tokens[position:position + 2] == ["WITH", "LLVM-exception"]:
            position += 2
        elif token in {"GPL-3.0-only", "GPL-3.0-or-later"} and tokens[position:position + 2] == ["WITH", "GCC-exception-3.1"]:
            # This precise runtime exception is not blanket approval of GPL code.
            position += 2
        elif token not in ALLOWED:
            raise ValueError(f"unknown/restricted license {token!r}: {value}")

    def term() -> None:
        nonlocal position
        atom()
        while position < len(tokens) and tokens[position] in {"AND", "OR"}:
            position += 1
            atom()

    term()
    if position != len(tokens):
        raise ValueError(f"unsupported license expression: {value}")
    return value


def notice_name(path: str) -> bool:
    name = PurePosixPath(path).name.lower()
    return (name.startswith(("license", "licence", "copying", "copyright", "notice", "authors"))
            or "/licenses/" in "/" + path.lower()
            or re.search(r"(?:^|[_-])licen[cs]e(?:[._-]|$)", name) is not None)


def cargo_expression(package: dict, texts: dict[str, str], features: list[str]) -> str:
    raw = package.get("license") or ""
    if "LLVM-exception" in raw:
        required = ("LLVM Exceptions to the Apache 2.0 License", "Sections 4(a), 4(b) and 4(d)",
                    "only in their entirety and only with respect to the Combined")
        if not any(all(term in text for term in required) for text in texts.values()):
            raise ValueError(f"missing complete Apache LLVM exception text: {package['name']}")
    if raw != "MIT/Apache-2.0":
        return expression(raw)
    records = tomllib.loads((ROOT / "licensing/format-normalizations.toml").read_text())["cargo"]
    matching = [record for record in records if (record["name"], record["version"], record["raw"]) ==
                (package["name"], package["version"], raw)]
    if len(matching) != 1:
        raise ValueError(f"unreviewed legacy Cargo license spelling: {package['name']} {package['version']}: {raw}")
    record = matching[0]
    for filename, key in [("LICENSE-MIT", "mit_sha256"), ("LICENSE-APACHE", "apache_sha256")]:
        if filename not in texts or digest(texts[filename].encode()) != record[key]:
            raise ValueError(f"historical dual-license notice differs from reviewed bytes: {package['name']}: {filename}")
    normalized = expression(record["normalized"])
    if package["name"] == "minimal-lexical" and "compact" in features:
        normalized = f"({normalized}) AND BSD-3-Clause"
    return normalized


def cargo_closure(args: argparse.Namespace) -> tuple[list[dict], list[dict]]:
    lock_path = ROOT / "Cargo.lock"
    if not lock_path.is_file():
        raise ValueError("Cargo.lock is required; generate/approve it before inventory")
    lock = tomllib.loads(lock_path.read_text())
    locked = {(p["name"], p["version"], p.get("source")): p for p in lock["package"]}
    command = ["cargo", "metadata", "--format-version", "1", "--locked", "--offline",
               "--filter-platform", args.target]
    if args.features:
        command += ["--features", args.features]
    if args.no_default_features:
        command += ["--no-default-features"]
    metadata = json.loads(subprocess.check_output(command, cwd=ROOT, text=True))
    packages = {p["id"]: p for p in metadata["packages"]}
    roots = [p["id"] for p in metadata["packages"] if p["name"] == args.package]
    if len(roots) != 1:
        raise ValueError(f"package not uniquely resolved: {args.package}")
    nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
    pending, seen, relations = list(roots), set(), []
    while pending:
        identity = pending.pop()
        if identity in seen:
            continue
        seen.add(identity)
        for dependency in nodes[identity]["deps"]:
            # Include build dependencies conservatively; exclude dev-only edges.
            if any(k["kind"] != "dev" for k in dependency["dep_kinds"]):
                pending.append(dependency["pkg"])
                relations.append({"from": identity, "to": dependency["pkg"]})
    result = []
    for identity in sorted(seen):
        package = packages[identity]
        key = (package["name"], package["version"], package.get("source"))
        if key not in locked:
            raise ValueError(f"metadata not present in Cargo.lock: {identity}")
        base = Path(package["manifest_path"]).parent
        texts = {}
        license_file = package.get("license_file")
        if license_file:
            candidate = Path(license_file)
            if not candidate.is_absolute():
                candidate = base / candidate
            texts[str(candidate.relative_to(base))] = candidate.read_text()
        for path in sorted(base.rglob("*")):
            if path.is_file() and notice_name(path.name) and not any(
                    part in {"target", ".git", ".reference", ".venv"}
                    for part in path.relative_to(base).parts):
                texts[str(path.relative_to(base))] = path.read_text(errors="strict")
        if package["source"] is None:
            texts.update({name: (ROOT / name).read_text()
                          for name in ("LICENSE-MIT", "LICENSE-APACHE")})
        if not texts or not any(len(t.strip()) > 100 for t in texts.values()):
            raise ValueError(f"missing complete license notices: {identity}")
        result.append({"id": identity, "ecosystem": "cargo", "name": package["name"],
                       "version": package["version"],
                       "license": cargo_expression(package, texts, nodes[identity]["features"]),
                       "license_declared_raw": package.get("license"),
                       "source": package.get("source") or "workspace",
                       "checksum": locked[key].get("checksum"),
                       "features": sorted(nodes[identity]["features"]),
                       "notices": texts})
    return result, relations


def verify_wheelhouse(wheels: list[Path], cuda: bool) -> None:
    # pip carries packaging; this does not download another build dependency.
    try:
        from packaging.requirements import Requirement
        from packaging.markers import default_environment
        from packaging.utils import canonicalize_name
    except ImportError:
        from pip._vendor.packaging.requirements import Requirement
        from pip._vendor.packaging.markers import default_environment
        from pip._vendor.packaging.utils import canonicalize_name
    import base64
    distributions = {}
    for path in wheels:
        with zipfile.ZipFile(path) as wheel:
            names = [n for n in wheel.namelist() if not n.endswith("/")]
            if len(names) != len(set(names)):
                raise ValueError(f"duplicate wheel members: {path.name}")
            meta_paths = [n for n in names if n.endswith(".dist-info/METADATA")]
            records = [n for n in names if n.endswith(".dist-info/RECORD")]
            if len(meta_paths) != 1 or len(records) != 1:
                raise ValueError(f"missing wheel metadata: {path.name}")
            meta = email.parser.BytesParser().parsebytes(wheel.read(meta_paths[0]))
            name = canonicalize_name(meta["Name"])
            if name in distributions:
                raise ValueError(f"duplicate resolved distribution: {name}")
            distributions[name] = meta
            rows = list(csv.reader(io.StringIO(wheel.read(records[0]).decode())))
            if len(rows) != len(names) or {r[0] for r in rows} != set(names):
                raise ValueError(f"inexact wheel RECORD: {path.name}")
            for member, checksum, size in rows:
                if member == records[0]:
                    continue
                data = wheel.read(member)
                expected = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                if checksum != expected or size != str(len(data)):
                    raise ValueError(f"wheel RECORD hash/size mismatch: {path.name}:{member}")
    environment = default_environment()
    active_extras = {name: set() for name in distributions}
    if cuda:
        for name in {"shearlet3d", "psnegi-shearlet3d"} & distributions.keys():
            active_extras[name].add("cuda12")
    changed = True
    while changed:
        changed = False
        for name, metadata in distributions.items():
            for value in metadata.get_all("Requires-Dist", []):
                requirement = Requirement(value)
                if requirement.marker and not any(requirement.marker.evaluate({**environment, "extra": extra})
                                                  for extra in {""} | active_extras[name]):
                    continue
                dependency = canonicalize_name(requirement.name)
                if requirement.url or dependency not in distributions:
                    raise ValueError(f"unresolved/unapproved wheel requirement: {name}: {value}")
                if distributions[dependency]["Version"] not in requirement.specifier:
                    raise ValueError(f"wheel version violates requirement: {name}: {value}")
                before = len(active_extras[dependency])
                active_extras[dependency].update(requirement.extras)
                changed |= before != len(active_extras[dependency])


def bundled_components(texts: dict[str, str], members: list[str], wheel: zipfile.ZipFile) -> list[dict]:
    import fnmatch
    result = []
    # Parse every declared stanza; a spelling/layout change must not silently
    # drop a component (especially a bundled copyleft runtime).
    for notice_path, text in texts.items():
        stanzas = re.split(r"(?=^Name:)", text, flags=re.M)[1:]
        for stanza in stanzas:
            fields = {key: re.findall(rf"^{key}:\s*([^\n]+)", stanza, re.M)
                      for key in ("Name", "Files", "License")}
            if any(len(values) != 1 for values in fields.values()):
                raise ValueError(f"unclassified bundled notice stanza: {notice_path}: {stanza[:160]}")
            name, patterns, license_value = (fields[key][0] for key in ("Name", "Files", "License"))
            patterns = patterns.replace(",", " ").split()
            shipped = [member for member in members if any(
                fnmatch.fnmatchcase(member, glob) or
                (".so" in member and fnmatch.fnmatchcase(member.split(".so", 1)[0] + ".so", glob))
                for glob in patterns)]
            if not shipped:
                continue  # Some wheels retain notices for components not bundled on this platform.
            try:
                approved = expression(license_value)
            except ValueError as error:
                raise ValueError(f"bundled {name}: {license_value}; actual files {shipped}; notice {notice_path}; {error}") from error
            if "GCC-exception-3.1" in approved and "GCC RUNTIME LIBRARY EXCEPTION" not in text:
                raise ValueError(f"missing complete GCC exception notice for {name}")
            result.append({"name": name, "license": approved, "notice": notice_path,
                           "files": [{"path": member, "sha256": digest(wheel.read(member))} for member in shipped]})
    return result


def wheel_closure(directory: Path | None, cuda: bool) -> list[dict]:
    if directory is None:
        return []
    wheels = sorted(directory.glob("*.whl"))
    if not wheels:
        raise ValueError(f"no actual dependency wheels in {directory}")
    result = []
    verify_wheelhouse(wheels, cuda)
    for path in wheels:
        with zipfile.ZipFile(path) as wheel:
            members = wheel.namelist()
            metadata_paths = [n for n in members if n.endswith(".dist-info/METADATA")]
            if len(metadata_paths) != 1:
                raise ValueError(f"wheel must contain exactly one METADATA: {path}")
            metadata = email.parser.BytesParser().parsebytes(wheel.read(metadata_paths[0]))
            name = metadata["Name"].lower().replace("_", "-")
            project = name in {"shearlet3d", "psnegi-shearlet3d"}
            proprietary = name in NVIDIA
            if name.startswith("nvidia-") and not (cuda and proprietary):
                raise ValueError(f"NVIDIA dependency outside explicit CUDA allowlist: {name}")
            license_value = metadata.get("License-Expression", "")
            if not license_value:
                classifiers = [c.rsplit(" :: ", 1)[-1] for c in metadata.get_all("Classifier", [])
                               if c.startswith("License :: OSI Approved :: ")]
                license_value = metadata.get("License", "").strip()
                if license_value not in ALLOWED and license_value not in ALIASES and len(classifiers) == 1:
                    license_value = classifiers[0]
            texts = {n: wheel.read(n).decode("utf-8") for n in members
                     if not n.endswith("/") and notice_name(n)}
            if not texts or not any(len(t.strip()) > 100 for t in texts.values()):
                raise ValueError(f"wheel missing full license notices: {path.name}")
            for declared in metadata.get_all("License-File", []):
                # Metadata 2.4 paths are relative to dist-info/licenses; older
                # wheels may put declared files directly under dist-info.
                prefixes = (metadata_paths[0].rsplit("/", 1)[0] + "/licenses/",
                            metadata_paths[0].rsplit("/", 1)[0] + "/")
                if not any(prefix + declared in texts for prefix in prefixes):
                    raise ValueError(f"missing declared License-File {declared!r}: {path.name}")
            # Bundled binary license texts may carry obligations beyond METADATA.
            # Do not silently bless a permissive top-level classifier.
            bundled = bundled_components(texts, members, wheel) if not proprietary else []
            covered = {item["path"] for component in bundled for item in component["files"]}
            extensions = {member for member in members if project_extension(member)}
            if project and len(extensions) != 1:
                raise ValueError(f"one canonical project extension required: {path.name}")
            for member in members:
                if member.endswith("/"):
                    continue
                with wheel.open(member) as stream:
                    binary = native_member(member, stream.read(8))
                vendored = any(part.endswith((".libs", ".dylibs")) for part in PurePosixPath(member).parts[:-1])
                if ((project and binary and member not in extensions) or
                        (vendored and not member.endswith("/"))) and member not in covered:
                    raise ValueError(f"unclassified bundled library/member: {path.name}:{member}")
            restricted = re.compile(r"GNU (?:LESSER |AFFERO )?GENERAL PUBLIC LICENSE|research.only|non.commercial", re.I)
            # Known bundled declarations are assessed by their exact SPDX expression,
            # including runtime exceptions and actual Files matches, not a GPL substring.
            if not proprietary and not bundled and any(restricted.search(t) for t in texts.values()):
                raise ValueError(f"unclassified bundled restricted terms: {path.name}")
            record_paths = [n for n in members if n.endswith(".dist-info/RECORD")]
            if len(record_paths) != 1:
                raise ValueError(f"wheel missing unique RECORD: {path.name}")
            record = list(csv.reader(io.StringIO(wheel.read(record_paths[0]).decode())))
            if {r[0] for r in record} != {n for n in members if not n.endswith("/")}:
                raise ValueError(f"wheel RECORD/member mismatch: {path.name}")
            result.append({"id": f"pypi:{name}@{metadata['Version']}", "ecosystem": "project-wheel" if project else "pypi",
                           "name": name, "version": metadata["Version"],
                           "license": expression(license_value, nvidia=cuda and proprietary),
                           "source": path.name, "checksum": digest(path.read_bytes()),
                           "requires_dist": metadata.get_all("Requires-Dist", []),
                           "bundled_components": bundled, "notices": texts})
    return result


def blocked_report(args: argparse.Namespace, error: Exception, packages: list[dict]) -> None:
    observations = []
    notices = ["BLOCKED: unapproved/incomplete dependency evidence; NOT release clearance.", str(error)]
    for package in packages:
        notices.append(f"\n--- Cargo: {package['name']} {package['version']} ---")
        notices.extend(f"--- {name} ---\n{text}" for name, text in package.get("notices", {}).items())
    for path in sorted(args.wheels.glob("*.whl")) if args.wheels and args.wheels.is_dir() else []:
        observed = {"wheel": path.name, "sha256": digest(path.read_bytes())}
        try:
            with zipfile.ZipFile(path) as wheel:
                names = wheel.namelist()
                for name in names:
                    if name.endswith(".dist-info/METADATA"):
                        metadata = email.parser.BytesParser().parsebytes(wheel.read(name))
                        observed.update({"name": metadata.get("Name"), "version": metadata.get("Version"),
                                         "declared_expression": metadata.get("License-Expression"),
                                         "declared_license": metadata.get("License"),
                                         "requires_dist": metadata.get_all("Requires-Dist", [])})
                    if not name.endswith("/") and notice_name(name):
                        text = wheel.read(name).decode("utf-8", errors="replace")
                        notices.append(f"\n--- {path.name}: {name} ---\n{text}")
                        observed.setdefault("bundled_declared_licenses", []).extend(
                            re.findall(r"^License: (.+)$", text, re.M))
        except (OSError, ValueError, zipfile.BadZipFile) as observation_error:
            observed["observation_error"] = str(observation_error)
        observations.append(observed)
    args.output.mkdir(parents=True, exist_ok=True)
    notice_bytes = ("\n".join(notices) + "\n").encode()
    (args.output / "BLOCKED_DEPENDENCY_NOTICES.txt").write_bytes(notice_bytes)
    lock = ROOT / "Cargo.lock"
    report = {"schema_version": 1, "policy_status": "blocked", "reason": str(error),
              "target": args.target, "package": args.package, "features": args.features, "cuda": args.cuda,
              "cargo_lock_sha256": digest(lock.read_bytes()) if lock.is_file() else None,
              "observed_wheels": observations,
              "partial_approved_cargo_packages": [{k: v for k, v in p.items() if k != "notices"} for p in packages],
              "blocked_notices_sha256": digest(notice_bytes)}
    # Overwrite any stale successful closure so ignoring a failing exit cannot ship it.
    dump(args.output / "dependency-closure.json", report)
    dump(args.output / "license-status.json", report)
    for name in ("DEPENDENCIES.spdx.json", "DEPENDENCY_NOTICES.txt"):
        (args.output / name).unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--features", default="")
    parser.add_argument("--no-default-features", action="store_true")
    parser.add_argument("--wheels", type=Path, help="exact pip-resolved wheelhouse; no downloads performed")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    packages, relationships, failures = [], [], []
    errors = (ValueError, KeyError, OSError, subprocess.CalledProcessError, zipfile.BadZipFile)
    # A rights block must not hide independently observable dependency obligations
    # or discard their full notices. None of these observations grants approval.
    try:
        rights(None, publication=False)
    except errors as error:
        failures.append(f"source rights: {error}")
    try:
        packages, relationships = cargo_closure(args)
    except errors as error:
        failures.append(f"Cargo closure: {error}")
    try:
        packages.extend(wheel_closure(args.wheels, args.cuda))
    except errors as error:
        failures.append(f"wheel closure: {error}")
    if failures:
        error = ValueError("\n".join(failures))
        blocked_report(args, error, packages)
        raise error
    notice = ["Actual locked dependency closure; full upstream notices follow.",
              "NVIDIA runtime terms, if listed, apply only to the explicit optional CUDA path."]
    spdx_packages = []
    bundled_relationships = []
    proprietary_texts = []
    for index, package in enumerate(packages):
        spdx_id = f"SPDXRef-Package-{index}"
        package["spdx_id"] = spdx_id
        notice += ["\n" + "=" * 78, f"{package['name']} {package['version']} ({package['license']})"]
        texts = package.pop("notices")
        for name, text in sorted(texts.items()):
            notice += [f"--- {name} ---", text]
        if package["license"] == "LicenseRef-NVIDIA-Proprietary":
            proprietary_texts.extend(texts.values())
        item = {"SPDXID": spdx_id, "name": package["name"], "versionInfo": package["version"],
                "downloadLocation": "NOASSERTION", "filesAnalyzed": False,
                "licenseConcluded": package["license"], "licenseDeclared": package["license"],
                "copyrightText": "NOASSERTION"}
        if package.get("checksum"):
            item["checksums"] = [{"algorithm": "SHA256", "checksumValue": package["checksum"]}]
        spdx_packages.append(item)
        for bundled_index, bundled in enumerate(package.get("bundled_components", [])):
            bundled_id = f"{spdx_id}-Bundled-{bundled_index}"
            spdx_packages.append({"SPDXID": bundled_id, "name": bundled["name"],
                                  "downloadLocation": "NOASSERTION", "filesAnalyzed": False,
                                  "licenseConcluded": bundled["license"], "licenseDeclared": bundled["license"],
                                  "copyrightText": "NOASSERTION",
                                  "comment": "Actual wheel members and hashes recorded in dependency-closure.json; full notices retained."})
            bundled_relationships.append({"spdxElementId": spdx_id, "relationshipType": "CONTAINS",
                                          "relatedSpdxElement": bundled_id})
    args.output.mkdir(parents=True, exist_ok=True)
    notice_data = "\n".join(notice) + "\n"
    (args.output / "DEPENDENCY_NOTICES.txt").write_text(notice_data)
    payload = {"schema_version": 1, "policy_status": "approved", "target": args.target, "package": args.package,
               "features": args.features, "no_default_features": args.no_default_features,
               "cuda": args.cuda, "cargo_lock_sha256": digest((ROOT / "Cargo.lock").read_bytes()),
               "notices_sha256": digest(notice_data.encode()), "packages": packages,
               "relationships": relationships}
    namespace = digest(json.dumps(payload, sort_keys=True).encode())
    ids = {p["id"]: p["spdx_id"] for p in packages}
    from datetime import datetime, timezone
    dump(args.output / "DEPENDENCIES.spdx.json", {
        "spdxVersion": "SPDX-2.3", "dataLicense": "CC0-1.0", "SPDXID": "SPDXRef-DOCUMENT",
        "name": f"{args.package}-{args.target}",
        "documentNamespace": f"https://github.com/psnegi/shearlet3d/spdx/{namespace}",
        "creationInfo": {"creators": ["Tool: shearlet3d-closure"],
                         "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")},
        "packages": spdx_packages,
        "relationships": [{"spdxElementId": ids[r["from"]], "relationshipType": "DEPENDS_ON",
                            "relatedSpdxElement": ids[r["to"]]} for r in relationships] + bundled_relationships,
        "hasExtractedLicensingInfos": ([{"licenseId": "LicenseRef-NVIDIA-Proprietary",
                                        "extractedText": "\n\n".join(proprietary_texts)}]
                                      if proprietary_texts else [])})
    payload["spdx_sha256"] = digest((args.output / "DEPENDENCIES.spdx.json").read_bytes())
    dump(args.output / "dependency-closure.json", payload)
    dump(args.output / "license-status.json", {
        "policy_status": "approved", "scope": "dependency and shipped source rights; publication status separately gated",
        "closure_sha256": digest((args.output / "dependency-closure.json").read_bytes())})
    stale_blocked_notice = args.output / "BLOCKED_DEPENDENCY_NOTICES.txt"
    if stale_blocked_notice.exists():
        stale_blocked_notice.unlink()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError, zipfile.BadZipFile) as error:
        print(f"license closure blocked: {error}", file=sys.stderr)
        sys.exit(1)
