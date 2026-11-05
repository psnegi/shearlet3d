#!/usr/bin/env python3
"""Finalize a native archive or wheel with exact generated closure/full notices.

This never uploads. Finalize before installed-artifact or GPU checks; never rebuild
or rewrite an artifact after its inventory/proof was recorded.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
from pathlib import Path
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
LEGAL = ["LICENSE-MIT", "LICENSE-APACHE", "THIRD_PARTY_NOTICES.md", "CITATION.cff", "citations.bib",
         "licensing/provenance.toml", "licensing/format-normalizations.toml", "licensing/notices/CONVNFFT-1.7.0-LICENSE.txt",
         "licensing/notices/PyWavelets-LICENSE.txt"]
CLOSURE = ["DEPENDENCIES.spdx.json", "DEPENDENCY_NOTICES.txt", "dependency-closure.json"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=["native", "wheel"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--closure", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from gate import rights, revision
    rights(revision(), publication=False)
    if args.input.resolve() == args.output.resolve():
        raise ValueError("input and output must differ; final artifacts must not be overwritten")
    legal = {name: (ROOT / name).read_bytes() for name in LEGAL}
    import json
    closure_record = json.loads((args.closure / "dependency-closure.json").read_text())
    if closure_record.get("policy_status") != "approved":
        raise ValueError("cannot package an incomplete/blocked dependency closure")
    from gate import tomllib
    ledger = tomllib.loads((ROOT / "licensing/provenance.toml").read_text())
    for component in ledger["components"]:
        document = component.get("clearance_record", {}).get("document")
        if component.get("shipped") and document:
            path = (ROOT / document).resolve()
            if not path.is_relative_to(ROOT / "licensing"):
                raise ValueError("clearance document must be inside licensing/")
            legal[document] = path.read_bytes()
    legal.update({f"licensing/{name}": (args.closure / name).read_bytes() for name in CLOSURE})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise ValueError("refusing to overwrite an existing final artifact")
    if args.kind == "wheel":
        with zipfile.ZipFile(args.input) as source:
            entries = {item.filename: (item, source.read(item)) for item in source.infolist() if not item.is_dir()}
            if len(entries) != len([i for i in source.infolist() if not i.is_dir()]):
                raise ValueError("duplicate wheel entries")
        metadata_names = [n for n in entries if n.endswith(".dist-info/METADATA")]
        if len(metadata_names) != 1:
            raise ValueError("wheel lacks unique METADATA")
        dist_info = metadata_names[0].rsplit("/", 1)[0]
        replaced = {Path(n).name for n in legal}
        protected_notices = {component["notice"] for package in closure_record["packages"]
                             if package.get("ecosystem") == "project-wheel"
                             for component in package.get("bundled_components", [])}
        entries = {name: value for name, value in entries.items()
                   if (name in protected_notices or (Path(name).name not in replaced
                       and not name.startswith("licensing/") and "/licensing/generated/" not in name))
                   and not name.endswith(".dist-info/RECORD")}
        for name, data in legal.items():
            target = f"{dist_info}/licenses/shearlet3d/{name}"
            entries[target] = (zipfile.ZipInfo(target), data)
        metadata_info, metadata_bytes = entries[metadata_names[0]]
        text = metadata_bytes.decode()
        head, separator, body = text.partition("\n\n")
        head = "\n".join(line for line in head.splitlines() if not line.startswith("License-File:"))
        head += "\n" + "\n".join(f"License-File: licenses/shearlet3d/{name}" for name in legal)
        entries[metadata_names[0]] = (metadata_info, (head + separator + body).encode())
        record = io.StringIO(newline="")
        writer = csv.writer(record, lineterminator="\n")
        with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as output:
            for name, (info, data) in sorted(entries.items()):
                output.writestr(info, data)
                checksum = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
                writer.writerow([name, f"sha256={checksum}", len(data)])
            record_name = f"{dist_info}/RECORD"
            writer.writerow([record_name, "", ""])
            output.writestr(record_name, record.getvalue().encode())
    else:
        name = "shearlet3d.exe" if args.input.suffix == ".exe" else "shearlet3d"
        entries = {f"bin/{name}": args.input.read_bytes(), **legal}
        if args.output.suffix == ".zip":
            with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as output:
                for name, data in sorted(entries.items()):
                    info = zipfile.ZipInfo(name)
                    info.external_attr = (0o100755 if name.startswith("bin/") else 0o100644) << 16
                    output.writestr(info, data)
        else:
            with tarfile.open(args.output, "x:gz") as output:
                for name, data in sorted(entries.items()):
                    info = tarfile.TarInfo(name)
                    info.size, info.mtime = len(data), 0
                    info.mode = 0o755 if name.startswith("bin/") else 0o644
                    output.addfile(info, io.BytesIO(data))


if __name__ == "__main__":
    main()
