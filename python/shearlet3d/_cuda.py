"""Discover separately installed NVIDIA wheels only upon explicit CUDA use.

This module does not certify hardware support. NVIDIA libraries retain their
own terms; CPU import/execution has no dependency on these optional packages.
"""
from pathlib import Path
import ctypes
import importlib.metadata
import os
import sys
import threading

_lock = threading.Lock()
_handles = []
_prepared = False
_loaded_paths = set()
_dll_directories = set()
_DISTRIBUTIONS = (
    "nvidia-cuda-runtime-cu12", "nvidia-nvjitlink-cu12", "nvidia-cuda-nvrtc-cu12", "nvidia-cufft-cu12",
)


def prepare():
    """Retain DLL handles and pass actual library directories to the Rust loader.

    Missing optional distributions are left to native device initialization,
    which produces the same actionable RuntimeError as the standalone CLI.
    Missing/incomplete wheel discovery is retried on the next explicit request.
    No CUDA library is loaded during ordinary package import.
    """
    global _prepared
    with _lock:
        if _prepared:
            return
        directories = []
        libraries = []
        complete = True
        for name in _DISTRIBUTIONS:
            try:
                distribution = importlib.metadata.distribution(name)
            except importlib.metadata.PackageNotFoundError:
                complete = False
                continue
            found = False
            for entry in distribution.files or ():
                path = Path(distribution.locate_file(entry))
                if path.is_file() and (".so" in path.name or path.suffix.lower() == ".dll"):
                    found = True
                    directory = str(path.parent.resolve())
                    if directory not in directories:
                        directories.append(directory)
                    libraries.append(path)
            complete = complete and found
        existing = os.environ.get("SHEARLET3D_CUDA_LIBRARY_PATH", "")
        if existing:
            directories.extend(p for p in existing.split(os.pathsep) if p and p not in directories)
        if directories:
            os.environ["SHEARLET3D_CUDA_LIBRARY_PATH"] = os.pathsep.join(directories)
        if sys.platform == "win32":
            for directory in directories:
                if directory not in _dll_directories:
                    _handles.append(os.add_dll_directory(directory))
                    _dll_directories.add(directory)
        elif sys.platform.startswith("linux"):
            # Preload in dependency order; changing LD_LIBRARY_PATH after process
            # startup alone does not make dlopen find wheel-shipped dependencies.
            priority = lambda p: (0 if "cudart" in p.name else 1 if "nvJitLink" in p.name else 2 if "nvrtc-builtins" in p.name else 3 if "nvrtc" in p.name else 4, str(p))
            for path in sorted(libraries, key=priority):
                identity = str(path.resolve())
                if identity in _loaded_paths:
                    continue
                try:
                    _handles.append(ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL))
                    _loaded_paths.add(identity)
                except OSError as exc:
                    raise RuntimeError(f"cannot load optional NVIDIA runtime library {path}: {exc}") from exc
        _prepared = complete
