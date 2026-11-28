# Permission: multiscale pyramid (SurfBox 3DBP subset)

**Component:** `surfbox-pyramid` in `licensing/provenance.toml`

**Original work:** the `3DBP/` subset of SurfBox (Surfacelet Toolbox) by Yue M. Lu and
Minh N. Do, as included in the original 3-D shearlet MATLAB code at
https://github.com/psnegi/3dshearlet, revision `b5111438446454a9b95770c6f0da410965628409`.

**Derived file in this repository:** `crates/shearlet3d-core/src/pyramid.rs`, an
independently written implementation of the same multiscale pyramid equations.

**Basis.** Permission to use and adapt the SurfBox pyramid code was obtained from its
authors when the original 3-D shearlet MATLAB code was written. shearlet3d is a
derivative of that MATLAB code, and its authors rely on that permission for this
implementation: modification, redistribution, embedding in other software, commercial
use, and release under the MIT license or the Apache License 2.0, at the recipient's
option. No SurfBox source files are redistributed in this repository.

Recorded by Pooran Singh Negi, 2026-11-28.
