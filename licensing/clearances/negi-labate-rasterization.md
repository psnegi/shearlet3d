# Permission: 3-D shearlet filter construction (Negi & Labate MATLAB code)

**Component:** `negi-labate-rasterization` in `licensing/provenance.toml`

**Original work:** the 3-D discrete shearlet MATLAB code at
https://github.com/psnegi/3dshearlet, revision `b5111438446454a9b95770c6f0da410965628409`
(`3DShearTrans/`, `DenoiseDemo/*.m`, `Util/*.m`), written by Pooran Singh Negi and
Demetrio Labate.

**Derived files in this repository:** `crates/shearlet3d-core/src/geometry.rs` and
`crates/shearlet3d-core/src/filters.rs`, which reimplement the original code's
coordinate, rasterization and overwrite semantics.

**Grant.** I, Pooran Singh Negi, an author of the original work, give permission for
that work to be modified, redistributed, embedded in other software, used commercially,
and relicensed, as incorporated in the derived files above and in this repository,
under the MIT license or the Apache License 2.0, at the recipient's option.

I state that Demetrio Labate is the co-author of the original work, and I give this
permission as an author. Demetrio Labate's own written confirmation, if obtained, should
be added to this directory.

Pooran Singh Negi, 2026-11-28
