# Scope, third-party notices, and publication gates

`MIT OR Apache-2.0` applies only to newly authored code and specifically authorized contributions, not every file in this repository. Historical MATLAB, third-party rights, reference material, and data are not retrospectively relicensed. See the machine-readable component ledger in `licensing/provenance.toml` and the complete texts in `LICENSE-MIT`, `LICENSE-APACHE`, and `licensing/notices/`.

## Publication is currently blocked

The exact rasterized coordinate/mask implementation is source-derived. Original Negi/Labate contributors and the SurfBox subset have no verified general redistribution grant here. Wang-Q Lim's historical `meyer_wind` is also unlicensed here, but that unused helper is absent from the native engine. SurfBox's [official distribution](https://www.mathworks.com/matlabcentral/fileexchange/14485-surfacelet-toolbox) states “No License.” Rewriting scientific equations is not a certified clean-room process and does not itself settle rights. Obtain written rightsholder permission covering modification, redistribution, embedding, commercial use, and intended license, or a documented rights review clearing the independently written implementation. The release checker requires a revision-scoped, hashed clearance document; changing a status string is not sufficient. Requester authorization covers only rights actually owned by that requester.

`Data/`, `DenoiseDemo/nsstScalarsData3886644.mat`, historical source, private `.reference/`, and generated private numerical fixtures must not enter wheels, source distributions, native archives, or public images. The four MAT files remain permission-required. Locally supplied private validation is not a redistribution grant. No automatic download is authorized. New synthetic demo data is separate from those assets. Preserve private copies/history; package exclusions do not authorize deletion.

## Retained notices and scientific attribution

* **CONVNFFT 1.7.0 — Bruno Luong (2009)**: full [BSD-style license](licensing/notices/CONVNFFT-1.7.0-LICENSE.txt), recovered from the [versioned distribution](https://addons.mathworks.com/downloads/e5/e564ead7-4a80-11e4-9553-005056977bd0/1.7.0/license.txt). Its FOGALE nanotech and contributor non-endorsement clause is retained. The convolution implementation preserves FFT-convolution/cropping semantics; the historical MEX binaries are not shipped.
* **PyWavelets — Filip Wasilewski and the PyWavelets Developers**: full [MIT notice](licensing/notices/PyWavelets-LICENSE.txt), from [v1.8.0](https://github.com/PyWavelets/pywt/blob/v1.8.0/LICENSE). Attribution for noise-estimation conventions is not a claim that PyWavelets is a mandatory runtime dependency. If a wheel is redistributed, its own exact version and bundled notices are included in the generated inventory.
* **Yue M. Lu and Minh N. Do**: multidimensional multiscale pyramid/surfacelet method, [2007 paper](https://doi.org/10.1109/TIP.2007.891785).
* **Wang-Q Lim**: historical scalar window mathematics; that unused helper is absent from the native engine. Historical window source is not licensed by this notice.
* **Glenn Easley, Demetrio Labate, Wang-Q Lim**: 2D discrete shearlet construction, [2008 paper](https://doi.org/10.1016/j.acha.2007.09.003).
* **Pooran Singh Negi and Demetrio Labate**: 3D method, [2012 paper](https://doi.org/10.1109/TIP.2012.2183883). Citation is not permission to redistribute historical code or data.

Every release artifact must include its generated `DEPENDENCIES.spdx.json`, `DEPENDENCY_NOTICES.txt`, and exact hashed inventory, from the actual Cargo.lock target/feature closure and actual Python wheels. Source manifests alone are not a complete binary dependency inventory. Unknown, research-only, copyleft, missing-license, and missing-notice components fail the default shipping policy. No dependencies have been certified by an unexecuted checker.

## Optional proprietary and external software

NVIDIA cuFFT, NVRTC, nvJitLink, CUDA runtime (cudart), drivers and their wheels have separate proprietary [NVIDIA terms](https://docs.nvidia.com/cuda/eula/index.html). Only original kernels and Rust wrappers are project code. No NVIDIA SDK binaries or sublicense are bundled. The explicit `cuda12` extra obtains pinned NVIDIA wheels from NVIDIA's distribution; CPU installation does not fetch them. Closure tooling allows these terms only on the explicit optional-CUDA path, retains full wheel notices, and never describes them as MIT/Apache.

ShearCuda/GPUmat GPL code is not incorporated; [ShearCuda](https://github.com/xavigibert/ShearCuda) is prior art only. Optional system FFmpeg and developer reference Octave are external, separately licensed tools, not permissively redistributed dependencies. No paper PDFs or figures are redistributed. Attribution implies no author, institution, FOGALE nanotech, or NVIDIA endorsement. This project makes no guarantee of patent clearance, unrestricted medical deployment, or universal legal clearance.

## Evidence-classified related work

| Work | Evidence and link | Relationship |
|---|---|---|
| Gibert, Patel, Labate, Chellappa (2014), GPU shearlets | [Author software page](https://www.math.uh.edu/~dlabate/software.html), [paper](https://doi.org/10.1186/1687-6180-2014-64), [code](https://github.com/xavigibert/ShearCuda) | Direct adaptation of original 2D/3D toolboxes; GPL prior art, not copied dependency |
| Wang, Li, Tian (2014), volumetric medical fusion | [Paper](https://doi.org/10.1109/TBME.2013.2279301), [abstract](https://pubmed.ncbi.nlm.nih.gov/23974522/) | Published method application; no verified use of this GitHub checkout |
| Li et al. (2016), no-reference video quality | [Paper](https://doi.org/10.1109/TCSVT.2015.2430711) | 3D-shearlet/CNN application and original-paper citation; no verified direct-code claim |
| Zhang and van der Baan (2018), microseismic denoising | [Paper](https://doi.org/10.1190/geo2017-0788.1) | Published multicomponent method application; no verified direct-code claim |
| Kutyniok, Lim, Reisenhofer (2016), ShearLab 3D | [Paper](https://doi.org/10.1145/2740960), [preprint](https://arxiv.org/abs/1402.5670) | Different compactly supported construction, not this implementation's parity oracle |
| Easley, Labate, Negi (2013), combined dictionaries | [Author paper](https://www.math.uh.edu/~dlabate/3DShear_MMNP.pdf) | Shearlet/local-DCT iterative denoising improvement direction, not implemented baseline |

Software and primary method citations are in `CITATION.cff` and `citations.bib`. No software DOI or registry ownership is claimed. Release deployment requires actual registry ownership approval, protected environments, and attached trusted GPU runners.
