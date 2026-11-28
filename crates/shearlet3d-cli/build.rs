use sha2::{Digest, Sha256};
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
};
fn main() {
    // `cuda_backend` = the `cuda` feature on a platform NVIDIA actually supports.
    // Elsewhere (macOS, aarch64) the feature is a no-op, so one build recipe works everywhere.
    println!("cargo::rustc-check-cfg=cfg(cuda_backend)");
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some()
        && arch == "x86_64"
        && (os == "linux" || os == "windows")
    {
        println!("cargo::rustc-cfg=cuda_backend");
    }
    println!("cargo:rerun-if-env-changed=SHEARLET3D_COMMIT");
    println!("cargo:rerun-if-env-changed=SHEARLET3D_RUSTC_VERSION");
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    println!(
        "cargo:rerun-if-changed={}",
        root.join("Cargo.lock").display()
    );
    let mut sources = Vec::new();
    for relative in ["Cargo.toml", "Cargo.lock", "pyproject.toml", "python"] {
        collect_sources(&root.join(relative), &mut sources);
    }
    for name in ["shearlet3d-core", "shearlet3d-cli", "shearlet3d-python"] {
        let package = root.join("crates").join(name);
        for relative in ["Cargo.toml", "build.rs", "src"] {
            collect_sources(&package.join(relative), &mut sources);
        }
    }
    sources.sort();
    let mut source_hash = Sha256::new();
    for path in sources {
        let name = path
            .strip_prefix(&root)
            .expect("source lies inside workspace")
            .to_string_lossy()
            .replace('\\', "/");
        let bytes = fs::read(&path).expect("read production source for provenance");
        source_hash.update(name.as_bytes());
        source_hash.update([0]);
        source_hash.update((bytes.len() as u64).to_le_bytes());
        source_hash.update(bytes);
    }
    println!(
        "cargo:rustc-env=SHEARLET3D_SOURCE_TREE_SHA256={:x}",
        source_hash.finalize()
    );
    let commit = env::var("SHEARLET3D_COMMIT").ok().or_else(|| {
        Command::new("git")
            .args(["rev-parse", "HEAD"])
            .current_dir(&root)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_owned())
    });
    if let Some(v) = commit {
        println!("cargo:rustc-env=SHEARLET3D_COMMIT={v}");
    }
    let compiler = env::var("SHEARLET3D_RUSTC_VERSION").ok().or_else(|| {
        Command::new(env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
            .arg("--version")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_owned())
    });
    if let Some(v) = compiler {
        println!("cargo:rustc-env=SHEARLET3D_RUSTC_VERSION={v}");
    }
    if let Ok(lock) = fs::read_to_string(root.join("Cargo.lock")) {
        let mut versions = Vec::new();
        for block in lock.split("[[package]]") {
            let mut name = None;
            let mut version = None;
            for line in block.lines() {
                if let Some(v) = line.strip_prefix("name = \"") {
                    name = v.strip_suffix('"');
                }
                if let Some(v) = line.strip_prefix("version = \"") {
                    version = v.strip_suffix('"');
                }
            }
            if let (Some(n), Some(v)) = (name, version) {
                if ["rustfft", "realfft", "cudarc", "rand_chacha", "rand_distr"].contains(&n) {
                    versions.push(format!("{n}={v}"));
                }
            }
        }
        println!(
            "cargo:rustc-env=SHEARLET3D_DEPENDENCY_VERSIONS={}",
            versions.join(",")
        );
    }
}

fn collect_sources(path: &Path, files: &mut Vec<PathBuf>) {
    if !path.exists() {
        return;
    }
    println!("cargo:rerun-if-changed={}", path.display());
    if path.is_dir() {
        for entry in fs::read_dir(path).expect("enumerate production source") {
            collect_sources(&entry.expect("source entry").path(), files);
        }
    } else if path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|s| matches!(s, "rs" | "cu" | "toml" | "lock" | "py"))
    {
        files.push(path.to_owned());
    }
}
