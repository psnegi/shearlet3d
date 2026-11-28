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
}
