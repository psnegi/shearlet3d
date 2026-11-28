// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::{Error, Result};
use std::{
    ffi::{CStr, CString, c_char, c_void},
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

// Configuration and initialization share one lock: a failed attempt leaves only
// the configured paths, while successful handles remain retained for the process.
static STATE: OnceLock<Mutex<RuntimeState>> = OnceLock::new();
#[derive(Default)]
struct RuntimeState {
    paths: Vec<PathBuf>,
    libraries: Option<LibrarySet>,
}
struct LibrarySet {
    _handles: Vec<LibraryHandle>,
    runtime_version: i32,
}
struct LibraryHandle(usize);
impl Drop for LibraryHandle {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            dlclose(self.0 as *mut c_void);
        }
        #[cfg(target_os = "windows")]
        unsafe {
            FreeLibrary(self.0 as *mut c_void);
        }
    }
}

/// Add separately installed CUDA library directories before successful CUDA use.
/// New paths take precedence, so a failed load can be retried with a corrected
/// installation in the same process. Successful initialization freezes paths.
/// No NVIDIA binary is bundled or installed by this function.
pub fn configure_library_paths(paths: &[PathBuf]) -> Result<()> {
    let mut state = STATE
        .get_or_init(|| Mutex::new(RuntimeState::default()))
        .lock()
        .map_err(|_| Error::Backend("CUDA library initialization lock poisoned".into()))?;
    if state.libraries.is_some() {
        return Err(Error::Backend("CUDA library search is already initialized; configure paths before creating a CUDA plan".into()));
    }
    for path in paths {
        if !path.is_dir() {
            return Err(Error::InvalidConfig(format!(
                "CUDA library directory does not exist: {}",
                path.display()
            )));
        }
    }
    let mut configured = Vec::with_capacity(paths.len() + state.paths.len());
    for path in paths.iter().chain(&state.paths) {
        if !configured.contains(path) {
            configured.push(path.clone());
        }
    }
    state.paths = configured;
    Ok(())
}

#[cfg(target_os = "linux")]
#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}
#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryW(name: *const u16) -> *mut c_void;
    fn FreeLibrary(handle: *mut c_void) -> i32;
    fn GetProcAddress(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn GetLastError() -> u32;
}

fn open(path: &Path) -> std::result::Result<LibraryHandle, String> {
    #[cfg(target_os = "linux")]
    unsafe {
        let name = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
        let h = dlopen(name.as_ptr(), 2 | 0x100);
        if h.is_null() {
            let e = dlerror();
            Err(if e.is_null() {
                "unknown dynamic loader error".into()
            } else {
                CStr::from_ptr(e).to_string_lossy().into_owned()
            })
        } else {
            Ok(LibraryHandle(h as usize))
        }
    }
    #[cfg(target_os = "windows")]
    unsafe {
        use std::os::windows::ffi::OsStrExt;
        let name: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        let h = LoadLibraryW(name.as_ptr());
        if h.is_null() {
            Err(format!("Windows loader error {}", GetLastError()))
        } else {
            Ok(LibraryHandle(h as usize))
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = path;
        Err("CUDA is supported only on Linux/Windows x86-64; select backend=cpu".into())
    }
}
unsafe fn symbol(handle: &LibraryHandle, name: &CStr) -> *mut c_void {
    #[cfg(target_os = "linux")]
    {
        unsafe { dlsym(handle.0 as *mut c_void, name.as_ptr()) }
    }
    #[cfg(target_os = "windows")]
    {
        unsafe { GetProcAddress(handle.0 as *mut c_void, name.as_ptr()) }
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = (handle, name);
        std::ptr::null_mut()
    }
}
fn search(base: &str, dirs: &[PathBuf]) -> std::result::Result<LibraryHandle, String> {
    let mut candidates = Vec::new();
    for dir in dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            let mut files: Vec<_> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| {
                    let n = p.file_name().unwrap_or_default().to_string_lossy();
                    if cfg!(target_os = "windows") {
                        n.starts_with(base) && n.ends_with(".dll")
                    } else {
                        n.starts_with(&format!("lib{base}.so"))
                    }
                })
                .collect();
            files.sort();
            candidates.extend(files);
        }
    }
    candidates.extend(
        cudarc::get_lib_name_candidates(base)
            .into_iter()
            .map(PathBuf::from),
    );
    let mut errors = Vec::new();
    for candidate in candidates {
        match open(&candidate) {
            Ok(h) => return Ok(h),
            Err(e) => errors.push(format!("{}: {e}", candidate.display())),
        }
    }
    Err(format!(
        "missing CUDA {base} library or dependency; install the CUDA 12 runtime (pip install .[cuda12], or a system CUDA 12.x toolkit) or pass --cuda-library-path (backend=cpu needs none). {}",
        errors.join("; ")
    ))
}
fn load(configured: &[PathBuf]) -> std::result::Result<LibrarySet, String> {
    if !cfg!(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "windows")
    )) {
        return Err(
            "CUDA backend is supported on Linux/Windows x86-64 only; use backend=cpu".into(),
        );
    }
    let mut dirs = configured.to_vec();
    if let Some(paths) = std::env::var_os("SHEARLET3D_CUDA_LIBRARY_PATH") {
        dirs.extend(std::env::split_paths(&paths));
    }
    for variable in ["LD_LIBRARY_PATH", "PATH"] {
        if let Some(paths) = std::env::var_os(variable) {
            dirs.extend(std::env::split_paths(&paths));
        }
    }
    if let Some(root) = std::env::var_os("CUDA_PATH") {
        let root = PathBuf::from(root);
        dirs.push(root.join("bin"));
        dirs.push(root.join("lib64"));
    }
    dirs.extend(
        [
            "/usr/local/cuda/lib64",
            "/usr/local/cuda-12/lib64",
            "/usr/lib/x86_64-linux-gnu",
        ]
        .map(PathBuf::from),
    );
    let mut handles = Vec::new();
    let driver=search(if cfg!(target_os="windows"){"nvcuda"}else{"cuda"},&dirs).map_err(|e|format!("missing NVIDIA driver library: {e}; install a compatible NVIDIA driver, not a toolkit stub"))?;
    unsafe {
        let p = symbol(&driver, c"cuDriverGetVersion");
        if p.is_null() {
            return Err("NVIDIA driver library is missing cuDriverGetVersion".into());
        }
        let get: unsafe extern "C" fn(*mut i32) -> i32 = std::mem::transmute(p);
        let mut version = 0;
        let status = get(&mut version);
        if status != 0 {
            return Err(format!(
                "NVIDIA driver version query failed with status {status}"
            ));
        }
        if version < 12000 {
            return Err(format!(
                "unsupported NVIDIA driver (CUDA API {version}); a CUDA-12-capable driver is required"
            ));
        }
    }
    handles.push(driver);
    // nvJitLink must be globally visible before cuFFT. NVRTC builtins are loaded
    // before NVRTC when discoverable; installations may embed their lookup path.
    if let Ok(h) = search("nvJitLink", &dirs) {
        handles.push(h);
    }
    if let Ok(h) = search("nvrtc-builtins", &dirs) {
        handles.push(h);
    }
    let runtime = search("cudart", &dirs)?;
    unsafe {
        let p = symbol(&runtime, c"cudaRuntimeGetVersion");
        if p.is_null() {
            return Err("CUDA runtime is missing cudaRuntimeGetVersion".into());
        }
        let get: unsafe extern "C" fn(*mut i32) -> i32 = std::mem::transmute(p);
        let mut version = 0;
        let status = get(&mut version);
        if status != 0 {
            return Err(format!("CUDA runtime query failed with status {status}"));
        }
        if !(12000..13000).contains(&version) {
            return Err(format!(
                "unsupported CUDA runtime {version}; this executor requires a CUDA 12.x runtime"
            ));
        }
        handles.push(runtime);
        // Validate versions through these temporary handles, not cudarc's
        // process-wide function caches: a wrong installation must be unloadable.
        let nvrtc = search("nvrtc", &dirs)?;
        let p = symbol(&nvrtc, c"nvrtcVersion");
        if p.is_null() {
            return Err("NVRTC library is missing nvrtcVersion".into());
        }
        let get: unsafe extern "C" fn(*mut i32, *mut i32) -> i32 = std::mem::transmute(p);
        let (mut major, mut minor) = (0, 0);
        let status = get(&mut major, &mut minor);
        if status != 0 {
            return Err(format!("NVRTC version query failed with status {status}"));
        }
        if major != 12 {
            return Err(format!(
                "unsupported NVRTC runtime {major}.{minor}; install a CUDA 12.x NVRTC"
            ));
        }
        handles.push(nvrtc);
        let cufft = search("cufft", &dirs)?;
        let p = symbol(&cufft, c"cufftGetVersion");
        if p.is_null() {
            return Err("cuFFT library is missing cufftGetVersion".into());
        }
        let get: unsafe extern "C" fn(*mut i32) -> i32 = std::mem::transmute(p);
        let mut cufft_version = 0;
        let status = get(&mut cufft_version);
        if status != 0 {
            return Err(format!("cuFFT version query failed with status {status}"));
        }
        if !(11000..12000).contains(&cufft_version) {
            return Err(format!(
                "unsupported cuFFT runtime {cufft_version}; install the separately licensed CUDA12-family cuFFT11.x package"
            ));
        }
        handles.push(cufft);
        if !cudarc::driver::sys::is_culib_present() {
            return Err("missing NVIDIA CUDA driver library (libcuda.so.1/nvcuda.dll); install a compatible NVIDIA driver or select backend=cpu".into());
        }
        if !cudarc::nvrtc::sys::is_culib_present() {
            return Err("missing NVRTC library; install CUDA 12.x NVRTC and its builtins or configure CUDA library paths".into());
        }
        if !cudarc::cufft::sys::is_culib_present() {
            return Err("missing cuFFT library/dependencies; install cuFFT 12-family and nvJitLink or configure CUDA library paths".into());
        }
        Ok(LibrarySet {
            _handles: handles,
            runtime_version: version,
        })
    }
}
pub(super) fn initialize() -> Result<i32> {
    let mut state = STATE
        .get_or_init(|| Mutex::new(RuntimeState::default()))
        .lock()
        .map_err(|_| Error::Backend("CUDA library initialization lock poisoned".into()))?;
    if let Some(libraries) = &state.libraries {
        return Ok(libraries.runtime_version);
    }
    // Catch while holding the lock so an unexpected loader panic cannot poison
    // configuration or turn an unsuccessful attempt into permanent state.
    let libraries = std::panic::catch_unwind(|| load(&state.paths))
        .map_err(|_| {
            Error::Backend(
                "CUDA dynamic loader failed resolving a required driver/runtime/NVRTC/cuFFT symbol"
                    .into(),
            )
        })?
        .map_err(Error::Backend)?;
    let version = libraries.runtime_version;
    state.libraries = Some(libraries);
    Ok(version)
}

/// An explicit, nonpanicking CUDA diagnostic probe. Merely importing the core
/// crate does not call it or open a CUDA library.
pub fn diagnostics() -> serde_json::Value {
    let probe = std::panic::catch_unwind(|| -> Result<serde_json::Value> {
        let runtime = initialize()?;
        let context = cudarc::driver::CudaContext::new(0).map_err(|e| {
            Error::Backend(format!("NVIDIA driver/device initialization failed: {e}"))
        })?;
        let (free, total) = cudarc::driver::result::mem_get_info()
            .map_err(|e| Error::Backend(format!("CUDA memory query failed: {e}")))?;
        let major=context.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).map_err(|e|Error::Backend(e.to_string()))?;
        let minor=context.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).map_err(|e|Error::Backend(e.to_string()))?;
        let mut driver = 0;
        unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut driver) }
            .result()
            .map_err(|e| Error::Backend(e.to_string()))?;
        Ok(
            serde_json::json!({"available":true,"device":0,"driver_version":driver,"runtime_version":runtime,"compute_capability":[major,minor],"free_bytes":free,"total_bytes":total,"default_budget_bytes":free/5*4}),
        )
    });
    match probe {
        Ok(Ok(value)) => value,
        Ok(Err(e)) => serde_json::json!({"available":false,"error":e.to_string()}),
        Err(_) => {
            serde_json::json!({"available":false,"error":"CUDA dynamic loader failed resolving a required driver/runtime/NVRTC/cuFFT symbol"})
        }
    }
}
