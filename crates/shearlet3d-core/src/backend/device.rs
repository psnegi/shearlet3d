// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::{
    Error, Result,
    options::{Backend, ExecutionOptions},
    scalar::Real,
};
use cudarc::driver::{CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr};
use ndarray::{ArrayD, ArrayViewD, IxDyn};
use num_complex::Complex;
use std::{
    collections::HashMap,
    marker::PhantomData,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

pub(super) fn product(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |a, &b| {
        a.checked_mul(b)
            .ok_or_else(|| Error::Overflow("CUDA shape product".into()))
    })
}
pub(super) fn bytes(n: usize, width: usize) -> Result<usize> {
    n.checked_mul(width)
        .ok_or_else(|| Error::Overflow("CUDA byte count".into()))
}
pub(super) fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| Error::Overflow("CUDA memory footprint".into()))
}
pub(super) fn backend(context: &str, e: impl std::fmt::Display) -> Error {
    Error::Backend(format!("CUDA {context}: {e}"))
}
pub(super) fn memory(required: usize, available: usize, context: &str) -> Error {
    Error::Memory {
        required,
        available,
        context: format!("CUDA {context}; reduce the plan or select backend=cpu"),
    }
}

pub(super) enum Arg {
    U(u64),
    F(f64),
}
// Only immutable, successfully compiled resources are shared. Each Device below
// still owns its stream, execution lock, live-allocation counter, and fresh budget.
static COMPILED: OnceLock<Mutex<HashMap<(usize, usize), Arc<CompiledDevice>>>> = OnceLock::new();
struct CompiledDevice {
    context: Arc<CudaContext>,
    _module: Arc<CudaModule>,
    functions: HashMap<&'static str, CudaFunction>,
    numerical_identity: String,
}
fn loader_failure() -> Error {
    backend(
        "dynamic loader failure",
        "required NVIDIA driver/runtime/NVRTC/cuFFT symbol is unavailable; check the installed CUDA 12.x libraries",
    )
}
impl CompiledDevice {
    fn cached<T: Real>(ordinal: usize) -> Result<Arc<Self>> {
        let mut compiled = COMPILED
            .get_or_init(|| Mutex::new(HashMap::new()))
            .lock()
            .map_err(|_| backend("compiled resource cache", "lock poisoned"))?;
        let key = (ordinal, std::mem::size_of::<T>());
        if let Some(resources) = compiled.get(&key) {
            return Ok(resources.clone());
        }
        // Catch before releasing the guard: a failed load/compile is never
        // inserted and a dynamic-loader panic cannot poison future retries.
        let resources = std::panic::catch_unwind(|| Self::load::<T>(ordinal))
            .map_err(|_| loader_failure())??;
        compiled.insert(key, resources.clone());
        Ok(resources)
    }
    fn load<T: Real>(ordinal: usize) -> Result<Arc<Self>> {
        let runtime = super::runtime::initialize()?;
        let context = CudaContext::new(ordinal).map_err(|e| {
            backend(
                "driver/device initialization failed (check NVIDIA driver and device ordinal)",
                e,
            )
        })?;
        let mut driver = 0;
        unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut driver) }
            .result()
            .map_err(|e| backend("driver version query", e))?;
        if driver < 12000 {
            return Err(backend(
                "unsupported NVIDIA driver",
                format!("driver reports CUDA API {driver}; a CUDA-12-capable driver is required"),
            ));
        }
        let major=context.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).map_err(|e|backend("architecture query",e))?;
        let minor=context.attribute(cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).map_err(|e|backend("architecture query",e))?;
        let arch = major * 10 + minor;
        let mut count = 0;
        let status = unsafe { cudarc::nvrtc::sys::nvrtcGetNumSupportedArchs(&mut count) };
        if status != cudarc::nvrtc::sys::nvrtcResult::NVRTC_SUCCESS {
            return Err(backend("NVRTC architecture query", format!("{status:?}")));
        }
        if count <= 0 || count > 256 {
            return Err(backend(
                "NVRTC architecture query",
                format!("invalid supported-architecture count {count}"),
            ));
        }
        let mut supported = vec![0; count as usize];
        let status = unsafe { cudarc::nvrtc::sys::nvrtcGetSupportedArchs(supported.as_mut_ptr()) };
        if status != cudarc::nvrtc::sys::nvrtcResult::NVRTC_SUCCESS || !supported.contains(&arch) {
            return Err(backend(
                "unsupported device architecture",
                format!(
                    "compute_{arch} is not supported by the loaded NVRTC (RTX 50-series needs NVRTC >= 12.8); supported={supported:?}"
                ),
            ));
        }
        let (mut nvrtc_major, mut nvrtc_minor) = (0, 0);
        let nvrtc_status =
            unsafe { cudarc::nvrtc::sys::nvrtcVersion(&mut nvrtc_major, &mut nvrtc_minor) };
        if nvrtc_status != cudarc::nvrtc::sys::nvrtcResult::NVRTC_SUCCESS {
            return Err(backend("NVRTC version query", format!("{nvrtc_status:?}")));
        }
        // Any CUDA 12.x NVRTC works provided the driver is at least as new as the
        // compiler that generates the PTX. The loaded versions, not the ones we
        // hoped for, go into the numerical identity below.
        if nvrtc_major != 12 {
            return Err(backend(
                "unsupported NVRTC runtime",
                format!("loaded {nvrtc_major}.{nvrtc_minor}; a CUDA 12.x NVRTC is required"),
            ));
        }
        if driver < nvrtc_major * 1000 + nvrtc_minor * 10 {
            return Err(backend(
                "NVIDIA driver older than NVRTC",
                format!(
                    "driver supports CUDA API {driver} but NVRTC is {nvrtc_major}.{nvrtc_minor}; update the driver or install an older CUDA 12 runtime"
                ),
            ));
        }
        let mut cufft = 0;
        let cufft_status = unsafe { cudarc::cufft::sys::cufftGetVersion(&mut cufft) };
        if cufft_status != cudarc::cufft::sys::cufftResult::CUFFT_SUCCESS {
            return Err(backend("cuFFT version query", format!("{cufft_status:?}")));
        }
        if !(11000..12000).contains(&cufft) {
            return Err(backend(
                "unsupported cuFFT runtime",
                format!(
                    "loaded version {cufft}; install the separately licensed CUDA12-family cuFFT11.x package"
                ),
            ));
        }
        let numerical_identity = format!(
            "cuda-executor/1;core={};dtype={};compute_{};driver={};runtime={};nvrtc={}.{};cufft={};cudarc=0.19.10;math=precise-ftz-off-fmad-off",
            env!("CARGO_PKG_VERSION"),
            T::DTYPE,
            arch,
            driver,
            runtime,
            nvrtc_major,
            nvrtc_minor,
            cufft
        );
        let width = std::mem::size_of::<T>();
        let source = format!(
            "#define REAL {}\n#define REAL_BITS {}\n{}",
            if width == 4 { "float" } else { "double" },
            width * 8,
            include_str!("kernels.cu")
        );
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(
            source,
            cudarc::nvrtc::CompileOptions {
                ftz: Some(false),
                prec_sqrt: Some(true),
                prec_div: Some(true),
                fmad: Some(false),
                use_fast_math: Some(false),
                options: vec![
                    format!("--gpu-architecture=compute_{arch}"),
                    "--std=c++14".into(),
                ],
                ..Default::default()
            },
        )
        .map_err(|e| backend("NVRTC kernel compilation failed", e))?;
        let module = context
            .load_module(ptx)
            .map_err(|e| backend("PTX loading failed (check driver/PTX compatibility)", e))?;
        let mut functions = HashMap::with_capacity(20);
        for name in [
            "fill",
            "axpby",
            "threshold",
            "normalize",
            "multiply",
            "pad_crop",
            "axis_gather",
            "expand_full",
            "pyramid_split",
            "pyramid_join",
            "tile_input",
            "tile_scatter",
            "tile_axpby",
            "radix_init",
            "radix_clear",
            "radix_hist",
            "radix_choose",
            "radix_finish",
            "abs_deviation",
            "sym4",
        ] {
            functions.insert(
                name,
                module
                    .load_function(name)
                    .map_err(|e| backend("kernel loading", e))?,
            );
        }
        // Buffers remain owned by their allocating Device and its single stream.
        // Cross-Device reads explicitly synchronize the producing stream first.
        unsafe {
            context.disable_event_tracking();
        }
        Ok(Arc::new(Self {
            context,
            _module: module,
            functions,
            numerical_identity,
        }))
    }
}
pub(super) struct Device {
    pub context: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    compiled: Arc<CompiledDevice>,
    pub budget: usize,
    pub allocated: AtomicUsize,
    pub lock: Mutex<()>,
    pub width: usize,
    pub ordinal: usize,
}
impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaDevice")
            .field("ordinal", &self.ordinal)
            .field("budget", &self.budget)
            .finish()
    }
}
impl Device {
    pub fn new<T: Real>(execution: &ExecutionOptions) -> Result<Arc<Self>> {
        let ordinal = match execution.backend {
            Backend::Cuda(n) => n,
            _ => {
                return Err(Error::InvalidConfig(
                    "CUDA executor requires an explicit cuda:N backend".into(),
                ));
            }
        };
        i32::try_from(ordinal).map_err(|_| {
            Error::InvalidConfig("CUDA device ordinal exceeds signed driver limits".into())
        })?;
        let creation = std::panic::catch_unwind(|| -> Result<Arc<Self>> {
            let compiled = CompiledDevice::cached::<T>(ordinal)?;
            let context = compiled.context.clone();
            context
                .bind_to_thread()
                .map_err(|e| backend("context binding", e))?;
            let stream = context
                .new_stream()
                .map_err(|e| backend("stream creation", e))?;
            // Raw cuFFT and kernel launches use this Device's retained stream.
            // Never cache a caller's limit or the free-memory observation.
            let (free, _) = cudarc::driver::result::mem_get_info()
                .map_err(|e| backend("free memory query", e))?;
            let budget = execution
                .gpu_memory_limit_bytes
                .unwrap_or(free / 5 * 4)
                .min(free);
            Ok(Arc::new(Self {
                context,
                stream,
                compiled,
                budget,
                allocated: AtomicUsize::new(0),
                lock: Mutex::new(()),
                width: std::mem::size_of::<T>(),
                ordinal,
            }))
        });
        creation.unwrap_or_else(|_| Err(loader_failure()))
    }
    pub fn numerical_identity(&self) -> String {
        self.compiled.numerical_identity.clone()
    }
    pub fn guard(&self) -> Result<std::sync::MutexGuard<'_, ()>> {
        let guard = self
            .lock
            .lock()
            .map_err(|_| backend("execution context", "lock poisoned"))?;
        self.context
            .bind_to_thread()
            .map_err(|e| backend("context binding", e))?;
        Ok(guard)
    }
    pub fn check(&self, additional: usize, context: &str) -> Result<()> {
        let required = add(self.allocated.load(Ordering::Acquire), additional)?;
        if required > self.budget {
            Err(memory(required, self.budget, context))
        } else {
            Ok(())
        }
    }
    pub fn alloc(self: &Arc<Self>, n: usize) -> Result<Buffer> {
        let mut current = self.allocated.load(Ordering::Acquire);
        loop {
            let required = add(current, n)?;
            if required > self.budget {
                return Err(memory(required, self.budget, "allocation preflight"));
            }
            match self.allocated.compare_exchange_weak(
                current,
                required,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => current = actual,
            }
        }
        match self.stream.alloc_zeros::<u8>(n) {
            Ok(data) => Ok(Buffer {
                data,
                device: self.clone(),
                len: n,
            }),
            Err(e) => {
                self.allocated.fetch_sub(n, Ordering::AcqRel);
                Err(memory(
                    add(current, n)?,
                    self.budget,
                    &format!("device allocation failed: {e}"),
                ))
            }
        }
    }
    pub fn upload(self: &Arc<Self>, data: &[u8]) -> Result<Buffer> {
        let mut b = self.alloc(data.len())?;
        self.stream
            .memcpy_htod(data, &mut b.data)
            .map_err(|e| backend("input upload", e))?;
        Ok(b)
    }
    pub fn dimensions(self: &Arc<Self>, shape: &[usize]) -> Result<Buffer> {
        let v: Vec<u64> = shape.iter().map(|&x| x as u64).collect();
        self.upload(as_bytes(&v))
    }
    pub fn launch(&self, name: &'static str, n: usize, args: &[Arg]) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.context
            .bind_to_thread()
            .map_err(|e| backend("context binding", e))?;
        let mut pointers = [std::ptr::null_mut(); 24];
        if args.len() > pointers.len() {
            return Err(backend("kernel dispatch", "too many kernel arguments"));
        }
        for (i, arg) in args.iter().enumerate() {
            pointers[i] = match arg {
                Arg::U(v) => (v as *const u64).cast_mut().cast(),
                Arg::F(v) => (v as *const f64).cast_mut().cast(),
            };
        }
        let function = self
            .compiled
            .functions
            .get(name)
            .ok_or_else(|| backend("kernel dispatch", name))?;
        unsafe {
            cudarc::driver::result::launch_kernel(
                function.cu_function(),
                (n.div_ceil(256).min(65535) as u32, 1, 1),
                (256, 1, 1),
                0,
                self.stream.cu_stream(),
                &mut pointers[..args.len()],
            )
        }
        .map_err(|e| backend("kernel execution", e))
    }
    pub fn sync(&self) -> Result<()> {
        self.stream
            .synchronize()
            .map_err(|e| backend("stream execution/synchronization", e))
    }
}

pub(super) struct Buffer {
    pub data: CudaSlice<u8>,
    pub device: Arc<Device>,
    pub len: usize,
}
impl Buffer {
    pub fn ptr(&self) -> u64 {
        self.data.device_ptr(&self.device.stream).0
    }
    pub fn copy(&self) -> Result<Self> {
        let mut result = self.device.alloc(self.len)?;
        self.device
            .stream
            .memcpy_dtod(&self.data, &mut result.data)
            .map_err(|e| backend("resident copy", e))?;
        Ok(result)
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        let _ = self.device.context.bind_to_thread();
        self.device.allocated.fetch_sub(self.len, Ordering::AcqRel);
    }
}
/// Types whose initialized values contain no padding or uninitialized bytes.
///
/// # Safety
/// Every byte in a value must be initialized and readable; implementations must
/// have no padding. Keep this backend-private contract restricted to CUDA wire
/// representations, not arbitrary Copy types.
pub(super) unsafe trait PaddingFree: Copy {}
// SAFETY: Real is sealed to the padding-free IEEE f32/f64 representations.
unsafe impl<T: Real> PaddingFree for T {}
// SAFETY: integers have no padding; every bit pattern is initialized value data.
unsafe impl PaddingFree for u8 {}
unsafe impl PaddingFree for u64 {}
// SAFETY: num_complex::Complex is repr(C) with two identical Real components;
// their size equals their alignment, so neither field nor trailing padding exists.
unsafe impl<T: Real> PaddingFree for Complex<T> {}
pub(super) fn as_bytes<T: PaddingFree>(values: &[T]) -> &[u8] {
    // SAFETY: PaddingFree guarantees every byte in the borrowed slice is readable;
    // the byte view retains its input lifetime and does not permit mutation.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

/// An owned C-order resident array, retaining its CUDA context and stream.
/// Host transfer happens only through explicit `to_host`/Fourier extraction.
pub struct CudaArray<T: Real> {
    pub(super) buffer: Buffer,
    pub(super) shape: Vec<usize>,
    pub(super) complex: bool,
    pub(super) marker: PhantomData<T>,
}
impl<T: Real> std::fmt::Debug for CudaArray<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaArray")
            .field("shape", &self.shape)
            .field("complex", &self.complex)
            .field("device", &self.buffer.device.ordinal)
            .finish()
    }
}
impl<T: Real> CudaArray<T> {
    pub(super) fn zeros(device: &Arc<Device>, shape: &[usize], complex: bool) -> Result<Self> {
        Ok(Self {
            buffer: device.alloc(bytes(
                product(shape)?,
                std::mem::size_of::<T>() * if complex { 2 } else { 1 },
            )?)?,
            shape: shape.to_vec(),
            complex,
            marker: PhantomData,
        })
    }
    pub(super) fn upload(device: &Arc<Device>, input: ArrayViewD<T>) -> Result<Self> {
        if input.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput(
                "CUDA input contains nonfinite samples".into(),
            ));
        }
        let buffer = if let Some(values) = input.as_slice() {
            device.upload(as_bytes(values))?
        } else {
            let mut values = crate::shape::reserve(input.len(), "CUDA logical input staging")?;
            values.extend(input.iter().copied());
            device.upload(as_bytes(&values))?
        };
        Ok(Self {
            buffer,
            shape: input.shape().to_vec(),
            complex: false,
            marker: PhantomData,
        })
    }
    pub(super) fn upload_complex(
        device: &Arc<Device>,
        input: ArrayViewD<Complex<T>>,
    ) -> Result<Self> {
        if input.iter().any(|x| !x.re.is_finite() || !x.im.is_finite()) {
            return Err(Error::InvalidInput(
                "CUDA complex input contains nonfinite samples".into(),
            ));
        }
        let buffer = if let Some(values) = input.as_slice() {
            device.upload(as_bytes(values))?
        } else {
            let mut values = crate::shape::reserve(input.len(), "CUDA logical complex staging")?;
            values.extend(input.iter().copied());
            device.upload(as_bytes(&values))?
        };
        Ok(Self {
            buffer,
            shape: input.shape().to_vec(),
            complex: true,
            marker: PhantomData,
        })
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub(super) fn n(&self) -> Result<usize> {
        product(&self.shape)
    }
    pub(super) fn ptr(&self) -> u64 {
        self.buffer.ptr()
    }
    pub(super) fn deep_copy(&self) -> Result<Self> {
        Ok(Self {
            buffer: self.buffer.copy()?,
            shape: self.shape.clone(),
            complex: self.complex,
            marker: PhantomData,
        })
    }
    pub fn copy(&self) -> Result<Self> {
        let _guard = self.buffer.device.guard()?;
        self.deep_copy()
    }
    pub fn to_host(&self) -> Result<ArrayD<T>> {
        if self.complex {
            return Err(Error::InvalidInput(
                "complex device array requires Fourier extraction".into(),
            ));
        }
        let _guard = self.buffer.device.guard()?;
        let mut v = crate::shape::reserve(self.n()?, "explicit CUDA array extraction")?;
        v.resize(self.n()?, T::zero());
        let dst =
            unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), self.buffer.len) };
        self.buffer
            .device
            .stream
            .memcpy_dtoh(&self.buffer.data, dst)
            .map_err(|e| backend("explicit extraction", e))?;
        ArrayD::from_shape_vec(IxDyn(&self.shape), v)
            .map_err(|e| Error::InvalidInput(e.to_string()))
    }
    pub fn to_host_complex(&self) -> Result<ArrayD<Complex<T>>> {
        if !self.complex {
            return Err(Error::InvalidInput(
                "spatial array is not a Fourier array".into(),
            ));
        }
        let _guard = self.buffer.device.guard()?;
        let mut v = crate::shape::reserve(self.n()?, "explicit CUDA Fourier extraction")?;
        v.resize(self.n()?, Complex::new(T::zero(), T::zero()));
        let dst =
            unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), self.buffer.len) };
        self.buffer
            .device
            .stream
            .memcpy_dtoh(&self.buffer.data, dst)
            .map_err(|e| backend("explicit Fourier extraction", e))?;
        ArrayD::from_shape_vec(IxDyn(&self.shape), v)
            .map_err(|e| Error::InvalidInput(e.to_string()))
    }
    pub(super) fn fill_inplace(&self, value: T) -> Result<()> {
        self.buffer.device.launch(
            "fill",
            self.buffer.len / self.buffer.device.width,
            &[
                Arg::U(self.ptr()),
                Arg::U((self.buffer.len / self.buffer.device.width) as u64),
                Arg::F(value.to_f64().unwrap()),
            ],
        )
    }
    pub fn filled_like(&self, value: T) -> Result<Self> {
        if !value.is_finite() {
            return Err(Error::InvalidInput(
                "coefficient fill must be finite".into(),
            ));
        }
        let _guard = self.buffer.device.guard()?;
        let out = Self::zeros(&self.buffer.device, &self.shape, self.complex)?;
        out.fill_inplace(value)?;
        Ok(out)
    }
    pub fn axpby(&self, other: &Self, alpha: T, beta: T) -> Result<Self> {
        if !Arc::ptr_eq(&self.buffer.device, &other.buffer.device) {
            other.buffer.device.sync()?;
        }
        let _guard = self.buffer.device.guard()?;
        self.axpby_unlocked(other, alpha, beta)
    }
    pub(super) fn axpby_unlocked(&self, other: &Self, alpha: T, beta: T) -> Result<Self> {
        if self.shape != other.shape
            || self.complex != other.complex
            || self.buffer.device.ordinal != other.buffer.device.ordinal
        {
            return Err(Error::Metadata(
                "CUDA coefficient arrays must share shape, precision, and device".into(),
            ));
        }
        if !alpha.is_finite() || !beta.is_finite() {
            return Err(Error::InvalidInput(
                "coefficient weights must be finite".into(),
            ));
        }
        let out = Self::zeros(&self.buffer.device, &self.shape, self.complex)?;
        let n = self.buffer.len / self.buffer.device.width;
        self.buffer.device.launch(
            "axpby",
            n,
            &[
                Arg::U(self.ptr()),
                Arg::U(other.ptr()),
                Arg::U(out.ptr()),
                Arg::U(n as u64),
                Arg::F(alpha.to_f64().unwrap()),
                Arg::F(beta.to_f64().unwrap()),
            ],
        )?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn supported_byte_representations() {
        assert_eq!(as_bytes(&[7u8]), &[7]);
        assert_eq!(as_bytes(&[7u64]), &7u64.to_ne_bytes());
        assert_eq!(as_bytes(&[1.25f32]), &1.25f32.to_ne_bytes());
        assert_eq!(as_bytes(&[1.25f64]), &1.25f64.to_ne_bytes());
        assert_eq!(
            as_bytes(&[Complex::new(1.25f32, -2.5)]),
            as_bytes(&[1.25f32, -2.5])
        );
        assert_eq!(
            as_bytes(&[Complex::new(1.25f64, -2.5)]),
            as_bytes(&[1.25f64, -2.5])
        );
    }

    fn cached_device_contract<T: Real>() -> Arc<CompiledDevice> {
        let mut execution = ExecutionOptions {
            backend: Backend::Cuda(0),
            gpu_memory_limit_bytes: Some(4096),
            ..Default::default()
        };
        let first = Device::new::<T>(&execution).unwrap();
        execution.gpu_memory_limit_bytes = Some(2048);
        let second = Device::new::<T>(&execution).unwrap();
        assert!(Arc::ptr_eq(&first.compiled, &second.compiled));
        assert!(Arc::ptr_eq(&first.context, &second.context));
        assert!(!Arc::ptr_eq(&first.stream, &second.stream));
        assert!(!std::ptr::eq(&first.lock, &second.lock));
        assert_eq!(first.budget, 4096);
        assert_eq!(second.budget, 2048);
        let allocation = first.alloc(1024).unwrap();
        assert_eq!(first.allocated.load(Ordering::Acquire), 1024);
        assert_eq!(second.allocated.load(Ordering::Acquire), 0);
        assert!(matches!(second.alloc(2049), Err(Error::Memory { .. })));
        drop(allocation);
        assert_eq!(first.allocated.load(Ordering::Acquire), 0);
        let a = {
            let _guard = first.guard().unwrap();
            let a = CudaArray::<T>::zeros(&first, &[4], false).unwrap();
            a.fill_inplace(T::one()).unwrap();
            a
        };
        let b = {
            let _guard = second.guard().unwrap();
            let b = CudaArray::<T>::zeros(&second, &[4], false).unwrap();
            b.fill_inplace(T::zero()).unwrap();
            b
        };
        assert!(a.to_host().unwrap().iter().all(|&x| x == T::one()));
        assert!(b.to_host().unwrap().iter().all(|&x| x == T::zero()));
        first.compiled.clone()
    }

    #[test]
    #[ignore = "requires real NVIDIA device; shared compilation with independent streams and budgets"]
    fn compiled_resources_keep_execution_state_separate() {
        let single = cached_device_contract::<f32>();
        let double = cached_device_contract::<f64>();
        assert!(!Arc::ptr_eq(&single, &double));
        assert!(Arc::ptr_eq(
            &single,
            &CompiledDevice::cached::<f32>(0).unwrap()
        ));
        assert!(Arc::ptr_eq(
            &double,
            &CompiledDevice::cached::<f64>(0).unwrap()
        ));
        assert_ne!(single.numerical_identity, double.numerical_identity);
    }
}
