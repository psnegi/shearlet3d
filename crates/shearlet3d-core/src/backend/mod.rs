//! Optional execution backends. CUDA libraries are opened only on explicit CUDA use.
#[cfg(cuda_backend)]
pub mod cuda;
