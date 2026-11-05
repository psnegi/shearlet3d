//! Optional execution backends. CUDA libraries are opened only on explicit CUDA use.
#[cfg(feature = "cuda")]
pub mod cuda;
