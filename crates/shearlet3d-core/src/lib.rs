//! Finite Cartesian-filter 3D shearlets with periodic spectral pyramids.
//! Axis order is [row, column, frame]; f64 is the default public precision.
#[cfg(cuda_backend)]
pub mod backend;
pub mod coefficients;
pub mod convolution;
pub mod denoise;
mod directional;
pub mod error;
pub mod fft;
pub mod filters;
pub mod geometry;
pub mod metrics;
pub mod noise;
pub mod numpy_io;
pub mod options;
pub mod plan;
pub mod pyramid;
pub mod scalar;
pub mod serialization;
pub mod shape;

pub use coefficients::{CoefficientStorage, Coefficients, DetailBlock, TransformMetadata};
pub use error::{Error, Result};
pub use noise::{Gain, NoiseCalibration};
pub use options::{Backend, ExecutionOptions, FilterKind, MemoryEstimate, TransformOptions};
pub use plan::ShearletPlan;
pub use scalar::Real;
