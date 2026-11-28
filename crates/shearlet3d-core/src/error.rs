//! Errors preserve input, allocation, backend, and I/O distinctions at API boundaries.
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("invalid input: {0}")]
    InvalidInput(String),
    #[error("invalid configuration: {0}")]
    InvalidConfig(String),
    #[error("metadata mismatch: {0}")]
    Metadata(String),
    #[error("{context}: requires {required} bytes, available/configured {available} bytes")]
    Memory {
        required: usize,
        available: usize,
        context: String,
    },
    #[error("size overflow: {0}")]
    Overflow(String),
    #[error("backend failure: {0}")]
    Backend(String),
    #[error("calibration cache error: {0}")]
    Cache(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("serialization error: {0}")]
    Serialization(String),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl From<ndarray::ShapeError> for Error {
    fn from(error: ndarray::ShapeError) -> Self {
        Self::InvalidInput(error.to_string())
    }
}
impl From<serde_json::Error> for Error {
    fn from(error: serde_json::Error) -> Self {
        Self::Serialization(error.to_string())
    }
}

pub fn checked_product(shape: &[usize]) -> Result<usize> {
    if shape.is_empty() || shape.contains(&0) {
        return Err(Error::InvalidInput(
            "shape must have positive rank and nonzero axes".into(),
        ));
    }
    shape.iter().try_fold(1usize, |n, &axis| {
        n.checked_mul(axis)
            .ok_or_else(|| Error::Overflow("shape product".into()))
    })
}

pub fn checked_bytes(samples: usize, element_bytes: usize) -> Result<usize> {
    samples
        .checked_mul(element_bytes)
        .ok_or_else(|| Error::Overflow("byte count".into()))
}

pub fn check_memory(required: usize, available: Option<usize>, context: &str) -> Result<()> {
    if let Some(available) = available {
        if required > available {
            return Err(Error::Memory {
                required,
                available,
                context: context.into(),
            });
        }
    }
    Ok(())
}

/// Linux availability and cgroup limits are conservative preflight bounds, not allocation guarantees.
pub fn effective_host_limit(configured: Option<usize>) -> Option<usize> {
    let system = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            text.lines().find_map(|line| {
                line.strip_prefix("MemAvailable:")
                    .and_then(|s| s.split_whitespace().next())
                    .and_then(|s| s.parse::<usize>().ok())
                    .and_then(|kb| kb.checked_mul(1024))
            })
        });
    let cgroup = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
        .ok()
        .and_then(|max| max.trim().parse::<usize>().ok())
        .and_then(|max| {
            std::fs::read_to_string("/sys/fs/cgroup/memory.current")
                .ok()
                .and_then(|current| current.trim().parse::<usize>().ok())
                .map(|current| max.saturating_sub(current))
        });
    [configured, system, cgroup].into_iter().flatten().min()
}
