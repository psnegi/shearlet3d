use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::{fmt, str::FromStr};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FilterKind {
    #[default]
    Weighted,
    Inclusive,
    Characteristic,
}
impl fmt::Display for FilterKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Weighted => "weighted",
            Self::Inclusive => "inclusive",
            Self::Characteristic => "characteristic",
        })
    }
}
impl FromStr for FilterKind {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "weighted" => Ok(Self::Weighted),
            "inclusive" => Ok(Self::Inclusive),
            "characteristic" => Ok(Self::Characteristic),
            _ => Err(Error::InvalidConfig(format!(
                "unknown filter kind {s:?}; expected weighted, inclusive, or characteristic"
            ))),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Backend {
    #[default]
    Cpu,
    Cuda(usize),
}
impl fmt::Display for Backend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Cuda(index) => write!(f, "cuda:{index}"),
        }
    }
}
impl FromStr for Backend {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        if s == "cpu" {
            return Ok(Self::Cpu);
        }
        if let Some(index) = s.strip_prefix("cuda:") {
            return index
                .parse()
                .map(Self::Cuda)
                .map_err(|_| Error::InvalidConfig(format!("invalid CUDA device {s:?}")));
        }
        Err(Error::InvalidConfig(format!(
            "unknown backend {s:?}; expected cpu or cuda:N"
        )))
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TransformOptions {
    pub levels: usize,
    /// Finest first; each entry is [l2_count, l1_count].
    pub directions: Vec<[usize; 2]>,
    pub filter_sizes: Vec<usize>,
    pub filter_kind: FilterKind,
    pub pyramid_mode: f64,
}
impl Default for TransformOptions {
    fn default() -> Self {
        Self {
            levels: 3,
            directions: vec![[8, 8], [6, 6], [4, 4]],
            filter_sizes: vec![24; 3],
            filter_kind: FilterKind::Weighted,
            pyramid_mode: 1.5,
        }
    }
}
impl TransformOptions {
    pub fn for_levels(levels: usize, filter_kind: FilterKind) -> Result<Self> {
        let counts: &[usize] = match (filter_kind, levels) {
            (_, 1) => &[8],
            (FilterKind::Characteristic, 2) => &[8, 4],
            (FilterKind::Characteristic, 3) => &[8, 4, 4],
            (_, 2) => &[8, 6],
            (_, 3) => &[8, 6, 4],
            (_, 4) => &[8, 8, 4, 4],
            _ => {
                return Err(Error::InvalidConfig(
                    "levels outside 1..=4 require explicit directions and filter sizes".into(),
                ));
            }
        };
        let support = match filter_kind {
            FilterKind::Weighted => 24,
            FilterKind::Inclusive => 25,
            FilterKind::Characteristic => 8,
        };
        Ok(Self {
            levels,
            directions: counts.iter().map(|&n| [n, n]).collect(),
            filter_sizes: vec![support; levels],
            filter_kind,
            pyramid_mode: 1.5,
        })
    }
    pub fn validate(&self) -> Result<()> {
        if self.levels == 0 {
            return Err(Error::InvalidConfig("levels must be positive".into()));
        }
        if self.directions.len() != self.levels || self.filter_sizes.len() != self.levels {
            return Err(Error::InvalidConfig(
                "directions and filter_sizes must each have exactly levels entries".into(),
            ));
        }
        if !matches!(self.pyramid_mode, 1.0 | 1.5 | 2.0) {
            return Err(Error::InvalidConfig(
                "pyramid_mode must be 1, 1.5, or 2".into(),
            ));
        }
        for (level, (&[l2, l1], &n)) in self.directions.iter().zip(&self.filter_sizes).enumerate() {
            if n < 2 {
                return Err(Error::InvalidConfig(format!(
                    "filter support at level {level} must be at least 2"
                )));
            }
            if self.filter_kind == FilterKind::Inclusive && n < 3 {
                return Err(Error::InvalidConfig(
                    "inclusive support must be at least 3".into(),
                ));
            }
            if self.filter_kind == FilterKind::Characteristic && n != 8 {
                return Err(Error::InvalidConfig(
                    "characteristic filters use support 8".into(),
                ));
            }
            let divisor = if self.filter_kind == FilterKind::Inclusive {
                n - 1
            } else {
                n
            };
            for d in [l2, l1] {
                let min = if self.filter_kind == FilterKind::Characteristic {
                    1
                } else {
                    2
                };
                if d < min || divisor % d != 0 {
                    return Err(Error::InvalidConfig(format!(
                        "level {level}: {self_kind} direction count {d} must be >= {min} and divide {divisor}",
                        self_kind = self.filter_kind
                    )));
                }
            }
            l2.checked_mul(l1)
                .and_then(|v| v.checked_mul(3))
                .ok_or_else(|| Error::Overflow("direction count".into()))?;
            n.checked_pow(3)
                .ok_or_else(|| Error::Overflow("filter support product".into()))?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionOptions {
    pub backend: Backend,
    pub threads: Option<usize>,
    pub memory_limit_bytes: Option<usize>,
    pub gpu_memory_limit_bytes: Option<usize>,
}
impl ExecutionOptions {
    pub fn validate(&self) -> Result<()> {
        if self.threads == Some(0) {
            return Err(Error::InvalidConfig("threads must be positive".into()));
        }
        if self.memory_limit_bytes == Some(0) || self.gpu_memory_limit_bytes == Some(0) {
            return Err(Error::InvalidConfig(
                "memory limits must be positive".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryEstimate {
    pub host_bytes: usize,
    pub device_bytes: usize,
    pub coefficient_bytes: usize,
    pub padded_shape: Vec<usize>,
    pub shape_ladder: Vec<Vec<usize>>,
}
