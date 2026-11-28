//! Checked shape alignment and high-end terminal-sample padding.
use crate::error::{Error, Result, checked_bytes, checked_product};
use ndarray::{ArrayD, ArrayViewD, IxDyn};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShapePlan {
    pub original_shape: Vec<usize>,
    pub padded_shape: Vec<usize>,
    pub padding: Vec<usize>,
    pub shape_ladder: Vec<Vec<usize>>,
    pub lattice: usize,
}

pub(crate) fn validate_mode(mode: f64) -> Result<()> {
    if mode != 1.0 && mode != 1.5 && mode != 2.0 {
        return Err(Error::InvalidConfig(
            "pyramid mode must be 1, 1.5, or 2".into(),
        ));
    }
    Ok(())
}

impl ShapePlan {
    pub fn new(shape: &[usize], levels: usize, mode: f64) -> Result<Self> {
        checked_product(shape)?;
        validate_mode(mode)?;
        let exponent = levels
            .checked_add(usize::from(mode == 2.0))
            .ok_or_else(|| Error::Overflow("padding lattice exponent".into()))?;
        let exponent = u32::try_from(exponent)
            .map_err(|_| Error::Overflow("padding lattice exponent".into()))?;
        let power = 1usize
            .checked_shl(exponent)
            .ok_or_else(|| Error::Overflow("padding lattice".into()))?;
        let lattice = power
            .checked_mul(if mode == 1.5 { 3 } else { 1 })
            .ok_or_else(|| Error::Overflow("padding lattice".into()))?;
        let mut padding = Vec::with_capacity(shape.len());
        let mut padded_shape = Vec::with_capacity(shape.len());
        for &n in shape {
            let p = (lattice - n % lattice) % lattice;
            padding.push(p);
            padded_shape.push(
                n.checked_add(p)
                    .ok_or_else(|| Error::Overflow("padded axis".into()))?,
            );
        }
        checked_product(&padded_shape)?;
        let mut shape_ladder = Vec::with_capacity(
            levels
                .checked_add(1)
                .ok_or_else(|| Error::Overflow("shape ladder length".into()))?,
        );
        shape_ladder.push(padded_shape.clone());
        for level in 0..levels {
            let previous = &shape_ladder[level];
            let mut next = Vec::with_capacity(shape.len());
            for &n in previous {
                let m = if mode == 1.0 && level == 0 {
                    n
                } else if mode == 1.5 && level == 0 {
                    if n % 3 != 0 {
                        return Err(Error::InvalidConfig(
                            "nonintegral rational lowpass shape".into(),
                        ));
                    }
                    (n / 3)
                        .checked_mul(2)
                        .ok_or_else(|| Error::Overflow("rational lowpass shape".into()))?
                } else {
                    if n % 2 != 0 {
                        return Err(Error::InvalidConfig("nonintegral lowpass shape".into()));
                    }
                    n / 2
                };
                if m == 0 {
                    return Err(Error::InvalidConfig("empty lowpass axis".into()));
                }
                next.push(m);
            }
            checked_product(&next)?;
            shape_ladder.push(next);
        }
        Ok(Self {
            original_shape: shape.to_vec(),
            padded_shape,
            padding,
            shape_ladder,
            lattice,
        })
    }

    pub fn pad_terminal<T: Clone>(&self, input: ArrayViewD<'_, T>) -> Result<ArrayD<T>> {
        pad_terminal(input, &self.padded_shape)
    }

    pub fn crop<T: Clone>(&self, input: ArrayViewD<'_, T>) -> Result<ArrayD<T>> {
        if input.shape() != self.padded_shape {
            return Err(Error::Metadata(
                "final padded shape differs from shape plan".into(),
            ));
        }
        crop(input, &self.original_shape)
    }
}

/// Reserve fallibly, including the addressability bound required by ndarray.
pub(crate) fn reserve<T>(count: usize, context: &str) -> Result<Vec<T>> {
    let bytes = checked_bytes(count, std::mem::size_of::<T>())?;
    if bytes > isize::MAX as usize {
        return Err(Error::Overflow(format!(
            "{context} exceeds addressable allocation"
        )));
    }
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| Error::Memory {
        required: bytes,
        available: 0,
        context: context.into(),
    })?;
    Ok(values)
}

pub(crate) fn filled<T: Clone>(shape: &[usize], value: T, context: &str) -> Result<ArrayD<T>> {
    let count = checked_product(shape)?;
    let mut data = reserve(count, context)?;
    data.resize(count, value);
    Ok(ArrayD::from_shape_vec(IxDyn(shape), data)?)
}

pub fn pad_terminal<T: Clone>(
    input: ArrayViewD<'_, T>,
    padded_shape: &[usize],
) -> Result<ArrayD<T>> {
    checked_product(input.shape())?;
    let count = checked_product(padded_shape)?;
    if input.ndim() != padded_shape.len()
        || input.shape().iter().zip(padded_shape).any(|(&n, &m)| n > m)
    {
        return Err(Error::InvalidInput(
            "terminal padding requires equal rank and nondecreasing axes".into(),
        ));
    }
    let mut values = reserve(count, "terminal padding")?;
    let mut source = vec![0; padded_shape.len()];
    for index in ndarray::indices(IxDyn(padded_shape)) {
        for axis in 0..source.len() {
            source[axis] = index[axis].min(input.shape()[axis] - 1);
        }
        values.push(input[IxDyn(&source)].clone());
    }
    Ok(ArrayD::from_shape_vec(IxDyn(padded_shape), values)?)
}

pub fn crop<T: Clone>(input: ArrayViewD<'_, T>, original_shape: &[usize]) -> Result<ArrayD<T>> {
    let count = checked_product(original_shape)?;
    if input.ndim() != original_shape.len()
        || input
            .shape()
            .iter()
            .zip(original_shape)
            .any(|(&n, &m)| m > n)
    {
        return Err(Error::InvalidInput(
            "crop requires equal rank and contained axes".into(),
        ));
    }
    let mut values = reserve(count, "final spatial crop")?;
    for index in ndarray::indices(IxDyn(original_shape)) {
        values.push(input[index].clone());
    }
    Ok(ArrayD::from_shape_vec(IxDyn(original_shape), values)?)
}
