//! Checked numeric NPY/NPZ input. Header limits apply only to format metadata,
//! never to the volume size. Array storage and reusable decoding scratch are
//! checked against host availability and reserved fallibly after validation.
use crate::{
    Error, Result,
    error::{check_memory, effective_host_limit},
    shape::reserve,
};
use ndarray::{Array, Dimension, IxDyn, ShapeBuilder};
use ndarray_npy::{
    ReadableElement,
    npy::header::{Header, Layout},
};
use num_traits::FromPrimitive;
use std::io::{self, Cursor, Read, Seek, SeekFrom};
use zip::ZipArchive;

// A numeric header needs only a descriptor, order flag, and shape tuple. This
// also admits every v1 header, without trusting v2/v3's u32 allocation request.
const MAX_HEADER: usize = u16::MAX as usize;
const DECODE_BYTES: usize = 64 * 1024;
fn serial(e: impl std::fmt::Display) -> Error {
    Error::Serialization(e.to_string())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumericDtype {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
}
impl NumericDtype {
    fn parse(descriptor: &str) -> Result<Self> {
        Ok(match descriptor {
            "|u1" | "u1" | "B" => Self::U8,
            "|i1" | "i1" | "b" => Self::I8,
            "<u2" | ">u2" => Self::U16,
            "<i2" | ">i2" => Self::I16,
            "<u4" | ">u4" => Self::U32,
            "<i4" | ">i4" => Self::I32,
            "<u8" | ">u8" => Self::U64,
            "<i8" | ">i8" => Self::I64,
            "<f4" | ">f4" => Self::F32,
            "<f8" | ">f8" => Self::F64,
            _ => {
                return Err(serial(format!(
                    "unsupported numeric NPY dtype {descriptor:?}; object/complex/structured arrays are not real volumes"
                )));
            }
        })
    }
    fn bytes(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            _ => 8,
        }
    }
}

#[derive(Clone, Debug)]
pub struct NpyInfo {
    pub shape: Vec<usize>,
    pub dtype: NumericDtype,
    pub fortran_order: bool,
}
struct Parsed {
    header: Header,
    info: NpyInfo,
    count: usize,
    payload_bytes: u64,
}

// Keep the dependency's Python-literal parser out of deeply nested attacker
// input. This is only a lexical nesting guard, not a second literal parser.
fn guard_nesting(bytes: &[u8]) -> Result<()> {
    let (mut depth, mut quote, mut escaped) = (0usize, None, false);
    for &byte in bytes {
        if let Some(q) = quote {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == q {
                quote = None;
            }
        } else {
            match byte {
                b'\'' | b'"' => quote = Some(byte),
                b'(' | b'[' | b'{' => {
                    depth += 1;
                    if depth > 32 {
                        return Err(serial("NPY header nesting exceeds numeric format limit"));
                    }
                }
                b')' | b']' | b'}' => depth = depth.saturating_sub(1),
                _ => {}
            }
        }
    }
    Ok(())
}
fn header(reader: &mut impl Read, total: u64) -> Result<Parsed> {
    let mut prefix = [0u8; 12];
    reader.read_exact(&mut prefix[..8])?;
    if &prefix[..6] != b"\x93NUMPY" {
        return Err(serial("invalid NPY magic"));
    }
    let prefix_len = match (prefix[6], prefix[7]) {
        (1, 0) => 10,
        (2 | 3, 0) => 12,
        version => return Err(serial(format!("unsupported NPY version {version:?}"))),
    };
    reader.read_exact(&mut prefix[8..prefix_len])?;
    let length = if prefix_len == 10 {
        u16::from_le_bytes([prefix[8], prefix[9]]) as usize
    } else {
        u32::from_le_bytes(prefix[8..12].try_into().unwrap()) as usize
    };
    if length > MAX_HEADER {
        return Err(serial(
            "NPY header exceeds 65535-byte numeric metadata limit",
        ));
    }
    let header_bytes = (prefix_len + length) as u64;
    if header_bytes > total {
        return Err(serial("NPY header exceeds actual file/member size"));
    }
    let mut bytes = reserve(prefix_len + length, "NPY numeric header")?;
    bytes.extend_from_slice(&prefix[..prefix_len]);
    bytes.resize(prefix_len + length, 0);
    reader.read_exact(&mut bytes[prefix_len..])?;
    guard_nesting(&bytes[prefix_len..])?;
    let header = Header::from_reader(&mut Cursor::new(bytes)).map_err(serial)?;
    let descriptor = header
        .type_descriptor
        .as_string()
        .ok_or_else(|| serial("NPY dtype must be a real numeric descriptor"))?;
    let dtype = NumericDtype::parse(descriptor)?;
    // ndarray requires the product of nonzero axes, as well as storage bytes,
    // to fit isize even for arrays containing a zero-length axis.
    let nonzero = header
        .shape
        .iter()
        .try_fold(1usize, |n, &axis| n.checked_mul(axis.max(1)))
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| Error::Overflow("NPY shape product".into()))?;
    let count = if header.shape.contains(&0) {
        0
    } else {
        nonzero
    };
    let payload = count
        .checked_mul(dtype.bytes())
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| Error::Overflow("NPY payload byte count".into()))?;
    let payload_bytes = u64::try_from(payload).map_err(serial)?;
    if total.checked_sub(header_bytes) != Some(payload_bytes) {
        return Err(serial(format!(
            "NPY payload size does not match shape: expected {payload_bytes} bytes, file/member has {}",
            total - header_bytes
        )));
    }
    let info = NpyInfo {
        shape: header.shape.clone(),
        dtype,
        fortran_order: header.layout == Layout::Fortran,
    };
    Ok(Parsed {
        header,
        info,
        count,
        payload_bytes,
    })
}
fn validate<T: ReadableElement, D: Dimension>(
    parsed: &Parsed,
    expected: Option<&[usize]>,
) -> Result<()> {
    if let Some(rank) = D::NDIM {
        if parsed.info.shape.len() != rank {
            return Err(Error::Metadata(format!(
                "NPY rank {} does not match expected rank {rank}",
                parsed.info.shape.len()
            )));
        }
    }
    if expected.is_some_and(|shape| shape != parsed.info.shape.as_slice()) {
        return Err(Error::Metadata(format!(
            "NPY shape {:?} does not match expected shape {:?}",
            parsed.info.shape,
            expected.unwrap()
        )));
    }
    T::read_to_end_exact_vec(io::empty(), &parsed.header.type_descriptor, 0).map_err(serial)?;
    if std::mem::size_of::<T>() != parsed.info.dtype.bytes() {
        return Err(serial(
            "NPY element storage size differs from numeric dtype",
        ));
    }
    Ok(())
}
fn decode_scratch(parsed: &Parsed) -> Result<usize> {
    let payload = parsed.payload_bytes as usize;
    let scratch = payload.min(DECODE_BYTES);
    let required = payload
        .checked_add(scratch)
        .ok_or_else(|| Error::Overflow("NPY decode storage".into()))?;
    check_memory(
        required,
        effective_host_limit(None),
        "NPY numeric payload and decode scratch",
    )?;
    Ok(scratch)
}

fn decode_block<T: FromPrimitive>(
    values: &mut Vec<T>,
    bytes: &[u8],
    dtype: NumericDtype,
    big_endian: bool,
) -> Result<()> {
    // The dependency validates the descriptor against T before any payload is
    // decoded. Convert from the matching primitive, never through f64: doing
    // so would round large integers and can alter floating-point bit patterns.
    macro_rules! read_values {
        ($primitive:ty, $convert:ident) => {{
            if big_endian {
                read_values!($primitive, $convert, from_be_bytes);
            } else {
                read_values!($primitive, $convert, from_le_bytes);
            }
        }};
        ($primitive:ty, $convert:ident, $endian:ident) => {{
            for sample in bytes.chunks_exact(std::mem::size_of::<$primitive>()) {
                let value = <$primitive>::$endian(sample.try_into().unwrap());
                values.push(T::$convert(value).ok_or_else(|| {
                    serial("numeric NPY sample cannot be represented by the requested type")
                })?);
            }
        }};
    }
    match dtype {
        NumericDtype::U8 => read_values!(u8, from_u8),
        NumericDtype::I8 => read_values!(i8, from_i8),
        NumericDtype::U16 => read_values!(u16, from_u16),
        NumericDtype::I16 => read_values!(i16, from_i16),
        NumericDtype::U32 => read_values!(u32, from_u32),
        NumericDtype::I32 => read_values!(i32, from_i32),
        NumericDtype::U64 => read_values!(u64, from_u64),
        NumericDtype::I64 => read_values!(i64, from_i64),
        NumericDtype::F32 => read_values!(f32, from_f32),
        NumericDtype::F64 => read_values!(f64, from_f64),
    }
    Ok(())
}

fn decode<T: ReadableElement + FromPrimitive, D: Dimension>(
    reader: &mut impl Read,
    parsed: Parsed,
) -> Result<Array<T, D>> {
    let scratch = decode_scratch(&parsed)?;
    let mut values = reserve(parsed.count, "NPY numeric output")?;
    let mut block = reserve(scratch, "NPY decode scratch")?;
    block.resize(scratch, 0u8);
    let width = parsed.info.dtype.bytes();
    let big_endian = parsed
        .header
        .type_descriptor
        .as_string()
        .unwrap()
        .starts_with('>');
    while values.len() < parsed.count {
        let bytes = block.len().min((parsed.count - values.len()) * width);
        reader.read_exact(&mut block[..bytes])?;
        decode_block(&mut values, &block[..bytes], parsed.info.dtype, big_endian)?;
    }
    let mut extra = [0u8; 1];
    if reader.read(&mut extra)? != 0 {
        return Err(serial("extra bytes after NPY payload"));
    }
    Array::from_shape_vec(
        IxDyn(&parsed.info.shape).set_f(parsed.info.fortran_order),
        values,
    )
    .map_err(serial)?
    .into_dimensionality::<D>()
    .map_err(serial)
}

pub struct NpyReader<R> {
    reader: R,
    parsed: Parsed,
}
impl<R: Read + Seek> NpyReader<R> {
    pub fn new(mut reader: R) -> Result<Self> {
        let start = reader.stream_position()?;
        let total = reader
            .seek(SeekFrom::End(0))?
            .checked_sub(start)
            .ok_or_else(|| serial("invalid NPY stream position"))?;
        reader.seek(SeekFrom::Start(start))?;
        let parsed = header(&mut reader, total)?;
        Ok(Self { reader, parsed })
    }
    pub fn info(&self) -> &NpyInfo {
        &self.parsed.info
    }
    pub fn read_array<T: ReadableElement + FromPrimitive, D: Dimension>(
        mut self,
        expected: Option<&[usize]>,
    ) -> Result<Array<T, D>> {
        validate::<T, D>(&self.parsed, expected)?;
        decode(&mut self.reader, self.parsed)
    }
}

pub struct NpzReader<R: Read + Seek> {
    archive: ZipArchive<R>,
}
impl<R: Read + Seek> NpzReader<R> {
    pub fn new(reader: R) -> Result<Self> {
        Ok(Self {
            archive: ZipArchive::new(reader).map_err(serial)?,
        })
    }
    pub fn names(&self) -> Result<Vec<String>> {
        self.archive
            .file_names()
            .map(|name| {
                let name = name.map_err(serial)?;
                Ok(name.strip_suffix(".npy").unwrap_or(&name).to_owned())
            })
            .collect()
    }
    fn member(&mut self, key: &str) -> Result<zip::read::ZipFile<'_, R>> {
        let exact = self
            .archive
            .file_names()
            .any(|name| name.is_ok_and(|name| name == key));
        let name = if exact {
            key.to_owned()
        } else {
            format!("{key}.npy")
        };
        self.archive.by_name(&name).map_err(serial)
    }
    pub fn info(&mut self, key: &str) -> Result<NpyInfo> {
        let mut member = self.member(key)?;
        let size = member.size();
        Ok(header(&mut member, size)?.info)
    }
    pub fn validate_array<T: ReadableElement, D: Dimension>(
        &mut self,
        key: &str,
        expected: Option<&[usize]>,
    ) -> Result<()> {
        let mut member = self.member(key)?;
        let size = member.size();
        let parsed = header(&mut member, size)?;
        validate::<T, D>(&parsed, expected)
    }
    pub fn read_array<T: ReadableElement + FromPrimitive, D: Dimension>(
        &mut self,
        key: &str,
        expected: Option<&[usize]>,
    ) -> Result<Array<T, D>> {
        {
            let mut member = self.member(key)?;
            let size = member.size();
            let parsed = header(&mut member, size)?;
            validate::<T, D>(&parsed, expected)?;
            decode_scratch(&parsed)?;
            // ZIP sizes are attacker-controlled too: check actual decompressed
            // length and CRC with a fixed-size buffer before bulk reservation.
            let actual = io::copy(&mut member, &mut io::sink())?;
            if actual != parsed.payload_bytes {
                return Err(serial("actual NPZ payload length differs from member size"));
            }
        }
        let mut member = self.member(key)?;
        let size = member.size();
        let parsed = header(&mut member, size)?;
        validate::<T, D>(&parsed, expected)?;
        decode(&mut member, parsed)
    }
}
