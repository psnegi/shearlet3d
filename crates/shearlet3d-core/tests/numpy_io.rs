use ndarray::{Array1, Array3, Ix1, Ix2, Ix3};
use ndarray_npy::WriteNpyExt;
use shearlet3d_core::{
    Error, TransformMetadata, TransformOptions,
    noise::CALIBRATION_REVISION,
    numpy_io::{NpyReader, NpzReader},
    serialization,
};
use std::{
    io::{self, Cursor, Read, Seek, SeekFrom, Write},
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};
use zip::{ZipWriter, write::SimpleFileOptions};

static ID: AtomicU64 = AtomicU64::new(0);
struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "shearlet3d-numpy-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn npy(descriptor: &str, shape: &str, payload: &[u8]) -> Vec<u8> {
    npy_order(descriptor, shape, false, payload)
}
fn npy_order(descriptor: &str, shape: &str, fortran: bool, payload: &[u8]) -> Vec<u8> {
    let order = if fortran { "True" } else { "False" };
    let mut dict =
        format!("{{'descr': '{descriptor}', 'fortran_order': {order}, 'shape': {shape}, }}");
    while (10 + dict.len() + 1) % 64 != 0 {
        dict.push(' ');
    }
    dict.push('\n');
    let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
    bytes.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    bytes.extend_from_slice(dict.as_bytes());
    bytes.extend_from_slice(payload);
    bytes
}
fn archive(entries: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut writer = ZipWriter::new(Cursor::new(Vec::new()));
    for (name, bytes) in entries {
        writer
            .start_file(
                *name,
                SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored),
            )
            .unwrap();
        writer.write_all(bytes).unwrap();
    }
    writer.finish().unwrap().into_inner()
}
fn metadata(kind: &str) -> Vec<u8> {
    let options = TransformOptions {
        levels: 1,
        directions: vec![[2, 2]],
        filter_sizes: vec![4],
        ..TransformOptions::default()
    };
    let transform = TransformMetadata::new::<f64>([3, 5, 2], options, "cpu".into()).unwrap();
    let value = if kind == "coefficients" {
        serde_json::json!({"kind":kind,"transform":transform,"origin_backend":"cpu"})
    } else {
        serde_json::json!({"kind":kind,"transform":transform,"noise_hash":"unknown-historical","origin":"unknown-historical","seed":null,"stream":null,"algorithm_revision":CALIBRATION_REVISION,"generator":"unknown-historical"})
    };
    let mut bytes = Vec::new();
    Array1::from(serde_json::to_vec(&value).unwrap())
        .write_npy(&mut bytes)
        .unwrap();
    bytes
}

#[test]
fn tiny_huge_count_headers_return_errors_for_arrays_and_metadata() {
    let temp = Scratch::new();
    for (descriptor, shape) in [
        ("<f8", "(72057594037927936, 1, 1)"),
        ("|u1", "(1152921504606846976,)"),
    ] {
        let bytes = npy(descriptor, shape, &[]);
        assert!(NpyReader::new(Cursor::new(bytes.clone())).is_err());
        let mut reader = NpzReader::new(Cursor::new(archive(&[("X.npy", bytes.clone())]))).unwrap();
        assert!(reader.read_array::<f64, Ix3>("X", None).is_err());
        let path = temp.0.join("metadata.npz");
        std::fs::write(&path, archive(&[("metadata.npy", bytes)])).unwrap();
        assert!(serialization::read_coefficient_metadata(&path).is_err());
        assert!(serialization::load_coefficients::<f64>(&path, None).is_err());
        assert!(serialization::load_calibration::<f64>(&path).is_err());
    }
}

#[test]
fn huge_header_length_and_deep_literals_are_rejected_without_parsing() {
    let mut bytes = b"\x93NUMPY\x02\x00".to_vec();
    bytes.extend_from_slice(&u32::MAX.to_le_bytes());
    assert!(NpyReader::new(Cursor::new(bytes)).is_err());
    let nested = format!("{}1{}", "(".repeat(2000), ",)".repeat(2000));
    let error = NpyReader::new(Cursor::new(npy("|u1", &nested, &[])))
        .err()
        .unwrap();
    assert!(error.to_string().contains("nesting"));
}

#[test]
fn forged_zip_member_size_is_checked_against_decompressed_bytes() {
    let count = 1u32 << 28;
    let member = npy("|u1", &format!("({count},)"), &[]);
    let claimed = member.len() as u32 + count;
    let mut bytes = archive(&[("metadata.npy", member)]);
    // Lie in both ZIP size fields while leaving only the tiny NPY header.
    let central = bytes.windows(4).position(|w| w == b"PK\x01\x02").unwrap();
    bytes[22..26].copy_from_slice(&claimed.to_le_bytes());
    bytes[central + 24..central + 28].copy_from_slice(&claimed.to_le_bytes());
    let mut reader = NpzReader::new(Cursor::new(bytes)).unwrap();
    assert!(reader.read_array::<u8, Ix1>("metadata", None).is_err());
}

#[test]
fn saved_shape_mismatches_are_reported_before_payload_crc_errors() {
    let temp = Scratch::new();
    for kind in ["coefficients", "calibration"] {
        let key = if kind == "coefficients" {
            "approximation.npy"
        } else {
            "gain_c0_l0.npy"
        };
        let wrong = npy(
            "<f8",
            if kind == "coefficients" {
                "(1, 1, 1)"
            } else {
                "(1, 1)"
            },
            &0f64.to_le_bytes(),
        );
        let mut entries = vec![("metadata.npy", metadata(kind))];
        if kind == "calibration" {
            entries.push(("lowpass_gain.npy", npy("<f8", "()", &0f64.to_le_bytes())));
        }
        entries.push((key, wrong.clone()));
        let mut bytes = archive(&entries);
        let start = bytes.windows(wrong.len()).position(|w| w == wrong).unwrap();
        bytes[start + wrong.len() - 1] ^= 1; // invalidate the unread sample's CRC
        let path = temp.0.join(format!("{kind}.npz"));
        std::fs::write(&path, bytes).unwrap();
        let error = if kind == "coefficients" {
            serialization::load_coefficients::<f64>(&path, None)
                .err()
                .unwrap()
        } else {
            serialization::load_calibration::<f64>(&path).err().unwrap()
        };
        assert!(matches!(error, Error::Metadata(_)), "{error}");
        assert!(error.to_string().contains("expected shape"), "{error}");
    }
}

#[test]
fn compressed_valid_numeric_archives_and_both_precisions_roundtrip() {
    for single in [false, true] {
        let mut writer = ndarray_npy::NpzWriter::new_compressed(Cursor::new(Vec::new()));
        if single {
            writer
                .add_array("X", &Array3::from_elem((2, 3, 4), 1.25f32))
                .unwrap();
        } else {
            writer
                .add_array("X", &Array3::from_elem((2, 3, 4), 1.25f64))
                .unwrap();
        }
        let bytes = writer.finish().unwrap().into_inner();
        let mut reader = NpzReader::new(Cursor::new(bytes)).unwrap();
        if single {
            let array = reader
                .read_array::<f32, Ix3>("X", Some(&[2, 3, 4]))
                .unwrap();
            assert!(array.iter().all(|&x| x == 1.25));
        } else {
            let array = reader
                .read_array::<f64, Ix3>("X", Some(&[2, 3, 4]))
                .unwrap();
            assert!(array.iter().all(|&x| x == 1.25));
        }
    }
}

#[test]
fn saved_shape_preflight_includes_later_detail_members() {
    let temp = Scratch::new();
    let path = temp.0.join("details.npz");
    let options = TransformOptions {
        levels: 1,
        directions: vec![[2, 2]],
        filter_sizes: vec![4],
        ..TransformOptions::default()
    };
    let transform = TransformMetadata::new::<f64>([3, 5, 2], options, "cpu".into()).unwrap();
    let mut approximation = Vec::new();
    Array3::<f64>::zeros((
        transform.shape_ladder[1][0],
        transform.shape_ladder[1][1],
        transform.shape_ladder[1][2],
    ))
    .write_npy(&mut approximation)
    .unwrap();
    let mut entries = vec![
        ("metadata.npy".to_owned(), metadata("coefficients")),
        ("approximation.npy".to_owned(), approximation.clone()),
    ];
    for cone in 0..3 {
        for l1 in 0..2 {
            for l2 in 0..2 {
                let mut payload = Vec::new();
                Array3::<f64>::zeros((
                    transform.shape_ladder[0][0],
                    transform.shape_ladder[0][1],
                    transform.shape_ladder[0][2],
                ))
                .write_npy(&mut payload)
                .unwrap();
                if cone == 2 && l1 == 1 && l2 == 1 {
                    payload = npy("<f8", "(1, 1, 1)", &0f64.to_le_bytes());
                }
                entries.push((format!("detail_c{cone}_l0_l2_{l2}_l1_{l1}.npy"), payload));
            }
        }
    }
    let refs = entries
        .iter()
        .map(|(key, value)| (key.as_str(), value.clone()))
        .collect::<Vec<_>>();
    let mut bytes = archive(&refs);
    let start = bytes
        .windows(approximation.len())
        .position(|w| w == approximation)
        .unwrap();
    bytes[start + approximation.len() - 1] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    let error = serialization::load_coefficients::<f64>(&path, None)
        .err()
        .unwrap();
    assert!(matches!(error, Error::Metadata(_)), "{error}");
    assert!(error.to_string().contains("expected shape"), "{error}");
}

#[test]
fn saved_single_precision_coefficients_and_calibration_roundtrip() {
    let temp = Scratch::new();
    let options = TransformOptions {
        levels: 1,
        directions: vec![[2, 2]],
        filter_sizes: vec![4],
        ..TransformOptions::default()
    };
    let mut plan =
        shearlet3d_core::ShearletPlan::<f32>::new([3, 5, 2], options, Default::default()).unwrap();
    let input = Array3::from_shape_fn((3, 5, 2), |(r, c, t)| (r * 10 + c * 2 + t) as f32 * 0.125);
    let coefficients = plan.forward(input.view()).unwrap();
    let path = temp.0.join("coefficients.npz");
    serialization::save_coefficients(&path, &coefficients, false).unwrap();
    let loaded = serialization::load_coefficients::<f32>(&path, None).unwrap();
    assert_eq!(loaded.metadata(), coefficients.metadata());
    let (a, ad) = coefficients.cpu_parts().unwrap();
    let (b, bd) = loaded.cpu_parts().unwrap();
    assert_eq!(a, b);
    for (a, b) in ad.iter().zip(bd) {
        assert_eq!(a.data, b.data);
    }
    let calibration = plan.calibrate(input.view()).unwrap();
    let path = temp.0.join("calibration.npz");
    serialization::save_calibration(&path, &calibration, false).unwrap();
    let loaded = serialization::load_calibration::<f32>(&path).unwrap();
    assert_eq!(loaded.lowpass_gain, calibration.lowpass_gain);
    assert_eq!(loaded.noise_hash, calibration.noise_hash);
    for (a, b) in loaded.gains.iter().zip(&calibration.gains) {
        assert_eq!(a.value, b.value);
    }
}

#[test]
fn integer_extremes_remain_exact_in_both_byte_orders() {
    macro_rules! check {
        ($ty:ty, $descriptor:literal, $samples:expr) => {{
            let samples: &[$ty] = &$samples;
            for big in [false, true] {
                let mut payload = Vec::new();
                for &value in samples {
                    payload.extend_from_slice(&if big {
                        value.to_be_bytes()
                    } else {
                        value.to_le_bytes()
                    });
                }
                let descriptor = format!(
                    "{}{descriptor}",
                    if big { '>' } else { '<' },
                    descriptor = $descriptor
                );
                let bytes = npy(&descriptor, &format!("({},)", samples.len()), &payload);
                let array = NpyReader::new(Cursor::new(bytes))
                    .unwrap()
                    .read_array::<$ty, Ix1>(None)
                    .unwrap();
                assert_eq!(array.as_slice().unwrap(), samples);
                let mut reader = NpzReader::new(Cursor::new(archive(&[(
                    "X.npy",
                    npy(&descriptor, &format!("({},)", samples.len()), &payload),
                )])))
                .unwrap();
                assert_eq!(
                    reader
                        .read_array::<$ty, Ix1>("X", None)
                        .unwrap()
                        .as_slice()
                        .unwrap(),
                    samples
                );
            }
        }};
    }
    check!(u16, "u2", [0, 1, u16::MAX]);
    check!(i16, "i2", [i16::MIN, -1, 0, 1, i16::MAX]);
    check!(u32, "u4", [0, (1 << 24) + 1, u32::MAX]);
    check!(
        i32,
        "i4",
        [i32::MIN, -(1 << 24) - 1, -1, 0, (1 << 24) + 1, i32::MAX]
    );
    check!(
        u64,
        "u8",
        [
            0,
            (1 << 53) - 1,
            1 << 53,
            (1 << 53) + 1,
            u64::MAX - 1,
            u64::MAX
        ]
    );
    check!(
        i64,
        "i8",
        [
            i64::MIN,
            i64::MIN + 1,
            -(1 << 53) - 1,
            -1,
            0,
            (1 << 53) + 1,
            i64::MAX
        ]
    );
    for (descriptor, payload) in [
        ("|u1", vec![0, 127, 128, 255]),
        ("|i1", vec![128, 255, 0, 127]),
    ] {
        let bytes = npy(descriptor, "(4,)", &payload);
        if descriptor == "|u1" {
            assert_eq!(
                NpyReader::new(Cursor::new(bytes))
                    .unwrap()
                    .read_array::<u8, Ix1>(None)
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                &[0, 127, 128, 255]
            );
        } else {
            assert_eq!(
                NpyReader::new(Cursor::new(bytes))
                    .unwrap()
                    .read_array::<i8, Ix1>(None)
                    .unwrap()
                    .as_slice()
                    .unwrap(),
                &[i8::MIN, -1, 0, i8::MAX]
            );
        }
    }
}

#[test]
fn floating_bit_patterns_and_fortran_strides_survive_block_boundaries() {
    macro_rules! check {
        ($ty:ty, $bits:ty, $descriptor:literal, $samples:expr) => {{
            let patterns: &[$bits] = &$samples;
            // Cross two reusable 64-KiB blocks, with a short final block.
            let count = 2 * (64 * 1024 / std::mem::size_of::<$ty>()) + 6;
            let expected: Vec<$bits> = (0..count).map(|i| patterns[i % patterns.len()]).collect();
            for big in [false, true] {
                let mut payload = Vec::new();
                for &bits in &expected {
                    payload.extend_from_slice(&if big {
                        bits.to_be_bytes()
                    } else {
                        bits.to_le_bytes()
                    });
                }
                let descriptor = format!(
                    "{}{descriptor}",
                    if big { '>' } else { '<' },
                    descriptor = $descriptor
                );
                let shape = format!("(2, {})", count / 2);
                let bytes = npy_order(&descriptor, &shape, true, &payload);
                let array = NpyReader::new(Cursor::new(bytes.clone()))
                    .unwrap()
                    .read_array::<$ty, Ix2>(None)
                    .unwrap();
                assert_eq!(array.strides(), &[1, 2]);
                for column in 0..count / 2 {
                    for row in 0..2 {
                        assert_eq!(array[[row, column]].to_bits(), expected[column * 2 + row]);
                    }
                }
                let mut reader = NpzReader::new(Cursor::new(archive(&[("X.npy", bytes)]))).unwrap();
                let array = reader.read_array::<$ty, Ix2>("X", None).unwrap();
                assert_eq!(array.strides(), &[1, 2]);
                for column in 0..count / 2 {
                    for row in 0..2 {
                        assert_eq!(array[[row, column]].to_bits(), expected[column * 2 + row]);
                    }
                }
            }
        }};
    }
    check!(
        f32,
        u32,
        "f4",
        [
            0,
            0x8000_0000,
            1,
            0x007f_ffff,
            0x0080_0000,
            0x3f80_0001,
            0x7f7f_ffff,
            0xff7f_ffff,
            0x7f80_0000,
            0xff80_0000,
            0x7fc1_2345
        ]
    );
    check!(
        f64,
        u64,
        "f8",
        [
            0,
            0x8000_0000_0000_0000,
            1,
            0x000f_ffff_ffff_ffff,
            0x0010_0000_0000_0000,
            0x3ff0_0000_0000_0001,
            0x7fef_ffff_ffff_ffff,
            0xffef_ffff_ffff_ffff,
            0x7ff0_0000_0000_0000,
            0xfff0_0000_0000_0000,
            0x7ff8_1234_5678_9abc
        ]
    );
}

#[test]
fn empty_numerical_arrays_keep_their_shape_and_order() {
    for fortran in [false, true] {
        for descriptor in ["<f8", ">f8"] {
            let bytes = npy_order(descriptor, "(2, 0, 3)", fortran, &[]);
            let array = NpyReader::new(Cursor::new(bytes.clone()))
                .unwrap()
                .read_array::<f64, Ix3>(None)
                .unwrap();
            assert_eq!(array.shape(), &[2, 0, 3]);
            assert!(array.is_empty());
            let mut reader = NpzReader::new(Cursor::new(archive(&[("X.npy", bytes)]))).unwrap();
            let array = reader.read_array::<f64, Ix3>("X", None).unwrap();
            assert_eq!(array.shape(), &[2, 0, 3]);
            assert!(array.is_empty());
        }
    }
}

#[test]
fn requested_type_must_match_the_validated_numeric_descriptor() {
    let bytes = npy("<u8", "(1,)", &u64::MAX.to_le_bytes());
    assert!(matches!(
        NpyReader::new(Cursor::new(bytes))
            .unwrap()
            .read_array::<f64, Ix1>(None),
        Err(Error::Serialization(_))
    ));
}

#[test]
fn numerical_npz_crc_failures_are_not_hidden_by_block_decoding() {
    let member = npy("<f8", "(1,)", &1.25f64.to_le_bytes());
    let mut bytes = archive(&[("X.npy", member.clone())]);
    let start = bytes
        .windows(member.len())
        .position(|window| window == member)
        .unwrap();
    bytes[start + member.len() - 1] ^= 1;
    let mut reader = NpzReader::new(Cursor::new(bytes)).unwrap();
    assert!(reader.read_array::<f64, Ix1>("X", None).is_err());
}

// Only the small header is stored. Seeking reports a valid large NPY length;
// touching the synthetic payload would mean memory preflight/reservation failed.
struct HeaderOnlyNpy {
    header: Cursor<Vec<u8>>,
    total: u64,
}
impl Read for HeaderOnlyNpy {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        if !bytes.is_empty() {
            assert!(
                self.header.position() < self.header.get_ref().len() as u64,
                "oversized numeric payload was read"
            );
        }
        self.header.read(bytes)
    }
}
impl Seek for HeaderOnlyNpy {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        if matches!(position, SeekFrom::End(0)) {
            self.header.set_position(self.total);
            Ok(self.total)
        } else {
            self.header.seek(position)
        }
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn huge_valid_synthetic_npy_returns_memory_without_reading_payload() {
    let count = isize::MAX as usize / std::mem::size_of::<f64>();
    let header = npy("<f8", &format!("({count},)"), &[]);
    let total = header.len() as u64 + (count as u64 * 8);
    let reader = HeaderOnlyNpy {
        header: Cursor::new(header),
        total,
    };
    let error = NpyReader::new(reader)
        .unwrap()
        .read_array::<f64, Ix1>(None)
        .err()
        .unwrap();
    assert!(matches!(error, Error::Memory { .. }), "{error}");
}

#[cfg(all(target_pointer_width = "64", target_os = "linux"))]
#[test]
fn huge_zip64_npy_is_memory_checked_before_payload_verification() {
    let count = isize::MAX as usize / std::mem::size_of::<f64>();
    let member = npy("<f8", &format!("({count},)"), &[]);
    let claimed = member.len() as u64 + (count as u64 * 8);
    let mut bytes = archive(&[("X.npy", member)]);
    let central = bytes
        .windows(4)
        .position(|window| window == b"PK\x01\x02")
        .unwrap();
    let name_len =
        u16::from_le_bytes(bytes[central + 28..central + 30].try_into().unwrap()) as usize;
    let extra_len =
        u16::from_le_bytes(bytes[central + 30..central + 32].try_into().unwrap()) as usize;
    // ZIP64 carries the oversized uncompressed length, while the actual stored
    // member contains just its header. A payload/CRC scan would fail, not Memory.
    bytes[central + 24..central + 28].copy_from_slice(&u32::MAX.to_le_bytes());
    bytes[central + 30..central + 32].copy_from_slice(&((extra_len + 12) as u16).to_le_bytes());
    let mut extra = vec![1, 0, 8, 0];
    extra.extend_from_slice(&claimed.to_le_bytes());
    let insert = central + 46 + name_len + extra_len;
    bytes.splice(insert..insert, extra);
    let end = bytes
        .windows(4)
        .rposition(|window| window == b"PK\x05\x06")
        .unwrap();
    let directory_len = u32::from_le_bytes(bytes[end + 12..end + 16].try_into().unwrap());
    bytes[end + 12..end + 16].copy_from_slice(&(directory_len + 12).to_le_bytes());
    let mut reader = NpzReader::new(Cursor::new(bytes)).unwrap();
    let error = reader.read_array::<f64, Ix1>("X", None).err().unwrap();
    assert!(matches!(error, Error::Memory { .. }), "{error}");
}
