//! Developer-only exact filter/geometry archive export for the Octave harness.
//! Run: cargo run --release -p shearlet3d-core --example export_filters -- OUTPUT_DIR

use std::error::Error;
use std::fs::{File, copy, create_dir_all};
use std::path::Path;

use ndarray_npy::NpzWriter;
use shearlet3d_core::fft::FftEngine;
use shearlet3d_core::filters::{normalized_masks, source_spatial_kernel};
use shearlet3d_core::geometry::{generate_pyramid_sections, multiplicity};
use shearlet3d_core::options::FilterKind;

fn export_filters(output: &Path) -> Result<(), Box<dyn Error>> {
    let mut fft = FftEngine::<f64>::new(Some(1))?;
    for (name, support, kind, directions, level) in [
        ("filter_weighted", 24, FilterKind::Weighted, 8, 0),
        ("filter_inclusive", 25, FilterKind::Inclusive, 8, 0),
        ("filter_characteristic", 8, FilterKind::Characteristic, 8, 0),
        ("schedule_weighted", 24, FilterKind::Weighted, 6, 1),
        ("schedule_weighted", 24, FilterKind::Weighted, 4, 2),
    ] {
        // Construct masks once, then transform each once in canonical f64. The
        // single archive contains exactly one cast, not a second construction.
        let masks = normalized_masks(support, [directions, directions], kind)?;
        for cone in 0..3 {
            let mut double = NpzWriter::new(File::create(
                output.join(format!("{name}_double_c{cone}_l{level}.npz")),
            )?);
            let mut single = NpzWriter::new(File::create(
                output.join(format!("{name}_single_c{cone}_l{level}.npz")),
            )?);
            for mask in masks.masks.iter().filter(|mask| mask.cone == cone) {
                let kernel = source_spatial_kernel(mask.data.view(), &mut fft)?;
                let kernel_key = format!("kernel_{}_{}", mask.l2, mask.l1);
                let mask_key = format!("mask_{}_{}", mask.l2, mask.l1);
                double.add_array(&kernel_key, &kernel)?;
                double.add_array(&mask_key, &mask.data)?;
                single.add_array(&kernel_key, &kernel.mapv(|value| value as f32))?;
                single.add_array(&mask_key, &mask.data.mapv(|value| value as f32))?;
            }
            double.finish()?;
            single.finish()?;
            if name == "filter_weighted" {
                // Level zero is shared by the all-family and full-schedule
                // fixtures. Copy completed archives, not numerical construction.
                for precision in ["double", "single"] {
                    copy(
                        output.join(format!("filter_weighted_{precision}_c{cone}_l0.npz")),
                        output.join(format!("schedule_weighted_{precision}_c{cone}_l0.npz")),
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn export_geometry(output: &Path) -> Result<(), Box<dyn Error>> {
    for support in [8, 24, 25] {
        let cones = generate_pyramid_sections(support)?;
        for (cone, coordinates) in cones.iter().enumerate() {
            let mut archive = NpzWriter::new(File::create(
                output.join(format!("geometry_n{support}_c{cone}.npz")),
            )?);
            // Fixed-width integers make archives portable across pointer widths.
            // All coordinate values are zero-based, in final swapped cone order.
            archive.add_array("x", &coordinates.x.mapv(|value| value as u64))?;
            archive.add_array("y", &coordinates.y.mapv(|value| value as u64))?;
            archive.add_array("z", &coordinates.z.mapv(|value| value as u64))?;
            archive.add_array(
                "multiplicity",
                &multiplicity(coordinates)?.mapv(|value| value as u64),
            )?;
            archive.finish()?;
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = std::env::args_os().skip(1);
    let output = arguments.next().ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "usage: export_filters OUTPUT_DIR",
        )
    })?;
    if arguments.next().is_some() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "usage: export_filters OUTPUT_DIR (exactly one output directory required)",
        )
        .into());
    }
    let output = Path::new(&output);
    create_dir_all(output)?;
    export_filters(output)?;
    export_geometry(output)?;
    Ok(())
}
