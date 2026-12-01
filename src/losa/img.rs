//! Images, read to the numbers `numpy.array(PIL.Image.open(..))` holds.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use image::codecs::bmp::{BmpDecoder, BmpEncoder};
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, ExtendedColorType, ImageFormat, ImageReader};
use ndarray::{Array2, Array3, ArrayView2, Axis};
use tiff::decoder::DecodingResult;

use super::{get_path, invalid, prepare_output, resolve, suffix};
use crate::Result;

/// Samples in row, column, channel order.
struct Raw {
    data: Vec<f32>,
    height: usize,
    width: usize,
    channels: usize,
}

fn from_u8(data: &[u8]) -> Vec<f32> {
    data.iter().map(|&v| f32::from(v)).collect()
}

/// PIL keeps palette indices, widens gray below 8 bits to 0..=255 (a
/// 1-bit image stays 0 or 1), keeps 16-bit gray and cuts 16-bit colour or
/// alpha to its high byte.
fn read_png(file: BufReader<File>) -> Result<Raw> {
    let mut decoder = png::Decoder::new(file);
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info().map_err(invalid)?;
    let size = reader
        .output_buffer_size()
        .ok_or_else(|| invalid("PNG image too large"))?;
    let mut buf = vec![0u8; size];
    let info = reader.next_frame(&mut buf).map_err(invalid)?;
    let (height, width) = (info.height as usize, info.width as usize);
    let channels = info.color_type.samples();
    let count = width * channels;
    let mut data = Vec::with_capacity(height * count);
    for row in buf.chunks_exact(info.line_size).take(height) {
        match info.bit_depth {
            png::BitDepth::Eight => data.extend(row[..count].iter().map(|&v| f32::from(v))),
            png::BitDepth::Sixteen if channels == 1 => data.extend(
                row[..2 * count]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&v| f32::from(u16::from_be_bytes(v))),
            ),
            png::BitDepth::Sixteen => data.extend(
                row[..2 * count]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|v| f32::from(v[0])),
            ),
            depth => {
                let bits = depth as usize;
                let scale = match (info.color_type, bits) {
                    (png::ColorType::Grayscale, 2) => 85,
                    (png::ColorType::Grayscale, 4) => 17,
                    _ => 1,
                };
                data.extend((0..count).map(|i| {
                    let shift = 8 - bits - (i * bits) % 8;
                    let value = (row[i * bits / 8] >> shift) & ((1 << bits) - 1);
                    f32::from(value * scale)
                }));
            }
        }
    }
    Ok(Raw {
        data,
        height,
        width,
        channels,
    })
}

/// Gray or colour samples of 8 bits or more, integer or float.
fn read_tiff(file: BufReader<File>) -> Result<Raw> {
    let mut decoder = tiff::decoder::Decoder::new(file)
        .map_err(invalid)?
        .with_limits(tiff::decoder::Limits::unlimited());
    let (width, height) = decoder.dimensions().map_err(invalid)?;
    let color = decoder.colortype().map_err(invalid)?;
    let channels = match color {
        tiff::ColorType::Gray(_) | tiff::ColorType::Palette(_) => 1,
        tiff::ColorType::GrayA(_) => 2,
        tiff::ColorType::RGB(_) => 3,
        tiff::ColorType::RGBA(_) => 4,
        other => return Err(invalid(format!("unsupported TIFF colour type {other:?}"))),
    };
    if color.bit_depth() < 8 {
        return Err(invalid(format!("unsupported TIFF colour type {color:?}")));
    }
    let data: Vec<f32> = match decoder.read_image().map_err(invalid)? {
        DecodingResult::U8(v) => from_u8(&v),
        DecodingResult::U16(v) => v.iter().map(|&x| f32::from(x)).collect(),
        DecodingResult::U32(v) => v.iter().map(|&x| x as f32).collect(),
        DecodingResult::U64(v) => v.iter().map(|&x| x as f32).collect(),
        DecodingResult::I8(v) => v.iter().map(|&x| f32::from(x)).collect(),
        DecodingResult::I16(v) => v.iter().map(|&x| f32::from(x)).collect(),
        DecodingResult::I32(v) => v.iter().map(|&x| x as f32).collect(),
        DecodingResult::I64(v) => v.iter().map(|&x| x as f32).collect(),
        DecodingResult::F32(v) => v,
        DecodingResult::F64(v) => v.iter().map(|&x| x as f32).collect(),
        _ => return Err(invalid("unsupported TIFF sample type")),
    };
    Ok(Raw {
        data,
        height: height as usize,
        width: width as usize,
        channels,
    })
}

fn from_dynamic(image: DynamicImage) -> Raw {
    let (height, width) = (image.height() as usize, image.width() as usize);
    let (bytes, channels) = match image {
        DynamicImage::ImageLuma8(b) => (b.into_raw(), 1),
        DynamicImage::ImageLumaA8(b) => (b.into_raw(), 2),
        DynamicImage::ImageRgb8(b) => (b.into_raw(), 3),
        DynamicImage::ImageRgba8(b) => (b.into_raw(), 4),
        other => (other.to_rgb8().into_raw(), 3),
    };
    Raw {
        data: from_u8(&bytes),
        height,
        width,
        channels,
    }
}

/// An uncompressed BMP with several pixels to the byte.
struct PackedBmp {
    offset: u64,
    width: usize,
    height: usize,
    top_down: bool,
    bits: usize,
}

/// `BmpDecoder`'s indexed output copies one byte per pixel, so it cannot
/// give the indices of a 1-, 2- or 4-bit image; those are unpacked here.
fn packed_bmp(head: &[u8]) -> Option<PackedBmp> {
    let le = |at: usize, len: usize| {
        let bytes = head.get(at..at + len)?;
        Some(bytes.iter().rev().fold(0u32, |v, &b| v << 8 | u32::from(b)))
    };
    let (width, height, bits, compression) = if le(14, 4)? == 12 {
        (le(18, 2)? as i32, le(20, 2)? as i32, le(24, 2)?, 0)
    } else {
        (le(18, 4)? as i32, le(22, 4)? as i32, le(28, 2)?, le(30, 4)?)
    };
    (matches!(bits, 1 | 2 | 4) && compression == 0 && width > 0 && height != 0).then(|| PackedBmp {
        offset: u64::from(le(10, 4).unwrap_or(0)),
        width: width as usize,
        height: height.unsigned_abs() as usize,
        top_down: height < 0,
        bits: bits as usize,
    })
}

fn read_packed_bmp(mut file: BufReader<File>, bmp: &PackedBmp) -> Result<Raw> {
    file.seek(SeekFrom::Start(bmp.offset)).map_err(invalid)?;
    let mut row = vec![0u8; (bmp.bits * bmp.width).div_ceil(32) * 4];
    let mut data = vec![0.0; bmp.height * bmp.width];
    let mask = (1u8 << bmp.bits) - 1;
    for stored in 0..bmp.height {
        file.read_exact(&mut row).map_err(invalid)?;
        let at = if bmp.top_down {
            stored
        } else {
            bmp.height - 1 - stored
        };
        for (x, out) in data[at * bmp.width..][..bmp.width].iter_mut().enumerate() {
            let bit = x * bmp.bits;
            *out = f32::from(row[bit / 8] >> (8 - bmp.bits - bit % 8) & mask);
        }
    }
    Ok(Raw {
        data,
        height: bmp.height,
        width: bmp.width,
        channels: 1,
    })
}

/// The format is taken from the first bytes, as PIL does, not from the name.
fn read(file_path: &Path) -> Result<Raw> {
    let path = get_path(file_path, true)?;
    let mut file = File::open(&path).map_err(invalid)?;
    let mut head = Vec::with_capacity(34);
    Read::by_ref(&mut file)
        .take(34)
        .read_to_end(&mut head)
        .map_err(invalid)?;
    file.seek(SeekFrom::Start(0)).map_err(invalid)?;
    let file = BufReader::new(file);
    match &head[..head.len().min(4)] {
        [0x89, b'P', b'N', b'G'] => read_png(file),
        [b'I', b'I', 42 | 43, 0] | [b'M', b'M', 0, 42 | 43] => read_tiff(file),
        [b'B', b'M', ..] => match packed_bmp(&head) {
            Some(layout) => read_packed_bmp(file, &layout),
            None => {
                let mut decoder = BmpDecoder::new(file).map_err(invalid)?;
                if decoder.get_palette().is_some() {
                    // PIL gives the palette indices, not the colours.
                    decoder.set_indexed_color(true);
                }
                DynamicImage::from_decoder(decoder)
                    .map(from_dynamic)
                    .map_err(invalid)
            }
        },
        [0xff, 0xd8, ..] => {
            let mut reader = ImageReader::with_format(file, ImageFormat::Jpeg);
            reader.no_limits();
            reader.decode().map(from_dynamic).map_err(invalid)
        }
        _ => Err(invalid(format!(
            "cannot identify image file {}",
            path.display()
        ))),
    }
}

/// discorpy's `load_image` with `average=True`: a multichannel image is
/// averaged over its shortest axis, which is the rows when there are fewer
/// rows than channels.
pub fn load_image(file_path: impl AsRef<Path>) -> Result<Array2<f32>> {
    let raw = read(file_path.as_ref())?;
    if raw.channels == 1 {
        return Array2::from_shape_vec((raw.height, raw.width), raw.data).map_err(invalid);
    }
    let shape = [raw.height, raw.width, raw.channels];
    let axis = (0..3).min_by_key(|&k| shape[k]).expect("three axes");
    let mat = Array3::from_shape_vec(shape, raw.data).map_err(invalid)?;
    Ok(mat.fold_axis(Axis(axis), 0.0f32, |&sum, &v| sum + v) / shape[axis] as f32)
}

/// discorpy's `load_image` with `average=False`, as `[row, col, channel]`;
/// a gray image has one channel.
pub fn load_image_color(file_path: impl AsRef<Path>) -> Result<Array3<f32>> {
    let raw = read(file_path.as_ref())?;
    Array3::from_shape_vec((raw.height, raw.width, raw.channels), raw.data).map_err(invalid)
}

/// `numpy.uint8(x)` of a float on x86-64: truncated to `i32`, then the low
/// byte; 0 when it does not fit an `i32`.
fn to_u8(value: f32) -> u8 {
    let whole = value.trunc();
    if (-2147483648.0..2147483648.0).contains(&whole) {
        whole as i32 as u8
    } else {
        0
    }
}

/// discorpy's `save_image`: `.tif` / `.tiff` keep the 32-bit floats; any
/// other format is stretched from min..max to 0..=255. Returns the path
/// written.
pub fn save_image(
    file_path: impl AsRef<Path>,
    mat: ArrayView2<f32>,
    overwrite: bool,
) -> Result<PathBuf> {
    let path = resolve(&get_path(file_path.as_ref(), false)?)?;
    let ext = suffix(&path);
    let (height, width) = mat.dim();
    let size = |n: usize| u32::try_from(n).map_err(invalid);
    let (height, width) = (size(height)?, size(width)?);
    // discorpy compares the suffix as written, PIL in lower case, so
    // `.TIF` is an 8-bit TIFF.
    let bytes = if ext == ".tif" || ext == ".tiff" {
        None
    } else {
        let nmin = mat.iter().copied().fold(f32::INFINITY, np_min);
        let nmax = mat.iter().copied().fold(f32::NEG_INFINITY, np_max);
        Some(if nmax != nmin {
            mat.iter()
                .map(|&v| to_u8(255.0 * (v - nmin) / (nmax - nmin)))
                .collect::<Vec<u8>>()
        } else {
            mat.iter().map(|&v| to_u8(v)).collect()
        })
    };
    let path = prepare_output(path, overwrite)?;
    let failed = |error: String| {
        invalid(format!(
            "Couldn't write to file: {}. Error {error}",
            path.display()
        ))
    };
    let format = ext.to_lowercase();
    if ![".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg"].contains(&format.as_str()) {
        return Err(failed(format!("unknown file extension: {ext}")));
    }
    let mut file = BufWriter::new(File::create(&path).map_err(|e| failed(e.to_string()))?);
    let written = match (format.as_str(), &bytes) {
        (".tif" | ".tiff", None) => {
            let data: Vec<f32> = mat.iter().copied().collect();
            tiff::encoder::TiffEncoder::new(&mut file)
                .and_then(|mut encoder| {
                    encoder
                        .write_image::<tiff::encoder::colortype::Gray32Float>(width, height, &data)
                })
                .map_err(|e| e.to_string())
        }
        (".tif" | ".tiff", Some(bytes)) => tiff::encoder::TiffEncoder::new(&mut file)
            .and_then(|mut encoder| {
                encoder.write_image::<tiff::encoder::colortype::Gray8>(width, height, bytes)
            })
            .map_err(|e| e.to_string()),
        (".png", Some(bytes)) => {
            let mut encoder = png::Encoder::new(&mut file, width, height);
            encoder.set_color(png::ColorType::Grayscale);
            encoder.set_depth(png::BitDepth::Eight);
            encoder
                .write_header()
                .and_then(|mut writer| writer.write_image_data(bytes))
                .map_err(|e| e.to_string())
        }
        (".bmp", Some(bytes)) => BmpEncoder::new(&mut file)
            .encode(bytes, width, height, ExtendedColorType::L8)
            .map_err(|e| e.to_string()),
        (_, Some(bytes)) => JpegEncoder::new_with_quality(&mut file, 75)
            .encode(bytes, width, height, ExtendedColorType::L8)
            .map_err(|e| e.to_string()),
        (_, None) => unreachable!("only TIFF keeps the floats"),
    };
    written
        .and_then(|()| file.flush().map_err(|e| e.to_string()))
        .map_err(failed)?;
    Ok(path)
}

/// `numpy.min` step: a NaN stays.
fn np_min(acc: f32, v: f32) -> f32 {
    if v < acc || v.is_nan() {
        v
    } else {
        acc
    }
}

fn np_max(acc: f32, v: f32) -> f32 {
    if v > acc || v.is_nan() {
        v
    } else {
        acc
    }
}
