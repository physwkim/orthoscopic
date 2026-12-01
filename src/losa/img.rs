//! Images, read to the numbers `numpy.array(PIL.Image.open(..))` holds.

use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use image::codecs::bmp::{BmpDecoder, BmpEncoder};
use image::codecs::jpeg::JpegEncoder;
use image::{DynamicImage, ExtendedColorType, ImageFormat, ImageReader};
use ndarray::{Array2, Array3, ArrayView2, ArrayView3, Axis};
use tiff::decoder::DecodingResult;

use super::{get_path, invalid, prepare_output, resolve, suffix};
use crate::num::np_sum;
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

/// Where the first directory holds its PhotometricInterpretation (a SHORT
/// in the entry itself) and the value, of a classic or a BigTIFF file.
fn tiff_photometric(bytes: &[u8]) -> Option<(usize, u16)> {
    let big_endian = bytes.starts_with(b"MM");
    let uint = |at: usize, len: usize| {
        let field = bytes.get(at..at.checked_add(len)?)?;
        Some(if big_endian {
            field.iter().fold(0u64, |v, &b| v << 8 | u64::from(b))
        } else {
            field.iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
        })
    };
    let (first, count_len, entry_len, value_at) = if uint(2, 2)? == 43 {
        (uint(8, 8)?, 8, 20, 12)
    } else {
        (uint(4, 4)?, 2, 12, 8)
    };
    let mut entry = usize::try_from(first).ok()?.checked_add(count_len)?;
    for _ in 0..uint(entry - count_len, count_len)? {
        if uint(entry, 2)? == 262 {
            let value = uint(entry + value_at, 2)?;
            return (uint(entry + 2, 2)? == 3).then_some((entry + value_at, value as u16));
        }
        entry = entry.checked_add(entry_len)?;
    }
    None
}

/// The tags PIL's `TiffImagePlugin.OPEN_INFO` is keyed on.
struct TiffKey {
    big_endian: bool,
    photometric: u16,
    /// SampleFormat, when all samples share one.
    format: u16,
    fill_order: u16,
    /// BitsPerSample, when all samples share one.
    depth: u16,
    samples: usize,
    extra: Vec<u16>,
}

/// What an `OPEN_INFO` entry makes of the samples of a pixel.
struct TiffMode {
    /// The leading samples PIL keeps.
    channels: usize,
    /// WhiteIsZero below 16 bits.
    invert: bool,
    /// Colour stored multiplied by its alpha.
    premultiplied: bool,
}

/// `OPEN_INFO`; PIL opens no TIFF that is not in it. Not here: 12-bit gray
/// and YCbCr.
fn tiff_mode(key: &TiffKey) -> Option<TiffMode> {
    let mode = |channels, invert, premultiplied| {
        Some(TiffMode {
            channels,
            invert,
            premultiplied,
        })
    };
    let little_endian = !key.big_endian;
    match (
        key.photometric,
        key.format,
        key.fill_order,
        key.depth,
        key.samples,
        key.extra.as_slice(),
    ) {
        (0 | 1, 1, 1 | 2, 1 | 2 | 4, 1, []) | (0, 1, 1, 8, 1, []) => {
            mode(1, key.photometric == 0, false)
        }
        (1, 1, 1 | 2, 8, 1, []) | (1, 2, 1, 8, 1, []) => mode(1, false, false),
        (0, 1, 1, 16, 1, []) | (1, 1, 2, 16, 1, []) | (1, 1, 1, 32, 1, []) if little_endian => {
            mode(1, false, false)
        }
        (1, 1 | 2, 1, 16, 1, []) | (1, 2, 1, 32, 1, []) | (0 | 1, 3, 1, 32, 1, []) => {
            mode(1, false, false)
        }
        (1, 1, 1, 8, 2, [2]) => mode(2, false, false),
        (2, 1, 1 | 2, 8, 3, []) | (2, 1, 1, 16, 3, []) => mode(3, false, false),
        (2, 1, 1, 8, 4, [0])
        | (2, 1, 1, 8, 5, [0, 0])
        | (2, 1, 1, 8, 6, [0, 0, 0])
        | (2, 1, 1, 16, 4, [0]) => mode(3, false, false),
        (2, 1, 1, 8, 4, [] | [2] | [999])
        | (2, 1, 1, 8, 5, [2, 0])
        | (2, 1, 1, 8, 6, [2, 0, 0])
        | (2, 1, 1, 16, 4, [] | [2]) => mode(4, false, false),
        (2, 1, 1, 8, 4, [1])
        | (2, 1, 1, 8, 5, [1, 0])
        | (2, 1, 1, 8, 6, [1, 0, 0])
        | (2, 1, 1, 16, 4, [1]) => mode(4, false, true),
        (3, 1, 1, 1 | 2 | 4, 1, []) | (3, 1, 1 | 2, 8, 1, []) => mode(1, false, false),
        (3, 1, 1, 8, 2, [0]) if little_endian => mode(1, false, false),
        (3, 1, 1, 8, 2, [2]) => mode(2, false, false),
        (5, 1, 1, 8, 4, [])
        | (5, 1, 1, 8, 5, [0])
        | (5, 1, 1, 8, 6, [0, 0])
        | (5, 1, 1, 16, 4, []) => mode(4, false, false),
        (6, 1, 1, 8, 1, []) => mode(1, false, false),
        (8, 1, 1, 8, 3, []) => mode(3, false, false),
        _ => None,
    }
}

/// The numbers PIL gives: palette indices, gray below 8 bits widened to
/// 0..=255 (1 bit stays 0 or 1), 16-bit colour cut to its high byte,
/// unsigned 32-bit read as signed, premultiplied colour divided by its
/// alpha, extra samples dropped.
fn read_tiff(mut file: BufReader<File>) -> Result<Raw> {
    use tiff::tags::Tag;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).map_err(invalid)?;
    let big_endian = bytes.starts_with(b"MM");
    let (at, photometric) = tiff_photometric(&bytes)
        .ok_or_else(|| invalid("TIFF without a PhotometricInterpretation"))?;
    // The decoder is handed BlackIsZero whatever the file says, so that it
    // returns the samples as stored: it cannot read a palette image and
    // inverts WhiteIsZero where PIL does not.
    bytes[at..at + 2].copy_from_slice(if big_endian { &[0, 1] } else { &[1, 0] });
    let mut decoder = tiff::decoder::Decoder::new(Cursor::new(bytes))
        .map_err(invalid)?
        .with_limits(tiff::decoder::Limits::unlimited());
    let (width, height) = decoder.dimensions().map_err(invalid)?;
    let (width, height) = (width as usize, height as usize);
    let mut tag = |tag: Tag, default: &[u16]| {
        decoder
            .find_tag_unsigned_vec::<u16>(tag)
            .map(|found| found.unwrap_or_else(|| default.to_vec()))
            .map_err(invalid)
    };
    let samples = usize::from(tag(Tag::SamplesPerPixel, &[1])?[0]);
    let mut bits = tag(Tag::BitsPerSample, &[1])?;
    if bits.len() == 1 {
        bits.resize(samples, bits[0]);
    }
    bits.truncate(samples);
    let formats = tag(Tag::SampleFormat, &[1])?;
    let key = TiffKey {
        big_endian,
        photometric,
        format: formats[0],
        fill_order: tag(Tag::FillOrder, &[1])?[0],
        depth: bits[0],
        samples,
        extra: tag(Tag::ExtraSamples, &[])?,
    };
    let compressed = tag(Tag::Compression, &[1])?[0] != 1;
    let planar = tag(Tag::PlanarConfiguration, &[1])?[0] != 1 && samples > 1;
    let uniform = bits.len() == samples
        && bits.iter().all(|&b| b == key.depth)
        && (formats.len() == 1 || formats.iter().all(|&f| f == 1));
    let unknown = || invalid("unknown pixel mode");
    let mode = tiff_mode(&key).filter(|_| uniform).ok_or_else(unknown)?;
    let reversed = key.fill_order == 2;
    let turned = tag(Tag::Orientation, &[1])?[0] != 1;
    if planar || turned || (reversed && compressed) {
        return Err(invalid(
            "unsupported TIFF: separate planes, an Orientation other than 1, \
             or FillOrder 2 under compression",
        ));
    }
    // FillOrder 2 stores every byte with its bits reversed.
    let byte = |v: u8| if reversed { v.reverse_bits() } else { v };
    let narrow: Vec<u8> = match decoder.read_image().map_err(invalid)? {
        DecodingResult::U8(v) if key.depth < 8 => {
            let depth = usize::from(key.depth);
            let top = (1u8 << depth) - 1;
            let scale = if photometric == 3 { 1 } else { 255 / top };
            let scale = if depth == 1 { 1 } else { scale };
            let stride = (width * depth).div_ceil(8);
            let mut out = Vec::with_capacity(height * width);
            for row in v.chunks_exact(stride).take(height) {
                out.extend((0..width).map(|x| {
                    let bit = x * depth;
                    let value = byte(row[bit / 8]) >> (8 - depth - bit % 8) & top;
                    scale * if mode.invert { top - value } else { value }
                }));
            }
            out
        }
        DecodingResult::U8(v) => v
            .iter()
            .map(|&x| if mode.invert { !byte(x) } else { byte(x) })
            .collect(),
        // PIL reads the bytes as unsigned.
        DecodingResult::I8(v) => v.iter().map(|&x| x as u8).collect(),
        DecodingResult::U16(v) if samples > 1 => v.iter().map(|&x| (x >> 8) as u8).collect(),
        wide => {
            let data: Vec<f32> = match wide {
                DecodingResult::U16(v) if reversed => v
                    .iter()
                    .map(|&x| f32::from(x.reverse_bits().swap_bytes()))
                    .collect(),
                DecodingResult::U16(v) => v.iter().map(|&x| f32::from(x)).collect(),
                DecodingResult::I16(v) => v.iter().map(|&x| f32::from(x)).collect(),
                DecodingResult::U32(v) => v.iter().map(|&x| x as i32 as f32).collect(),
                DecodingResult::I32(v) => v.iter().map(|&x| x as f32).collect(),
                DecodingResult::F32(v) => v,
                _ => return Err(unknown()),
            };
            return Ok(Raw {
                data,
                height,
                width,
                channels: 1,
            });
        }
    };
    if narrow.len() != height * width * samples {
        return Err(invalid("TIFF decoded to an unexpected size"));
    }
    let mut data = Vec::with_capacity(height * width * mode.channels);
    for pixel in narrow.chunks_exact(samples) {
        let alpha = u32::from(pixel[mode.channels - 1]);
        data.extend(pixel[..mode.channels].iter().enumerate().map(|(k, &v)| {
            if !mode.premultiplied || k == 3 || alpha == 255 {
                f32::from(v)
            } else {
                // Nothing is left of a colour whose alpha is 0.
                let whole = (u32::from(v) * 255).checked_div(alpha);
                whole.map_or(0, |q| q.min(255)) as f32
            }
        }));
    }
    Ok(Raw {
        data,
        height,
        width,
        channels: mode.channels,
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

/// The frame of a JPEG of four 8-bit components.
struct JpegFour {
    width: u32,
    height: u32,
    /// Adobe's marker says the colour is stored as YCbCr.
    ycck: bool,
}

fn jpeg_four(bytes: &[u8]) -> Option<JpegFour> {
    let mut at = 2;
    let mut ycck = false;
    loop {
        let marker = *bytes.get(at + 1)?;
        if bytes[at] != 0xff || marker == 0xda {
            return None;
        }
        if marker == 0xff {
            at += 1;
            continue;
        }
        let length = usize::from(u16::from_be_bytes([
            *bytes.get(at + 2)?,
            *bytes.get(at + 3)?,
        ]));
        let body = bytes.get(at + 4..at + 2 + length)?;
        match marker {
            0xee if body.starts_with(b"Adobe") => ycck = *body.get(11)? == 2,
            0xc0..=0xcf if !matches!(marker, 0xc4 | 0xc8 | 0xcc) => {
                let size = |k: usize| Some(u32::from(u16::from_be_bytes([body[k], body[k + 1]])));
                return (body.len() >= 6 && body[0] == 8 && body[5] == 4).then_some(JpegFour {
                    height: size(1)?,
                    width: size(3)?,
                    ycck,
                });
            }
            _ => {}
        }
        at += 2 + length;
    }
}

/// `JpegDecoder` turns CMYK into RGB. The TIFF decoder returns the samples
/// of a JPEG strip as stored, so the file is read as the one strip of a
/// TIFF; PIL takes the samples as inverted.
fn read_cmyk_jpeg(bytes: &[u8], frame: &JpegFour) -> Result<Raw> {
    if frame.ycck {
        return Err(invalid("YCCK JPEG is not supported"));
    }
    const HEAD: u32 = 8 + 2 + 9 * 12 + 4;
    let length = u32::try_from(bytes.len()).map_err(invalid)?;
    let mut tiff = Vec::with_capacity(bytes.len() + HEAD as usize + 8);
    tiff.extend(b"II*\0\x08\0\0\0\x09\0");
    for (tag, kind, count, value) in [
        (256u16, 4u16, 1u32, frame.width),
        (257, 4, 1, frame.height),
        (258, 3, 4, HEAD),
        (259, 3, 1, 7),
        (262, 3, 1, 1),
        (273, 4, 1, HEAD + 8),
        (277, 3, 1, 4),
        (278, 4, 1, frame.height),
        (279, 4, 1, length),
    ] {
        tiff.extend(tag.to_le_bytes());
        tiff.extend(kind.to_le_bytes());
        tiff.extend(count.to_le_bytes());
        tiff.extend(value.to_le_bytes());
    }
    tiff.extend([0, 0, 0, 0, 8, 0, 8, 0, 8, 0, 8, 0]);
    tiff.extend(bytes);
    let mut decoder = tiff::decoder::Decoder::new(Cursor::new(tiff))
        .map_err(invalid)?
        .with_limits(tiff::decoder::Limits::unlimited());
    let (height, width) = (frame.height as usize, frame.width as usize);
    match decoder.read_image().map_err(invalid)? {
        DecodingResult::U8(v) if v.len() == height * width * 4 => Ok(Raw {
            data: v.iter().map(|&x| f32::from(!x)).collect(),
            height,
            width,
            channels: 4,
        }),
        _ => Err(invalid("JPEG decoded to an unexpected size")),
    }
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
    let mut file = BufReader::new(file);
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
            let mut bytes = Vec::new();
            file.read_to_end(&mut bytes).map_err(invalid)?;
            if let Some(frame) = jpeg_four(&bytes) {
                return read_cmyk_jpeg(&bytes, &frame);
            }
            let mut reader = ImageReader::with_format(Cursor::new(bytes), ImageFormat::Jpeg);
            reader.no_limits();
            reader.decode().map(from_dynamic).map_err(invalid)
        }
        _ => Err(invalid(format!(
            "cannot identify image file {}",
            path.display()
        ))),
    }
}

/// `numpy.mean` over the first shortest axis, in numpy's order: the last
/// axis is summed pairwise, the others slice by slice.
fn mean_shortest(mat: ArrayView3<f32>) -> Array2<f32> {
    let shape = mat.shape();
    let axis = (0..3).min_by_key(|&k| shape[k]).expect("three axes");
    let count = shape[axis] as f32;
    if axis == 2 {
        mat.map_axis(Axis(2), |lane| np_sum(&lane.to_vec()) / count)
    } else {
        mat.fold_axis(Axis(axis), 0.0f32, |&sum, &v| sum + v) / count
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
    let mat = Array3::from_shape_vec(shape, raw.data).map_err(invalid)?;
    Ok(mean_shortest(mat.view()))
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

/// discorpy's 8-bit conversion: min..max stretched to 0..=255, a constant
/// image cast as it is.
fn stretch(values: impl Iterator<Item = f32> + Clone) -> Vec<u8> {
    let nmin = values.clone().fold(f32::INFINITY, np_min);
    let nmax = values.clone().fold(f32::NEG_INFINITY, np_max);
    if nmax != nmin {
        values
            .map(|v| to_u8(255.0 * (v - nmin) / (nmax - nmin)))
            .collect()
    } else {
        values.map(to_u8).collect()
    }
}

/// The image `PIL.Image.fromarray` makes of what discorpy hands it.
enum Pixels {
    /// Mode F.
    Float(Vec<f32>),
    /// Bytes and their channel count: mode L, LA, RGB or RGBA.
    Bytes(Vec<u8>, usize),
    /// A third axis of this length, which is no image to `fromarray`.
    Refused(usize),
}

/// discorpy compares the suffix as written, PIL in lower case, so only
/// `.tif` and `.tiff` keep the floats; `.TIF` is an 8-bit TIFF.
fn keeps_floats(path: &Path) -> bool {
    let ext = suffix(path);
    ext == ".tif" || ext == ".tiff"
}

/// PIL's 32-bit BMP: `BI_RGB` under the 40-byte header, which PIL and
/// `load_image` read back without the alpha. `BmpEncoder` would write a V4
/// header with an alpha mask.
fn write_bmp32(file: &mut impl Write, rgba: &[u8], width: u32, height: u32) -> std::io::Result<()> {
    let size = 4 * width * height;
    file.write_all(b"BM")?;
    for value in [54 + size, 0, 54, 40, width, height] {
        file.write_all(&value.to_le_bytes())?;
    }
    file.write_all(&[1, 0, 32, 0])?;
    for value in [0, size, 3780, 3780, 0, 0] {
        file.write_all(&value.to_le_bytes())?;
    }
    for row in rgba.chunks_exact(4 * width as usize).rev() {
        for &[r, g, b, a] in row.as_chunks::<4>().0 {
            file.write_all(&[b, g, r, a])?;
        }
    }
    Ok(())
}

/// The tail of discorpy's `save_image`: folder, file name, then PIL's
/// `fromarray` and `save`.
fn write(
    path: PathBuf,
    overwrite: bool,
    (height, width): (usize, usize),
    pixels: &Pixels,
) -> Result<PathBuf> {
    use tiff::encoder::colortype::{Gray32Float, Gray8, RGB8, RGBA8};
    let ext = suffix(&path);
    let size = |n: usize| u32::try_from(n).map_err(invalid);
    let (height, width) = (size(height)?, size(width)?);
    let path = prepare_output(path, overwrite)?;
    let mode = match pixels {
        Pixels::Float(_) => "F",
        Pixels::Bytes(_, 1) => "L",
        Pixels::Bytes(_, 2) => "LA",
        Pixels::Bytes(_, 3) => "RGB",
        Pixels::Bytes(..) => "RGBA",
        Pixels::Refused(channels) => {
            return Err(invalid(format!(
                "Cannot handle this data type: (1, 1, {channels}), |u1"
            )))
        }
    };
    let failed = |error: String| {
        invalid(format!(
            "Couldn't write to file: {}. Error {error}",
            path.display()
        ))
    };
    let format = ext.to_lowercase();
    let refused = match (format.as_str(), mode) {
        (".tif" | ".tiff" | ".png", _) | (".jpg" | ".jpeg", "L") => None,
        (".bmp", "LA") => Some("cannot write mode LA as BMP".to_string()),
        (".bmp", _) => None,
        // PIL writes it with the chroma at half resolution; `JpegEncoder`
        // keeps it whole, which is another image by tens of gray levels.
        (".jpg" | ".jpeg", "RGB") => Some("RGB JPEG is not supported".to_string()),
        (".jpg" | ".jpeg", _) => Some(format!("cannot write mode {mode} as JPEG")),
        _ => Some(format!("unknown file extension: {ext}")),
    };
    if let Some(error) = refused {
        return Err(failed(error));
    }
    let mut file = BufWriter::new(File::create(&path).map_err(|e| failed(e.to_string()))?);
    let written = match (format.as_str(), pixels) {
        (".tif" | ".tiff", Pixels::Float(data)) => tiff::encoder::TiffEncoder::new(&mut file)
            .and_then(|mut encoder| encoder.write_image::<Gray32Float>(width, height, data))
            .map_err(|e| e.to_string()),
        (".tif" | ".tiff", Pixels::Bytes(bytes, channels)) => {
            tiff::encoder::TiffEncoder::new(&mut file)
                .and_then(|mut encoder| match channels {
                    1 => encoder.write_image::<Gray8>(width, height, bytes),
                    2 => {
                        let mut image = encoder.new_image::<Gray8>(width, height)?;
                        // Unassociated, as PIL writes it; PIL reads no
                        // other gray alpha.
                        image.extra_samples(&[tiff::tags::ExtraSamples::UnassociatedAlpha])?;
                        image.write_data(bytes)
                    }
                    3 => encoder.write_image::<RGB8>(width, height, bytes),
                    _ => encoder.write_image::<RGBA8>(width, height, bytes),
                })
                .map_err(|e| e.to_string())
        }
        (".png", Pixels::Bytes(bytes, channels)) => {
            let mut encoder = png::Encoder::new(&mut file, width, height);
            encoder.set_color(match channels {
                1 => png::ColorType::Grayscale,
                2 => png::ColorType::GrayscaleAlpha,
                3 => png::ColorType::Rgb,
                _ => png::ColorType::Rgba,
            });
            encoder.set_depth(png::BitDepth::Eight);
            encoder
                .write_header()
                .and_then(|mut writer| writer.write_image_data(bytes))
                .map_err(|e| e.to_string())
        }
        (".bmp", Pixels::Bytes(bytes, 4)) => {
            write_bmp32(&mut file, bytes, width, height).map_err(|e| e.to_string())
        }
        (".bmp", Pixels::Bytes(bytes, channels)) => {
            let color = if *channels == 1 {
                ExtendedColorType::L8
            } else {
                ExtendedColorType::Rgb8
            };
            BmpEncoder::new(&mut file)
                .encode(bytes, width, height, color)
                .map_err(|e| e.to_string())
        }
        (_, Pixels::Bytes(bytes, _)) => JpegEncoder::new_with_quality(&mut file, 75)
            .encode(bytes, width, height, ExtendedColorType::L8)
            .map_err(|e| e.to_string()),
        (_, Pixels::Float(_) | Pixels::Refused(_)) => {
            unreachable!("only TIFF keeps the floats")
        }
    };
    written
        .and_then(|()| file.flush().map_err(|e| e.to_string()))
        .map_err(failed)?;
    Ok(path)
}

/// discorpy's `save_image` of a 2-D array: `.tif` / `.tiff` keep the 32-bit
/// floats; any other format is stretched from min..max to 0..=255. Returns
/// the path written.
pub fn save_image(
    file_path: impl AsRef<Path>,
    mat: ArrayView2<f32>,
    overwrite: bool,
) -> Result<PathBuf> {
    let path = resolve(&get_path(file_path.as_ref(), false)?)?;
    let pixels = if keeps_floats(&path) {
        Pixels::Float(mat.iter().copied().collect())
    } else {
        Pixels::Bytes(stretch(mat.iter().copied()), 1)
    };
    write(path, overwrite, mat.dim(), &pixels)
}

/// discorpy's `save_image` of a 3-D array `[row, col, channel]`: `.tif` /
/// `.tiff` get the float mean over the shortest axis; any other format is
/// stretched to 0..=255 and holds 2 (gray, alpha), 3 (RGB) or 4 (RGBA)
/// channels where PIL can write them: no gray-alpha as BMP, and as JPEG
/// only RGB, which is an error here. A 4-channel BMP reads back without
/// its alpha. Returns the path written.
pub fn save_image_color(
    file_path: impl AsRef<Path>,
    mat: ArrayView3<f32>,
    overwrite: bool,
) -> Result<PathBuf> {
    let path = resolve(&get_path(file_path.as_ref(), false)?)?;
    if keeps_floats(&path) {
        let mean = mean_shortest(mat);
        let pixels = Pixels::Float(mean.iter().copied().collect());
        return write(path, overwrite, mean.dim(), &pixels);
    }
    let (height, width, channels) = mat.dim();
    let pixels = if (2..=4).contains(&channels) {
        Pixels::Bytes(stretch(mat.iter().copied()), channels)
    } else {
        Pixels::Refused(channels)
    };
    write(path, overwrite, (height, width), &pixels)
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
