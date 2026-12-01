//! `losa::load_image` / `save_image` against discorpy (fixtures from
//! `tools/gen_fixtures_losa.py`): PNG, TIFF and BMP to the bit, JPEG within
//! the codec difference each test states.
#![cfg(feature = "io")]

use std::path::{Path, PathBuf};

use ndarray::{s, Array2, Array3, Axis};
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::losa;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/losa")
        .join(name)
}

fn npy<A: ReadNpyExt>(name: &str) -> A {
    let path = fixture(&format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Where the files go that `gen_fixtures_losa.py --check` reads back.
fn written(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("losa_written");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// `(file name, dimensions of what PIL gives)` of every fixture image.
fn images() -> Vec<(String, u64)> {
    let text = std::fs::read_to_string(fixture("images.json")).unwrap();
    let list: serde_json::Value = serde_json::from_str(&text).unwrap();
    list.as_array()
        .unwrap()
        .iter()
        .map(|item| {
            (
                item[0].as_str().unwrap().to_string(),
                item[1].as_u64().unwrap(),
            )
        })
        .collect()
}

/// `(max, mean)` of the absolute difference.
fn difference(got: &Array2<f32>, want: &Array2<f32>) -> (f32, f32) {
    assert_eq!(got.dim(), want.dim());
    let diff = (got - want).mapv(f32::abs);
    (
        diff.iter().copied().fold(0.0, f32::max),
        diff.mean().unwrap(),
    )
}

#[test]
fn load_image_png_tiff_bmp_identical() {
    let mut count = 0;
    for (name, ndim) in images() {
        if name.ends_with(".jpg") {
            continue;
        }
        let tag = format!("image_{}", name.replace('.', "_"));
        let want: Array2<f32> = npy(&format!("{tag}_avg"));
        assert_eq!(losa::load_image(fixture(&name)).unwrap(), want, "{name}");
        let color = losa::load_image_color(fixture(&name)).unwrap();
        if ndim == 3 {
            let raw: Array3<f32> = npy(&format!("{tag}_raw"));
            assert_eq!(color, raw, "{name}: channels");
        } else {
            assert_eq!(color, want.insert_axis(Axis(2)), "{name}: one channel");
        }
        count += 1;
    }
    assert_eq!(count, 63);
}

/// The TIFF kinds PIL has no mode for, separate planes, and the one it
/// turns by its Orientation.
#[test]
fn load_image_tiff_refused() {
    let text = std::fs::read_to_string(fixture("tiff_refused.json")).unwrap();
    let names: Vec<String> = serde_json::from_str(&text).unwrap();
    assert_eq!(names.len(), 14);
    for name in names {
        assert!(losa::load_image_color(fixture(&name)).is_err(), "{name}");
    }
}

/// The JPEG decoder is not PIL's libjpeg: the limits are the differences
/// measured, in gray levels.
#[test]
fn load_image_jpeg_difference() {
    for (file, expect, limit) in [
        ("gray.jpg", "image_gray_jpg_avg", 0.0),
        ("saved.jpg", "saved_jpg", 1.0),
        ("saved_smooth.jpg", "saved_smooth_jpg", 1.0),
        ("rgb.jpg", "image_rgb_jpg_avg", 1.0),
    ] {
        let want: Array2<f32> = npy(expect);
        let got = losa::load_image(fixture(file)).unwrap();
        let (max, mean) = difference(&got, &want);
        println!("{file}: max |diff| = {max}, mean = {mean:.4}");
        assert!(max <= limit, "{file}: max |diff| = {max}");
    }
    let raw: Array3<f32> = npy("image_rgb_jpg_raw");
    let got = losa::load_image_color(fixture("rgb.jpg")).unwrap();
    let max = (&got - &raw).iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!("rgb.jpg channels: max |diff| = {max}");
    assert!(max <= 3.0, "rgb.jpg channels: max |diff| = {max}");
}

/// CMYK stays four channels, as PIL has it, not the RGB of them.
#[test]
fn load_image_jpeg_cmyk_difference() {
    let raw: Array3<f32> = npy("image_cmyk_jpg_raw");
    let got = losa::load_image_color(fixture("cmyk.jpg")).unwrap();
    assert_eq!(got.dim(), (12, 16, 4));
    let max = (&got - &raw).iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!("cmyk.jpg channels: max |diff| = {max}");
    assert!(max <= 1.0, "cmyk.jpg channels: max |diff| = {max}");
    let want: Array2<f32> = npy("image_cmyk_jpg_avg");
    let (max, mean) = difference(&losa::load_image(fixture("cmyk.jpg")).unwrap(), &want);
    println!("cmyk.jpg: max |diff| = {max}, mean = {mean:.4}");
    assert!(max <= 1.0, "cmyk.jpg: max |diff| = {max}");
}

#[test]
fn save_image_tiff_keeps_floats() {
    let mat: Array2<f32> = npy("save_mat");
    let path = losa::save_image(written("rust.tif"), mat.view(), true).unwrap();
    assert_eq!(path, written("rust.tif").canonicalize().unwrap());
    assert_eq!(losa::load_image(&path).unwrap(), mat);
    assert_eq!(losa::load_image(fixture("saved.tif")).unwrap(), mat);
}

#[test]
fn save_image_png_bmp_identical_pixels() {
    let mat: Array2<f32> = npy("save_mat");
    for ext in ["png", "bmp"] {
        let want: Array2<f32> = npy(&format!("saved_{ext}"));
        let path = losa::save_image(written(&format!("rust.{ext}")), mat.view(), true).unwrap();
        assert_eq!(losa::load_image(&path).unwrap(), want, "{ext}");
        let theirs = losa::load_image(fixture(&format!("saved.{ext}"))).unwrap();
        assert_eq!(theirs, want, "discorpy's {ext}");
    }
    // An upper-case suffix is not a TIFF to discorpy: 8-bit data.
    let want: Array2<f32> = npy("saved_png");
    let path = losa::save_image(written("rust_upper.TIF"), mat.view(), true).unwrap();
    assert_eq!(losa::load_image(&path).unwrap(), want);
}

/// A constant image is cast, not stretched.
#[test]
fn save_image_flat() {
    let flat: Array2<f32> = npy("save_flat");
    let want: Array2<f32> = npy("saved_flat_png");
    let path = losa::save_image(written("rust_flat.png"), flat.view(), true).unwrap();
    assert_eq!(losa::load_image(&path).unwrap(), want);
}

/// The JPEG encoder is not PIL's either; both write quality 75. The limits
/// are the differences measured after decoding, in gray levels.
#[test]
fn save_image_jpeg_difference() {
    for (source, file, expect, limit) in [
        ("save_mat", "rust.jpg", "saved_jpg", 6.0),
        ("save_smooth", "rust_smooth.jpg", "saved_smooth_jpg", 4.0),
    ] {
        let mat: Array2<f32> = npy(source);
        let want: Array2<f32> = npy(expect);
        let path = losa::save_image(written(file), mat.view(), true).unwrap();
        let (max, mean) = difference(&losa::load_image(&path).unwrap(), &want);
        println!("{file}: max |diff| = {max}, mean = {mean:.4}");
        assert!(max <= limit, "{file}: max |diff| = {max}");
    }
}

/// Two, three and four channels are PIL's LA, RGB and RGBA; the BMP of
/// four reads back as three.
#[test]
fn save_image_color_png_bmp_identical_pixels() {
    let color: Array3<f32> = npy("save_color");
    for (mode, ext) in [
        ("la", "png"),
        ("rgb", "png"),
        ("rgb", "bmp"),
        ("rgba", "png"),
        ("rgba", "bmp"),
    ] {
        let mat = color.slice(s![.., .., ..mode.len()]);
        let want: Array3<f32> = npy(&format!("saved_{mode}_{ext}"));
        let name = format!("rust_{mode}.{ext}");
        let path = losa::save_image_color(written(&name), mat, true).unwrap();
        assert_eq!(losa::load_image_color(&path).unwrap(), want, "{name}");
        let theirs = losa::load_image_color(fixture(&format!("saved_{mode}.{ext}"))).unwrap();
        assert_eq!(theirs, want, "discorpy's {mode}.{ext}");
    }
    // An upper-case suffix is not a TIFF to discorpy: 8-bit data.
    for mode in ["la", "rgb", "rgba"] {
        let mat = color.slice(s![.., .., ..mode.len()]);
        let want: Array3<f32> = npy(&format!("saved_{mode}_png"));
        let name = format!("rust_{mode}.TIF");
        let path = losa::save_image_color(written(&name), mat, true).unwrap();
        assert_eq!(losa::load_image_color(&path).unwrap(), want, "{name}");
    }
}

/// A TIFF gets the float mean over the shortest axis, summed as numpy
/// sums it: nine channels in pairs.
#[test]
fn save_image_color_tiff_mean() {
    let color: Array3<f32> = npy("save_color");
    let nine: Array3<f32> = npy("save_nine");
    for (name, mat) in [
        ("rgb", color.slice(s![.., .., ..3])),
        ("rows", color.slice(s![..2, .., ..])),
        ("cols", color.view().permuted_axes([0, 2, 1])),
        ("nine", nine.view()),
    ] {
        let want: Array2<f32> = npy(&format!("saved_{name}_tif"));
        let file = format!("rust_{name}.tif");
        let path = losa::save_image_color(written(&file), mat, true).unwrap();
        assert_eq!(losa::load_image(&path).unwrap(), want, "{name}");
    }
    let want: Array2<f32> = npy("saved_rgb_tif");
    assert_eq!(losa::load_image(fixture("saved_rgb.tif")).unwrap(), want);
}

/// What PIL makes no image of (one or five channels) or does not write in
/// the format, and the RGB JPEG, which PIL writes with half the chroma
/// resolution and the encoder here cannot; no file is left.
#[test]
fn save_image_color_errors() {
    let nine: Array3<f32> = npy("save_nine");
    for (name, channels) in [
        ("rust_la.bmp", 2),
        ("rust_la.jpg", 2),
        ("rust_rgba.jpg", 4),
        ("rust_rgb.jpg", 3),
        ("rust_rgb.jpeg", 3),
        ("rust_one.png", 1),
        ("rust_five.png", 5),
        ("rust_rgb.xyz", 3),
    ] {
        let mat = nine.slice(s![.., .., ..channels]);
        let _ = std::fs::remove_file(written(name));
        assert!(
            losa::save_image_color(written(name), mat, true).is_err(),
            "{name}"
        );
        assert!(!written(name).exists(), "{name}");
    }
}

#[test]
fn save_image_without_overwrite_numbers_the_files() {
    let dir = written("image_names");
    let _ = std::fs::remove_dir_all(&dir);
    let mat = Array2::<f32>::from_shape_fn((4, 5), |(i, j)| (i * 5 + j) as f32);
    let names: Vec<String> = (0..3)
        .map(|_| {
            let path = losa::save_image(dir.join("sub/a.png"), mat.view(), false).unwrap();
            path.file_name().unwrap().to_string_lossy().into_owned()
        })
        .collect();
    assert_eq!(names, ["a.png", "a_0000.png", "a_0001.png"]);
}

#[test]
fn image_errors() {
    let mat = Array2::<f32>::zeros((4, 5));
    assert!(losa::load_image(fixture("missing.png")).is_err());
    assert!(losa::load_image(fixture("coef.txt")).is_err());
    assert!(losa::load_image_color(fixture("data.hdf")).is_err());
    assert!(losa::save_image(written("rust.xyz"), mat.view(), true).is_err());
}
