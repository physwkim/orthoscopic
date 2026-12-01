//! `ndi::{gaussian_filter, gaussian_filter1d, median_filter}` against scipy
//! (fixtures from `tools/gen_fixtures_ndi.py`).

use std::path::PathBuf;

use ndarray::{Array, Array1, Array2, Dimension};
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::ndi::{self, Extend};

fn load<A: ReadNpyExt>(name: &str) -> A {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/ndi")
        .join(format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// 1e-5 relative + 1e-6 absolute.
fn assert_close<T: Copy + Into<f64>, D: Dimension>(
    what: &str,
    got: &Array<T, D>,
    want: &Array<T, D>,
) {
    assert_eq!(got.shape(), want.shape(), "{what}: shape");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let (g, w): (f64, f64) = (g.into(), w.into());
        assert!(
            (g - w).abs() <= 1e-6 + 1e-5 * w.abs(),
            "{what}: element {i}: got {g}, want {w}"
        );
    }
}

fn gaussian(name: &str) {
    let mat: Array2<f32> = load(&format!("filters_{name}_mat"));
    for (tag, sigma, mode) in [
        ("gauss3_reflect", 3.0, Extend::Reflect),
        ("gauss3_nearest", 3.0, Extend::Nearest),
        ("gauss1p5_nearest", 1.5, Extend::Nearest),
    ] {
        let got = ndi::gaussian_filter(mat.view(), sigma, mode).unwrap();
        assert_close(tag, &got, &load(&format!("filters_{name}_{tag}")));
    }
}

/// The median is a selection, so the output must be identical.
fn median(name: &str) {
    let mat: Array2<f32> = load(&format!("filters_{name}_mat"));
    for (tag, size) in [("median51", (51, 51)), ("median5", (5, 5))] {
        let got = ndi::median_filter(mat.view(), size).unwrap();
        let want: Array2<f32> = load(&format!("filters_{name}_{tag}"));
        assert_eq!(got, want, "{tag}");
    }
    let got = ndi::median_filter(mat.mapv(f32::abs).view(), (2, 2)).unwrap();
    let want: Array2<f32> = load(&format!("filters_{name}_median2x2"));
    assert_eq!(got, want, "median2x2");
}

fn gaussian_line(name: &str) {
    let line: Array1<f64> = load(&format!("filters_{name}_line"));
    for (tag, sigma) in [("gauss3", 3.0), ("gauss2", 2.0), ("gauss0p7", 0.7)] {
        let got = ndi::gaussian_filter1d(line.view(), sigma, Extend::Reflect).unwrap();
        assert_close(tag, &got, &load(&format!("filters_{name}_line_{tag}")));
    }
}

#[test]
fn gaussian_even() {
    gaussian("even");
}

#[test]
fn gaussian_odd() {
    gaussian("odd");
}

/// The image is smaller than the kernel radius.
#[test]
fn gaussian_tiny() {
    gaussian("tiny");
}

#[test]
fn median_even() {
    median("even");
}

#[test]
fn median_odd() {
    median("odd");
}

/// The window is larger than the image.
#[test]
fn median_tiny() {
    median("tiny");
}

#[test]
fn gaussian_line_long() {
    gaussian_line("long");
}

#[test]
fn gaussian_line_short() {
    gaussian_line("short");
}

#[test]
fn zero_sigma_returns_input() {
    let mat: Array2<f32> = load("filters_tiny_mat");
    assert_eq!(
        ndi::gaussian_filter(mat.view(), 0.0, Extend::Reflect).unwrap(),
        mat
    );
}

#[test]
fn bad_arguments_are_rejected() {
    let mat: Array2<f32> = load("filters_tiny_mat");
    assert!(ndi::gaussian_filter(mat.view(), -1.0, Extend::Reflect).is_err());
    assert!(ndi::gaussian_filter(mat.view(), f64::NAN, Extend::Reflect).is_err());
    assert!(ndi::median_filter(mat.view(), (0, 3)).is_err());
}
