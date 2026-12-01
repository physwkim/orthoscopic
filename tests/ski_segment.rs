//! `ski::{threshold_otsu, clear_border, opening_disk1, axis_lengths}` against
//! scikit-image (fixtures from `tools/gen_fixtures_ski.py`).

use std::path::PathBuf;

use ndarray::{Array1, Array2};
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::ski;

fn load<A: ReadNpyExt>(name: &str) -> A {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/ski")
        .join(format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The threshold is a bin centre, so it must be the identical `f32`.
fn otsu(name: &str) {
    let mat: Array2<f32> = load(&format!("otsu_{name}_mat"));
    for nbins in [512, 256] {
        let want: Array1<f32> = load(&format!("otsu_{name}_{nbins}"));
        let got = ski::threshold_otsu(mat.view(), nbins).unwrap();
        assert_eq!(got, want[0], "nbins {nbins}");
    }
}

#[test]
fn otsu_dots() {
    otsu("dots");
}

#[test]
fn otsu_denoised() {
    otsu("denoised");
}

#[test]
fn otsu_odd() {
    otsu("odd");
}

/// Integer-valued pixels, which sit on bin edges.
#[test]
fn otsu_ints() {
    otsu("ints");
}

/// A narrow range on a large offset.
#[test]
fn otsu_offset() {
    otsu("offset");
}

#[test]
fn otsu_two_values() {
    otsu("two_values");
}

/// An image of one value returns that value.
#[test]
fn otsu_flat() {
    otsu("flat");
}

#[test]
fn otsu_rejects_bad_input() {
    let mut mat: Array2<f32> = load("otsu_odd_mat");
    assert!(ski::threshold_otsu(mat.view(), 1).is_err());
    mat[[3, 4]] = f32::NAN;
    assert!(ski::threshold_otsu(mat.view(), 512).is_err());
    assert!(ski::threshold_otsu(Array2::<f32>::zeros((0, 3)).view(), 512).is_err());
}

fn border(name: &str) {
    let mat: Array2<f32> = load(&format!("border_{name}_mat"));
    let want: Array2<f32> = load(&format!("border_{name}_cleared"));
    assert_eq!(ski::clear_border(mat.view()), want);
}

#[test]
fn clear_border_even_border() {
    border("even_border");
}

#[test]
fn clear_border_odd_border() {
    border("odd_border");
}

#[test]
fn clear_border_wide_inner() {
    border("wide_inner");
}

#[test]
fn clear_border_tall_inner() {
    border("tall_inner");
}

/// Diagonal joins, neighbouring labels of different value, non-integers.
#[test]
fn clear_border_mixed() {
    border("mixed");
}

#[test]
fn clear_border_single_row() {
    border("single_row");
}

fn opening(name: &str) {
    let mat: Array2<f32> = load(&format!("opening_{name}_mat"));
    let want: Array2<f32> = load(&format!("opening_{name}_opened"));
    assert_eq!(ski::opening_disk1(mat.view()), want);
}

#[test]
fn opening_even_border() {
    opening("even_border");
}

#[test]
fn opening_odd_border() {
    opening("odd_border");
}

#[test]
fn opening_wide_inner() {
    opening("wide_inner");
}

#[test]
fn opening_tall_inner() {
    opening("tall_inner");
}

#[test]
fn opening_grey() {
    opening("grey");
}

#[test]
fn opening_single_row() {
    opening("single_row");
}

/// 1e-5 relative + 1e-6 absolute on both lengths.
fn axes(name: &str) {
    let mat: Array2<f32> = load(&format!("axes_{name}_mat"));
    let want: Array1<f64> = load(&format!("axes_{name}_lengths"));
    let (major, minor) = ski::axis_lengths(mat.view()).unwrap();
    for (what, g, w) in [("major", major, want[0]), ("minor", minor, want[1])] {
        assert!(
            (g - w).abs() <= 1e-6 + 1e-5 * w.abs(),
            "{what}: got {g}, want {w}"
        );
    }
}

#[test]
fn axes_disk() {
    axes("disk");
}

#[test]
fn axes_ellipse() {
    axes("ellipse");
}

#[test]
fn axes_pixel() {
    axes("pixel");
}

#[test]
fn axes_row_line() {
    axes("row_line");
}

#[test]
fn axes_diagonal() {
    axes("diagonal");
}

#[test]
fn axes_square2() {
    axes("square2");
}

/// Several components under one label form one region.
#[test]
fn axes_blobs() {
    axes("blobs");
}

/// `regionprops(mat)[0]` is the smallest label.
#[test]
fn axes_two_labels() {
    axes("two_labels");
}

#[test]
fn axes_rejects_unlabelled_image() {
    assert!(ski::axis_lengths(Array2::<f32>::zeros((4, 4)).view()).is_err());
}
