//! `ndi::{label, find_objects, sum_labels, center_of_mass}` against scipy
//! (fixtures from `tools/gen_fixtures_ndi.py`).

use std::path::PathBuf;

use ndarray::{Array, Array1, Array2, Dimension};
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::ndi;

fn load<A: ReadNpyExt>(name: &str) -> A {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/ndi")
        .join(format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// 1e-5 relative + 1e-6 absolute; NaN matches NaN.
fn assert_close<T: Copy + Into<f64>, D: Dimension>(
    what: &str,
    got: &Array<T, D>,
    want: &Array<T, D>,
) {
    assert_eq!(got.shape(), want.shape(), "{what}: shape");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let (g, w): (f64, f64) = (g.into(), w.into());
        let ok = (g.is_nan() && w.is_nan()) || (g - w).abs() <= 1e-6 + 1e-5 * w.abs();
        assert!(ok, "{what}: element {i}: got {g}, want {w}");
    }
}

fn objects_of(labels: &Array2<i32>) -> Array2<i32> {
    let boxes = ndi::find_objects(labels.view());
    let mut out = Array2::from_elem((boxes.len(), 4), -1);
    for (k, b) in boxes.iter().enumerate() {
        if let Some((rows, cols)) = b {
            let flat = [rows.start, rows.end, cols.start, cols.end];
            for (o, v) in out.row_mut(k).iter_mut().zip(flat) {
                *o = v as i32;
            }
        }
    }
    out
}

fn check(name: &str) {
    let mat: Array2<f32> = load(&format!("measure_{name}_mat"));
    let weights: Array2<f32> = load(&format!("measure_{name}_weights"));
    let want_labels: Array2<i32> = load(&format!("measure_{name}_labels"));
    let (labels, count) = ndi::label(mat.view());
    assert_eq!(labels, want_labels, "labels");
    assert_eq!(
        count as i32,
        want_labels.iter().copied().max().unwrap_or(0),
        "count"
    );
    let want_objects: Array2<i32> = load(&format!("measure_{name}_objects"));
    assert_eq!(objects_of(&labels), want_objects, "find_objects");

    let index: Vec<i32> = (1..=count as i32).collect();
    for (image, tag) in [(&mat, ""), (&weights, "w")] {
        let sum = ndi::sum_labels(image.view(), labels.view(), &index).unwrap();
        let want: Array1<f64> = load(&format!("measure_{name}_{tag}sum"));
        assert_close(&format!("{tag}sum"), &Array1::from_vec(sum), &want);
        let com = ndi::center_of_mass(image.view(), labels.view(), &index).unwrap();
        let want: Array2<f64> = load(&format!("measure_{name}_{tag}com"));
        assert_close(&format!("{tag}com"), &com, &want);
    }
}

#[test]
fn even_border() {
    check("even_border");
}

#[test]
fn odd_border() {
    check("odd_border");
}

#[test]
fn wide_inner() {
    check("wide_inner");
}

#[test]
fn tall_inner() {
    check("tall_inner");
}

#[test]
fn u_shapes() {
    check("u_shapes");
}

#[test]
fn empty() {
    check("empty");
}

/// A label that does not occur and index entries outside the label range.
#[test]
fn absent_labels() {
    let mat: Array2<f32> = load("measure_even_border_mat");
    let labels: Array2<i32> = load("measure_gap_labels");
    let index: Array1<i32> = load("measure_gap_index");
    let index = index.to_vec();
    let want_objects: Array2<i32> = load("measure_gap_objects");
    assert_eq!(objects_of(&labels), want_objects, "find_objects");
    let sum = ndi::sum_labels(mat.view(), labels.view(), &index).unwrap();
    assert_close("sum", &Array1::from_vec(sum), &load("measure_gap_sum"));
    let com = ndi::center_of_mass(mat.view(), labels.view(), &index).unwrap();
    assert_close("com", &com, &load("measure_gap_com"));
}

#[test]
fn shape_mismatch_is_rejected() {
    let mat = Array2::<f32>::zeros((3, 4));
    let labels = Array2::<i32>::zeros((4, 3));
    assert!(ndi::sum_labels(mat.view(), labels.view(), &[1]).is_err());
    assert!(ndi::center_of_mass(mat.view(), labels.view(), &[1]).is_err());
}
