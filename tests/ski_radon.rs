//! `ski::radon` against scikit-image (fixtures from
//! `tools/gen_fixtures_ski.py`).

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

/// Compares one sinogram to 1e-5 relative + 1e-6 absolute.
fn check(kind: &str, name: &str, tag: &str, circle: bool) {
    let mat: Array2<f32> = load(&format!("radon_{kind}_{name}_mat"));
    let theta: Array1<f64> = load(&format!("radon_{kind}_{name}_{tag}_theta"));
    let want: Array2<f32> = load(&format!("radon_{kind}_{name}_{tag}"));
    let got = ski::radon(mat.view(), &theta.to_vec(), circle).unwrap();
    assert_eq!(got.dim(), want.dim(), "{tag}: shape");
    for ((at, &g), &w) in got.indexed_iter().zip(want.iter()) {
        let (g, w) = (f64::from(g), f64::from(w));
        assert!(
            (g - w).abs() <= 1e-6 + 1e-5 * w.abs(),
            "{tag}: {at:?} (angle {}): got {g}, want {w}",
            theta[at.1]
        );
    }
}

fn circle(name: &str) {
    for tag in ["hor", "ver", "fine", "axes"] {
        check("circle", name, tag, true);
    }
}

fn full(name: &str) {
    for tag in ["hor", "ver"] {
        check("full", name, tag, false);
    }
}

#[test]
fn circle_even() {
    circle("even");
}

#[test]
fn circle_odd() {
    circle("odd");
}

/// Non-square input is cropped to the centred square.
#[test]
fn circle_wide() {
    check("circle", "wide", "hor", true);
}

#[test]
fn circle_tall() {
    check("circle", "tall", "hor", true);
}

#[test]
fn full_even_border() {
    full("even_border");
}

#[test]
fn full_odd_border() {
    full("odd_border");
}

#[test]
fn full_wide_inner() {
    full("wide_inner");
}

#[test]
fn full_tall_inner() {
    full("tall_inner");
}

#[test]
fn empty_image_is_rejected() {
    assert!(ski::radon(Array2::<f32>::zeros((0, 4)).view(), &[0.0], true).is_err());
}
