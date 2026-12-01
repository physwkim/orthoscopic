//! `ndi::{pad, pad1d, gradient, fft2, ifft2}` against numpy / scipy.fftpack
//! (fixtures from `tools/gen_fixtures_ndi.py`).

use std::path::PathBuf;

use ndarray::{Array, Array1, Array2, Dimension, Zip};
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::ndi::{self, Complex64, PadMode};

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

/// Exact: the padded values are numpy's to the last bit.
fn pad(tag: &str, mode: PadMode) {
    let mat: Array2<f32> = load("pad_mat");
    for (case, width) in [
        ("narrow", [(3, 5), (4, 2)]),
        ("wide", [(20, 11), (13, 30)]),
        ("onesided", [(0, 0), (2, 0)]),
    ] {
        let got = ndi::pad(mat.view(), width, mode).unwrap();
        assert_eq!(
            got,
            load::<Array2<f32>>(&format!("pad_mat_{tag}_{case}")),
            "{case}"
        );
    }
    // An edge sample of 0 changes how numpy computes every ramp of that side.
    for name in ["single", "zero", "dot", "big"] {
        let mat: Array2<f32> = load(&format!("pad_{name}"));
        let got = ndi::pad(mat.view(), [(2, 3), (1, 4)], mode).unwrap();
        assert_eq!(
            got,
            load::<Array2<f32>>(&format!("pad_{name}_{tag}")),
            "{name}"
        );
    }
    let line: Array1<f64> = load("pad_line");
    for (case, width) in [("narrow", (4, 4)), ("wide", (25, 13))] {
        let got = ndi::pad1d(line.view(), width, mode).unwrap();
        assert_eq!(
            got,
            load::<Array1<f64>>(&format!("pad_line_{tag}_{case}")),
            "{case}"
        );
    }
}

#[test]
fn pad_constant() {
    pad("constant", PadMode::Constant);
}

#[test]
fn pad_edge() {
    pad("edge", PadMode::Edge);
}

#[test]
fn pad_reflect() {
    pad("reflect", PadMode::Reflect);
}

#[test]
fn pad_symmetric() {
    pad("symmetric", PadMode::Symmetric);
}

#[test]
fn pad_mean() {
    pad("mean", PadMode::Mean);
}

#[test]
fn pad_linear_ramp() {
    pad("linear_ramp", PadMode::LinearRamp);
}

fn gradient(name: &str) {
    let mat: Array2<f32> = load(&format!("gradient_{name}_mat"));
    let (d_row, d_col) = ndi::gradient(mat.view()).unwrap();
    assert_close("d/drow", &d_row, &load(&format!("gradient_{name}_row")));
    assert_close("d/dcol", &d_col, &load(&format!("gradient_{name}_col")));
}

#[test]
fn gradient_odd() {
    gradient("odd");
}

#[test]
fn gradient_even() {
    gradient("even");
}

#[test]
fn gradient_thin() {
    gradient("thin");
}

#[test]
fn gradient_rejects_single_sample_axis() {
    assert!(ndi::gradient(Array2::<f32>::zeros((1, 5)).view()).is_err());
}

fn load_complex(name: &str) -> Array2<Complex64> {
    let re: Array2<f64> = load(&format!("{name}_re"));
    let im: Array2<f64> = load(&format!("{name}_im"));
    Zip::from(&re)
        .and(&im)
        .map_collect(|&r, &i| Complex64::new(r, i))
}

fn fft(name: &str) {
    let mat = load_complex(&format!("fft_{name}_in"));
    for (tag, got) in [
        ("fft2", ndi::fft2(mat.view())),
        ("ifft2", ndi::ifft2(mat.view())),
    ] {
        let want = load_complex(&format!("fft_{name}_{tag}"));
        assert_close(tag, &got.mapv(|v| v.re), &want.mapv(|v| v.re));
        assert_close(tag, &got.mapv(|v| v.im), &want.mapv(|v| v.im));
    }
}

#[test]
fn fft_even() {
    fft("even");
}

#[test]
fn fft_odd() {
    fft("odd");
}

#[test]
fn fft_prime() {
    fft("prime");
}

#[test]
fn pad_wrap() {
    pad("wrap", PadMode::Wrap);
}

#[test]
fn pad_maximum() {
    pad("maximum", PadMode::Maximum);
}

#[test]
fn pad_minimum() {
    pad("minimum", PadMode::Minimum);
}

#[test]
fn pad_median() {
    pad("median", PadMode::Median);
}
