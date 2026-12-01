//! `ndi::{map_coordinates, zoom, rotate}` against scipy (fixtures from
//! `tools/gen_fixtures_ndi.py`).

use std::path::PathBuf;

use ndarray::{Array, Array1, Array2, Dimension};
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::ndi::{self, Mode};

const GRID_MODES: [(&str, Mode); 2] = [
    ("grid-wrap", Mode::GridWrap),
    ("grid-constant", Mode::GridConstant),
];

const MODES: [(&str, Mode); 7] = [
    ("reflect", Mode::Reflect),
    ("nearest", Mode::Nearest),
    ("constant", Mode::Constant),
    ("mirror", Mode::Mirror),
    ("wrap", Mode::Wrap),
    GRID_MODES[0],
    GRID_MODES[1],
];

fn load<A: ReadNpyExt>(name: &str) -> A {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/ndi")
        .join(format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The element furthest outside 1e-5 relative + 1e-6 absolute, if any.
fn worst<T: Copy + Into<f64>, D: Dimension>(
    got: &Array<T, D>,
    want: &Array<T, D>,
) -> Option<(usize, String)> {
    assert_eq!(got.shape(), want.shape(), "shape");
    let mut worst: Option<(f64, usize, String)> = None;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let (g, w): (f64, f64) = (g.into(), w.into());
        let excess = (g - w).abs() - (1e-6 + 1e-5 * w.abs());
        if excess > 0.0 && worst.as_ref().is_none_or(|(e, ..)| excess > *e) {
            worst = Some((excess, i, format!("element {i}: got {g}, want {w}")));
        }
    }
    worst.map(|(_, i, msg)| (i, msg))
}

fn assert_close<T: Copy + Into<f64>, D: Dimension>(
    what: &str,
    got: &Array<T, D>,
    want: &Array<T, D>,
) {
    if let Some((_, msg)) = worst(got, want) {
        panic!("{what}: {msg}");
    }
}

/// Every order 0..=5 with every mode, on coordinates inside, outside and on
/// the edges.
fn all_orders_and_modes(name: &str) {
    let mat: Array2<f32> = load(&format!("interp_{name}_mat"));
    let ys: Array1<f64> = load(&format!("interp_{name}_ys"));
    let xs: Array1<f64> = load(&format!("interp_{name}_xs"));
    let (ys, xs) = (ys.to_vec(), xs.to_vec());
    let mut failures = Vec::new();
    for order in 0..=5 {
        for (tag, mode) in MODES {
            let got = ndi::map_coordinates(mat.view(), &ys, &xs, order, mode).unwrap();
            let want: Array1<f32> = load(&format!("interp_{name}_o{order}_{tag}"));
            if let Some((i, msg)) = worst(&Array1::from_vec(got), &want) {
                failures.push(format!(
                    "order {order} {tag}: {msg} at y={} x={}",
                    ys[i], xs[i]
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn map_coordinates_grid() {
    all_orders_and_modes("grid");
}

#[test]
fn map_coordinates_small() {
    all_orders_and_modes("small");
}

/// A single-row image.
#[test]
fn map_coordinates_row() {
    all_orders_and_modes("row");
}

/// The grid modes in one dtype, on coordinates up to five periods outside
/// and on every integer and half-integer on the way.
fn grid_modes<T>(name: &str, dtype: &str)
where
    T: ndi::Sample + Into<f64>,
    Array2<T>: ReadNpyExt,
    Array1<T>: ReadNpyExt,
{
    let mat: Array2<T> = load(&format!("interp_gm_{name}_mat_{dtype}"));
    let ys: Array1<f64> = load(&format!("interp_gm_{name}_ys"));
    let xs: Array1<f64> = load(&format!("interp_gm_{name}_xs"));
    let (ys, xs) = (ys.to_vec(), xs.to_vec());
    let mut failures = Vec::new();
    for (tag, mode) in GRID_MODES {
        let mut max_diff = 0.0f64;
        for order in 0..=5 {
            let got = ndi::map_coordinates(mat.view(), &ys, &xs, order, mode).unwrap();
            let got = Array1::from_vec(got);
            let want: Array1<T> = load(&format!("interp_gm_{name}_o{order}_{tag}_{dtype}"));
            for (&g, &w) in got.iter().zip(&want) {
                max_diff = max_diff.max((g.into() - w.into()).abs());
            }
            if let Some((i, msg)) = worst(&got, &want) {
                failures.push(format!(
                    "order {order} {tag}: {msg} at y={} x={}",
                    ys[i], xs[i]
                ));
            }
        }
        println!("{name} {dtype} {tag}: max |difference| {max_diff:e}");
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn map_coordinates_grid_modes_odd() {
    grid_modes::<f32>("odd", "f32");
    grid_modes::<f64>("odd", "f64");
}

#[test]
fn map_coordinates_grid_modes_even() {
    grid_modes::<f32>("even", "f32");
    grid_modes::<f64>("even", "f64");
}

/// discorpy's unwarping call: one clipped coordinate per output pixel.
#[test]
fn map_coordinates_unwarp() {
    let mat: Array2<f32> = load("interp_unwarp_mat");
    let ys: Array1<f64> = load("interp_unwarp_ys");
    let xs: Array1<f64> = load("interp_unwarp_xs");
    let (ys, xs) = (ys.to_vec(), xs.to_vec());
    for (order, tag, mode) in [
        (1, "reflect", Mode::Reflect),
        (3, "reflect", Mode::Reflect),
        (3, "nearest", Mode::Nearest),
    ] {
        let got = ndi::map_coordinates(mat.view(), &ys, &xs, order, mode).unwrap();
        let want: Array1<f32> = load(&format!("interp_unwarp_o{order}_{tag}"));
        assert_close(
            &format!("order {order} {tag}"),
            &Array1::from_vec(got),
            &want,
        );
    }
}

#[test]
fn map_coordinates_rejects_bad_arguments() {
    let mat: Array2<f32> = load("interp_small_mat");
    assert!(ndi::map_coordinates(mat.view(), &[0.0], &[0.0], 6, Mode::Reflect).is_err());
    assert!(ndi::map_coordinates(mat.view(), &[0.0, 1.0], &[0.0], 1, Mode::Reflect).is_err());
}

fn zoom(name: &str) {
    let data: Array1<f64> = load(&format!("zoom_{name}_in"));
    let factor: Array1<f64> = load(&format!("zoom_{name}_factor"));
    let want: Array1<f64> = load(&format!("zoom_{name}_out"));
    let got = ndi::zoom(data.view(), factor[0]).unwrap();
    assert_close("zoom", &got, &want);
}

#[test]
fn zoom_down64() {
    zoom("down64");
}

#[test]
fn zoom_down45() {
    zoom("down45");
}

#[test]
fn zoom_up() {
    zoom("up");
}

#[test]
fn zoom_same() {
    zoom("same");
}

#[test]
fn zoom_odd() {
    zoom("odd");
}

fn rotate(name: &str) {
    let mat: Array2<f32> = load(&format!("rotate_{name}_in"));
    let mut failures = Vec::new();
    for (tag, angle) in [
        ("p90", 90.0),
        ("m17p5", -17.5),
        ("p30", 30.0),
        ("p180", 180.0),
        ("p45", 45.0),
        ("m270", -270.0),
        ("p3", 3.0),
    ] {
        let got = ndi::rotate(mat.view(), angle).unwrap();
        let want: Array2<f32> = load(&format!("rotate_{name}_{tag}"));
        if let Some((_, msg)) = worst(&got, &want) {
            failures.push(format!("{tag}: {msg}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn rotate_mask() {
    rotate("mask");
}

#[test]
fn rotate_grey() {
    rotate("grey");
}

#[test]
fn rotate_tall() {
    rotate("tall");
}
