//! `find_point_to_point` and `unwarp_color_image_backward` against discorpy
//! (fixtures from `tools/gen_fixtures_util.py`): points within 1e-8
//! relative, images within 1e-5 relative + 1e-6 absolute.

use std::path::PathBuf;

use ndarray::{s, Array1, Array2, Array3, Axis};
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::ndi::{Mode, PadMode};
use orthoscopic::util::{self, OutputOrder, Pad, UnwarpColorOptions};

fn load<A: ReadNpyExt>(name: &str) -> A {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/util")
        .join(format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// `(xcenter, ycenter, list_fact)` of a saved model.
fn model(name: &str) -> (f64, f64, Vec<f64>) {
    let m: Array1<f64> = load(&format!("model_{name}"));
    (m[0], m[1], m.slice(s![2..]).to_vec())
}

fn assert_close(what: &str, got: &Array3<f32>, want: &Array3<f32>) {
    assert_eq!(got.dim(), want.dim(), "{what}: shape");
    for ((i, &g), &w) in got.indexed_iter().zip(want) {
        let (g, w) = (f64::from(g), f64::from(w));
        assert!(
            (g - w).abs() <= 1e-6 + 1e-5 * w.abs(),
            "{what}: element {i:?} got {g}, want {w}"
        );
    }
}

#[test]
fn find_point_to_point_matches() {
    let points: Array2<f64> = load("points");
    for name in ["barrel", "corner", "pincushion"] {
        let (xc, yc, fact) = model(name);
        for (tag, order) in [("xy", OutputOrder::Xy), ("yx", OutputOrder::Yx)] {
            let want: Array2<f64> = load(&format!("points_{tag}_{name}"));
            for (p, w) in points.outer_iter().zip(want.outer_iter()) {
                let got = util::find_point_to_point([p[0], p[1]], xc, yc, &fact, order);
                for c in 0..2 {
                    assert!(
                        (got[c] - w[c]).abs() <= 1e-8 * w[c].abs(),
                        "{name} {tag} point {p}: got {got:?}, want {w}"
                    );
                }
            }
        }
    }
    assert_eq!(OutputOrder::default(), OutputOrder::Xy);
}

#[test]
fn unwarp_color_image_backward_matches() {
    let mat: Array3<f32> = load("colour");
    let sides = |top, bottom, left, right| Pad::Sides {
        top,
        bottom,
        left,
        right,
    };
    // The cases of `colour()` in the generator, in its order.
    let cases = [
        (
            "default",
            "barrel",
            1,
            Mode::Reflect,
            Pad::None,
            PadMode::Constant,
        ),
        (
            "auto",
            "barrel",
            1,
            Mode::Reflect,
            Pad::Auto,
            PadMode::Constant,
        ),
        (
            "auto_corner",
            "corner",
            1,
            Mode::Reflect,
            Pad::Auto,
            PadMode::Edge,
        ),
        (
            "auto_none",
            "pincushion",
            1,
            Mode::Reflect,
            Pad::Auto,
            PadMode::Constant,
        ),
        (
            "all_reflect",
            "barrel",
            3,
            Mode::Nearest,
            Pad::All(5),
            PadMode::Reflect,
        ),
        (
            "all_symmetric",
            "barrel",
            0,
            Mode::Constant,
            Pad::All(4),
            PadMode::Symmetric,
        ),
        (
            "sides_mean",
            "barrel",
            1,
            Mode::Mirror,
            sides(3, 0, 7, 2),
            PadMode::Mean,
        ),
        (
            "sides_ramp",
            "corner",
            5,
            Mode::Wrap,
            sides(1, 6, 0, 4),
            PadMode::LinearRamp,
        ),
        (
            "sides_edge",
            "pincushion",
            2,
            Mode::Reflect,
            sides(0, 0, 9, 0),
            PadMode::Edge,
        ),
        (
            "auto_cubic",
            "barrel",
            4,
            Mode::Mirror,
            Pad::Auto,
            PadMode::Symmetric,
        ),
    ];
    let pads: Array2<i64> = load("colour_pads");
    assert_eq!(pads.nrows(), cases.len());
    for ((name, model_name, order, mode, pad, pad_mode), p) in cases.into_iter().zip(pads.rows()) {
        let (xc, yc, fact) = model(model_name);
        let opt = UnwarpColorOptions {
            order,
            mode,
            pad,
            pad_mode,
        };
        let got = util::unwarp_color_image_backward(mat.view(), xc, yc, &fact, &opt).unwrap();
        // `_calc_pad`: the output grows by exactly discorpy's pad widths.
        let shape = ((24 + p[0] + p[1]) as usize, (32 + p[2] + p[3]) as usize, 3);
        assert_eq!(got.dim(), shape, "{name}");
        assert_close(name, &got, &load(&format!("colour_{name}")));
    }
}

/// The automatic pad is non-zero on every side for one model and zero for
/// another, so both branches of each `_calc_pad` comparison are taken.
#[test]
fn automatic_pads_cover_both_branches() {
    let pads: Array2<i64> = load("colour_pads");
    assert!(pads.row(1).iter().all(|&p| p > 0));
    assert!(pads.row(3).iter().all(|&p| p == 0));
    assert!(pads.row(2).iter().any(|&p| p > 0) && pads.row(2).iter().any(|&p| p == 0));
}

#[test]
fn unwarp_color_image_backward_2d() {
    let mat: Array3<f32> = load("colour");
    let (xc, yc, fact) = model("barrel");
    let want: Array2<f32> = load("colour_2d");
    let opt = UnwarpColorOptions {
        pad: Pad::Auto,
        pad_mode: PadMode::Mean,
        ..UnwarpColorOptions::default()
    };
    let channel = mat.slice(s![.., .., 1..2]);
    let got = util::unwarp_color_image_backward(channel, xc, yc, &fact, &opt).unwrap();
    assert_close("2-D", &got, &want.insert_axis(Axis(2)));
}
