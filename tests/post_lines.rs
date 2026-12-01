//! The point functions of `post` against discorpy (fixtures from
//! `tools/gen_fixtures_post.py`): mapped points and residuals within 1e-8
//! relative, the minimiser-based `unwarp_line_backward` within 1e-6.

use std::path::PathBuf;

use ndarray::{s, Array1, Array2};
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::post;

const MODELS: [&str; 4] = ["weak", "strong", "clipped", "long"];

fn load<A: ReadNpyExt>(name: &str) -> A {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/post")
        .join(format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// `(xcenter, ycenter, list_fact)` of a saved model.
fn model(name: &str) -> (f64, f64, Vec<f64>) {
    let m: Array1<f64> = load(name);
    (m[0], m[1], m.slice(s![2..]).to_vec())
}

/// The lines saved as one point array plus their lengths.
fn lines(points: &str, lengths: &str) -> Vec<Array2<f64>> {
    let points: Array2<f64> = load(points);
    let lengths: Array1<i64> = load(lengths);
    let mut start = 0;
    lengths
        .iter()
        .map(|&n| {
            let line = points.slice(s![start..start + n as usize, ..]).to_owned();
            start += n as usize;
            line
        })
        .collect()
}

fn concat(lines: &[Array2<f64>]) -> Array2<f64> {
    let rows: Vec<f64> = lines.iter().flat_map(|l| l.iter().copied()).collect();
    Array2::from_shape_vec((rows.len() / 2, 2), rows).unwrap()
}

/// Largest `|got - want| / |want|`; panics above `tol`.
fn assert_rel(what: &str, got: &Array2<f64>, want: &Array2<f64>, tol: f64) -> f64 {
    assert_eq!(got.dim(), want.dim(), "{what}: shape");
    let mut max = 0.0f64;
    for ((i, &g), &w) in got.indexed_iter().zip(want) {
        let err = (g - w).abs();
        assert!(
            err <= tol * w.abs(),
            "{what}: element {i:?} got {g:e}, want {w:e}, rel err {:e}",
            err / w.abs()
        );
        if w != 0.0 {
            max = max.max(err / w.abs());
        }
    }
    max
}

#[test]
fn unwarp_line_forward_full_scale() {
    let list_lines = lines("lines_points", "lines_lengths");
    let (xc, yc, fact) = model("lines_model_forward");
    let got = post::unwarp_line_forward(&list_lines, xc, yc, &fact).unwrap();
    assert_eq!(got.len(), list_lines.len());
    for (g, l) in got.iter().zip(&list_lines) {
        assert_eq!(g.dim(), l.dim());
    }
    assert_rel("line_forward", &concat(&got), &load("line_forward"), 1e-8);
}

#[test]
fn unwarp_line_forward_small_models() {
    let list_lines = lines("lines_small_points", "lines_small_lengths");
    for name in MODELS {
        let (xc, yc, fact) = model(&format!("model_{name}"));
        let got = post::unwarp_line_forward(&list_lines, xc, yc, &fact).unwrap();
        let want = load(&format!("line_forward_{name}"));
        assert_rel(name, &concat(&got), &want, 1e-8);
    }
}

#[test]
fn unwarp_line_backward_full_scale() {
    let list_lines = lines("lines_points", "lines_lengths");
    let (xc, yc, fact) = model("lines_model_backward");
    let got = post::unwarp_line_backward(&list_lines, xc, yc, &fact).unwrap();
    let max = assert_rel("line_backward", &concat(&got), &load("line_backward"), 1e-6);
    println!("unwarp_line_backward full scale: max rel err {max:e}");
    // The point on the centre takes the `rd == 0` branch.
    assert_eq!(got[3].row(4).to_vec(), vec![yc, xc]);
}

#[test]
fn unwarp_line_backward_small_models() {
    let list_lines = lines("lines_small_points", "lines_small_lengths");
    for name in MODELS {
        let (xc, yc, fact) = model(&format!("model_{name}"));
        let got = post::unwarp_line_backward(&list_lines, xc, yc, &fact).unwrap();
        let want = load(&format!("line_backward_{name}"));
        let max = assert_rel(name, &concat(&got), &want, 1e-6);
        println!("unwarp_line_backward {name}: max rel err {max:e}");
    }
}

#[test]
fn calc_residual_and_check_distortion() {
    let (xc, yc, _) = model("lines_model_backward");
    let split: Array1<i64> = load("residual_lengths");
    let lengths: Array1<i64> = load("lines_lengths");
    let checks: Array1<i64> = load("check_distortion");
    let mut got_checks = Vec::new();
    for name in ["raw", "unwarped"] {
        let points: Array2<f64> = load(&format!("residual_{name}_points"));
        let mut start = 0;
        let all: Vec<Array2<f64>> = lengths
            .iter()
            .map(|&n| {
                let line = points.slice(s![start..start + n as usize, ..]).to_owned();
                start += n as usize;
                line
            })
            .collect();
        let (hor, ver) = all.split_at(split[0] as usize);
        assert_eq!(ver.len(), split[1] as usize);
        let res_hor = post::calc_residual_hor(hor, xc, yc).unwrap();
        let res_ver = post::calc_residual_ver(ver, xc, yc).unwrap();
        let max_hor = assert_rel(
            &format!("hor {name}"),
            &res_hor,
            &load(&format!("residual_hor_{name}")),
            1e-8,
        );
        let max_ver = assert_rel(
            &format!("ver {name}"),
            &res_ver,
            &load(&format!("residual_ver_{name}")),
            1e-8,
        );
        println!("residual {name}: max rel err hor {max_hor:e}, ver {max_ver:e}");
        got_checks.push(post::check_distortion(res_hor.view()));
        got_checks.push(post::check_distortion(res_ver.view()));
    }
    for over in [3, 4] {
        let data: Array2<f64> = load(&format!("check_data_{over}"));
        got_checks.push(post::check_distortion(data.view()));
    }
    let want: Vec<bool> = checks.iter().map(|&c| c != 0).collect();
    assert_eq!(got_checks, want);
    assert!(want.contains(&true) && want.contains(&false));
    assert!(post::calc_residual_hor(&[], xc, yc).is_err());
}

#[test]
fn correct_perspective_line_matches() {
    let list_lines = lines("lines_points", "lines_lengths");
    let coef: Array1<f64> = load("perspective_line_coef");
    let got = post::correct_perspective_line(&list_lines, &coef.to_vec()).unwrap();
    assert_eq!(got.len(), list_lines.len());
    assert_rel(
        "perspective_line",
        &concat(&got),
        &load("perspective_line"),
        1e-8,
    );
    assert!(post::correct_perspective_line(&list_lines, &[1.0; 7]).is_err());
}
