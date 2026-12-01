//! The whole dot-pattern calibration against discorpy, from the same pixels
//! (`tools/gen_fixtures_e2e.py`).
#![cfg(feature = "io")]

use ndarray::{concatenate, s, Array1, Array2, Axis};
use ndarray_npy::read_npy;
use orthoscopic::ndi::Mode;
use orthoscopic::prep::preprocessing::{self as prep, Dots};
use orthoscopic::{losa, post, proc};

fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/e2e/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn flatten(lines: &[Array2<f64>]) -> (Array2<f64>, Vec<i64>) {
    let views: Vec<_> = lines.iter().map(|l| l.view()).collect();
    (
        concatenate(Axis(0), &views).unwrap(),
        lines.iter().map(|l| l.nrows() as i64).collect(),
    )
}

fn max_abs_diff(got: &Array2<f64>, want: &Array2<f64>) -> f64 {
    assert_eq!(got.dim(), want.dim());
    (got - want).iter().fold(0.0, |m, d| m.max(d.abs()))
}

#[test]
fn dot_pattern_05_matches_discorpy() {
    let mat0 = losa::load_image(fixture("dot_pattern_05.png")).unwrap();
    let mat1 = prep::binarization(mat0.view(), 0.3, None, true).unwrap();
    let (dot_size, dot_dist) = prep::calc_size_distance(mat1.view(), 0.3).unwrap();
    let mat1 = prep::select_dots_based_size(mat1.view(), dot_size, 0.3).unwrap();
    let mat1 = prep::select_dots_based_ratio(mat1.view(), 0.5).unwrap();
    let hor_slope = prep::calc_hor_slope(mat1.view(), 0.3).unwrap();
    let ver_slope = prep::calc_ver_slope(mat1.view(), 0.3).unwrap();
    let dots = || Dots::Image(mat1.view());
    let hor = prep::group_dots_hor_lines(dots(), hor_slope, dot_dist, 0.3, 6, 0.7).unwrap();
    let ver = prep::group_dots_ver_lines(dots(), ver_slope, dot_dist, 0.3, 6, 0.7).unwrap();
    let hor = prep::remove_residual_dots_hor(&hor, hor_slope, 2.0).unwrap();
    let ver = prep::remove_residual_dots_ver(&ver, ver_slope, 2.0).unwrap();

    for (lines, name) in [(&hor, "hor"), (&ver, "ver")] {
        let (points, lengths) = flatten(lines);
        let want_lengths: Array1<i64> = read_npy(fixture(&format!("{name}_lengths.npy"))).unwrap();
        assert_eq!(lengths, want_lengths.to_vec(), "{name} line lengths");
        let want: Array2<f64> = read_npy(fixture(&format!("{name}_points.npy"))).unwrap();
        assert!(max_abs_diff(&points, &want) <= 1e-9, "{name} points");
    }

    let (xcenter, ycenter) = proc::find_cod_coarse(&hor, &ver).unwrap();
    let fact = proc::calc_coef_backward(&hor, &ver, xcenter, ycenter, 5, false, 0.3).unwrap();
    let want: Array1<f64> = read_npy(fixture("center_fact.npy")).unwrap();
    assert!(
        (xcenter - want[0]).abs() <= 1e-9 * want[0],
        "xcenter {xcenter}"
    );
    assert!(
        (ycenter - want[1]).abs() <= 1e-9 * want[1],
        "ycenter {ycenter}"
    );
    // The system has condition 1e12; numpy itself is 1e-7 off the exact
    // solution in each coefficient.
    for (k, (&got, &want)) in fact.iter().zip(want.iter().skip(2)).enumerate() {
        assert!(
            (got - want).abs() <= 1e-6 * want.abs(),
            "factor{k}: {got:e} vs {want:e}"
        );
    }

    let fact = fact.as_slice().unwrap();
    let uhor = post::unwarp_line_backward(&hor, xcenter, ycenter, fact).unwrap();
    let uver = post::unwarp_line_backward(&ver, xcenter, ycenter, fact).unwrap();
    let res_hor = post::calc_residual_hor(&uhor, xcenter, ycenter).unwrap();
    let res_ver = post::calc_residual_ver(&uver, xcenter, ycenter).unwrap();
    let want_hor: Array2<f64> = read_npy(fixture("res_hor.npy")).unwrap();
    let want_ver: Array2<f64> = read_npy(fixture("res_ver.npy")).unwrap();
    // In pixels; numpy's coefficient error alone moves a point by 5e-6.
    let d = max_abs_diff(&res_hor, &want_hor);
    assert!(d <= 2e-5, "horizontal residuals differ by {d:e}");
    let d = max_abs_diff(&res_ver, &want_ver);
    assert!(d <= 2e-5, "vertical residuals differ by {d:e}");

    // Unwarped with discorpy's coefficients, so that the 1e-7 coefficient
    // gap above does not show up as interpolation differences here.
    let reference: Array1<f64> = read_npy(fixture("center_fact.npy")).unwrap();
    let (xc, yc, fact) = (
        reference[0],
        reference[1],
        &reference.as_slice().unwrap()[2..],
    );
    let corrected =
        post::unwarp_image_backward(mat0.view(), xc, yc, fact, 1, Mode::Reflect).unwrap();
    let want: Array2<f32> = read_npy(fixture("corrected_rows.npy")).unwrap();
    let band = corrected.slice(s![400..440, ..]);
    let worst = (&band - &want).iter().fold(0.0f32, |m, d| m.max(d.abs()));
    assert!(
        worst <= 1e-3,
        "corrected image differs by {worst} grey levels"
    );
}
