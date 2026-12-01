//! discorpy's `tests/test_processing.py`, test for test. The lines of
//! `data_for_pers_cod.pkl` come from `tools/gen_fixtures_upstream.py`.

mod upstream {
    pub mod fixtures;
    pub mod grid;
}

use ndarray::{array, concatenate, Array1, Array2, Array3, Axis};
use orthoscopic::num::polyfit;
use orthoscopic::proc::{self, InputOrder, Mapping, Method, Scale};
use upstream::fixtures::npy;
use upstream::grid;

const X0: f64 = 33.0;
const Y0: f64 = 35.0;
const DOT_DIST: f64 = 2.0;
const LIST_FACT: [f64; 2] = [1.0, -2.0e-3];

/// `setUp`'s `self.list_hor_dlines`.
fn list_hor_dlines() -> Vec<Array2<f64>> {
    grid::distort(&grid::hor_lines(64, 64, DOT_DIST), X0, Y0, &LIST_FACT)
}

/// `setUp`'s `self.list_ver_dlines`.
fn list_ver_dlines() -> Vec<Array2<f64>> {
    grid::distort(&grid::ver_lines(64, 64, DOT_DIST), X0, Y0, &LIST_FACT)
}

/// `np.sum(np.asarray([len(line) for line in lines]))`.
fn num_points(lines: &[Array2<f64>]) -> usize {
    lines.iter().map(Array2::nrows).sum()
}

/// `np.mean(np.abs(a - b))`.
fn mean_abs_diff<'a>(
    a: impl IntoIterator<Item = &'a f64>,
    b: impl IntoIterator<Item = &'a f64>,
) -> f64 {
    let diff: Vec<f64> = a.into_iter().zip(b).map(|(a, b)| (a - b).abs()).collect();
    diff.iter().sum::<f64>() / diff.len() as f64
}

/// `data_for_pers_cod.pkl`: the horizontal and the vertical lines.
fn pers_cod_lines() -> (Vec<Array2<f64>>, Vec<Array2<f64>>) {
    let lines = |name| -> Vec<Array2<f64>> {
        npy::<Array3<f32>>(name)
            .outer_iter()
            .map(|line| line.mapv(f64::from))
            .collect()
    };
    (lines("proc_pers_cod_hor"), lines("proc_pers_cod_ver"))
}

/// The linear coefficient `_para_fit_hor` (`axis` 1) or `_para_fit_ver`
/// (`axis` 0) fits to a line; both are private in discorpy and here.
fn para_fit_b(line: &Array2<f64>, axis: usize, xcenter: f64, ycenter: f64) -> f32 {
    let center = [ycenter, xcenter];
    let along = line.column(axis).mapv(|v| v - center[axis]);
    let across = line.column(1 - axis).mapv(|v| v - center[1 - axis]);
    polyfit(along.view(), across.view(), 2).unwrap()[1] as f32
}

#[test]
fn test_find_cod_coarse() {
    let (x_cod, y_cod) = proc::find_cod_coarse(&list_hor_dlines(), &list_ver_dlines()).unwrap();
    assert!((x_cod - X0).abs() < DOT_DIST && (y_cod - Y0).abs() < DOT_DIST);
}

#[test]
fn test_find_cod_fine() {
    let (hor, ver) = (list_hor_dlines(), list_ver_dlines());
    let (x_cod, y_cod) = proc::find_cod_coarse(&hor, &ver).unwrap();
    // discorpy asserts that both are floats, which the signature states.
    let (_x_cod, _y_cod): (f64, f64) =
        proc::find_cod_fine(&hor, &ver, x_cod, y_cod, DOT_DIST).unwrap();
}

#[test]
fn test_calc_coef_backward() {
    let (hor, ver) = (list_hor_dlines(), list_ver_dlines());
    let (x_cod, y_cod) = proc::find_cod_coarse(&hor, &ver).unwrap();
    let list_fact = proc::calc_coef_backward(&hor, &ver, x_cod, y_cod, 2, false, 0.3).unwrap();
    let error1 = ((list_fact[0] - LIST_FACT[0]) / LIST_FACT[0]).abs();
    let error2 = ((list_fact[1] - LIST_FACT[1]) / LIST_FACT[1]).abs();
    assert!(error1 < 0.1 && error2 < 0.1);

    let list_fact = proc::calc_coef_backward(&hor, &ver, x_cod, y_cod, 2, true, 0.3).unwrap();
    let error1 = ((list_fact[0] - LIST_FACT[0]) / LIST_FACT[0]).abs();
    let error2 = ((list_fact[1] - LIST_FACT[1]) / LIST_FACT[1]).abs();
    assert!(error1 < 0.1 && error2 < 0.15);
}

#[test]
fn test_calc_coef_fordward() {
    let (hor, ver) = (list_hor_dlines(), list_ver_dlines());
    let (x_cod, y_cod) = proc::find_cod_coarse(&hor, &ver).unwrap();
    let list_fact = proc::calc_coef_forward(&hor, &ver, x_cod, y_cod, 2, false, 0.3).unwrap();
    let error1 = ((list_fact[0] - LIST_FACT[0]) / LIST_FACT[0]).abs();
    let error2 = ((list_fact[1] + LIST_FACT[1]) / LIST_FACT[1]).abs();
    assert!(error1 < 0.1 && error2 < 0.2);
}

#[test]
fn test_calc_coef_backward_from_forward() {
    let (hor, ver) = (list_hor_dlines(), list_ver_dlines());
    let (x_cod, y_cod) = proc::find_cod_coarse(&hor, &ver).unwrap();
    let (list_ffact, list_bfact) =
        proc::calc_coef_backward_from_forward(&hor, &ver, x_cod, y_cod, 2, false, 0.3).unwrap();
    let error1 = ((list_ffact[0] - LIST_FACT[0]) / LIST_FACT[0]).abs();
    let error2 = ((list_ffact[1] + LIST_FACT[1]) / LIST_FACT[1]).abs();
    let error3 = ((list_bfact[0] - LIST_FACT[0]) / LIST_FACT[0]).abs();
    let error4 = ((list_bfact[1] - LIST_FACT[1]) / LIST_FACT[1]).abs();
    assert!(error1 < 0.1 && error2 < 0.2 && error3 < 0.1 && error4 < 0.2);
}

#[test]
fn test_find_cod_bailey() {
    let (x_cod, y_cod) = proc::find_cod_bailey(&list_hor_dlines(), &list_ver_dlines(), 2).unwrap();
    assert!((x_cod - X0).abs() < 1.0 && (y_cod - Y0).abs() < 1.0);
}

#[test]
fn test_regenerate_grid_points_parabola() {
    let (hor, ver) = (list_hor_dlines(), list_ver_dlines());
    let (list_hline1, list_vline1) =
        proc::regenerate_grid_points_parabola(&hor, &ver, true, false).unwrap();
    let (list_hline2, list_vline2) =
        proc::regenerate_grid_points_parabola(&hor, &ver, false, false).unwrap();
    let num_hpoint1 = num_points(&list_hline1);
    let num_vpoint1 = num_points(&list_vline1);
    let num_hpoint2 = num_points(&list_hline2);
    let num_vpoint2 = num_points(&list_vline2);
    assert!(num_vpoint1 == num_vpoint2 && num_hpoint1 == num_hpoint2 && num_hpoint2 == num_vpoint1);
}

#[test]
fn test_regenerate_grid_points_linear() {
    let (list_hline, list_vline) =
        proc::regenerate_grid_points_linear(&list_hor_dlines(), &list_ver_dlines()).unwrap();
    assert!(num_points(&list_vline) == num_points(&list_hline));
}

#[test]
fn test_generate_undistorted_perspective_lines() {
    let (hor, ver) = (list_hor_dlines(), list_ver_dlines());
    let f_alias = |equal_dist, scale, optimizing| {
        let (uhor_lines, _) =
            proc::generate_undistorted_perspective_lines(&hor, &ver, equal_dist, scale, optimizing)
                .unwrap();
        num_points(&uhor_lines)
    };
    let num_hpoint1 = f_alias(true, Scale::Mean, false);
    let num_hpoint2 = f_alias(false, Scale::Mean, true);
    assert!(num_hpoint1 == num_hpoint2);

    let num_hpoint1 = f_alias(true, Scale::Max, true);
    let num_hpoint2 = f_alias(true, Scale::Min, true);
    let num_hpoint3 = f_alias(true, Scale::Median, true);
    let num_hpoint4 = f_alias(true, Scale::Factor(1.0), true);
    assert!(num_hpoint1 == num_hpoint2 && num_hpoint1 == num_hpoint3 && num_hpoint1 == num_hpoint4);
}

#[test]
fn test_generate_source_target_perspective_points() {
    let (hor, ver) = (list_hor_dlines(), list_ver_dlines());
    let num_points = num_points(&hor);
    let (s_points, t_points) =
        proc::generate_source_target_perspective_points(&hor, &ver, true, Scale::Mean, true)
            .unwrap();
    assert!(num_points == s_points.nrows() && num_points == t_points.nrows());
}

#[test]
fn test_generate_4_source_target_perspective_points() {
    let f_alias = proc::generate_4_source_target_perspective_points;
    let points = array![[5.0, 5.0], [6.0, 50.0], [40.0, 7.0], [45.0, 57.0]];
    let t_points0 = array![
        [3.58143506, 2.58661269],
        [7.83739762, 50.02633148],
        [40.77223206, -0.74988769],
        [45.02819462, 46.6898311]
    ];

    let (_, t_points) = f_alias(&points, InputOrder::Yx, false, Scale::Mean).unwrap();
    // discorpy takes the difference of the two in float32.
    let num2 = t_points
        .iter()
        .zip(&t_points0)
        .map(|(&t, &t0)| f64::from((t as f32 - t0 as f32).abs()))
        .sum::<f64>()
        / t_points.len() as f64;
    assert!(num2 <= 1.0e-5);

    for scale in [Scale::Max, Scale::Min, Scale::Median] {
        let (s_points, t_points) = f_alias(&points, InputOrder::Yx, true, scale).unwrap();
        assert!(s_points.nrows() == 4 && t_points.nrows() == 4);
    }

    let (s_points, t_points) = f_alias(&points, InputOrder::Yx, true, Scale::Factor(1.0)).unwrap();
    assert!(s_points.nrows() == 4 && t_points.nrows() == 4);

    let (s_points2, _) = f_alias(&points, InputOrder::Xy, true, Scale::Factor(1.0)).unwrap();
    assert!(mean_abs_diff(s_points.column(0), s_points2.column(0)) > 1e-6);
}

#[test]
fn test_calc_perspective_coefficients() {
    let s_points = array![[5.0, 5.0], [6.0, 50.0], [40.0, 7.0], [45.0, 57.0]];
    let t_points = array![
        [3.58143506, 2.58661269],
        [7.83739762, 50.02633148],
        [40.77223206, -0.74988769],
        [45.02819462, 46.6898311]
    ];
    let backward_coef =
        proc::calc_perspective_coefficients(&s_points, &t_points, Mapping::Backward).unwrap();
    let b_coef0 = [
        8.31034232e-01,
        1.11425384e-01,
        2.38551326e+00,
        -6.50926172e-02,
        8.30299316e-01,
        2.12884603e+00,
        -1.67982946e-03,
        -2.46465092e-03,
    ];

    let forward_coef =
        proc::calc_perspective_coefficients(&s_points, &t_points, Mapping::Forward).unwrap();
    let f_coef0 = [
        1.19832778e+00,
        -1.68236843e-01,
        -2.50047647e+00,
        8.82260677e-02,
        1.19760396e+00,
        -2.75997890e+00,
        2.23043277e-03,
        2.66906651e-03,
    ];
    assert_eq!(backward_coef.len(), b_coef0.len());
    assert_eq!(forward_coef.len(), f_coef0.len());
    let num1 = mean_abs_diff(&backward_coef, &b_coef0);
    let num2 = mean_abs_diff(&forward_coef, &f_coef0);
    assert!(num1 <= 1.0e-6 && num2 <= 1.0e-6);
}

#[test]
fn test_update_center() {
    let lines1 = vec![
        array![[1.0, 2.0], [1.0, 6.0], [1.0, 10.0]],
        array![[3.0, 2.0], [3.0, 6.0], [3.0, 10.0]],
    ];
    let (xc, yc) = (5.0, 6.0);
    let lines2 = proc::update_center(&lines1, xc, yc);
    let results =
        concatenate![Axis(0), lines2[0], lines2[1]] - concatenate![Axis(0), lines1[0], lines1[1]];
    let num1 = (results.column(0).mean().unwrap() - yc).abs();
    let num2 = (results.column(1).mean().unwrap() - xc).abs();
    assert!(num1 == 0.0 && num2 == 0.0);
}

#[test]
fn test_transform_coef_backward_and_forward() {
    let ffacts1 = [1.0, -2.0e-3, 5.0e-6];
    let bfacts1 = [1.0, 2.0e-3, 2.0e-6];
    let points = Array2::from_shape_fn((900, 2), |(n, k)| [n / 30, n % 30][k] as f64);
    let bfacts2: Array1<f64> =
        proc::transform_coef_backward_and_forward(&ffacts1, Mapping::Backward, Some(&points))
            .unwrap();
    let ffacts2 = proc::transform_coef_backward_and_forward(
        bfacts2.as_slice().unwrap(),
        Mapping::Forward,
        Some(&points),
    )
    .unwrap();
    assert_eq!(ffacts2.len(), ffacts1.len());
    assert_eq!(bfacts2.len(), bfacts1.len());
    let num1 = mean_abs_diff(&ffacts2, &ffacts1);
    let num2 = mean_abs_diff(&bfacts2, &bfacts1);
    assert!(num1 <= 1.0e-3 && num2 <= 1.0e-3);
}

#[test]
fn test_find_center_based_vanishing_points() {
    let (list_hor_lines, list_ver_lines) = pers_cod_lines();
    let (xcenter0, ycenter0) = (2005.0, 1520.0);
    let (xcenter1, ycenter1) =
        proc::find_center_based_vanishing_points(&list_hor_lines, &list_ver_lines).unwrap();
    let num1 = (xcenter1 - xcenter0).abs();
    let num2 = (ycenter1 - ycenter0).abs();
    assert!(num1 <= 10.0 && num2 <= 10.0);
}

#[test]
fn test_correct_perspective_effect() {
    let (list_hor_lines, list_ver_lines) = pers_cod_lines();
    let (xcenter, ycenter) =
        proc::find_center_based_vanishing_points(&list_hor_lines, &list_ver_lines).unwrap();

    let (corr_hor_lines, corr_ver_lines) = proc::correct_perspective_effect(
        &list_hor_lines,
        &list_ver_lines,
        xcenter,
        ycenter,
        Method::Mean,
        Scale::Mean,
    )
    .unwrap();

    let hor_b = |line: &Array2<f64>| para_fit_b(line, 1, xcenter, ycenter);
    let ver_b = |line: &Array2<f64>| para_fit_b(line, 0, xcenter, ycenter);
    let (hor_first, hor_last) = (
        hor_b(&corr_hor_lines[0]),
        hor_b(corr_hor_lines.last().unwrap()),
    );
    let (ver_first, ver_last) = (
        ver_b(&corr_ver_lines[0]),
        ver_b(corr_ver_lines.last().unwrap()),
    );
    let num1 = (hor_first - hor_last).abs();
    let num2 = (ver_first - ver_last).abs();
    let num3 = (hor_first + ver_first).abs();
    let num4 = (hor_last + ver_last).abs();
    assert!(num1 <= 2.0e-3 && num2 <= 2.0e-3 && num3 <= 2.0e-3 && num4 <= 2.0e-3);
}

#[test]
fn test_find_center_based_vanishing_points_iteration() {
    let (list_hor_lines, list_ver_lines) = pers_cod_lines();
    let (xcenter0, ycenter0) = (2005.0, 1520.0);
    let (xcenter1, ycenter1) = proc::find_center_based_vanishing_points_iteration(
        &list_hor_lines,
        &list_ver_lines,
        2,
        Method::Mean,
    )
    .unwrap();
    let num1 = (xcenter1 - xcenter0).abs();
    let num2 = (ycenter1 - ycenter0).abs();
    assert!(num1 <= 10.0 && num2 <= 10.0);
}
