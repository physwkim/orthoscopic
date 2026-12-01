//! discorpy's `tests/test_preprocessing.py`, test for test. Inputs that test
//! draws at random or makes with scipy come from
//! `tools/gen_fixtures_upstream.py`; discorpy's `float64` images are `f32`.

mod upstream {
    pub mod approx;
    pub mod dots;
    pub mod fixtures;
}

use ndarray::{array, s, Array2, ArrayView2, Axis};
use orthoscopic::ndi::{self, PadMode};
use orthoscopic::prep::preprocessing::{
    self as prep, Background, Dots, ParabolaMask, PolyfitGrouping,
};
use orthoscopic::Error;
use upstream::approx::assert_almost_equal;
use upstream::dots::dilate;
use upstream::fixtures::npy;

const VAR: f64 = 0.05;
const HEI: usize = 64;
const WID: usize = 64;
const REM_DOT: usize = 6;

/// `setUp`'s `self.bck`: a Gaussian of sigma 30 centred on the image.
fn bck() -> Array2<f32> {
    let num = 2.0 * 30.0 * 30.0;
    Array2::from_shape_fn((HEI, WID), |(i, j)| {
        let (y, x) = (i as f64 - (HEI / 2) as f64, j as f64 - (WID / 2) as f64);
        (-(x * x / num + y * y / num)).exp() as f32
    })
}

/// `setUp`'s `mat[7:hei:10, 7:wid:10] = 1`.
fn seeds() -> Array2<f32> {
    let mut mat = Array2::zeros((HEI, WID));
    mat.slice_mut(s![7..;10, 7..;10]).fill(1.0);
    mat
}

/// `setUp`'s `self.num_dots`.
fn num_dots() -> usize {
    seeds().sum() as usize
}

/// `setUp`'s `self.mat_dots`.
fn mat_dots() -> Array2<f32> {
    dilate(seeds().view(), 2)
}

/// `np.std(mat)`.
fn std(mat: ArrayView2<f32>) -> f64 {
    let n = mat.len() as f64;
    let mean = mat.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let var = mat
        .iter()
        .map(|&v| (f64::from(v) - mean).powi(2))
        .sum::<f64>()
        / n;
    var.sqrt()
}

/// `ndi.label(mat)[-1]`.
fn count(mat: ArrayView2<f32>) -> usize {
    ndi::label(mat).1
}

/// `np.sum([len(line) for line in list_lines])`.
fn num_points(list_lines: &[Array2<f64>]) -> usize {
    list_lines.iter().map(Array2::nrows).sum()
}

#[test]
fn test_normalization() {
    let mat_nor = prep::normalization(bck().view(), 3).unwrap();
    assert!(std(mat_nor.view()) <= VAR);
}

#[test]
fn test_normalization_fft() {
    let mat_nor = prep::normalization_fft(bck().view(), 5.0, 10, PadMode::Reflect).unwrap();
    assert!(std(mat_nor.view()) <= VAR);
}

#[test]
fn test_binarization() {
    let mat: Array2<f32> = npy("prep_binarization");
    let mat_bin = prep::binarization(mat.view(), 0.3, None, false).unwrap();
    assert_eq!(count(mat_bin.view()), num_dots());
}

#[test]
fn test_check_num_dots() {
    let mat: Array2<f32> = npy("prep_check_num_dots");
    let mat_bin = prep::binarization(mat.view(), 0.3, None, false).unwrap();
    assert!(!prep::check_num_dots(mat_bin.view()));
}

#[test]
fn test_calc_size_distance() {
    let (dot_size, dot_dist) = prep::calc_size_distance(mat_dots().view(), 0.3).unwrap();
    assert!(dot_size as i64 == 13 && dot_dist as i64 == 10);
}

#[test]
fn test_select_dots_based_size() {
    let (dot_size, _) = prep::calc_size_distance(mat_dots().view(), 0.3).unwrap();
    let mat1 = npy::<Array2<u8>>("prep_select_size").mapv(f32::from);
    let mat2 = prep::select_dots_based_size(mat1.view(), dot_size, 0.1).unwrap();
    assert_eq!(count(mat2.view()), num_dots() - REM_DOT);
}

#[test]
fn test_select_dots_based_ratio() {
    let mut mat = Array2::<f32>::zeros((64, 64));
    mat.slice_mut(s![7..;10, 7..;10]).fill(1.0);
    for start in [7 + 1, 7 + 2, 7 - 1, 7 - 2] {
        mat.slice_mut(s![7, start..;10]).fill(1.0);
    }
    let mat = dilate(mat.view(), 2);
    let mat1 = prep::select_dots_based_ratio(mat.view(), 0.05).unwrap();
    assert_eq!(count(mat1.view()), num_dots() - REM_DOT);
}

#[test]
fn test_select_dots_based_distance() {
    let mut mat = Array2::<f32>::zeros((64, 64));
    mat.slice_mut(s![7..;10, 7..;10]).fill(1.0);
    mat[[7 + 5, 7 + 5]] = 1.0;
    let mat = dilate(mat.view(), 2);
    let (_, dot_dist) = prep::calc_size_distance(mat.view(), 0.3).unwrap();
    let mat1 = prep::select_dots_based_distance(mat.view(), dot_dist, 0.05).unwrap();
    assert_eq!(count(mat1.view()), num_dots());
}

#[test]
fn test_calc_hor_slope() {
    let mat_rot = npy::<Array2<i16>>("prep_rotated").mapv(f32::from);
    let hor_slope = prep::calc_hor_slope(mat_rot.view(), 1.0).unwrap();
    let angle = hor_slope.atan().to_degrees();
    assert!((angle - 3.0).abs() <= 0.2);
}

#[test]
fn test_calc_ver_slope() {
    let mat_rot = npy::<Array2<i16>>("prep_rotated").mapv(f32::from);
    let ver_slope = prep::calc_ver_slope(mat_rot.view(), 1.0).unwrap();
    let angle = ver_slope.atan().to_degrees();
    assert!((angle + 3.0).abs() <= 0.2);
}

#[test]
fn test_group_dots_hor_lines() {
    let mat_dots = mat_dots();
    let (_, dot_dist) = prep::calc_size_distance(mat_dots.view(), 0.9).unwrap();
    let hor_slope = prep::calc_hor_slope(mat_dots.view(), 1.0).unwrap();
    let list_lines = prep::group_dots_hor_lines(
        Dots::Image(mat_dots.view()),
        hor_slope,
        dot_dist,
        0.1,
        3,
        0.9,
    )
    .unwrap();
    assert_eq!(num_points(&list_lines), num_dots());
}

#[test]
fn test_group_dots_ver_lines() {
    let mat_dots = mat_dots();
    let (_, dot_dist) = prep::calc_size_distance(mat_dots.view(), 0.9).unwrap();
    let ver_slope = prep::calc_ver_slope(mat_dots.view(), 1.0).unwrap();
    let list_lines = prep::group_dots_ver_lines(
        Dots::Image(mat_dots.view()),
        ver_slope,
        dot_dist,
        0.1,
        3,
        0.9,
    )
    .unwrap();
    assert_eq!(num_points(&list_lines), num_dots());
}

#[test]
fn test_remove_residual_dots_hor() {
    let mut mat1 = mat_dots();
    mat1.slice_mut(s![9..11, 42..44]).fill(1.0);
    let list_lines =
        prep::group_dots_hor_lines(Dots::Image(mat1.view()), 0.0, 10.0, 0.3, 3, 0.8).unwrap();
    let num1 = num_points(&list_lines);
    let list_lines2 = prep::remove_residual_dots_hor(&list_lines, 0.0, 1.5).unwrap();
    let num2 = num_points(&list_lines2);
    assert_eq!(num1, num2 + 1);
}

#[test]
fn test_remove_residual_dots_ver() {
    let mut mat1 = mat_dots();
    mat1.slice_mut(s![42..44, 9..11]).fill(1.0);
    let list_lines =
        prep::group_dots_ver_lines(Dots::Image(mat1.view()), 0.0, 10.0, 0.3, 3, 0.8).unwrap();
    let num1 = num_points(&list_lines);
    let list_lines2 = prep::remove_residual_dots_ver(&list_lines, 0.0, 1.5).unwrap();
    let num2 = num_points(&list_lines2);
    assert_eq!(num1, num2 + 1);
}

#[test]
fn test_calculate_threshold() {
    let mat: Array2<f32> = npy("prep_threshold");
    let threshold = prep::calculate_threshold(mat.view(), Background::Dark, 2.0).unwrap();
    assert!(threshold > 0.5);
    let max = mat.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mat = mat.mapv(|v| max - v);
    let threshold = prep::calculate_threshold(mat.view(), Background::Bright, 2.0).unwrap();
    assert!(threshold > 0.5);
}

#[test]
fn test_make_parabola_mask() {
    let (height, width, margin) = (60, 80, 10);
    let mask1 = prep::make_parabola_mask(
        height,
        width,
        &ParabolaMask {
            hor_curviness: 0.3,
            ver_curviness: 0.3,
            hor_margin: (10, 10),
            ver_margin: (10, 10),
            rotate: 0.0,
        },
    )
    .unwrap();
    assert_eq!(mask1.dim(), (height, width));
    let min = mask1.iter().copied().fold(f32::INFINITY, f32::min);
    let max = mask1.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    assert!(min == 0.0 && max == 1.0);
    let num_col = mask1
        .axis_iter(Axis(1))
        .filter(|col| col.mean().unwrap() > 0.0)
        .count();
    assert!(num_col != margin);
    let num_row = mask1
        .axis_iter(Axis(0))
        .filter(|row| row.mean().unwrap() > 0.0)
        .count();
    assert!(num_row != margin);
    // discorpy passes 40, 40 by position: the two curvinesses.
    let invalid = prep::make_parabola_mask(
        height,
        width,
        &ParabolaMask {
            hor_curviness: 40.0,
            ver_curviness: 40.0,
            ..ParabolaMask::default()
        },
    );
    assert!(matches!(invalid, Err(Error::InvalidParam(_))));
    let mask_rotated = prep::make_parabola_mask(
        height,
        width,
        &ParabolaMask {
            hor_margin: (margin as i64, margin as i64),
            ver_margin: (margin as i64, margin as i64),
            rotate: 45.0,
            ..ParabolaMask::default()
        },
    )
    .unwrap();
    assert_eq!(mask_rotated.dim(), (height, width));
    assert!(mask_rotated.iter().any(|&v| v == 1.0));
}

#[test]
fn test_remove_points_using_parabola_mask() {
    let (height, width, margin) = (60, 80, 5);
    let mask = ParabolaMask {
        hor_curviness: 0.1,
        ver_curviness: 0.1,
        hor_margin: (margin, margin),
        ver_margin: (margin, margin),
        rotate: 0.0,
    };
    let f_alias = |points: &Array2<f64>| {
        prep::remove_points_using_parabola_mask(points.view(), height, width, &mask).unwrap()
    };
    let points = array![[25.0, 25.0], [30.0, 35.0], [40.0, 60.0]];
    let filtered_points = f_alias(&points);
    assert!(filtered_points.nrows() == points.nrows());

    let points_outside = array![[0.0, 0.0], [59.0, 79.0], [59.0, 79.0]];
    let filtered_points = f_alias(&points_outside);
    assert_eq!(filtered_points.nrows(), 0);

    let mixed_points = array![[0.0, 0.0], [30.0, 30.0], [40.0, 7.0]];
    let filtered_points = f_alias(&mixed_points);
    assert!(filtered_points.nrows() < mixed_points.nrows());
}

#[test]
fn test_get_points_dot_pattern() {
    let points = prep::get_points_dot_pattern(mat_dots().view(), false, 0.3, None).unwrap();
    assert!(points.nrows() == num_dots());

    let mat_noise: Array2<f32> = npy("prep_points_noise");
    let points = prep::get_points_dot_pattern(mat_noise.view(), true, 0.3, None).unwrap();
    assert!(points.nrows() == num_dots());

    let invalid = prep::get_points_dot_pattern(mat_noise.view(), false, 0.3, None);
    assert!(matches!(invalid, Err(Error::InvalidParam(_))));
}

#[test]
fn test_rotate_points() {
    let points = array![[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]];
    let rotated_points = prep::rotate_points(points.view(), 90.0, true);
    let expected_points = array![[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]];
    assert_almost_equal(rotated_points.view(), expected_points.view(), 6);

    let points = array![[1.0, 0.0], [0.0, 1.0]];
    let rotated_points = prep::rotate_points(points.view(), 45.0, true);
    // discorpy's 0.7071, which clippy takes for a misspelt constant.
    let v = 7071.0 / 1.0e4;
    let expected_points = array![[v, -v], [v, v]];
    assert_almost_equal(rotated_points.view(), expected_points.view(), 4);

    let points = array![[1.0, 0.0]];
    let rotated_points = prep::rotate_points(points.view(), std::f64::consts::PI / 2.0, false);
    let expected_points = array![[0.0, -1.0]];
    assert_almost_equal(rotated_points.view(), expected_points.view(), 6);
}

#[test]
fn test_remove_subset_points() {
    let points = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    let selected_points = array![[3.0, 4.0]];
    let filtered_points = prep::remove_subset_points(selected_points.view(), points.view());
    let expected_points = array![[1.0, 2.0], [5.0, 6.0]];
    assert_eq!(filtered_points, expected_points);

    let points = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]];
    let selected_points = array![[1.0, 2.0], [7.0, 8.0]];
    let filtered_points = prep::remove_subset_points(selected_points.view(), points.view());
    let expected_points = array![[3.0, 4.0], [5.0, 6.0]];
    assert_eq!(filtered_points, expected_points);

    let points = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
    let selected_points = array![[7.0, 8.0]];
    let filtered_points = prep::remove_subset_points(selected_points.view(), points.view());
    assert_eq!(filtered_points, points);
}

#[test]
fn test_group_dots_based_polyfit() {
    let num_hor_line = 27;
    let num_ver_line = 37;
    // `data_for_grouping.pkl`: slope and distance per direction, and points.
    let params: ndarray::Array1<f64> = npy("prep_grouping_params");
    let (slope_hor, dist_hor, slope_ver, dist_ver) = (params[0], params[1], params[2], params[3]);
    let points = npy::<Array2<f32>>("prep_grouping_points").mapv(f64::from);
    let options = PolyfitGrouping {
        order: 2,
        ..PolyfitGrouping::default()
    };
    let list_hor_lines =
        prep::group_dots_hor_lines_based_polyfit(points.view(), slope_hor, dist_hor, &options)
            .unwrap();
    let list_ver_lines =
        prep::group_dots_ver_lines_based_polyfit(points.view(), slope_ver, dist_ver, &options)
            .unwrap();
    assert!(list_hor_lines.len() == num_hor_line);
    assert!(list_ver_lines.len() == num_ver_line);
    assert!(list_hor_lines[0].nrows() == num_ver_line);
    assert!(list_ver_lines[0].nrows() == num_hor_line);
}
