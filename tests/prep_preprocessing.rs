//! `prep::preprocessing` against discorpy (fixtures from
//! `tools/gen_fixtures_prep_preprocessing.py`, whose case lists these tests
//! repeat in the same order).

use std::path::PathBuf;

use ndarray::{s, Array1, Array2, Array3, ArrayView2};
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::ndi::PadMode;
use orthoscopic::prep::preprocessing::{
    self as prep, Background, Dots, ParabolaMask, PolyfitGrouping,
};

/// What the generator stores where discorpy fails for want of dots.
const FAILED: f64 = 1e30;

fn load<A: ReadNpyExt>(name: &str) -> A {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/prep_preprocessing")
        .join(format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// A grey image stored as `uint8`.
fn image(name: &str) -> Array2<f32> {
    load::<Array2<u8>>(name).mapv(f32::from)
}

/// A 0/1 image stored as packed bits after a big-endian `(rows, cols)` head.
fn binary(name: &str) -> Array2<f32> {
    let raw: Array1<u8> = load(name);
    let height = usize::from(raw[0]) << 8 | usize::from(raw[1]);
    let width = usize::from(raw[2]) << 8 | usize::from(raw[3]);
    Array2::from_shape_fn((height, width), |(i, j)| {
        let bit = i * width + j;
        f32::from(raw[4 + bit / 8] >> (7 - bit % 8) & 1)
    })
}

/// Lines stored as rows of `[line index, y, x]`.
fn lines(name: &str) -> Vec<Array2<f64>> {
    let raw: Array2<f64> = load(name);
    let mut out: Vec<Vec<f64>> = Vec::new();
    for row in raw.outer_iter() {
        let index = row[0] as usize;
        if out.len() <= index {
            out.resize(index + 1, Vec::new());
        }
        out[index].extend([row[1], row[2]]);
    }
    out.into_iter()
        .map(|v| Array2::from_shape_vec((v.len() / 2, 2), v).unwrap())
        .collect()
}

fn close(got: f64, want: f64) -> bool {
    (got.is_nan() && want.is_nan()) || (got - want).abs() <= 1e-6 + 1e-5 * want.abs()
}

#[track_caller]
fn assert_close(got: f64, want: f64, what: &str) {
    assert!(close(got, want), "{what}: got {got}, want {want}");
}

#[track_caller]
fn assert_points(got: ArrayView2<f64>, want: ArrayView2<f64>, what: &str) {
    assert_eq!(got.dim(), want.dim(), "{what}: shape");
    for (index, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(close(g, w), "{what}: element {index}: got {g}, want {w}");
    }
}

#[track_caller]
fn assert_image(got: ArrayView2<f32>, want: ArrayView2<f32>, what: &str) {
    assert_eq!(got.dim(), want.dim(), "{what}: shape");
    for ((index, &g), &w) in got.indexed_iter().zip(want.iter()) {
        assert!(
            close(f64::from(g), f64::from(w)),
            "{what}: {index:?}: got {g}, want {w}"
        );
    }
}

/// Binary images must be identical.
#[track_caller]
fn assert_binary(got: ArrayView2<f32>, want: ArrayView2<f32>, what: &str) {
    assert_eq!(got.dim(), want.dim(), "{what}: shape");
    let differ = got.iter().zip(want.iter()).filter(|(g, w)| g != w).count();
    assert_eq!(differ, 0, "{what}: {differ} pixels differ");
}

/// The grouping must be identical, the coordinates within tolerance.
#[track_caller]
fn assert_lines(got: &[Array2<f64>], want: &[Array2<f64>], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: number of lines");
    for (index, (g, w)) in got.iter().zip(want).enumerate() {
        assert_points(g.view(), w.view(), &format!("{what}: line {index}"));
    }
}

/// The generator's `BINARIES`, then an image without dots and one with a
/// single dot.
fn binaries() -> Vec<Array2<f32>> {
    let mut out: Vec<Array2<f32>> = [
        "bin_0", "bin_4", "bin_5", "bin_7", "rot_0", "rot_1", "rot_2", "few",
    ]
    .iter()
    .map(|name| binary(name))
    .collect();
    out.push(Array2::zeros((30, 30)));
    out.push(binary("one"));
    out
}

// --- select_roi -------------------------------------------------------------

const ROI_CASES: [(f64, bool); 8] = [
    (0.3, false),
    (0.3, true),
    (1.0, false),
    (1.0, true),
    (0.01, false),
    (0.77, true),
    (0.5, false),
    (2.0, true),
];

fn select_roi(tag: &str) {
    let mat: Array2<f32> = load(&format!("roi_{tag}_in"));
    for (i, (ratio, square)) in ROI_CASES.into_iter().enumerate() {
        let want: Array2<f32> = load(&format!("roi_{tag}_{i}"));
        let got = prep::select_roi(mat.view(), ratio, square);
        assert_eq!(got, want, "case {i}");
    }
}

#[test]
fn select_roi_odd_shape() {
    select_roi("odd");
}

#[test]
fn select_roi_even_shape() {
    select_roi("even");
}

// --- normalization ----------------------------------------------------------

#[test]
fn normalization_median() {
    let mat = image("norm_in");
    for size in [51, 7] {
        let want: Array2<f32> = load(&format!("norm_median_{size}"));
        let got = prep::normalization(mat.view(), size).unwrap();
        assert_image(got.view(), want.view(), &format!("size {size}"));
    }
}

fn normalization_fft(case: usize, sigma: f64, pad: usize, mode: PadMode) {
    let mat = image("norm_in");
    let want: Array2<f32> = load(&format!("norm_fft_{case}"));
    let got = prep::normalization_fft(mat.view(), sigma, pad, mode).unwrap();
    assert_image(got.view(), want.view(), "normalization_fft");
}

#[test]
fn normalization_fft_defaults() {
    normalization_fft(0, 10.0, 100, PadMode::Reflect);
}

#[test]
fn normalization_fft_no_pad() {
    normalization_fft(1, 5.0, 0, PadMode::Reflect);
}

#[test]
fn normalization_fft_edge() {
    normalization_fft(2, 8.0, 30, PadMode::Edge);
}

#[test]
fn normalization_fft_mean() {
    normalization_fft(3, 20.0, 40, PadMode::Mean);
}

#[test]
fn normalization_fft_constant() {
    normalization_fft(4, 10.0, 25, PadMode::Constant);
}

#[test]
fn normalization_fft_symmetric() {
    normalization_fft(5, 3.0, 17, PadMode::Symmetric);
}

#[test]
fn normalization_fft_linear_ramp() {
    normalization_fft(6, 12.0, 50, PadMode::LinearRamp);
}

// --- calculate_threshold ----------------------------------------------------

fn calculate_threshold(row: usize, mat: ArrayView2<f32>) {
    let want: Array2<f64> = load("threshold");
    let cases = [
        (Background::Bright, 2.0),
        (Background::Dark, 2.0),
        (Background::Bright, 3.5),
        (Background::Dark, 1.0),
    ];
    for (i, (bgr, snr)) in cases.into_iter().enumerate() {
        let got = prep::calculate_threshold(mat, bgr, snr).unwrap();
        assert_close(got, want[[row, i]], &format!("case {i}"));
    }
}

#[test]
fn calculate_threshold_real05() {
    calculate_threshold(0, image("img_real05").view());
}

#[test]
fn calculate_threshold_real01() {
    calculate_threshold(1, image("img_real01").view());
}

#[test]
fn calculate_threshold_real06() {
    calculate_threshold(2, image("img_real06").view());
}

#[test]
fn calculate_threshold_wide() {
    calculate_threshold(3, image("norm_in").view());
}

#[test]
fn calculate_threshold_tall() {
    calculate_threshold(4, image("norm_in").t().as_standard_layout().view());
}

#[test]
fn calculate_threshold_tiny() {
    calculate_threshold(5, image("norm_in").slice(s![..2, ..3]));
}

// --- binarization -----------------------------------------------------------

fn binarization(case: usize, name: &str, ratio: f64, thres: Option<f64>, denoise: bool) {
    let mat = image(&format!("img_{name}"));
    let want = binary(&format!("bin_{case}"));
    let got = prep::binarization(mat.view(), ratio, thres, denoise).unwrap();
    assert_binary(got.view(), want.view(), "binarization");
}

#[test]
fn binarization_real05_defaults() {
    binarization(0, "real05", 0.3, None, true);
}

#[test]
fn binarization_real05_no_denoise() {
    binarization(1, "real05", 0.3, None, false);
}

#[test]
fn binarization_real05_thres_given() {
    binarization(2, "real05", 0.5, Some(100.0), true);
}

#[test]
fn binarization_real05_thres_calculated() {
    let thres = load::<Array2<f64>>("threshold")[[0, 0]];
    binarization(3, "real05", 0.3, Some(thres), false);
}

#[test]
fn binarization_real01_defaults() {
    binarization(4, "real01", 0.3, None, true);
}

#[test]
fn binarization_real06_bright_dots() {
    binarization(5, "real06", 0.3, None, true);
}

#[test]
fn binarization_real06_ratio() {
    binarization(6, "real06", 0.8, None, true);
}

#[test]
fn binarization_synthetic_defaults() {
    binarization(7, "synth", 0.3, None, true);
}

#[test]
fn binarization_synthetic_thres_given() {
    binarization(8, "synth", 0.3, Some(0.5), false);
}

// --- check_num_dots, calc_size_distance, slopes -----------------------------

#[test]
fn check_num_dots() {
    let want: Array1<f64> = load("check_num_dots");
    for (i, mat) in binaries().iter().take(9).enumerate() {
        assert_eq!(
            prep::check_num_dots(mat.view()),
            want[i] == 1.0,
            "image {i}"
        );
    }
}

#[test]
fn calc_size_distance() {
    let want: Array3<f64> = load("size_dist");
    for (i, mat) in binaries().iter().enumerate() {
        for (k, ratio) in [0.3, 0.5, 1.0].into_iter().enumerate() {
            let what = format!("image {i}, ratio {ratio}");
            let got = prep::calc_size_distance(mat.view(), ratio);
            if want[[i, k, 0]] == FAILED {
                assert!(got.is_err(), "{what}: discorpy raises, got {got:?}");
            } else {
                let (dot_size, dot_dist) = got.unwrap();
                assert_close(dot_size, want[[i, k, 0]], &format!("{what}: size"));
                assert_close(dot_dist, want[[i, k, 1]], &format!("{what}: distance"));
            }
        }
    }
}

fn calc_slope(column: usize, func: fn(ArrayView2<f32>, f64) -> orthoscopic::Result<f64>) {
    let want: Array3<f64> = load("slopes");
    for (i, mat) in binaries().iter().enumerate() {
        for (k, ratio) in [0.3, 0.6, 1.0].into_iter().enumerate() {
            let what = format!("image {i}, ratio {ratio}");
            let got = func(mat.view(), ratio);
            if want[[i, k, column]] == FAILED {
                assert!(got.is_err(), "{what}: discorpy raises, got {got:?}");
            } else {
                assert_close(got.unwrap(), want[[i, k, column]], &what);
            }
        }
    }
}

#[test]
fn calc_hor_slope() {
    calc_slope(0, prep::calc_hor_slope);
}

#[test]
fn calc_ver_slope() {
    calc_slope(1, prep::calc_ver_slope);
}

// --- select_dots_based_size / ratio / distance ------------------------------

fn select_input(k: usize) -> Array2<f32> {
    binary(["noisy", "bin_0", "bin_5"][k])
}

fn select_dots_based_size(k: usize) {
    let mat = select_input(k);
    let dot_size = load::<Array1<f64>>(&format!("select_{k}_param"))[0];
    for (i, ratio) in [0.3, 0.1, 1.5].into_iter().enumerate() {
        let want = binary(&format!("select_{k}_size_{i}"));
        let got = prep::select_dots_based_size(mat.view(), dot_size, ratio).unwrap();
        assert_binary(got.view(), want.view(), &format!("ratio {ratio}"));
    }
}

fn select_dots_based_ratio(k: usize) {
    let mat = select_input(k);
    for (i, ratio) in [0.3, 0.05, 1.0].into_iter().enumerate() {
        let want = binary(&format!("select_{k}_ratio_{i}"));
        let got = prep::select_dots_based_ratio(mat.view(), ratio).unwrap();
        assert_binary(got.view(), want.view(), &format!("ratio {ratio}"));
    }
}

fn select_dots_based_distance(k: usize) {
    let mat = select_input(k);
    let dot_dist = load::<Array1<f64>>(&format!("select_{k}_param"))[1];
    for (i, ratio) in [0.3, 0.1, 0.02].into_iter().enumerate() {
        let want = binary(&format!("select_{k}_dist_{i}"));
        let got = prep::select_dots_based_distance(mat.view(), dot_dist, ratio).unwrap();
        assert_binary(got.view(), want.view(), &format!("ratio {ratio}"));
    }
}

#[test]
fn select_dots_based_size_noisy() {
    select_dots_based_size(0);
}

#[test]
fn select_dots_based_size_real05() {
    select_dots_based_size(1);
}

#[test]
fn select_dots_based_size_real06() {
    select_dots_based_size(2);
}

#[test]
fn select_dots_based_ratio_noisy() {
    select_dots_based_ratio(0);
}

#[test]
fn select_dots_based_ratio_real05() {
    select_dots_based_ratio(1);
}

#[test]
fn select_dots_based_ratio_real06() {
    select_dots_based_ratio(2);
}

#[test]
fn select_dots_based_distance_noisy() {
    select_dots_based_distance(0);
}

#[test]
fn select_dots_based_distance_real05() {
    select_dots_based_distance(1);
}

#[test]
fn select_dots_based_distance_real06() {
    select_dots_based_distance(2);
}

// --- get_points_dot_pattern -------------------------------------------------

fn get_points(case: usize, name: &str, ratio: f64, thres: Option<f64>) {
    let mat = image(&format!("img_{name}"));
    let want: Array2<f64> = load(&format!("points_{case}"));
    let got = prep::get_points_dot_pattern(mat.view(), true, ratio, thres).unwrap();
    assert_points(got.view(), want.view(), "points");
}

#[test]
fn get_points_dot_pattern_real05() {
    get_points(0, "real05", 0.3, None);
}

#[test]
fn get_points_dot_pattern_real06_ratio() {
    get_points(1, "real06", 0.5, None);
}

#[test]
fn get_points_dot_pattern_real01_thres() {
    get_points(2, "real01", 0.3, Some(90.0));
}

#[test]
fn get_points_dot_pattern_synthetic() {
    get_points(3, "synth", 0.3, None);
}

#[test]
fn get_points_dot_pattern_binary_input() {
    let want: Array2<f64> = load("points_binary");
    let got = prep::get_points_dot_pattern(binary("noisy").view(), false, 0.3, None).unwrap();
    assert_points(got.view(), want.view(), "points");
}

#[test]
fn get_points_dot_pattern_rejects_grey_input() {
    let mat = image("img_real05");
    assert!(prep::get_points_dot_pattern(mat.view(), false, 0.3, None).is_err());
}

// --- group_dots_hor_lines / group_dots_ver_lines ----------------------------

/// `(ratio, num_dot_miss, accepted_ratio)`; `None` is the function's default.
const GROUP_CASES: [(f64, usize, Option<f64>); 3] =
    [(0.3, 6, None), (0.2, 3, Some(0.9)), (0.45, 1, Some(0.3))];

fn group_dots(tag: &str, dots: Dots) {
    let param: Array1<f64> = load(&format!("{tag}_param"));
    let (hor_slope, ver_slope, dot_dist) = (param[0], param[1], param[2]);
    for (i, (ratio, miss, accepted)) in GROUP_CASES.into_iter().enumerate() {
        let hor = prep::group_dots_hor_lines(
            dots,
            hor_slope,
            dot_dist,
            ratio,
            miss,
            accepted.unwrap_or(0.65),
        );
        let ver = prep::group_dots_ver_lines(
            dots,
            ver_slope,
            dot_dist,
            ratio,
            miss,
            accepted.unwrap_or(0.75),
        );
        for (k, (way, got)) in [("hor", hor), ("ver", ver)].into_iter().enumerate() {
            let what = format!("{tag} {way} case {i}");
            if param[3 + 2 * i + k] == 1.0 {
                assert_lines(&got.unwrap(), &lines(&format!("{tag}_{way}_{i}")), &what);
            } else {
                assert!(got.is_err(), "{what}: discorpy raises ValueError");
            }
        }
    }
}

#[test]
fn group_dots_lines_image_rotated_negative() {
    group_dots("group_img_0", Dots::Image(binary("rot_0").view()));
}

#[test]
fn group_dots_lines_image_rotated_positive() {
    group_dots("group_img_1", Dots::Image(binary("rot_2").view()));
}

#[test]
fn group_dots_lines_image_noisy() {
    group_dots("group_img_2", Dots::Image(binary("noisy").view()));
}

#[test]
fn group_dots_lines_points_real05() {
    let points: Array2<f64> = load("group_real05_points");
    group_dots("group_real05", Dots::Points(points.view()));
}

#[test]
fn group_dots_lines_points_real02() {
    let points: Array2<f64> = load("group_real02_points");
    group_dots("group_real02", Dots::Points(points.view()));
}

#[test]
fn group_dots_lines_points_tied_grid() {
    let points: Array2<f64> = load("group_grid_points");
    group_dots("group_grid", Dots::Points(points.view()));
}

#[test]
fn group_dots_lines_empty_input() {
    let empty = Array2::<f64>::zeros((0, 2));
    let blank = Array2::<f32>::zeros((20, 20));
    for dots in [Dots::Points(empty.view()), Dots::Image(blank.view())] {
        assert!(prep::group_dots_hor_lines(dots, 0.0, 10.0, 0.3, 6, 0.65).is_err());
        assert!(prep::group_dots_ver_lines(dots, 0.0, 10.0, 0.3, 6, 0.75).is_err());
    }
}

// --- remove_residual_dots_hor / remove_residual_dots_ver --------------------

const RESIDUALS: [f64; 3] = [2.5, 0.5, 0.05];

#[test]
fn remove_residual_dots_hor() {
    let slope = load::<Array1<f64>>("group_real02_param")[0];
    let input = lines("residual_hor_in");
    for (i, residual) in RESIDUALS.into_iter().enumerate() {
        let got = prep::remove_residual_dots_hor(&input, slope, residual).unwrap();
        assert_lines(
            &got,
            &lines(&format!("residual_hor_{i}")),
            &format!("residual {residual}"),
        );
    }
}

#[test]
fn remove_residual_dots_ver() {
    let slope = load::<Array1<f64>>("group_real02_param")[1];
    let input = lines("residual_ver_in");
    for (i, residual) in RESIDUALS.into_iter().enumerate() {
        let got = prep::remove_residual_dots_ver(&input, slope, residual).unwrap();
        assert_lines(
            &got,
            &lines(&format!("residual_ver_{i}")),
            &format!("residual {residual}"),
        );
    }
}

#[test]
fn remove_residual_dots_none_left() {
    let input = lines("residual_hor_in");
    assert!(prep::remove_residual_dots_hor(&input[..3], 0.0, 0.0).is_err());
    assert!(prep::remove_residual_dots_ver(&input[..3], 0.0, 0.0).is_err());
    assert!(prep::remove_residual_dots_hor(&[], 0.0, 2.5).is_err());
}

// --- make_parabola_mask, remove_points_using_parabola_mask ------------------

fn mask_cases() -> [ParabolaMask; 6] {
    let mask = |hor_curviness, ver_curviness, hor_margin, ver_margin, rotate| ParabolaMask {
        hor_curviness,
        ver_curviness,
        hor_margin,
        ver_margin,
        rotate,
    };
    [
        mask(0.3, 0.3, (20, 20), (20, 20), 0.0),
        mask(0.6, 0.1, (10, 40), (5, 30), 0.0),
        mask(0.3, 0.3, (20, 20), (20, 20), 7.5),
        mask(0.5, 0.5, (-5, 25), (30, -8), -30.0),
        mask(0.0, 0.0, (100, 100), (75, 75), 0.0),
        mask(0.3, 0.3, (0, 0), (0, 0), 90.0),
    ]
}

#[test]
fn make_parabola_mask() {
    for (i, mask) in mask_cases().iter().enumerate() {
        let want = binary(&format!("mask_{i}"));
        let got = prep::make_parabola_mask(150, 200, mask).unwrap();
        assert_binary(got.view(), want.view(), &format!("case {i}"));
    }
}

#[test]
fn make_parabola_mask_defaults() {
    let got = prep::make_parabola_mask(260, 300, &ParabolaMask::default()).unwrap();
    assert_binary(got.view(), binary("mask_default").view(), "default");
}

#[test]
fn make_parabola_mask_invalid_margins() {
    let hor = ParabolaMask {
        hor_margin: (100, 101),
        ..ParabolaMask::default()
    };
    assert!(prep::make_parabola_mask(150, 200, &hor).is_err());
    let ver = ParabolaMask {
        ver_margin: (76, 75),
        ..ParabolaMask::default()
    };
    assert!(prep::make_parabola_mask(150, 200, &ver).is_err());
    let points = Array2::<f64>::zeros((1, 2));
    assert!(prep::remove_points_using_parabola_mask(points.view(), 150, 200, &hor).is_err());
}

#[test]
fn remove_points_using_parabola_mask() {
    let points: Array2<f64> = load("mask_points_in");
    for (i, mask) in mask_cases().iter().enumerate() {
        let want: Array2<f64> = load(&format!("mask_points_{i}"));
        let got = prep::remove_points_using_parabola_mask(points.view(), 150, 200, mask).unwrap();
        assert_eq!(got, want, "case {i}");
    }
}

// --- rotate_points, remove_subset_points ------------------------------------

#[test]
fn rotate_points_degree() {
    let points: Array2<f64> = load("rotate_in");
    let want: Array2<f64> = load("rotate_deg");
    let got = prep::rotate_points(points.view(), 33.3, true);
    assert_points(got.view(), want.view(), "degree");
}

#[test]
fn rotate_points_radian() {
    let points: Array2<f64> = load("rotate_in");
    let want: Array2<f64> = load("rotate_rad");
    let got = prep::rotate_points(points.view(), -1.2, false);
    assert_points(got.view(), want.view(), "radian");
}

#[test]
fn remove_subset_points() {
    let points: Array2<f64> = load("subset_points");
    let selected: Array2<f64> = load("subset_selected");
    let want: Array2<f64> = load("subset_out");
    let got = prep::remove_subset_points(selected.view(), points.view());
    assert_eq!(got, want);
}

// --- group_dots_*_lines_based_polyfit ---------------------------------------

fn polyfit_cases() -> [PolyfitGrouping; 4] {
    let options = |ratio, num_dot_miss, accepted_ratio, overlap_ratio, order| PolyfitGrouping {
        ratio,
        num_dot_miss,
        accepted_ratio,
        overlap_ratio,
        order,
    };
    [
        PolyfitGrouping::default(),
        options(0.2, 2, 0.5, 0.3, 3),
        options(0.15, 1, 0.2, 1.5, 1),
        options(0.3, 100_000, 0.8, 0.0, 2),
    ]
}

/// Rows reordered by the other coordinate inside every run of exactly equal
/// `key` coordinates. discorpy orders a line with `np.argsort`, whose order
/// among equal keys depends on the CPU numpy runs on.
fn ties_ordered(line: &Array2<f64>, key: usize) -> Array2<f64> {
    let mut rows: Vec<[f64; 2]> = line.outer_iter().map(|p| [p[0], p[1]]).collect();
    for run in rows.chunk_by_mut(|a, b| a[key] == b[key]) {
        run.sort_by(|a, b| a[1 - key].total_cmp(&b[1 - key]));
    }
    Array2::from(rows)
}

/// `input` is the position of `tag` in the generator's `POLY_INPUTS`.
fn group_polyfit(input: usize, tag: &str, points: ArrayView2<f64>) {
    let param: Array1<f64> = load(&format!("polyfit_{tag}_param"));
    let status: Array1<f64> = load("polyfit_status");
    for (i, options) in polyfit_cases().iter().enumerate() {
        let hor = prep::group_dots_hor_lines_based_polyfit(points, param[0], param[2], options);
        let ver = prep::group_dots_ver_lines_based_polyfit(points, param[1], param[2], options);
        for (k, (way, got)) in [("hor", hor), ("ver", ver)].into_iter().enumerate() {
            let what = format!("{tag} {way} case {i}");
            if status[input * 8 + 2 * i + k] == 1.0 {
                let ordered = |lines: Vec<Array2<f64>>| -> Vec<Array2<f64>> {
                    lines.iter().map(|line| ties_ordered(line, 1 - k)).collect()
                };
                let want = ordered(lines(&format!("polyfit_{tag}_{way}_{i}")));
                assert_lines(&ordered(got.unwrap()), &want, &what);
            } else {
                assert!(got.is_err(), "{what}: discorpy raises ValueError");
            }
        }
    }
}

#[test]
fn group_dots_lines_based_polyfit_barrel() {
    let points: Array2<f64> = load("polyfit_fish_points");
    group_polyfit(0, "fish", points.view());
}

#[test]
fn group_dots_lines_based_polyfit_real05() {
    let points: Array2<f64> = load("group_real05_points");
    group_polyfit(1, "real05", points.view());
}

#[test]
fn group_dots_lines_based_polyfit_tied_grid() {
    let points: Array2<f64> = load("group_grid_points");
    group_polyfit(2, "grid", points.view());
}

#[test]
fn group_dots_lines_based_polyfit_short_seed() {
    let points: Array2<f64> = load("polyfit_quirk_points");
    group_polyfit(3, "quirk", points.view());
}

#[test]
fn group_dots_lines_based_polyfit_empty_input() {
    let empty = Array2::<f64>::zeros((0, 2));
    let options = PolyfitGrouping::default();
    assert!(prep::group_dots_hor_lines_based_polyfit(empty.view(), 0.0, 10.0, &options).is_err());
    assert!(prep::group_dots_ver_lines_based_polyfit(empty.view(), 0.0, 10.0, &options).is_err());
}
