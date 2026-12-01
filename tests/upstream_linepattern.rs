//! discorpy's `tests/test_linepattern.py`, test for test. The noisy inputs
//! come from `tools/gen_fixtures_upstream.py`; discorpy's `float64` images
//! are `f32`.

mod upstream {
    pub mod approx;
    pub mod fixtures;
}

use ndarray::{array, Array1, Array2, ArrayView1};
use orthoscopic::ndi::{self, Extend};
use orthoscopic::prep::linepattern::{
    self as lipa, Background, CrossOptions, Direction, ExtremaOptions, Extremum, PeakFit,
    SlopeOptions,
};
use upstream::approx::assert_almost_equal;
use upstream::fixtures::npy;

const EPS: f64 = 1e-6;
/// `setUp`'s `step`.
const DIST: f64 = 20.0;
/// `setUp` draws a line at each of `range(step + pad, 128 - pad, step)`.
const NUM_HLINE: usize = 5;
const NUM_VLINE: usize = 5;

/// `setUp`'s `self.mat`.
fn mat() -> Array2<f32> {
    npy("lipa_mat")
}

/// `__make_chessboard`.
fn make_chessboard(hei: usize, wid: usize, step: usize) -> Array2<f32> {
    Array2::from_shape_fn((hei, wid), |(i, j)| {
        if (i / step + j / step).is_multiple_of(2) {
            1.0
        } else {
            0.0
        }
    })
}

/// `make_chessboard(90, 120, 30) + level * np.random.rand(90, 120)` after
/// `np.random.seed(1)`.
fn noisy_chessboard(level: f64) -> Array2<f32> {
    let noise: Array2<f64> = npy("lipa_chessboard_noise");
    let mut chessboard = make_chessboard(90, 120, 30);
    chessboard.zip_mut_with(&noise, |c, &n| *c = (f64::from(*c) + level * n) as f32);
    chessboard
}

/// `ndi.gaussian_filter1d(line, 3)`.
fn smooth(line: ArrayView1<f32>) -> Array1<f64> {
    ndi::gaussian_filter1d(line.mapv(f64::from).view(), 3.0, Extend::Reflect).unwrap()
}

/// `np.abs(np.diff(np.sort(column)))`.
fn sorted_gaps(column: ArrayView1<f64>) -> Array1<f64> {
    let mut sorted = column.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted.windows(2).map(|w| (w[1] - w[0]).abs()).collect()
}

#[test]
fn test_select_good_peaks() {
    let list_data = array![0.0, 1.5, 5.0, 1.5, 0.0, 0.0, 3.0, 10.0, 3.0, 0.0];
    let peaks = [2, 7];
    let opts = PeakFit {
        tol: 0.1,
        sigma: 0.0,
        ..PeakFit::default()
    };
    let result = lipa::select_good_peaks(list_data.view(), &peaks, 3, &opts).unwrap();
    assert_eq!(result, peaks);
    assert!(result.len() == 2);
    let list_data = array![0.0, 1.0, 2.0, 9.0, 2.0, 1.0, 0.0, 0.0, 3.0, 10.0, 3.0, 0.0, 0.0];
    let peaks = [3, 9];
    let opts = PeakFit {
        tol: 0.3,
        sigma: 1.0,
        ..PeakFit::default()
    };
    let result = lipa::select_good_peaks(list_data.view(), &peaks, 3, &opts).unwrap();
    assert_eq!(result, peaks);
    assert!(result.len() == 2);
}

#[test]
fn test_sliding_window_slope() {
    let list_data = array![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0];
    let result = lipa::sliding_window_slope(list_data.view(), 3, false).unwrap();
    let expected = array![0.5, 1.0, 1.0, 1.0, 1.0, 0.5];
    assert_almost_equal(result.mapv(f64::from).view(), expected.view(), 1);
    let result = lipa::sliding_window_slope(list_data.view(), 3, true).unwrap();
    let expected = array![0.6, 1.2, 1.2, 1.2, 1.2, 0.6];
    assert_almost_equal(result.mapv(f64::from).view(), expected.view(), 1);
}

#[test]
fn test_get_local_extrema_points() {
    let size = 800;
    let num_point = (10..size - 10).step_by(50).count();
    let list_data: Array1<f64> = npy("lipa_extrema");
    let opts = ExtremaOptions {
        option: Extremum::Min,
        radius: 7,
        sensitive: 0.2,
        denoise: false,
        norm: true,
        ..ExtremaOptions::default()
    };
    let points = lipa::get_local_extrema_points(list_data.view(), &opts).unwrap();
    let list_mp = points.mapv(|p| list_data[p as usize]);
    let thres = 0.2;
    assert!(num_point == points.len() && list_mp.iter().all(|&v| v < thres) && !list_mp.is_empty());

    let list_data = list_data.mapv(|v| (1.0 - v) as f32);
    let thres = (1.0 - thres) as f32;
    let opts = ExtremaOptions {
        option: Extremum::Max,
        ..opts
    };
    let points = lipa::get_local_extrema_points(list_data.view(), &opts).unwrap();
    let list_mp = points.mapv(|p| list_data[p as usize]);
    assert!(num_point == points.len() && list_mp.iter().all(|&v| v > thres) && !list_mp.is_empty());
}

#[test]
fn test_calc_slope_distance_hor_lines() {
    let opts = SlopeOptions {
        ratio: 0.8,
        radius: 4,
        denoise: false,
        norm: false,
        subpixel: false,
        ..SlopeOptions::default()
    };
    let (slope, distance) = lipa::calc_slope_distance_hor_lines(mat().view(), &opts).unwrap();
    assert!(slope.abs() < EPS && (distance - DIST).abs() <= 1.0);
}

#[test]
fn test_calc_slope_distance_ver_lines() {
    let opts = SlopeOptions {
        ratio: 0.8,
        radius: 4,
        denoise: false,
        norm: false,
        subpixel: false,
        ..SlopeOptions::default()
    };
    let (slope, distance) = lipa::calc_slope_distance_ver_lines(mat().view(), &opts).unwrap();
    assert!(slope.abs() < EPS && (distance - DIST).abs() <= 1.0);
}

/// The options both cross-point tests count the lines with.
fn gap_peaks() -> ExtremaOptions {
    ExtremaOptions {
        option: Extremum::Max,
        radius: 4,
        denoise: false,
        norm: false,
        subpixel: false,
        ..ExtremaOptions::default()
    }
}

#[test]
fn test_get_cross_points_hor_lines() {
    let mat = mat();
    let slope_opts = SlopeOptions {
        ratio: 0.5,
        radius: 4,
        denoise: false,
        norm: false,
        ..SlopeOptions::default()
    };
    let (slope_ver, dist_ver) =
        lipa::calc_slope_distance_ver_lines(mat.view(), &slope_opts).unwrap();
    let cross_opts = CrossOptions {
        bgr: Background::Bright,
        radius: 4,
        ratio: 0.5,
        denoise: true,
        norm: true,
        offset: 0,
        ..CrossOptions::default()
    };
    let list_points =
        lipa::get_cross_points_hor_lines(mat.view(), slope_ver, dist_ver, &cross_opts).unwrap();
    let list_data = sorted_gaps(list_points.column(0));
    let num_line = lipa::get_local_extrema_points(list_data.view(), &gap_peaks())
        .unwrap()
        .len();
    assert!(num_line == NUM_HLINE - 1);
}

#[test]
fn test_get_cross_points_ver_lines() {
    let mat = mat();
    let slope_opts = SlopeOptions {
        ratio: 0.5,
        radius: 4,
        denoise: false,
        norm: false,
        ..SlopeOptions::default()
    };
    let (slope_hor, dist_hor) =
        lipa::calc_slope_distance_hor_lines(mat.view(), &slope_opts).unwrap();
    let cross_opts = CrossOptions {
        bgr: Background::Bright,
        radius: 4,
        ratio: 0.5,
        denoise: true,
        norm: true,
        offset: 0,
        ..CrossOptions::default()
    };
    let list_points =
        lipa::get_cross_points_ver_lines(mat.view(), slope_hor, dist_hor, &cross_opts).unwrap();
    let list_data = sorted_gaps(list_points.column(1));
    let num_line = lipa::get_local_extrema_points(list_data.view(), &gap_peaks())
        .unwrap()
        .len();
    assert!(num_line == NUM_VLINE - 1);
}

#[test]
fn test_convert_chessboard_to_linepattern() {
    let chessboard = noisy_chessboard(0.4);
    let line_pattern =
        lipa::convert_chessboard_to_linepattern(chessboard.view(), true, Background::Bright, 3.0)
            .unwrap();

    let line1 = smooth(line_pattern.row(10));
    let line2 = smooth(line_pattern.column(10));
    let opts = ExtremaOptions {
        radius: 7,
        sensitive: 0.2,
        denoise: false,
        norm: false,
        ..ExtremaOptions::default()
    };
    let points1 = lipa::get_local_extrema_points(line1.view(), &opts).unwrap();
    let points2 = lipa::get_local_extrema_points(line2.view(), &opts).unwrap();
    let (num1, num2) = (points1.len(), points2.len());
    assert!(num1 == 3 && num2 == 2);

    let line_pattern =
        lipa::convert_chessboard_to_linepattern(chessboard.view(), false, Background::Dark, 3.0)
            .unwrap();
    let line1 = smooth(line_pattern.row(10));
    let line2 = smooth(line_pattern.column(10));
    let opts = ExtremaOptions {
        option: Extremum::Max,
        radius: 7,
        sensitive: 0.2,
        denoise: false,
        ..ExtremaOptions::default()
    };
    let points1 = lipa::get_local_extrema_points(line1.view(), &opts).unwrap();
    let points2 = lipa::get_local_extrema_points(line2.view(), &opts).unwrap();
    let (num1, num2) = (points1.len(), points2.len());
    assert!(num1 == 3 && num2 == 2);
}

#[test]
fn test_get_tilted_profile() {
    let chessboard = noisy_chessboard(0.2);
    let line_pattern =
        lipa::convert_chessboard_to_linepattern(chessboard.view(), true, Background::Bright, 3.0)
            .unwrap();
    let (_, _, line1) =
        lipa::get_tilted_profile(line_pattern.view(), 22.0, 10.0, Direction::Horizontal).unwrap();
    let (_, _, line2) =
        lipa::get_tilted_profile(line_pattern.view(), 22.0, -10.0, Direction::Vertical).unwrap();
    let opts = ExtremaOptions {
        option: Extremum::Min,
        radius: 7,
        sensitive: 0.2,
        denoise: true,
        ..ExtremaOptions::default()
    };
    let points1 = lipa::get_local_extrema_points(line1.view(), &opts).unwrap();
    let points2 = lipa::get_local_extrema_points(line2.view(), &opts).unwrap();
    let (num1, num2) = (points1.len(), points2.len());
    assert!(num1 == 3 && num2 == 2);
}
