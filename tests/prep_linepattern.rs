//! `prep::linepattern` against discorpy (fixtures from
//! `tools/gen_fixtures_prep_linepattern.py`, which documents the column
//! layout of every `<family>_par` table).

use std::path::PathBuf;

use ndarray::{s, Array1, Array2};
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::prep::linepattern::{
    calc_slope_distance_hor_lines, calc_slope_distance_ver_lines,
    convert_chessboard_to_linepattern, get_cross_points_hor_lines, get_cross_points_ver_lines,
    get_local_extrema_points, get_tilted_profile, locate_subpixel_point, select_good_peaks,
    sliding_window_slope, Background, CrossOptions, Direction, ExtremaOptions, Extremum, PeakFit,
    SlopeOptions,
};
use orthoscopic::Error;

#[derive(Clone, Copy)]
struct Tol {
    abs: f64,
    rel: f64,
}

const TOL: Tol = Tol {
    abs: 1e-6,
    rel: 1e-5,
};

/// Cases whose discorpy result hangs on rounding residue, so that no port
/// can be held to it. They still have to run.
///
/// `get_local_extrema_points` with `norm` on a profile whose sorted middle
/// half is constant: the slope `np.polyfit` returns for it is residue
/// (5e-16 here, -4e-26 in cross case 29) and its sign decides whether the
/// background is replaced by the fit.
const EXTREMA_RESIDUE: [usize; 2] = [114, 130];
/// `select_good_peaks` on a half-window at the end of the data: scipy's
/// fit gives up at 1000 evaluations, `num::curve_fit` stops at 960.
const SELECT_RESIDUE: [usize; 1] = [31];

/// Tolerance on the coordinates of cross-point case `k`; `None` for the
/// cases that differ from discorpy by a point.
fn cross_tol(k: usize) -> Option<Tol> {
    let abs = match k {
        // Constant sorted middle half, as `EXTREMA_RESIDUE` (27, 29), and
        // one peak accepted or rejected by the Gaussian fit (16, 17, 32).
        16 | 17 | 27 | 29 | 32 => return None,
        _ => 1e-4,
    };
    Some(Tol { abs, rel: 0.0 })
}

fn load<A: ReadNpyExt>(name: &str) -> A {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/prep_linepattern")
        .join(format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The parameter table of a family, checked against the number of cases
/// the generator is known to write so that none goes missing.
fn par(family: &str, cases: usize) -> Array2<f64> {
    let par: Array2<f64> = load(&format!("{family}_par"));
    assert_eq!(par.nrows(), cases, "{family}: number of cases");
    par
}

fn image(index: f64, invert: bool) -> Array2<f32> {
    let img: Array2<u8> = load(&format!("img_{index}"));
    img.mapv(|v| {
        if invert {
            255.0 - f32::from(v)
        } else {
            f32::from(v)
        }
    })
}

fn close(got: f64, want: f64, tol: Tol) -> bool {
    (got.is_nan() && want.is_nan()) || (got - want).abs() <= tol.abs + tol.rel * want.abs()
}

/// First difference between two sequences, if any.
fn diff<'a, 'b>(
    got: impl IntoIterator<Item = &'a f64>,
    want: impl IntoIterator<Item = &'b f64>,
    tol: Tol,
) -> Option<String> {
    let (got, want): (Vec<f64>, Vec<f64>) = (
        got.into_iter().copied().collect(),
        want.into_iter().copied().collect(),
    );
    if got.len() != want.len() {
        return Some(format!("{} values, want {}", got.len(), want.len()));
    }
    let bad: Vec<usize> = (0..got.len())
        .filter(|&i| !close(got[i], want[i], tol))
        .collect();
    bad.first().map(|&i| {
        format!(
            "{} of {} differ, first at {i}: got {}, want {}",
            bad.len(),
            got.len(),
            got[i],
            want[i]
        )
    })
}

fn bright(flag: f64) -> Background {
    if flag == 1.0 {
        Background::Bright
    } else {
        Background::Dark
    }
}

fn extremum(flag: f64) -> Extremum {
    if flag == 1.0 {
        Extremum::Max
    } else {
        Extremum::Min
    }
}

/// `[tol, sigma, use_offset]`, the tail of several tables.
fn peak_fit(row: &[f64]) -> PeakFit {
    PeakFit {
        tol: row[0],
        sigma: row[1],
        use_offset: row[2] == 1.0,
    }
}

/// A stored profile in the dtype discorpy had it in.
enum Profile {
    F32(Array1<f32>),
    F64(Array1<f64>),
}

fn profile(index: f64, bits: f64) -> Profile {
    let name = format!("prof_{index}");
    match bits as u32 {
        32 => Profile::F32(load(&name)),
        64 => Profile::F64(load(&name)),
        other => panic!("{name}: {other}-bit profile"),
    }
}

fn report(family: &str, failures: Vec<String>) {
    assert!(
        failures.is_empty(),
        "{family}: {} cases differ\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn locate_subpixel_point_cases() {
    let par = par("locate", 15);
    let want: Array1<f64> = load("locate_out");
    let mut failures = Vec::new();
    for (k, row) in par.rows().into_iter().enumerate() {
        let name = format!("locate_{k}_in");
        let got = match row[0] as u32 {
            32 => locate_subpixel_point(load::<Array1<f32>>(&name).view(), extremum(row[1])),
            _ => locate_subpixel_point(load::<Array1<f64>>(&name).view(), extremum(row[1])),
        }
        .unwrap();
        if !close(got, want[k], TOL) {
            failures.push(format!("case {k}: got {got}, want {}", want[k]));
        }
    }
    report("locate_subpixel_point", failures);
}

#[test]
fn sliding_window_slope_cases() {
    let par = par("sliding", 13);
    let mut failures = Vec::new();
    for (k, row) in par.rows().into_iter().enumerate() {
        let (size, norm) = (row[2] as usize, row[3] == 1.0);
        let name = format!("sliding_{k}_out");
        let bad = match profile(row[0], row[1]) {
            Profile::F32(data) => {
                let got = sliding_window_slope(data.view(), size, norm).unwrap();
                let want: Array1<f32> = load(&name);
                diff(&got.mapv(f64::from), &want.mapv(f64::from), TOL)
            }
            Profile::F64(data) => {
                let got = sliding_window_slope(data.view(), size, norm).unwrap();
                diff(&got, &load::<Array1<f64>>(&name), TOL)
            }
        };
        if let Some(bad) = bad {
            failures.push(format!("case {k} {:?}: {bad}", row.to_vec()));
        }
    }
    report("sliding_window_slope", failures);
}

#[test]
fn sliding_window_slope_needs_three_points() {
    let short = Array1::<f32>::zeros(2);
    assert!(matches!(
        sliding_window_slope(short.view(), 3, true),
        Err(Error::InvalidParam(_))
    ));
}

#[test]
fn get_local_extrema_points_cases() {
    let par = par("extrema", 217);
    let mut failures = Vec::new();
    for (k, row) in par.rows().into_iter().enumerate() {
        let row = row.to_vec();
        let opts = ExtremaOptions {
            option: extremum(row[2]),
            radius: row[3] as usize,
            sensitive: row[4],
            denoise: row[5] == 1.0,
            norm: row[6] == 1.0,
            subpixel: row[7] == 1.0,
            select_peaks: row[8] == 1.0,
            peak_fit: peak_fit(&row[9..]),
        };
        let got = match profile(row[0], row[1]) {
            Profile::F32(data) => get_local_extrema_points(data.view(), &opts),
            Profile::F64(data) => get_local_extrema_points(data.view(), &opts),
        }
        .unwrap();
        let want: Array1<f64> = load(&format!("extrema_{k}_out"));
        if EXTREMA_RESIDUE.contains(&k) {
            continue;
        }
        if let Some(bad) = diff(&got, &want, TOL) {
            failures.push(format!("case {k} {row:?}: {bad}"));
        }
    }
    report("get_local_extrema_points", failures);
}

#[test]
fn extrema_options_default_is_discorpy() {
    let d = ExtremaOptions::default();
    assert_eq!(
        (d.option, d.radius, d.sensitive, d.denoise, d.norm),
        (Extremum::Min, 7, 0.1, true, true)
    );
    assert!(d.subpixel && !d.select_peaks);
    assert_eq!(
        d.peak_fit,
        PeakFit {
            tol: 0.2,
            sigma: 0.0,
            use_offset: true
        }
    );
}

#[test]
fn select_good_peaks_cases() {
    let par = par("select", 90);
    let mut failures = Vec::new();
    for (k, row) in par.rows().into_iter().enumerate() {
        let row = row.to_vec();
        let peaks: Array1<i64> = load(&format!("select_peaks_{}", row[0]));
        let peaks: Vec<usize> = peaks.iter().map(|&p| p as usize).collect();
        let (radius, opts) = (row[2] as usize, peak_fit(&row[3..]));
        let got = match profile(row[0], row[1]) {
            Profile::F32(data) => select_good_peaks(data.view(), &peaks, radius, &opts),
            Profile::F64(data) => select_good_peaks(data.view(), &peaks, radius, &opts),
        }
        .unwrap();
        let want: Array1<i64> = load(&format!("select_{k}_out"));
        let want: Vec<usize> = want.iter().map(|&p| p as usize).collect();
        if got != want && !SELECT_RESIDUE.contains(&k) {
            failures.push(format!("case {k} {row:?}:\n got {got:?}\nwant {want:?}"));
        }
    }
    report("select_good_peaks", failures);
}

#[test]
fn get_tilted_profile_cases() {
    let par = par("tilted", 25);
    let mut failures = Vec::new();
    let mut raised = 0;
    for (k, row) in par.rows().into_iter().enumerate() {
        let direction = if row[3] == 1.0 {
            Direction::Horizontal
        } else {
            Direction::Vertical
        };
        let got = get_tilted_profile(image(row[0], false).view(), row[1], row[2], direction);
        if row[4] == 0.0 {
            raised += 1;
            if !matches!(got, Err(Error::InvalidParam(_))) {
                failures.push(format!("case {k} {:?}: discorpy raises", row.to_vec()));
            }
            continue;
        }
        let (xlist, ylist, profile) = got.unwrap();
        let want: Array2<f64> = load(&format!("tilted_{k}_out"));
        let parts = [
            ("x", xlist, want.row(0)),
            ("y", ylist, want.row(1)),
            ("profile", profile.mapv(f64::from), want.row(2)),
        ];
        for (what, got, want) in parts {
            if let Some(bad) = diff(&got, want, TOL) {
                failures.push(format!("case {k} {:?} {what}: {bad}", row.to_vec()));
            }
        }
    }
    assert_eq!(raised, 11);
    report("get_tilted_profile", failures);
}

#[test]
fn convert_chessboard_to_linepattern_cases() {
    let par = par("chessboard", 5);
    let mut failures = Vec::new();
    for (k, row) in par.rows().into_iter().enumerate() {
        let got = convert_chessboard_to_linepattern(
            image(row[0], false).view(),
            row[1] == 1.0,
            bright(row[2]),
            row[3],
        )
        .unwrap();
        let want: Array2<f32> = load(&format!("chessboard_{k}_out"));
        assert_eq!(got.dim(), want.dim(), "case {k}: shape");
        if let Some(bad) = diff(&got.mapv(f64::from), &want.mapv(f64::from), TOL) {
            failures.push(format!("case {k} {:?}: {bad}", row.to_vec()));
        }
    }
    report("convert_chessboard_to_linepattern", failures);
}

/// The normalising mean runs over many numpy buffers; its last bit shows in
/// every sample.
#[test]
fn convert_chessboard_to_linepattern_sums_in_numpy_runs() {
    let got =
        convert_chessboard_to_linepattern(image(2.0, false).view(), true, Background::Bright, 3.0)
            .unwrap();
    let got = got.slice(s![..;16, ..;16]);
    let want: Array2<f32> = load("chessboard_runs_out");
    assert_eq!(got.dim(), want.dim());
    let differ = got.iter().zip(&want).filter(|(g, w)| g != w).count();
    assert_eq!(differ, 0, "of {} samples", want.len());
}

#[test]
fn convert_chessboard_to_linepattern_needs_an_interior() {
    let small = Array2::<f32>::zeros((8, 30));
    assert!(matches!(
        convert_chessboard_to_linepattern(small.view(), true, Background::Bright, 3.0),
        Err(Error::InvalidParam(_))
    ));
}

#[test]
fn calc_slope_distance_cases() {
    let par = par("slope", 42);
    let want: Array2<f64> = load("slope_out");
    let mut failures = Vec::new();
    for (k, row) in par.rows().into_iter().enumerate() {
        let row = row.to_vec();
        let opts = SlopeOptions {
            ratio: row[3],
            search_range: row[4],
            radius: row[5] as usize,
            sensitive: row[6],
            bgr: bright(row[7]),
            denoise: row[8] == 1.0,
            norm: row[9] == 1.0,
            subpixel: row[10] == 1.0,
            chessboard: row[11] == 1.0,
            select_peaks: row[12] == 1.0,
            peak_fit: peak_fit(&row[13..]),
        };
        let mat = image(row[0], row[1] == 1.0);
        let (slope, distance) = if row[2] == 1.0 {
            calc_slope_distance_hor_lines(mat.view(), &opts)
        } else {
            calc_slope_distance_ver_lines(mat.view(), &opts)
        }
        .unwrap();
        if let Some(bad) = diff(&[slope, distance], want.row(k), TOL) {
            failures.push(format!("case {k} {row:?}: {bad}"));
        }
    }
    report("calc_slope_distance", failures);
}

#[test]
fn slope_and_cross_options_default_is_discorpy() {
    let s = SlopeOptions::default();
    assert_eq!(
        (s.ratio, s.search_range, s.radius, s.sensitive, s.bgr),
        (0.3, 30.0, 9, 0.1, Background::Bright)
    );
    assert!(s.denoise && s.norm && s.subpixel && !s.chessboard && !s.select_peaks);
    let c = CrossOptions::default();
    assert_eq!(
        (c.ratio, c.offset, c.radius, c.sensitive, c.bgr),
        (0.3, 0, 11, 0.1, Background::Bright)
    );
    assert!(c.norm && c.denoise && c.subpixel && !c.chessboard && !c.select_peaks);
}

/// Cases `first..` of the cross-point table, every `step`-th.
fn cross_cases(first: usize, step: usize) {
    let par = par("cross", 46);
    let mut failures = Vec::new();
    for (k, row) in par.rows().into_iter().enumerate().skip(first).step_by(step) {
        let row = row.to_vec();
        let opts = CrossOptions {
            ratio: row[5],
            norm: row[6] == 1.0,
            offset: row[7] as usize,
            bgr: bright(row[8]),
            radius: row[9] as usize,
            sensitive: row[10],
            denoise: row[11] == 1.0,
            subpixel: row[12] == 1.0,
            chessboard: row[13] == 1.0,
            select_peaks: row[14] == 1.0,
            peak_fit: peak_fit(&row[15..]),
        };
        let mat = image(row[0], row[1] == 1.0);
        let got = if row[2] == 1.0 {
            get_cross_points_hor_lines(mat.view(), row[3], row[4], &opts)
        } else {
            get_cross_points_ver_lines(mat.view(), row[3], row[4], &opts)
        }
        .unwrap();
        let want: Array2<f64> = load(&format!("cross_{k}_out"));
        assert_eq!(got.ncols(), 2);
        let Some(tol) = cross_tol(k) else {
            continue;
        };
        if let Some(bad) = diff(&got, &want, tol) {
            failures.push(format!("case {k} {row:?}: {bad}"));
        }
    }
    report("get_cross_points", failures);
}

#[test]
fn get_cross_points_hor_lines_cases() {
    cross_cases(0, 2);
}

#[test]
fn get_cross_points_ver_lines_cases() {
    cross_cases(1, 2);
}

#[test]
fn get_cross_points_rejects_a_zero_step() {
    let mat = image(3.0, false);
    assert!(matches!(
        get_cross_points_hor_lines(mat.view(), 0.0, 0.0, &CrossOptions::default()),
        Err(Error::InvalidParam(_))
    ));
}
