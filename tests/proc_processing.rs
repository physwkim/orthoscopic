//! `orthoscopic::proc` against `discorpy.proc.processing`; fixtures from
//! `tools/gen_fixtures_proc.py`, whose case names are mirrored here.

use ndarray::{s, Array1, Array2};
use ndarray_npy::read_npy;
use orthoscopic::proc::{self, GridLines, InputOrder, Mapping, Method, Scale};

/// Closed-form and least-squares results.
const EXACT: f64 = 1e-8;
/// Results that go through `minimize`.
const OPTIMISED: f64 = 1e-6;
/// Radial coefficients against numpy's own. The systems have condition
/// numbers of 1e12 to 1e14 and LAPACK's answer is that far from the exact
/// least-squares solution (`*_exact`), which is held to `EXACT`.
const LAPACK: f64 = 2e-5;
/// Results of a pitch optimisation against discorpy's own. scipy runs it
/// in float32 there and stops on precision loss short of the minimum; the
/// same call started in float64 (`*_x64`) is held to `OPTIMISED`. The
/// pitch error reaches the grid points at 1e-4 and, amplified by the
/// radial system, its coefficients at 2e-2.
const F32_START_POINTS: f64 = 1e-4;
const F32_START_COEF: f64 = 2e-2;

fn fixture(name: &str) -> String {
    format!(
        "{}/tests/fixtures/proc/{name}.npy",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn vec1(name: &str) -> Array1<f64> {
    read_npy(fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn mat(name: &str) -> Array2<f64> {
    read_npy(fixture(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// A group of lines stored as stacked points plus points per line.
fn lines(name: &str) -> Vec<Array2<f64>> {
    let points = mat(name);
    let mut start = 0;
    vec1(&format!("{name}_len"))
        .iter()
        .map(|&n| {
            let stop = start + n as usize;
            let line = points.slice(s![start..stop, ..]).to_owned();
            start = stop;
            line
        })
        .collect()
}

fn dataset(ds: &str) -> GridLines {
    (lines(&format!("{ds}_hor")), lines(&format!("{ds}_ver")))
}

fn collect<'a>(
    got: impl IntoIterator<Item = &'a f64>,
    want: impl IntoIterator<Item = &'a f64>,
    what: &str,
) -> (Vec<f64>, Vec<f64>) {
    let (got, want): (Vec<f64>, Vec<f64>) = (
        got.into_iter().copied().collect(),
        want.into_iter().copied().collect(),
    );
    assert_eq!(got.len(), want.len(), "{what}: length");
    (got, want)
}

/// Every value within `tol` of the reference, relative to its magnitude.
fn check<'a>(
    got: impl IntoIterator<Item = &'a f64>,
    want: impl IntoIterator<Item = &'a f64>,
    tol: f64,
    what: &str,
) {
    let (got, want) = collect(got, want, what);
    let gap = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs() / w.abs())
        .fold(0.0, f64::max);
    assert!(
        gap <= tol,
        "{what}: got {got:?}, want {want:?}, gap {gap:e}"
    );
}

/// Coordinates within `tol` of the reference, relative to the largest
/// coordinate: a point set straddles zero, where a per-value ratio is
/// meaningless.
fn check_points<'a>(
    got: impl IntoIterator<Item = &'a f64>,
    want: impl IntoIterator<Item = &'a f64>,
    tol: f64,
    what: &str,
) {
    let (got, want) = collect(got, want, what);
    let scale = want.iter().fold(0.0, |m: f64, w| m.max(w.abs()));
    let gap = got
        .iter()
        .zip(&want)
        .map(|(g, w)| (g - w).abs() / scale)
        .fold(0.0, f64::max);
    assert!(gap <= tol, "{what}: gap {gap:e} of scale {scale:e}");
}

fn check_pair(got: (f64, f64), name: &str, tol: f64) {
    check(&[got.0, got.1], &vec1(name), tol, name);
}

fn check_lines(got: &[Array2<f64>], name: &str, tol: f64) {
    let want = lines(name);
    assert_eq!(got.len(), want.len(), "{name}: number of lines");
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g.dim(), w.dim(), "{name}: shape of line {i}");
        check_points(g, w, tol, &format!("{name} line {i}"));
    }
}

/// A regenerated grid: the fixture holds the horizontal lines, and the
/// vertical lines are the same points transposed.
fn check_cross_grid(got: &GridLines, name: &str, tol: f64) {
    let (hor, ver) = got;
    check_lines(hor, name, tol);
    assert!(!hor.is_empty(), "{name}: no line");
    assert_eq!(
        ver.len(),
        hor[0].nrows(),
        "{name}: number of vertical lines"
    );
    for (j, vline) in ver.iter().enumerate() {
        assert_eq!(vline.nrows(), hor.len(), "{name}: vertical line {j}");
        for (i, hline) in hor.iter().enumerate() {
            assert_eq!(vline.row(i), hline.row(j), "{name}: point ({i}, {j})");
        }
    }
}

fn check_grid(got: &GridLines, name: &str, tol: f64) {
    check_lines(&got.0, &format!("{name}_hor"), tol);
    check_lines(&got.1, &format!("{name}_ver"), tol);
}

fn flag(value: bool) -> &'static str {
    if value {
        "t"
    } else {
        "f"
    }
}

const SCALES: [(&str, Scale); 5] = [
    ("mean", Scale::Mean),
    ("median", Scale::Median),
    ("min", Scale::Min),
    ("max", Scale::Max),
    ("factor", Scale::Factor(1.3)),
];

const METHODS: [(&str, Method); 4] = [
    ("mean", Method::Mean),
    ("median", Method::Median),
    ("min", Method::Min),
    ("max", Method::Max),
];

// ------------------------------------------------------------------ radial

fn cod_coarse(ds: &str) {
    let (hor, ver) = dataset(ds);
    let got = proc::find_cod_coarse(&hor, &ver).unwrap();
    check_pair(got, &format!("{ds}_cod_coarse"), EXACT);
}

#[test]
fn find_cod_coarse_dot01() {
    cod_coarse("dot01");
}

#[test]
fn find_cod_coarse_dot05() {
    cod_coarse("dot05");
}

#[test]
fn find_cod_coarse_fisheye() {
    cod_coarse("fisheye");
}

#[test]
fn find_cod_coarse_barrel() {
    cod_coarse("barrel");
}

fn cod_fine(ds: &str, dot_dist: f64) {
    let (hor, ver) = dataset(ds);
    let (xc, yc) = proc::find_cod_coarse(&hor, &ver).unwrap();
    let got = proc::find_cod_fine(&hor, &ver, xc, yc, dot_dist).unwrap();
    check_pair(got, &format!("{ds}_cod_fine"), OPTIMISED);
}

#[test]
fn find_cod_fine_dot01() {
    cod_fine("dot01", vec1("dot01_dist")[0]);
}

#[test]
fn find_cod_fine_barrel() {
    cod_fine("barrel", 6.0);
}

fn cod_bailey(ds: &str) {
    let (hor, ver) = dataset(ds);
    for iteration in [0, 2, 5] {
        let got = proc::find_cod_bailey(&hor, &ver, iteration).unwrap();
        check_pair(got, &format!("{ds}_cod_bailey_{iteration}"), EXACT);
    }
}

#[test]
fn find_cod_bailey_dot01() {
    cod_bailey("dot01");
}

#[test]
fn find_cod_bailey_dot05() {
    cod_bailey("dot05");
}

#[test]
fn find_cod_bailey_fisheye() {
    cod_bailey("fisheye");
}

#[test]
fn find_cod_bailey_barrel() {
    cod_bailey("barrel");
}

type CalcCoef = fn(
    &[Array2<f64>],
    &[Array2<f64>],
    f64,
    f64,
    usize,
    bool,
    f64,
) -> orthoscopic::Result<Array1<f64>>;

fn calc_coef(ds: &str, name: &str, func: CalcCoef) {
    let (hor, ver) = dataset(ds);
    let (xc, yc) = proc::find_cod_coarse(&hor, &ver).unwrap();
    for (case, num_fact, optimizing, threshold) in [
        ("5", 5, false, 0.3),
        ("3", 3, false, 0.3),
        ("5_opt", 5, true, 0.3),
        ("4_opt_strict", 4, true, 1.0e-4),
    ] {
        let got = func(&hor, &ver, xc, yc, num_fact, optimizing, threshold).unwrap();
        let case = format!("{ds}_coef_{name}_{case}");
        if optimizing {
            let start = format!("{case}_x64");
            let exact = format!("{start}_exact");
            check(&got, &vec1(&exact), OPTIMISED, &exact);
            check(&got, &vec1(&start), LAPACK, &start);
            check(&got, &vec1(&case), F32_START_COEF, &case);
        } else {
            let exact = format!("{case}_exact");
            check(&got, &vec1(&exact), EXACT, &exact);
            check(&got, &vec1(&case), LAPACK, &case);
        }
    }
}

#[test]
fn calc_coef_backward_dot01() {
    calc_coef("dot01", "backward", proc::calc_coef_backward);
}

#[test]
fn calc_coef_backward_dot05() {
    calc_coef("dot05", "backward", proc::calc_coef_backward);
}

#[test]
fn calc_coef_backward_fisheye() {
    calc_coef("fisheye", "backward", proc::calc_coef_backward);
}

#[test]
fn calc_coef_backward_barrel() {
    calc_coef("barrel", "backward", proc::calc_coef_backward);
}

#[test]
fn calc_coef_forward_dot01() {
    calc_coef("dot01", "forward", proc::calc_coef_forward);
}

#[test]
fn calc_coef_forward_dot05() {
    calc_coef("dot05", "forward", proc::calc_coef_forward);
}

#[test]
fn calc_coef_forward_fisheye() {
    calc_coef("fisheye", "forward", proc::calc_coef_forward);
}

#[test]
fn calc_coef_forward_barrel() {
    calc_coef("barrel", "forward", proc::calc_coef_forward);
}

fn coef_backward_from_forward(ds: &str) {
    let (hor, ver) = dataset(ds);
    let (xc, yc) = proc::find_cod_coarse(&hor, &ver).unwrap();
    let (ffact, bfact) =
        proc::calc_coef_backward_from_forward(&hor, &ver, xc, yc, 5, false, 0.3).unwrap();
    // The forward half is the system of `calc_coef_forward`.
    let exact = format!("{ds}_coef_forward_5_exact");
    check(&ffact, &vec1(&exact), EXACT, &exact);
    for (got, half) in [(&ffact, "f"), (&bfact, "b")] {
        let case = format!("{ds}_coef_bff_5_{half}");
        check(got, &vec1(&case), LAPACK, &case);
    }

    let (ffact, bfact) =
        proc::calc_coef_backward_from_forward(&hor, &ver, xc, yc, 4, true, 0.3).unwrap();
    for (got, half) in [(&ffact, "f"), (&bfact, "b")] {
        let start = format!("{ds}_coef_bff_4_opt_x64_{half}");
        check(got, &vec1(&start), LAPACK, &start);
        let case = format!("{ds}_coef_bff_4_opt_{half}");
        check(got, &vec1(&case), F32_START_COEF, &case);
    }
}

#[test]
fn calc_coef_backward_from_forward_dot01() {
    coef_backward_from_forward("dot01");
}

#[test]
fn calc_coef_backward_from_forward_dot05() {
    coef_backward_from_forward("dot05");
}

#[test]
fn calc_coef_backward_from_forward_fisheye() {
    coef_backward_from_forward("fisheye");
}

#[test]
fn calc_coef_backward_from_forward_barrel() {
    coef_backward_from_forward("barrel");
}

fn transform_coef(ds: &str) {
    let bfact = vec1(&format!("{ds}_coef_backward_5")).to_vec();
    let got = proc::transform_coef_backward_and_forward(&bfact, Mapping::Backward, None).unwrap();
    let case = format!("{ds}_transform_backward");
    check(&got, &vec1(&format!("{case}_exact")), EXACT, &case);
    check(&got, &vec1(&case), LAPACK, &case);

    let ffact = vec1(&format!("{ds}_transform_forward_ref_in")).to_vec();
    let ref_points = mat(&format!("{ds}_transform_ref_points"));
    let got =
        proc::transform_coef_backward_and_forward(&ffact, Mapping::Forward, Some(&ref_points))
            .unwrap();
    let case = format!("{ds}_transform_forward_ref");
    check(&got, &vec1(&format!("{case}_exact")), EXACT, &case);
    check(&got, &vec1(&case), LAPACK, &case);
}

#[test]
fn transform_coef_backward_and_forward_dot01() {
    transform_coef("dot01");
}

#[test]
fn transform_coef_backward_and_forward_dot05() {
    transform_coef("dot05");
}

#[test]
fn transform_coef_backward_and_forward_fisheye() {
    transform_coef("fisheye");
}

#[test]
fn transform_coef_backward_and_forward_barrel() {
    transform_coef("barrel");
}

/// The synthetic grid of `lines_barrel` in the generator: the port must
/// find the model that produced it, not only agree with discorpy. The
/// bounds are what the method itself reaches on this grid, whose centre
/// lies between lines: two pixels, and a tenth of the 3 % distortion.
#[test]
fn barrel_recovers_known_model() {
    let (hor, ver) = dataset("barrel");
    let (xc, yc) = proc::find_center_based_vanishing_points(&hor, &ver).unwrap();
    assert!((xc - 653.4).abs() < 2.0, "xcenter {xc}");
    assert!((yc - 498.7).abs() < 2.0, "ycenter {yc}");
    let fact = proc::calc_coef_backward(&hor, &ver, xc, yc, 3, false, 0.3).unwrap();
    let model = |k: &[f64], r: f64| k[0] + k[1] * r + k[2] * r * r;
    let truth = [1.0, -3.0e-5, -1.2e-8];
    for r in [100.0, 400.0, 800.0] {
        // The fitted pitch fixes the overall scale, so compare the shape.
        let got = model(&fact.to_vec(), r) / fact[0];
        let want = model(&truth, r);
        assert!((got - want).abs() < 3e-3, "r = {r}: {got} vs {want}");
    }
}

// ------------------------------------------------------- grid regeneration

fn parabola_grid(ds: &str, cases: &[&str]) {
    let (hor, ver) = dataset(ds);
    for &case in cases {
        let (perspective, find_center) = match case {
            "plain" => (false, false),
            "center" => (false, true),
            _ => (true, false),
        };
        let got =
            proc::regenerate_grid_points_parabola(&hor, &ver, perspective, find_center).unwrap();
        check_cross_grid(&got, &format!("{ds}_grid_parabola_{case}"), EXACT);
    }
}

#[test]
fn regenerate_grid_points_parabola_dot01() {
    parabola_grid("dot01", &["plain", "center"]);
}

#[test]
fn regenerate_grid_points_parabola_dot05() {
    parabola_grid("dot05", &["pers"]);
}

#[test]
fn regenerate_grid_points_parabola_barrel() {
    parabola_grid("barrel", &["plain", "center", "pers"]);
}

fn linear_grid(ds: &str) {
    let (hor, ver) = dataset(ds);
    let got = proc::regenerate_grid_points_linear(&hor, &ver).unwrap();
    check_cross_grid(&got, &format!("{ds}_grid_linear"), EXACT);
    let coef_hor = mat(&format!("{ds}_line_coef_hor"));
    let coef_ver = mat(&format!("{ds}_line_coef_ver"));
    let got =
        proc::regenerate_grid_points_linear_from_coef(coef_hor.view(), coef_ver.view()).unwrap();
    check_cross_grid(&got, &format!("{ds}_grid_linear_coef"), EXACT);
}

#[test]
fn regenerate_grid_points_linear_dot01() {
    linear_grid("dot01");
}

#[test]
fn regenerate_grid_points_linear_pers() {
    linear_grid("pers");
}

// -------------------------------------------------------------- perspective

fn perspective_cases(all_options: bool) -> Vec<(bool, &'static str, Scale, bool)> {
    if !all_options {
        return vec![(true, "mean", Scale::Mean, true)];
    }
    let mut cases = Vec::new();
    for equal_dist in [true, false] {
        for (name, scale) in SCALES {
            for optimizing in [true, false] {
                cases.push((equal_dist, name, scale, optimizing));
            }
        }
    }
    cases
}

fn undistorted_lines(ds: &str, all_options: bool) {
    let (hor, ver) = dataset(ds);
    for (equal_dist, name, scale, optimizing) in perspective_cases(all_options) {
        let got =
            proc::generate_undistorted_perspective_lines(&hor, &ver, equal_dist, scale, optimizing)
                .unwrap();
        let case = format!(
            "{ds}_undist_{}_{name}_{}",
            flag(equal_dist),
            flag(optimizing)
        );
        if optimizing {
            check_cross_grid(&got, &format!("{case}_x64"), OPTIMISED);
            check_cross_grid(&got, &case, F32_START_POINTS);
        } else {
            check_cross_grid(&got, &case, EXACT);
        }
    }
}

#[test]
fn generate_undistorted_perspective_lines_dot01() {
    undistorted_lines("dot01", false);
}

#[test]
fn generate_undistorted_perspective_lines_pers() {
    undistorted_lines("pers", true);
}

fn source_target(ds: &str, all_options: bool) {
    let (hor, ver) = dataset(ds);
    for (equal_dist, name, scale, optimizing) in perspective_cases(all_options) {
        let (source, target) = proc::generate_source_target_perspective_points(
            &hor, &ver, equal_dist, scale, optimizing,
        )
        .unwrap();
        let case = format!("{ds}_st_{}_{name}_{}", flag(equal_dist), flag(optimizing));
        let want = mat(&format!("{case}_source"));
        assert_eq!(source.dim(), want.dim(), "{case}: source shape");
        check_points(&source, &want, EXACT, &format!("{case}_source"));
        let want = mat(&format!("{case}_target"));
        assert_eq!(target.dim(), want.dim(), "{case}: target shape");
        if optimizing {
            let start = format!("{case}_x64_target");
            check_points(&target, &mat(&start), OPTIMISED, &start);
            check_points(&target, &want, F32_START_POINTS, &format!("{case}_target"));
        } else {
            check_points(&target, &want, EXACT, &format!("{case}_target"));
        }
    }
}

#[test]
fn generate_source_target_perspective_points_dot01() {
    source_target("dot01", false);
}

#[test]
fn generate_source_target_perspective_points_pers() {
    source_target("pers", true);
}

fn four_points(quad: &str) {
    let points = mat(&format!("quad_{quad}"));
    for (name, scale) in SCALES {
        for equal_dist in [false, true] {
            let (source, target) = proc::generate_4_source_target_perspective_points(
                &points,
                InputOrder::Yx,
                equal_dist,
                scale,
            )
            .unwrap();
            let case = format!("quad_{quad}_{name}_{}", flag(equal_dist));
            check_points(&source, &mat(&format!("{case}_source")), EXACT, &case);
            check_points(&target, &mat(&format!("{case}_target")), EXACT, &case);
        }
    }
    let flipped = points.slice(s![.., ..;-1]).to_owned();
    let (source, target) = proc::generate_4_source_target_perspective_points(
        &flipped,
        InputOrder::Xy,
        false,
        Scale::Mean,
    )
    .unwrap();
    let case = format!("quad_{quad}_xy");
    check_points(&source, &mat(&format!("{case}_source")), EXACT, &case);
    check_points(&target, &mat(&format!("{case}_target")), EXACT, &case);

    let (source, target) = proc::generate_4_source_target_perspective_points(
        &points,
        InputOrder::Yx,
        false,
        Scale::Mean,
    )
    .unwrap();
    for (name, mapping) in [
        ("backward", Mapping::Backward),
        ("forward", Mapping::Forward),
    ] {
        let got = proc::calc_perspective_coefficients(&source, &target, mapping).unwrap();
        let case = format!("quad_{quad}_pers_coef_{name}");
        check(&got, &vec1(&case), EXACT, &case);
    }
}

#[test]
fn generate_4_source_target_perspective_points_a() {
    four_points("a");
}

#[test]
fn generate_4_source_target_perspective_points_b() {
    four_points("b");
}

#[test]
fn generate_4_source_target_perspective_points_c() {
    four_points("c");
}

#[test]
fn generate_4_source_target_perspective_points_rejects_other_counts() {
    let points = Array2::<f64>::zeros((3, 2));
    assert!(proc::generate_4_source_target_perspective_points(
        &points,
        InputOrder::Yx,
        false,
        Scale::Mean
    )
    .is_err());
}

fn perspective_coefficients(ds: &str) {
    let (hor, ver) = dataset(ds);
    let (source, target) =
        proc::generate_source_target_perspective_points(&hor, &ver, true, Scale::Mean, true)
            .unwrap();
    for (name, mapping) in [
        ("backward", Mapping::Backward),
        ("forward", Mapping::Forward),
    ] {
        let got = proc::calc_perspective_coefficients(&source, &target, mapping).unwrap();
        // Not held against discorpy's own coefficients: the float32
        // pitch moves the ones near zero by their own size.
        let case = format!("{ds}_pers_coef_{name}_x64");
        check(&got, &vec1(&case), OPTIMISED, &case);
    }
}

#[test]
fn calc_perspective_coefficients_dot01() {
    perspective_coefficients("dot01");
}

#[test]
fn calc_perspective_coefficients_pers() {
    perspective_coefficients("pers");
}

#[test]
fn update_center_dot01() {
    let (hor, _) = dataset("dot01");
    check_lines(
        &proc::update_center(&hor, 31.25, -7.5),
        "dot01_update_center",
        EXACT,
    );
}

#[test]
fn update_center_pers() {
    let (hor, _) = dataset("pers");
    check_lines(
        &proc::update_center(&hor, 31.25, -7.5),
        "pers_update_center",
        EXACT,
    );
}

// --------------------------------------------------------- vanishing points

fn vanishing(ds: &str) {
    let (hor, ver) = dataset(ds);
    let got = proc::find_center_based_vanishing_points(&hor, &ver).unwrap();
    check_pair(got, &format!("{ds}_vanishing"), EXACT);
}

#[test]
fn find_center_based_vanishing_points_dot01() {
    vanishing("dot01");
}

#[test]
fn find_center_based_vanishing_points_dot05() {
    vanishing("dot05");
}

#[test]
fn find_center_based_vanishing_points_fisheye() {
    vanishing("fisheye");
}

#[test]
fn find_center_based_vanishing_points_barrel() {
    vanishing("barrel");
}

fn vanishing_iteration(ds: &str) {
    let (hor, ver) = dataset(ds);
    for iteration in [0, 1, 2] {
        let got =
            proc::find_center_based_vanishing_points_iteration(&hor, &ver, iteration, Method::Mean)
                .unwrap();
        check_pair(
            got,
            &format!("{ds}_vanishing_iter_{iteration}_mean"),
            OPTIMISED,
        );
    }
    for (name, method) in &METHODS[1..] {
        let got =
            proc::find_center_based_vanishing_points_iteration(&hor, &ver, 2, *method).unwrap();
        check_pair(got, &format!("{ds}_vanishing_iter_2_{name}"), OPTIMISED);
    }
}

#[test]
fn find_center_based_vanishing_points_iteration_dot01() {
    vanishing_iteration("dot01");
}

#[test]
fn find_center_based_vanishing_points_iteration_dot05() {
    vanishing_iteration("dot05");
}

#[test]
fn find_center_based_vanishing_points_iteration_fisheye() {
    vanishing_iteration("fisheye");
}

#[test]
fn find_center_based_vanishing_points_iteration_barrel() {
    vanishing_iteration("barrel");
}

fn perspective_effect(ds: &str, all_options: bool) {
    let (hor, ver) = dataset(ds);
    let center = vec1(&format!("{ds}_vanishing_iter_2_mean"));
    let mut cases = vec![(METHODS[0], SCALES[0])];
    if all_options {
        cases.extend(METHODS[1..].iter().map(|&m| (m, SCALES[0])));
        cases.extend(SCALES[1..].iter().map(|&s| (METHODS[0], s)));
    }
    for ((method_name, method), (scale_name, scale)) in cases {
        let got = proc::correct_perspective_effect(&hor, &ver, center[0], center[1], method, scale)
            .unwrap();
        let case = format!("{ds}_pers_effect_{method_name}_{scale_name}");
        check_grid(&got, &case, EXACT);
    }
}

#[test]
fn correct_perspective_effect_dot01() {
    perspective_effect("dot01", false);
}

#[test]
fn correct_perspective_effect_dot05() {
    perspective_effect("dot05", false);
}

#[test]
fn correct_perspective_effect_fisheye() {
    perspective_effect("fisheye", true);
}

#[test]
fn correct_perspective_effect_barrel() {
    perspective_effect("barrel", false);
}

#[test]
fn correct_perspective_effect_needs_two_lines() {
    let (hor, ver) = dataset("pers");
    let err =
        proc::correct_perspective_effect(&hor[..1], &ver, 0.0, 0.0, Method::Mean, Scale::Mean);
    assert!(err.is_err());
}
