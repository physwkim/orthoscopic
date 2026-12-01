//! `num::curve_fit` / `num::leastsq` against scipy on the Gaussian of
//! discorpy's `_get_gauss_peak_fit`; fixtures from
//! `tools/gen_fixtures_num.py`.

use ndarray::{array, Array1, Array2};
use ndarray_npy::read_npy;
use orthoscopic::num::{curve_fit, leastsq, LeastsqStatus};

fn mat(name: &str) -> Array2<f64> {
    let path = format!(
        "{}/tests/fixtures/num/{name}.npy",
        env!("CARGO_MANIFEST_DIR")
    );
    read_npy(path).unwrap()
}

const TOL: f64 = 1e-6;

/// `__gauss_function` of `prep/linepattern.py`.
fn gauss(x: f64, p: &[f64]) -> f64 {
    let t = (x - p[2]) / (2.0 * (p[1] * p[1]));
    p[0] * (-(t * t)).exp() + p[3]
}

/// Fixture rows as `(list_x, list_data)`.
fn cases() -> Vec<(Array1<f64>, Array1<f64>)> {
    mat("curve_fit_data")
        .rows()
        .into_iter()
        .map(|row| {
            let npoint = row[0] as usize;
            let x = Array1::from_iter((0..npoint).map(|i| i as f64 - (npoint / 2) as f64));
            (x, row.slice(ndarray::s![1..npoint + 1]).to_owned())
        })
        .collect()
}

const P0: [f64; 4] = [1.0, 1.0, 0.0, 0.0];

/// Cases whose parameters are more than `TOL` (relative) from the fixture,
/// with the largest relative error. Success or failure itself must agree
/// on every case: scipy's RuntimeError is what sends the call site to its
/// fallback.
fn deviations(out_name: &str) -> Vec<(usize, f64)> {
    let out = mat(out_name);
    let mut over = Vec::new();
    let (mut fitted, mut failed) = (0, 0);
    for (k, ((x, y), want)) in cases().iter().zip(out.rows()).enumerate() {
        let got = curve_fit(gauss, x.view(), y.view(), &P0);
        if want[4] == 0.0 {
            assert!(got.is_err(), "case {k}: scipy failed, got {got:?}");
            failed += 1;
            continue;
        }
        let got = got.unwrap_or_else(|e| panic!("case {k}: {e}"));
        let err = (0..4)
            .map(|i| (got[i] - want[i]).abs() / want[i].abs())
            .fold(0.0, f64::max);
        if err > TOL {
            over.push((k, err));
        }
        fitted += 1;
    }
    assert!(fitted > 0 && failed > 0);
    over
}

#[test]
fn curve_fit_gauss_peak_products() {
    assert_eq!(deviations("curve_fit_products_out"), []);
}

// The real `__gauss_function` goes through numpy's vectorised exp and a
// scalar `b ** 2`, neither repeatable to the last bit. Cases 0..70 are
// peaks and still agree within 1e-6. Cases 70..100 are noise and ramps,
// where the fit is ill-conditioned: 16 of them land 1.2e-6 to 0.30 away
// (71, 73, 75-82, 84, 88, 89, 93, 95, 98), exactly as far as scipy itself
// moves on them between the two formulations.
#[test]
fn curve_fit_gauss_peak() {
    let over = deviations("curve_fit_out");
    assert!(over.iter().all(|&(k, _)| k >= 70), "{over:?}");
}

#[test]
fn leastsq_gauss_peak_status() {
    let out = mat("curve_fit_products_out");
    for (k, ((x, y), want)) in cases().iter().zip(out.rows()).enumerate() {
        let residuals = |p: &[f64], r: &mut [f64]| {
            for ((ri, &xi), &yi) in r.iter_mut().zip(x).zip(y) {
                *ri = gauss(xi, p) - yi;
            }
        };
        let got = leastsq(residuals, y.len(), &P0).unwrap();
        let status = match got.status {
            LeastsqStatus::Ftol => 1.0,
            LeastsqStatus::Xtol => 2.0,
            LeastsqStatus::FtolXtol => 3.0,
            LeastsqStatus::Orthogonal => 4.0,
            LeastsqStatus::MaxFev => 5.0,
            LeastsqStatus::FtolTooSmall => 6.0,
            LeastsqStatus::XtolTooSmall => 7.0,
            LeastsqStatus::GtolTooSmall => 8.0,
        };
        assert_eq!(status, want[5], "case {k}: status");
        assert_eq!(got.nfev as f64, want[6], "case {k}: nfev");
    }
}

#[test]
fn leastsq_linear_exact() {
    // y = 2x + 1 sampled exactly: a linear problem LM solves in one step.
    let xs = [0.0, 1.0, 2.0, 3.0, 4.0];
    let residuals = |p: &[f64], r: &mut [f64]| {
        for (ri, x) in r.iter_mut().zip(xs) {
            *ri = p[0] * x + p[1] - (2.0 * x + 1.0);
        }
    };
    let got = leastsq(residuals, xs.len(), &[0.0, 0.0]).unwrap();
    assert!(got.status.is_success());
    assert!((got.x[0] - 2.0).abs() <= 1e-10 && (got.x[1] - 1.0).abs() <= 1e-10);
}

#[test]
fn curve_fit_rejects_bad_input() {
    let x = array![0.0, 1.0, 2.0, 3.0, 4.0];
    let y = array![0.0, 1.0, 4.0, 1.0, 0.0];
    let nan = array![0.0, 1.0, f64::NAN, 1.0, 0.0];
    let inf = array![0.0, f64::INFINITY, 2.0, 3.0, 4.0];
    let empty = Array1::<f64>::zeros(0);
    // Non-finite data: scipy's ValueError.
    assert!(curve_fit(gauss, x.view(), nan.view(), &P0).is_err());
    assert!(curve_fit(gauss, inf.view(), y.view(), &P0).is_err());
    // Empty data: ValueError.
    assert!(curve_fit(gauss, empty.view(), empty.view(), &P0).is_err());
    // More parameters than points: TypeError.
    let s = ndarray::s![..3];
    assert!(curve_fit(gauss, x.slice(s), y.slice(s), &P0).is_err());
    assert!(curve_fit(gauss, x.view(), y.slice(s), &P0).is_err());
    assert!(leastsq(|_: &[f64], _: &mut [f64]| {}, 3, &[]).is_err());
}
