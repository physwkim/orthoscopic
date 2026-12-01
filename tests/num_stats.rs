//! `num::{roots_quadratic, percentile, median}` against numpy; fixtures
//! from `tools/gen_fixtures_num.py`.

use ndarray::{s, Array1, Array2};
use ndarray_npy::read_npy;
use orthoscopic::num::{median, percentile, roots_quadratic, Roots};

fn fixture(name: &str) -> String {
    format!(
        "{}/tests/fixtures/num/{name}.npy",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn vec1(name: &str) -> Array1<f64> {
    read_npy(fixture(name)).unwrap()
}

fn mat(name: &str) -> Array2<f64> {
    read_npy(fixture(name)).unwrap()
}

const TOL: f64 = 1e-10;

#[test]
fn roots_match_numpy() {
    let coefs = mat("roots_coefs");
    let out = mat("roots_out");
    for (c, want) in coefs.rows().into_iter().zip(out.rows()) {
        let what = format!("roots({}, {}, {})", c[0], c[1], c[2]);
        let got = roots_quadratic(c[0], c[1], c[2]).unwrap();
        let count = want[0] as usize;
        if want[1] != 0.0 {
            let Roots::Complex(pair) = got else {
                panic!("{what}: numpy is complex, got {got:?}");
            };
            for (k, (re, im)) in pair.into_iter().enumerate() {
                let (wre, wim) = (want[2 + 2 * k], want[3 + 2 * k]);
                let err = (re - wre).hypot(im - wim);
                assert!(
                    err <= TOL * wre.hypot(wim),
                    "{what}: root {k} got {re:e}{im:+e}j, want {wre:e}{wim:+e}j"
                );
            }
        } else {
            let Roots::Real(r) = got else {
                panic!("{what}: numpy is real, got {got:?}");
            };
            assert_eq!(r.len(), count, "{what}");
            for (k, g) in r.into_iter().enumerate() {
                let w = want[2 + 2 * k];
                assert!(
                    (g - w).abs() <= TOL * w.abs(),
                    "{what}: root {k} got {g:e}, want {w:e}"
                );
            }
        }
    }
}

#[test]
fn roots_reject_non_finite() {
    assert!(roots_quadratic(1.0, f64::NAN, 1.0).is_err());
    assert!(roots_quadratic(1.0, f64::INFINITY, 1.0).is_err());
}

#[test]
fn percentile_matches_numpy() {
    let data = mat("stats_data");
    let lens = vec1("stats_len");
    let qs = vec1("stats_q");
    let want = mat("stats_percentile");
    for (i, row) in data.rows().into_iter().enumerate() {
        let a = row.slice(s![..lens[i] as usize]);
        for (j, &q) in qs.iter().enumerate() {
            let (g, w) = (percentile(a, q).unwrap(), want[[i, j]]);
            assert!(
                (g - w).abs() <= TOL * w.abs(),
                "percentile(len {}, q {q}): got {g:e}, want {w:e}",
                a.len()
            );
        }
    }
}

#[test]
fn percentile_edge_cases() {
    let a = Array1::from(vec![3.0, 1.0, 2.0]);
    assert!(percentile(a.view(), -1.0).is_err());
    assert!(percentile(a.view(), 100.5).is_err());
    assert!(percentile(a.slice(s![..0]), 50.0).is_err());
    let a = Array1::from(vec![3.0, f64::NAN, 2.0]);
    assert!(percentile(a.view(), 50.0).unwrap().is_nan());
}

#[test]
fn median_matches_numpy() {
    let data = mat("stats_data");
    let lens = vec1("stats_len");
    let want = vec1("stats_median");
    for (i, row) in data.rows().into_iter().enumerate() {
        let a = row.slice(s![..lens[i] as usize]);
        let (g, w) = (median(a), want[i]);
        assert!(
            (g - w).abs() <= TOL * w.abs(),
            "median(len {}): got {g:e}, want {w:e}",
            a.len()
        );
    }
}

#[test]
fn median_edge_cases() {
    let a = Array1::from(vec![3.0, f64::NAN, 2.0]);
    assert!(median(a.view()).is_nan());
    assert!(median(a.slice(s![..0])).is_nan());
}
