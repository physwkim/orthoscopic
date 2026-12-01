//! `num::{polyfit, polyval, lstsq}` against numpy; fixtures from
//! `tools/gen_fixtures_num.py`.

use ndarray::{Array1, Array2};
use ndarray_npy::read_npy;
use orthoscopic::num::{lstsq, polyfit, polyval};

fn fixture(name: &str) -> String {
    format!(
        "{}/tests/fixtures/num/{name}.npy",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn vec1(name: &str) -> Array1<f64> {
    read_npy(fixture(name)).unwrap()
}

fn assert_rel(got: f64, want: f64, tol: f64, what: &str) {
    let err = (got - want).abs();
    assert!(
        err <= tol * want.abs(),
        "{what}: got {got:e}, want {want:e}, rel err {:e}",
        err / want.abs()
    );
}

fn check_polyfit(name: &str) {
    let x = vec1(&format!("polyfit_{name}_x"));
    let y = vec1(&format!("polyfit_{name}_y"));
    let want = vec1(&format!("polyfit_{name}_coef"));
    let got = polyfit(x.view(), y.view(), want.len() - 1).unwrap();
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_rel(*g, *w, 1e-10, &format!("polyfit {name} coef[{i}]"));
    }
    let xe = vec1(&format!("polyfit_{name}_xeval"));
    let ye = vec1(&format!("polyfit_{name}_yeval"));
    for (xv, yv) in xe.iter().zip(&ye) {
        assert_rel(polyval(want.view(), *xv), *yv, 1e-14, "polyval");
    }
}

fn check_lstsq(name: &str, tol: f64) {
    check_lstsq_against(name, "x", tol);
}

fn check_lstsq_against(name: &str, reference: &str, tol: f64) {
    let a: Array2<f64> = read_npy(fixture(&format!("lstsq_{name}_a"))).unwrap();
    let b = vec1(&format!("lstsq_{name}_b"));
    let rcond = vec1(&format!("lstsq_{name}_rcond"))[0];
    let want = vec1(&format!("lstsq_{name}_{reference}"));
    let got = lstsq(a.view(), b.view(), rcond).unwrap();
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_rel(*g, *w, tol, &format!("lstsq {name} x[{i}]"));
    }
}

#[test]
fn polyfit_line() {
    check_polyfit("line");
}

#[test]
fn polyfit_parabola() {
    check_polyfit("parabola");
}

#[test]
fn polyfit_subpixel() {
    check_polyfit("subpixel");
}

#[test]
fn polyfit_order5() {
    check_polyfit("order5");
}

#[test]
fn polyfit_index_quadratic() {
    check_polyfit("index_quadratic");
}

#[test]
fn polyfit_exact_fit() {
    check_polyfit("exact_fit");
}

#[test]
fn polyfit_rank_deficient() {
    check_polyfit("rank_deficient");
}

#[test]
fn polyfit_rejects_bad_input() {
    let x = Array1::<f64>::zeros(0);
    assert!(polyfit(x.view(), x.view(), 1).is_err());
    let x = Array1::from(vec![1.0, 2.0, 3.0]);
    let y = Array1::from(vec![1.0, 2.0]);
    assert!(polyfit(x.view(), y.view(), 1).is_err());
    let y = Array1::from(vec![1.0, f64::NAN, 2.0]);
    assert!(polyfit(x.view(), y.view(), 1).is_err());
}

#[test]
fn lstsq_radial_exact() {
    check_lstsq_against("radial", "x_exact", 1e-10);
}

// cond(A) ~ 6e12: numpy's LAPACK result is itself up to 3.7e-7 away from
// the exact solution, so 1e-10 against numpy is not reachable here.
#[test]
fn lstsq_radial_numpy() {
    check_lstsq("radial", 1e-6);
}

#[test]
fn lstsq_homography() {
    check_lstsq("homography", 1e-10);
}

#[test]
fn lstsq_homography_square() {
    check_lstsq("homography_square", 1e-10);
}

#[test]
fn lstsq_rank_deficient() {
    check_lstsq("rank_deficient", 1e-10);
}

#[test]
fn lstsq_wide() {
    check_lstsq("wide", 1e-10);
}

#[test]
fn lstsq_rejects_shape_mismatch() {
    let a = Array2::<f64>::zeros((3, 2));
    let b = Array1::<f64>::zeros(4);
    assert!(lstsq(a.view(), b.view(), 1e-64).is_err());
}
