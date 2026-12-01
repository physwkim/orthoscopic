//! `num::minimize` against `scipy.optimize.minimize` on discorpy's own
//! objectives; fixtures from `tools/gen_fixtures_num.py`.

use ndarray::{Array1, Array2, ArrayView1};
use ndarray_npy::read_npy;
use orthoscopic::num::{minimize, MinimizeStatus};

fn fixture(name: &str) -> String {
    format!(
        "{}/tests/fixtures/num/{name}.npy",
        env!("CARGO_MANIFEST_DIR")
    )
}

fn mat(name: &str) -> Array2<f64> {
    read_npy(fixture(name)).unwrap()
}

const TOL: f64 = 1e-6;

/// Compares against a fixture row `[x.., fun, nit, status]`.
fn check<F: FnMut(&[f64]) -> f64>(mut f: F, x0: &[f64], want: ArrayView1<f64>, what: &str) {
    check_x(&mut f, x0, want, TOL, what);
    let n = x0.len();
    let got = minimize(f, x0).unwrap();
    assert_eq!(got.nit as f64, want[n + 1], "{what}: nit");
    let status = match got.status {
        MinimizeStatus::Success => 0.0,
        MinimizeStatus::MaxIter => 1.0,
        MinimizeStatus::PrecisionLoss => 2.0,
        MinimizeStatus::Nan => 3.0,
    };
    assert_eq!(status, want[n + 2], "{what}: status");
}

fn check_x<F: FnMut(&[f64]) -> f64>(f: F, x0: &[f64], want: ArrayView1<f64>, tol: f64, what: &str) {
    let got = minimize(f, x0).unwrap();
    for i in 0..x0.len() {
        let err = (got.x[i] - want[i]).abs();
        assert!(
            err <= tol * want[i].abs(),
            "{what}: x[{i}] got {:e}, want {:e}, rel err {:e}",
            got.x[i],
            want[i],
            err / want[i].abs()
        );
    }
}

// The objectives below repeat discorpy's arithmetic operation by operation:
// the finite-difference gradient amplifies a last-bit difference in `f` by
// 1 / sqrt(eps).

/// `np.sum` of a contiguous float64 array (pairwise, 8 accumulators).
fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(0.0, |acc, v| acc + v);
    }
    if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i + 8 <= n {
            for (rj, v) in r.iter_mut().zip(&a[i..i + 8]) {
                *rj += v;
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for v in &a[i..] {
            res += v;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    np_sum(&a[..n2]) + np_sum(&a[n2..])
}

fn np_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x
    }
}

#[test]
fn minimize_func_dist() {
    let args = mat("minimize_dist_args");
    let out = mat("minimize_dist_out");
    for (k, (p, want)) in args.rows().into_iter().zip(out.rows()).enumerate() {
        let (a, b, c) = (p[0], p[1], p[2]);
        let f = |x: &[f64]| {
            let x = x[0];
            let y = a * (x * x) + b * x + c;
            x * x + y * y
        };
        check(f, &[0.0], want, &format!("_func_dist case {k}"));
    }
}

fn check_func_opt(name: &str, signed: bool) {
    let args = mat(&format!("minimize_{name}_args"));
    let out = mat(&format!("minimize_{name}_out"));
    for (k, (p, want)) in args.rows().into_iter().zip(out.rows()).enumerate() {
        let (x0, pos, num) = (p[0], p[1], p[2] as usize);
        let inter = p.slice(ndarray::s![3..3 + num]);
        let c0 = inter[pos as usize];
        let f = |d0: &[f64]| {
            let terms: Vec<f64> = inter
                .iter()
                .enumerate()
                .map(|(i, &c)| {
                    let step = i as f64 - pos;
                    let scale = if signed {
                        np_sign(c) * step.abs()
                    } else {
                        step
                    };
                    let r = scale * d0[0] + c0 - c;
                    r * r
                })
                .collect();
            np_sum(&terms)
        };
        check(f, &[x0], want, &format!("_func_{name} case {k}"));
    }
}

#[test]
fn minimize_func_opt() {
    check_func_opt("opt", true);
}

#[test]
fn minimize_func_opt_pers() {
    check_func_opt("opt_pers", false);
}

fn func_diff(ru: f64, rd: f64, fact: ArrayView1<f64>) -> f64 {
    let ru2 = ru * ru;
    let powers = [1.0, ru, ru2, ru2 * ru, ru2 * ru2];
    let total = fact.iter().zip(powers).fold(0.0, |acc, (f, p)| acc + f * p);
    let r = rd - ru * total;
    r * r
}

#[test]
fn minimize_func_diff_products() {
    let args = mat("minimize_diff_args");
    let out = mat("minimize_diff_products_out");
    for (k, (p, want)) in args.rows().into_iter().zip(out.rows()).enumerate() {
        let (rd, fact) = (p[0], p.slice(ndarray::s![1..]));
        let f = |ru: &[f64]| func_diff(ru[0], rd, fact);
        check(f, &[rd], want, &format!("_func_diff_products case {k}"));
    }
}

// The real `_func_diff` takes `ru ** i` through numpy's vectorised pow,
// which scalar arithmetic does not repeat to the last bit; scipy itself
// moves by the same amount between the two formulations. Cases 4 and 24
// land 2.4e-6 and 2.2e-6 away, the other 78 within 1e-6.
#[test]
fn minimize_func_diff() {
    let args = mat("minimize_diff_args");
    let out = mat("minimize_diff_out");
    for (k, (p, want)) in args.rows().into_iter().zip(out.rows()).enumerate() {
        let (rd, fact) = (p[0], p.slice(ndarray::s![1..]));
        let tol = if k == 4 || k == 24 { 3e-6 } else { TOL };
        let f = |ru: &[f64]| func_diff(ru[0], rd, fact);
        check_x(f, &[rd], want, tol, &format!("_func_diff case {k}"));
    }
}

#[test]
fn minimize_rosenbrock() {
    let out: Array1<f64> = read_npy(fixture("minimize_rosenbrock_out")).unwrap();
    let f = |x: &[f64]| {
        let (u, v) = (x[1] - x[0] * x[0], 1.0 - x[0]);
        100.0 * (u * u) + v * v
    };
    check(f, &[-1.2, 1.0], out.view(), "rosenbrock");
}

#[test]
fn minimize_quadratic3() {
    let out: Array1<f64> = read_npy(fixture("minimize_quadratic3_out")).unwrap();
    let f = |x: &[f64]| {
        let (p, q, r) = (x[0] - 1.0, x[1] + 2.0, x[2] - 3.0);
        p * p + 10.0 * (q * q) + 0.1 * (r * r) + x[0] * x[1]
    };
    check(f, &[0.0, 0.0, 0.0], out.view(), "quadratic3");
}

#[test]
fn minimize_rejects_empty_x0() {
    assert!(minimize(|_: &[f64]| 0.0, &[]).is_err());
}
