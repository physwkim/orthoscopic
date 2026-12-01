//! `num::fsolve` against `scipy.optimize.fsolve` on the equations of
//! discorpy's `_find_cross_point_between_parabolas`; fixtures from
//! `tools/gen_fixtures_num.py`.

use ndarray::Array2;
use ndarray_npy::read_npy;
use orthoscopic::num::{fsolve, FsolveStatus};

fn mat(name: &str) -> Array2<f64> {
    let path = format!(
        "{}/tests/fixtures/num/{name}.npy",
        env!("CARGO_MANIFEST_DIR")
    );
    read_npy(path).unwrap()
}

const TOL: f64 = 1e-6;

#[test]
fn fsolve_parabola_cross_points() {
    let args = mat("fsolve_args");
    let out = mat("fsolve_out");
    let mut seen = Vec::new();
    for (k, (p, want)) in args.rows().into_iter().zip(out.rows()).enumerate() {
        let (a1, b1, c1, a2, b2, c2) = (p[0], p[1], p[2], p[3], p[4], p[5]);
        let equations = |v: &[f64], out: &mut [f64]| {
            let (x, y) = (v[0], v[1]);
            out[0] = a1 * (x * x) + b1 * x + c1 - y;
            out[1] = a2 * (y * y) + b2 * y + c2 - x;
        };
        let got = fsolve(equations, &[0.0, 0.0]).unwrap();
        for i in 0..2 {
            let err = (got.x[i] - want[i]).abs();
            assert!(
                err <= TOL * want[i].abs(),
                "case {k}: x[{i}] got {:e}, want {:e}, rel err {:e}",
                got.x[i],
                want[i],
                err / want[i].abs()
            );
        }
        let status = match got.status {
            FsolveStatus::Converged => 1.0,
            FsolveStatus::MaxFev => 2.0,
            FsolveStatus::XtolTooSmall => 3.0,
            FsolveStatus::SlowJacobian => 4.0,
            FsolveStatus::SlowIterations => 5.0,
        };
        assert_eq!(status, want[2], "case {k}: status");
        assert_eq!(got.nfev as f64, want[3], "case {k}: nfev");
        seen.push(got.status);
    }
    // The fixture must exercise the paths where scipy only warns.
    assert!(seen.contains(&FsolveStatus::SlowJacobian));
    assert!(seen.contains(&FsolveStatus::SlowIterations));
}

#[test]
fn fsolve_linear_3x3() {
    // 2x + y = 3, y + z = 5, x - z = -3  =>  (1, 1, 4).
    let f = |v: &[f64], out: &mut [f64]| {
        out[0] = 2.0 * v[0] + v[1] - 3.0;
        out[1] = v[1] + v[2] - 5.0;
        out[2] = v[0] - v[2] + 3.0;
    };
    let got = fsolve(f, &[0.0, 0.0, 0.0]).unwrap();
    assert_eq!(got.status, FsolveStatus::Converged);
    for (g, w) in got.x.iter().zip([1.0, 1.0, 4.0]) {
        assert!((g - w).abs() <= 1e-10, "got {g:e}, want {w:e}");
    }
}

#[test]
fn fsolve_rejects_empty_x0() {
    assert!(fsolve(|_: &[f64], _: &mut [f64]| {}, &[]).is_err());
}
