//! `polyfit` must converge on ordinary full-rank input: the one-sided Jacobi
//! rotation test has to sit above the rounding noise of the column dot product.

use ndarray::Array1;
use orthoscopic::num::polyfit;

#[test]
fn polyfit_converges_on_noisy_lines() {
    // Deterministic LCG so the cases are reproducible.
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    for case in 0..2000 {
        let n = 5 + case % 60;
        let deg = 1 + case % 3;
        let x = Array1::from_shape_fn(n, |i| 30.0 * i as f64 + 10.0 * next());
        let y = x.mapv(|v| 0.01 * v + 500.0 * next());
        assert!(
            polyfit(x.view(), y.view(), deg).is_ok(),
            "case {case}: n={n} deg={deg}"
        );
    }
}
