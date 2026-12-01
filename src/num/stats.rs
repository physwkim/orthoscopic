//! `np.percentile`, `np.median`.

use ndarray::ArrayView1;

use crate::{Error, Result};

fn sorted(a: ArrayView1<f64>) -> Vec<f64> {
    let mut v = a.to_vec();
    v.sort_by(f64::total_cmp);
    v
}

/// `np.percentile(a, q)` with the default `method="linear"`; NaN if `a`
/// contains a NaN.
pub fn percentile(a: ArrayView1<f64>, q: f64) -> Result<f64> {
    if !(0.0..=100.0).contains(&q) {
        return Err(Error::InvalidParam(
            "percentile: q must be in the range [0, 100]".into(),
        ));
    }
    if a.is_empty() {
        return Err(Error::InvalidParam("percentile: empty input".into()));
    }
    if a.iter().any(|v| v.is_nan()) {
        return Ok(f64::NAN);
    }
    let v = sorted(a);
    let n = v.len();
    let index = (n - 1) as f64 * (q / 100.0);
    if index >= (n - 1) as f64 {
        return Ok(v[n - 1]);
    }
    let prev = index.floor();
    let t = index - prev;
    let (lo, hi) = (v[prev as usize], v[prev as usize + 1]);
    // numpy's `_lerp`: interpolate from whichever end is nearer.
    let diff = hi - lo;
    Ok(if t >= 0.5 {
        hi - diff * (1.0 - t)
    } else {
        lo + diff * t
    })
}

/// `np.median(a)`; NaN if `a` is empty or contains a NaN.
pub fn median(a: ArrayView1<f64>) -> f64 {
    if a.is_empty() || a.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let v = sorted(a);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}
