//! `np.polyfit`, `np.polyval` / `np.poly1d.__call__`.

use ndarray::{Array1, Array2, ArrayView1};

use super::linalg::lstsq;
use crate::{Error, Result};

/// `np.polyfit(x, y, deg)`: coefficients, highest power first.
///
/// numpy fits in the dtype of `x`; discorpy sometimes passes `float32`
/// columns, for which numpy's `rcond` is `len(x) * f32::EPSILON`. This is
/// the `float64` path only.
pub fn polyfit(x: ArrayView1<f64>, y: ArrayView1<f64>, deg: usize) -> Result<Array1<f64>> {
    if x.is_empty() {
        return Err(Error::InvalidParam(
            "polyfit: expected non-empty vector for x".into(),
        ));
    }
    if x.len() != y.len() {
        return Err(Error::InvalidParam(
            "polyfit: expected x and y to have same length".into(),
        ));
    }
    let order = deg + 1;
    let rcond = x.len() as f64 * f64::EPSILON;
    let mut lhs = Array2::<f64>::ones((x.len(), order));
    for (i, &xi) in x.iter().enumerate() {
        for k in (0..deg).rev() {
            lhs[[i, k]] = lhs[[i, k + 1]] * xi;
        }
    }
    let scale: Vec<f64> = lhs
        .columns()
        .into_iter()
        .map(|c| c.iter().map(|v| v * v).sum::<f64>().sqrt())
        .collect();
    for mut row in lhs.rows_mut() {
        for (v, s) in row.iter_mut().zip(&scale) {
            *v /= s;
        }
    }
    let mut c = lstsq(lhs.view(), y, rcond)?;
    for (v, s) in c.iter_mut().zip(&scale) {
        *v /= s;
    }
    Ok(c)
}

/// `np.polyval(p, x)`, also what calling an `np.poly1d` does.
pub fn polyval(p: ArrayView1<f64>, x: f64) -> f64 {
    p.iter().fold(0.0, |y, &pv| y * x + pv)
}
