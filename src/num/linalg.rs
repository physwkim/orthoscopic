//! `np.linalg.lstsq`.

use ndarray::{Array1, ArrayView1, ArrayView2};

use crate::{Error, Result};

/// Thin SVD of a tall matrix by one-sided Jacobi: the columns of `u` are the
/// left singular vectors scaled by their singular value.
struct JacobiSvd {
    rows: usize,
    cols: usize,
    /// `rows x cols`, column-major.
    u: Vec<f64>,
    /// `cols x cols`, column-major.
    v: Vec<f64>,
    /// Squared singular values, unordered.
    s2: Vec<f64>,
}

fn jacobi_svd(rows: usize, cols: usize, mut u: Vec<f64>) -> Result<JacobiSvd> {
    debug_assert!(rows >= cols && u.len() == rows * cols);
    let mut v = vec![0.0; cols * cols];
    for j in 0..cols {
        v[j + j * cols] = 1.0;
    }
    const MAX_SWEEPS: usize = 60;
    // The computed dot product of two orthogonal columns carries rounding
    // noise of this relative size; a tighter bound never settles.
    let tol = rows as f64 * f64::EPSILON;
    let mut converged = cols < 2;
    for _ in 0..MAX_SWEEPS {
        if converged {
            break;
        }
        converged = true;
        for p in 0..cols - 1 {
            for q in p + 1..cols {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for i in 0..rows {
                    let (up, uq) = (u[i + p * rows], u[i + q * rows]);
                    alpha += up * up;
                    beta += uq * uq;
                    gamma += up * uq;
                }
                if gamma == 0.0 || gamma.abs() <= tol * (alpha * beta).sqrt() {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for (m, len) in [(&mut u, rows), (&mut v, cols)] {
                    for i in 0..len {
                        let (mp, mq) = (m[i + p * len], m[i + q * len]);
                        m[i + p * len] = c * mp - s * mq;
                        m[i + q * len] = s * mp + c * mq;
                    }
                }
            }
        }
    }
    if !converged {
        return Err(Error::Numerical("SVD did not converge".into()));
    }
    let s2 = (0..cols)
        .map(|j| u[j * rows..(j + 1) * rows].iter().map(|x| x * x).sum())
        .collect();
    Ok(JacobiSvd {
        rows,
        cols,
        u,
        v,
        s2,
    })
}

/// `np.linalg.lstsq(a, b, rcond)[0]` for a 1-D `b`: the minimum-norm
/// least-squares solution, with singular values `<= rcond * s_max` treated
/// as zero.
pub fn lstsq(a: ArrayView2<f64>, b: ArrayView1<f64>, rcond: f64) -> Result<Array1<f64>> {
    let (m, n) = a.dim();
    if b.len() != m {
        return Err(Error::InvalidParam(format!(
            "lstsq: a has {m} rows but b has {} elements",
            b.len()
        )));
    }
    if a.iter().chain(b.iter()).any(|v| !v.is_finite()) {
        return Err(Error::Numerical(
            "lstsq: SVD did not converge (non-finite input)".into(),
        ));
    }
    if m == 0 || n == 0 {
        return Ok(Array1::zeros(n));
    }
    // The Jacobi iteration needs a tall matrix; a wide one is factored
    // through its transpose, which swaps the roles of `u` and `v`.
    let tall = m >= n;
    let (rows, cols) = if tall { (m, n) } else { (n, m) };
    let mut work = vec![0.0; rows * cols];
    for ((i, j), &v) in a.indexed_iter() {
        let (r, c) = if tall { (i, j) } else { (j, i) };
        work[r + c * rows] = v;
    }
    let svd = jacobi_svd(rows, cols, work)?;
    let s2_max = svd.s2.iter().copied().fold(0.0, f64::max);
    let cutoff = rcond * s2_max.sqrt();
    let mut x = Array1::zeros(n);
    for k in 0..svd.cols {
        let s2 = svd.s2[k];
        if s2 == 0.0 || s2.sqrt() <= cutoff {
            continue;
        }
        let uk = &svd.u[k * svd.rows..(k + 1) * svd.rows];
        let vk = &svd.v[k * svd.cols..(k + 1) * svd.cols];
        // `uk` carries one factor of the singular value, hence `/ s2`.
        let (from_b, into_x) = if tall { (uk, vk) } else { (vk, uk) };
        let coef = from_b.iter().zip(b.iter()).map(|(p, q)| p * q).sum::<f64>() / s2;
        for (xi, w) in x.iter_mut().zip(into_x) {
            *xi += coef * w;
        }
    }
    Ok(x)
}
