//! `scipy.optimize.fsolve` with its defaults: MINPACK `hybrd` (Powell's
//! hybrid method) over a forward-difference Jacobian.

use super::minpack::{enorm, qrfac, EPSMCH, GIANT};
use crate::{Error, Result};

/// MINPACK `info` on return from `hybrd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FsolveStatus {
    /// 1: the relative error between two iterates is at most `xtol`.
    Converged,
    /// 2: `200 * (n + 1)` function evaluations reached.
    MaxFev,
    /// 3: `xtol` is too small for further improvement.
    XtolTooSmall,
    /// 4: no good progress over the last five Jacobian evaluations.
    SlowJacobian,
    /// 5: no good progress over the last ten iterations.
    SlowIterations,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Root {
    pub x: Vec<f64>,
    /// Residuals at `x`.
    pub fvec: Vec<f64>,
    pub nfev: usize,
    pub status: FsolveStatus,
}

/// `fdjac1` for a dense Jacobian (`ml = mu = n - 1`).
fn fdjac1<F: FnMut(&[f64], &mut [f64])>(
    f: &mut F,
    x: &mut [f64],
    fvec: &[f64],
    fjac: &mut [f64],
    epsfcn: f64,
) {
    let n = x.len();
    let eps = epsfcn.max(EPSMCH).sqrt();
    let mut wa1 = vec![0.0; n];
    for j in 0..n {
        let temp = x[j];
        let mut h = eps * temp.abs();
        if h == 0.0 {
            h = eps;
        }
        x[j] = temp + h;
        f(x, &mut wa1);
        x[j] = temp;
        for i in 0..n {
            fjac[i + j * n] = (wa1[i] - fvec[i]) / h;
        }
    }
}

/// `qform` for a square matrix: expands the Householder vectors `qrfac`
/// left in `q` into the orthogonal factor itself.
fn qform(n: usize, q: &mut [f64]) {
    let mut wa = vec![0.0; n];
    for j in 1..n {
        for i in 0..j {
            q[i + j * n] = 0.0;
        }
    }
    for k in (0..n).rev() {
        for i in k..n {
            wa[i] = q[i + k * n];
            q[i + k * n] = 0.0;
        }
        q[k + k * n] = 1.0;
        if wa[k] == 0.0 {
            continue;
        }
        for j in k..n {
            let mut sum = 0.0;
            for i in k..n {
                sum += q[i + j * n] * wa[i];
            }
            let temp = sum / wa[k];
            for i in k..n {
                q[i + j * n] -= temp * wa[i];
            }
        }
    }
}

/// `dogleg`: the combination of the Gauss-Newton and scaled gradient
/// directions that minimises the linear model within `||diag * x|| <= delta`.
/// `r` is the upper triangle packed by rows.
fn dogleg(n: usize, r: &[f64], diag: &[f64], qtb: &[f64], delta: f64, x: &mut [f64]) {
    let mut wa1 = vec![0.0; n];
    let mut wa2 = vec![0.0; n];
    // Gauss-Newton direction by back substitution. `jj`, `l` are 1-based
    // positions in `r`, as in the Fortran.
    let mut jj = (n * (n + 1)) / 2 + 1;
    for k in 1..=n {
        let j = n - k + 1;
        jj -= k;
        let mut l = jj + 1;
        let mut sum = 0.0;
        for xi in &x[j..n] {
            sum += r[l - 1] * xi;
            l += 1;
        }
        let mut temp = r[jj - 1];
        if temp == 0.0 {
            l = j;
            for i in 1..=j {
                temp = temp.max(r[l - 1].abs());
                l += n - i;
            }
            temp *= EPSMCH;
            if temp == 0.0 {
                temp = EPSMCH;
            }
        }
        x[j - 1] = (qtb[j - 1] - sum) / temp;
    }
    for j in 0..n {
        wa2[j] = diag[j] * x[j];
    }
    let qnorm = enorm(&wa2);
    if qnorm <= delta {
        return;
    }
    // Scaled gradient direction.
    let mut l = 0;
    for j in 0..n {
        let temp = qtb[j];
        for w in &mut wa1[j..n] {
            *w += r[l] * temp;
            l += 1;
        }
        wa1[j] /= diag[j];
    }
    let gnorm = enorm(&wa1);
    let mut sgnorm = 0.0;
    let mut alpha = delta / qnorm;
    if gnorm != 0.0 {
        for j in 0..n {
            wa1[j] = (wa1[j] / gnorm) / diag[j];
        }
        let mut l = 0;
        for j in 0..n {
            let mut sum = 0.0;
            for w in &wa1[j..n] {
                sum += r[l] * w;
                l += 1;
            }
            wa2[j] = sum;
        }
        let temp = enorm(&wa2);
        sgnorm = (gnorm / temp) / temp;
        alpha = 0.0;
        if sgnorm < delta {
            let bnorm = enorm(qtb);
            let dq = delta / qnorm;
            let sd = sgnorm / delta;
            let temp = (bnorm / gnorm) * (bnorm / qnorm) * sd;
            let temp = temp - dq * (sd * sd)
                + ((temp - dq) * (temp - dq) + (1.0 - dq * dq) * (1.0 - sd * sd)).sqrt();
            alpha = (dq * (1.0 - sd * sd)) / temp;
        }
    }
    let temp = (1.0 - alpha) * sgnorm.min(delta);
    for j in 0..n {
        x[j] = temp * wa1[j] + alpha * x[j];
    }
}

/// `r1updt` for square `s`: the QR factors of `s + u v^T`, with the
/// rotations left in `v` and `w` for `r1mpyq`.
fn r1updt(n: usize, s: &mut [f64], u: &[f64], v: &mut [f64], w: &mut [f64]) {
    const P5: f64 = 0.5;
    const P25: f64 = 0.25;
    // `jj` is a 1-based position in the packed triangle.
    let mut jj = (n * (n + 1)) / 2;
    w[n - 1] = s[jj - 1];
    // Rotate v into a multiple of the last unit vector.
    for j in (1..n).rev() {
        jj -= n - j + 1;
        w[j - 1] = 0.0;
        if v[j - 1] == 0.0 {
            continue;
        }
        let (sin, cos, tau);
        if v[n - 1].abs() < v[j - 1].abs() {
            let cotan = v[n - 1] / v[j - 1];
            sin = P5 / (P25 + P25 * (cotan * cotan)).sqrt();
            cos = sin * cotan;
            tau = if cos.abs() * GIANT > 1.0 {
                1.0 / cos
            } else {
                1.0
            };
        } else {
            let tan = v[j - 1] / v[n - 1];
            cos = P5 / (P25 + P25 * (tan * tan)).sqrt();
            sin = cos * tan;
            tau = sin;
        }
        v[n - 1] = sin * v[j - 1] + cos * v[n - 1];
        v[j - 1] = tau;
        for (sl, wi) in s[jj - 1..].iter_mut().zip(&mut w[j - 1..n]) {
            let temp = cos * *sl - sin * *wi;
            *wi = sin * *sl + cos * *wi;
            *sl = temp;
        }
    }
    for i in 0..n {
        w[i] += v[n - 1] * u[i];
    }
    // Eliminate the spike.
    for j in 1..n {
        if w[j - 1] != 0.0 {
            let (sin, cos, tau);
            if s[jj - 1].abs() < w[j - 1].abs() {
                let cotan = s[jj - 1] / w[j - 1];
                sin = P5 / (P25 + P25 * (cotan * cotan)).sqrt();
                cos = sin * cotan;
                tau = if cos.abs() * GIANT > 1.0 {
                    1.0 / cos
                } else {
                    1.0
                };
            } else {
                let tan = w[j - 1] / s[jj - 1];
                cos = P5 / (P25 + P25 * (tan * tan)).sqrt();
                sin = cos * tan;
                tau = sin;
            }
            for (sl, wi) in s[jj - 1..].iter_mut().zip(&mut w[j - 1..n]) {
                let temp = cos * *sl + sin * *wi;
                *wi = -sin * *sl + cos * *wi;
                *sl = temp;
            }
            w[j - 1] = tau;
        }
        jj += n - j + 1;
    }
    s[jj - 1] = w[n - 1];
}

/// `r1mpyq`: applies the rotations `r1updt` recorded in `v`, `w` to the
/// columns of the `m x n` matrix `a`.
fn r1mpyq(m: usize, n: usize, a: &mut [f64], v: &[f64], w: &[f64]) {
    let rotation = |t: f64| {
        if t.abs() > 1.0 {
            let cos = 1.0 / t;
            ((1.0 - cos * cos).sqrt(), cos)
        } else {
            (t, (1.0 - t * t).sqrt())
        }
    };
    let last = (n - 1) * m;
    for j in (0..n - 1).rev() {
        let (sin, cos) = rotation(v[j]);
        for i in 0..m {
            let temp = cos * a[i + j * m] - sin * a[i + last];
            a[i + last] = sin * a[i + j * m] + cos * a[i + last];
            a[i + j * m] = temp;
        }
    }
    for j in 0..n - 1 {
        let (sin, cos) = rotation(w[j]);
        for i in 0..m {
            let temp = cos * a[i + j * m] + sin * a[i + last];
            a[i + last] = -sin * a[i + j * m] + cos * a[i + last];
            a[i + j * m] = temp;
        }
    }
}

/// `scipy.optimize.fsolve(f, x0)`: a root of the `n` equations `f(x, out)`
/// in `n` unknowns, `xtol = 1.49012e-08`.
///
/// Like scipy this returns the last iterate whatever the status (scipy only
/// warns when it is not `Converged`); discorpy uses the result unchecked.
pub fn fsolve<F: FnMut(&[f64], &mut [f64])>(mut f: F, x0: &[f64]) -> Result<Root> {
    const XTOL: f64 = 1.49012e-08;
    const FACTOR: f64 = 100.0;
    const P1: f64 = 0.1;
    const P5: f64 = 0.5;
    const P001: f64 = 1e-3;
    const P0001: f64 = 1e-4;
    let n = x0.len();
    if n == 0 {
        return Err(Error::InvalidParam("fsolve: x0 is empty".into()));
    }
    let maxfev = 200 * (n + 1);
    let epsfcn = f64::EPSILON;

    let mut x = x0.to_vec();
    let mut fvec = vec![0.0; n];
    let mut fjac = vec![0.0; n * n];
    let mut r = vec![0.0; n * (n + 1) / 2];
    let mut diag = vec![0.0; n];
    let mut qtf = vec![0.0; n];
    let (mut wa1, mut wa2, mut wa3, mut wa4) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);

    f(&x, &mut fvec);
    let mut nfev = 1;
    let mut fnorm = enorm(&fvec);
    let mut iter = 1;
    let (mut ncsuc, mut ncfail, mut nslow1, mut nslow2) = (0, 0, 0, 0);
    let mut xnorm = 0.0;
    let mut delta = 0.0;

    let status = 'outer: loop {
        let mut jeval = true;
        fdjac1(&mut f, &mut x, &fvec, &mut fjac, epsfcn);
        nfev += n;
        // wa1: diagonal of R, wa2: column norms of the Jacobian.
        qrfac(n, n, &mut fjac, None, &mut wa1, &mut wa2);
        if iter == 1 {
            for j in 0..n {
                diag[j] = if wa2[j] == 0.0 { 1.0 } else { wa2[j] };
                wa3[j] = diag[j] * x[j];
            }
            xnorm = enorm(&wa3);
            delta = FACTOR * xnorm;
            if delta == 0.0 {
                delta = FACTOR;
            }
        }
        // qtf = Q^T fvec.
        qtf.copy_from_slice(&fvec);
        for j in 0..n {
            if fjac[j + j * n] == 0.0 {
                continue;
            }
            let mut sum = 0.0;
            for i in j..n {
                sum += fjac[i + j * n] * qtf[i];
            }
            let temp = -sum / fjac[j + j * n];
            for i in j..n {
                qtf[i] += fjac[i + j * n] * temp;
            }
        }
        // Pack R by rows.
        for j in 0..n {
            let mut l = j;
            for i in 0..j {
                r[l] = fjac[i + j * n];
                l += n - i - 1;
            }
            r[l] = wa1[j];
        }
        qform(n, &mut fjac);
        for j in 0..n {
            diag[j] = diag[j].max(wa2[j]);
        }

        loop {
            dogleg(n, &r, &diag, &qtf, delta, &mut wa1);
            for j in 0..n {
                wa1[j] = -wa1[j];
                wa2[j] = x[j] + wa1[j];
                wa3[j] = diag[j] * wa1[j];
            }
            let pnorm = enorm(&wa3);
            if iter == 1 {
                delta = delta.min(pnorm);
            }
            f(&wa2, &mut wa4);
            nfev += 1;
            let fnorm1 = enorm(&wa4);
            let mut actred = -1.0;
            if fnorm1 < fnorm {
                let t = fnorm1 / fnorm;
                actred = 1.0 - t * t;
            }
            // Predicted reduction from ||qtf + R p||.
            let mut l = 0;
            for i in 0..n {
                let mut sum = 0.0;
                for w in &wa1[i..n] {
                    sum += r[l] * w;
                    l += 1;
                }
                wa3[i] = qtf[i] + sum;
            }
            let temp = enorm(&wa3);
            let mut prered = 0.0;
            if temp < fnorm {
                let t = temp / fnorm;
                prered = 1.0 - t * t;
            }
            let ratio = if prered > 0.0 { actred / prered } else { 0.0 };
            if ratio >= P1 {
                ncfail = 0;
                ncsuc += 1;
                if ratio >= P5 || ncsuc > 1 {
                    delta = delta.max(pnorm / P5);
                }
                if (ratio - 1.0).abs() <= P1 {
                    delta = pnorm / P5;
                }
            } else {
                ncsuc = 0;
                ncfail += 1;
                delta *= P5;
            }
            if ratio >= P0001 {
                for j in 0..n {
                    x[j] = wa2[j];
                    wa2[j] = diag[j] * x[j];
                    fvec[j] = wa4[j];
                }
                xnorm = enorm(&wa2);
                fnorm = fnorm1;
                iter += 1;
            }
            nslow1 += 1;
            if actred >= P001 {
                nslow1 = 0;
            }
            if jeval {
                nslow2 += 1;
            }
            if actred >= P1 {
                nslow2 = 0;
            }
            if delta <= XTOL * xnorm || fnorm == 0.0 {
                break 'outer FsolveStatus::Converged;
            }
            // Later tests override earlier ones, as in the Fortran.
            let mut stop = None;
            if nfev >= maxfev {
                stop = Some(FsolveStatus::MaxFev);
            }
            if P1 * (P1 * delta).max(pnorm) <= EPSMCH * xnorm {
                stop = Some(FsolveStatus::XtolTooSmall);
            }
            if nslow2 == 5 {
                stop = Some(FsolveStatus::SlowJacobian);
            }
            if nslow1 == 10 {
                stop = Some(FsolveStatus::SlowIterations);
            }
            if let Some(status) = stop {
                break 'outer status;
            }
            if ncfail == 2 {
                break;
            }
            // Rank-1 (Broyden) update of the QR factors.
            for j in 0..n {
                let mut sum = 0.0;
                for i in 0..n {
                    sum += fjac[i + j * n] * wa4[i];
                }
                wa2[j] = (sum - wa3[j]) / pnorm;
                wa1[j] = diag[j] * ((diag[j] * wa1[j]) / pnorm);
                if ratio >= P0001 {
                    qtf[j] = sum;
                }
            }
            r1updt(n, &mut r, &wa1, &mut wa2, &mut wa3);
            r1mpyq(n, n, &mut fjac, &wa2, &wa3);
            r1mpyq(1, n, &mut qtf, &wa2, &wa3);
            jeval = false;
        }
    };
    Ok(Root {
        x,
        fvec,
        nfev,
        status,
    })
}
