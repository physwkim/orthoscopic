//! `scipy.optimize.leastsq` and the unbounded `curve_fit` built on it, with
//! their defaults: MINPACK `lmdif` (Levenberg-Marquardt) over a
//! forward-difference Jacobian.

use super::minpack::{enorm, fdjac, qrfac, EPSMCH};
use crate::{Error, Result};
use ndarray::ArrayView1;

/// `dpmpar(2)`.
const DWARF: f64 = 2.22507385852e-308;

/// MINPACK `info` on return from `lmdif`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeastsqStatus {
    /// 1: actual and predicted reductions of the sum of squares are at most
    /// `ftol`.
    Ftol,
    /// 2: the relative error between two iterates is at most `xtol`.
    Xtol,
    /// 3: both of the above.
    FtolXtol,
    /// 4: the residuals are orthogonal to the Jacobian columns.
    Orthogonal,
    /// 5: `200 * (n + 1)` function evaluations reached.
    MaxFev,
    /// 6: `ftol` is too small for further reduction.
    FtolTooSmall,
    /// 7: `xtol` is too small for further improvement.
    XtolTooSmall,
    /// 8: `gtol` is too small.
    GtolTooSmall,
}

impl LeastsqStatus {
    /// Whether scipy's `curve_fit` accepts the fit (`ier` in 1..=4).
    pub fn is_success(self) -> bool {
        matches!(
            self,
            Self::Ftol | Self::Xtol | Self::FtolXtol | Self::Orthogonal
        )
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LeastSquares {
    pub x: Vec<f64>,
    /// Residuals at `x`.
    pub fvec: Vec<f64>,
    pub nfev: usize,
    pub status: LeastsqStatus,
}

/// `qrsolv`: solves `A x = b`, `D x = 0` in the least-squares sense from the
/// pivoted QR of `A` held in the upper triangle of `r`. The strict lower
/// triangle of `r` and `sdiag` receive the triangle `S` of the augmented
/// system.
fn qrsolv(
    r: &mut [f64],
    ldr: usize,
    ipvt: &[usize],
    diag: &[f64],
    qtb: &[f64],
    x: &mut [f64],
    sdiag: &mut [f64],
) {
    const P5: f64 = 0.5;
    const P25: f64 = 0.25;
    let n = ipvt.len();
    let mut wa = vec![0.0; n];
    for j in 0..n {
        for i in j..n {
            r[i + j * ldr] = r[j + i * ldr];
        }
        x[j] = r[j + j * ldr];
        wa[j] = qtb[j];
    }
    // Eliminate the diagonal matrix D with Givens rotations.
    for j in 0..n {
        let l = ipvt[j];
        if diag[l] != 0.0 {
            sdiag[j..n].fill(0.0);
            sdiag[j] = diag[l];
            let mut qtbpj = 0.0;
            for k in j..n {
                if sdiag[k] == 0.0 {
                    continue;
                }
                let rkk = r[k + k * ldr];
                let (sin, cos);
                if rkk.abs() < sdiag[k].abs() {
                    let cotan = rkk / sdiag[k];
                    sin = P5 / (P25 + P25 * (cotan * cotan)).sqrt();
                    cos = sin * cotan;
                } else {
                    let tan = sdiag[k] / rkk;
                    cos = P5 / (P25 + P25 * (tan * tan)).sqrt();
                    sin = cos * tan;
                }
                r[k + k * ldr] = cos * rkk + sin * sdiag[k];
                let temp = cos * wa[k] + sin * qtbpj;
                qtbpj = -sin * wa[k] + cos * qtbpj;
                wa[k] = temp;
                for i in k + 1..n {
                    let temp = cos * r[i + k * ldr] + sin * sdiag[i];
                    sdiag[i] = -sin * r[i + k * ldr] + cos * sdiag[i];
                    r[i + k * ldr] = temp;
                }
            }
        }
        sdiag[j] = r[j + j * ldr];
        r[j + j * ldr] = x[j];
    }
    // Back substitution; a singular S gives a least-squares solution.
    let mut nsing = n;
    for j in 0..n {
        if sdiag[j] == 0.0 && nsing == n {
            nsing = j;
        }
        if nsing < n {
            wa[j] = 0.0;
        }
    }
    for j in (0..nsing).rev() {
        let mut sum = 0.0;
        for i in j + 1..nsing {
            sum += r[i + j * ldr] * wa[i];
        }
        wa[j] = (wa[j] - sum) / sdiag[j];
    }
    for j in 0..n {
        x[ipvt[j]] = wa[j];
    }
}

/// `lmpar`: the Levenberg-Marquardt parameter for which the step `x` has
/// `||diag * x||` within 10% of `delta` (or zero when the Gauss-Newton step
/// already fits). Returns `(par, x)`.
fn lmpar(
    r: &mut [f64],
    ldr: usize,
    ipvt: &[usize],
    diag: &[f64],
    qtb: &[f64],
    delta: f64,
    mut par: f64,
) -> (f64, Vec<f64>) {
    const P1: f64 = 0.1;
    const P001: f64 = 1e-3;
    let n = ipvt.len();
    let mut x = vec![0.0; n];
    let mut sdiag = vec![0.0; n];
    let mut wa1 = vec![0.0; n];
    let mut wa2 = vec![0.0; n];
    // Gauss-Newton direction.
    let mut nsing = n;
    for j in 0..n {
        wa1[j] = qtb[j];
        if r[j + j * ldr] == 0.0 && nsing == n {
            nsing = j;
        }
        if nsing < n {
            wa1[j] = 0.0;
        }
    }
    for j in (0..nsing).rev() {
        wa1[j] /= r[j + j * ldr];
        let temp = wa1[j];
        for i in 0..j {
            wa1[i] -= r[i + j * ldr] * temp;
        }
    }
    for j in 0..n {
        x[ipvt[j]] = wa1[j];
    }
    for j in 0..n {
        wa2[j] = diag[j] * x[j];
    }
    let mut dxnorm = enorm(&wa2);
    let mut fp = dxnorm - delta;
    if fp <= P1 * delta {
        return (0.0, x);
    }
    // Lower bound of the parameter (zero when the Jacobian is rank
    // deficient).
    let mut parl = 0.0;
    if nsing >= n {
        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            let mut sum = 0.0;
            for i in 0..j {
                sum += r[i + j * ldr] * wa1[i];
            }
            wa1[j] = (wa1[j] - sum) / r[j + j * ldr];
        }
        let temp = enorm(&wa1);
        parl = ((fp / delta) / temp) / temp;
    }
    // Upper bound.
    for j in 0..n {
        let mut sum = 0.0;
        for i in 0..=j {
            sum += r[i + j * ldr] * qtb[i];
        }
        wa1[j] = sum / diag[ipvt[j]];
    }
    let gnorm = enorm(&wa1);
    let mut paru = gnorm / delta;
    if paru == 0.0 {
        paru = DWARF / delta.min(P1);
    }
    par = par.max(parl);
    par = par.min(paru);
    if par == 0.0 {
        par = gnorm / dxnorm;
    }
    let mut iter = 0;
    loop {
        iter += 1;
        if par == 0.0 {
            par = DWARF.max(P001 * paru);
        }
        let temp = par.sqrt();
        for j in 0..n {
            wa1[j] = temp * diag[j];
        }
        qrsolv(r, ldr, ipvt, &wa1, qtb, &mut x, &mut sdiag);
        for j in 0..n {
            wa2[j] = diag[j] * x[j];
        }
        dxnorm = enorm(&wa2);
        let temp = fp;
        fp = dxnorm - delta;
        if fp.abs() <= P1 * delta || (parl == 0.0 && fp <= temp && temp < 0.0) || iter == 10 {
            break;
        }
        // Newton correction.
        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            wa1[j] /= sdiag[j];
            let temp = wa1[j];
            for i in j + 1..n {
                wa1[i] -= r[i + j * ldr] * temp;
            }
        }
        let temp = enorm(&wa1);
        let parc = ((fp / delta) / temp) / temp;
        if fp > 0.0 {
            parl = parl.max(par);
        }
        if fp < 0.0 {
            paru = paru.min(par);
        }
        par = parl.max(par + parc);
    }
    (par, x)
}

/// `scipy.optimize.leastsq(f, x0)`: minimises the sum of squares of the `m`
/// residuals `f(x, out)`, `ftol = xtol = 1.49012e-08`, `gtol = 0`.
///
/// Like `leastsq(..., full_output=1)` this returns the last iterate whatever
/// the status; `curve_fit` is what turns a status above 4 into an error.
pub fn leastsq<F: FnMut(&[f64], &mut [f64])>(
    mut f: F,
    m: usize,
    x0: &[f64],
) -> Result<LeastSquares> {
    const FTOL: f64 = 1.49012e-08;
    const XTOL: f64 = 1.49012e-08;
    const GTOL: f64 = 0.0;
    const FACTOR: f64 = 100.0;
    const P1: f64 = 0.1;
    const P5: f64 = 0.5;
    const P25: f64 = 0.25;
    const P75: f64 = 0.75;
    const P0001: f64 = 1e-4;
    let n = x0.len();
    if n == 0 {
        return Err(Error::InvalidParam("leastsq: x0 is empty".into()));
    }
    if n > m {
        return Err(Error::InvalidParam(format!(
            "leastsq: {n} parameters exceed {m} residuals"
        )));
    }
    let maxfev = 200 * (n + 1);

    let mut x = x0.to_vec();
    let mut fvec = vec![0.0; m];
    let mut fjac = vec![0.0; m * n];
    let mut ipvt = vec![0usize; n];
    let mut diag = vec![0.0; n];
    let mut qtf = vec![0.0; n];
    let (mut wa1, mut wa2, mut wa3) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut wa4 = vec![0.0; m];

    f(&x, &mut fvec);
    let mut nfev = 1;
    let mut fnorm = enorm(&fvec);
    let mut par = 0.0;
    let mut iter = 1;
    let mut xnorm = 0.0;
    let mut delta = 0.0;

    let status = 'outer: loop {
        fdjac(&mut f, &mut x, &fvec, &mut fjac);
        nfev += n;
        // wa1: diagonal of R, wa2: column norms of the Jacobian.
        qrfac(m, n, &mut fjac, Some(&mut ipvt), &mut wa1, &mut wa2);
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
        // qtf = first n components of Q^T fvec; R completed in fjac.
        wa4.copy_from_slice(&fvec);
        for j in 0..n {
            if fjac[j + j * m] != 0.0 {
                let mut sum = 0.0;
                for i in j..m {
                    sum += fjac[i + j * m] * wa4[i];
                }
                let temp = -sum / fjac[j + j * m];
                for i in j..m {
                    wa4[i] += fjac[i + j * m] * temp;
                }
            }
            fjac[j + j * m] = wa1[j];
            qtf[j] = wa4[j];
        }
        // Norm of the scaled gradient.
        let mut gnorm = 0.0f64;
        if fnorm != 0.0 {
            for j in 0..n {
                let l = ipvt[j];
                if wa2[l] == 0.0 {
                    continue;
                }
                let mut sum = 0.0;
                for i in 0..=j {
                    sum += fjac[i + j * m] * (qtf[i] / fnorm);
                }
                gnorm = gnorm.max((sum / wa2[l]).abs());
            }
        }
        if gnorm <= GTOL {
            break 'outer LeastsqStatus::Orthogonal;
        }
        for j in 0..n {
            diag[j] = diag[j].max(wa2[j]);
        }

        loop {
            let (p, step) = lmpar(&mut fjac, m, &ipvt, &diag, &qtf, delta, par);
            par = p;
            for j in 0..n {
                wa1[j] = -step[j];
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
            if P1 * fnorm1 < fnorm {
                let t = fnorm1 / fnorm;
                actred = 1.0 - t * t;
            }
            // Scaled predicted reduction and directional derivative.
            for j in 0..n {
                wa3[j] = 0.0;
                let temp = wa1[ipvt[j]];
                for i in 0..=j {
                    wa3[i] += fjac[i + j * m] * temp;
                }
            }
            let temp1 = enorm(&wa3) / fnorm;
            let temp2 = (par.sqrt() * pnorm) / fnorm;
            let prered = temp1 * temp1 + (temp2 * temp2) / P5;
            let dirder = -(temp1 * temp1 + temp2 * temp2);
            let ratio = if prered != 0.0 { actred / prered } else { 0.0 };
            if ratio <= P25 {
                let mut temp = if actred >= 0.0 {
                    P5
                } else {
                    P5 * dirder / (dirder + P5 * actred)
                };
                if P1 * fnorm1 >= fnorm || temp < P1 {
                    temp = P1;
                }
                delta = temp * delta.min(pnorm / P1);
                par /= temp;
            } else if par == 0.0 || ratio >= P75 {
                delta = pnorm / P5;
                par *= P5;
            }
            if ratio >= P0001 {
                for j in 0..n {
                    x[j] = wa2[j];
                    wa2[j] = diag[j] * x[j];
                }
                fvec.copy_from_slice(&wa4);
                xnorm = enorm(&wa2);
                fnorm = fnorm1;
                iter += 1;
            }
            let reduced = |tol: f64| actred.abs() <= tol && prered <= tol && P5 * ratio <= 1.0;
            let xtol_met = delta <= XTOL * xnorm;
            match (reduced(FTOL), xtol_met) {
                (true, true) => break 'outer LeastsqStatus::FtolXtol,
                (true, false) => break 'outer LeastsqStatus::Ftol,
                (false, true) => break 'outer LeastsqStatus::Xtol,
                (false, false) => {}
            }
            // Later tests override earlier ones, as in the Fortran.
            let mut stop = None;
            if nfev >= maxfev {
                stop = Some(LeastsqStatus::MaxFev);
            }
            if reduced(EPSMCH) {
                stop = Some(LeastsqStatus::FtolTooSmall);
            }
            if delta <= EPSMCH * xnorm {
                stop = Some(LeastsqStatus::XtolTooSmall);
            }
            if gnorm <= EPSMCH {
                stop = Some(LeastsqStatus::GtolTooSmall);
            }
            if let Some(status) = stop {
                break 'outer status;
            }
            if ratio >= P0001 {
                break;
            }
        }
    };
    Ok(LeastSquares {
        x,
        fvec,
        nfev,
        status,
    })
}

/// `scipy.optimize.curve_fit(f, xdata, ydata, p0)[0]` for the unbounded
/// case (method `lm`): the parameters `p` minimising
/// `sum((f(x, p) - y)^2)`.
///
/// Fails where scipy raises: non-finite or empty data and more parameters
/// than points (`InvalidParam`), or a fit that stops on anything but a
/// convergence test (`Numerical`, scipy's "Optimal parameters not found").
/// Unlike numpy, `f` is called once per point.
pub fn curve_fit<F: FnMut(f64, &[f64]) -> f64>(
    mut f: F,
    xdata: ArrayView1<f64>,
    ydata: ArrayView1<f64>,
    p0: &[f64],
) -> Result<Vec<f64>> {
    if xdata.len() != ydata.len() {
        return Err(Error::InvalidParam(format!(
            "curve_fit: xdata has {} points, ydata {}",
            xdata.len(),
            ydata.len()
        )));
    }
    if ydata.is_empty() {
        return Err(Error::InvalidParam("curve_fit: ydata is empty".into()));
    }
    if xdata.iter().chain(ydata.iter()).any(|v| !v.is_finite()) {
        return Err(Error::InvalidParam(
            "curve_fit: data contains infs or NaNs".into(),
        ));
    }
    let residuals = |p: &[f64], out: &mut [f64]| {
        for ((o, &x), &y) in out.iter_mut().zip(xdata).zip(ydata) {
            *o = f(x, p) - y;
        }
    };
    let fit = leastsq(residuals, ydata.len(), p0)?;
    if !fit.status.is_success() {
        return Err(Error::Numerical(format!(
            "curve_fit: optimal parameters not found ({:?})",
            fit.status
        )));
    }
    Ok(fit.x)
}
