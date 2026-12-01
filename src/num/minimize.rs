//! `scipy.optimize.minimize` with its defaults: BFGS over a 2-point
//! finite-difference gradient (`_minimize_bfgs`, `_linesearch`, `_dcsrch`).
//!
//! The control flow follows scipy statement by statement: discorpy's
//! objectives are flat near their minimum, so where the iteration stops
//! decides the answer.

use crate::{Error, Result};

/// `scipy.optimize._optimize._epsilon`, the absolute finite-difference step.
const SQRT_EPS: f64 = 1.4901161193847656e-08;
const GTOL: f64 = 1e-5;
const C1: f64 = 1e-4;
const C2: f64 = 0.9;
const AMIN: f64 = 1e-100;
const AMAX: f64 = 1e100;

/// `OptimizeResult.status` of `_minimize_bfgs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MinimizeStatus {
    Success,
    MaxIter,
    /// The line search found no acceptable step.
    PrecisionLoss,
    Nan,
}

/// The fields of scipy's `OptimizeResult` discorpy can observe.
#[derive(Debug, Clone, PartialEq)]
pub struct Minimum {
    pub x: Vec<f64>,
    pub fun: f64,
    pub nit: usize,
    pub status: MinimizeStatus,
}

// Python's builtin `max` / `min` keep the first argument unless the second
// compares strictly beyond it, which is what decides the result for NaN.
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// `np.clip`: NaN in any argument propagates, and `lo > hi` yields `hi`.
fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    let y = if x.is_nan() || lo.is_nan() {
        f64::NAN
    } else if x < lo {
        lo
    } else {
        x
    };
    if y.is_nan() || hi.is_nan() {
        f64::NAN
    } else if y > hi {
        hi
    } else {
        y
    }
}

/// `np.sign`.
fn np_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(p, q)| p * q).sum()
}

/// `np.amax(np.abs(x))`, NaN-propagating.
fn norm_inf(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |acc: f64, v| {
        if acc.is_nan() || v.is_nan() {
            f64::NAN
        } else {
            acc.max(v.abs())
        }
    })
}

/// `approx_derivative(f, x, method='2-point', abs_step=SQRT_EPS)`.
fn gradient<F: FnMut(&[f64]) -> f64>(f: &mut F, x: &[f64]) -> Vec<f64> {
    let f0 = f(x);
    let mut xh = x.to_vec();
    let mut g = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        let mut h = SQRT_EPS;
        if (x[i] + h) - x[i] == 0.0 {
            let sign = if x[i] >= 0.0 { 1.0 } else { -1.0 };
            h = SQRT_EPS * sign * x[i].abs().max(1.0);
        }
        xh[i] = x[i] + h;
        let dx = xh[i] - x[i];
        g.push((f(&xh) - f0) / dx);
        xh[i] = x[i];
    }
    g
}

/// The objective restricted to the search line `xk + s * pk`.
struct Line<'a, F> {
    f: &'a mut F,
    xk: &'a [f64],
    pk: &'a [f64],
    /// Gradient at the last point `derphi` was asked for.
    gval: Option<Vec<f64>>,
}

impl<F: FnMut(&[f64]) -> f64> Line<'_, F> {
    fn point(&self, s: f64) -> Vec<f64> {
        self.xk
            .iter()
            .zip(self.pk)
            .map(|(x, p)| x + s * p)
            .collect()
    }

    fn phi(&mut self, s: f64) -> f64 {
        let x = self.point(s);
        (self.f)(&x)
    }

    fn derphi(&mut self, s: f64) -> f64 {
        let g = gradient(self.f, &self.point(s));
        let d = dot(&g, self.pk);
        self.gval = Some(g);
        d
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Task {
    Start,
    Fg,
    Convergence,
    Warning,
    Error,
}

/// The interval `dcstep` updates: `stx` is the best step so far, `sty` the
/// other endpoint once `brackt` is set.
#[derive(Clone, Copy)]
struct Interval {
    stx: f64,
    fx: f64,
    dx: f64,
    sty: f64,
    fy: f64,
    dy: f64,
    brackt: bool,
}

/// MINPACK-2 `dcstep`; returns the new trial step.
fn dcstep(iv: &mut Interval, stp: f64, fp: f64, dp: f64, stpmin: f64, stpmax: f64) -> f64 {
    let Interval {
        stx,
        fx,
        dx,
        sty,
        fy,
        dy,
        ..
    } = *iv;
    let sgnd = np_sign(dp) * np_sign(dx);
    let max3 = |a: f64, b: f64, c: f64| py_max(py_max(a.abs(), b.abs()), c.abs());
    let stpf;
    if fp > fx {
        let theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        let s = max3(theta, dx, dp);
        let mut gamma = s * ((theta / s) * (theta / s) - (dx / s) * (dp / s)).sqrt();
        if stp < stx {
            gamma = -gamma;
        }
        let p = (gamma - dx) + theta;
        let q = ((gamma - dx) + gamma) + dp;
        let r = p / q;
        let stpc = stx + r * (stp - stx);
        let stpq = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2.0) * (stp - stx);
        stpf = if (stpc - stx).abs() <= (stpq - stx).abs() {
            stpc
        } else {
            stpc + (stpq - stpc) / 2.0
        };
        iv.brackt = true;
    } else if sgnd < 0.0 {
        let theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        let s = max3(theta, dx, dp);
        let mut gamma = s * ((theta / s) * (theta / s) - (dx / s) * (dp / s)).sqrt();
        if stp > stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + dx;
        let r = p / q;
        let stpc = stp + r * (stx - stp);
        let stpq = stp + (dp / (dp - dx)) * (stx - stp);
        stpf = if (stpc - stp).abs() > (stpq - stp).abs() {
            stpc
        } else {
            stpq
        };
        iv.brackt = true;
    } else if dp.abs() < dx.abs() {
        let theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        let s = max3(theta, dx, dp);
        let mut gamma = s * py_max(0.0, (theta / s) * (theta / s) - (dx / s) * (dp / s)).sqrt();
        if stp > stx {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = (gamma + (dx - dp)) + gamma;
        let r = p / q;
        let stpc = if r < 0.0 && gamma != 0.0 {
            stp + r * (stx - stp)
        } else if stp > stx {
            stpmax
        } else {
            stpmin
        };
        let stpq = stp + (dp / (dp - dx)) * (stx - stp);
        if iv.brackt {
            let near = if (stpc - stp).abs() < (stpq - stp).abs() {
                stpc
            } else {
                stpq
            };
            stpf = if stp > stx {
                py_min(stp + 0.66 * (sty - stp), near)
            } else {
                py_max(stp + 0.66 * (sty - stp), near)
            };
        } else {
            let far = if (stpc - stp).abs() > (stpq - stp).abs() {
                stpc
            } else {
                stpq
            };
            stpf = np_clip(far, stpmin, stpmax);
        }
    } else if iv.brackt {
        let theta = 3.0 * (fp - fy) / (sty - stp) + dy + dp;
        let s = max3(theta, dy, dp);
        let mut gamma = s * ((theta / s) * (theta / s) - (dy / s) * (dp / s)).sqrt();
        if stp > sty {
            gamma = -gamma;
        }
        let p = (gamma - dp) + theta;
        let q = ((gamma - dp) + gamma) + dy;
        let r = p / q;
        stpf = stp + r * (sty - stp);
    } else if stp > stx {
        stpf = stpmax;
    } else {
        stpf = stpmin;
    }

    if fp > fx {
        iv.sty = stp;
        iv.fy = fp;
        iv.dy = dp;
    } else {
        if sgnd < 0.0 {
            iv.sty = stx;
            iv.fy = fx;
            iv.dy = dx;
        }
        iv.stx = stp;
        iv.fx = fp;
        iv.dx = dp;
    }
    stpf
}

/// State of scipy's `DCSRCH` between `_iterate` calls.
struct Dcsrch {
    ftol: f64,
    gtol: f64,
    xtol: f64,
    stpmin: f64,
    stpmax: f64,
    stage: u8,
    finit: f64,
    ginit: f64,
    gtest: f64,
    iv: Interval,
    stmin: f64,
    stmax: f64,
    width: f64,
    width1: f64,
}

impl Dcsrch {
    fn new(ftol: f64, gtol: f64, xtol: f64, stpmin: f64, stpmax: f64) -> Self {
        let iv = Interval {
            stx: 0.0,
            fx: 0.0,
            dx: 0.0,
            sty: 0.0,
            fy: 0.0,
            dy: 0.0,
            brackt: false,
        };
        Dcsrch {
            ftol,
            gtol,
            xtol,
            stpmin,
            stpmax,
            stage: 1,
            finit: 0.0,
            ginit: 0.0,
            gtest: 0.0,
            iv,
            stmin: 0.0,
            stmax: 0.0,
            width: 0.0,
            width1: 0.0,
        }
    }

    /// `DCSRCH._iterate`: `f`, `g` are the values at `stp` (at 0 on `Start`).
    fn iterate(&mut self, mut stp: f64, f: f64, g: f64, task: Task) -> (f64, Task) {
        const P5: f64 = 0.5;
        const P66: f64 = 0.66;
        const XTRAPL: f64 = 1.1;
        const XTRAPU: f64 = 4.0;

        if task == Task::Start {
            if stp < self.stpmin
                || stp > self.stpmax
                || g >= 0.0
                || self.ftol < 0.0
                || self.gtol < 0.0
                || self.xtol < 0.0
                || self.stpmin < 0.0
                || self.stpmax < self.stpmin
            {
                return (stp, Task::Error);
            }
            self.stage = 1;
            self.finit = f;
            self.ginit = g;
            self.gtest = self.ftol * self.ginit;
            self.width = self.stpmax - self.stpmin;
            self.width1 = self.width / P5;
            self.iv = Interval {
                stx: 0.0,
                fx: f,
                dx: g,
                sty: 0.0,
                fy: f,
                dy: g,
                brackt: false,
            };
            self.stmin = 0.0;
            self.stmax = stp + XTRAPU * stp;
            return (stp, Task::Fg);
        }

        let ftest = self.finit + stp * self.gtest;
        if self.stage == 1 && f <= ftest && g >= 0.0 {
            self.stage = 2;
        }
        let brackt = self.iv.brackt;
        let mut task = task;
        if brackt && (stp <= self.stmin || stp >= self.stmax) {
            task = Task::Warning;
        }
        if brackt && self.stmax - self.stmin <= self.xtol * self.stmax {
            task = Task::Warning;
        }
        if stp == self.stpmax && f <= ftest && g <= self.gtest {
            task = Task::Warning;
        }
        if stp == self.stpmin && (f > ftest || g >= self.gtest) {
            task = Task::Warning;
        }
        if f <= ftest && g.abs() <= self.gtol * -self.ginit {
            task = Task::Convergence;
        }
        if task == Task::Warning || task == Task::Convergence {
            return (stp, task);
        }

        if self.stage == 1 && f <= self.iv.fx && f > ftest {
            // Work on the modified function psi(s) = f(s) - finit - s * gtest.
            let gtest = self.gtest;
            let mut m = Interval {
                stx: self.iv.stx,
                fx: self.iv.fx - self.iv.stx * gtest,
                dx: self.iv.dx - gtest,
                sty: self.iv.sty,
                fy: self.iv.fy - self.iv.sty * gtest,
                dy: self.iv.dy - gtest,
                brackt,
            };
            stp = dcstep(
                &mut m,
                stp,
                f - stp * gtest,
                g - gtest,
                self.stmin,
                self.stmax,
            );
            self.iv = Interval {
                stx: m.stx,
                fx: m.fx + m.stx * gtest,
                dx: m.dx + gtest,
                sty: m.sty,
                fy: m.fy + m.sty * gtest,
                dy: m.dy + gtest,
                brackt: m.brackt,
            };
        } else {
            stp = dcstep(&mut self.iv, stp, f, g, self.stmin, self.stmax);
        }

        let Interval {
            stx, sty, brackt, ..
        } = self.iv;
        if brackt {
            if (sty - stx).abs() >= P66 * self.width1 {
                stp = stx + P5 * (sty - stx);
            }
            self.width1 = self.width;
            self.width = (sty - stx).abs();
            self.stmin = py_min(stx, sty);
            self.stmax = py_max(stx, sty);
        } else {
            self.stmin = stp + XTRAPL * (stp - stx);
            self.stmax = stp + XTRAPU * (stp - stx);
        }
        stp = np_clip(stp, self.stpmin, self.stpmax);
        if brackt
            && (stp <= self.stmin
                || stp >= self.stmax
                || self.stmax - self.stmin <= self.xtol * self.stmax)
        {
            stp = stx;
        }
        (stp, Task::Fg)
    }
}

/// The starting step both Wolfe searches derive from the previous decrease.
fn initial_step(phi0: f64, old_phi0: f64, derphi0: f64) -> f64 {
    let alpha1 = if derphi0 != 0.0 {
        py_min(1.0, 1.01 * 2.0 * (phi0 - old_phi0) / derphi0)
    } else {
        1.0
    };
    if alpha1 < 0.0 {
        1.0
    } else {
        alpha1
    }
}

/// `scalar_search_wolfe1`: the step and `phi` there, or `None` on failure.
fn wolfe1<F: FnMut(&[f64]) -> f64>(
    line: &mut Line<F>,
    phi0: f64,
    old_phi0: f64,
    derphi0: f64,
) -> Option<(f64, f64)> {
    const XTOL: f64 = 1e-14;
    const MAXITER: usize = 100;
    let mut alpha1 = initial_step(phi0, old_phi0, derphi0);
    let mut search = Dcsrch::new(C1, C2, XTOL, AMIN, AMAX);
    let (mut phi1, mut derphi1) = (phi0, derphi0);
    let mut task = Task::Start;
    for _ in 0..MAXITER {
        let stp;
        (stp, task) = search.iterate(alpha1, phi1, derphi1, task);
        if !stp.is_finite() {
            return None;
        }
        if task != Task::Fg {
            return (task == Task::Convergence).then_some((stp, phi1));
        }
        alpha1 = stp;
        phi1 = line.phi(stp);
        derphi1 = line.derphi(stp);
    }
    None
}

/// `_cubicmin`: minimiser of the cubic through `(a, fa)`, `(b, fb)`,
/// `(c, fc)` with slope `fpa` at `a`.
fn cubicmin(a: f64, fa: f64, fpa: f64, b: f64, fb: f64, c: f64, fc: f64) -> Option<f64> {
    let db = b - a;
    let dc = c - a;
    let denom = (db * dc) * (db * dc) * (db - dc);
    let (v0, v1) = (fb - fa - fpa * db, fc - fa - fpa * dc);
    // numpy raises scalars to the third power through libm `pow`.
    let ca = (dc * dc * v0 - db * db * v1) / denom;
    let cb = (-dc.powf(3.0) * v0 + db.powf(3.0) * v1) / denom;
    let radical = cb * cb - 3.0 * ca * fpa;
    let xmin = a + (-cb + radical.sqrt()) / (3.0 * ca);
    xmin.is_finite().then_some(xmin)
}

/// `_quadmin`: minimiser of the parabola through `(a, fa)`, `(b, fb)` with
/// slope `fpa` at `a`.
fn quadmin(a: f64, fa: f64, fpa: f64, b: f64, fb: f64) -> Option<f64> {
    let db = b - a;
    let cb = (fb - fa - fpa * db) / (db * db);
    let xmin = a - fpa / (2.0 * cb);
    xmin.is_finite().then_some(xmin)
}

/// The bracket `_zoom` narrows: `lo` is the end with the lower `phi`.
struct Bracket {
    a_lo: f64,
    a_hi: f64,
    phi_lo: f64,
    phi_hi: f64,
    derphi_lo: f64,
}

/// `_zoom`: step, `phi` and `derphi` there, or `None` after 10 rounds.
fn zoom<F: FnMut(&[f64]) -> f64>(
    line: &mut Line<F>,
    bracket: Bracket,
    phi0: f64,
    derphi0: f64,
) -> Option<(f64, f64, f64)> {
    let Bracket {
        mut a_lo,
        mut a_hi,
        mut phi_lo,
        mut phi_hi,
        mut derphi_lo,
    } = bracket;
    const MAXITER: usize = 10;
    const DELTA1: f64 = 0.2;
    const DELTA2: f64 = 0.1;
    let mut phi_rec = phi0;
    let mut a_rec = 0.0;
    let mut i = 0;
    loop {
        let dalpha = a_hi - a_lo;
        let (a, b) = if dalpha < 0.0 {
            (a_hi, a_lo)
        } else {
            (a_lo, a_hi)
        };
        let mut a_j = None;
        if i > 0 {
            let cchk = DELTA1 * dalpha;
            a_j = cubicmin(a_lo, phi_lo, derphi_lo, a_hi, phi_hi, a_rec, phi_rec)
                .filter(|&v| !(v > b - cchk || v < a + cchk));
        }
        let a_j = a_j.unwrap_or_else(|| {
            let qchk = DELTA2 * dalpha;
            quadmin(a_lo, phi_lo, derphi_lo, a_hi, phi_hi)
                .filter(|&v| !(v > b - qchk || v < a + qchk))
                .unwrap_or(a_lo + 0.5 * dalpha)
        });
        let phi_aj = line.phi(a_j);
        if phi_aj > phi0 + C1 * a_j * derphi0 || phi_aj >= phi_lo {
            phi_rec = phi_hi;
            a_rec = a_hi;
            a_hi = a_j;
            phi_hi = phi_aj;
        } else {
            let derphi_aj = line.derphi(a_j);
            if derphi_aj.abs() <= -C2 * derphi0 {
                return Some((a_j, phi_aj, derphi_aj));
            }
            if derphi_aj * (a_hi - a_lo) >= 0.0 {
                phi_rec = phi_hi;
                a_rec = a_hi;
                a_hi = a_lo;
                phi_hi = phi_lo;
            } else {
                phi_rec = phi_lo;
                a_rec = a_lo;
            }
            a_lo = a_j;
            phi_lo = phi_aj;
            derphi_lo = derphi_aj;
        }
        i += 1;
        if i > MAXITER {
            return None;
        }
    }
}

/// `scalar_search_wolfe2` with `amax = AMAX`: `(alpha, phi, derphi)`. A step
/// without a slope is the unconverged last trial; no step is a failure.
fn wolfe2<F: FnMut(&[f64]) -> f64>(
    line: &mut Line<F>,
    phi0: f64,
    old_phi0: f64,
    derphi0: f64,
) -> Option<(f64, f64, Option<f64>)> {
    const MAXITER: usize = 10;
    let mut alpha0 = 0.0;
    let mut alpha1 = py_min(initial_step(phi0, old_phi0, derphi0), AMAX);
    let mut phi_a1 = line.phi(alpha1);
    let mut phi_a0 = phi0;
    let mut derphi_a0 = derphi0;
    for i in 0..MAXITER {
        if alpha1 == 0.0 || alpha0 > AMAX {
            return None;
        }
        if phi_a1 > phi0 + C1 * alpha1 * derphi0 || (phi_a1 >= phi_a0 && i > 0) {
            let bracket = Bracket {
                a_lo: alpha0,
                a_hi: alpha1,
                phi_lo: phi_a0,
                phi_hi: phi_a1,
                derphi_lo: derphi_a0,
            };
            return zoom(line, bracket, phi0, derphi0).map(|(a, p, d)| (a, p, Some(d)));
        }
        let derphi_a1 = line.derphi(alpha1);
        if derphi_a1.abs() <= -C2 * derphi0 {
            return Some((alpha1, phi_a1, Some(derphi_a1)));
        }
        if derphi_a1 >= 0.0 {
            let bracket = Bracket {
                a_lo: alpha1,
                a_hi: alpha0,
                phi_lo: phi_a1,
                phi_hi: phi_a0,
                derphi_lo: derphi_a1,
            };
            return zoom(line, bracket, phi0, derphi0).map(|(a, p, d)| (a, p, Some(d)));
        }
        let alpha2 = py_min(2.0 * alpha1, AMAX);
        alpha0 = alpha1;
        alpha1 = alpha2;
        phi_a0 = phi_a1;
        phi_a1 = line.phi(alpha1);
        derphi_a0 = derphi_a1;
    }
    Some((alpha1, phi_a1, None))
}

struct Step {
    alpha: f64,
    fval: f64,
    /// Gradient at the accepted point, when the search evaluated it there.
    gval: Option<Vec<f64>>,
}

/// `_line_search_wolfe12`: the MINPACK search, then the pure-Python one.
fn line_search<F: FnMut(&[f64]) -> f64>(
    f: &mut F,
    xk: &[f64],
    pk: &[f64],
    gfk: &[f64],
    old_fval: f64,
    old_old_fval: f64,
) -> Option<Step> {
    let derphi0 = dot(gfk, pk);
    let mut line = Line {
        f,
        xk,
        pk,
        gval: Some(gfk.to_vec()),
    };
    if let Some((alpha, fval)) = wolfe1(&mut line, old_fval, old_old_fval, derphi0) {
        return Some(Step {
            alpha,
            fval,
            gval: line.gval,
        });
    }
    line.gval = None;
    let (alpha, fval, derphi) = wolfe2(&mut line, old_fval, old_old_fval, derphi0)?;
    Some(Step {
        alpha,
        fval,
        gval: derphi.and(line.gval),
    })
}

/// `scipy.optimize.minimize(f, x0)`: BFGS with `gtol = 1e-5` on the max-norm
/// of a forward-difference gradient, at most `200 * len(x0)` iterations.
///
/// Like scipy this returns the last iterate whatever the status; discorpy
/// reads `.x[0]` without checking `success`.
pub fn minimize<F: FnMut(&[f64]) -> f64>(mut f: F, x0: &[f64]) -> Result<Minimum> {
    let n = x0.len();
    if n == 0 {
        return Err(Error::InvalidParam("minimize: x0 is empty".into()));
    }
    let maxiter = 200 * n;
    let mut xk = x0.to_vec();
    let mut old_fval = f(&xk);
    let mut gfk = gradient(&mut f, &xk);
    // Inverse Hessian estimate, row-major.
    let mut hk = vec![0.0; n * n];
    for i in 0..n {
        hk[i * n + i] = 1.0;
    }
    // Makes the first trial step of the line search about 1.
    let mut old_old_fval = old_fval + dot(&gfk, &gfk).sqrt() / 2.0;
    let mut k = 0;
    let mut precision_loss = false;
    let mut gnorm = norm_inf(&gfk);
    while gnorm > GTOL && k < maxiter {
        let pk: Vec<f64> = hk.chunks_exact(n).map(|row| -dot(row, &gfk)).collect();
        let Some(step) = line_search(&mut f, &xk, &pk, &gfk, old_fval, old_old_fval) else {
            precision_loss = true;
            break;
        };
        old_old_fval = old_fval;
        old_fval = step.fval;
        let sk: Vec<f64> = pk.iter().map(|p| step.alpha * p).collect();
        for (x, s) in xk.iter_mut().zip(&sk) {
            *x += s;
        }
        let gfkp1 = match step.gval {
            Some(g) => g,
            None => gradient(&mut f, &xk),
        };
        let yk: Vec<f64> = gfkp1.iter().zip(&gfk).map(|(a, b)| a - b).collect();
        gfk = gfkp1;
        k += 1;
        gnorm = norm_inf(&gfk);
        if gnorm <= GTOL {
            break;
        }
        if step.alpha * dot(&pk, &pk).sqrt() <= 0.0 {
            break;
        }
        if !old_fval.is_finite() {
            precision_loss = true;
            break;
        }
        let rhok_inv = dot(&yk, &sk);
        let rhok = if rhok_inv == 0.0 {
            1000.0
        } else {
            1.0 / rhok_inv
        };
        // Hk <- (I - rho s y^T) Hk (I - rho y s^T) + rho s s^T
        let eye = |i: usize, j: usize| if i == j { 1.0 } else { 0.0 };
        let mut ha2 = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                ha2[i * n + j] = (0..n)
                    .map(|l| hk[i * n + l] * (eye(l, j) - yk[l] * sk[j] * rhok))
                    .sum();
            }
        }
        for i in 0..n {
            for j in 0..n {
                hk[i * n + j] = (0..n)
                    .map(|l| (eye(i, l) - sk[i] * yk[l] * rhok) * ha2[l * n + j])
                    .sum::<f64>()
                    + rhok * sk[i] * sk[j];
            }
        }
    }
    let status = if precision_loss {
        MinimizeStatus::PrecisionLoss
    } else if k >= maxiter {
        MinimizeStatus::MaxIter
    } else if gnorm.is_nan() || old_fval.is_nan() || xk.iter().any(|v| v.is_nan()) {
        MinimizeStatus::Nan
    } else {
        MinimizeStatus::Success
    };
    Ok(Minimum {
        x: xk,
        fun: old_fval,
        nit: k,
        status,
    })
}
