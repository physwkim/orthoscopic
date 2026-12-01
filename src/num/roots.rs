//! `np.roots` for a quadratic.

use crate::{Error, Result};

/// Roots of a polynomial as `np.roots` returns them.
#[derive(Debug, Clone, PartialEq)]
pub enum Roots {
    /// A real array (`np.iscomplexobj` false); 0, 1 or 2 values.
    Real(Vec<f64>),
    /// A conjugate pair as `(re, im)`, positive imaginary part first.
    Complex([(f64, f64); 2]),
}

/// `np.roots([a, b, c])`, in numpy's order.
///
/// As in numpy, leading zero coefficients lower the degree and a trailing
/// zero contributes a root at 0 appended last.
pub fn roots_quadratic(a: f64, b: f64, c: f64) -> Result<Roots> {
    let p = [a, b, c];
    let Some(first) = p.iter().position(|&v| v != 0.0) else {
        return Ok(Roots::Real(Vec::new()));
    };
    let last = p.iter().rposition(|&v| v != 0.0).unwrap_or(first);
    let trailing_zeros = p.len() - 1 - last;
    let p = &p[first..=last];
    let mut out = match *p {
        [_] => Vec::new(),
        [p0, p1] => {
            let r = -p1 / p0;
            if !r.is_finite() {
                return Err(non_finite());
            }
            vec![r]
        }
        [p0, p1, p2] => {
            let (h00, h01) = (-p1 / p0, -p2 / p0);
            if !h00.is_finite() || !h01.is_finite() {
                return Err(non_finite());
            }
            match eig_2x2(h00, h01, 1.0, 0.0) {
                Roots::Real(r) => r,
                complex => return Ok(complex),
            }
        }
        _ => unreachable!("three coefficients"),
    };
    out.resize(out.len() + trailing_zeros, 0.0);
    Ok(Roots::Real(out))
}

fn non_finite() -> Error {
    Error::Numerical("roots: array must not contain infs or NaNs".into())
}

/// LAPACK `dgebal` scaling of `[[a, b], [c, d]]`: only the off-diagonal pair
/// moves, by powers of two, until the two are within a factor of two.
fn balance_2x2(mut b: f64, mut c: f64) -> (f64, f64) {
    const SCLFAC: f64 = 2.0;
    const FACTOR: f64 = 0.95;
    let sfmin1 = f64::MIN_POSITIVE / f64::EPSILON;
    let sfmax1 = 1.0 / sfmin1;
    let sfmin2 = sfmin1 * SCLFAC;
    let sfmax2 = 1.0 / sfmin2;
    if b == 0.0 || c == 0.0 {
        return (b, c);
    }
    let mut scale = [1.0f64; 2];
    loop {
        let mut noconv = false;
        for (i, scale_i) in scale.iter_mut().enumerate() {
            // Index 0 scales row 0 (holding `b`) down and column 0 (holding
            // `c`) up; index 1 is the mirror image.
            let (mut col, mut row) = if i == 0 {
                (c.abs(), b.abs())
            } else {
                (b.abs(), c.abs())
            };
            let (mut ca, mut ra) = (col, row);
            let mut g = row / SCLFAC;
            let mut f = 1.0f64;
            let s = col + row;
            while col < g && f.max(col).max(ca) < sfmax2 && row.min(g).min(ra) > sfmin2 {
                f *= SCLFAC;
                col *= SCLFAC;
                ca *= SCLFAC;
                row /= SCLFAC;
                g /= SCLFAC;
                ra /= SCLFAC;
            }
            g = col / SCLFAC;
            while g >= row && row.max(ra) < sfmax2 && f.min(col).min(g).min(ca) > sfmin2 {
                f /= SCLFAC;
                col /= SCLFAC;
                g /= SCLFAC;
                ca /= SCLFAC;
                row *= SCLFAC;
                ra *= SCLFAC;
            }
            if col + row >= FACTOR * s
                || (f < 1.0 && *scale_i < 1.0 && f * *scale_i <= sfmin1)
                || (f > 1.0 && *scale_i > 1.0 && *scale_i >= sfmax1 / f)
            {
                continue;
            }
            *scale_i *= f;
            noconv = true;
            if i == 0 {
                b /= f;
                c *= f;
            } else {
                c /= f;
                b *= f;
            }
        }
        if !noconv {
            return (b, c);
        }
    }
}

/// Eigenvalues of `[[a, b], [c, d]]` as `np.linalg.eigvals` orders them:
/// `dgebal` balancing, then the `dlanv2` Schur standardisation `dgeev` ends
/// in for a 2x2 block.
fn eig_2x2(mut a: f64, b: f64, c: f64, mut d: f64) -> Roots {
    const MULTPL: f64 = 4.0;
    let eps = f64::EPSILON;
    // The reference LAPACK build takes the sign of a negative zero as
    // positive, which decides the order of the roots when `b == 0`.
    let sign = |x: f64, y: f64| if y >= 0.0 { x.abs() } else { -x.abs() };
    let (mut b, mut c) = balance_2x2(b, c);
    if c == 0.0 {
    } else if b == 0.0 {
        std::mem::swap(&mut a, &mut d);
        b = -c;
        c = 0.0;
    } else if a - d == 0.0 && sign(1.0, b) != sign(1.0, c) {
    } else {
        let temp = a - d;
        let p = 0.5 * temp;
        let bcmax = b.abs().max(c.abs());
        let bcmis = b.abs().min(c.abs()) * sign(1.0, b) * sign(1.0, c);
        let scale = p.abs().max(bcmax);
        let z = p / scale * p + bcmax / scale * bcmis;
        if z >= MULTPL * eps {
            let z = p + sign(scale.sqrt() * z.sqrt(), p);
            a = d + z;
            d -= bcmax / z * bcmis;
            b -= c;
            c = 0.0;
        } else {
            let sigma = b + c;
            let tau = sigma.hypot(temp);
            let cs = (0.5 * (1.0 + sigma.abs() / tau)).sqrt();
            let sn = -(p / (tau * cs)) * sign(1.0, sigma);
            let aa = a * cs + b * sn;
            let bb = -a * sn + b * cs;
            let cc = c * cs + d * sn;
            let dd = -c * sn + d * cs;
            a = aa * cs + cc * sn;
            b = bb * cs + dd * sn;
            c = -aa * sn + cc * cs;
            d = -bb * sn + dd * cs;
            let temp = 0.5 * (a + d);
            a = temp;
            d = temp;
            if c != 0.0 {
                if b != 0.0 {
                    if sign(1.0, b) == sign(1.0, c) {
                        let p = sign(b.abs().sqrt() * c.abs().sqrt(), c);
                        a = temp + p;
                        d = temp - p;
                        b -= c;
                        c = 0.0;
                    }
                } else {
                    b = -c;
                    c = 0.0;
                }
            }
        }
    }
    if c == 0.0 {
        Roots::Real(vec![a, d])
    } else {
        let im = b.abs().sqrt() * c.abs().sqrt();
        Roots::Complex([(a, im), (d, -im)])
    }
}
