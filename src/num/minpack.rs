//! MINPACK routines shared by `fsolve` (`hybrd`) and `curve_fit` (`lmdif`),
//! translated from the Fortran scipy 1.13 ships.
//!
//! Matrices are column-major with the leading dimension equal to the row
//! count, as in the Fortran.

/// `dpmpar(1)`. The Fortran spells machine epsilon as a decimal literal, so
/// this is a few ulp above `f64::EPSILON`.
pub(super) const EPSMCH: f64 = 2.22044604926e-16;
/// `dpmpar(3)`.
pub(super) const GIANT: f64 = 1.79769313485e308;

/// `enorm`: Euclidean norm guarded against overflow and underflow.
pub(super) fn enorm(x: &[f64]) -> f64 {
    const RDWARF: f64 = 3.834e-20;
    const RGIANT: f64 = 1.304e19;
    let (mut s1, mut s2, mut s3) = (0.0f64, 0.0f64, 0.0f64);
    let (mut x1max, mut x3max) = (0.0f64, 0.0f64);
    let agiant = RGIANT / x.len() as f64;
    for &v in x {
        let xabs = v.abs();
        if xabs > RDWARF && xabs < agiant {
            s2 += xabs * xabs;
        } else if xabs > RDWARF {
            if xabs > x1max {
                let t = x1max / xabs;
                s1 = 1.0 + s1 * (t * t);
                x1max = xabs;
            } else {
                let t = xabs / x1max;
                s1 += t * t;
            }
        } else if xabs > x3max {
            let t = x3max / xabs;
            s3 = 1.0 + s3 * (t * t);
            x3max = xabs;
        } else if xabs != 0.0 {
            let t = xabs / x3max;
            s3 += t * t;
        }
    }
    if s1 != 0.0 {
        x1max * (s1 + (s2 / x1max) / x1max).sqrt()
    } else if s2 != 0.0 {
        if s2 >= x3max {
            (s2 * (1.0 + (x3max / s2) * (x3max * s3))).sqrt()
        } else {
            (x3max * ((s2 / x3max) + (x3max * s3))).sqrt()
        }
    } else {
        x3max * s3.sqrt()
    }
}

/// `fdjac1` (dense) and `fdjac2`: forward-difference Jacobian of the
/// `fvec.len()` functions at `x`, with scipy's default `epsfcn` (machine
/// epsilon, so the relative step is `sqrt(EPSMCH)`).
pub(super) fn fdjac<F: FnMut(&[f64], &mut [f64])>(
    f: &mut F,
    x: &mut [f64],
    fvec: &[f64],
    fjac: &mut [f64],
) {
    let m = fvec.len();
    let eps = f64::EPSILON.max(EPSMCH).sqrt();
    let mut wa = vec![0.0; m];
    for j in 0..x.len() {
        let temp = x[j];
        let mut h = eps * temp.abs();
        if h == 0.0 {
            h = eps;
        }
        x[j] = temp + h;
        f(x, &mut wa);
        x[j] = temp;
        for i in 0..m {
            fjac[i + j * m] = (wa[i] - fvec[i]) / h;
        }
    }
}

/// `qrfac`: Householder QR of the `m x n` matrix `a`, in place. The strict
/// upper triangle of R ends up in `a`, its diagonal in `rdiag`, the
/// Householder vectors in the lower trapezoid, the input column norms in
/// `acnorm`. With `ipvt` given, columns are pivoted by remaining norm.
pub(super) fn qrfac(
    m: usize,
    n: usize,
    a: &mut [f64],
    mut ipvt: Option<&mut [usize]>,
    rdiag: &mut [f64],
    acnorm: &mut [f64],
) {
    const P05: f64 = 5.0e-2;
    let mut wa = vec![0.0; n];
    for j in 0..n {
        acnorm[j] = enorm(&a[j * m..(j + 1) * m]);
        rdiag[j] = acnorm[j];
        wa[j] = rdiag[j];
    }
    if let Some(p) = ipvt.as_deref_mut() {
        for (j, pj) in p.iter_mut().enumerate() {
            *pj = j;
        }
    }
    for j in 0..m.min(n) {
        if let Some(p) = ipvt.as_deref_mut() {
            let mut kmax = j;
            for k in j..n {
                if rdiag[k] > rdiag[kmax] {
                    kmax = k;
                }
            }
            if kmax != j {
                for i in 0..m {
                    a.swap(i + j * m, i + kmax * m);
                }
                rdiag[kmax] = rdiag[j];
                wa[kmax] = wa[j];
                p.swap(j, kmax);
            }
        }
        let mut ajnorm = enorm(&a[j + j * m..(j + 1) * m]);
        if ajnorm != 0.0 {
            if a[j + j * m] < 0.0 {
                ajnorm = -ajnorm;
            }
            for i in j..m {
                a[i + j * m] /= ajnorm;
            }
            a[j + j * m] += 1.0;
            for k in j + 1..n {
                let mut sum = 0.0;
                for i in j..m {
                    sum += a[i + j * m] * a[i + k * m];
                }
                let temp = sum / a[j + j * m];
                for i in j..m {
                    a[i + k * m] -= temp * a[i + j * m];
                }
                if ipvt.is_some() && rdiag[k] != 0.0 {
                    let temp = a[j + k * m] / rdiag[k];
                    rdiag[k] *= (1.0 - temp * temp).max(0.0).sqrt();
                    let t = rdiag[k] / wa[k];
                    if P05 * (t * t) <= EPSMCH {
                        rdiag[k] = enorm(&a[j + 1 + k * m..(k + 1) * m]);
                        wa[k] = rdiag[k];
                    }
                }
            }
        }
        rdiag[j] = -ajnorm;
    }
}
