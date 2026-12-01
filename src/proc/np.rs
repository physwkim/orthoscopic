//! numpy behaviours `discorpy.proc.processing` depends on that are not in
//! `crate::num`: `float32` storage, reductions in numpy's summation order,
//! `argmin`/`argmax` tie-breaking and `np.arange`.

use std::cmp::Ordering;

use ndarray::{Array1, Array2, ArrayView1};

use crate::num::{self, lstsq, roots_quadratic, Roots};
use crate::{Error, Result};

/// dtype of the abscissa handed to `np.polyfit`; the values themselves are
/// always carried in `f64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Precision {
    Single,
    Double,
}

/// `np.polyfit(x, y, deg)`. For a `float32` `x` numpy still solves in
/// `float64` (`np.vander` promotes) but cuts singular values at
/// `len(x) * f32::EPSILON`.
pub(super) fn polyfit(x: &[f64], y: &[f64], deg: usize, x_dtype: Precision) -> Result<Array1<f64>> {
    if x_dtype == Precision::Double {
        return num::polyfit(ArrayView1::from(x), ArrayView1::from(y), deg);
    }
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
    let rcond = x.len() as f64 * f64::from(f32::EPSILON);
    let mut lhs = Array2::<f64>::ones((x.len(), deg + 1));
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
    let mut c = lstsq(lhs.view(), ArrayView1::from(y), rcond)?;
    for (v, s) in c.iter_mut().zip(&scale) {
        *v /= s;
    }
    Ok(c)
}

/// `np.sum` of a contiguous array: pairwise over blocks of 128 with eight
/// accumulators.
pub(super) fn np_sum<T: Copy + Default + std::ops::Add<Output = T>>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(T::default(), |acc, &v| acc + v);
    }
    if n <= 128 {
        let mut r = [T::default(); 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i + 8 <= n {
            for (rj, &v) in r.iter_mut().zip(&a[i..i + 8]) {
                *rj = *rj + v;
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &a[i..] {
            res = res + v;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    np_sum(&a[..n2]) + np_sum(&a[n2..])
}

/// `np.mean` of a `float32` array: a `float32` sum divided in `float64`.
/// NaN for an empty array.
pub(super) fn mean_f32(a: &[f32]) -> f32 {
    (f64::from(np_sum(a)) / a.len() as f64) as f32
}

/// numpy's sort order: NaN after every number, `-0.0 == 0.0`.
pub(super) fn np_cmp(a: f32, b: f32) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

/// `np.argsort`. Stable, whereas numpy's default sort leaves the order of
/// equal keys unspecified beyond 16 elements.
pub(super) fn argsort(a: &[f32]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..a.len()).collect();
    idx.sort_by(|&i, &j| np_cmp(a[i], a[j]));
    idx
}

/// `np.median` of a `float32` array; NaN if empty or containing a NaN.
pub(super) fn median_f32(a: &[f32]) -> f32 {
    if a.is_empty() || a.iter().any(|v| v.is_nan()) {
        return f32::NAN;
    }
    let mut v = a.to_vec();
    v.sort_by(|&p, &q| np_cmp(p, q));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        mean_f32(&v[n / 2 - 1..=n / 2])
    }
}

/// `np.sign`.
pub(super) fn sign_f32(x: f32) -> f32 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x
    }
}

/// `np.sign`.
pub(super) fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x
    }
}

/// `np.abs(np.diff(a))` in `float32`.
pub(super) fn abs_diff(a: &[f32]) -> Vec<f32> {
    a.windows(2).map(|w| (w[1] - w[0]).abs()).collect()
}

/// `np.argmin`: the first minimum, or the first NaN if there is one.
pub(super) fn argmin(a: &[f32]) -> Result<usize> {
    arg_extreme(a, |v, best| v < best)
}

/// `np.argmax`: the first maximum, or the first NaN if there is one.
pub(super) fn argmax(a: &[f32]) -> Result<usize> {
    arg_extreme(a, |v, best| v > best)
}

fn arg_extreme(a: &[f32], better: impl Fn(f32, f32) -> bool) -> Result<usize> {
    let Some(&first) = a.first() else {
        return Err(Error::InvalidParam(
            "attempt to get an argmin/argmax of an empty sequence".into(),
        ));
    };
    let mut pos = 0;
    let mut best = first;
    for (i, &v) in a.iter().enumerate() {
        if best.is_nan() {
            break;
        }
        if v.is_nan() || better(v, best) {
            pos = i;
            best = v;
        }
    }
    Ok(pos)
}

/// `np.arange(start, stop, step)` for floats: `start + i * delta` with
/// `delta = (start + step) - start`.
pub(super) fn arange(start: f64, stop: f64, step: f64) -> Vec<f64> {
    let len = ((stop - start) / step).ceil();
    if len.is_nan() || len <= 0.0 {
        return Vec::new();
    }
    let delta = (start + step) - start;
    (0..len as usize)
        .map(|i| match i {
            0 => start,
            1 => start + step,
            _ => start + i as f64 * delta,
        })
        .collect()
}

/// `np.roots([a, b, c])` for `float32` coefficients: the companion matrix
/// is formed in `float32`, its eigenvalues are computed in `float64` and
/// rounded back. `None` when the roots are complex.
pub(super) fn roots_f32(a: f32, b: f32, c: f32) -> Result<Option<Vec<f32>>> {
    let p = [a, b, c];
    let mut q = [0.0_f64; 3];
    if let Some(first) = p.iter().position(|&v| v != 0.0) {
        for k in first..3 {
            q[k] = f64::from(p[k] / p[first]);
        }
    }
    Ok(match roots_quadratic(q[0], q[1], q[2])? {
        Roots::Real(r) => Some(r.iter().map(|&v| v as f32).collect()),
        Roots::Complex(_) => None,
    })
}

/// `np.linalg.lstsq(A, B, rcond=1e-64)[0]` for rows collected in row-major
/// `a`; numpy raises on the 1-D array an empty row list becomes.
///
/// The columns are solved at unit norm. The radial systems (columns 1 to
/// r^4, condition 1e12 to 1e14) otherwise miss their exact least-squares
/// solution by more than 1e-8; numpy, unscaled, misses it by up to 1e-5.
/// A rank-deficient system gets the minimum-norm solution of the scaled
/// columns, not numpy's.
pub(super) fn solve_rows(a: Vec<f64>, b: Vec<f64>, cols: usize) -> Result<Array1<f64>> {
    if b.is_empty() {
        return Err(Error::Numerical(
            "no usable point to build the least-squares system".into(),
        ));
    }
    let mut a =
        Array2::from_shape_vec((b.len(), cols), a).map_err(|e| Error::Numerical(e.to_string()))?;
    let norms: Vec<f64> = a
        .columns()
        .into_iter()
        .map(|c| c.iter().map(|v| v * v).sum::<f64>().sqrt())
        .map(|n| if n > 0.0 { n } else { 1.0 })
        .collect();
    for (mut c, n) in a.columns_mut().into_iter().zip(&norms) {
        c.mapv_inplace(|v| v / n);
    }
    let mut x = lstsq(a.view(), Array1::from(b).view(), 1e-64)?;
    for (v, n) in x.iter_mut().zip(&norms) {
        *v /= n;
    }
    Ok(x)
}

/// Values of a `float32` grid as an `f64` point set.
pub(super) fn widen(lines: &[Array2<f32>]) -> Vec<Array2<f64>> {
    lines.iter().map(|l| l.mapv(f64::from)).collect()
}
