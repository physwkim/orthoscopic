//! `gaussian_filter`, `gaussian_filter1d`, `median_filter`
//! (scipy `_filters.py` / `ni_filters.c`).

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use super::Sample;
use crate::{Error, Result};

/// Boundary extension of the filters, named as in scipy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extend {
    /// `d c b a | a b c d | d c b a`
    Reflect,
    /// `a a a a | a b c d | d d d d`
    Nearest,
}

/// Source index of position `i` of an extended line of length `n >= 1`.
fn extend_index(i: isize, n: usize, mode: Extend) -> usize {
    let n = n as isize;
    let j = match mode {
        Extend::Nearest => i.clamp(0, n - 1),
        Extend::Reflect => {
            let m = i.rem_euclid(2 * n);
            if m < n {
                m
            } else {
                2 * n - 1 - m
            }
        }
    };
    j as usize
}

/// Kernel of `_gaussian_kernel1d` with `truncate=4.0`, or `None` when scipy
/// skips the axis (`sigma <= 1e-15`).
fn gaussian_kernel(sigma: f64) -> Result<Option<Vec<f64>>> {
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(Error::InvalidParam(format!(
            "sigma {sigma} is not a finite non-negative number"
        )));
    }
    if sigma <= 1e-15 {
        return Ok(None);
    }
    let radius = (4.0 * sigma + 0.5) as isize;
    let mut k: Vec<f64> = (-radius..=radius)
        .map(|x| (-0.5 / (sigma * sigma) * (x * x) as f64).exp())
        .collect();
    let sum: f64 = k.iter().sum();
    for v in &mut k {
        *v /= sum;
    }
    Ok(Some(k))
}

/// Correlates one line with a symmetric kernel, in `NI_Correlate1D`'s
/// summation order. `ext` is scratch for the extended line.
fn correlate_line(line: &[f64], kernel: &[f64], mode: Extend, ext: &mut Vec<f64>, out: &mut [f64]) {
    let n = line.len();
    let r = kernel.len() / 2;
    ext.clear();
    ext.extend((0..n + 2 * r).map(|i| line[extend_index(i as isize - r as isize, n, mode)]));
    for (l, o) in out.iter_mut().enumerate() {
        let c = l + r;
        let mut acc = ext[c] * kernel[r];
        for j in (1..=r).rev() {
            acc += (ext[c - j] + ext[c + j]) * kernel[r - j];
        }
        *o = acc;
    }
}

/// `scipy.ndimage.gaussian_filter1d(data, sigma, mode=mode)`, which is also
/// `gaussian_filter` on a 1-D array. `sigma <= 1e-15` returns the input.
pub fn gaussian_filter1d(data: ArrayView1<f64>, sigma: f64, mode: Extend) -> Result<Array1<f64>> {
    let Some(kernel) = gaussian_kernel(sigma)? else {
        return Ok(data.to_owned());
    };
    let line = data.to_vec();
    let mut out = vec![0.0; line.len()];
    if !line.is_empty() {
        correlate_line(&line, &kernel, mode, &mut Vec::new(), &mut out);
    }
    Ok(Array1::from_vec(out))
}

/// `scipy.ndimage.gaussian_filter(mat, sigma, mode=mode)`. As in scipy the
/// result of the row-axis pass is rounded to the sample type before the
/// column-axis pass.
pub fn gaussian_filter<T: Sample>(
    mat: ArrayView2<T>,
    sigma: f64,
    mode: Extend,
) -> Result<Array2<T>> {
    let mut out = mat.to_owned();
    let Some(kernel) = gaussian_kernel(sigma)? else {
        return Ok(out);
    };
    let (h, w) = mat.dim();
    if h == 0 || w == 0 {
        return Ok(out);
    }
    let mut ext = Vec::new();
    let mut line = vec![0.0; h];
    let mut res = vec![0.0; h];
    for c in 0..w {
        for (v, &m) in line.iter_mut().zip(out.column(c)) {
            *v = m.to_f64();
        }
        correlate_line(&line, &kernel, mode, &mut ext, &mut res);
        for (o, &v) in out.column_mut(c).iter_mut().zip(&res) {
            *o = T::from_f64(v);
        }
    }
    line.resize(w, 0.0);
    res.resize(w, 0.0);
    for mut row in out.rows_mut() {
        for (v, &m) in line.iter_mut().zip(row.iter()) {
            *v = m.to_f64();
        }
        correlate_line(&line, &kernel, mode, &mut ext, &mut res);
        for (o, &v) in row.iter_mut().zip(&res) {
            *o = T::from_f64(v);
        }
    }
    Ok(out)
}

/// `scipy.ndimage.median_filter(mat, size, mode='reflect')` with
/// `size = (rows, cols)`. An even size is centred at `size / 2`, so the
/// window reaches one sample further back than forward, and the "median" of
/// an even count is the upper of the two middle values.
pub fn median_filter(mat: ArrayView2<f32>, size: (usize, usize)) -> Result<Array2<f32>> {
    let (sh, sw) = size;
    if sh == 0 || sw == 0 {
        return Err(Error::InvalidParam(format!(
            "median filter size {size:?} has a zero"
        )));
    }
    let (h, w) = mat.dim();
    if h == 0 || w == 0 {
        return Ok(mat.to_owned());
    }
    let (ph, pw) = (h + sh - 1, w + sw - 1);
    let rmap: Vec<usize> = (0..ph)
        .map(|i| extend_index(i as isize - (sh / 2) as isize, h, Extend::Reflect))
        .collect();
    let cmap: Vec<usize> = (0..pw)
        .map(|j| extend_index(j as isize - (sw / 2) as isize, w, Extend::Reflect))
        .collect();
    let mut padded = Vec::with_capacity(ph * pw);
    for &r in &rmap {
        padded.extend(cmap.iter().map(|&c| mat[[r, c]]));
    }
    let rank = sh * sw / 2;
    let mut window = vec![0.0f32; sh * sw];
    Ok(Array2::from_shape_fn((h, w), |(r, c)| {
        for (dr, dst) in window.chunks_exact_mut(sw).enumerate() {
            let at = (r + dr) * pw + c;
            dst.copy_from_slice(&padded[at..at + sw]);
        }
        *window.select_nth_unstable_by(rank, f32::total_cmp).1
    }))
}
