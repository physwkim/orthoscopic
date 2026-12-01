//! The numpy / fftpack array routines discorpy calls next to ndimage:
//! `np.pad`, `np.gradient`, `fft2`, `ifft2`.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rustfft::FftPlanner;

pub use rustfft::num_complex::Complex64;

use super::Sample;
use crate::num;
use crate::{Error, Result};

/// `mode` of `numpy.pad`, with numpy's defaults for each (`constant_values=0`,
/// `end_values=0`, statistics over the whole axis).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PadMode {
    /// Zeros.
    Constant,
    /// `a a a | a b c d | d d d`
    Edge,
    /// `d c b | a b c d | c b a`
    Reflect,
    /// `c b a | a b c d | d c b`
    Symmetric,
    /// The mean of the axis being padded.
    Mean,
    /// A ramp from the edge value down to 0 one step past the pad.
    LinearRamp,
    /// `b c d | a b c d | a b c`
    Wrap,
    /// The maximum of the axis being padded.
    Maximum,
    /// The minimum of the axis being padded.
    Minimum,
    /// The median of the axis being padded.
    Median,
}

/// Source index for the modes that only copy samples; `None` for the others.
fn pad_source(i: isize, n: usize, mode: PadMode) -> Option<usize> {
    let n = n as isize;
    let j = match mode {
        PadMode::Edge => i.clamp(0, n - 1),
        PadMode::Symmetric => {
            let m = i.rem_euclid(2 * n);
            if m < n {
                m
            } else {
                2 * n - 1 - m
            }
        }
        PadMode::Wrap => i.rem_euclid(n),
        // numpy pads a length-1 axis with its only sample.
        PadMode::Reflect if n == 1 => 0,
        PadMode::Reflect => {
            let m = i.rem_euclid(2 * n - 2);
            if m < n {
                m
            } else {
                2 * n - 2 - m
            }
        }
        PadMode::Constant
        | PadMode::Mean
        | PadMode::LinearRamp
        | PadMode::Maximum
        | PadMode::Minimum
        | PadMode::Median => return None,
    };
    Some(j as usize)
}

/// `np.linspace(0, edge, num, endpoint=False)[k]` in the dtype of `edge`:
/// numpy multiplies by the step unless a step of the same call is zero.
fn ramp<T: Sample>(k: usize, num: usize, edge: T, zero_step: bool) -> T {
    let (k, num) = (T::from_f64(k as f64), T::from_f64(num as f64));
    if zero_step {
        k / num * edge
    } else {
        k * (edge / num)
    }
}

/// `np.max`, `np.min` or `np.median` of a non-empty line; a NaN in it is
/// the result.
fn statistic<T: Sample>(data: &[T], mode: PadMode) -> T {
    if let Some(&nan) = data.iter().find(|v| v.is_nan()) {
        return nan;
    }
    let mut sorted = data.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    match mode {
        PadMode::Maximum => sorted[n - 1],
        PadMode::Minimum => sorted[0],
        _ if n % 2 == 1 => sorted[n / 2],
        _ => (sorted[n / 2 - 1] + sorted[n / 2]) / T::from_f64(2.0),
    }
}

/// Fills the pads of the lines of one axis, whose `n` data samples start at
/// `before`, for the modes that compute values, in the arithmetic numpy
/// uses for the dtype. `pairwise` is false where numpy reduces across the
/// lines of a 2-D array one sample at a time.
fn fill_lines<T: Sample>(
    lines: &mut [Vec<T>],
    before: usize,
    n: usize,
    mode: PadMode,
    pairwise: bool,
) {
    let Some(len) = lines.first().map(Vec::len) else {
        return;
    };
    let after = len - before - n;
    match mode {
        PadMode::Mean => {
            for line in lines {
                let data = &line[before..before + n];
                let sum = if pairwise {
                    num::np_sum(data)
                } else {
                    data[1..].iter().fold(data[0], |acc, &v| acc + v)
                };
                let mean = sum / T::from_f64(n as f64);
                line[..before].fill(mean);
                line[before + n..].fill(mean);
            }
        }
        PadMode::Maximum | PadMode::Minimum | PadMode::Median => {
            for line in lines {
                let stat = statistic(&line[before..before + n], mode);
                line[..before].fill(stat);
                line[before + n..].fill(stat);
            }
        }
        PadMode::LinearRamp => {
            for (num, edge, reversed) in [(before, before, false), (after, before + n - 1, true)] {
                let count = T::from_f64(num as f64);
                let zero_step = lines.iter().any(|l| l[edge] / count == T::ZERO);
                for line in lines.iter_mut() {
                    for k in 0..num {
                        let at = if reversed { len - 1 - k } else { k };
                        line[at] = ramp(k, num, line[edge], zero_step);
                    }
                }
            }
        }
        _ => {}
    }
}

fn check_axis(n: usize, pad: (usize, usize), mode: PadMode) -> Result<()> {
    if n == 0 && mode != PadMode::Constant && pad != (0, 0) {
        return Err(Error::InvalidParam(
            "cannot pad an empty axis except with constant mode".into(),
        ));
    }
    Ok(())
}

/// `numpy.pad(mat, pad_width, mode=mode)` with
/// `pad_width = [(top, bottom), (left, right)]`.
pub fn pad(
    mat: ArrayView2<f32>,
    pad_width: [(usize, usize); 2],
    mode: PadMode,
) -> Result<Array2<f32>> {
    let (h, w) = mat.dim();
    let [(top, bottom), (left, right)] = pad_width;
    check_axis(h, (top, bottom), mode)?;
    check_axis(w, (left, right), mode)?;
    let (oh, ow) = (h + top + bottom, w + left + right);
    if pad_source(0, 1, mode).is_some() {
        let rows: Vec<usize> = (0..oh)
            .filter_map(|i| pad_source(i as isize - top as isize, h, mode))
            .collect();
        let cols: Vec<usize> = (0..ow)
            .filter_map(|j| pad_source(j as isize - left as isize, w, mode))
            .collect();
        return Ok(Array2::from_shape_fn((oh, ow), |(i, j)| {
            mat[[rows[i], cols[j]]]
        }));
    }
    let mut out = Array2::<f32>::zeros((oh, ow));
    for ((r, c), &v) in mat.indexed_iter() {
        out[[r + top, c + left]] = v;
    }
    if mode == PadMode::Constant || h == 0 || w == 0 {
        return Ok(out);
    }
    // numpy pads axis by axis, so the column pads see the padded rows.
    let mut columns: Vec<Vec<f32>> = (left..left + w).map(|c| out.column(c).to_vec()).collect();
    fill_lines(&mut columns, top, h, mode, false);
    for (c, line) in (left..).zip(&columns) {
        out.column_mut(c)
            .iter_mut()
            .zip(line)
            .for_each(|(o, &v)| *o = v);
    }
    let mut rows: Vec<Vec<f32>> = out.rows().into_iter().map(|r| r.to_vec()).collect();
    fill_lines(&mut rows, left, w, mode, true);
    for (mut row, line) in out.rows_mut().into_iter().zip(&rows) {
        row.iter_mut().zip(line).for_each(|(o, &v)| *o = v);
    }
    Ok(out)
}

/// `numpy.pad(data, pad_width, mode=mode)` on a 1-D array with
/// `pad_width = (before, after)`.
pub fn pad1d(
    data: ArrayView1<f64>,
    pad_width: (usize, usize),
    mode: PadMode,
) -> Result<Array1<f64>> {
    let n = data.len();
    let (before, after) = pad_width;
    check_axis(n, pad_width, mode)?;
    let len = n + before + after;
    if pad_source(0, 1, mode).is_some() {
        return Ok((0..len)
            .filter_map(|i| pad_source(i as isize - before as isize, n, mode))
            .map(|i| data[i])
            .collect());
    }
    let mut line = vec![0.0; len];
    for (o, &v) in line[before..].iter_mut().zip(data) {
        *o = v;
    }
    let mut lines = [line];
    if n > 0 {
        fill_lines(&mut lines, before, n, mode, true);
    }
    let [line] = lines;
    Ok(Array1::from_vec(line))
}

/// `numpy.gradient(mat)`: `(d/drow, d/dcol)`, central differences inside and
/// one-sided first differences on the edges, in `f32` as numpy computes them
/// for `float32` input.
pub fn gradient(mat: ArrayView2<f32>) -> Result<(Array2<f32>, Array2<f32>)> {
    let (h, w) = mat.dim();
    if h < 2 || w < 2 {
        return Err(Error::InvalidParam(format!(
            "gradient needs at least 2 samples per axis, got {h}x{w}"
        )));
    }
    let diff = |i: usize, n: usize, at: &dyn Fn(usize) -> f32| {
        if i == 0 {
            at(1) - at(0)
        } else if i == n - 1 {
            at(n - 1) - at(n - 2)
        } else {
            (at(i + 1) - at(i - 1)) / 2.0
        }
    };
    let d_row = Array2::from_shape_fn((h, w), |(r, c)| diff(r, h, &|i| mat[[i, c]]));
    let d_col = Array2::from_shape_fn((h, w), |(r, c)| diff(c, w, &|j| mat[[r, j]]));
    Ok((d_row, d_col))
}

fn transform2(mat: ArrayView2<Complex64>, inverse: bool) -> Array2<Complex64> {
    let (h, w) = mat.dim();
    let mut out = mat.as_standard_layout().into_owned();
    if h == 0 || w == 0 {
        return out;
    }
    let mut planner = FftPlanner::new();
    let plan = |planner: &mut FftPlanner<f64>, n| {
        if inverse {
            planner.plan_fft_inverse(n)
        } else {
            planner.plan_fft_forward(n)
        }
    };
    let row_fft = plan(&mut planner, w);
    let col_fft = plan(&mut planner, h);
    let mut line = vec![Complex64::default(); h.max(w)];
    for mut row in out.rows_mut() {
        for (l, &v) in line.iter_mut().zip(row.iter()) {
            *l = v;
        }
        row_fft.process(&mut line[..w]);
        row.iter_mut().zip(&line).for_each(|(o, &v)| *o = v);
    }
    for mut col in out.columns_mut() {
        for (l, &v) in line.iter_mut().zip(col.iter()) {
            *l = v;
        }
        col_fft.process(&mut line[..h]);
        col.iter_mut().zip(&line).for_each(|(o, &v)| *o = v);
    }
    if inverse {
        let scale = 1.0 / (h * w) as f64;
        out.mapv_inplace(|v| v * scale);
    }
    out
}

/// `scipy.fftpack.fft2`: unnormalised forward 2-D DFT.
pub fn fft2(mat: ArrayView2<Complex64>) -> Array2<Complex64> {
    transform2(mat, false)
}

/// `scipy.fftpack.ifft2`: inverse 2-D DFT, scaled by `1 / (rows * cols)`.
pub fn ifft2(mat: ArrayView2<Complex64>) -> Array2<Complex64> {
    transform2(mat, true)
}
