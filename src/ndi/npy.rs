//! The numpy / fftpack array routines discorpy calls next to ndimage:
//! `np.pad`, `np.gradient`, `fft2`, `ifft2`.

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rustfft::FftPlanner;

pub use rustfft::num_complex::Complex64;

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
        PadMode::Constant | PadMode::Mean | PadMode::LinearRamp => return None,
    };
    Some(j as usize)
}

/// Fills the pads of one line whose `n` data samples start at `before`, for
/// the modes that compute values.
fn fill_line(line: &mut [f64], before: usize, n: usize, mode: PadMode) {
    let after = line.len() - before - n;
    match mode {
        PadMode::Mean => {
            let mean = line[before..before + n].iter().sum::<f64>() / n as f64;
            line[..before].fill(mean);
            line[before + n..].fill(mean);
        }
        PadMode::LinearRamp => {
            let (first, last) = (line[before], line[before + n - 1]);
            for (k, v) in line[..before].iter_mut().enumerate() {
                *v = k as f64 * (first / before as f64);
            }
            for (k, v) in line[before + n..].iter_mut().rev().enumerate() {
                *v = k as f64 * (last / after as f64);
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
    let mut line = vec![0.0; oh];
    for c in left..left + w {
        for (v, &m) in line.iter_mut().zip(out.column(c)) {
            *v = f64::from(m);
        }
        fill_line(&mut line, top, h, mode);
        for (o, &v) in out.column_mut(c).iter_mut().zip(&line) {
            *o = v as f32;
        }
    }
    line.resize(ow, 0.0);
    for mut row in out.rows_mut() {
        for (v, &m) in line.iter_mut().zip(row.iter()) {
            *v = f64::from(m);
        }
        fill_line(&mut line, left, w, mode);
        for (o, &v) in row.iter_mut().zip(&line) {
            *o = v as f32;
        }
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
    if n > 0 {
        fill_line(&mut line, before, n, mode);
    }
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
