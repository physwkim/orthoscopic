//! Spline interpolation: `map_coordinates`, `zoom`, `rotate`
//! (scipy `ni_interpolation.c` / `ni_splines.c`).

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use super::Sample;
use crate::{Error, Result};

/// Boundary mode of the interpolation routines, named as in scipy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// `d c b a | a b c d | d c b a`
    Reflect,
    /// `a a a a | a b c d | d d d d`
    Nearest,
    /// Zero outside the input.
    Constant,
    /// `d c b | a b c d | c b a`
    Mirror,
    /// scipy's legacy `wrap`: period `len - 1`, not `len`.
    Wrap,
    /// `a b c d | a b c d | a b c d`, period `len`.
    GridWrap,
    /// Zero outside the input, and interpolated towards it: a sample less
    /// than one spline support outside the edge is not yet zero.
    GridConstant,
}

/// scipy pads by this much before prefiltering in `nearest` and
/// `grid-constant` modes, which have no exact boundary condition for the
/// spline filter.
const NPAD: usize = 12;

const MAX_ORDER: usize = 5;

/// `map_coordinate`: fold a coordinate outside `[0, len - 1]` back in;
/// `-1` marks the constant region.
fn map_coordinate(mut x: f64, len: usize, mode: Mode) -> f64 {
    let n = len as f64;
    if x < 0.0 {
        match mode {
            Mode::Mirror => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    let sz2 = 2.0 * n - 2.0;
                    x += sz2 * (-x / sz2).trunc();
                    x = if x <= 1.0 - n { x + sz2 } else { -x };
                }
            }
            Mode::Reflect => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    let sz2 = 2.0 * n;
                    if x < -sz2 {
                        x += sz2 * (-x / sz2).trunc();
                    }
                    // The 1e-15 keeps `-x - 1` from landing on -1.
                    x = if x < -n {
                        x + sz2
                    } else {
                        (if x > -1e-15 { 1e-15 } else { -x }) - 1.0
                    };
                }
            }
            Mode::Wrap => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    let sz = n - 1.0;
                    x += sz * ((-x / sz).trunc() + 1.0);
                }
            }
            Mode::GridWrap => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    // Lands in `(-1, len - 1]`, so `-1` stays free as the
                    // constant marker.
                    x += n * ((-(x + 1.0) / n).trunc() + 1.0);
                }
            }
            Mode::Nearest => x = 0.0,
            Mode::Constant | Mode::GridConstant => x = -1.0,
        }
    } else if x > n - 1.0 {
        match mode {
            Mode::Mirror => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    let sz2 = 2.0 * n - 2.0;
                    x -= sz2 * (x / sz2).trunc();
                    if x >= n {
                        x = sz2 - x;
                    }
                }
            }
            Mode::Reflect => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    let sz2 = 2.0 * n;
                    x -= sz2 * (x / sz2).trunc();
                    if x >= n {
                        x = sz2 - x - 1.0;
                    }
                }
            }
            Mode::Wrap => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    let sz = n - 1.0;
                    x -= sz * (x / sz).trunc();
                }
            }
            Mode::GridWrap => {
                if len <= 1 {
                    x = 0.0;
                } else {
                    x -= n * (x / n).trunc();
                }
            }
            Mode::Nearest => x = n - 1.0,
            Mode::Constant | Mode::GridConstant => x = -1.0,
        }
    }
    x
}

/// Boundary used for the spline support and the prefilter: modes without an
/// analytic prefilter fall back to mirror.
fn spline_mode(mode: Mode) -> Mode {
    match mode {
        Mode::Constant | Mode::Wrap => Mode::Mirror,
        other => other,
    }
}

/// `get_spline_interpolation_weights`.
fn spline_weights(x: f64, order: usize, w: &mut [f64; MAX_ORDER + 1]) {
    let x = x - if order & 1 == 1 {
        x.floor()
    } else {
        (x + 0.5).floor()
    };
    let mut y = x;
    let mut z = 1.0 - x;
    match order {
        1 => w[0] = 1.0 - x,
        2 => {
            w[1] = 0.75 - x * x;
            y = 0.5 - x;
            w[0] = 0.5 * y * y;
        }
        3 => {
            w[1] = (y * y * (y - 2.0) * 3.0 + 4.0) / 6.0;
            w[2] = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0;
            w[0] = z * z * z / 6.0;
        }
        4 => {
            let mut t = x * x;
            w[2] = t * (t * 0.25 - 0.625) + 115.0 / 192.0;
            y = 1.0 + x;
            w[1] = y * (y * (y * (5.0 - y) / 6.0 - 1.25) + 5.0 / 24.0) + 55.0 / 96.0;
            w[3] = z * (z * (z * (5.0 - z) / 6.0 - 1.25) + 5.0 / 24.0) + 55.0 / 96.0;
            y = 0.5 - x;
            t = y * y;
            w[0] = t * t / 24.0;
        }
        5 => {
            let mut t = y * y;
            w[2] = t * (t * (0.25 - y / 12.0) - 0.5) + 0.55;
            t = z * z;
            w[3] = t * (t * (0.25 - z / 12.0) - 0.5) + 0.55;
            y += 1.0;
            w[1] = y * (y * (y * (y * (y / 24.0 - 0.375) + 1.25) - 1.75) + 0.625) + 0.425;
            z += 1.0;
            w[4] = z * (z * (z * (z * (z / 24.0 - 0.375) + 1.25) - 1.75) + 0.625) + 0.425;
            y = 1.0 - x;
            t = y * y;
            w[0] = y * t * t / 120.0;
        }
        _ => {}
    }
    // The weights sum to one; the last is the remainder.
    let mut last = 1.0;
    for wi in &w[..order] {
        last -= wi;
    }
    w[order] = last;
}

fn filter_poles(order: usize) -> &'static [f64] {
    match order {
        2 => &[-0.171_572_875_253_809_9],
        3 => &[-0.267_949_192_431_122_7],
        4 => &[-0.361_341_225_900_220_16, -0.013_725_429_297_339_121],
        5 => &[-0.430_575_347_099_973_8, -0.043_096_288_203_264_65],
        _ => &[],
    }
}

/// Boundary condition of the spline prefilter.
#[derive(Clone, Copy)]
enum Boundary {
    Mirror,
    Reflect,
    Periodic,
}

impl Boundary {
    /// `grid-constant` is filtered as mirror, on an input zero-padded far
    /// enough that the boundary no longer matters.
    fn of(mode: Mode) -> Self {
        match mode {
            Mode::Nearest | Mode::Reflect => Self::Reflect,
            Mode::GridWrap => Self::Periodic,
            Mode::Constant | Mode::Mirror | Mode::Wrap | Mode::GridConstant => Self::Mirror,
        }
    }
}

/// `apply_filter`: in-place B-spline prefilter of one line.
fn spline_filter_line(c: &mut [f64], poles: &[f64], mode: Mode) {
    let n = c.len();
    if n <= 1 {
        return;
    }
    let boundary = Boundary::of(mode);
    let gain: f64 = poles.iter().map(|&z| (1.0 - z) * (1.0 - 1.0 / z)).product();
    for v in c.iter_mut() {
        *v *= gain;
    }
    for &z in poles {
        // Causal initialisation.
        match boundary {
            Boundary::Reflect => {
                let z_n = z.powf(n as f64);
                let c0 = c[0];
                let mut z_i = z;
                c[0] += z_n * c[n - 1];
                for i in 1..n {
                    c[0] += z_i * (c[i] + z_n * c[n - 1 - i]);
                    z_i *= z;
                }
                c[0] *= z / (1.0 - z_n * z_n);
                c[0] += c0;
            }
            Boundary::Mirror => {
                let z_n_1 = z.powf((n - 1) as f64);
                let mut z_i = z;
                c[0] += z_n_1 * c[n - 1];
                for i in 1..n - 1 {
                    c[0] += z_i * (c[i] + z_n_1 * c[n - 1 - i]);
                    z_i *= z;
                }
                c[0] /= 1.0 - z_n_1 * z_n_1;
            }
            Boundary::Periodic => {
                let mut z_i = z;
                for i in 1..n {
                    c[0] += z_i * c[n - i];
                    z_i *= z;
                }
                c[0] /= 1.0 - z_i;
            }
        }
        for i in 1..n {
            c[i] += z * c[i - 1];
        }
        // Anticausal initialisation.
        match boundary {
            Boundary::Reflect => c[n - 1] *= z / (z - 1.0),
            Boundary::Mirror => c[n - 1] = (z * c[n - 2] + c[n - 1]) * z / (z * z - 1.0),
            Boundary::Periodic => {
                let mut z_i = z;
                for i in 0..n - 1 {
                    c[n - 1] += z_i * c[i];
                    z_i *= z;
                }
                c[n - 1] *= z / (z_i - 1.0);
            }
        }
        for i in (0..n - 1).rev() {
            c[i] = z * (c[i + 1] - c[i]);
        }
    }
}

/// Support of one output sample along one axis: taps `lo..hi` of the
/// `order + 1`. The others lie outside the input in `grid-constant` mode,
/// where they contribute zero.
struct Taps {
    idx: [usize; MAX_ORDER + 1],
    w: [f64; MAX_ORDER + 1],
    lo: usize,
    hi: usize,
}

/// Support and weights at coordinate `x` of an axis of length `len` (which
/// includes `npad` on each side); `None` in the constant region.
#[inline]
fn taps(x: f64, len: usize, order: usize, mode: Mode, npad: usize) -> Option<Taps> {
    let mut cc = x + npad as f64;
    match mode {
        Mode::Nearest => {}
        Mode::GridConstant => {
            if cc.is_nan() {
                return None;
            }
        }
        _ => {
            cc = map_coordinate(cc, len, mode);
            if cc.is_nan() || cc <= -1.0 {
                return None;
            }
        }
    }
    let base = if order & 1 == 1 {
        cc.floor()
    } else {
        (cc + 0.5).floor()
    };
    // Far outside in `nearest` mode every tap clamps to the same edge sample.
    let start = base.clamp(-1e15, 1e15) as i64 - (order / 2) as i64;
    let mut t = Taps {
        idx: [0; MAX_ORDER + 1],
        w: [1.0; MAX_ORDER + 1],
        lo: 0,
        hi: order + 1,
    };
    if mode == Mode::GridConstant {
        let lo = start.max(0);
        let hi = (start + order as i64 + 1).min(len as i64);
        if lo >= hi {
            return None;
        }
        t.lo = (lo - start) as usize;
        t.hi = (hi - start) as usize;
        for l in t.lo..t.hi {
            t.idx[l] = (start + l as i64) as usize;
        }
    } else if start < 0 || start + order as i64 >= len as i64 {
        let sm = spline_mode(mode);
        for (l, idx) in t.idx[..=order].iter_mut().enumerate() {
            *idx = map_coordinate((start + l as i64) as f64, len, sm) as usize;
        }
    } else {
        for (l, idx) in t.idx[..=order].iter_mut().enumerate() {
            *idx = start as usize + l;
        }
    }
    if order > 0 {
        spline_weights(cc, order, &mut t.w);
    }
    Some(t)
}

/// Spline coefficients (or raw samples for orders 0 and 1) in row-major
/// order, with `npad` extra samples on every side.
struct Grid<'a, T> {
    data: &'a [T],
    rows: usize,
    cols: usize,
    npad: usize,
}

impl<T: Sample> Grid<'_, T> {
    /// The interpolated value in double precision, before it is rounded to
    /// the dtype of the output.
    #[inline]
    fn sample(&self, y: f64, x: f64, order: usize, mode: Mode) -> f64 {
        let (Some(ty), Some(tx)) = (
            taps(y, self.rows, order, mode, self.npad),
            taps(x, self.cols, order, mode, self.npad),
        ) else {
            return 0.0;
        };
        let mut t = 0.0;
        for (&i, &wy) in ty.idx[ty.lo..ty.hi].iter().zip(&ty.w[ty.lo..ty.hi]) {
            let row = &self.data[i * self.cols..(i + 1) * self.cols];
            for (&j, &wx) in tx.idx[tx.lo..tx.hi].iter().zip(&tx.w[tx.lo..tx.hi]) {
                let c = row[j].to_f64();
                t += if order > 0 { c * wy * wx } else { c };
            }
        }
        t
    }
}

/// Prefiltered coefficients of `input` in double precision, padded by the
/// returned amount when the mode needs it: with the edge sample for
/// `nearest`, with zeros for `grid-constant`.
fn spline_coefficients<T: Sample>(
    input: ArrayView2<T>,
    order: usize,
    mode: Mode,
) -> (Vec<f64>, usize, usize, usize) {
    let npad = match mode {
        Mode::Nearest | Mode::GridConstant => NPAD,
        _ => 0,
    };
    let (h, w) = input.dim();
    let (rows, cols) = (h + 2 * npad, w + 2 * npad);
    let mut data = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let sr = r.saturating_sub(npad).min(h - 1);
        for c in 0..cols {
            let sc = c.saturating_sub(npad).min(w - 1);
            let outside = (r, c) != (sr + npad, sc + npad);
            data.push(if outside && mode == Mode::GridConstant {
                0.0
            } else {
                input[[sr, sc]].to_f64()
            });
        }
    }
    let poles = filter_poles(order);
    let mut line = vec![0.0; rows];
    for c in 0..cols {
        for (r, v) in line.iter_mut().enumerate() {
            *v = data[r * cols + c];
        }
        spline_filter_line(&mut line, poles, mode);
        for (r, v) in line.iter().enumerate() {
            data[r * cols + c] = *v;
        }
    }
    for row in data.chunks_exact_mut(cols) {
        spline_filter_line(row, poles, mode);
    }
    (data, rows, cols, npad)
}

/// `scipy.ndimage.map_coordinates(input, (ys, xs), order=order, mode=mode)`
/// with the default prefilter and `cval=0`; one output per `(ys[k], xs[k])`.
pub fn map_coordinates<T: Sample>(
    input: ArrayView2<T>,
    ys: &[f64],
    xs: &[f64],
    order: usize,
    mode: Mode,
) -> Result<Vec<T>> {
    if order > MAX_ORDER {
        return Err(Error::InvalidParam(format!(
            "spline order {order} not in 0..=5"
        )));
    }
    if ys.len() != xs.len() {
        return Err(Error::InvalidParam(format!(
            "coordinate lengths differ: {} rows, {} columns",
            ys.len(),
            xs.len()
        )));
    }
    let (h, w) = input.dim();
    if h == 0 || w == 0 {
        return Err(Error::InvalidParam("empty input".into()));
    }
    let coords = ys.iter().zip(xs);
    if order <= 1 {
        let owned;
        let data = match input.as_slice() {
            Some(s) => s,
            None => {
                owned = input.iter().copied().collect::<Vec<T>>();
                &owned
            }
        };
        let grid = Grid {
            data,
            rows: h,
            cols: w,
            npad: 0,
        };
        Ok(coords
            .map(|(&y, &x)| T::from_f64(grid.sample(y, x, order, mode)))
            .collect())
    } else {
        let (data, rows, cols, npad) = spline_coefficients(input, order, mode);
        let grid = Grid {
            data: &data,
            rows,
            cols,
            npad,
        };
        Ok(coords
            .map(|(&y, &x)| T::from_f64(grid.sample(y, x, order, mode)))
            .collect())
    }
}

/// `scipy.ndimage.zoom(data, factor, mode='nearest')` on a 1-D array:
/// cubic, `grid_mode=False`, so the end samples map onto each other and the
/// step is `(n - 1) / (n_out - 1)`, not `1 / factor`.
pub fn zoom(data: ArrayView1<f64>, factor: f64) -> Result<Array1<f64>> {
    const ORDER: usize = 3;
    let n = data.len();
    if n == 0 {
        return Err(Error::InvalidParam("empty input".into()));
    }
    let n_out = (n as f64 * factor).round_ties_even();
    if n_out.is_nan() || n_out < 1.0 {
        return Err(Error::InvalidParam(format!(
            "zoom factor {factor} gives an empty output"
        )));
    }
    let n_out = n_out as usize;
    let len = n + 2 * NPAD;
    let mut coef: Vec<f64> = (0..len)
        .map(|i| data[i.saturating_sub(NPAD).min(n - 1)])
        .collect();
    spline_filter_line(&mut coef, filter_poles(ORDER), Mode::Nearest);
    let step = if n_out > 1 {
        (n - 1) as f64 / (n_out - 1) as f64
    } else {
        1.0
    };
    Ok(Array1::from_shape_fn(n_out, |k| {
        match taps(k as f64 * step, len, ORDER, Mode::Nearest, NPAD) {
            Some(t) => t.idx[..=ORDER]
                .iter()
                .zip(&t.w)
                .fold(0.0, |acc, (&i, &w)| acc + coef[i] * w),
            None => 0.0,
        }
    }))
}

/// Sine and cosine of an angle in degrees, exact at multiples of 90 as
/// scipy's `sindg` / `cosdg` are.
fn sin_cos_deg(angle: f64) -> (f64, f64) {
    let r = angle % 360.0;
    let quadrant = (r / 90.0).round();
    let (s, c) = (r - 90.0 * quadrant).to_radians().sin_cos();
    match (quadrant as i64).rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// `scipy.ndimage.rotate(input, angle, reshape=False)`: cubic, zero outside
/// the input, rotation about the array centre, angle in degrees.
pub fn rotate(input: ArrayView2<f32>, angle: f64) -> Result<Array2<f32>> {
    let (h, w) = input.dim();
    let (s, c) = sin_cos_deg(angle);
    let (cy, cx) = ((h as f64 - 1.0) / 2.0, (w as f64 - 1.0) / 2.0);
    let off_y = cy - (c * cy + s * cx);
    let off_x = cx - (-s * cy + c * cx);
    let mut ys = Vec::with_capacity(h * w);
    let mut xs = Vec::with_capacity(h * w);
    for r in 0..h {
        for q in 0..w {
            let (r, q) = (r as f64, q as f64);
            ys.push(r * c + q * s + off_y);
            xs.push(r * -s + q * c + off_x);
        }
    }
    let out = map_coordinates(input, &ys, &xs, 3, Mode::Constant)?;
    Array2::from_shape_vec((h, w), out).map_err(|e| Error::Numerical(e.to_string()))
}
