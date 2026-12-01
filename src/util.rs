//! Test patterns, point mapping and colour unwarping
//! (`discorpy.util.utility`). The OpenCV functions of that module are not
//! ported.

use ndarray::{s, Array2, Array3, ArrayView3, Axis};

use crate::ndi::{self, Mode, PadMode};
use crate::post::{factor_power, CoordMap};
use crate::proc::{transform_coef_backward_and_forward, Mapping};
use crate::{Error, Result};

/// `np.clip(size, 1, min(height, width) // 8)`: the upper bound wins, so an
/// image under 8 pixels gives 0.
fn clip_size(size: usize, height: usize, width: usize) -> usize {
    size.max(1).min(height.min(width) / 8)
}

/// `range(start, stop, step)` with a stop that may be negative.
fn arange(start: usize, stop: isize, step: usize) -> Result<Vec<usize>> {
    if step == 0 {
        return Err(Error::InvalidParam("the distance must not be zero".into()));
    }
    Ok((start..stop.max(0) as usize).step_by(step).collect())
}

/// Square mask that is 1 inside the circle of diameter `ratio * width`
/// centred on `width // 2` (`make_circle_mask`).
pub fn make_circle_mask(width: usize, ratio: f64) -> Array2<f32> {
    let center = (width / 2) as f64;
    let radius = ratio * center;
    Array2::from_shape_fn((width, width), |(i, j)| {
        let (y, x) = (i as f64 - center, j as f64 - center);
        if x * x + y * y <= radius * radius {
            1.0
        } else {
            0.0
        }
    })
}

/// Parameters of [`make_dot_pattern`]; the default is discorpy's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DotPattern {
    pub height: usize,
    pub width: usize,
    pub dot_distance: usize,
    pub dot_size: usize,
    /// Blank border, `(vertical, horizontal)`.
    pub margin: (usize, usize),
}

impl Default for DotPattern {
    fn default() -> Self {
        Self {
            height: 1800,
            width: 2000,
            dot_distance: 90,
            dot_size: 15,
            margin: (150, 150),
        }
    }
}

/// Dark dots on a white background (`make_dot_pattern`). `dot_size` is
/// clipped to `1..=min(height, width) / 8`.
pub fn make_dot_pattern(opt: &DotPattern) -> Result<Array2<f32>> {
    let DotPattern {
        height,
        width,
        dot_distance,
        dot_size,
        margin: (marg_ver, marg_hor),
    } = *opt;
    let dot_size = clip_size(dot_size, height, width);
    if dot_distance < dot_size {
        return Err(Error::InvalidParam(
            "Dot size must be smaller than the dot-distance!!!".into(),
        ));
    }
    let half_dot = dot_size / 2 + 1;
    let mask = make_circle_mask(dot_size, 1.0);
    let rows = arange(
        marg_ver + half_dot,
        height as isize - (marg_ver + half_dot) as isize,
        dot_distance,
    )?;
    let cols = arange(
        marg_hor + half_dot,
        width as isize - (marg_hor + half_dot) as isize,
        dot_distance,
    )?;
    let mut mat = Array2::<f32>::zeros((height, width));
    for &i in &rows {
        for &j in &cols {
            mat[[i, j]] = 1.0;
        }
    }
    let dots = ndi::binary_dilation(mat.view(), mask.view())?;
    Ok(dots.mapv(|d| if d { 0.0 } else { 1.0 }))
}

/// Parameters of [`make_line_pattern`]; the default is discorpy's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LinePattern {
    pub height: usize,
    pub width: usize,
    pub line_distance: usize,
    pub line_size: usize,
    /// Blank border, `(vertical, horizontal)`.
    pub margin: (usize, usize),
}

impl Default for LinePattern {
    fn default() -> Self {
        Self {
            height: 1800,
            width: 2000,
            line_distance: 90,
            line_size: 7,
            margin: (100, 100),
        }
    }
}

/// Dark grid lines on a white background (`make_line_pattern`). The grid
/// needs a line in each direction when it has one in either, as in discorpy.
pub fn make_line_pattern(opt: &LinePattern) -> Result<Array2<f32>> {
    let LinePattern {
        height,
        width,
        line_distance,
        line_size,
        margin: (marg_ver, marg_hor),
    } = *opt;
    let line_size = clip_size(line_size, height, width);
    let stop = |len: usize, marg: usize| len as isize - (marg + line_size) as isize;
    let list_i = arange(marg_ver, stop(height, marg_ver), line_distance)?;
    let list_j = arange(marg_hor, stop(width, marg_hor), line_distance)?;
    let mut mat = Array2::<f32>::ones((height, width));
    let (Some(&i0), Some(&i1), Some(&j0), Some(&j1)) =
        (list_i.first(), list_i.last(), list_j.first(), list_j.last())
    else {
        if list_i.is_empty() && list_j.is_empty() {
            return Ok(mat);
        }
        return Err(Error::InvalidParam(
            "the margins leave room for lines in one direction only".into(),
        ));
    };
    for &i in &list_i {
        mat.slice_mut(s![i..i + line_size, j0..j1 + line_size])
            .fill(0.0);
    }
    for &j in &list_j {
        mat.slice_mut(s![i0..i1 + line_size, j..j + line_size])
            .fill(0.0);
    }
    Ok(mat)
}

/// Parameters of [`make_chessboard`]; the default is discorpy's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Chessboard {
    pub height: usize,
    pub width: usize,
    /// Side of a cell.
    pub size: usize,
    pub margin: usize,
    /// Grey level of the border, 0 black to 1 white.
    pub margin_grayscale: f64,
}

impl Default for Chessboard {
    fn default() -> Self {
        Self {
            height: 1800,
            width: 2000,
            size: 100,
            margin: 100,
            margin_grayscale: 0.95,
        }
    }
}

/// Chessboard on a grey border (`make_chessboard`). The first cell starts at
/// `size + margin` and is white.
pub fn make_chessboard(opt: &Chessboard) -> Result<Array2<f32>> {
    let Chessboard {
        height,
        width,
        size,
        margin,
        margin_grayscale,
    } = *opt;
    let stop = |len: usize| len as isize - (margin + size) as isize;
    let list_i = arange(size + margin, stop(height), size)?;
    let list_j = arange(size + margin, stop(width), size)?;
    let mut mat = Array2::from_elem((height, width), margin_grayscale as f32);
    for (num, &i) in list_i.iter().enumerate() {
        for (num1, &j) in list_j.iter().enumerate() {
            let cell = if (num + num1) % 2 == 0 { 1.0 } else { 0.0 };
            mat.slice_mut(s![i..i + size, j..j + size]).fill(cell);
        }
    }
    Ok(mat)
}

/// `output_order` of [`find_point_to_point`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OutputOrder {
    /// `[x, y]`, discorpy's default.
    #[default]
    Xy,
    /// `[y, x]`.
    Yx,
}

/// Image of the point `[row, col]` under a radial model: the undistorted
/// point for a forward model, the distorted one for a backward model
/// (`find_point_to_point`).
pub fn find_point_to_point(
    point: [f64; 2],
    xcenter: f64,
    ycenter: f64,
    list_fact: &[f64],
    output_order: OutputOrder,
) -> [f64; 2] {
    let (xi, yi) = (point[1] - xcenter, point[0] - ycenter);
    let ri = (xi * xi + yi * yi).sqrt();
    let factor = factor_power(list_fact, ri);
    let (xo, yo) = (xcenter + factor * xi, ycenter + factor * yi);
    match output_order {
        OutputOrder::Xy => [xo, yo],
        OutputOrder::Yx => [yo, xo],
    }
}

/// `pad` of [`unwarp_color_image_backward`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Pad {
    /// `pad=False`: the output keeps the input shape.
    #[default]
    None,
    /// `pad=True`: as much as the corners of the unwarped image need.
    Auto,
    /// The same width on every side.
    All(usize),
    Sides {
        top: usize,
        bottom: usize,
        left: usize,
        right: usize,
    },
}

/// `np.linspace(0, stop, num)`.
fn linspace(stop: f64, num: usize) -> Vec<f64> {
    let step = stop / (num - 1) as f64;
    let mut out: Vec<f64> = (0..num).map(|i| i as f64 * step).collect();
    out[num - 1] = stop;
    out
}

/// `int(value)` of a pad width.
fn pad_int(value: f64) -> Result<usize> {
    if !value.is_finite() {
        return Err(Error::InvalidParam(
            "the model maps an image corner to a non-finite point".into(),
        ));
    }
    Ok(value as usize)
}

/// `_calc_pad`: `(top, bottom, left, right)` pad widths. `Pad::Auto` inverts
/// the backward model on a 40 x 40 grid and takes the overshoot of the four
/// image corners, truncated.
fn calc_pad(
    pad: Pad,
    height: usize,
    width: usize,
    xcenter: f64,
    ycenter: f64,
    list_fact: &[f64],
) -> Result<(usize, usize, usize, usize)> {
    let (mut t_pad, mut b_pad, mut l_pad, mut r_pad) = (0, 0, 0, 0);
    match pad {
        Pad::None => {}
        Pad::All(p) => (t_pad, b_pad, l_pad, r_pad) = (p, p, p, p),
        Pad::Sides {
            top,
            bottom,
            left,
            right,
        } => (t_pad, b_pad, l_pad, r_pad) = (top, bottom, left, right),
        Pad::Auto => {
            let (ys, xs) = (linspace(height as f64, 40), linspace(width as f64, 40));
            let ref_points = Array2::from_shape_fn((ys.len() * xs.len(), 2), |(k, c)| {
                if c == 0 {
                    ys[k / xs.len()] - ycenter
                } else {
                    xs[k % xs.len()] - xcenter
                }
            });
            let list_tfact = transform_coef_backward_and_forward(
                list_fact,
                Mapping::Backward,
                Some(&ref_points),
            )?
            .to_vec();
            let (h, w) = (height as f64, width as f64);
            let corner = |row: f64, col: f64| {
                find_point_to_point([row, col], xcenter, ycenter, &list_tfact, OutputOrder::Xy)
            };
            let [xu_tl, yu_tl] = corner(0.0, 0.0);
            let [xu_tr, yu_tr] = corner(0.0, w - 1.0);
            let [xu_br, yu_br] = corner(h - 1.0, w - 1.0);
            let [xu_bl, yu_bl] = corner(h - 1.0, 0.0);
            // Python's `min` / `max` keep the first argument unless the
            // second compares strictly beyond it.
            let py_min = |a: f64, b: f64| if b < a { b } else { a };
            let py_max = |a: f64, b: f64| if b > a { b } else { a };
            let l_val = py_min(xu_tl, xu_bl);
            if l_val < 0.0 {
                l_pad = pad_int(-l_val)?;
            }
            let r_val = py_max(xu_tr, xu_br);
            if r_val > w {
                r_pad = pad_int(r_val - w)?;
            }
            let t_val = py_min(yu_tl, yu_tr);
            if t_val < 0.0 {
                t_pad = pad_int(-t_val)?;
            }
            let b_val = py_max(yu_bl, yu_br);
            if b_val > h {
                b_pad = pad_int(b_val - h)?;
            }
        }
    }
    Ok((t_pad, b_pad, l_pad, r_pad))
}

/// Keyword parameters of [`unwarp_color_image_backward`]; the default is
/// discorpy's (`order = 1`, `Mode::Reflect`, no pad, `PadMode::Constant`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnwarpColorOptions {
    pub order: usize,
    pub mode: Mode,
    pub pad: Pad,
    pub pad_mode: PadMode,
}

impl Default for UnwarpColorOptions {
    fn default() -> Self {
        Self {
            order: 1,
            mode: Mode::Reflect,
            pad: Pad::None,
            pad_mode: PadMode::Constant,
        }
    }
}

/// Unwarp a `[row, col, channel]` image with a backward model, optionally
/// padded first so the unwarped image keeps the whole field of view
/// (`unwarp_color_image_backward`). The output has the padded shape. A 2-D
/// image goes in as a one-channel stack.
pub fn unwarp_color_image_backward(
    mat: ArrayView3<f32>,
    xcenter: f64,
    ycenter: f64,
    list_fact: &[f64],
    opt: &UnwarpColorOptions,
) -> Result<Array3<f32>> {
    let (height, width, channels) = mat.dim();
    let (t_pad, b_pad, l_pad, r_pad) =
        calc_pad(opt.pad, height, width, xcenter, ycenter, list_fact)?;
    let (height, width) = (height + t_pad + b_pad, width + l_pad + r_pad);
    let map = CoordMap::backward(
        height,
        width,
        xcenter + l_pad as f64,
        ycenter + t_pad as f64,
        list_fact,
    );
    let mut out = Array3::zeros((height, width, channels));
    for (channel, mut dst) in mat.axis_iter(Axis(2)).zip(out.axis_iter_mut(Axis(2))) {
        let padded = ndi::pad(channel, [(t_pad, b_pad), (l_pad, r_pad)], opt.pad_mode)?;
        dst.assign(&map.apply(padded.view(), opt.order, opt.mode)?);
    }
    Ok(out)
}
