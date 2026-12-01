//! Applying and checking a calibrated model (`discorpy.post.postprocessing`).
//!
//! The radial factor is evaluated the way each discorpy call site spells it,
//! because numpy rounds `np.power(r, i)` and `r ** i` differently and sums a
//! flat array differently from a stack of planes.

use ndarray::{s, Array2, Array3, ArrayView2, ArrayView3, Axis};

use crate::ndi::{self, Mode};
use crate::num;
use crate::{Error, Result};

/// `np.sum` of a contiguous 1-D array: numpy's pairwise summation (plain
/// loop below 8 elements, eight accumulators up to 128, halves above).
pub(crate) fn np_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        // numpy starts from -0.0 so that an all-negative-zero sum keeps its sign.
        return a.iter().fold(-0.0, |acc, v| acc + v);
    }
    if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&a[..8]);
        let (blocks, tail) = a[8..].as_chunks::<8>();
        for block in blocks {
            for (acc, v) in r.iter_mut().zip(block) {
                *acc += v;
            }
        }
        let head = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        return tail.iter().fold(head, |acc, v| acc + v);
    }
    let mut half = n / 2;
    half -= half % 8;
    np_sum(&a[..half]) + np_sum(&a[half..])
}

/// `np.clip(x, lo, hi)`, i.e. `minimum(maximum(x, lo), hi)`: NaN stays NaN
/// and `hi` wins when `lo > hi`.
fn np_clip(x: f64, lo: f64, hi: f64) -> f64 {
    let m = if x < lo { lo } else { x };
    if m > hi {
        hi
    } else {
        m
    }
}

/// `ndarray ** i` with a Python int exponent: numpy turns 0, 1 and 2 into
/// ones, a copy and a product, and calls `pow` for the rest.
fn np_ipow(r: f64, i: usize) -> f64 {
    match i {
        0 => 1.0,
        1 => r,
        2 => r * r,
        _ => r.powf(i as f64),
    }
}

/// `np.sum(list_fact * np.power(r, np.arange(len(list_fact))))`, the factor
/// of the point-wise functions.
pub(crate) fn factor_power(list_fact: &[f64], r: f64) -> f64 {
    let terms: Vec<f64> = list_fact
        .iter()
        .enumerate()
        .map(|(i, f)| f * r.powf(i as f64))
        .collect();
    np_sum(&terms)
}

/// `np.sum(np.asarray([f * r ** i for i, f in enumerate(list_fact)]), axis=0)`,
/// the factor of the image functions: the terms are added in order.
fn factor_planes(list_fact: &[f64], r: f64) -> f64 {
    let mut terms = list_fact.iter().enumerate().map(|(i, f)| f * np_ipow(r, i));
    let first = terms.next().unwrap_or(0.0);
    terms.fold(first, |acc, t| acc + t)
}

/// Unwarp lines of points with a forward model (`unwarp_line_forward`).
pub fn unwarp_line_forward(
    list_lines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
    list_fact: &[f64],
) -> Result<Vec<Array2<f64>>> {
    map_lines(list_lines, |y, x| {
        let (xd, yd) = (x - xcenter, y - ycenter);
        let rd = (xd * xd + yd * yd).sqrt();
        let factor = factor_power(list_fact, rd);
        Ok([ycenter + factor * yd, xcenter + factor * xd])
    })
}

/// `_func_diff`, operation by operation as numpy evaluates it on the
/// one-element array scipy hands the objective.
fn func_diff(ru: f64, rd: f64, list_fact: &[f64], terms: &mut [f64]) -> f64 {
    for (i, (t, f)) in terms.iter_mut().zip(list_fact).enumerate() {
        *t = f * np_ipow(ru, i);
    }
    let diff = rd - ru * np_sum(terms);
    diff * diff
}

/// Unwarp lines of points with a backward model (`unwarp_line_backward`):
/// the undistorted radius of each point is found by `num::minimize` started
/// at the distorted radius.
pub fn unwarp_line_backward(
    list_lines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
    list_fact: &[f64],
) -> Result<Vec<Array2<f64>>> {
    let mut terms = vec![0.0; list_fact.len()];
    map_lines(list_lines, |y, x| {
        let (xd, yd) = (x - xcenter, y - ycenter);
        let rd = (xd * xd + yd * yd).sqrt();
        let minimum = num::minimize(|ru| func_diff(ru[0], rd, list_fact, &mut terms), &[rd])?;
        let factor = if rd != 0.0 { minimum.x[0] / rd } else { 0.0 };
        Ok([ycenter + factor * yd, xcenter + factor * xd])
    })
}

/// Apply `f(y, x) -> [y, x]` to every point; columns past the second stay
/// zero, as with `np.zeros_like(line)`.
fn map_lines(
    list_lines: &[Array2<f64>],
    mut f: impl FnMut(f64, f64) -> Result<[f64; 2]>,
) -> Result<Vec<Array2<f64>>> {
    list_lines
        .iter()
        .map(|line| {
            if line.ncols() < 2 {
                return Err(Error::InvalidParam(
                    "a line needs the two columns (y, x)".into(),
                ));
            }
            let mut out = Array2::zeros(line.raw_dim());
            for (p, mut o) in line.outer_iter().zip(out.outer_iter_mut()) {
                let [y, x] = f(p[0], p[1])?;
                o[0] = y;
                o[1] = x;
            }
            Ok(out)
        })
        .collect()
}

/// Source coordinates of every pixel of an output image, computed once and
/// applied to any number of images of that shape.
///
/// The coordinates are held as discorpy passes them to `map_coordinates`:
/// clipped to the image and rounded to `float32`.
#[derive(Debug, Clone, PartialEq)]
pub struct CoordMap {
    height: usize,
    width: usize,
    ys: Vec<f64>,
    xs: Vec<f64>,
}

impl CoordMap {
    /// The map `unwarp_image_backward` builds for a `height × width` image.
    pub fn backward(
        height: usize,
        width: usize,
        xcenter: f64,
        ycenter: f64,
        list_fact: &[f64],
    ) -> Self {
        let (ymax, xmax) = (height as f64 - 1.0, width as f64 - 1.0);
        let mut ys = Vec::with_capacity(height * width);
        let mut xs = Vec::with_capacity(height * width);
        for row in 0..height {
            let yu = row as f64 - ycenter;
            for col in 0..width {
                let xu = col as f64 - xcenter;
                let fact = factor_planes(list_fact, (xu * xu + yu * yu).sqrt());
                xs.push(f64::from(np_clip(xcenter + fact * xu, 0.0, xmax) as f32));
                ys.push(f64::from(np_clip(ycenter + fact * yu, 0.0, ymax) as f32));
            }
        }
        Self {
            height,
            width,
            ys,
            xs,
        }
    }

    /// The map `_generate_perspective_map` builds from the eight
    /// coefficients of a backward homography.
    pub fn perspective(height: usize, width: usize, list_coef: &[f64]) -> Result<Self> {
        let [c1, c2, c3, c4, c5, c6, c7, c8] = perspective_coef(list_coef)?;
        let (ymax, xmax) = (height as f64 - 1.0, width as f64 - 1.0);
        let mut ys = Vec::with_capacity(height * width);
        let mut xs = Vec::with_capacity(height * width);
        for row in 0..height {
            let yu = row as f64;
            for col in 0..width {
                let xu = col as f64;
                let tmp = c7 * xu + c8 * yu + 1.0;
                let xd = (c1 * xu + c2 * yu + c3) / tmp;
                let yd = (c4 * xu + c5 * yu + c6) / tmp;
                xs.push(f64::from(np_clip(xd, 0.0, xmax) as f32));
                ys.push(f64::from(np_clip(yd, 0.0, ymax) as f32));
            }
        }
        Ok(Self {
            height,
            width,
            ys,
            xs,
        })
    }

    /// `(height, width)` of the images this map applies to.
    pub fn shape(&self) -> (usize, usize) {
        (self.height, self.width)
    }

    /// Source row of every output pixel, row-major.
    pub fn ys(&self) -> &[f64] {
        &self.ys
    }

    /// Source column of every output pixel, row-major.
    pub fn xs(&self) -> &[f64] {
        &self.xs
    }

    /// Resample `mat` through the map. Like discorpy, only the pixel count
    /// has to agree; the output takes the shape of `mat`.
    pub fn apply(&self, mat: ArrayView2<f32>, order: usize, mode: Mode) -> Result<Array2<f32>> {
        let (height, width) = mat.dim();
        if self.ys.len() != height * width {
            return Err(Error::InvalidParam(format!(
                "map of {}x{} applied to an image of {height}x{width}",
                self.height, self.width
            )));
        }
        if self.ys.is_empty() {
            return Ok(Array2::zeros((height, width)));
        }
        let out = ndi::map_coordinates(mat, &self.ys, &self.xs, order, mode)?;
        Array2::from_shape_vec((height, width), out).map_err(|e| Error::Numerical(e.to_string()))
    }
}

/// Unwarp an image with a backward model (`unwarp_image_backward`; discorpy
/// defaults `order = 1`, `Mode::Reflect`). For many images of one shape build
/// [`CoordMap::backward`] once and call [`CoordMap::apply`].
pub fn unwarp_image_backward(
    mat: ArrayView2<f32>,
    xcenter: f64,
    ycenter: f64,
    list_fact: &[f64],
    order: usize,
    mode: Mode,
) -> Result<Array2<f32>> {
    let (height, width) = mat.dim();
    CoordMap::backward(height, width, xcenter, ycenter, list_fact).apply(mat, order, mode)
}

/// Unwarp an image with a forward model (`unwarp_image_forward`). Pixels no
/// source lands on stay zero; where several land, the last in row-major
/// order wins.
pub fn unwarp_image_forward(
    mat: ArrayView2<f32>,
    xcenter: f64,
    ycenter: f64,
    list_fact: &[f64],
) -> Result<Array2<f32>> {
    let (height, width) = mat.dim();
    let (ymax, xmax) = (height as f64 - 1.0, width as f64 - 1.0);
    let mut out = Array2::zeros((height, width));
    for ((row, col), &v) in mat.indexed_iter() {
        let (xd, yd) = (col as f64 - xcenter, row as f64 - ycenter);
        let fact = factor_planes(list_fact, (xd * xd + yd * yd).sqrt());
        let xu = np_clip(xcenter + fact * xd, 0.0, xmax).round_ties_even();
        let yu = np_clip(ycenter + fact * yd, 0.0, ymax).round_ties_even();
        if xu.is_nan() || yu.is_nan() {
            return Err(Error::InvalidParam(
                "the forward model maps a pixel to NaN".into(),
            ));
        }
        out[[yu as usize, xu as usize]] = v;
    }
    Ok(out)
}

/// `_mapping`: bilinear, reflecting resampling of `mat` at the flattened
/// coordinate images `xmat`, `ymat`.
fn mapping(mat: ArrayView2<f32>, xmat: &[f64], ymat: &[f64]) -> Result<Vec<f32>> {
    ndi::map_coordinates(mat, ymat, xmat, 1, Mode::Reflect)
}

/// Source coordinates of a band of output rows of a `[depth, height, width]`
/// stack, relative to the rows `row_start..row_stop` they are read from.
/// Built once, applied to every image of the stack (order 1,
/// `Mode::Reflect`, as discorpy fixes them).
#[derive(Debug, Clone, PartialEq)]
pub struct SliceMap {
    height: usize,
    width: usize,
    row_start: usize,
    row_stop: usize,
    rows: usize,
    ys: Vec<f64>,
    xs: Vec<f64>,
}

/// `np.int16(np.floor(np.amin(v)))` and `np.int16(np.ceil(np.amax(v))) + 1`
/// of already clipped rows, as slice bounds.
fn row_bounds(first: &[f64], last: &[f64]) -> Result<(usize, usize)> {
    let lo = first.iter().copied().fold(f64::INFINITY, f64::min).floor();
    let hi = last
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max)
        .ceil();
    if first.is_empty() || first.iter().chain(last).any(|v| v.is_nan()) || lo < 0.0 || hi < 0.0 {
        return Err(Error::InvalidParam(
            "the model gives no usable source rows for the slice".into(),
        ));
    }
    Ok((lo as usize, hi as usize + 1))
}

impl SliceMap {
    /// The map `unwarp_slice_backward` builds for row `index` (which may lie
    /// outside the image; discorpy does not check it).
    pub fn slice(
        height: usize,
        width: usize,
        xcenter: f64,
        ycenter: f64,
        list_fact: &[f64],
        index: isize,
    ) -> Result<Self> {
        let (ymax, xmax) = (height as f64 - 1.0, width as f64 - 1.0);
        let yu = index as f64 - ycenter;
        let mut ys = Vec::with_capacity(width);
        let mut xs = Vec::with_capacity(width);
        for col in 0..width {
            let xu = col as f64 - xcenter;
            let fact = factor_planes(list_fact, (xu * xu + yu * yu).sqrt());
            xs.push(np_clip(xcenter + fact * xu, 0.0, xmax));
            ys.push(np_clip(ycenter + fact * yu, 0.0, ymax));
        }
        let (row_start, row_stop) = row_bounds(&ys, &ys)?;
        ys.iter_mut().for_each(|y| *y -= row_start as f64);
        Ok(Self {
            height,
            width,
            row_start,
            row_stop,
            rows: 1,
            ys,
            xs,
        })
    }

    /// The map `unwarp_chunk_slices_backward` builds for the rows
    /// `start_index..=stop_index`. The source band runs from the lowest
    /// source row of the first output row to the highest of the last; rows
    /// in between that reach outside it are reflected back, as in discorpy.
    pub fn chunk(
        height: usize,
        width: usize,
        xcenter: f64,
        ycenter: f64,
        list_fact: &[f64],
        start_index: usize,
        stop_index: usize,
    ) -> Result<Self> {
        if start_index >= height || stop_index >= height {
            return Err(Error::InvalidParam(
                "Selected index is out of the range".into(),
            ));
        }
        let (ymax, xmax) = (height as f64 - 1.0, width as f64 - 1.0);
        let source_row = |index: usize| -> Vec<f64> {
            let yu = index as f64 - ycenter;
            (0..width)
                .map(|col| {
                    let xu = col as f64 - xcenter;
                    let fact = factor_planes(list_fact, (xu * xu + yu * yu).sqrt());
                    np_clip(ycenter + fact * yu, 0.0, ymax)
                })
                .collect()
        };
        let (row_start, row_stop) = row_bounds(&source_row(start_index), &source_row(stop_index))?;
        let rows = (stop_index + 1).saturating_sub(start_index);
        let mut ys = Vec::with_capacity(rows * width);
        let mut xs = Vec::with_capacity(rows * width);
        for row in start_index..=stop_index {
            let yu = row as f64 - ycenter;
            for col in 0..width {
                let xu = col as f64 - xcenter;
                let fact = factor_planes(list_fact, (xu * xu + yu * yu).sqrt());
                xs.push(f64::from(np_clip(xcenter + fact * xu, 0.0, xmax) as f32));
                // numpy subtracts the int16 offset in float32.
                let yd = np_clip(ycenter + fact * yu, 0.0, ymax) as f32 - row_start as f32;
                ys.push(f64::from(yd));
            }
        }
        Ok(Self {
            height,
            width,
            row_start,
            row_stop,
            rows,
            ys,
            xs,
        })
    }

    /// The source rows `start..stop` the map reads from each image.
    pub fn source_rows(&self) -> (usize, usize) {
        (self.row_start, self.row_stop)
    }

    /// Number of output rows per image.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Unwarped rows of one image, row-major, written into `out`
    /// (`rows * width` long).
    pub fn apply_image(&self, mat: ArrayView2<f32>, out: &mut [f32]) -> Result<()> {
        if mat.dim() != (self.height, self.width) || out.len() != self.ys.len() {
            return Err(Error::InvalidParam(format!(
                "slice map of {}x{} applied to an image of {:?}",
                self.height,
                self.width,
                mat.dim()
            )));
        }
        if self.ys.is_empty() {
            return Ok(());
        }
        if self.row_start >= self.row_stop {
            return Err(Error::InvalidParam(
                "the source rows of the first and last slice do not overlap".into(),
            ));
        }
        let band = mat.slice(s![self.row_start..self.row_stop, ..]);
        let values = mapping(band, &self.xs, &self.ys)?;
        out.copy_from_slice(&values);
        Ok(())
    }

    /// Unwarped rows of every image of the stack: `[depth, rows, width]`.
    pub fn apply(&self, mat3d: ArrayView3<f32>) -> Result<Array3<f32>> {
        let depth = mat3d.len_of(Axis(0));
        let per_image = self.rows * self.width;
        let mut out = vec![0.0; depth * per_image];
        if per_image > 0 {
            for (image, chunk) in mat3d.outer_iter().zip(out.chunks_exact_mut(per_image)) {
                self.apply_image(image, chunk)?;
            }
        } else if mat3d.dim().1 != self.height || mat3d.dim().2 != self.width {
            return Err(Error::InvalidParam(format!(
                "slice map of {}x{} applied to a stack of {:?}",
                self.height,
                self.width,
                mat3d.dim()
            )));
        }
        Array3::from_shape_vec((depth, self.rows, self.width), out)
            .map_err(|e| Error::Numerical(e.to_string()))
    }
}

/// Unwarped slice `[:, index, :]` of a `[depth, height, width]` stack, i.e.
/// one sinogram (`unwarp_slice_backward`). The coordinates stay `float64`
/// here, unlike in the chunk variant.
pub fn unwarp_slice_backward(
    mat3d: ArrayView3<f32>,
    xcenter: f64,
    ycenter: f64,
    list_fact: &[f64],
    index: isize,
) -> Result<Array2<f32>> {
    let (_, height, width) = mat3d.dim();
    let map = SliceMap::slice(height, width, xcenter, ycenter, list_fact, index)?;
    Ok(map.apply(mat3d)?.index_axis_move(Axis(1), 0))
}

/// Unwarped slices `[:, start_index..=stop_index, :]` of a
/// `[depth, height, width]` stack (`unwarp_chunk_slices_backward`).
///
/// discorpy documents `stop_index = -1` as "to the last row" but rejects it
/// (it becomes `height`, which is out of range), so there is no such value
/// here: both indices must be below `height`.
pub fn unwarp_chunk_slices_backward(
    mat3d: ArrayView3<f32>,
    xcenter: f64,
    ycenter: f64,
    list_fact: &[f64],
    start_index: usize,
    stop_index: usize,
) -> Result<Array3<f32>> {
    let (_, height, width) = mat3d.dim();
    SliceMap::chunk(
        height,
        width,
        xcenter,
        ycenter,
        list_fact,
        start_index,
        stop_index,
    )?
    .apply(mat3d)
}

/// Shared body of the two residual functions: `along` is the coordinate the
/// line runs along, `across` the one it is fitted in.
fn calc_residual(
    list_ulines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
    horizontal: bool,
) -> Result<Array2<f64>> {
    let mut data: Vec<[f64; 2]> = Vec::new();
    for line in list_ulines {
        if line.ncols() < 2 {
            return Err(Error::InvalidParam(
                "a line needs the two columns (y, x)".into(),
            ));
        }
        let y_list = line.column(0).mapv(|y| y - ycenter);
        let x_list = line.column(1).mapv(|x| x - xcenter);
        let (along, across) = if horizontal {
            (&x_list, &y_list)
        } else {
            (&y_list, &x_list)
        };
        let fit = num::polyfit(along.view(), across.view(), 1)?;
        let (a_fact, b_fact) = (fit[0], fit[1]);
        let norm = (a_fact * a_fact + 1.0).sqrt();
        for ((&u, &v), (&x, &y)) in along.iter().zip(across).zip(x_list.iter().zip(&y_list)) {
            let dist = (a_fact * u - v + b_fact).abs() / norm;
            data.push([(x * x + y * y).sqrt(), dist]);
        }
    }
    if data.is_empty() {
        return Err(Error::InvalidParam("no points to take residuals of".into()));
    }
    data.sort_by(|p, q| p[0].total_cmp(&q[0]));
    Ok(Array2::from_shape_fn((data.len(), 2), |(i, k)| data[i][k]))
}

/// `[radius, distance to the fitted line]` of every point of the unwarped
/// horizontal lines, sorted by radius (`calc_residual_hor`). Points of equal
/// radius keep their input order; numpy's `argsort` leaves theirs unspecified.
pub fn calc_residual_hor(
    list_ulines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
) -> Result<Array2<f64>> {
    calc_residual(list_ulines, xcenter, ycenter, true)
}

/// `calc_residual_ver`: as [`calc_residual_hor`] for vertical lines, fitted
/// as `x(y)`.
pub fn calc_residual_ver(
    list_ulines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
) -> Result<Array2<f64>> {
    calc_residual(list_ulines, xcenter, ycenter, false)
}

/// Whether more than 15 % of the `[radius, residual]` rows have a residual
/// above one pixel (`check_distortion`).
pub fn check_distortion(list_data: ArrayView2<f64>) -> bool {
    let over = list_data.column(1).iter().filter(|&&r| r > 1.0).count();
    let perc_err = 1.0 * over as f64 / list_data.nrows() as f64;
    perc_err > 0.15
}

fn perspective_coef(list_coef: &[f64]) -> Result<[f64; 8]> {
    list_coef
        .try_into()
        .map_err(|_| Error::InvalidParam("!!! Eight coefficients are required !!!".into()))
}

/// Apply the forward perspective mapping to every point of every line
/// (`correct_perspective_line`). `list_coef` holds the eight homography
/// coefficients.
pub fn correct_perspective_line(
    list_lines: &[Array2<f64>],
    list_coef: &[f64],
) -> Result<Vec<Array2<f64>>> {
    let [c1, c2, c3, c4, c5, c6, c7, c8] = perspective_coef(list_coef)?;
    Ok(list_lines
        .iter()
        .map(|line| {
            let mut out = Array2::zeros((line.nrows(), 2));
            for (i, p) in line.outer_iter().enumerate() {
                let (y, x) = (p[0], p[1]);
                out[[i, 0]] = (c4 * x + c5 * y + c6) / (c7 * x + c8 * y + 1.0);
                out[[i, 1]] = (c1 * x + c2 * y + c3) / (c7 * x + c8 * y + 1.0);
            }
            out
        })
        .collect())
}

/// `_generate_perspective_map`: the source coordinates
/// `correct_perspective_image` samples an image of the shape of `mat` at.
pub fn generate_perspective_map(mat: ArrayView2<f32>, list_coef: &[f64]) -> Result<CoordMap> {
    let (height, width) = mat.dim();
    CoordMap::perspective(height, width, list_coef)
}

/// Correct the perspective of an image with a backward homography
/// (`correct_perspective_image`; discorpy defaults `order = 1`,
/// `Mode::Reflect`, `map_index = None`, which builds the map from
/// `list_coef`).
pub fn correct_perspective_image(
    mat: ArrayView2<f32>,
    list_coef: &[f64],
    order: usize,
    mode: Mode,
    map_index: Option<&CoordMap>,
) -> Result<Array2<f32>> {
    perspective_coef(list_coef)?;
    match map_index {
        Some(map) => map.apply(mat, order, mode),
        None => generate_perspective_map(mat, list_coef)?.apply(mat, order, mode),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn np_sum_matches_sequential_below_eight() {
        let a = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];
        assert_eq!(np_sum(&a), a.iter().fold(0.0, |s, v| s + v));
    }
}
