//! Dot-pattern segmentation and grouping (`discorpy.prep.preprocessing`).
//!
//! A binary image is an `Array2<f32>` of 0 and 1 where discorpy has `int16`.
//! Where discorpy sorts with `argsort`, ties keep their input order here;
//! numpy's order among equal keys depends on the CPU it runs on.

use std::cmp::Ordering;
use std::collections::HashSet;
use std::ops::Add;

use ndarray::{concatenate, s, Array1, Array2, ArrayView1, ArrayView2, Axis, Zip};

use crate::ndi::{self, Complex64, PadMode};
use crate::num::{median, polyval};
use crate::ski;
use crate::{Error, Result};

/// numpy's buffer size: a reduction sees its input in runs of this length.
const NPY_BUFSIZE: usize = 8192;

/// numpy's `*_pairwise_sum` over one run.
fn pairwise_sum<T: Copy + Default + Add<Output = T>>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        a.iter().fold(T::default(), |r, &v| r + v)
    } else if n <= 128 {
        let (blocks, tail) = a.as_chunks::<8>();
        let mut r = blocks[0];
        for block in &blocks[1..] {
            for (rj, &v) in r.iter_mut().zip(block) {
                *rj = *rj + v;
            }
        }
        let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        tail.iter().fold(res, |r, &v| r + v)
    } else {
        let half = n / 2 - (n / 2) % 8;
        pairwise_sum(&a[..half]) + pairwise_sum(&a[half..])
    }
}

/// `np.sum` over values given in C order, in numpy's summation order (the
/// rounding of a `float32` sum decides which side of a threshold it lands).
fn np_sum<T: Copy + Default + Add<Output = T>>(values: impl IntoIterator<Item = T>) -> T {
    let values: Vec<T> = values.into_iter().collect();
    values
        .chunks(NPY_BUFSIZE)
        .fold(T::default(), |acc, run| acc + pairwise_sum(run))
}

/// `np.mean` of `float64` values.
fn np_mean(values: impl IntoIterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.into_iter().collect();
    np_sum(values.iter().copied()) / values.len() as f64
}

/// Ordering of `np.sort`: ascending, NaN last.
fn np_cmp(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b)
        .unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

/// `np.clip(v, lo, hi)`, which unlike `f64::clamp` accepts `lo > hi`.
fn np_clip(v: f64, lo: f64, hi: f64) -> f64 {
    v.max(lo).min(hi)
}

/// `a // b` for `float64` (numpy's `npy_divmod`).
fn floor_divide(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        return a / b;
    }
    let rem = a % b;
    let mut div = (a - rem) / b;
    if rem != 0.0 && (b < 0.0) != (rem < 0.0) {
        div -= 1.0;
    }
    if div == 0.0 {
        return 0.0_f64.copysign(a / b);
    }
    let floor = div.floor();
    if div - floor > 0.5 {
        floor + 1.0
    } else {
        floor
    }
}

/// `np.int16(mat)`: C truncation, kept in `f32`.
fn int16(mat: ArrayView2<f32>) -> Array2<f32> {
    mat.mapv(|v| f32::from(v as i32 as i16))
}

/// `points[points[:, col].argsort()]`.
fn sort_rows(points: ArrayView2<f64>, col: usize) -> Array2<f64> {
    let mut order: Vec<usize> = (0..points.nrows()).collect();
    order.sort_by(|&a, &b| np_cmp(points[[a, col]], points[[b, col]]));
    points.select(Axis(0), &order)
}

/// `np.unique(points, axis=0)`: distinct rows in lexicographic order.
fn unique_rows(points: ArrayView2<f64>) -> Array2<f64> {
    let mut rows: Vec<[f64; 2]> = points.outer_iter().map(|p| [p[0], p[1]]).collect();
    rows.sort_by(|a, b| np_cmp(a[0], b[0]).then(np_cmp(a[1], b[1])));
    rows.dedup();
    to_points(&rows)
}

fn to_points(rows: &[[f64; 2]]) -> Array2<f64> {
    Array2::from_shape_fn((rows.len(), 2), |(i, k)| rows[i][k])
}

fn check_points(points: ArrayView2<f64>) -> Result<()> {
    if points.ncols() != 2 {
        return Err(Error::InvalidParam(format!(
            "points must have shape (n, 2), got {:?}",
            points.dim()
        )));
    }
    Ok(())
}

/// Centroids of the dots of `mat`, in label order: `ndi.label(np.int16(mat))`
/// then `center_of_mass` weighted by `weights`.
fn centroids(mat: ArrayView2<f32>, weights: ArrayView2<f32>) -> Result<Array2<f64>> {
    let (labels, num_dots) = ndi::label(mat);
    let index: Vec<i32> = (1..=num_dots as i32).collect();
    ndi::center_of_mass(weights, labels.view(), &index)
}

/// Distances from dot `i` to every centroid (itself included), ascending.
fn sorted_distances(list_cent: &Array2<f64>, i: usize) -> Vec<f64> {
    let (d0, d1) = (list_cent[[i, 0]], list_cent[[i, 1]]);
    let mut dist: Vec<f64> = list_cent
        .outer_iter()
        .map(|c| ((d0 - c[0]) * (d0 - c[0]) + (d1 - c[1]) * (d1 - c[1])).sqrt())
        .collect();
    dist.sort_by(|a, b| np_cmp(*a, *b));
    dist
}

/// Correct a non-uniform background with a median filter of side `size`
/// (`normalization`; discorpy default `size = 51`). A zero in the filtered
/// background gives inf or NaN, as in numpy.
pub fn normalization(mat: ArrayView2<f32>, size: usize) -> Result<Array2<f32>> {
    let bck = ndi::median_filter(mat, (size, size))?;
    // numpy sums in float32 and divides in float64.
    let mean = (f64::from(np_sum(bck.iter().copied())) / bck.len() as f64) as f32;
    Ok(Zip::from(mat).and(&bck).map_collect(|&m, &b| mean * m / b))
}

/// `np.polyfit(x, y, deg)` on `float64`: the minimum-norm least-squares fit
/// of the column-scaled Vandermonde matrix, singular values up to
/// `len(x) * eps` of the largest counting as zero.
///
/// Private because `num::polyfit` stops with "SVD did not converge" on
/// ordinary full-rank input: its Jacobi sweep asks for
/// `|gamma| <= eps * sqrt(alpha * beta)`, which is the rounding noise of
/// `gamma` itself. Here the bound is `rows * eps`.
fn polyfit(x: ArrayView1<f64>, y: ArrayView1<f64>, deg: usize) -> Result<Array1<f64>> {
    let (m, n) = (x.len(), deg + 1);
    if m == 0 {
        return Err(Error::InvalidParam(
            "polyfit: expected non-empty vector for x".into(),
        ));
    }
    let mut lhs = Array2::<f64>::ones((m, n));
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
    if lhs.iter().chain(y.iter()).any(|v| !v.is_finite()) {
        return Err(Error::Numerical("polyfit: non-finite input".into()));
    }
    // One-sided Jacobi needs a tall matrix; a wide one goes in transposed,
    // which swaps the roles of `u` and `v`.
    let tall = m >= n;
    let (rows, cols) = if tall { (m, n) } else { (n, m) };
    let mut u: Vec<Vec<f64>> = (0..cols)
        .map(|c| {
            (0..rows)
                .map(|r| if tall { lhs[[r, c]] } else { lhs[[c, r]] })
                .collect()
        })
        .collect();
    let mut v: Vec<Vec<f64>> = (0..cols)
        .map(|c| (0..cols).map(|r| f64::from(u8::from(r == c))).collect())
        .collect();
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();
    let tol = rows as f64 * f64::EPSILON;
    let mut sweeps = 0;
    loop {
        let mut converged = true;
        for p in 0..cols.saturating_sub(1) {
            for q in p + 1..cols {
                let (alpha, beta, gamma) =
                    (dot(&u[p], &u[p]), dot(&u[q], &u[q]), dot(&u[p], &u[q]));
                if gamma == 0.0 || gamma.abs() <= tol * (alpha * beta).sqrt() {
                    continue;
                }
                converged = false;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for m in [&mut u, &mut v] {
                    for i in 0..m[p].len() {
                        let (mp, mq) = (m[p][i], m[q][i]);
                        m[p][i] = c * mp - s * mq;
                        m[q][i] = s * mp + c * mq;
                    }
                }
            }
        }
        if converged {
            break;
        }
        sweeps += 1;
        if sweeps == 60 {
            return Err(Error::Numerical("polyfit: SVD did not converge".into()));
        }
    }
    // The columns of `u` carry their singular value, hence `/ s2` below.
    let s2: Vec<f64> = u.iter().map(|c| dot(c, c)).collect();
    let cutoff = m as f64 * f64::EPSILON * s2.iter().copied().fold(0.0, f64::max).sqrt();
    let y = y.to_vec();
    let mut coef = Array1::<f64>::zeros(n);
    for k in 0..cols {
        if s2[k] == 0.0 || s2[k].sqrt() <= cutoff {
            continue;
        }
        let (from_y, into_coef) = if tall { (&u[k], &v[k]) } else { (&v[k], &u[k]) };
        let weight = dot(from_y, &y) / s2[k];
        for (c, w) in coef.iter_mut().zip(into_coef) {
            *c += weight * w;
        }
    }
    for (c, s) in coef.iter_mut().zip(&scale) {
        *c /= s;
    }
    Ok(coef)
}

/// `_make_window`: Gaussian centred on the middle of the array.
fn make_window(height: usize, width: usize, sigma: f64) -> Array2<f64> {
    let (yc, xc) = ((height as f64 - 1.0) / 2.0, (width as f64 - 1.0) / 2.0);
    let num = 2.0 * sigma * sigma;
    Array2::from_shape_fn((height, width), |(y, x)| {
        let (dy, dx) = (y as f64 - yc, x as f64 - xc);
        (-(dx * dx / num + dy * dy / num)).exp()
    })
}

/// `_apply_fft_filter`: Gaussian low-pass in Fourier space on the padded image.
fn apply_fft_filter(
    mat: ArrayView2<f32>,
    sigma: f64,
    pad: usize,
    mode: PadMode,
) -> Result<Array2<f64>> {
    let padded = ndi::pad(mat, [(pad, pad), (pad, pad)], mode)?;
    let (height, width) = padded.dim();
    let window = make_window(height, width, sigma);
    // (-1)^(x+y) centres the spectrum so the window multiplies it in place.
    let sign = |y: usize, x: usize| if (x + y).is_multiple_of(2) { 1.0 } else { -1.0 };
    let shifted = Array2::from_shape_fn((height, width), |(y, x)| {
        Complex64::new(padded[[y, x]] as f64 * sign(y, x), 0.0)
    });
    let mut spec = ndi::fft2(shifted.view());
    spec.zip_mut_with(&window, |v, &w| *v *= w);
    let back = ndi::ifft2(spec.view());
    Ok(Array2::from_shape_fn(
        (height - 2 * pad, width - 2 * pad),
        |(y, x)| back[[y + pad, x + pad]].re * sign(y + pad, x + pad),
    ))
}

/// Correct a non-uniform background with a Fourier Gaussian filter
/// (`normalization_fft`; discorpy defaults `sigma = 10`, `pad = 100`,
/// `PadMode::Reflect`).
pub fn normalization_fft(
    mat: ArrayView2<f32>,
    sigma: f64,
    pad: usize,
    mode: PadMode,
) -> Result<Array2<f32>> {
    let bck = apply_fft_filter(mat, sigma, pad, mode)?;
    // numpy multiplies the float32 image by the mean in float32, then
    // divides by the float64 background.
    let mean = np_mean(bck.iter().copied()) as f32;
    Ok(Zip::from(mat)
        .and(&bck)
        .map_collect(|&m, &b| (f64::from(mean * m) / b) as f32))
}

/// Central region of `mat` covering `ratio` (clamped to `[0.05, 1]`) of each
/// side, or of the shorter side when `square` (`_select_roi`).
pub fn select_roi(mat: ArrayView2<f32>, ratio: f64, square: bool) -> ArrayView2<f32> {
    let (height, width) = mat.dim();
    let ratio = ratio.clamp(0.05, 1.0);
    if square {
        let (ch, cw) = (height / 2, width / 2);
        let radi = (ratio * height.min(width) as f64) as usize / 2;
        mat.slice_move(s![ch - radi..ch + radi, cw - radi..cw + radi])
    } else {
        let dh = ((height as f64 - ratio * height as f64) / 2.0) as usize;
        let dw = ((width as f64 - ratio * width as f64) / 2.0) as usize;
        mat.slice_move(s![dh..height - dh, dw..width - dw])
    }
}

/// `_invert_dots_contrast`: make the dots the minority (white) phase.
fn invert_dots_contrast(mat: Array2<f32>) -> Array2<f32> {
    let ratio = f64::from(np_sum(mat.iter().copied())) / mat.len() as f64;
    if ratio > 0.5 {
        let max_val = mat.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        mat.mapv_into(|v| max_val - v)
    } else {
        mat
    }
}

/// Binarize a dot pattern: threshold, make the dots white, drop components
/// touching the border, open with a 3x3 cross and fill holes
/// (`binarization`; discorpy defaults `ratio = 0.3`, `thres = None`,
/// `denoise = true`). `thres` is compared in `f32`, as numpy does.
pub fn binarization(
    mat: ArrayView2<f32>,
    ratio: f64,
    thres: Option<f64>,
    denoise: bool,
) -> Result<Array2<f32>> {
    let mat = if denoise {
        ndi::median_filter(mat.mapv(f32::abs).view(), (2, 2))?
    } else {
        mat.to_owned()
    };
    let thres = match thres {
        Some(t) => t as f32,
        None => ski::threshold_otsu(select_roi(mat.view(), ratio, false), 512)?,
    };
    let mat = invert_dots_contrast(mat.mapv(|v| if v > thres { 1.0 } else { 0.0 }));
    let mat = ski::clear_border(mat.view());
    let mat = ski::opening_disk1(mat.view());
    Ok(ndi::binary_fill_holes(mat.view()).mapv(|b| if b { 1.0 } else { 0.0 }))
}

/// `check_num_dots`: `true` when there are fewer than 25 dots, too few for
/// the parabola fits. discorpy also prints a warning; this does not.
pub fn check_num_dots(mat: ArrayView2<f32>) -> bool {
    ndi::label(mat).1 < 5 * 5
}

/// Median dot size (pixels) and median distance between nearest dots in the
/// central `ratio` of a binary image (`calc_size_distance`; discorpy default
/// `ratio = 0.3`). No dot gives `(NaN, NaN)`; a single dot is an error.
pub fn calc_size_distance(mat: ArrayView2<f32>, ratio: f64) -> Result<(f64, f64)> {
    let mat = int16(ski::clear_border(select_roi(mat, ratio, false)).view());
    let (labels, num_dots) = ndi::label(mat.view());
    let index: Vec<i32> = (1..=num_dots as i32).collect();
    let list_sum = ndi::sum_labels(mat.view(), labels.view(), &index)?;
    let dot_size = median(ArrayView1::from(&list_sum));
    if num_dots == 1 {
        return Err(Error::InvalidParam(
            "a single dot has no nearest neighbour".into(),
        ));
    }
    let list_cent = ndi::center_of_mass(mat.view(), labels.view(), &index)?;
    let list_dist: Vec<f64> = (0..num_dots)
        .map(|i| sorted_distances(&list_cent, i)[1])
        .collect();
    Ok((dot_size, median(ArrayView1::from(&list_dist))))
}

/// `_check_dot_size`: the pixel sum of `mat` lies in `[min_size, max_size]`.
fn check_dot_size(mat: ArrayView2<f32>, min_size: f64, max_size: f64) -> bool {
    let dot_size: f64 = mat.iter().map(|&v| f64::from(v)).sum();
    dot_size >= min_size && dot_size <= max_size
}

/// Copies the bounding boxes of the dots of `mat` that pass `keep(k, box)`
/// into an empty image, `k` being the dot's position in label order.
fn copy_selected_dots(
    mat: ArrayView2<f32>,
    labelled: ArrayView2<f32>,
    mut keep: impl FnMut(usize, ArrayView2<f32>) -> Result<bool>,
) -> Result<Array2<f32>> {
    let (labels, _) = ndi::label(labelled);
    let mut out = Array2::zeros(mat.dim());
    for (k, (rows, cols)) in ndi::find_objects(labels.view())
        .into_iter()
        .flatten()
        .enumerate()
    {
        let dot = mat.slice(s![rows.clone(), cols.clone()]);
        if keep(k, dot)? {
            out.slice_mut(s![rows, cols]).assign(&int16(dot));
        }
    }
    Ok(out)
}

/// Keep the dots whose size is within `dot_size * (1 ± ratio)`
/// (`select_dots_based_size`; discorpy default `ratio = 0.3`). The size is
/// summed over a dot's bounding box, so it includes parts of other dots
/// reaching into the box.
pub fn select_dots_based_size(
    mat: ArrayView2<f32>,
    dot_size: f64,
    ratio: f64,
) -> Result<Array2<f32>> {
    let min_size = (dot_size - ratio * dot_size).max(0.0);
    let max_size = dot_size + ratio * dot_size;
    copy_selected_dots(mat, int16(mat).view(), |_, dot| {
        Ok(check_dot_size(dot, min_size, max_size))
    })
}

/// `_check_axes_ratio`: the fitted ellipse is within `ratio` of a circle.
/// A degenerate ellipse (zero minor axis) fails; discorpy divides by zero.
fn check_axes_ratio(mat: ArrayView2<f32>, ratio: f64) -> Result<bool> {
    let (height, width) = mat.dim();
    if height < 2 || width < 2 {
        return Ok(false);
    }
    let (major_axis, minor_axis) = ski::axis_lengths(mat)?;
    Ok((major_axis / minor_axis - 1.0).abs() < ratio)
}

/// Keep the dots whose fitted ellipse has `|major / minor - 1| < ratio`
/// (`select_dots_based_ratio`; discorpy default `ratio = 0.3`).
pub fn select_dots_based_ratio(mat: ArrayView2<f32>, ratio: f64) -> Result<Array2<f32>> {
    let mat = int16(mat);
    copy_selected_dots(mat.view(), mat.view(), |_, dot| {
        check_axes_ratio(dot, ratio)
    })
}

/// Keep the dots for which one of the three nearest neighbours lies within
/// `ratio * dot_dist` above a multiple of `dot_dist`
/// (`select_dots_based_distance`; discorpy default `ratio = 0.3`).
pub fn select_dots_based_distance(
    mat: ArrayView2<f32>,
    dot_dist: f64,
    ratio: f64,
) -> Result<Array2<f32>> {
    let mat = int16(mat);
    let list_cent = centroids(mat.view(), mat.view())?;
    copy_selected_dots(mat.view(), mat.view(), |i, _| {
        let dist = sorted_distances(&list_cent, i);
        Ok(dist.iter().skip(1).take(3).any(|&d| {
            let num = floor_divide(d, dot_dist);
            (d - num * dot_dist) / dot_dist < ratio
        }))
    })
}

/// One degree in radians, as discorpy spells it.
const RADI: f64 = std::f64::consts::PI / 180.0;

/// The angle (degrees) of `list_angle` whose radon projection of `mat` has
/// the highest peak; the first one on a tie.
fn best_radon_angle(mat: ArrayView2<f32>, list_angle: &[f64]) -> Result<f64> {
    let projections = ski::radon(mat, list_angle, false)?;
    let mut best = (0, f32::NEG_INFINITY);
    for (k, column) in projections.columns().into_iter().enumerate() {
        let max = column.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max > best.1 {
            best = (k, max);
        }
    }
    Ok(list_angle[best.0])
}

/// Second half of `calc_hor_slope` / `calc_ver_slope`: fit a line through
/// the dots lying within `dist_error` of the line of angle `best_angle`
/// through the dot nearest the centroid. `list_cent` rows are
/// `[across, along]`.
fn slope_through_mid_dot(
    list_cent: ArrayView2<f64>,
    best_angle: f64,
    dist_error: f64,
) -> Result<f64> {
    let num_dots = list_cent.nrows();
    if num_dots == 0 {
        return Err(Error::InvalidParam("no dot in the region".into()));
    }
    let mean_x = np_mean(list_cent.column(1).iter().copied());
    let mean_y = np_mean(list_cent.column(0).iter().copied());
    let mut index_mid_dot = 0;
    let mut nearest = f64::INFINITY;
    for (i, c) in list_cent.outer_iter().enumerate() {
        let d = ((mean_x - c[1]) * (mean_x - c[1]) + (mean_y - c[0]) * (mean_y - c[0])).sqrt();
        if d < nearest {
            (index_mid_dot, nearest) = (i, d);
        }
    }
    let used_dot = list_cent.row(index_mid_dot);
    let line_slope = (best_angle * RADI).tan();
    // discorpy builds these two terms on float32 arrays.
    let tmp = ((line_slope * line_slope) as f32 + 1.0).sqrt();
    let tmp2 = used_dot[0] as f32 - (line_slope * used_dot[1]) as f32;
    let selected: Vec<[f64; 2]> = list_cent
        .outer_iter()
        .filter(|c| {
            (line_slope * c[1] - c[0] + f64::from(tmp2)).abs() / f64::from(tmp) < dist_error
        })
        .map(|c| [c[0], c[1]])
        .collect();
    if selected.len() > 1 {
        let x: Array1<f64> = selected.iter().map(|d| d[1]).collect();
        let y: Array1<f64> = selected.iter().map(|d| d[0]).collect();
        Ok(polyfit(x.view(), y.view(), 1)?[0])
    } else {
        Ok(line_slope)
    }
}

/// Slope of the horizontal grid lines against the x-axis, from the dots in
/// the central `ratio` of a binary image (`calc_hor_slope`; discorpy default
/// `ratio = 0.3`). The search covers ±30 degrees.
pub fn calc_hor_slope(mat: ArrayView2<f32>, ratio: f64) -> Result<f64> {
    let mat = int16(ski::clear_border(select_roi(mat, ratio, false)).view());
    let width = mat.ncols() as f64;
    let list_angle: Vec<f64> = (0..61).map(|i| 90.0 + (f64::from(i) - 30.0)).collect();
    let best_angle = -(best_radon_angle(mat.view(), &list_angle)? - 90.0);
    let dist_error = 0.5 * width * (RADI.tan() / (best_angle * RADI).cos());
    let list_cent = -centroids(mat.view(), mat.view())?;
    slope_through_mid_dot(list_cent.view(), best_angle, dist_error)
}

/// Slope of the vertical grid lines against the y-axis (`calc_ver_slope`;
/// discorpy default `ratio = 0.3`).
pub fn calc_ver_slope(mat: ArrayView2<f32>, ratio: f64) -> Result<f64> {
    let mat = int16(ski::clear_border(select_roi(mat, ratio, false)).view());
    let width = mat.ncols() as f64;
    let list_angle: Vec<f64> = (0..61).map(|i| f64::from(i) - 30.0).collect();
    let best_angle = best_radon_angle(mat.view(), &list_angle)?;
    let dist_error = 0.5 * width * RADI.tan() / (best_angle * RADI).cos();
    let list_cent = centroids(mat.view(), mat.view())?;
    slope_through_mid_dot(list_cent.slice(s![.., ..;-1]), best_angle, dist_error)
}

/// `_check_dot_on_line`: `dot2` is within `num_dot_miss` dots of `dot1`
/// along the line and within `ratio * dot_dist` of the line of `slope`
/// through `dot1`. Dots are `[across, along]`.
fn check_dot_on_line(
    dot1: [f64; 2],
    dot2: [f64; 2],
    slope: f64,
    dot_dist: f64,
    ratio: f64,
    num_dot_miss: usize,
) -> bool {
    let dist_error = ratio * dot_dist;
    let search_dist = num_dot_miss as f64 * dot_dist;
    let xmin = dot1[1] - search_dist;
    let xmax = dot1[1] + search_dist;
    if xmin < dot2[1] && dot2[1] < xmax {
        let ntemp1 = (slope * slope + 1.0).sqrt();
        let ntemp2 = dot1[0] - slope * dot1[1];
        let dist_d12 = (slope * dot2[1] - dot2[0] + ntemp2).abs() / ntemp1;
        dist_d12 < dist_error
    } else {
        false
    }
}

/// The dots to group: a binary image, or `[y, x]` centroids.
#[derive(Debug, Clone, Copy)]
pub enum Dots<'a> {
    /// A binary image; its dots are taken in label order.
    Image(ArrayView2<'a, f32>),
    /// Points of shape `(n, 2)`.
    Points(ArrayView2<'a, f64>),
}

/// The coordinate that runs along a line: 1 (`x`) for horizontal lines, 0
/// (`y`) for vertical ones.
type Along = usize;
const HOR: Along = 1;
const VER: Along = 0;

/// `np.mean(line[:, col])`.
fn column_mean(line: &Array2<f64>, col: usize) -> f64 {
    np_mean(line.column(col).iter().copied())
}

/// Lines longer than `int(accepted_ratio * longest)`; an empty list is the
/// `ValueError` numpy raises on `np.max([])`.
fn accept_lines(list_lines: Vec<Array2<f64>>, accepted_ratio: f64) -> Result<Vec<Array2<f64>>> {
    let longest = list_lines
        .iter()
        .map(|line| line.nrows())
        .max()
        .ok_or_else(|| Error::InvalidParam("no line of dots found".into()))?;
    let len_accepted = (accepted_ratio * longest as f64) as i64;
    Ok(list_lines
        .into_iter()
        .filter(|line| line.nrows() as i64 > len_accepted)
        .collect())
}

/// `sorted(lines, key=lambda line: np.mean(line[:, col]))`.
fn sort_lines_by_mean(mut lines: Vec<Array2<f64>>, col: usize) -> Vec<Array2<f64>> {
    lines.sort_by(|a, b| {
        column_mean(a, col)
            .partial_cmp(&column_mean(b, col))
            .unwrap_or(Ordering::Equal)
    });
    lines
}

/// `group_dots_hor_lines` / `group_dots_ver_lines`.
fn group_dots_lines(
    mat: Dots,
    slope: f64,
    dot_dist: f64,
    ratio: f64,
    num_dot_miss: usize,
    accepted_ratio: f64,
    along: Along,
) -> Result<Vec<Array2<f64>>> {
    let across = 1 - along;
    let list_dots = match mat {
        Dots::Image(mat) => centroids(int16(mat).view(), mat)?,
        Dots::Points(points) => {
            check_points(points)?;
            points.to_owned()
        }
    };
    if list_dots.nrows() == 0 {
        return Err(Error::InvalidParam("Input is empty!!!".into()));
    }
    let mut dots_left: Vec<[f64; 2]> = sort_rows(list_dots.view(), along)
        .outer_iter()
        .map(|p| [p[across], p[along]])
        .collect();
    let mut list_lines = Vec::new();
    while dots_left.len() > 1 {
        let mut dot1 = dots_left[0];
        let mut dots_selected = vec![dot1];
        let mut rest = Vec::with_capacity(dots_left.len());
        for &dot2 in &dots_left[1..] {
            if check_dot_on_line(dot1, dot2, slope, dot_dist, ratio, num_dot_miss) {
                dot1 = dot2;
                dots_selected.push(dot2);
            } else {
                rest.push(dot2);
            }
        }
        dots_left = rest;
        if dots_selected.len() > 1 {
            list_lines.push(Array2::from_shape_fn((dots_selected.len(), 2), |(i, k)| {
                dots_selected[i][if k == across { 0 } else { 1 }]
            }));
        }
    }
    let lines_selected = accept_lines(list_lines, accepted_ratio)?;
    Ok(sort_lines_by_mean(lines_selected, across))
}

/// Group dots into horizontal lines, each ordered by `x`, the lines by mean
/// `y` (`group_dots_hor_lines`; discorpy defaults `ratio = 0.3`,
/// `num_dot_miss = 6`, `accepted_ratio = 0.65`). Lines no longer than
/// `int(accepted_ratio * longest)` are dropped.
pub fn group_dots_hor_lines(
    mat: Dots,
    slope: f64,
    dot_dist: f64,
    ratio: f64,
    num_dot_miss: usize,
    accepted_ratio: f64,
) -> Result<Vec<Array2<f64>>> {
    group_dots_lines(
        mat,
        slope,
        dot_dist,
        ratio,
        num_dot_miss,
        accepted_ratio,
        HOR,
    )
}

/// Group dots into vertical lines, each ordered by `y`, the lines by mean
/// `x` (`group_dots_ver_lines`; discorpy defaults `ratio = 0.3`,
/// `num_dot_miss = 6`, `accepted_ratio = 0.75`).
pub fn group_dots_ver_lines(
    mat: Dots,
    slope: f64,
    dot_dist: f64,
    ratio: f64,
    num_dot_miss: usize,
    accepted_ratio: f64,
) -> Result<Vec<Array2<f64>>> {
    group_dots_lines(
        mat,
        slope,
        dot_dist,
        ratio,
        num_dot_miss,
        accepted_ratio,
        VER,
    )
}

/// `remove_residual_dots_hor` / `remove_residual_dots_ver`.
fn remove_residual_dots(
    list_lines: &[Array2<f64>],
    slope: f64,
    residual: f64,
    along: Along,
) -> Result<Vec<Array2<f64>>> {
    let across = 1 - along;
    let scale = slope.atan().cos();
    let mut list_lines2 = Vec::new();
    for line in list_lines {
        check_points(line.view())?;
        let coef = polyfit(line.column(along), line.column(across), 2)?;
        let (a2, a1, a0) = (coef[0], coef[1], coef[2]);
        let keep: Vec<usize> = (0..line.nrows())
            .filter(|&i| {
                let (u, v) = (line[[i, along]], line[[i, across]]);
                (((a2 * (u * u) + a1 * u + a0) - v) * scale).abs() < residual
            })
            .collect();
        if !keep.is_empty() {
            list_lines2.push(line.select(Axis(0), &keep));
        }
    }
    if list_lines2.is_empty() {
        return Err(Error::InvalidParam(
            "No dots left. Check the input or residual !!!".into(),
        ));
    }
    Ok(list_lines2)
}

/// Drop the dots further than `residual` pixels from the parabola fitted to
/// their horizontal line; a line left empty is dropped
/// (`remove_residual_dots_hor`; discorpy default `residual = 2.5`).
pub fn remove_residual_dots_hor(
    list_lines: &[Array2<f64>],
    slope: f64,
    residual: f64,
) -> Result<Vec<Array2<f64>>> {
    remove_residual_dots(list_lines, slope, residual, HOR)
}

/// Vertical counterpart of [`remove_residual_dots_hor`]
/// (`remove_residual_dots_ver`).
pub fn remove_residual_dots_ver(
    list_lines: &[Array2<f64>],
    slope: f64,
    residual: f64,
) -> Result<Vec<Array2<f64>>> {
    remove_residual_dots(list_lines, slope, residual, VER)
}

/// Brightness of the background against the image features.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Background {
    /// Dark features on a bright background.
    Bright,
    /// Bright features on a dark background.
    Dark,
}

/// Threshold separating features from the background noise, Algorithm 4 of
/// <https://doi.org/10.1364/OE.26.028396> (`calculate_threshold`; discorpy
/// defaults `Background::Bright`, `snr = 2.0`).
pub fn calculate_threshold(mat: ArrayView2<f32>, bgr: Background, snr: f64) -> Result<f64> {
    let size = mat.nrows().max(mat.ncols());
    let mut list_sort: Vec<f32> = mat.iter().copied().collect();
    list_sort.sort_by(f32::total_cmp);
    let list_sort: Array1<f64> = list_sort.into_iter().map(f64::from).collect();
    let factor = 1.0 * size as f64 / list_sort.len() as f64;
    // scipy returns the zoomed list in the float32 of its input.
    let list_dsp = ndi::zoom(list_sort.view(), factor)?.mapv(|v| f64::from(v as f32));
    let npoint = list_dsp.len();
    let xlist: Array1<f64> = (0..npoint).map(|i| i as f64).collect();
    let ndrop = (0.25 * npoint as f64) as usize;
    let stop = (npoint - ndrop).saturating_sub(1).max(ndrop);
    let coef = polyfit(
        xlist.slice(s![ndrop..stop]),
        list_dsp.slice(s![ndrop..stop]),
        1,
    )?;
    let (slope, intercept) = (coef[0], coef[1]);
    let y_end = intercept + slope * xlist[npoint - 1];
    let noise_level = (y_end - intercept).abs();
    Ok(match bgr {
        Background::Bright => intercept - noise_level * snr * 0.5,
        Background::Dark => y_end + noise_level * snr * 0.5,
    })
}

/// Shape of the mask of [`make_parabola_mask`]; `Default` is discorpy's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ParabolaMask {
    /// Curvature of the left and right boundaries; larger is stronger.
    pub hor_curviness: f64,
    /// Curvature of the top and bottom boundaries.
    pub ver_curviness: f64,
    /// `(left, right)` margins in pixels.
    pub hor_margin: (i64, i64),
    /// `(top, bottom)` margins in pixels.
    pub ver_margin: (i64, i64),
    /// Rotation of the mask in degrees.
    pub rotate: f64,
}

impl Default for ParabolaMask {
    fn default() -> Self {
        Self {
            hor_curviness: 0.3,
            ver_curviness: 0.3,
            hor_margin: (100, 100),
            ver_margin: (100, 100),
            rotate: 0.0,
        }
    }
}

/// Mask that is 1 inside four parabolic boundaries and 0 outside
/// (`make_parabola_mask`).
pub fn make_parabola_mask(height: usize, width: usize, mask: &ParabolaMask) -> Result<Array2<f32>> {
    let (left_margin, right_margin) = mask.hor_margin;
    let (top_margin, bot_margin) = mask.ver_margin;
    if left_margin + right_margin > width as i64 {
        return Err(Error::InvalidParam("Invalid horizontal margin!!!".into()));
    }
    if top_margin + bot_margin > height as i64 {
        return Err(Error::InvalidParam("Invalid vertical margin!!!".into()));
    }
    let (h, w) = (height as f64, width as f64);
    let ver = mask.ver_curviness / w;
    let hor = mask.hor_curviness / h;
    let out = Array2::from_shape_fn((height, width), |(yi, xi)| {
        let (y, x) = (yi as f64, xi as f64);
        let dx2 = (x - w / 2.0) * (x - w / 2.0);
        let dy2 = (y - h / 2.0) * (y - h / 2.0);
        let inside = y > ver * dx2 + top_margin as f64
            && y < -ver * dx2 + h - bot_margin as f64
            && x > hor * dy2 + left_margin as f64
            && x < -hor * dy2 + w - right_margin as f64;
        if inside {
            1.0
        } else {
            0.0
        }
    });
    if mask.rotate != 0.0 {
        Ok(ndi::rotate(out.view(), mask.rotate)?.mapv_into(f32::round_ties_even))
    } else {
        Ok(out)
    }
}

/// Keep the points whose pixel (coordinates truncated towards zero) is
/// inside the parabola mask (`remove_points_using_parabola_mask`). A point
/// outside the image is dropped; discorpy indexes the mask with it first,
/// which raises `IndexError` once it is a full image size out.
pub fn remove_points_using_parabola_mask(
    points: ArrayView2<f64>,
    height: usize,
    width: usize,
    mask: &ParabolaMask,
) -> Result<Array2<f64>> {
    check_points(points)?;
    let mask = make_parabola_mask(height, width, mask)?;
    let valid: Vec<usize> = (0..points.nrows())
        .filter(|&i| {
            let (y, x) = (points[[i, 0]].trunc(), points[[i, 1]].trunc());
            y >= 0.0
                && y < height as f64
                && x >= 0.0
                && x < width as f64
                && mask[[y as usize, x as usize]] == 1.0
        })
        .collect();
    Ok(points.select(Axis(0), &valid))
}

/// Centroids `[y, x]` of the dots of a pattern, in label (row-major first
/// pixel) order (`get_points_dot_pattern`; discorpy defaults
/// `binarize = true`, `ratio = 0.3`, `thres = None`). Without `binarize` the
/// image must already span exactly 0 to 1.
pub fn get_points_dot_pattern(
    mat: ArrayView2<f32>,
    binarize: bool,
    ratio: f64,
    thres: Option<f64>,
) -> Result<Array2<f64>> {
    if binarize {
        let mat = binarization(mat, ratio, thres, true)?;
        return centroids(mat.view(), mat.view());
    }
    let max = mat.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let min = mat.iter().copied().fold(f32::INFINITY, f32::min);
    if max != 1.0 || min != 0.0 {
        return Err(Error::InvalidParam(
            "Input not a binary image, e.i. maximum_value=1 and minimum value=0!!!".into(),
        ));
    }
    centroids(int16(mat).view(), mat)
}

/// Rotate `[y, x]` points counterclockwise about the origin
/// (`rotate_points`; discorpy default `degree_unit = true`).
pub fn rotate_points(points: ArrayView2<f64>, angle: f64, degree_unit: bool) -> Array2<f64> {
    let angle = if degree_unit { angle * RADI } else { angle };
    let (sin, cos) = (angle.sin(), angle.cos());
    Array2::from_shape_fn((points.nrows(), 2), |(i, k)| {
        let (y, x) = (points[[i, 0]], points[[i, 1]]);
        if k == 0 {
            x * sin + y * cos
        } else {
            x * cos - y * sin
        }
    })
}

/// `points` without the rows that occur in `selected_points`, compared
/// exactly (`remove_subset_points`).
pub fn remove_subset_points(
    selected_points: ArrayView2<f64>,
    points: ArrayView2<f64>,
) -> Array2<f64> {
    // Python hashes floats by value: -0.0 equals 0.0 and NaN equals nothing.
    let key = |p: ArrayView1<f64>| {
        (!p[0].is_nan() && !p[1].is_nan()).then(|| ((p[0] + 0.0).to_bits(), (p[1] + 0.0).to_bits()))
    };
    let elements_set: HashSet<(u64, u64)> = selected_points.outer_iter().filter_map(key).collect();
    let kept: Vec<usize> = (0..points.nrows())
        .filter(|&i| key(points.row(i)).is_none_or(|k| !elements_set.contains(&k)))
        .collect();
    points.select(Axis(0), &kept)
}

/// `_get_nearby_hor_points` / `_get_nearby_ver_points`: the `points` within
/// `residual` of the polynomial fitted to `current_points`.
fn get_nearby_points(
    current_points: ArrayView2<f64>,
    points: ArrayView2<f64>,
    residual: f64,
    order: usize,
    along: Along,
) -> Result<Array2<f64>> {
    let across = 1 - along;
    let poly_fit = polyfit(
        current_points.column(along),
        current_points.column(across),
        order,
    )?;
    let nearby: Vec<usize> = (0..points.nrows())
        .filter(|&i| {
            (points[[i, across]] - polyval(poly_fit.view(), points[[i, along]])).abs() <= residual
        })
        .collect();
    Ok(points.select(Axis(0), &nearby))
}

/// `_get_nearby_hor_points`.
fn get_nearby_hor_points(
    current_points: ArrayView2<f64>,
    points: ArrayView2<f64>,
    residual: f64,
    order: usize,
) -> Result<Array2<f64>> {
    get_nearby_points(current_points, points, residual, order, HOR)
}

/// `_get_nearby_ver_points`.
fn get_nearby_ver_points(
    current_points: ArrayView2<f64>,
    points: ArrayView2<f64>,
    residual: f64,
    order: usize,
) -> Result<Array2<f64>> {
    get_nearby_points(current_points, points, residual, order, VER)
}

/// Options of the polynomial-fit grouping; `Default` is discorpy's.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolyfitGrouping {
    /// Accepted deviation from a line, as a fraction of `line_dist`.
    pub ratio: f64,
    /// Accepted number of missing dots between two neighbours.
    pub num_dot_miss: usize,
    /// Lines no longer than `int(accepted_ratio * longest)` are dropped.
    pub accepted_ratio: f64,
    /// Overlap between successive search windows, clamped to `[0, 1]`.
    pub overlap_ratio: f64,
    /// Order of the fitted polynomial.
    pub order: usize,
}

impl Default for PolyfitGrouping {
    fn default() -> Self {
        Self {
            ratio: 0.1,
            num_dot_miss: 3,
            accepted_ratio: 0.65,
            overlap_ratio: 0.5,
            order: 2,
        }
    }
}

/// Search state of `_get_nearby_*_points_iter`: where to start on each side
/// and how to step.
#[derive(Debug, Clone, Copy)]
struct NearbySearch {
    left: f64,
    right: f64,
    search_dist: f64,
    residual: f64,
    overlap_ratio: f64,
    order: usize,
}

/// `_get_nearby_hor_points_iter` / `_get_nearby_ver_points_iter`: grow the
/// line outwards window by window until a window adds nothing. The result
/// is in `np.unique` row order once anything was added.
fn get_nearby_points_iter(
    initial_points: Array2<f64>,
    points: ArrayView2<f64>,
    search: NearbySearch,
    along: Along,
) -> Result<Array2<f64>> {
    let NearbySearch {
        left,
        right,
        search_dist,
        residual,
        overlap_ratio,
        order,
    } = search;
    let overlap = search_dist * np_clip(overlap_ratio, 0.0, 1.0);
    let (mut r_curr, mut r_next) = (right, right + search_dist);
    let (mut l_curr, mut l_next) = (left, left - search_dist);
    let mut selected_points = initial_points;
    loop {
        let (r_next1, r_curr1) = (r_next + overlap, r_curr - overlap);
        let (l_next1, l_curr1) = (l_next - overlap, l_curr + overlap);
        let indices: Vec<usize> = (0..points.nrows())
            .filter(|&i| {
                let u = points[[i, along]];
                (r_next1 >= u && u > r_curr1) || (l_next1 <= u && u < l_curr1)
            })
            .collect();
        if indices.is_empty() {
            break;
        }
        let window = points.select(Axis(0), &indices);
        let nearby_points = if along == HOR {
            get_nearby_hor_points(selected_points.view(), window.view(), residual, order)?
        } else {
            get_nearby_ver_points(selected_points.view(), window.view(), residual, order)?
        };
        if nearby_points.nrows() == 0 {
            break;
        }
        selected_points = unique_rows(concatenate![Axis(0), selected_points, nearby_points].view());
        (r_curr, r_next) = (r_next, r_next + search_dist);
        (l_curr, l_next) = (l_next, l_next - search_dist);
    }
    Ok(selected_points)
}

/// `group_dots_hor_lines_based_polyfit` / `group_dots_ver_lines_based_polyfit`.
fn group_dots_lines_based_polyfit(
    points: ArrayView2<f64>,
    slope: f64,
    line_dist: f64,
    options: &PolyfitGrouping,
    along: Along,
) -> Result<Vec<Array2<f64>>> {
    let across = 1 - along;
    let angle = if along == HOR {
        -slope.atan()
    } else {
        slope.atan()
    };
    check_points(points)?;
    let num_points = points.nrows();
    if num_points == 0 {
        return Err(Error::InvalidParam("Input is empty!!!".into()));
    }
    let points = sort_rows(rotate_points(points, angle, false).view(), along);
    let (u_min, u_max) = (points[[0, along]], points[[num_points - 1, along]]);
    let u_mid = (u_min + u_max) * 0.5;
    let num_dot_miss = options.num_dot_miss.clamp(1, num_points);
    let search_dist = num_dot_miss as f64 * line_dist + 0.5 * line_dist;
    let u_start = np_clip(u_mid - search_dist, u_min, u_max);
    let u_stop = np_clip(u_mid + search_dist, u_min, u_max);
    let idx_list: Vec<usize> = (0..num_points)
        .filter(|&i| points[[i, along]] >= u_start && points[[i, along]] <= u_stop)
        .collect();
    let mut list_lines = Vec::new();
    if !idx_list.is_empty() {
        // As in discorpy this is not reset per group: a seed of one or two
        // points re-emits whatever was selected before it.
        let mut selected_points = points.select(Axis(0), &idx_list);
        let grouped_points = group_dots_lines(
            Dots::Points(selected_points.view()),
            0.0,
            line_dist,
            options.ratio,
            num_dot_miss,
            options.accepted_ratio,
            along,
        )?;
        let residual = options.ratio * line_dist;
        for current_points in grouped_points {
            let len = current_points.nrows();
            if len > 2 {
                let search = NearbySearch {
                    left: current_points[[0, along]],
                    right: current_points[[len - 1, along]],
                    search_dist,
                    residual,
                    overlap_ratio: options.overlap_ratio,
                    order: options.order,
                };
                selected_points =
                    get_nearby_points_iter(current_points, points.view(), search, along)?;
            }
            if selected_points.nrows() > 2 {
                selected_points = sort_rows(
                    rotate_points(selected_points.view(), -angle, false).view(),
                    along,
                );
                list_lines.push(selected_points.clone());
            }
        }
    }
    let mut lines_selected = accept_lines(list_lines, options.accepted_ratio)?;
    let vals: Vec<f64> = lines_selected
        .iter()
        .map(|line| median(line.column(across)))
        .collect();
    // A line follows a different one when their medians differ; the first
    // line is always kept. Without any such step nothing is removed.
    let mut keep: Vec<bool> = vals
        .windows(2)
        .map(|w| (w[1] - w[0]).abs() > 0.1 * line_dist)
        .collect();
    if keep.contains(&true) {
        keep.insert(0, true);
        let mut keep = keep.into_iter();
        lines_selected.retain(|_| keep.next().unwrap_or(false));
    }
    Ok(sort_lines_by_mean(lines_selected, across))
}

/// Group points on strongly curved horizontal lines: seed lines in a band
/// around the middle with [`group_dots_hor_lines`], then extend each along
/// its fitted polynomial (`group_dots_hor_lines_based_polyfit`). `line_dist`
/// is the nominal distance between two lines.
pub fn group_dots_hor_lines_based_polyfit(
    points: ArrayView2<f64>,
    slope: f64,
    line_dist: f64,
    options: &PolyfitGrouping,
) -> Result<Vec<Array2<f64>>> {
    group_dots_lines_based_polyfit(points, slope, line_dist, options, HOR)
}

/// Vertical counterpart of [`group_dots_hor_lines_based_polyfit`]
/// (`group_dots_ver_lines_based_polyfit`).
pub fn group_dots_ver_lines_based_polyfit(
    points: ArrayView2<f64>,
    slope: f64,
    line_dist: f64,
    options: &PolyfitGrouping,
) -> Result<Vec<Array2<f64>>> {
    group_dots_lines_based_polyfit(points, slope, line_dist, options, VER)
}
