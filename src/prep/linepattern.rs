//! Line- and chessboard-pattern point extraction (`discorpy.prep.linepattern`).
//!
//! numpy keeps the dtype of a 1-D profile through these routines, and the
//! rounding that goes with it decides ties between neighbouring samples.
//! The profile functions are therefore generic over [`Sample`]: `f32` for a
//! profile cut from an `f32` image or sinogram, `f64` for one cut from the
//! `float64` image `normalization_fft` returns in discorpy.

use std::f64::consts::PI;
use std::ops::{Add, Div, Mul, Range, Sub};

use ndarray::{s, Array1, Array2, ArrayView1, ArrayView2};

use crate::ndi::{self, Extend, Mode, PadMode};
use crate::num;
use crate::prep::preprocessing as prep;
use crate::ski;
use crate::{Error, Result};

mod sealed {
    pub trait Float: Copy + PartialOrd {
        const ZERO: Self;
        /// numpy's cast from `float64` (round to nearest).
        fn from_f64(v: f64) -> Self;
        fn to_f64(self) -> f64;
        fn abs(self) -> Self;
        fn sqrt(self) -> Self;
        fn is_nan(self) -> bool;
    }

    impl Float for f32 {
        const ZERO: Self = 0.0;
        fn from_f64(v: f64) -> Self {
            v as f32
        }
        fn to_f64(self) -> f64 {
            f64::from(self)
        }
        fn abs(self) -> Self {
            f32::abs(self)
        }
        fn sqrt(self) -> Self {
            f32::sqrt(self)
        }
        fn is_nan(self) -> bool {
            f32::is_nan(self)
        }
    }

    impl Float for f64 {
        const ZERO: Self = 0.0;
        fn from_f64(v: f64) -> Self {
            v
        }
        fn to_f64(self) -> f64 {
            self
        }
        fn abs(self) -> Self {
            f64::abs(self)
        }
        fn sqrt(self) -> Self {
            f64::sqrt(self)
        }
        fn is_nan(self) -> bool {
            f64::is_nan(self)
        }
    }
}

/// Sample type of a 1-D profile: `f32` or `f64`, standing for the numpy
/// dtype the arithmetic is rounded to.
pub trait Sample:
    sealed::Float + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
}

impl Sample for f32 {}
impl Sample for f64 {}

/// Which extremum to locate (discorpy's `option`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extremum {
    Min,
    Max,
}

/// Brightness of the background against the lines (discorpy's `bgr`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Background {
    Bright,
    Dark,
}

/// Direction of a line profile (discorpy's `direction`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Horizontal,
    Vertical,
}

/// The `**kwargs` discorpy forwards to `select_good_peaks`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PeakFit {
    /// Tolerance on the fit residual and, with `use_offset`, on the offset.
    pub tol: f64,
    /// Gaussian smoothing applied before fitting; `0` for none.
    pub sigma: f64,
    /// Also require the fitted offset to be below `tol`.
    pub use_offset: bool,
}

impl Default for PeakFit {
    fn default() -> Self {
        Self {
            tol: 0.2,
            sigma: 0.0,
            use_offset: true,
        }
    }
}

/// Keyword arguments of `get_local_extrema_points`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExtremaOptions {
    pub option: Extremum,
    pub radius: usize,
    pub sensitive: f64,
    pub denoise: bool,
    pub norm: bool,
    pub subpixel: bool,
    pub select_peaks: bool,
    pub peak_fit: PeakFit,
}

impl Default for ExtremaOptions {
    fn default() -> Self {
        Self {
            option: Extremum::Min,
            radius: 7,
            sensitive: 0.1,
            denoise: true,
            norm: true,
            subpixel: true,
            select_peaks: false,
            peak_fit: PeakFit::default(),
        }
    }
}

/// Keyword arguments of `calc_slope_distance_hor_lines` and
/// `calc_slope_distance_ver_lines`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SlopeOptions {
    pub ratio: f64,
    /// Search range in degrees.
    pub search_range: f64,
    pub radius: usize,
    pub sensitive: f64,
    pub bgr: Background,
    pub denoise: bool,
    pub norm: bool,
    pub subpixel: bool,
    pub chessboard: bool,
    pub select_peaks: bool,
    pub peak_fit: PeakFit,
}

impl Default for SlopeOptions {
    fn default() -> Self {
        Self {
            ratio: 0.3,
            search_range: 30.0,
            radius: 9,
            sensitive: 0.1,
            bgr: Background::Bright,
            denoise: true,
            norm: true,
            subpixel: true,
            chessboard: false,
            select_peaks: false,
            peak_fit: PeakFit::default(),
        }
    }
}

/// Keyword arguments of `get_cross_points_hor_lines` and
/// `get_cross_points_ver_lines`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CrossOptions {
    pub ratio: f64,
    pub norm: bool,
    pub offset: usize,
    pub bgr: Background,
    pub radius: usize,
    pub sensitive: f64,
    pub denoise: bool,
    pub subpixel: bool,
    pub chessboard: bool,
    pub select_peaks: bool,
    pub peak_fit: PeakFit,
}

impl Default for CrossOptions {
    fn default() -> Self {
        Self {
            ratio: 0.3,
            norm: true,
            offset: 0,
            bgr: Background::Bright,
            radius: 11,
            sensitive: 0.1,
            denoise: true,
            subpixel: true,
            chessboard: false,
            select_peaks: false,
            peak_fit: PeakFit::default(),
        }
    }
}

/// numpy's sort order: ascending, NaN last.
fn np_less<T: Sample>(a: T, b: T) -> bool {
    a < b || (b.is_nan() && !a.is_nan())
}

/// `np.sort(a)` in place.
fn np_sort<T: Sample>(a: &mut [T]) {
    a.sort_by(|&x, &y| {
        if np_less(x, y) {
            std::cmp::Ordering::Less
        } else if np_less(y, x) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
}

/// numpy's `aheapsort`, the fallback of [`argsort`].
fn argsort_heap(v: &[f64], tosort: &mut [usize]) {
    let mut n = tosort.len();
    // The C code indexes the heap from one.
    let sift = |a: &mut [usize], tmp: usize, start: usize, n: usize| {
        let (mut i, mut j) = (start, start << 1);
        while j <= n {
            if j < n && np_less(v[a[j - 1]], v[a[j]]) {
                j += 1;
            }
            if np_less(v[tmp], v[a[j - 1]]) {
                a[i - 1] = a[j - 1];
                i = j;
                j += j;
            } else {
                break;
            }
        }
        a[i - 1] = tmp;
    };
    for l in (1..=n >> 1).rev() {
        let tmp = tosort[l - 1];
        sift(tosort, tmp, l, n);
    }
    while n > 1 {
        let tmp = tosort[n - 1];
        tosort[n - 1] = tosort[0];
        n -= 1;
        sift(tosort, tmp, 1, n);
    }
}

/// `np.argsort(v)` as numpy's scalar introsort (`aquicksort`) runs it, so
/// that equal values come out in numpy's order. numpy on an AVX-512 CPU
/// dispatches to a vectorised sort that orders ties differently.
fn argsort(v: &[f64]) -> Vec<usize> {
    const SMALL_QUICKSORT: usize = 16;
    let num = v.len();
    let mut t: Vec<usize> = (0..num).collect();
    if num < 2 {
        return t;
    }
    let less = |a: usize, b: usize| np_less(v[a], v[b]);
    let mut stack: Vec<(usize, usize, i32)> = Vec::new();
    let (mut pl, mut pr) = (0, num - 1);
    let mut cdepth = 2 * num.ilog2() as i32;
    loop {
        if cdepth < 0 {
            argsort_heap(v, &mut t[pl..=pr]);
        } else {
            while pr - pl > SMALL_QUICKSORT {
                let pm = pl + ((pr - pl) >> 1);
                if less(t[pm], t[pl]) {
                    t.swap(pm, pl);
                }
                if less(t[pr], t[pm]) {
                    t.swap(pr, pm);
                }
                if less(t[pm], t[pl]) {
                    t.swap(pm, pl);
                }
                let vp = v[t[pm]];
                let (mut pi, mut pj) = (pl, pr - 1);
                t.swap(pm, pj);
                loop {
                    pi += 1;
                    while np_less(v[t[pi]], vp) {
                        pi += 1;
                    }
                    pj -= 1;
                    while np_less(vp, v[t[pj]]) {
                        pj -= 1;
                    }
                    if pi >= pj {
                        break;
                    }
                    t.swap(pi, pj);
                }
                t.swap(pi, pr - 1);
                // The larger partition waits on the stack.
                cdepth -= 1;
                if pi - pl < pr - pi {
                    stack.push((pi + 1, pr, cdepth));
                    pr = pi - 1;
                } else {
                    stack.push((pl, pi - 1, cdepth));
                    pl = pi + 1;
                }
            }
            for pi in pl + 1..=pr {
                let vi = t[pi];
                let mut pj = pi;
                while pj > pl && np_less(v[vi], v[t[pj - 1]]) {
                    t[pj] = t[pj - 1];
                    pj -= 1;
                }
                t[pj] = vi;
            }
        }
        let Some((l, r, depth)) = stack.pop() else {
            break;
        };
        (pl, pr, cdepth) = (l, r, depth);
    }
    t
}

/// numpy's pairwise summation (`np.add.reduce` on a contiguous array), whose
/// grouping decides the last bits of `np.mean` and `np.std`.
fn pairwise_sum<T: Sample>(a: &[T]) -> T {
    const BLOCK: usize = 128;
    let n = a.len();
    if n < 8 {
        a.iter().fold(T::ZERO, |acc, &v| acc + v)
    } else if n <= BLOCK {
        let (chunks, rest) = a.as_chunks::<8>();
        let mut r = chunks[0];
        for chunk in &chunks[1..] {
            for (acc, &v) in r.iter_mut().zip(chunk) {
                *acc = *acc + v;
            }
        }
        let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        rest.iter().fold(res, |acc, &v| acc + v)
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
    }
}

/// `np.mean(a)` in the dtype of `a`; NaN for an empty slice.
fn mean<T: Sample>(a: &[T]) -> T {
    T::from_f64(pairwise_sum(a).to_f64() / a.len() as f64)
}

/// `np.std(a)` in the dtype of `a`.
fn std<T: Sample>(a: &[T]) -> T {
    let m = mean(a);
    let dev: Vec<T> = a.iter().map(|&v| (v - m) * (v - m)).collect();
    mean(&dev).sqrt()
}

/// `np.max` (`max = true`) or `np.min`: NaN if any element is NaN, `None`
/// for an empty input.
fn extreme<T: Sample>(values: impl IntoIterator<Item = T>, max: bool) -> Option<T> {
    values.into_iter().reduce(|m, v| {
        if m.is_nan() || !(v.is_nan() || if max { v > m } else { v < m }) {
            m
        } else {
            v
        }
    })
}

fn amax<T: Sample>(values: impl IntoIterator<Item = T>) -> Result<T> {
    extreme(values, true).ok_or_else(|| Error::InvalidParam("maximum of an empty array".into()))
}

fn amin<T: Sample>(values: impl IntoIterator<Item = T>) -> Result<T> {
    extreme(values, false).ok_or_else(|| Error::InvalidParam("minimum of an empty array".into()))
}

/// `np.argmax` (`max = true`) or `np.argmin`: the first extremum, or the
/// first NaN if there is one.
fn arg_extreme<T: Sample>(a: &[T], max: bool) -> Result<usize> {
    let mut best = 0;
    for (i, &v) in a.iter().enumerate() {
        let m = a[best];
        if !m.is_nan() && (v.is_nan() || if max { v > m } else { v < m }) {
            best = i;
        }
    }
    if a.is_empty() {
        return Err(Error::InvalidParam("extremum of an empty array".into()));
    }
    Ok(best)
}

/// The index range of the Python slice `[start:stop]` on a length-`n`
/// sequence: negative bounds count from the end, all bounds are clamped.
fn py_slice(n: usize, start: isize, stop: isize) -> Range<usize> {
    let norm = |i: isize| {
        let i = if i < 0 { i + n as isize } else { i };
        i.clamp(0, n as isize) as usize
    };
    let (start, stop) = (norm(start), norm(stop));
    start..stop.max(start)
}

/// `np.arange(start, stop, step)` on floats: the length is
/// `ceil((stop - start) / step)` and element `i` is `start + i * delta`.
fn arange(start: f64, stop: f64, step: f64) -> Result<Vec<f64>> {
    let len = ((stop - start) / step).ceil();
    if !len.is_finite() {
        return Err(Error::InvalidParam(format!(
            "arange({start}, {stop}, {step}): cannot compute length"
        )));
    }
    let delta = (start + step) - start;
    Ok((0..len.max(0.0) as usize)
        .map(|i| start + i as f64 * delta)
        .collect())
}

/// `np.linspace(start, stop, num)`.
fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    let delta = stop - start;
    let mut y: Vec<f64> = (0..num).map(|i| i as f64).collect();
    if num > 1 {
        let div = (num - 1) as f64;
        let step = delta / div;
        for v in &mut y {
            *v = if step == 0.0 {
                *v / div * delta
            } else {
                *v * step
            };
        }
    } else {
        y.iter_mut().for_each(|v| *v *= delta);
    }
    y.iter_mut().for_each(|v| *v += start);
    if num > 1 {
        y[num - 1] = stop;
    }
    y
}

/// `ndi.gaussian_filter` / `gaussian_filter1d` on a 1-D array: filtered in
/// `f64`, rounded back to the dtype of the input.
fn gaussian_smooth<T: Sample>(data: &[T], sigma: f64) -> Result<Vec<T>> {
    let wide = to_f64(data);
    let out = ndi::gaussian_filter1d(ArrayView1::from(&wide), sigma, Extend::Reflect)?;
    Ok(out.iter().map(|&v| T::from_f64(v)).collect())
}

fn to_f64<T: Sample>(data: &[T]) -> Vec<f64> {
    data.iter().map(|v| v.to_f64()).collect()
}

/// Sub-pixel position of the extremum of a 1-D array from a parabola fitted
/// to all of it (`locate_subpixel_point`); the integer extremum when the
/// vertex falls outside the array.
pub fn locate_subpixel_point<T: Sample>(
    list_point: ArrayView1<T>,
    option: Extremum,
) -> Result<f64> {
    let data = list_point.to_vec();
    let num_point = data.len();
    let x: Array1<f64> = (0..num_point).map(|i| i as f64).collect();
    let coef = num::polyfit(x.view(), ArrayView1::from(&to_f64(&data)), 2)?;
    let (a, b) = (coef[0], coef[1]);
    let mut pos = arg_extreme(&data, option == Extremum::Max)? as f64;
    if a != 0.0 {
        let num = -b / (2.0 * a);
        if num >= 0.0 && num < num_point as f64 {
            pos = num;
        }
    }
    Ok(pos)
}

/// `__gauss_function`. The square is a product and `exp` is libm's, as in
/// the `num::curve_fit` fixtures: numpy's vectorised `exp` and scalar
/// `b ** 2` are not repeatable to the last bit.
fn gauss_function(x: f64, p: &[f64]) -> f64 {
    let t = (x - p[2]) / (2.0 * (p[1] * p[1]));
    p[0] * (-(t * t)).exp() + p[3]
}

/// `_get_gauss_peak_fit`: the fitted curve, peak position, offset and a
/// success flag. A failed fit returns the data itself, position
/// `-(n / 2)`, offset `1` and `false`.
fn get_gauss_peak_fit(list_data: &[f64]) -> (Vec<f64>, f64, f64, bool) {
    let npoint = list_data.len();
    let list_x: Array1<f64> = (0..npoint)
        .map(|i| i as f64 - (npoint / 2) as f64)
        .collect();
    let data = ArrayView1::from(list_data);
    match num::curve_fit(gauss_function, list_x.view(), data, &[1.0, 1.0, 0.0, 0.0]) {
        Ok(p) => {
            let fit_data = list_x.iter().map(|&x| gauss_function(x, &p)).collect();
            (fit_data, p[2], p[3], true)
        }
        Err(_) => (list_data.to_vec(), -((npoint / 2) as f64), 1.0, false),
    }
}

/// Keep the peaks whose neighbourhood of `radius` samples fits a Gaussian
/// (`select_good_peaks`; discorpy's default `radius` is 11).
pub fn select_good_peaks<T: Sample>(
    list_data: ArrayView1<T>,
    peaks: &[usize],
    radius: usize,
    opts: &PeakFit,
) -> Result<Vec<usize>> {
    let mut data = list_data.to_vec();
    if opts.sigma > 0.0 {
        data = gaussian_smooth(&data, opts.sigma)?;
    }
    let npoint = data.len();
    let half_radius = (radius / 2) as f64;
    let mut good_peaks = Vec::new();
    for &p in peaks {
        let start = p.saturating_sub(radius);
        let stop = npoint.min(p.saturating_add(radius).saturating_add(1));
        if stop <= start || stop - start <= 3 {
            continue;
        }
        let list_sub = &data[start..stop];
        let std = std(list_sub);
        if std == T::ZERO {
            continue;
        }
        let min = amin(list_sub.iter().copied())?;
        let list_norm: Vec<f64> = list_sub
            .iter()
            .map(|&v| ((v - min) / std).to_f64())
            .collect();
        let (fit_data, del_x, offset, check) = get_gauss_peak_fit(&list_norm);
        if !check {
            continue;
        }
        let residual: Array1<f64> = fit_data
            .iter()
            .zip(&list_norm)
            .map(|(f, n)| (f - n).abs())
            .collect();
        let num = num::percentile(residual.view(), 80.0)?;
        if del_x.abs() < half_radius
            && num < opts.tol
            && (!opts.use_offset || offset.abs() < opts.tol)
        {
            good_peaks.push(p);
        }
    }
    Ok(good_peaks)
}

/// Absolute slope of a line fitted in a sliding window of `size` samples
/// (clamped to `[3, len]`, made odd), divided by its mean if `norm`
/// (`sliding_window_slope`; discorpy defaults `size = 3`, `norm = true`).
pub fn sliding_window_slope<T: Sample>(
    list_data: ArrayView1<T>,
    size: usize,
    norm: bool,
) -> Result<Array1<T>> {
    let data = list_data.to_vec();
    let npoint = data.len();
    if npoint < 3 {
        return Err(Error::InvalidParam(
            "Data size must be larger than 2".into(),
        ));
    }
    let mut size = size.clamp(3, npoint);
    if size.is_multiple_of(2) {
        size += 1;
    }
    let radius = size / 2;
    let padded = ndi::pad1d(
        ArrayView1::from(&to_f64(&data)),
        (radius, radius),
        PadMode::Edge,
    )?;
    let x_list: Array1<f64> = (0..size).map(|i| i as f64).collect();
    let mut slopes = Vec::with_capacity(npoint);
    for i in 0..npoint {
        let coef = num::polyfit(x_list.view(), padded.slice(s![i..i + size]), 1)?;
        slopes.push(T::from_f64(coef[0]).abs());
    }
    if norm {
        let nmean = mean(&slopes);
        if nmean != T::ZERO {
            slopes.iter_mut().for_each(|v| *v = *v / nmean);
        }
    }
    Ok(Array1::from_vec(slopes))
}

/// Positions of the local extrema of a 1-D array
/// (`get_local_extrema_points`). Positions are whole numbers unless
/// `subpixel`.
pub fn get_local_extrema_points<T: Sample>(
    list_data: ArrayView1<T>,
    opts: &ExtremaOptions,
) -> Result<Array1<f64>> {
    let mut data = list_data.to_vec();
    if opts.denoise {
        data = gaussian_smooth(&data, 3.0)?;
    }
    if opts.option == Extremum::Max {
        let max = amax(data.iter().copied())?;
        data.iter_mut().for_each(|v| *v = max - *v);
    }
    let num_point = data.len();
    // np.clip(radius, 1, num_point // 4): the upper bound wins when it is 0.
    let radius = opts.radius.max(1).min(num_point / 4);
    if opts.norm {
        // The background is a line through the sorted values, handed back
        // to each sample by its rank.
        let values = to_f64(&data);
        let order = argsort(&values);
        let mut list_sort: Vec<f64> = order.iter().map(|&k| values[k]).collect();
        let ndrop = (0.25 * num_point as f64) as isize;
        let keep = py_slice(num_point, ndrop, -ndrop - 1);
        let x_keep: Array1<f64> = keep.clone().map(|i| i as f64).collect();
        let coef = num::polyfit(x_keep.view(), ArrayView1::from(&list_sort[keep]), 1)?;
        let (a1, a0) = (coef[0], coef[1]);
        let list_fit: Vec<f64> = (0..num_point).map(|i| a1 * i as f64 + a0).collect();
        let (l_thres, u_thres) = (a0, a1 * (num_point - 1) as f64 + a0);
        for (sorted, &fit) in list_sort.iter_mut().zip(&list_fit) {
            if fit >= l_thres && fit <= u_thres {
                *sorted = fit;
            }
        }
        let fit_abs: Vec<f64> = list_fit.iter().map(|v| v.abs()).collect();
        let nmean = T::from_f64(mean(&fit_abs));
        for (&k, &backgr) in order.iter().zip(&list_sort) {
            data[k] = if backgr != 0.0 {
                T::from_f64(values[k] / backgr)
            } else {
                nmean
            };
        }
    }
    let mut points = Vec::new();
    for i in radius..num_point.saturating_sub(radius + 1) {
        let val = data[i];
        let mut list_sort = data[i - radius..=i + radius].to_vec();
        np_sort(&mut list_sort);
        let num1 = list_sort[0] - val;
        // list_sort[-radius:] is the whole window when radius is 0.
        let nmean = mean(&list_sort[py_slice(list_sort.len(), -(radius as isize), isize::MAX)]);
        let num2 = if nmean != T::ZERO {
            ((val - nmean) / nmean).abs().to_f64()
        } else {
            0.0
        };
        if num1 == T::ZERO && num2 > opts.sensitive {
            points.push(i);
        }
    }
    if opts.select_peaks {
        let max = amax(data.iter().copied())?;
        let inverted: Array1<T> = data.iter().map(|&v| max - v).collect();
        points = select_good_peaks(inverted.view(), &points, radius, &opts.peak_fit)?;
    }
    if !opts.subpixel {
        return Ok(points.iter().map(|&i| i as f64).collect());
    }
    points
        .iter()
        .map(|&i| {
            let near = py_slice(num_point, i as isize - 1, i as isize + 2);
            let pos = locate_subpixel_point(ArrayView1::from(&data[near]), Extremum::Min)?;
            Ok(i as f64 - 1.0 + pos)
        })
        .collect()
}

/// `_make_circle_mask`: a `width` x `width` disc of ones whose diameter is
/// `ratio` of the width.
fn make_circle_mask(width: usize, ratio: f64) -> Array2<f32> {
    let center = (width / 2) as i64;
    let radius = ratio * center as f64;
    Array2::from_shape_fn((width, width), |(row, col)| {
        let (y, x) = (row as i64 - center, col as i64 - center);
        if (x * x + y * y) as f64 <= radius * radius {
            1.0
        } else {
            0.0
        }
    })
}

/// Shared body of `calc_slope_distance_hor_lines` (`hor`) and
/// `calc_slope_distance_ver_lines`, which differ only in the angles
/// searched.
fn calc_slope_distance(mat: ArrayView2<f32>, opts: &SlopeOptions, hor: bool) -> Result<(f64, f64)> {
    let mut mat = mat.to_owned();
    if opts.chessboard {
        mat = convert_chessboard_to_linepattern(mat.view(), true, Background::Bright, 3.0)?;
    }
    if opts.denoise {
        mat = ndi::gaussian_filter(mat.view(), 3.0, Extend::Reflect)?;
    }
    let mut mat_roi = prep::select_roi(mat.view(), opts.ratio, true).to_owned();
    if opts.bgr == Background::Bright {
        let max = amax(mat_roi.iter().copied())?;
        mat_roi.mapv_inplace(|v| max - v);
    }
    let mask = make_circle_mask(mat_roi.nrows(), 0.92);
    let masked = &mat_roi * &mask;
    let best_angle = |theta: &[f64]| -> Result<(Array2<f32>, usize)> {
        let sinogram = ski::radon(masked.view(), theta, true)?;
        let list_max = sinogram
            .columns()
            .into_iter()
            .map(|c| amax(c.iter().copied()))
            .collect::<Result<Vec<f32>>>()?;
        let pos_max = arg_extreme(&list_max, true)?;
        Ok((sinogram, pos_max))
    };
    let base = if hor { 90.0 } else { 0.0 };
    let angle_coarse: Vec<f64> = arange(-opts.search_range, opts.search_range + 1.0, 1.0)?
        .iter()
        .map(|a| base + a)
        .collect();
    let (_, pos_max1) = best_angle(&angle_coarse)?;
    let best_angle1 = angle_coarse[pos_max1];
    let angle_fine = arange(best_angle1 - 1.0, best_angle1 + 1.05, 0.05)?;
    let (sinogram2, pos_max2) = best_angle(&angle_fine)?;
    let best_angle2 = if hor {
        -(angle_fine[pos_max2] - 90.0)
    } else {
        angle_fine[pos_max2]
    };
    let slope = (best_angle2 * PI / 180.0).tan();
    let list_ext_point = get_local_extrema_points(
        sinogram2.column(pos_max2),
        &ExtremaOptions {
            option: Extremum::Max,
            radius: opts.radius,
            sensitive: opts.sensitive,
            denoise: opts.denoise,
            norm: opts.norm,
            subpixel: opts.subpixel,
            select_peaks: opts.select_peaks,
            peak_fit: opts.peak_fit,
        },
    )?;
    let gaps: Vec<f64> = list_ext_point
        .iter()
        .zip(list_ext_point.iter().skip(1))
        .map(|(a, b)| (b - a).abs())
        .collect();
    let distance = if list_ext_point.len() > 3 {
        num::median(ArrayView1::from(&gaps))
    } else {
        mean(&gaps)
    };
    Ok((slope, distance))
}

/// Representative slope (radians) of the horizontal lines and distance
/// between them, from the middle of the image
/// (`calc_slope_distance_hor_lines`). The distance is NaN when fewer than
/// two lines are found.
pub fn calc_slope_distance_hor_lines(
    mat: ArrayView2<f32>,
    opts: &SlopeOptions,
) -> Result<(f64, f64)> {
    calc_slope_distance(mat, opts, true)
}

/// Representative slope (radians) of the vertical lines and distance
/// between them, from the middle of the image
/// (`calc_slope_distance_ver_lines`). The distance is NaN when fewer than
/// two lines are found.
pub fn calc_slope_distance_ver_lines(
    mat: ArrayView2<f32>,
    opts: &SlopeOptions,
) -> Result<(f64, f64)> {
    calc_slope_distance(mat, opts, false)
}

/// Python's `int()` of a float that is already whole.
fn to_int(v: f64) -> Result<i64> {
    if v.is_finite() {
        Ok(v as i64)
    } else {
        Err(Error::InvalidParam(format!(
            "cannot convert {v} to an integer"
        )))
    }
}

/// `_calc_index_range`: first and last index a tilted profile can start
/// from without leaving the image. Positive angles are counterclockwise.
fn calc_index_range(
    height: usize,
    width: usize,
    angle_deg: f64,
    direction: Direction,
) -> Result<(usize, usize)> {
    let angle = angle_deg * PI / 180.0;
    let (len, other, axis) = match direction {
        Direction::Horizontal => (height as i64, "vertical", "Row"),
        Direction::Vertical => (width as i64, "horizontal", "Column"),
    };
    if angle_deg.abs() == 90.0 {
        return Err(Error::InvalidParam(format!(
            "If the input angle is around 90-degree, use the '{other}' option and update the \
             angle to around 0-degree instead!!!"
        )));
    }
    let (height, width) = (height as f64, width as f64);
    let (min_idx, max_idx) = match direction {
        Direction::Horizontal if angle_deg > 0.0 => {
            (to_int((width * angle.tan()).ceil())?, len - 1)
        }
        Direction::Horizontal => {
            let drop = to_int((width * angle.abs().tan()).floor())?;
            (0, (len - 1).saturating_sub(drop))
        }
        Direction::Vertical if angle_deg > 0.0 => {
            let drop = to_int((height * angle.tan()).ceil())?;
            (0, (len - 1).saturating_sub(drop))
        }
        Direction::Vertical => (to_int((height * angle.abs().tan()).floor())?, len - 1),
    };
    if min_idx < 0 || min_idx >= len || max_idx < 0 || max_idx >= len {
        return Err(Error::InvalidParam(format!(
            "{axis} index is out of range, please select the direction correctly !!!"
        )));
    }
    Ok((min_idx as usize, max_idx as usize))
}

/// Intensity profile along a line tilted by `angle_deg` (counterclockwise)
/// that starts at row or column `index` (`get_tilted_profile`). Returns the
/// x-positions, the y-positions and the intensities.
pub fn get_tilted_profile(
    mat: ArrayView2<f32>,
    index: f64,
    angle_deg: f64,
    direction: Direction,
) -> Result<(Array1<f64>, Array1<f64>, Array1<f32>)> {
    let (height, width) = mat.dim();
    let (min_idx, max_idx) = calc_index_range(height, width, angle_deg, direction)?;
    let angle = angle_deg * PI / 180.0;
    if index < min_idx as f64 || index > max_idx as f64 {
        return Err(Error::InvalidParam(format!(
            "Input index is out of possible range: [{min_idx}, {max_idx}]"
        )));
    }
    // The profile has one sample per column (row); the spline is built on
    // the band of rows (columns) it crosses, as discorpy crops it.
    let (len_along, len_across) = match direction {
        Direction::Horizontal => (width, height),
        Direction::Vertical => (height, width),
    };
    let rlist = linspace(0.0, (len_along as f64 / angle.cos()).floor(), len_along);
    let sin = match direction {
        Direction::Horizontal => (-angle).sin(),
        Direction::Vertical => angle.sin(),
    };
    let along: Vec<f64> = rlist
        .iter()
        .map(|r| (r * angle.cos()).clamp(0.0, len_along as f64 - 1.0))
        .collect();
    let across: Vec<f64> = rlist
        .iter()
        .map(|r| (index + r * sin).clamp(0.0, len_across as f64 - 1.0))
        .collect();
    let lo = to_int(amin(across.iter().copied())?.floor())? as usize;
    let hi = to_int(amax(across.iter().copied())?.ceil())? as usize + 1;
    let shifted: Vec<f64> = across.iter().map(|v| v - lo as f64).collect();
    let profile = match direction {
        Direction::Horizontal => ndi::map_coordinates(
            mat.slice(s![lo..hi, ..]),
            &shifted,
            &along,
            3,
            Mode::Nearest,
        )?,
        Direction::Vertical => ndi::map_coordinates(
            mat.slice(s![.., lo..hi]),
            &along,
            &shifted,
            3,
            Mode::Nearest,
        )?,
    };
    let (xlist, ylist) = match direction {
        Direction::Horizontal => (along, across),
        Direction::Vertical => (across, along),
    };
    Ok((xlist.into(), ylist.into(), profile.into()))
}

/// Turn a chessboard image into a line-pattern image: the edges between
/// squares become lines (`convert_chessboard_to_linepattern`; discorpy
/// defaults `smooth = true`, `Background::Bright`, `sigma = 3`).
pub fn convert_chessboard_to_linepattern(
    mat: ArrayView2<f32>,
    smooth: bool,
    bgr: Background,
    sigma: f64,
) -> Result<Array2<f32>> {
    let mat = if smooth {
        ndi::gaussian_filter(mat, sigma, Extend::Nearest)?
    } else {
        mat.to_owned()
    };
    let (grad_y, grad_x) = ndi::gradient(mat.view())?;
    let mat_line = Array2::from_shape_fn(mat.dim(), |i| (grad_y[i].abs() + grad_x[i].abs()) / 2.0);
    // The gradient is unreliable in the border; it is replaced by the
    // nearest inner value.
    let border = if smooth { 4 } else { 2 };
    let (height, width) = mat_line.dim();
    if height <= 2 * border || width <= 2 * border {
        return Err(Error::InvalidParam(format!(
            "a {height}x{width} image has no interior inside a border of {border}"
        )));
    }
    let inner = mat_line.slice(s![border..height - border, border..width - border]);
    let mut mat_line = ndi::pad(inner, [(border, border); 2], PadMode::Edge)?;
    if bgr == Background::Bright {
        let max = amax(mat_line.iter().copied())?;
        mat_line.mapv_inplace(|v| max - v);
    }
    let abs: Vec<f32> = mat_line.iter().map(|v| v.abs()).collect();
    let nmean = mean(&abs);
    mat_line.mapv_inplace(|v| v / nmean);
    Ok(mat_line)
}

/// One generated line of the cross-point search: the extrema of its
/// profile, as distances along the profile in samples.
fn profile_extrema<T: Sample>(
    profile: Array1<T>,
    chessboard: bool,
    opts: &ExtremaOptions,
) -> Result<Array1<f64>> {
    let profile = if chessboard {
        sliding_window_slope(profile.view(), 3, true)?
    } else {
        profile
    };
    get_local_extrema_points(profile.view(), opts)
}

/// Shared body of `get_cross_points_hor_lines` (`hor`) and
/// `get_cross_points_ver_lines`: profiles along generated lines that cross
/// the pattern lines, and the extrema of each.
fn get_cross_points(
    mat: ArrayView2<f32>,
    slope: f64,
    dist: f64,
    opts: &CrossOptions,
    hor: bool,
) -> Result<Array2<f64>> {
    let (height, width) = mat.dim();
    let mut mat = mat.to_owned();
    if opts.bgr == Background::Bright {
        let max = amax(mat.iter().copied())?;
        mat.mapv_inplace(|v| max - v);
    }
    if opts.norm {
        mat = prep::normalization_fft(mat.view(), 5.0, 100, PadMode::Reflect)?;
    }
    if opts.denoise {
        mat = ndi::gaussian_filter(mat.view(), 3.0, Extend::Reflect)?;
    }
    let angle = slope.atan();
    // Horizontal lines are crossed by near-vertical profiles and the other
    // way round.
    let (direction, angle_deg, len_along, offset_div) = if hor {
        (Direction::Vertical, angle.to_degrees(), height, 3)
    } else {
        (Direction::Horizontal, -angle.to_degrees(), width, 8)
    };
    let (min_idx, max_idx) = calc_index_range(height, width, angle_deg, direction)?;
    let offset = opts.offset.min(height.min(width) / offset_div);
    let ext_opts = ExtremaOptions {
        option: Extremum::Max,
        radius: opts.radius,
        sensitive: opts.sensitive,
        denoise: !opts.denoise,
        norm: !opts.norm,
        subpixel: opts.subpixel,
        select_peaks: opts.select_peaks,
        peak_fit: opts.peak_fit,
    };
    let starts = arange(
        (min_idx + offset) as f64,
        max_idx as f64 - offset as f64,
        opts.ratio * dist,
    )?;
    let mut list_points = Vec::new();
    for index in starts {
        let (xlist, ylist, profile) = get_tilted_profile(mat.view(), index, angle_deg, direction)?;
        let last = profile.len() - 1;
        let (dx, dy) = (xlist[last] - xlist[0], ylist[last] - ylist[0]);
        let scale = (dx * dx + dy * dy).sqrt() / (len_along as f64 - 1.0);
        // discorpy's normalised image is float64, and so is its profile.
        let rlist = if opts.norm {
            profile_extrema(profile.mapv(f64::from), opts.chessboard, &ext_opts)?
        } else {
            profile_extrema(profile, opts.chessboard, &ext_opts)?
        };
        let (step_x, step_y) = if hor {
            (angle.sin(), angle.cos())
        } else {
            (angle.cos(), angle.sin())
        };
        for r in rlist {
            let r = r * scale;
            list_points.push([r * step_y + ylist[0], r * step_x + xlist[0]]);
        }
    }
    Ok(Array2::from(list_points))
}

/// Points on the horizontal lines of a line pattern or chessboard, found
/// along generated near-vertical lines `ratio * dist_ver` apart
/// (`get_cross_points_hor_lines`). Rows are `[y, x]`.
pub fn get_cross_points_hor_lines(
    mat: ArrayView2<f32>,
    slope_ver: f64,
    dist_ver: f64,
    opts: &CrossOptions,
) -> Result<Array2<f64>> {
    get_cross_points(mat, slope_ver, dist_ver, opts, true)
}

/// Points on the vertical lines of a line pattern or chessboard, found
/// along generated near-horizontal lines `ratio * dist_hor` apart
/// (`get_cross_points_ver_lines`). Rows are `[y, x]`.
pub fn get_cross_points_ver_lines(
    mat: ArrayView2<f32>,
    slope_hor: f64,
    dist_hor: f64,
    opts: &CrossOptions,
) -> Result<Array2<f64>> {
    get_cross_points(mat, slope_hor, dist_hor, opts, false)
}
