//! Parabola fits, centre-of-distortion searches and the radial polynomial
//! models.

use ndarray::{Array1, Array2};

use super::np::{
    abs_diff, arange, argmax, argmin, mean_f32, polyfit, sign_f32, solve_rows, Precision,
};
use super::Mapping;
use crate::num::minimize;
use crate::{Error, Result};

/// Parabola coefficients `[a, b, c]` as discorpy stores them, in `float32`.
pub(super) type ParaCoef = [f32; 3];

/// Shared body of `_para_fit_hor` / `_para_fit_ver`: fits column `dep`
/// against column `ind` of the lines shifted to the centre.
fn para_fit(
    list_lines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
    ind: usize,
    dep: usize,
) -> Result<(Vec<ParaCoef>, Vec<Array2<f64>>)> {
    let mut list_coef = Vec::with_capacity(list_lines.len());
    let mut list_slines = Vec::with_capacity(list_lines.len());
    for line in list_lines {
        if line.ncols() != 2 {
            return Err(Error::InvalidParam(
                "a line must be an (n, 2) array of (y, x) points".into(),
            ));
        }
        let mut sline = line.clone();
        sline.column_mut(0).mapv_inplace(|y| y - ycenter);
        sline.column_mut(1).mapv_inplace(|x| x - xcenter);
        let c = crate::num::polyfit(sline.column(ind), sline.column(dep), 2)?;
        list_coef.push([c[0] as f32, c[1] as f32, c[2] as f32]);
        list_slines.push(sline);
    }
    Ok((list_coef, list_slines))
}

/// `_para_fit_hor`: `y = a x^2 + b x + c` per line, and the shifted lines.
pub(super) fn para_fit_hor(
    list_lines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
) -> Result<(Vec<ParaCoef>, Vec<Array2<f64>>)> {
    para_fit(list_lines, xcenter, ycenter, 1, 0)
}

/// `_para_fit_ver`: `x = a y^2 + b y + c` per line, and the shifted lines.
pub(super) fn para_fit_ver(
    list_lines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
) -> Result<(Vec<ParaCoef>, Vec<Array2<f64>>)> {
    para_fit(list_lines, xcenter, ycenter, 0, 1)
}

pub(super) fn column(list_coef: &[ParaCoef], k: usize) -> Vec<f32> {
    list_coef.iter().map(|c| c[k]).collect()
}

/// `np.argmax(np.abs(np.diff(np.sign(coef[:, 0])))) + 1`: the line after
/// the first change of curvature sign.
pub(super) fn sign_change_pos(list_coef: &[ParaCoef]) -> Result<usize> {
    let signs: Vec<f32> = list_coef.iter().map(|c| sign_f32(c[0])).collect();
    if signs.len() < 2 {
        return Err(Error::InvalidParam("need at least 2 lines".into()));
    }
    Ok(argmax(&abs_diff(&signs))? + 1)
}

/// `np.argmin(np.abs(coef[:, k]))`.
pub(super) fn argmin_abs(list_coef: &[ParaCoef], k: usize) -> Result<usize> {
    let abs: Vec<f32> = list_coef.iter().map(|c| c[k].abs()).collect();
    argmin(&abs)
}

/// `[max(0, pos - num_use), min(num, pos + num_use + 1))` as a Python slice
/// takes it: empty when the bounds cross.
pub(super) fn window(pos: usize, num_use: i64, num: usize) -> std::ops::Range<usize> {
    let lo = (pos as i64 - num_use).max(0) as usize;
    let hi = (pos as i64 + num_use + 1).clamp(0, num as i64) as usize;
    lo.min(hi)..hi
}

/// Coarse centre of distortion `(xcenter, ycenter)` (`find_cod_coarse`):
/// where the lines change curvature sign.
pub fn find_cod_coarse(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
) -> Result<(f64, f64)> {
    let (list_coef_hor, _) = para_fit_hor(list_hor_lines, 0.0, 0.0)?;
    let (list_coef_ver, _) = para_fit_ver(list_ver_lines, 0.0, 0.0)?;
    let pos_hor = sign_change_pos(&list_coef_hor)?;
    let pos_ver = sign_change_pos(&list_coef_ver)?;
    // The pair is added in float32; only the halving is in float64.
    let mid = |c: &[ParaCoef], pos: usize, k: usize| f64::from(c[pos - 1][k] + c[pos][k]) * 0.5;
    let ycenter0 = mid(&list_coef_hor, pos_hor, 2);
    let xcenter0 = mid(&list_coef_ver, pos_ver, 2);
    let slope_hor = mid(&list_coef_hor, pos_hor, 1);
    let slope_ver = mid(&list_coef_ver, pos_ver, 1);
    let ycenter = (ycenter0 + xcenter0 * slope_hor) / (1.0 - slope_hor * slope_ver);
    let xcenter = (xcenter0 + ycenter0 * slope_ver) / (1.0 - slope_hor * slope_ver);
    Ok((xcenter, ycenter))
}

/// `_func_dist`: squared distance from the origin to the parabola at `x`.
fn func_dist(x: f64, a: f64, b: f64, c: f64) -> f64 {
    let y = a * (x * x) + b * x + c;
    x * x + y * y
}

/// The point of each parabola nearest the origin, as the `float32`
/// `(abscissa, ordinate)` columns `_calc_error` fits.
fn nearest_points(list_coef: &[ParaCoef]) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut abscissa = Vec::with_capacity(list_coef.len());
    let mut ordinate = Vec::with_capacity(list_coef.len());
    for coefs in list_coef {
        let [a, b, c] = coefs.map(f64::from);
        let xm = minimize(|x| func_dist(x[0], a, b, c), &[0.0])?.x[0];
        let ym = a * xm.powf(2.0) + b * xm + c;
        abscissa.push(f64::from(xm as f32));
        ordinate.push(f64::from(ym as f32));
    }
    Ok((abscissa, ordinate))
}

/// `_calc_error`: how far the fitted lines pass from the origin, as the sum
/// of the intercepts of straight fits through their nearest points.
pub(super) fn calc_error(list_coef_hor: &[ParaCoef], list_coef_ver: &[ParaCoef]) -> Result<f64> {
    let (hx, hy) = nearest_points(list_coef_hor)?;
    let (vy, vx) = nearest_points(list_coef_ver)?;
    let error_h = polyfit(&hx, &hy, 1, Precision::Single)?[1];
    let error_v = polyfit(&vy, &vx, 1, Precision::Single)?[1];
    Ok(error_h.abs() + error_v.abs())
}

/// `_calc_metric`: the `(xshift, yshift)` of the grid that minimises
/// `calc_error` over the lines nearest the centre. `list_shift` is used
/// for both axes, as discorpy's only caller does.
pub(super) fn calc_metric(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
    list_shift: &[f64],
) -> Result<(f64, f64)> {
    let (list_coef_hor, list_hor_lines) = para_fit_hor(list_hor_lines, xcenter, ycenter)?;
    let (list_coef_ver, list_ver_lines) = para_fit_ver(list_ver_lines, xcenter, ycenter)?;
    let pos_hor = argmin_abs(&list_coef_hor, 2)?;
    let pos_ver = argmin_abs(&list_coef_ver, 2)?;
    let (num_hline, num_vline) = (list_hor_lines.len(), list_ver_lines.len());
    let numuse = 5
        .min(num_hline as i64 / 2 - 1)
        .min(num_vline as i64 / 2 - 1);
    let hor_used = &list_hor_lines[window(pos_hor, numuse, num_hline)];
    let ver_used = &list_ver_lines[window(pos_ver, numuse, num_vline)];
    let num = list_shift.len();
    let mut mat_metric = vec![0.0_f32; num * num];
    for (j, &pos_x) in list_shift.iter().enumerate() {
        for (i, &pos_y) in list_shift.iter().enumerate() {
            let (coef_hor, _) = para_fit_hor(hor_used, pos_x, pos_y)?;
            let (coef_ver, _) = para_fit_ver(ver_used, pos_x, pos_y)?;
            mat_metric[i * num + j] = calc_error(&coef_hor, &coef_ver)? as f32;
        }
    }
    let min_pos = argmin(&mat_metric)?;
    Ok((list_shift[min_pos % num], list_shift[min_pos / num]))
}

/// Refined centre of distortion `(xcenter, ycenter)` (`find_cod_fine`):
/// a 2-pixel then a 0.5-pixel grid search around the coarse estimate.
/// `point_dist` is the median distance between neighbouring points.
pub fn find_cod_fine(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
    point_dist: f64,
) -> Result<(f64, f64)> {
    let step0 = 2.0;
    let list_shift = arange(-point_dist, point_dist + step0, step0);
    let (xshift, yshift) = calc_metric(
        list_hor_lines,
        list_ver_lines,
        xcenter,
        ycenter,
        &list_shift,
    )?;
    let xcenter1 = xcenter + xshift;
    let ycenter1 = ycenter + yshift;
    let step = 0.5;
    let list_shift = arange(-step0, step0 + step, step);
    let (xshift, yshift) = calc_metric(
        list_hor_lines,
        list_ver_lines,
        xcenter1,
        ycenter1,
        &list_shift,
    )?;
    Ok((xcenter1 + xshift, ycenter1 + yshift))
}

/// Largest relative deviation of the line spacings from their quadratic
/// trend; false for a NaN as numpy's `nan > threshold` is.
fn spacing_error_exceeds(list_coef: &[ParaCoef], threshold: f64) -> Result<bool> {
    let list_dist: Vec<f64> = abs_diff(&column(list_coef, 2))
        .into_iter()
        .map(f64::from)
        .collect();
    let list_index: Vec<f64> = (0..list_dist.len()).map(|i| i as f64).collect();
    let fact = polyfit(&list_index, &list_dist, 2, Precision::Double)?;
    let mut error = 0.0_f64;
    for (&index, &dist) in list_index.iter().zip(&list_dist) {
        let fit = fact[0] * (index * index) + fact[1] * index + fact[2];
        let rel = ((dist - fit) / fit).abs();
        if rel.is_nan() {
            return Ok(false);
        }
        error = error.max(rel);
    }
    Ok(error > threshold)
}

/// `_check_missing_lines`: whether the spacing between neighbouring lines
/// jumps, which means a line was lost when grouping points.
pub(super) fn check_missing_lines(
    list_coef_hor: &[ParaCoef],
    list_coef_ver: &[ParaCoef],
    threshold: f64,
) -> Result<bool> {
    // Both directions are evaluated before the test, as in discorpy, so a
    // failure in either fit surfaces.
    let herror = spacing_error_exceeds(list_coef_hor, threshold)?;
    let verror = spacing_error_exceeds(list_coef_ver, threshold)?;
    Ok(herror || verror)
}

/// `_func_opt` (`signed`) and `_func_opt_pers`: squared misfit between the
/// measured intercepts and an equally spaced set of pitch `d0` anchored at
/// line `index_c0`.
pub(super) fn func_opt(d0: f64, c0: f64, index_c0: usize, list_inter: &[f32], signed: bool) -> f64 {
    let terms: Vec<f64> = list_inter
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let step = i as f64 - index_c0 as f64;
            let scale = if signed {
                f64::from(sign_f32(c)) * step.abs()
            } else {
                step
            };
            let r = scale * d0 + c0 - f64::from(c);
            r * r
        })
        .collect();
    crate::num::np_sum(&terms)
}

/// `_optimize_intercept`: the line pitch that best explains the intercepts.
fn optimize_intercept(dist_hv: f64, pos_hv: usize, list_inter: &[f32]) -> Result<f64> {
    let c0 = f64::from(list_inter[pos_hv]);
    Ok(minimize(
        |d0| func_opt(d0[0], c0, pos_hv, list_inter, true),
        &[dist_hv],
    )?
    .x[0])
}

/// `_calc_undistor_intercept`: intercepts the lines would have without
/// distortion, equally spaced from the line nearest the centre.
pub(super) fn calc_undistor_intercept(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
    optimizing: bool,
    threshold: f64,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (list_coef_hor, _) = para_fit_hor(list_hor_lines, xcenter, ycenter)?;
    let (list_coef_ver, _) = para_fit_ver(list_ver_lines, xcenter, ycenter)?;
    // discorpy only warns on this; the fits it runs can still fail.
    check_missing_lines(&list_coef_hor, &list_coef_ver, threshold)?;
    let pos_hor = argmin_abs(&list_coef_hor, 2)?;
    let pos_ver = argmin_abs(&list_coef_ver, 2)?;
    let (num_hline, num_vline) = (list_coef_hor.len(), list_coef_ver.len());
    let num_use = 3
        .min(num_hline as i64 / 2 - 1)
        .min(num_vline as i64 / 2 - 1);
    let inter_hor = column(&list_coef_hor, 2);
    let inter_ver = column(&list_coef_ver, 2);
    let pitch = |inter: &[f32], pos: usize| {
        f64::from(mean_f32(&abs_diff(
            &inter[window(pos, num_use, inter.len())],
        )))
    };
    let mut dist_hor = pitch(&inter_hor, pos_hor);
    let mut dist_ver = pitch(&inter_ver, pos_ver);
    if optimizing {
        dist_hor = optimize_intercept(dist_hor, pos_hor, &inter_hor)?;
        dist_ver = optimize_intercept(dist_ver, pos_ver, &inter_ver)?;
    }
    let undistorted = |inter: &[f32], pos: usize, pitch: f64| -> Vec<f32> {
        inter
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let dist = (i as f64 - pos as f64).abs() * pitch;
                (f64::from(sign_f32(c)) * dist + f64::from(inter[pos])) as f32
            })
            .collect()
    };
    Ok((
        undistorted(&inter_hor, pos_hor, dist_hor),
        undistorted(&inter_ver, pos_ver, dist_ver),
    ))
}

/// `np.power(r, np.arange(num_fact))`, through `pow` as numpy does.
fn powers(r: f64, num_fact: usize) -> impl Iterator<Item = f64> {
    (0..num_fact).map(move |e| r.powf(e as f64))
}

/// Which polynomial `System::radial_rows` builds the system for.
#[derive(Clone, Copy, PartialEq)]
enum Model {
    Backward,
    Forward,
}

/// The least-squares system `A x = B` discorpy collects row by row.
struct System {
    num_fact: usize,
    amatrix: Vec<f64>,
    bmatrix: Vec<f64>,
}

impl System {
    fn new(num_fact: usize) -> Self {
        Self {
            num_fact,
            amatrix: Vec::new(),
            bmatrix: Vec::new(),
        }
    }

    /// Rows for one direction of lines. `along` is the column the parabola
    /// is a function of (x for horizontal lines).
    fn radial_rows(
        &mut self,
        list_lines: &[Array2<f64>],
        list_coef: &[ParaCoef],
        list_uc: &[f32],
        along: usize,
        model: Model,
    ) {
        for ((line, coef), &uc) in list_lines.iter().zip(list_coef).zip(list_uc) {
            let (a_coef, c_coef) = (f64::from(coef[0]), f64::from(coef[2]));
            let uc_coef = f64::from(uc);
            if model == Model::Forward && uc_coef == 0.0 {
                continue;
            }
            for point in line.outer_iter() {
                let (yd, xd) = (point[0], point[1]);
                let t = point[along];
                let rd = (xd * xd + yd * yd).sqrt();
                match model {
                    Model::Backward => {
                        let fb = (a_coef * t * t + c_coef) / uc_coef;
                        self.amatrix.extend(powers(rd / fb, self.num_fact));
                        self.bmatrix.push(fb);
                    }
                    Model::Forward => {
                        let fb = uc_coef / (a_coef * t * t + c_coef);
                        if fb != 0.0 {
                            self.amatrix.extend(powers(rd, self.num_fact));
                            self.bmatrix.push(fb);
                        }
                    }
                }
            }
        }
    }

    /// Rows mapping each point's radius through the polynomial `list_fact`
    /// and fitting the reciprocal factor at the mapped radius.
    fn inverse_rows(&mut self, points: &Array2<f64>, list_fact: &[f64]) {
        let mut terms = vec![0.0; list_fact.len()];
        for point in points.outer_iter() {
            let (y, x) = (point[0], point[1]);
            let r = (x * x + y * y).sqrt();
            for ((t, &f), p) in terms
                .iter_mut()
                .zip(list_fact)
                .zip(powers(r, list_fact.len()))
            {
                *t = f * p;
            }
            let factor = crate::num::np_sum(&terms);
            if factor != 0.0 {
                self.amatrix.extend(powers(factor * r, self.num_fact));
                self.bmatrix.push(1.0 / factor);
            }
        }
    }

    fn solve(self) -> Result<Array1<f64>> {
        solve_rows(self.amatrix, self.bmatrix, self.num_fact)
    }
}

/// The lines of a grid and the centre they are referred to.
struct Grid<'a> {
    hor: &'a [Array2<f64>],
    ver: &'a [Array2<f64>],
    xcenter: f64,
    ycenter: f64,
}

fn calc_coef(
    grid: &Grid,
    num_fact: usize,
    optimizing: bool,
    threshold: f64,
    model: Model,
) -> Result<Array1<f64>> {
    let (list_hor_uc, list_ver_uc) = calc_undistor_intercept(
        grid.hor,
        grid.ver,
        grid.xcenter,
        grid.ycenter,
        optimizing,
        threshold,
    )?;
    let (list_coef_hor, list_hor_lines) = para_fit_hor(grid.hor, grid.xcenter, grid.ycenter)?;
    let (list_coef_ver, list_ver_lines) = para_fit_ver(grid.ver, grid.xcenter, grid.ycenter)?;
    let mut system = System::new(num_fact.max(1));
    system.radial_rows(&list_hor_lines, &list_coef_hor, &list_hor_uc, 1, model);
    system.radial_rows(&list_ver_lines, &list_coef_ver, &list_ver_uc, 0, model);
    system.solve()
}

/// Polynomial coefficients of the backward model (`calc_coef_backward`).
/// `num_fact` is raised to at least 1; discorpy's defaults are
/// `optimizing = false`, `threshold = 0.3`. `threshold` only drives
/// discorpy's missing-line warning, which is not emitted here.
pub fn calc_coef_backward(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
    num_fact: usize,
    optimizing: bool,
    threshold: f64,
) -> Result<Array1<f64>> {
    let grid = Grid {
        hor: list_hor_lines,
        ver: list_ver_lines,
        xcenter,
        ycenter,
    };
    calc_coef(&grid, num_fact, optimizing, threshold, Model::Backward)
}

/// Polynomial coefficients of the forward model (`calc_coef_forward`);
/// arguments as for [`calc_coef_backward`].
pub fn calc_coef_forward(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
    num_fact: usize,
    optimizing: bool,
    threshold: f64,
) -> Result<Array1<f64>> {
    let grid = Grid {
        hor: list_hor_lines,
        ver: list_ver_lines,
        xcenter,
        ycenter,
    };
    calc_coef(&grid, num_fact, optimizing, threshold, Model::Forward)
}

/// `(list_ffact, list_bfact)`: the forward model and the backward model
/// derived from it at the measured points
/// (`calc_coef_backward_from_forward`); arguments as for
/// [`calc_coef_backward`].
pub fn calc_coef_backward_from_forward(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
    num_fact: usize,
    optimizing: bool,
    threshold: f64,
) -> Result<(Array1<f64>, Array1<f64>)> {
    let num_fact = num_fact.max(1);
    let list_ffact = calc_coef_forward(
        list_hor_lines,
        list_ver_lines,
        xcenter,
        ycenter,
        num_fact,
        optimizing,
        threshold,
    )?;
    let (_, list_hor_lines) = para_fit_hor(list_hor_lines, xcenter, ycenter)?;
    let (_, list_ver_lines) = para_fit_ver(list_ver_lines, xcenter, ycenter)?;
    let ffact = list_ffact.to_vec();
    let mut system = System::new(num_fact);
    for line in list_hor_lines.iter().chain(&list_ver_lines) {
        system.inverse_rows(line, &ffact);
    }
    let list_bfact = system.solve()?;
    Ok((list_ffact, list_bfact))
}

/// Convert polynomial coefficients of the radial model given in `mapping`
/// direction to the opposite direction (`transform_coef_backward_and_forward`).
/// `ref_points` are `[y, x]` relative to the distortion centre; `None` uses
/// discorpy's ±1000 grid at step 50.
pub fn transform_coef_backward_and_forward(
    list_fact: &[f64],
    mapping: Mapping,
    ref_points: Option<&Array2<f64>>,
) -> Result<Array1<f64>> {
    let grid;
    let points = match ref_points {
        Some(p) if p.nrows() < list_fact.len() => {
            return Err(Error::InvalidParam(
                "fewer reference points than coefficients".into(),
            ));
        }
        Some(p) => p,
        None => {
            let axis: Vec<f64> = (-1000..1000).step_by(50).map(f64::from).collect();
            grid = Array2::from_shape_fn((axis.len() * axis.len(), 2), |(i, k)| {
                if k == 0 {
                    axis[i / axis.len()]
                } else {
                    axis[i % axis.len()]
                }
            });
            &grid
        }
    };
    // The arithmetic is the same in both directions: only the meaning of
    // the input radius (distorted vs undistorted) differs.
    let _ = mapping;
    let mut system = System::new(list_fact.len());
    system.inverse_rows(points, list_fact);
    system.solve()
}

/// Centre of distortion `(xcenter, ycenter)` by Bailey's method
/// (`find_cod_bailey`, discorpy default `iteration = 2`): the origin at
/// which curvature is proportional to intercept.
pub fn find_cod_bailey(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    iteration: usize,
) -> Result<(f64, f64)> {
    let (mut xcenter, mut ycenter) = find_cod_coarse(list_hor_lines, list_ver_lines)?;
    let widen =
        |c: &[ParaCoef], k: usize| -> Vec<f64> { c.iter().map(|c| f64::from(c[k])).collect() };
    for _ in 0..=iteration {
        let (list_coef_hor, _) = para_fit_hor(list_hor_lines, xcenter, ycenter)?;
        let (list_coef_ver, _) = para_fit_ver(list_ver_lines, xcenter, ycenter)?;
        let hor = polyfit(
            &widen(&list_coef_hor, 2),
            &widen(&list_coef_hor, 0),
            1,
            Precision::Single,
        )?;
        let ver = polyfit(
            &widen(&list_coef_ver, 2),
            &widen(&list_coef_ver, 0),
            1,
            Precision::Single,
        )?;
        xcenter -= ver[1] / ver[0];
        ycenter -= hor[1] / hor[0];
    }
    Ok((xcenter, ycenter))
}
