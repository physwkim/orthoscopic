//! Grid regeneration from fitted lines and perspective-distortion
//! estimation and correction.

use ndarray::{Array1, Array2, ArrayView2};

use super::np::{
    abs_diff, argsort, mean_f32, median_f32, np_cmp, polyfit, sign, solve_rows, widen, Precision,
};
use super::radial::{
    column, find_cod_bailey, func_opt, para_fit_hor, para_fit_ver, sign_change_pos, window,
    ParaCoef,
};
use super::{GridLines, InputOrder, Mapping, Method, Scale};
use crate::num::{fsolve, minimize};
use crate::post::correct_perspective_line;
use crate::{Error, Result};

/// Line coefficients `[a, b]` as discorpy stores them, in `float32`.
type LineCoef = [f32; 2];

/// A grid of cross points in discorpy's `float32`: one `(n, 2)` array per
/// horizontal line and one per vertical line.
type Grid32 = (Vec<Array2<f32>>, Vec<Array2<f32>>);

fn widen_column<const N: usize>(list_coef: &[[f32; N]], k: usize) -> Vec<f64> {
    list_coef.iter().map(|c| f64::from(c[k])).collect()
}

/// The slope both families of lines share once perspective is removed:
/// the common value of two straight fits `(ah, bh)`, `(av, bv)`, or the
/// mean of their intercepts when they are parallel within `tol`.
fn common_slope(hor: &[f64], ver: &[f64], tol: f64) -> f64 {
    let (ah, bh, av, bv) = (hor[0], hor[1], ver[0], ver[1]);
    if (ah - av).abs() >= tol {
        (ah * bv - av * bh) / (ah - av)
    } else {
        (bh + bv) * 0.5
    }
}

/// `_generate_non_perspective_parabola_coef`: parabola coefficients with
/// the perspective trend of the slopes removed and both directions brought
/// to one pitch, plus the Bailey centre `(xcenter, ycenter)` they refer to.
pub(super) fn generate_non_perspective_parabola_coef(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
) -> Result<(Vec<ParaCoef>, Vec<ParaCoef>, f64, f64)> {
    let (num_hline, num_vline) = (list_hor_lines.len(), list_ver_lines.len());
    let (xcenter, ycenter) = find_cod_bailey(list_hor_lines, list_ver_lines, 2)?;
    let (mut list_coef_hor, _) = para_fit_hor(list_hor_lines, xcenter, ycenter)?;
    let (mut list_coef_ver, _) = para_fit_ver(list_ver_lines, xcenter, ycenter)?;
    let hor = polyfit(
        &widen_column(&list_coef_hor, 2),
        &widen_column(&list_coef_hor, 1),
        1,
        Precision::Single,
    )?;
    let neg_slope: Vec<f64> = list_coef_ver.iter().map(|c| f64::from(-c[1])).collect();
    let ver = polyfit(
        &widen_column(&list_coef_ver, 2),
        &neg_slope,
        1,
        Precision::Single,
    )?;
    let b0 = common_slope(
        hor.as_slice().unwrap_or(&[]),
        ver.as_slice().unwrap_or(&[]),
        0.001,
    );
    list_coef_hor.iter_mut().for_each(|c| c[1] = b0 as f32);
    list_coef_ver.iter_mut().for_each(|c| c[1] = (-b0) as f32);
    let pos_hor = sign_change_pos(&list_coef_hor)?;
    let pos_ver = sign_change_pos(&list_coef_ver)?;
    let num_use = 3
        .min(num_hline as i64 / 2 - 1)
        .min(num_vline as i64 / 2 - 1);
    let pitch = |list_coef: &[ParaCoef], pos: usize| {
        let inter = column(list_coef, 2);
        mean_f32(&abs_diff(&inter[window(pos, num_use, inter.len())]))
    };
    let dist_hor = pitch(&list_coef_hor, pos_hor);
    let dist_ver = pitch(&list_coef_ver, pos_ver);
    // float32 throughout: multiply, then divide.
    let rescale = |list_coef: &mut [ParaCoef], num: f32, den: f32| {
        for c in list_coef {
            c[2] = c[2] * num / den;
            c[0] = c[0] * num / den;
        }
    };
    if dist_hor > dist_ver {
        rescale(&mut list_coef_ver, dist_hor, dist_ver);
    } else {
        rescale(&mut list_coef_hor, dist_ver, dist_hor);
    }
    Ok((list_coef_hor, list_coef_ver, xcenter, ycenter))
}

/// `_find_cross_point_between_parabolas`: `(x, y)` where a horizontal
/// parabola `y = a x^2 + b x + c` meets a vertical one, from `fsolve` at
/// the origin.
pub(super) fn find_cross_point_between_parabolas(
    para_coef_hor: ParaCoef,
    para_coef_ver: ParaCoef,
) -> Result<(f64, f64)> {
    let [a1, b1, c1] = para_coef_hor.map(f64::from);
    let [a2, b2, c2] = para_coef_ver.map(f64::from);
    let root = fsolve(
        |vals, out| {
            let (x, y) = (vals[0], vals[1]);
            out[0] = a1 * x.powf(2.0) + b1 * x + c1 - y;
            out[1] = a2 * y.powf(2.0) + b2 * y + c2 - x;
        },
        &[0.0, 0.0],
    )?;
    Ok((root.x[0], root.x[1]))
}

/// Fills both orientations of a grid from the `(x, y)` cross point of
/// horizontal line `i` and vertical line `j`, stored as `float32 [y, x]`.
fn cross_grid(
    num_hline: usize,
    num_vline: usize,
    mut cross: impl FnMut(usize, usize) -> Result<(f64, f64)>,
) -> Result<Grid32> {
    let mut hor = vec![Array2::<f32>::zeros((num_vline, 2)); num_hline];
    let mut ver = vec![Array2::<f32>::zeros((num_hline, 2)); num_vline];
    for i in 0..num_hline {
        for j in 0..num_vline {
            let (x, y) = cross(i, j)?;
            let point = [y as f32, x as f32];
            for k in 0..2 {
                hor[i][[j, k]] = point[k];
                ver[j][[i, k]] = point[k];
            }
        }
    }
    Ok((hor, ver))
}

/// Grid points regenerated as the crossings of the parabolas fitted to the
/// lines (`regenerate_grid_points_parabola`; discorpy defaults both flags
/// false). `perspective` also removes the perspective trend and implies
/// `find_center`. Values are rounded to `f32` as discorpy returns them.
pub fn regenerate_grid_points_parabola(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    perspective: bool,
    find_center: bool,
) -> Result<GridLines> {
    let (list_coef_hor, list_coef_ver, xcenter, ycenter) = if perspective {
        generate_non_perspective_parabola_coef(list_hor_lines, list_ver_lines)?
    } else {
        let (xcenter, ycenter) = if find_center {
            find_cod_bailey(list_hor_lines, list_ver_lines, 2)?
        } else {
            (0.0, 0.0)
        };
        (
            para_fit_hor(list_hor_lines, xcenter, ycenter)?.0,
            para_fit_ver(list_ver_lines, xcenter, ycenter)?.0,
            xcenter,
            ycenter,
        )
    };
    let (hor, ver) = cross_grid(list_coef_hor.len(), list_coef_ver.len(), |i, j| {
        let (x, y) = find_cross_point_between_parabolas(list_coef_hor[i], list_coef_ver[j])?;
        Ok((x + xcenter, y + ycenter))
    })?;
    Ok((widen(&hor), widen(&ver)))
}

/// `_generate_linear_coef` at the origin (the only centre discorpy uses):
/// `y = a x + b` per horizontal line, `x = a y + b` per vertical line.
/// `dtype` is that of the lines in discorpy.
pub(super) fn generate_linear_coef(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    dtype: Precision,
) -> Result<(Vec<LineCoef>, Vec<LineCoef>)> {
    let fit = |list_lines: &[Array2<f64>], ind: usize, dep: usize| -> Result<Vec<LineCoef>> {
        list_lines
            .iter()
            .map(|line| {
                if line.ncols() != 2 {
                    return Err(Error::InvalidParam(
                        "a line must be an (n, 2) array of (y, x) points".into(),
                    ));
                }
                let c = polyfit(
                    &line.column(ind).to_vec(),
                    &line.column(dep).to_vec(),
                    1,
                    dtype,
                )?;
                Ok([c[0] as f32, c[1] as f32])
            })
            .collect()
    };
    Ok((fit(list_hor_lines, 1, 0)?, fit(list_ver_lines, 0, 1)?))
}

/// `_find_cross_point_between_lines` for `float32` coefficients: `(x, y)`
/// where `y = a1 x + b1` meets `x = a2 y + b2`. numpy forms the numerator
/// and the product `a1 a2` in `float32`.
pub(super) fn find_cross_point_between_lines(
    line_coef_hor: LineCoef,
    line_coef_ver: LineCoef,
) -> (f64, f64) {
    let [a1, b1] = line_coef_hor;
    let [a2, b2] = line_coef_ver;
    let y = f64::from(a1 * b2 + b1) / (1.0 - f64::from(a1 * a2));
    let x = f64::from(a2) * y + f64::from(b2);
    (x, y)
}

/// `_optimize_intercept_perspective`: the line pitch that best explains
/// the intercepts of a perspective-distorted grid.
fn optimize_intercept_perspective(dist_hv: f64, pos_hv: usize, list_inter: &[f32]) -> Result<f64> {
    let c0 = f64::from(list_inter[pos_hv]);
    Ok(minimize(
        |d0| func_opt(d0[0], c0, pos_hv, list_inter, false),
        &[dist_hv],
    )?
    .x[0])
}

/// A line pitch and whether numpy holds it as `float32`, which decides the
/// precision of the sum when two pitches are averaged.
#[derive(Clone, Copy)]
struct Pitch {
    value: f64,
    single: bool,
}

/// The pitch `scale` selects from the central intercepts of one direction.
fn central_pitch(list_inter: &[f32], pos: usize, num_use: i64, scale: Scale) -> Result<Pitch> {
    let dists = abs_diff(&list_inter[window(pos, num_use, list_inter.len())]);
    let extreme = |pick: std::cmp::Ordering| {
        dists
            .iter()
            .copied()
            .reduce(|best, v| {
                if best.is_nan() || (!v.is_nan() && np_cmp(v, best) != pick) {
                    best
                } else {
                    v
                }
            })
            .ok_or_else(|| Error::InvalidParam("need at least 2 lines in each direction".into()))
    };
    let value = match scale {
        Scale::Max => extreme(std::cmp::Ordering::Greater)?,
        Scale::Min => extreme(std::cmp::Ordering::Less)?,
        Scale::Median => median_f32(&dists),
        Scale::Mean | Scale::Factor(_) => mean_f32(&dists),
    };
    Ok(match scale {
        Scale::Factor(factor) => Pitch {
            value: factor * f64::from(value),
            single: false,
        },
        _ => Pitch {
            value: f64::from(value),
            single: true,
        },
    })
}

/// `_calc_undistor_intercept_perspective`: equally spaced intercepts
/// anchored at the middle line of each direction. `dtype` is that of the
/// lines in discorpy.
pub(super) fn calc_undistor_intercept_perspective(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    dtype: Precision,
    equal_dist: bool,
    scale: Scale,
    optimizing: bool,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let (list_coef_hor, list_coef_ver) =
        generate_linear_coef(list_hor_lines, list_ver_lines, dtype)?;
    let (num_hline, num_vline) = (list_coef_hor.len(), list_coef_ver.len());
    if num_hline == 0 || num_vline == 0 {
        return Err(Error::InvalidParam(
            "need at least 1 line in each direction".into(),
        ));
    }
    let (pos_hor, pos_ver) = (num_hline / 2, num_vline / 2);
    let num_use = (num_hline as i64 / 2 - 1)
        .max(1)
        .min((num_vline as i64 / 2 - 1).max(1));
    let inter_hor: Vec<f32> = list_coef_hor.iter().map(|c| c[1]).collect();
    let inter_ver: Vec<f32> = list_coef_ver.iter().map(|c| c[1]).collect();
    let mut dist_hor = central_pitch(&inter_hor, pos_hor, num_use, scale)?;
    let mut dist_ver = central_pitch(&inter_ver, pos_ver, num_use, scale)?;
    if optimizing {
        dist_hor = Pitch {
            value: optimize_intercept_perspective(dist_hor.value, pos_hor, &inter_hor)?,
            single: false,
        };
        dist_ver = Pitch {
            value: optimize_intercept_perspective(dist_ver.value, pos_ver, &inter_ver)?,
            single: false,
        };
    }
    if equal_dist {
        // Python's max(a, b) / min(a, b) keep `a` unless `b` beats it.
        let dist = match scale {
            Scale::Max if dist_ver.value > dist_hor.value => dist_ver.value,
            Scale::Min if dist_ver.value < dist_hor.value => dist_ver.value,
            Scale::Max | Scale::Min => dist_hor.value,
            _ if dist_hor.single && dist_ver.single => {
                f64::from(dist_hor.value as f32 + dist_ver.value as f32) * 0.5
            }
            _ => (dist_hor.value + dist_ver.value) * 0.5,
        };
        dist_hor.value = dist;
        dist_ver.value = dist;
    }
    let intercepts = |inter: &[f32], pos: usize, pitch: f64| -> Vec<f32> {
        (0..inter.len())
            .map(|i| ((i as f64 - pos as f64) * pitch + f64::from(inter[pos])) as f32)
            .collect()
    };
    Ok((
        intercepts(&inter_hor, pos_hor, dist_hor.value),
        intercepts(&inter_ver, pos_ver, dist_ver.value),
    ))
}

fn regenerate_linear(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
) -> Result<Grid32> {
    let (list_coef_hor, list_coef_ver) =
        generate_linear_coef(list_hor_lines, list_ver_lines, Precision::Double)?;
    cross_grid(list_coef_hor.len(), list_coef_ver.len(), |i, j| {
        Ok(find_cross_point_between_lines(
            list_coef_hor[i],
            list_coef_ver[j],
        ))
    })
}

/// Grid points regenerated as the crossings of the straight lines fitted
/// to the lines (`regenerate_grid_points_linear` with `is_coef=False`).
/// Values are rounded to `f32` as discorpy returns them.
pub fn regenerate_grid_points_linear(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
) -> Result<GridLines> {
    let (hor, ver) = regenerate_linear(list_hor_lines, list_ver_lines)?;
    Ok((widen(&hor), widen(&ver)))
}

/// `regenerate_grid_points_linear` with `is_coef=True`: the crossings of
/// lines given by their `(n, 2)` coefficients, `y = a x + b` for horizontal
/// and `x = a y + b` for vertical lines.
pub fn regenerate_grid_points_linear_from_coef(
    list_coef_hor: ArrayView2<f64>,
    list_coef_ver: ArrayView2<f64>,
) -> Result<GridLines> {
    if list_coef_hor.ncols() != 2 || list_coef_ver.ncols() != 2 {
        return Err(Error::InvalidParam(
            "line coefficients must be an (n, 2) array".into(),
        ));
    }
    let (hor, ver) = cross_grid(list_coef_hor.nrows(), list_coef_ver.nrows(), |i, j| {
        let (a1, b1) = (list_coef_hor[[i, 0]], list_coef_hor[[i, 1]]);
        let (a2, b2) = (list_coef_ver[[j, 0]], list_coef_ver[[j, 1]]);
        let y = (a1 * b2 + b1) / (1.0 - a1 * a2);
        Ok((a2 * y + b2, y))
    })?;
    Ok((widen(&hor), widen(&ver)))
}

fn undistorted_perspective_lines(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    dtype: Precision,
    equal_dist: bool,
    scale: Scale,
    optimizing: bool,
) -> Result<Grid32> {
    let (list_coef_hor, list_coef_ver) =
        generate_linear_coef(list_hor_lines, list_ver_lines, dtype)?;
    let hor = polyfit(
        &widen_column(&list_coef_hor, 1),
        &widen_column(&list_coef_hor, 0),
        1,
        Precision::Single,
    )?;
    let neg_slope: Vec<f64> = list_coef_ver.iter().map(|c| f64::from(-c[0])).collect();
    let ver = polyfit(
        &widen_column(&list_coef_ver, 1),
        &neg_slope,
        1,
        Precision::Single,
    )?;
    let a0 = common_slope(&hor.to_vec(), &ver.to_vec(), 0.0001);
    let (inter_hor, inter_ver) = calc_undistor_intercept_perspective(
        list_hor_lines,
        list_ver_lines,
        dtype,
        equal_dist,
        scale,
        optimizing,
    )?;
    cross_grid(inter_hor.len(), inter_ver.len(), |i, j| {
        Ok(find_cross_point_between_lines(
            [a0 as f32, inter_hor[i]],
            [(-a0) as f32, inter_ver[j]],
        ))
    })
}

/// The rectangular grid the perspective-distorted lines come from
/// (`generate_undistorted_perspective_lines`; discorpy defaults
/// `equal_dist = true`, `Scale::Mean`, `optimizing = true`). Values are
/// rounded to `f32` as discorpy returns them.
pub fn generate_undistorted_perspective_lines(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    equal_dist: bool,
    scale: Scale,
    optimizing: bool,
) -> Result<GridLines> {
    let (hor, ver) = undistorted_perspective_lines(
        list_hor_lines,
        list_ver_lines,
        Precision::Double,
        equal_dist,
        scale,
        optimizing,
    )?;
    Ok((widen(&hor), widen(&ver)))
}

fn stack(lines: &[Array2<f32>]) -> Array2<f64> {
    let rows: usize = lines.iter().map(|l| l.nrows()).sum();
    let flat: Vec<f64> = lines
        .iter()
        .flat_map(|l| l.iter().map(|&v| f64::from(v)))
        .collect();
    Array2::from_shape_vec((rows, 2), flat).unwrap_or_else(|_| Array2::zeros((0, 2)))
}

/// `(source_points, target_points)`: the regenerated distorted grid and
/// its undistorted counterpart, line by line
/// (`generate_source_target_perspective_points`; defaults as for
/// [`generate_undistorted_perspective_lines`]). Values are rounded to
/// `f32` as discorpy returns them.
pub fn generate_source_target_perspective_points(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    equal_dist: bool,
    scale: Scale,
    optimizing: bool,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let (list_hor_slines, list_ver_slines) = regenerate_linear(list_hor_lines, list_ver_lines)?;
    // discorpy feeds its float32 grid straight back in.
    let (list_hor_tlines, _) = undistorted_perspective_lines(
        &widen(&list_hor_slines),
        &widen(&list_ver_slines),
        Precision::Single,
        equal_dist,
        scale,
        optimizing,
    )?;
    Ok((stack(&list_hor_slines), stack(&list_hor_tlines)))
}

/// `(source_points, target_points)`: four perspective-distorted points
/// sorted top-left, top-right, bottom-left, bottom-right, and the corners
/// of the rectangle they come from
/// (`generate_4_source_target_perspective_points`; discorpy defaults
/// `InputOrder::Yx`, `equal_dist = false`, `Scale::Mean`). discorpy has no
/// median here: `Scale::Median` acts as `Scale::Mean`. Source points are
/// rounded to `f32` as discorpy returns them.
pub fn generate_4_source_target_perspective_points(
    points: &Array2<f64>,
    input_order: InputOrder,
    equal_dist: bool,
    scale: Scale,
) -> Result<(Array2<f64>, Array2<f64>)> {
    if points.nrows() != 4 || points.ncols() != 2 {
        return Err(Error::InvalidParam(
            "input must be a list of 4 points".into(),
        ));
    }
    let (ycol, xcol) = match input_order {
        InputOrder::Yx => (0, 1),
        InputOrder::Xy => (1, 0),
    };
    let points: Vec<[f32; 2]> = points
        .outer_iter()
        .map(|p| [p[ycol] as f32, p[xcol] as f32])
        .collect();
    let sorted_by = |pts: &[[f32; 2]], k: usize| -> Vec<[f32; 2]> {
        let keys: Vec<f32> = pts.iter().map(|p| p[k]).collect();
        argsort(&keys).into_iter().map(|i| pts[i]).collect()
    };
    let list_sort = sorted_by(&points, 0);
    let p12 = sorted_by(&list_sort[0..2], 1);
    let p34 = sorted_by(&list_sort[2..4], 1);
    let ([y1, x1], [y2, x2]) = (p12[0], p12[1]);
    let ([y3, x3], [y4, x4]) = (p34[0], p34[1]);
    let source = [[y1, x1], [y2, x2], [y3, x3], [y4, x4]];
    // Slopes and intercepts are float32; halving their sums is float64.
    let a12 = (y1 - y2) / (x1 - x2);
    let b12 = y1 - a12 * x1;
    let a34 = (y3 - y4) / (x3 - x4);
    let b34 = y3 - a34 * x3;
    let (ah, bh) = (f64::from(a12 + a34) * 0.5, f64::from(b12 + b34) * 0.5);
    let a13 = (x1 - x3) / (y1 - y3);
    let b13 = x1 - a13 * y1;
    let a24 = (x2 - x4) / (y2 - y4);
    let b24 = x2 - a24 * y2;
    let (av, bv) = (f64::from(a13 + a24) * 0.5, f64::from(b13 + b24) * 0.5);
    let a0 = sign(ah) * (ah.abs() + av.abs()) * 0.5;
    let dist = |dx: f32, dy: f32| (f64::from(dx).powf(2.0) + f64::from(dy).powf(2.0)).sqrt();
    let dist12 = dist(x1 - x2, y1 - y2);
    let dist13 = dist(x1 - x3, y1 - y3);
    let dist24 = dist(x2 - x4, y2 - y4);
    let dist34 = dist(x3 - x4, y3 - y4);
    // Python's max(a, b) / min(a, b) keep `a` unless `b` beats it.
    let py_max = |a: f64, b: f64| if b > a { b } else { a };
    let py_min = |a: f64, b: f64| if b < a { b } else { a };
    let (mut dist_h, mut dist_v);
    match scale {
        Scale::Max => {
            dist_h = py_max(dist12, dist34);
            dist_v = py_max(dist13, dist24);
            if equal_dist {
                dist_h = py_max(dist_v, dist_h);
                dist_v = dist_h;
            }
        }
        Scale::Min => {
            dist_h = py_min(dist12, dist34);
            dist_v = py_min(dist13, dist24);
            if equal_dist {
                dist_h = py_min(dist_v, dist_h);
                dist_v = dist_h;
            }
        }
        Scale::Mean | Scale::Median | Scale::Factor(_) => {
            dist_h = (dist12 + dist34) * 0.5;
            dist_v = (dist13 + dist24) * 0.5;
            if let Scale::Factor(factor) = scale {
                dist_h *= factor;
                dist_v *= factor;
            }
            if equal_dist {
                dist_h = (dist_v + dist_h) * 0.5;
                dist_v = dist_h;
            }
        }
    }
    let (dist_h, dist_v) = (dist_h * 0.5, dist_v * 0.5);
    let cos = a0.atan().cos();
    let b1 = bh - (dist_v / cos).abs();
    let b2 = bh + (dist_v / cos).abs();
    let b3 = bv - (dist_h / cos).abs();
    let b4 = bv + (dist_h / cos).abs();
    let corner = |bhor: f64, bver: f64| {
        let y = (a0 * bver + bhor) / (1.0 + a0.powf(2.0));
        [y, -a0 * y + bver]
    };
    let target = [
        corner(b1, b3),
        corner(b1, b4),
        corner(b2, b3),
        corner(b2, b4),
    ];
    Ok((
        Array2::from_shape_fn((4, 2), |(i, k)| f64::from(source[i][k])),
        Array2::from_shape_fn((4, 2), |(i, k)| target[i][k]),
    ))
}

/// The eight homography coefficients mapping source to target points
/// (`Mapping::Forward`) or target to source (`Mapping::Backward`, discorpy's
/// default) (`calc_perspective_coefficients`). Points are `[y, x]`.
pub fn calc_perspective_coefficients(
    source_points: &Array2<f64>,
    target_points: &Array2<f64>,
    mapping: Mapping,
) -> Result<Array1<f64>> {
    if source_points.ncols() != 2 || target_points.ncols() != 2 {
        return Err(Error::InvalidParam(
            "points must be an (n, 2) array of (y, x)".into(),
        ));
    }
    let (s_points, t_points) = match mapping {
        Mapping::Forward => (source_points, target_points),
        Mapping::Backward => (target_points, source_points),
    };
    let mut amatrix = Vec::new();
    for (s, t) in s_points.outer_iter().zip(t_points.outer_iter()) {
        // np.fliplr: p = (x, y).
        let (p1, p2) = ([s[1], s[0]], [t[1], t[0]]);
        amatrix.extend([
            p1[0],
            p1[1],
            1.0,
            0.0,
            0.0,
            0.0,
            -p2[0] * p1[0],
            -p2[0] * p1[1],
        ]);
        amatrix.extend([
            0.0,
            0.0,
            0.0,
            p1[0],
            p1[1],
            1.0,
            -p2[1] * p1[0],
            -p2[1] * p1[1],
        ]);
    }
    // discorpy takes every target point, paired or not, for the right side.
    let bmatrix: Vec<f64> = t_points.outer_iter().flat_map(|t| [t[1], t[0]]).collect();
    if bmatrix.len() * 8 != amatrix.len() {
        return Err(Error::InvalidParam(
            "source and target must have the same number of points".into(),
        ));
    }
    solve_rows(amatrix, bmatrix, 8)
}

/// Lines translated by `(xcenter, ycenter)` (`update_center`).
pub fn update_center(list_lines: &[Array2<f64>], xcenter: f64, ycenter: f64) -> Vec<Array2<f64>> {
    list_lines
        .iter()
        .map(|line| {
            let mut line = line.clone();
            line.column_mut(0).mapv_inplace(|y| y + ycenter);
            line.column_mut(1).mapv_inplace(|x| x + xcenter);
            line
        })
        .collect()
}

/// `__get_representative_linear_coefs`: slope and intercept `(b, c)` of
/// one straight line standing for the parabolas at `indices`. `Max` /
/// `Min` take the most / least curved one.
fn get_representative_linear_coefs(
    parabola_coefs: &[ParaCoef],
    indices: &[usize],
    method: Method,
) -> Result<(f32, f32)> {
    let pick = |k: usize| -> Vec<f32> { indices.iter().map(|&i| parabola_coefs[i][k]).collect() };
    let (list_b, list_c, list_a) = (pick(1), pick(2), pick(0));
    Ok(match method {
        Method::Median => (median_f32(&list_b), median_f32(&list_c)),
        Method::Mean => (mean_f32(&list_b), mean_f32(&list_c)),
        Method::Max | Method::Min => {
            let sorted_idx = argsort(&list_a);
            let (Some(&first), Some(&last)) = (sorted_idx.first(), sorted_idx.last()) else {
                return Err(Error::InvalidParam(
                    "no line curved in one of the four directions".into(),
                ));
            };
            // Sorted by curvature: the strongest is last when the group
            // opens in the positive direction, first otherwise.
            let take_last = (list_a[first] > 0.0) == (method == Method::Max);
            let i = if take_last { last } else { first };
            (list_b[i], list_c[i])
        }
    })
}

/// Lines with the perspective effect removed, radial distortion kept
/// (`correct_perspective_effect`; discorpy defaults `Method::Mean`,
/// `Scale::Mean`). The homography comes from the crossings of four
/// representative straight lines, one per curvature direction, chosen by
/// `method`.
pub fn correct_perspective_effect(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    xcenter: f64,
    ycenter: f64,
    method: Method,
    scale: Scale,
) -> Result<GridLines> {
    let (list_coef_hor, list_hor_lines) = para_fit_hor(list_hor_lines, xcenter, ycenter)?;
    let (list_coef_ver, list_ver_lines) = para_fit_ver(list_ver_lines, xcenter, ycenter)?;
    if list_coef_hor.len() < 2 {
        return Err(Error::InvalidParam(
            "need at least 2 horizontal lines".into(),
        ));
    }
    if list_coef_ver.len() < 2 {
        return Err(Error::InvalidParam("need at least 2 vertical lines".into()));
    }
    let representative = |list_coef: &[ParaCoef], positive: bool, what: &str| -> Result<LineCoef> {
        let indices: Vec<usize> = (0..list_coef.len())
            .filter(|&i| {
                if positive {
                    list_coef[i][0] > 0.0
                } else {
                    list_coef[i][0] < 0.0
                }
            })
            .collect();
        if indices.is_empty() {
            return Err(Error::InvalidParam(format!("no curved line open {what}")));
        }
        let (b, c) = get_representative_linear_coefs(list_coef, &indices, method)?;
        Ok([b, c])
    };
    let hor1 = representative(&list_coef_hor, true, "upwards")?;
    let hor2 = representative(&list_coef_hor, false, "downwards")?;
    let ver1 = representative(&list_coef_ver, true, "rightwards")?;
    let ver2 = representative(&list_coef_ver, false, "leftwards")?;
    let crossings = [(hor1, ver1), (hor1, ver2), (hor2, ver1), (hor2, ver2)]
        .map(|(hor, ver)| find_cross_point_between_lines(hor, ver));
    let source_points = Array2::from_shape_fn((4, 2), |(i, k)| {
        let (x, y) = crossings[i];
        if k == 0 {
            y
        } else {
            x
        }
    });
    let (source_points, target_points) =
        generate_4_source_target_perspective_points(&source_points, InputOrder::Yx, false, scale)?;
    let pers_coef =
        calc_perspective_coefficients(&source_points, &target_points, Mapping::Forward)?;
    let pers_coef = pers_coef.to_vec();
    let corr_hor_lines = correct_perspective_line(&list_hor_lines, &pers_coef)?;
    let corr_ver_lines = correct_perspective_line(&list_ver_lines, &pers_coef)?;
    Ok((
        update_center(&corr_hor_lines, xcenter, ycenter),
        update_center(&corr_ver_lines, xcenter, ycenter),
    ))
}
