//! Centre of distortion from the vanishing points of the fitted parabolas.

use ndarray::Array2;

use super::np::{argsort, polyfit, roots_f32, Precision};
use super::perspective::correct_perspective_effect;
use super::radial::{argmin_abs, find_cod_bailey, para_fit_hor, para_fit_ver, ParaCoef};
use super::{Method, Scale};
use crate::{Error, Result};

/// `_find_cross_point_between_parabolas_same_direction`: the abscissas at
/// which two parabolas of one direction meet, in `np.roots` order; `None`
/// when they do not meet.
fn find_cross_point_between_parabolas_same_direction(
    para_coef1: ParaCoef,
    para_coef2: ParaCoef,
) -> Result<Option<Vec<f32>>> {
    roots_f32(
        para_coef1[0] - para_coef2[0],
        para_coef1[1] - para_coef2[1],
        para_coef1[2] - para_coef2[2],
    )
}

/// `a t^2 + b t + c` as numpy evaluates it for `float32` scalars: the
/// square and its product are `float64`, `b t` is `float32`.
fn eval_parabola(coef: ParaCoef, t: f32) -> f64 {
    let [a, b, c] = coef;
    f64::from(a) * f64::from(t).powf(2.0) + f64::from(b * t) + f64::from(c)
}

/// The two points `[t, value]` where each pair of parabolas meets, the
/// first on the first parabola and the second on the second.
fn cross_points(pairs: &[(ParaCoef, ParaCoef)]) -> Result<Vec<[f64; 2]>> {
    let mut list = Vec::new();
    for &(coef1, coef2) in pairs {
        let Some(roots) = find_cross_point_between_parabolas_same_direction(coef1, coef2)? else {
            continue;
        };
        // discorpy unpacks two roots and raises on any other count.
        let [t1, t2] = roots[..] else {
            return Err(Error::InvalidParam(
                "two fitted parabolas have the same curvature".into(),
            ));
        };
        list.push([f64::from(t1), eval_parabola(coef1, t1)]);
        list.push([f64::from(t2), eval_parabola(coef2, t2)]);
    }
    Ok(list)
}

/// The crossing of the straight lines through the two sets of vanishing
/// points, or Bailey's centre when either set has no more than 2 points.
fn center_from_vanishing_points(
    hor_points: impl FnOnce() -> Result<Vec<[f64; 2]>>,
    ver_points: impl FnOnce() -> Result<Vec<[f64; 2]>>,
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
) -> Result<(f64, f64)> {
    let xy_hlist = hor_points()?;
    if xy_hlist.len() > 2 {
        let yx_vlist = ver_points()?;
        if yx_vlist.len() > 2 {
            let split = |list: &[[f64; 2]]| -> (Vec<f64>, Vec<f64>) {
                list.iter().map(|p| (p[0], p[1])).unzip()
            };
            let (x, y) = split(&xy_hlist);
            let hor = polyfit(&x, &y, 1, Precision::Double)?;
            let (y, x) = split(&yx_vlist);
            let ver = polyfit(&y, &x, 1, Precision::Double)?;
            let (a1, b1, a2, b2) = (hor[0], hor[1], ver[0], ver[1]);
            let ycenter = (a1 * b2 + b1) / (1.0 - a1 * a2);
            let xcenter = a2 * ycenter + b2;
            return Ok((xcenter, ycenter));
        }
    }
    find_cod_bailey(list_hor_lines, list_ver_lines, 2)
}

/// Parabolas curved one way paired with those curved the other way, each
/// group in order of increasing curvature.
fn opposite_pairs(list_coef: &[ParaCoef]) -> Vec<(ParaCoef, ParaCoef)> {
    let sorted = |keep: fn(f32) -> bool| -> Vec<ParaCoef> {
        let group: Vec<ParaCoef> = list_coef.iter().copied().filter(|c| keep(c[0])).collect();
        let curvature: Vec<f32> = group.iter().map(|c| c[0].abs()).collect();
        argsort(&curvature).into_iter().map(|i| group[i]).collect()
    };
    sorted(|a| a > 0.0)
        .into_iter()
        .zip(sorted(|a| a < 0.0))
        .collect()
}

/// Centre of distortion `(xcenter, ycenter)` from the vanishing points
/// where parabolas of opposite curvature meet
/// (`find_center_based_vanishing_points`). Barrel distortion only.
pub fn find_center_based_vanishing_points(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
) -> Result<(f64, f64)> {
    let (list_coef_hor, list_hor_lines) = para_fit_hor(list_hor_lines, 0.0, 0.0)?;
    let (list_coef_ver, list_ver_lines) = para_fit_ver(list_ver_lines, 0.0, 0.0)?;
    center_from_vanishing_points(
        || cross_points(&opposite_pairs(&list_coef_hor)),
        || cross_points(&opposite_pairs(&list_coef_ver)),
        &list_hor_lines,
        &list_ver_lines,
    )
}

/// Every parabola paired with the least curved one of its direction.
fn pairs_with_flattest(list_coef: &[ParaCoef]) -> Result<Vec<(ParaCoef, ParaCoef)>> {
    let pos_min = argmin_abs(list_coef, 0)?;
    Ok((0..list_coef.len())
        .filter(|&i| i != pos_min)
        .map(|i| (list_coef[i], list_coef[pos_min]))
        .collect())
}

/// `_find_center_based_vanishing_points_2nd_way`: as
/// [`find_center_based_vanishing_points`], with the vanishing points taken
/// where each parabola meets the least curved one.
pub(super) fn find_center_based_vanishing_points_2nd_way(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
) -> Result<(f64, f64)> {
    let (list_coef_hor, list_hor_lines) = para_fit_hor(list_hor_lines, 0.0, 0.0)?;
    let (list_coef_ver, list_ver_lines) = para_fit_ver(list_ver_lines, 0.0, 0.0)?;
    center_from_vanishing_points(
        || cross_points(&pairs_with_flattest(&list_coef_hor)?),
        || cross_points(&pairs_with_flattest(&list_coef_ver)?),
        &list_hor_lines,
        &list_ver_lines,
    )
}

/// Centre of distortion `(xcenter, ycenter)` from vanishing points,
/// refined by removing the perspective effect `iteration` times
/// (`find_center_based_vanishing_points_iteration`; discorpy defaults
/// `iteration = 2`, `Method::Mean`).
pub fn find_center_based_vanishing_points_iteration(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
    iteration: usize,
    method: Method,
) -> Result<(f64, f64)> {
    let (mut xcenter, mut ycenter) =
        find_center_based_vanishing_points_2nd_way(list_hor_lines, list_ver_lines)?;
    for _ in 0..iteration {
        let (list_hor_lines1, list_ver_lines1) = correct_perspective_effect(
            list_hor_lines,
            list_ver_lines,
            xcenter,
            ycenter,
            method,
            Scale::Mean,
        )?;
        let (_, list_hor_lines1) = para_fit_hor(&list_hor_lines1, xcenter, ycenter)?;
        let (_, list_ver_lines1) = para_fit_ver(&list_ver_lines1, xcenter, ycenter)?;
        let (xcenter1, ycenter1) =
            find_center_based_vanishing_points_2nd_way(&list_hor_lines1, &list_ver_lines1)?;
        xcenter += xcenter1;
        ycenter += ycenter1;
    }
    Ok((xcenter, ycenter))
}
