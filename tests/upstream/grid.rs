//! The grid of points the `setUp` of discorpy's processing and
//! postprocessing tests distorts with a radial model.

use ndarray::Array2;

/// `np.arange(1, stop, dot_dist)`.
fn arange(stop: usize, dot_dist: f64) -> Vec<f64> {
    let num = ((stop as f64 - 1.0) / dot_dist).ceil() as usize;
    (0..num).map(|i| 1.0 + i as f64 * dot_dist).collect()
}

fn line(points: impl Iterator<Item = [f64; 2]>) -> Array2<f64> {
    let flat: Vec<f64> = points.flatten().collect();
    Array2::from_shape_vec((flat.len() / 2, 2), flat).unwrap()
}

/// `[[[height - y, x] for x in np.arange(1, width, dot_dist)]
///   for y in np.arange(1, height, dot_dist)]`.
pub fn hor_lines(height: usize, width: usize, dot_dist: f64) -> Vec<Array2<f64>> {
    let list_x = arange(width, dot_dist);
    arange(height, dot_dist)
        .into_iter()
        .map(|y| line(list_x.iter().map(|&x| [height as f64 - y, x])))
        .collect()
}

/// `[[[height - y, x] for y in np.arange(1, height, dot_dist)]
///   for x in np.arange(1, width, dot_dist)]`.
pub fn ver_lines(height: usize, width: usize, dot_dist: f64) -> Vec<Array2<f64>> {
    let list_y = arange(height, dot_dist);
    arange(width, dot_dist)
        .into_iter()
        .map(|x| line(list_y.iter().map(|&y| [height as f64 - y, x])))
        .collect()
}

/// Each point moved along its radius from `(x0, y0)` by the polynomial
/// `list_fact` of that radius.
pub fn distort(lines: &[Array2<f64>], x0: f64, y0: f64, list_fact: &[f64]) -> Vec<Array2<f64>> {
    lines
        .iter()
        .map(|points| {
            line(points.outer_iter().map(|p| {
                let (xu, yu) = (p[1] - x0, p[0] - y0);
                let ru = (xu * xu + yu * yu).sqrt();
                let factor: f64 = list_fact
                    .iter()
                    .enumerate()
                    .map(|(i, f)| f * ru.powi(i as i32))
                    .sum();
                [y0 + yu * factor, x0 + xu * factor]
            }))
        })
        .collect()
}
