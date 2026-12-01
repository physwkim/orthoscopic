//! Applying and checking a calibrated model (`discorpy.post.postprocessing`).

use ndarray::Array2;

use crate::{Error, Result};

/// Apply the forward perspective mapping to every point of every line
/// (`correct_perspective_line`). `list_coef` holds the eight homography
/// coefficients.
pub fn correct_perspective_line(
    list_lines: &[Array2<f64>],
    list_coef: &[f64],
) -> Result<Vec<Array2<f64>>> {
    let &[c1, c2, c3, c4, c5, c6, c7, c8] = list_coef else {
        return Err(Error::InvalidParam(
            "eight perspective coefficients are required".into(),
        ));
    };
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
