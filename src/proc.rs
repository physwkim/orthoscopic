//! Model calibration (`discorpy.proc.processing`).

use ndarray::{Array1, Array2};

use crate::num::lstsq;
use crate::{Error, Result};

/// Direction of a radial-distortion model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mapping {
    /// Undistorted → distorted radius.
    Backward,
    /// Distorted → undistorted radius.
    Forward,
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
    // The loop is the same in both directions: only the meaning of the input
    // radius (distorted vs undistorted) differs, which `mapping` documents.
    let _ = mapping;
    let n = list_fact.len();
    let powers = |r: f64| (0..n as i32).map(move |e| r.powi(e));
    let mut a = Vec::new();
    let mut b = Vec::new();
    for p in points.outer_iter() {
        let r = (p[1] * p[1] + p[0] * p[0]).sqrt();
        let factor: f64 = list_fact.iter().zip(powers(r)).map(|(f, p)| f * p).sum();
        if factor != 0.0 {
            a.extend(powers(factor * r));
            b.push(1.0 / factor);
        }
    }
    let rows = b.len();
    let a = Array2::from_shape_vec((rows, n), a).map_err(|e| Error::Numerical(e.to_string()))?;
    lstsq(a.view(), Array1::from(b).view(), 1e-64)
}
