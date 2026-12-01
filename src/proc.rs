//! Model calibration (`discorpy.proc.processing`).
//!
//! Points are `[y, x]`. discorpy keeps fitted coefficients and regenerated
//! grids in `float32`; the port rounds through `f32` at the same places so
//! results agree with discorpy to rounding error.

mod np;
mod perspective;
mod radial;
mod vanishing;

pub use perspective::{
    calc_perspective_coefficients, correct_perspective_effect,
    generate_4_source_target_perspective_points, generate_source_target_perspective_points,
    generate_undistorted_perspective_lines, regenerate_grid_points_linear,
    regenerate_grid_points_linear_from_coef, regenerate_grid_points_parabola, update_center,
};
pub use radial::{
    calc_coef_backward, calc_coef_backward_from_forward, calc_coef_forward, find_cod_bailey,
    find_cod_coarse, find_cod_fine, transform_coef_backward_and_forward,
};
pub use vanishing::{
    find_center_based_vanishing_points, find_center_based_vanishing_points_iteration,
};

/// The horizontal and the vertical lines of a grid, one `(n, 2)` array of
/// `[y, x]` points per line.
pub type GridLines = (Vec<ndarray::Array2<f64>>, Vec<ndarray::Array2<f64>>);

/// Direction of a radial-distortion or perspective model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mapping {
    /// Undistorted → distorted.
    Backward,
    /// Distorted → undistorted.
    Forward,
}

/// How the spacing of the undistorted grid is taken from the distorted one
/// (discorpy's `scale`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scale {
    Mean,
    Median,
    Min,
    Max,
    /// A multiple of the mean spacing.
    Factor(f64),
}

/// How one straight line is chosen to stand for a group of parabolas
/// (discorpy's `method`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Mean,
    Median,
    Min,
    Max,
}

/// Coordinate order of input points (discorpy's `input_order`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputOrder {
    Yx,
    Xy,
}
