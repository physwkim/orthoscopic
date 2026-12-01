//! Camera calibration and lens-distortion correction, ported from
//! [discorpy](https://github.com/DiamondLightSource/discorpy).
//!
//! Conventions, shared by every module: an image is `Array2<f32>` indexed
//! `[row, col]`; a point is `[y, x]` in `f64`; a set of points is an
//! `Array2<f64>` of shape `(n, 2)`; a group of lines is a `Vec` of such sets.

pub mod error;
pub mod ndi;
pub mod num;
pub mod ski;

pub use error::{Error, Result};
