//! Ports of the `numpy` / `scipy.optimize` numerics discorpy calls.
//!
//! Data arrays are `ndarray` views; optimiser parameter vectors are slices.

mod linalg;
mod poly;

pub use linalg::lstsq;
pub use poly::{polyfit, polyval};
