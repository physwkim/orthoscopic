//! Ports of the `numpy` / `scipy.optimize` numerics discorpy calls.
//!
//! Data arrays are `ndarray` views; optimiser parameter vectors are slices.

mod linalg;
mod minimize;
mod poly;
mod roots;
mod stats;

pub use linalg::lstsq;
pub use minimize::{minimize, MinimizeStatus, Minimum};
pub use poly::{polyfit, polyval};
pub use roots::{roots_quadratic, Roots};
pub use stats::{median, percentile};
