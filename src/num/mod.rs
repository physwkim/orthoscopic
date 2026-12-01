//! Ports of the `numpy` / `scipy.optimize` numerics discorpy calls.
//!
//! Data arrays are `ndarray` views; optimiser parameter vectors are slices.

mod fsolve;
mod leastsq;
mod linalg;
mod minimize;
mod minpack;
mod poly;
mod roots;
mod stats;
mod sum;

pub use fsolve::{fsolve, FsolveStatus, Root};
pub use leastsq::{curve_fit, leastsq, LeastSquares, LeastsqStatus};
pub use linalg::lstsq;
pub use minimize::{minimize, MinimizeStatus, Minimum};
pub use poly::{polyfit, polyval};
pub use roots::{roots_quadratic, Roots};
pub use stats::{median, percentile};
pub(crate) use sum::np_sum;
