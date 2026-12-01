//! numpy's `assert_almost_equal`.

use ndarray::{ArrayView, Dimension};

/// `np.testing.assert_almost_equal(actual, desired, decimal)`:
/// `|desired - actual| < 1.5 * 10^-decimal` element by element.
#[track_caller]
pub fn assert_almost_equal<D: Dimension>(
    actual: ArrayView<f64, D>,
    desired: ArrayView<f64, D>,
    decimal: i32,
) {
    assert_eq!(actual.shape(), desired.shape());
    let tol = 1.5 * 10f64.powi(-decimal);
    for (a, d) in actual.iter().zip(desired.iter()) {
        assert!((d - a).abs() < tol, "{actual:?} != {desired:?}");
    }
}
