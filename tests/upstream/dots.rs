//! scipy's default binary dilation.

use ndarray::{array, Array2, ArrayView2};
use orthoscopic::ndi;

/// `np.float32(ndi.binary_dilation(mat, iterations=iterations))`.
pub fn dilate(mat: ArrayView2<f32>, iterations: usize) -> Array2<f32> {
    let cross = array![[0.0f32, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]];
    let mut mat = mat.to_owned();
    for _ in 0..iterations {
        mat = ndi::binary_dilation(mat.view(), cross.view())
            .unwrap()
            .mapv(|b| if b { 1.0 } else { 0.0 });
    }
    mat
}
