//! Dot-pattern segmentation and grouping (`discorpy.prep.preprocessing`).

use ndarray::{s, Array2, ArrayView2};

use crate::ndi::{self, Complex64, PadMode};
use crate::Result;

/// `_apply_fft_filter`: Gaussian low-pass in Fourier space on the padded image.
fn apply_fft_filter(
    mat: ArrayView2<f32>,
    sigma: f64,
    pad: usize,
    mode: PadMode,
) -> Result<Array2<f64>> {
    let padded = ndi::pad(mat, [(pad, pad), (pad, pad)], mode)?;
    let (height, width) = padded.dim();
    let (yc, xc) = ((height as f64 - 1.0) / 2.0, (width as f64 - 1.0) / 2.0);
    let num = 2.0 * sigma * sigma;
    // (-1)^(x+y) centres the spectrum so the window multiplies it in place.
    let sign = |y: usize, x: usize| if (x + y).is_multiple_of(2) { 1.0 } else { -1.0 };
    let shifted = Array2::from_shape_fn((height, width), |(y, x)| {
        Complex64::new(padded[[y, x]] as f64 * sign(y, x), 0.0)
    });
    let mut spec = ndi::fft2(shifted.view());
    spec.indexed_iter_mut().for_each(|((y, x), v)| {
        let (dy, dx) = (y as f64 - yc, x as f64 - xc);
        *v *= (-(dx * dx / num + dy * dy / num)).exp();
    });
    let back = ndi::ifft2(spec.view());
    Ok(Array2::from_shape_fn(
        (height - 2 * pad, width - 2 * pad),
        |(y, x)| back[[y + pad, x + pad]].re * sign(y + pad, x + pad),
    ))
}

/// Correct a non-uniform background with a Fourier Gaussian filter
/// (`normalization_fft`; discorpy defaults `sigma = 10`, `pad = 100`,
/// `PadMode::Reflect`).
pub fn normalization_fft(
    mat: ArrayView2<f32>,
    sigma: f64,
    pad: usize,
    mode: PadMode,
) -> Result<Array2<f32>> {
    let bck = apply_fft_filter(mat, sigma, pad, mode)?;
    let mean = bck.sum() / bck.len() as f64;
    Ok(Array2::from_shape_fn(mat.dim(), |i| {
        (mean * mat[i] as f64 / bck[i]) as f32
    }))
}

/// Central region of `mat` covering `ratio` (clamped to `[0.05, 1]`) of each
/// side, or of the shorter side when `square` (`_select_roi`).
pub fn select_roi(mat: ArrayView2<f32>, ratio: f64, square: bool) -> ArrayView2<f32> {
    let (height, width) = mat.dim();
    let ratio = ratio.clamp(0.05, 1.0);
    if square {
        let (ch, cw) = (height / 2, width / 2);
        let radi = (ratio * height.min(width) as f64) as usize / 2;
        mat.slice_move(s![ch - radi..ch + radi, cw - radi..cw + radi])
    } else {
        let dh = ((height as f64 - ratio * height as f64) / 2.0) as usize;
        let dw = ((width as f64 - ratio * width as f64) / 2.0) as usize;
        mat.slice_move(s![dh..height - dh, dw..width - dw])
    }
}
