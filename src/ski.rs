//! Ports of the `skimage` routines discorpy calls.

use ndarray::{Array2, ArrayView2};

use crate::{Error, Result};

/// `skimage.transform.radon(image, theta=theta_deg, circle=circle)` for a
/// `float32` image: one column per angle (degrees), `N` rows where `N` is
/// the side of the squared image (`min(shape)` when `circle`, else
/// `ceil(sqrt(2) * max(shape))`).
///
/// skimage rotates with its `float32` warp, so the sampling coordinates are
/// computed in `f32` here too; near pixel boundaries that decides which
/// samples are blended. With `circle` the image is cropped to a centred
/// square and, as in skimage, not masked to the inscribed circle.
pub fn radon(image: ArrayView2<f32>, theta_deg: &[f64], circle: bool) -> Result<Array2<f32>> {
    let (h, w) = image.dim();
    if h == 0 || w == 0 {
        return Err(Error::InvalidParam("radon of an empty image".into()));
    }
    // The squared image, row-major, and its side.
    let (img, n) = if circle {
        let n = h.min(w);
        let (r0, c0) = ((h - n).div_ceil(2), (w - n).div_ceil(2));
        let mut img = Vec::with_capacity(n * n);
        for r in r0..r0 + n {
            img.extend((c0..c0 + n).map(|c| image[[r, c]]));
        }
        (img, n)
    } else {
        let diagonal = std::f64::consts::SQRT_2 * h.max(w) as f64;
        let pad = |s: usize| (diagonal - s as f64).ceil() as usize;
        let before = |s: usize| (s + pad(s)) / 2 - s / 2;
        let n = h + pad(h);
        let mut img = vec![0.0f32; n * n];
        for ((r, c), &v) in image.indexed_iter() {
            img[(r + before(h)) * n + c + before(w)] = v;
        }
        (img, n)
    };
    let pixel = |r: i64, c: i64| {
        if r < 0 || c < 0 || r >= n as i64 || c >= n as i64 {
            0.0
        } else {
            img[r as usize * n + c as usize]
        }
    };

    let center = (n / 2) as f64;
    let mut out = Array2::<f32>::zeros((n, theta_deg.len()));
    let mut sums = vec![0.0f32; n];
    for (i, &deg) in theta_deg.iter().enumerate() {
        let (sin, cos) = (deg * (std::f64::consts::PI / 180.0)).sin_cos();
        let m = [
            [cos as f32, sin as f32, (-center * (cos + sin - 1.0)) as f32],
            [
                -sin as f32,
                cos as f32,
                (-center * (cos - sin - 1.0)) as f32,
            ],
        ];
        // skimage's warp drops the cross terms only when both are exactly 0.
        let metric = m[0][1] == 0.0 && m[1][0] == 0.0;
        sums.fill(0.0);
        for tfr in 0..n {
            let y = tfr as f32;
            for (tfc, sum) in sums.iter_mut().enumerate() {
                let x = tfc as f32;
                let (c, r) = if metric {
                    (m[0][0] * x + m[0][2], m[1][1] * y + m[1][2])
                } else {
                    (
                        m[0][0] * x + m[0][1] * y + m[0][2],
                        m[1][0] * x + m[1][1] * y + m[1][2],
                    )
                };
                let (min_r, min_c) = (r.floor() as i64, c.floor() as i64);
                let (max_r, max_c) = (r.ceil() as i64, c.ceil() as i64);
                let (dr, dc) = (r - min_r as f32, c - min_c as f32);
                let top = (1.0 - dc) * pixel(min_r, min_c) + dc * pixel(min_r, max_c);
                let bottom = (1.0 - dc) * pixel(max_r, min_c) + dc * pixel(max_r, max_c);
                let v = f64::from(1.0 - dr) * f64::from(top) + f64::from(dr) * f64::from(bottom);
                *sum += v as f32;
            }
        }
        for (o, &s) in out.column_mut(i).iter_mut().zip(&sums) {
            *o = s;
        }
    }
    Ok(out)
}
