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
                // skimage's bilinear_interpolation keeps `top` and `bottom`
                // in double: `1 - d` and its product are double, `d * pixel`
                // is a float product widened afterwards.
                let left = 1.0 - f64::from(dc);
                let row =
                    |r: i64| left * f64::from(pixel(r, min_c)) + f64::from(dc * pixel(r, max_c));
                let v = (1.0 - f64::from(dr)) * row(min_r) + f64::from(dr) * row(max_r);
                *sum += v as f32;
            }
        }
        for (o, &s) in out.column_mut(i).iter_mut().zip(&sums) {
            *o = s;
        }
    }
    Ok(out)
}

/// `skimage.filters.threshold_otsu(image, nbins=nbins)` for a `float32`
/// image. The result is the centre of a histogram bin; which bin wins is
/// decided in `float32` arithmetic in skimage, and the same operations are
/// done in the same order here. An image of one value returns that value.
pub fn threshold_otsu(image: ArrayView2<f32>, nbins: usize) -> Result<f32> {
    let Some(&first) = image.iter().next() else {
        return Err(Error::InvalidParam("threshold of an empty image".into()));
    };
    if image.iter().all(|&v| v == first) {
        return Ok(first);
    }
    if nbins < 2 {
        return Err(Error::InvalidParam(format!(
            "threshold_otsu needs at least 2 bins, got {nbins}"
        )));
    }
    if image.iter().any(|v| !v.is_finite()) {
        return Err(Error::Numerical(
            "threshold_otsu: image has non-finite values".into(),
        ));
    }
    let min = image.iter().copied().fold(f32::INFINITY, f32::min);
    let max = image.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    // numpy.histogram: edges from a float64 linspace rounded to float32,
    // bin guess in float32, then corrected against the rounded edges.
    let step = (f64::from(max) - f64::from(min)) / nbins as f64;
    let mut edges: Vec<f32> = (0..nbins)
        .map(|i| (i as f64 * step + f64::from(min)) as f32)
        .collect();
    edges.push(max);
    let denom = max - min;
    let mut hist = vec![0u64; nbins];
    for &a in image {
        let mut bin = (((a - min) / denom) * nbins as f32) as usize;
        if bin == nbins {
            bin -= 1;
        }
        if a < edges[bin] {
            bin -= 1;
        }
        if a >= edges[bin + 1] && bin != nbins - 1 {
            bin += 1;
        }
        hist[bin] += 1;
    }

    let counts: Vec<f32> = hist.iter().map(|&n| n as f32).collect();
    let centers: Vec<f32> = edges.windows(2).map(|e| (e[0] + e[1]) / 2.0).collect();
    let cumsum = |values: &mut dyn Iterator<Item = f32>| -> Vec<f32> {
        values
            .scan(0.0f32, |acc, v| {
                *acc += v;
                Some(*acc)
            })
            .collect()
    };
    let moments = || counts.iter().zip(&centers).map(|(&n, &c)| n * c);
    let weight1 = cumsum(&mut counts.iter().copied());
    let sum1 = cumsum(&mut moments());
    // Cumulated from the last bin; entry `k` belongs to bin `nbins - 1 - k`.
    let weight2 = cumsum(&mut counts.iter().rev().copied());
    let sum2 = cumsum(&mut moments().rev());

    let mut best = (0, f32::NEG_INFINITY);
    for i in 0..nbins - 1 {
        let k = nbins - 2 - i;
        let diff = sum1[i] / weight1[i] - sum2[k] / weight2[k];
        let variance = weight1[i] * weight2[k] * (diff * diff);
        // An empty first bin (edges that coincide in f32) gives 0/0, and
        // numpy's argmax returns the first NaN.
        if variance.is_nan() {
            best.0 = i;
            break;
        }
        if variance > best.1 {
            best = (i, variance);
        }
    }
    Ok(centers[best.0])
}

/// The integer label skimage sees in a float image (C truncation).
fn label_of(v: f32) -> i64 {
    v as i64
}

/// `skimage.segmentation.clear_border(mat)`: zeroes every 8-connected
/// component of equal label that touches the image border. As skimage labels
/// the image after truncating it to integers, a pixel in `(-1, 1)` counts as
/// background and comes back as 0 as well.
pub fn clear_border(mat: ArrayView2<f32>) -> Array2<f32> {
    let (h, w) = mat.dim();
    let mut out = mat.mapv(|v| if label_of(v) == 0 { 0.0 } else { v });
    let mut stack = Vec::new();
    for r in 0..h {
        for c in 0..w {
            let on_border = r == 0 || c == 0 || r == h - 1 || c == w - 1;
            if !on_border || out[[r, c]] == 0.0 {
                continue;
            }
            let label = label_of(mat[[r, c]]);
            out[[r, c]] = 0.0;
            stack.push((r, c));
            while let Some((y, x)) = stack.pop() {
                for ny in y.saturating_sub(1)..(y + 2).min(h) {
                    for nx in x.saturating_sub(1)..(x + 2).min(w) {
                        if out[[ny, nx]] != 0.0 && label_of(mat[[ny, nx]]) == label {
                            out[[ny, nx]] = 0.0;
                            stack.push((ny, nx));
                        }
                    }
                }
            }
        }
    }
    out
}

/// Grey erosion (`pick = f32::min`) or dilation (`f32::max`) with
/// `skimage.morphology.disk(1)`, the 4-neighbour cross. Reflecting the
/// border, as skimage does, only repeats the centre pixel, so neighbours
/// outside the image are skipped.
fn cross_filter(mat: ArrayView2<f32>, pick: fn(f32, f32) -> f32) -> Array2<f32> {
    let (h, w) = mat.dim();
    Array2::from_shape_fn((h, w), |(r, c)| {
        let mut v = mat[[r, c]];
        if r > 0 {
            v = pick(v, mat[[r - 1, c]]);
        }
        if r + 1 < h {
            v = pick(v, mat[[r + 1, c]]);
        }
        if c > 0 {
            v = pick(v, mat[[r, c - 1]]);
        }
        if c + 1 < w {
            v = pick(v, mat[[r, c + 1]]);
        }
        v
    })
}

/// `skimage.morphology.opening(mat, skimage.morphology.disk(1))`.
pub fn opening_disk1(mat: ArrayView2<f32>) -> Array2<f32> {
    let eroded = cross_filter(mat, f32::min);
    cross_filter(eroded.view(), f32::max)
}

/// `(axis_major_length, axis_minor_length)` of
/// `skimage.measure.regionprops(mat)[0]`: the region is every pixel carrying
/// the smallest positive label, connected or not. An image without a
/// positive label is an error (skimage raises `IndexError`).
pub fn axis_lengths(mat: ArrayView2<f32>) -> Result<(f64, f64)> {
    let Some(label) = mat.iter().map(|&v| label_of(v)).filter(|&l| l > 0).min() else {
        return Err(Error::InvalidParam(
            "axis_lengths: image has no labelled region".into(),
        ));
    };
    let region = || {
        mat.indexed_iter()
            .filter(move |&(_, &v)| label_of(v) == label)
            .map(|((r, c), _)| (r as f64, c as f64))
    };
    let (mut area, mut sum_r, mut sum_c) = (0.0, 0.0, 0.0);
    for (r, c) in region() {
        area += 1.0;
        sum_r += r;
        sum_c += c;
    }
    let (mean_r, mean_c) = (sum_r / area, sum_c / area);
    let (mut mu20, mut mu02, mut mu11) = (0.0, 0.0, 0.0);
    for (r, c) in region() {
        let (dr, dc) = (r - mean_r, c - mean_c);
        mu20 += dr * dr;
        mu02 += dc * dc;
        mu11 += dr * dc;
    }
    // Eigenvalues of the inertia tensor [[mu02, -mu11], [-mu11, mu20]] / area.
    let (a, d, b) = (mu02 / area, mu20 / area, mu11 / area);
    let mean = (a + d) / 2.0;
    let spread = ((a - d) / 2.0).hypot(b);
    let major = 4.0 * (mean + spread).max(0.0).sqrt();
    let minor = 4.0 * (mean - spread).max(0.0).sqrt();
    Ok((major, minor))
}
