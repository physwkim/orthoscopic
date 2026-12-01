//! `label`, `find_objects`, `sum`, `center_of_mass`
//! (scipy `_measurements.py`).

use std::ops::Range;

use ndarray::{Array2, ArrayView2};

use crate::{Error, Result};

/// `scipy.ndimage.label(mat)` with the default structure: non-zero pixels,
/// 4-connectivity. Labels start at 1 and are numbered by each component's
/// first pixel in row-major order, as scipy numbers them. Returns the label
/// image and the number of components.
pub fn label(mat: ArrayView2<f32>) -> (Array2<i32>, usize) {
    let (h, w) = mat.dim();
    let mut labels = Array2::<i32>::zeros((h, w));
    let mut count = 0;
    let mut stack = Vec::new();
    for r in 0..h {
        for c in 0..w {
            if mat[[r, c]] == 0.0 || labels[[r, c]] != 0 {
                continue;
            }
            count += 1;
            labels[[r, c]] = count;
            stack.push((r, c));
            while let Some((y, x)) = stack.pop() {
                let neighbours = [
                    (y.wrapping_sub(1), x),
                    (y + 1, x),
                    (y, x.wrapping_sub(1)),
                    (y, x + 1),
                ];
                for (ny, nx) in neighbours {
                    if ny < h && nx < w && mat[[ny, nx]] != 0.0 && labels[[ny, nx]] == 0 {
                        labels[[ny, nx]] = count;
                        stack.push((ny, nx));
                    }
                }
            }
        }
    }
    (labels, count as usize)
}

/// `scipy.ndimage.find_objects(labels)`: the bounding box `(rows, cols)` of
/// every label `1..=max`, entry `k` for label `k + 1`; `None` for a label
/// that does not occur.
pub fn find_objects(labels: ArrayView2<i32>) -> Vec<Option<(Range<usize>, Range<usize>)>> {
    let max = labels.iter().copied().max().unwrap_or(0).max(0) as usize;
    let mut boxes: Vec<Option<(Range<usize>, Range<usize>)>> = vec![None; max];
    for ((r, c), &l) in labels.indexed_iter() {
        if l <= 0 {
            continue;
        }
        match &mut boxes[l as usize - 1] {
            Some((rows, cols)) => {
                rows.end = r + 1;
                cols.start = cols.start.min(c);
                cols.end = cols.end.max(c + 1);
            }
            slot => *slot = Some((r..r + 1, c..c + 1)),
        }
    }
    boxes
}

/// Per-label accumulators over `min..=max` of the labels present:
/// `[sum, sum * row, sum * col]`, added in row-major order as
/// `numpy.bincount` does.
struct LabelSums {
    min: i32,
    sums: Vec<[f64; 3]>,
}

impl LabelSums {
    fn new(mat: ArrayView2<f32>, labels: ArrayView2<i32>) -> Result<Self> {
        if mat.dim() != labels.dim() {
            return Err(Error::InvalidParam(format!(
                "image shape {:?} differs from label shape {:?}",
                mat.dim(),
                labels.dim()
            )));
        }
        let Some(min) = labels.iter().copied().min() else {
            return Ok(Self {
                min: 0,
                sums: Vec::new(),
            });
        };
        let max = labels.iter().copied().max().unwrap_or(min);
        let mut sums = vec![[0.0; 3]; (i64::from(max) - i64::from(min)) as usize + 1];
        for (((r, c), &v), &l) in mat.indexed_iter().zip(labels.iter()) {
            let v = f64::from(v);
            let s = &mut sums[(i64::from(l) - i64::from(min)) as usize];
            s[0] += v;
            s[1] += v * r as f64;
            s[2] += v * c as f64;
        }
        Ok(Self { min, sums })
    }

    /// Accumulators of one label; zeros for a label that does not occur.
    fn get(&self, label: i32) -> [f64; 3] {
        usize::try_from(i64::from(label) - i64::from(self.min))
            .ok()
            .and_then(|i| self.sums.get(i))
            .copied()
            .unwrap_or([0.0; 3])
    }
}

/// `scipy.ndimage.sum(mat, labels=labels, index=index)`: the sum of `mat`
/// over each listed label, 0 for a label that does not occur.
pub fn sum_labels(
    mat: ArrayView2<f32>,
    labels: ArrayView2<i32>,
    index: &[i32],
) -> Result<Vec<f64>> {
    let sums = LabelSums::new(mat, labels)?;
    Ok(index.iter().map(|&l| sums.get(l)[0]).collect())
}

/// `scipy.ndimage.center_of_mass(mat, labels=labels, index=index)` as an
/// `(n, 2)` array of `[y, x]`. A label with zero total weight gives NaN, as
/// in scipy.
pub fn center_of_mass(
    mat: ArrayView2<f32>,
    labels: ArrayView2<i32>,
    index: &[i32],
) -> Result<Array2<f64>> {
    let sums = LabelSums::new(mat, labels)?;
    Ok(Array2::from_shape_fn((index.len(), 2), |(k, axis)| {
        let s = sums.get(index[k]);
        s[axis + 1] / s[0]
    }))
}
