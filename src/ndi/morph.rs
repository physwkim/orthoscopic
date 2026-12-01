//! `binary_dilation`, `binary_fill_holes` (scipy `_morphology.py`).

use ndarray::{Array2, ArrayView2};

use crate::{Error, Result};

/// `scipy.ndimage.binary_dilation(mat, structure=structure, iterations=1)`;
/// non-zero is set in both arguments. The structure is centred at
/// `shape / 2`, so an even-sized one reaches one pixel further towards the
/// origin than away from it.
pub fn binary_dilation(mat: ArrayView2<f32>, structure: ArrayView2<f32>) -> Result<Array2<bool>> {
    let (sh, sw) = structure.dim();
    if sh == 0 || sw == 0 {
        return Err(Error::InvalidParam("empty structure".into()));
    }
    let (h, w) = mat.dim();
    let offsets: Vec<(isize, isize)> = structure
        .indexed_iter()
        .filter(|&(_, &s)| s != 0.0)
        .map(|((r, c), _)| {
            (
                r as isize - (sh / 2) as isize,
                c as isize - (sw / 2) as isize,
            )
        })
        .collect();
    let mut out = Array2::from_elem((h, w), false);
    for ((r, c), &v) in mat.indexed_iter() {
        if v == 0.0 {
            continue;
        }
        for &(dr, dc) in &offsets {
            let (y, x) = (r as isize + dr, c as isize + dc);
            if y >= 0 && x >= 0 && (y as usize) < h && (x as usize) < w {
                out[[y as usize, x as usize]] = true;
            }
        }
    }
    Ok(out)
}

/// `scipy.ndimage.binary_fill_holes(mat)`: sets every zero pixel that is not
/// 4-connected to the image border through zero pixels.
pub fn binary_fill_holes(mat: ArrayView2<f32>) -> Array2<bool> {
    let (h, w) = mat.dim();
    let mut filled = Array2::from_elem((h, w), true);
    let mut stack = Vec::new();
    let mut open = |y: usize, x: usize, stack: &mut Vec<(usize, usize)>| {
        if y < h && x < w && mat[[y, x]] == 0.0 && filled[[y, x]] {
            filled[[y, x]] = false;
            stack.push((y, x));
        }
    };
    for r in 0..h {
        open(r, 0, &mut stack);
        open(r, w.wrapping_sub(1), &mut stack);
    }
    for c in 0..w {
        open(0, c, &mut stack);
        open(h.wrapping_sub(1), c, &mut stack);
    }
    while let Some((y, x)) = stack.pop() {
        open(y.wrapping_sub(1), x, &mut stack);
        open(y + 1, x, &mut stack);
        open(y, x.wrapping_sub(1), &mut stack);
        open(y, x + 1, &mut stack);
    }
    filled
}
