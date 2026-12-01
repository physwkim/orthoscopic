//! `np.sum`.

use std::ops::Add;

/// numpy's buffer size: a reduction sees its input in runs of this length.
const NPY_BUFSIZE: usize = 8192;

/// numpy's `*_pairwise_sum` over one non-empty run: a plain loop below 8
/// elements, eight accumulators up to 128, halves above.
fn pairwise_sum<T: Copy + Add<Output = T>>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        // numpy starts from -0.0, which leaves the first element as it is.
        a[1..].iter().fold(a[0], |acc, &v| acc + v)
    } else if n <= 128 {
        let mut r = [a[0]; 8];
        r.copy_from_slice(&a[..8]);
        let (blocks, tail) = a[8..].as_chunks::<8>();
        for block in blocks {
            for (acc, &v) in r.iter_mut().zip(block) {
                *acc = *acc + v;
            }
        }
        let head = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        tail.iter().fold(head, |acc, &v| acc + v)
    } else {
        let half = n / 2 - (n / 2) % 8;
        pairwise_sum(&a[..half]) + pairwise_sum(&a[half..])
    }
}

/// `np.sum` of values in C order, in numpy's summation order: the rounding
/// of a sum decides the last bits of a mean and which side of a threshold
/// it lands on.
pub(crate) fn np_sum<T: Copy + Default + Add<Output = T>>(a: &[T]) -> T {
    a.chunks(NPY_BUFSIZE)
        .map(pairwise_sum)
        .reduce(|acc, run| acc + run)
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn np_sum_matches_sequential_below_eight() {
        let a = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7];
        assert_eq!(np_sum(&a), a.iter().fold(0.0, |s, v| s + v));
        assert_eq!(np_sum::<f64>(&[]), 0.0);
    }

    /// numpy's sum of `((arange(n, uint64) * 2654435761 % 2**32) >> 8)` as
    /// `float32` over `2**24`, which one pairwise run over the whole array
    /// misses by an ulp.
    #[test]
    fn np_sum_runs_of_the_buffer_size() {
        for (n, bits) in [(8193, 1166018253), (30011, 1181381370), (50000, 1187204923)] {
            let a: Vec<f32> = (0..n)
                .map(|i: u64| ((i * 2654435761 % (1 << 32)) >> 8) as f32 / 16777216.0)
                .collect();
            assert_eq!(np_sum(&a).to_bits(), bits, "{n}");
            assert_eq!(pairwise_sum(&a).to_bits(), bits - 1, "{n}: one run");
        }
    }
}
