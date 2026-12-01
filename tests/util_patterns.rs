//! The pattern generators of `util` against discorpy (fixtures from
//! `tools/gen_fixtures_util.py`): every pixel identical.

use std::path::PathBuf;

use ndarray::{Array1, Array2};
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::util::{self, Chessboard, DotPattern, LinePattern};

fn load<A: ReadNpyExt>(name: &str) -> A {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/util")
        .join(format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// `bits_hash` of the generator: position-weighted sum of the bit patterns.
fn bits_hash(mat: &Array2<f32>) -> u64 {
    mat.iter().enumerate().fold(0u64, |acc, (k, v)| {
        let weight = (k as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(1);
        acc.wrapping_add(u64::from(v.to_bits()).wrapping_mul(weight))
    })
}

#[test]
fn make_circle_mask_matches() {
    let params: Array2<f64> = load("mask_params");
    for (k, p) in params.outer_iter().enumerate() {
        let want: Array2<f32> = load(&format!("mask_{k}"));
        let got = util::make_circle_mask(p[0] as usize, p[1]);
        assert_eq!(got, want, "width {} ratio {}", p[0], p[1]);
    }
}

#[test]
fn make_dot_pattern_matches() {
    let params: Array2<i64> = load("dot_params");
    for (k, p) in params.outer_iter().enumerate() {
        let p = p.mapv(|v| v as usize);
        let want: Array2<f32> = load(&format!("dot_{k}"));
        let got = util::make_dot_pattern(&DotPattern {
            height: p[0],
            width: p[1],
            dot_distance: p[2],
            dot_size: p[3],
            margin: (p[4], p[5]),
        })
        .unwrap();
        assert_eq!(got, want, "case {k}");
    }
}

#[test]
fn make_dot_pattern_errors() {
    let opt = DotPattern {
        height: 60,
        width: 80,
        ..DotPattern::default()
    };
    // The clipped dot (7) is wider than the distance.
    assert!(util::make_dot_pattern(&DotPattern {
        dot_distance: 6,
        ..opt
    })
    .is_err());
    assert!(util::make_dot_pattern(&DotPattern {
        dot_distance: 0,
        ..opt
    })
    .is_err());
    // Under 8 pixels the dot size clips to 0 and scipy rejects the structure.
    let tiny = DotPattern {
        height: 7,
        width: 7,
        dot_distance: 2,
        dot_size: 1,
        margin: (0, 0),
    };
    assert!(util::make_dot_pattern(&tiny).is_err());
}

#[test]
fn make_line_pattern_matches() {
    let params: Array2<i64> = load("line_params");
    for (k, p) in params.outer_iter().enumerate() {
        let p = p.mapv(|v| v as usize);
        let want: Array2<f32> = load(&format!("line_{k}"));
        let got = util::make_line_pattern(&LinePattern {
            height: p[0],
            width: p[1],
            line_distance: p[2],
            line_size: p[3],
            margin: (p[4], p[5]),
        })
        .unwrap();
        assert_eq!(got, want, "case {k}");
    }
}

/// discorpy raises IndexError when only one direction has room for a line.
#[test]
fn make_line_pattern_errors() {
    let opt = LinePattern {
        height: 40,
        width: 80,
        line_distance: 10,
        line_size: 2,
        margin: (30, 5),
    };
    assert!(util::make_line_pattern(&opt).is_err());
    let opt = LinePattern {
        line_distance: 0,
        margin: (5, 5),
        ..opt
    };
    assert!(util::make_line_pattern(&opt).is_err());
}

#[test]
fn make_chessboard_matches() {
    let params: Array2<f64> = load("board_params");
    for (k, p) in params.outer_iter().enumerate() {
        let want: Array2<f32> = load(&format!("board_{k}"));
        let got = util::make_chessboard(&Chessboard {
            height: p[0] as usize,
            width: p[1] as usize,
            size: p[2] as usize,
            margin: p[3] as usize,
            margin_grayscale: p[4],
        })
        .unwrap();
        assert_eq!(got, want, "case {k}");
    }
    let zero = Chessboard {
        size: 0,
        ..Chessboard::default()
    };
    assert!(util::make_chessboard(&zero).is_err());
}

/// discorpy's default arguments (1800 x 2000), compared through a hash.
#[test]
fn default_patterns_match() {
    let want: Array1<u64> = load("default_hash");
    let dot = util::make_dot_pattern(&DotPattern::default()).unwrap();
    let line = util::make_line_pattern(&LinePattern::default()).unwrap();
    let board = util::make_chessboard(&Chessboard::default()).unwrap();
    assert_eq!(dot.dim(), (1800, 2000));
    assert_eq!(
        vec![bits_hash(&dot), bits_hash(&line), bits_hash(&board)],
        want.to_vec()
    );
}
