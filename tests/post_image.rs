//! The image functions of `post` against discorpy (fixtures from
//! `tools/gen_fixtures_post.py`): unwarped images within 1e-5 relative +
//! 1e-6 absolute.

use std::path::PathBuf;

use ndarray::{s, Array, Array1, Array2, Array3, Array4, ArrayView, Dimension};
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::ndi::Mode;
use orthoscopic::post::{self, CoordMap, SliceMap};

const MODES: [(&str, Mode); 5] = [
    ("reflect", Mode::Reflect),
    ("nearest", Mode::Nearest),
    ("constant", Mode::Constant),
    ("mirror", Mode::Mirror),
    ("wrap", Mode::Wrap),
];
const MODELS: [&str; 4] = ["weak", "strong", "clipped", "long"];

fn load<A: ReadNpyExt>(name: &str) -> A {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/post")
        .join(format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// `(xcenter, ycenter, list_fact)` of a saved model.
fn model(name: &str) -> (f64, f64, Vec<f64>) {
    let m: Array1<f64> = load(name);
    (m[0], m[1], m.slice(s![2..]).to_vec())
}

/// The element furthest outside 1e-5 relative + 1e-6 absolute, if any.
fn worst<D: Dimension>(got: ArrayView<f32, D>, want: ArrayView<f32, D>) -> Option<String> {
    assert_eq!(got.shape(), want.shape(), "shape");
    let mut worst: Option<(f64, String)> = None;
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        let (g, w) = (f64::from(g), f64::from(w));
        let excess = (g - w).abs() - (1e-6 + 1e-5 * w.abs());
        if excess > 0.0 && worst.as_ref().is_none_or(|(e, _)| excess > *e) {
            worst = Some((excess, format!("element {i}: got {g}, want {w}")));
        }
    }
    worst.map(|(_, msg)| msg)
}

fn assert_close<D: Dimension>(what: &str, got: &Array<f32, D>, want: &Array<f32, D>) {
    if let Some(msg) = worst(got.view(), want.view()) {
        panic!("{what}: {msg}");
    }
}

#[test]
fn unwarp_image_backward_every_order_and_mode() {
    let mat: Array2<f32> = load("image");
    let (xc, yc, fact) = model("model_strong");
    let want: Array4<f32> = load("image_backward_strong");
    let mut failures = Vec::new();
    for order in 0..=5 {
        for (k, (tag, mode)) in MODES.into_iter().enumerate() {
            let got = post::unwarp_image_backward(mat.view(), xc, yc, &fact, order, mode).unwrap();
            if let Some(msg) = worst(got.view(), want.slice(s![order, k, .., ..])) {
                failures.push(format!("order {order} {tag}: {msg}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn unwarp_image_backward_other_models() {
    let mat: Array2<f32> = load("image");
    for name in ["weak", "clipped", "long"] {
        let (xc, yc, fact) = model(&format!("model_{name}"));
        let want: Array3<f32> = load(&format!("image_backward_{name}"));
        for (k, (order, mode)) in [(1, Mode::Reflect), (3, Mode::Constant)]
            .into_iter()
            .enumerate()
        {
            let got = post::unwarp_image_backward(mat.view(), xc, yc, &fact, order, mode).unwrap();
            assert_close(
                &format!("{name} order {order}"),
                &got,
                &want.slice(s![k, .., ..]).to_owned(),
            );
        }
    }
}

/// One map applied to several images gives what the one-shot function gives.
#[test]
fn coord_map_is_reusable() {
    let stack: Array3<f32> = load("stack");
    let (xc, yc, fact) = model("model_strong");
    let map = CoordMap::backward(40, 56, xc, yc, &fact);
    assert_eq!(map.shape(), (40, 56));
    assert_eq!(map.ys().len(), 40 * 56);
    for image in stack.outer_iter() {
        let once = post::unwarp_image_backward(image, xc, yc, &fact, 3, Mode::Nearest).unwrap();
        assert_eq!(map.apply(image, 3, Mode::Nearest).unwrap(), once);
    }
    let other = Array2::<f32>::zeros((41, 56));
    assert!(map.apply(other.view(), 1, Mode::Reflect).is_err());
    assert!(map
        .apply(stack.slice(s![0, .., ..]), 6, Mode::Reflect)
        .is_err());
}

#[test]
fn unwarp_image_forward_matches() {
    let mat: Array2<f32> = load("image");
    for name in MODELS {
        let (xc, yc, fact) = model(&format!("model_{name}"));
        let want: Array2<f32> = load(&format!("image_forward_{name}"));
        let got = post::unwarp_image_forward(mat.view(), xc, yc, &fact).unwrap();
        assert_eq!(got, want, "{name}");
    }
    assert!(post::unwarp_image_forward(mat.view(), 20.0, 20.0, &[f64::NAN]).is_err());
}

#[test]
fn unwarp_slice_backward_matches() {
    let stack: Array3<f32> = load("stack");
    let indices: Array1<i64> = load("slice_indices");
    for name in MODELS {
        let (xc, yc, fact) = model(&format!("model_{name}"));
        let want: Array3<f32> = load(&format!("slice_backward_{name}"));
        for (k, &index) in indices.iter().enumerate() {
            let got =
                post::unwarp_slice_backward(stack.view(), xc, yc, &fact, index as isize).unwrap();
            assert_close(
                &format!("{name} index {index}"),
                &got,
                &want.slice(s![k, .., ..]).to_owned(),
            );
        }
    }
}

#[test]
fn unwarp_chunk_slices_backward_matches() {
    let stack: Array3<f32> = load("stack");
    let chunks: Array2<i64> = load("chunk_indices");
    for name in MODELS {
        let (xc, yc, fact) = model(&format!("model_{name}"));
        for (k, chunk) in chunks.outer_iter().enumerate() {
            let (start, stop) = (chunk[0] as usize, chunk[1] as usize);
            let want: Array3<f32> = load(&format!("chunk_backward_{name}_{k}"));
            let got = post::unwarp_chunk_slices_backward(stack.view(), xc, yc, &fact, start, stop)
                .unwrap();
            assert_close(&format!("{name} rows {start}..={stop}"), &got, &want);
        }
    }
}

/// discorpy accepts `start > stop` (no rows) and rejects an index of
/// `height` or more.
#[test]
fn unwarp_chunk_slices_backward_index_range() {
    let stack: Array3<f32> = load("stack");
    let chunk = |start, stop| {
        post::unwarp_chunk_slices_backward(stack.view(), 27.3, 19.6, &[1.0], start, stop)
    };
    assert_eq!(chunk(20, 5).unwrap().dim(), (4, 0, 56));
    assert!(chunk(0, 40).is_err());
    assert!(chunk(40, 39).is_err());
}

/// A map built once gives the rows of the one-shot functions image by image.
#[test]
fn slice_map_is_reusable() {
    let stack: Array3<f32> = load("stack");
    let (xc, yc, fact) = model("model_strong");
    let map = SliceMap::chunk(40, 56, xc, yc, &fact, 5, 20).unwrap();
    assert_eq!(map.rows(), 16);
    let once = post::unwarp_chunk_slices_backward(stack.view(), xc, yc, &fact, 5, 20).unwrap();
    let mut rows = vec![0.0; 16 * 56];
    for (image, want) in stack.outer_iter().zip(once.outer_iter()) {
        map.apply_image(image, &mut rows).unwrap();
        assert_eq!(rows, want.iter().copied().collect::<Vec<f32>>());
    }
    let (start, stop) = map.source_rows();
    assert!(start < stop && stop <= 40);
    assert!(map.apply(stack.slice(s![.., ..39, ..])).is_err());
}

#[test]
fn correct_perspective_image_every_order_and_mode() {
    let mat: Array2<f32> = load("image");
    let coef: Array1<f64> = load("perspective_image_coef");
    let coef = coef.to_vec();
    let want: Array4<f32> = load("perspective_image");
    let mut failures = Vec::new();
    for order in 0..=5 {
        for (k, (tag, mode)) in MODES.into_iter().enumerate() {
            let got =
                post::correct_perspective_image(mat.view(), &coef, order, mode, None).unwrap();
            if let Some(msg) = worst(got.view(), want.slice(s![order, k, .., ..])) {
                failures.push(format!("order {order} {tag}: {msg}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(
        post::correct_perspective_image(mat.view(), &coef[..7], 1, Mode::Reflect, None).is_err()
    );
}

/// `_generate_perspective_map` itself, and `map_index` taking precedence
/// over `list_coef`.
#[test]
fn correct_perspective_image_with_map() {
    let mat: Array2<f32> = load("image");
    let coef: Array1<f64> = load("perspective_image_coef");
    let other: Array1<f64> = load("perspective_map_coef");
    let ys: Array1<f64> = load("perspective_map_ys");
    let xs: Array1<f64> = load("perspective_map_xs");
    let map = post::generate_perspective_map(mat.view(), &other.to_vec()).unwrap();
    assert_eq!(map.ys(), ys.as_slice().unwrap());
    assert_eq!(map.xs(), xs.as_slice().unwrap());
    let want: Array2<f32> = load("perspective_image_map");
    let got =
        post::correct_perspective_image(mat.view(), &coef.to_vec(), 1, Mode::Reflect, Some(&map))
            .unwrap();
    assert_close("map_index", &got, &want);
    assert!(post::generate_perspective_map(mat.view(), &[1.0; 9]).is_err());
}

/// `map_index` from the caller: used as given, outside the image too.
#[test]
fn correct_perspective_image_with_own_map() {
    let mat: Array2<f32> = load("image");
    let coef: Array1<f64> = load("perspective_image_coef");
    let ys: Array1<f64> = load("perspective_own_ys");
    let xs: Array1<f64> = load("perspective_own_xs");
    let (height, width) = mat.dim();
    let map = CoordMap::from_coordinates(height, width, ys.to_vec(), xs.to_vec()).unwrap();
    for (order, mode, name) in [
        (1, Mode::Reflect, "1_reflect"),
        (3, Mode::Constant, "3_constant"),
    ] {
        let want: Array2<f32> = load(&format!("perspective_image_own_{name}"));
        let got =
            post::correct_perspective_image(mat.view(), &coef.to_vec(), order, mode, Some(&map))
                .unwrap();
        assert_close(name, &got, &want);
    }
    assert!(
        CoordMap::from_coordinates(height, width, ys.to_vec(), xs.to_vec()[1..].to_vec()).is_err()
    );
}
