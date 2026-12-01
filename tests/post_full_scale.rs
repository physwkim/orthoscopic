//! `unwarp_image_backward` on discorpy's default dot pattern (1800 x 2000)
//! with `data/coef_dot_05.txt`; every 16th pixel is compared, within 1e-5
//! relative + 1e-6 absolute.

use std::path::PathBuf;

use ndarray::{s, Array1, Array2};
use ndarray_npy::read_npy;
use orthoscopic::ndi::Mode;
use orthoscopic::{post, util};

fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/post")
        .join(format!("{name}.npy"))
}

#[test]
fn unwarp_image_backward_full_scale() {
    let mat = util::make_dot_pattern(&util::DotPattern::default()).unwrap();
    let model: Array1<f64> = read_npy(path("lines_model_backward")).unwrap();
    let fact = model.slice(s![2..]).to_vec();
    for (name, order, mode) in [
        ("full_dot_backward", 1, Mode::Reflect),
        ("full_dot_backward_cubic", 3, Mode::Nearest),
    ] {
        let want: Array2<f32> = read_npy(path(name)).unwrap();
        let got = post::unwarp_image_backward(mat.view(), model[0], model[1], &fact, order, mode)
            .unwrap();
        let got = got.slice(s![..;16, ..;16]);
        assert_eq!(got.dim(), want.dim(), "{name}: shape");
        for ((i, &g), &w) in got.indexed_iter().zip(&want) {
            let (g, w) = (f64::from(g), f64::from(w));
            assert!(
                (g - w).abs() <= 1e-6 + 1e-5 * w.abs(),
                "{name}: element {i:?} got {g}, want {w}"
            );
        }
    }
}
