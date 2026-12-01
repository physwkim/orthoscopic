//! discorpy's `tests/test_utility.py`, test for test.

use ndarray::{s, Array2, Array3};
use orthoscopic::ndi::{Mode, PadMode};
use orthoscopic::proc::{self, Mapping};
use orthoscopic::util::{
    self, Chessboard, DotPattern, LinePattern, OutputOrder, Pad, UnwarpColorOptions,
};

/// `np.mean(mat)`.
fn mean<'a>(mat: impl IntoIterator<Item = &'a f32>) -> f64 {
    let (sum, num) = mat.into_iter().fold((0.0, 0usize), |(sum, num), &v| {
        (sum + f64::from(v), num + 1)
    });
    sum / num as f64
}

#[test]
fn test_make_circle_mask() {
    let (width, ratio) = (10, 0.5);
    let mask = util::make_circle_mask(width, ratio);
    assert!(mask.dim() == (width, width) && mean(&mask) > 0.0);
}

#[test]
fn test_make_dot_pattern() {
    let (height, width) = (10, 20);
    let (dot_distance, dot_size, margin) = (2, 3, 1);
    let pattern = util::make_dot_pattern(&DotPattern {
        height,
        width,
        dot_distance,
        dot_size,
        margin: (margin, margin),
    })
    .unwrap();
    assert!(pattern.dim() == (height, width) && mean(&pattern) > 0.0);
}

#[test]
fn test_make_line_pattern() {
    let (height, width) = (10, 20);
    let (line_distance, line_size, margin) = (2, 3, 1);
    let pattern = util::make_line_pattern(&LinePattern {
        height,
        width,
        line_distance,
        line_size,
        margin: (margin, margin),
    })
    .unwrap();
    assert!(pattern.dim() == (height, width) && mean(&pattern) > 0.0);
}

#[test]
fn test_make_chessboard() {
    let (height, width) = (10, 20);
    let (size, margin) = (2, 1);
    let margin_grayscale = 0.5;
    let chessboard = util::make_chessboard(&Chessboard {
        height,
        width,
        size,
        margin,
        margin_grayscale,
    })
    .unwrap();
    assert_eq!(chessboard.dim(), (height, width));
    assert!(mean(&chessboard) > 0.0);
}

#[test]
fn test_find_point_to_point() {
    let points = [3.0, 5.0];
    let (xcenter, ycenter) = (4.0, 4.0);
    let list_fact = [1.0, 0.5];
    let [xo, yo] = util::find_point_to_point(points, xcenter, ycenter, &list_fact, OutputOrder::Xy);
    assert!((xo - 5.7).abs() < 0.1);
    assert!((yo - 2.3).abs() < 0.1);
}

/// Ones with a border of five zeros on every side of each channel.
fn framed(height: usize, width: usize, channel: usize) -> Array3<f32> {
    let mut mat = Array3::zeros((height, width, channel));
    mat.slice_mut(s![5..height - 5, 5..width - 5, ..]).fill(1.0);
    mat
}

#[test]
fn test_unwarp_color_image_backward() {
    let (height, width, channel) = (40, 60, 3);
    // discorpy's 2-D image is a one-channel stack here.
    let mat = framed(height, width, 1);
    let (xcenter, ycenter) = (30.0, 20.0);
    let list_fact = [1.0, 0.5];
    let opt = |pad| UnwarpColorOptions {
        order: 1,
        mode: Mode::Constant,
        pad,
        pad_mode: PadMode::Constant,
    };
    let f_alias = util::unwarp_color_image_backward;
    let corrected_mat = f_alias(mat.view(), xcenter, ycenter, &list_fact, &opt(Pad::None)).unwrap();
    assert_eq!(corrected_mat.dim(), (height, width, 1));
    assert!(mean(&corrected_mat) < 1.0);

    let list_fact3 = [1.0, 0.1, 0.01];
    let reference = Array2::from_shape_fn((4 * 6, 2), |(n, k)| {
        if k == 0 {
            (n / 6 * 10) as f64 - ycenter
        } else {
            (n % 6 * 10) as f64 - xcenter
        }
    });
    let list_tfact =
        proc::transform_coef_backward_and_forward(&list_fact3, Mapping::Backward, Some(&reference))
            .unwrap();
    let list_tfact = list_tfact.as_slice().unwrap();
    let corrected_mat = f_alias(mat.view(), xcenter, ycenter, list_tfact, &opt(Pad::Auto)).unwrap();
    assert!(corrected_mat.dim() != (height, width, 1));

    let corrected_mat =
        f_alias(mat.view(), xcenter, ycenter, list_tfact, &opt(Pad::All(10))).unwrap();
    assert!(corrected_mat.dim() == (height + 20, width + 20, 1));

    let pad = Pad::Sides {
        top: 10,
        bottom: 20,
        left: 5,
        right: 5,
    };
    let corrected_mat = f_alias(mat.view(), xcenter, ycenter, list_tfact, &opt(pad)).unwrap();
    assert!(corrected_mat.dim() == (height + 30, width + 10, 1));

    let mat = framed(height, width, channel);
    let corrected_mat = f_alias(mat.view(), xcenter, ycenter, &list_fact, &opt(Pad::None)).unwrap();
    assert_eq!(corrected_mat.dim(), (height, width, channel));
    assert!(mean(&corrected_mat) < 1.0);

    let corrected_mat =
        f_alias(mat.view(), xcenter, ycenter, &list_fact, &opt(Pad::All(10))).unwrap();
    assert_eq!(corrected_mat.dim(), (height + 20, width + 20, channel));
    assert!(mean(&corrected_mat) < 1.0);
}
