//! discorpy's `tests/test_postprocessing.py`, test for test.

mod upstream {
    pub mod dots;
    pub mod grid;
}

use ndarray::{s, Array1, Array2, Array3, ArrayView1, ArrayView2, Axis};
use orthoscopic::ndi::{self, Extend, Mode};
use orthoscopic::num::polyfit;
use orthoscopic::post;
use orthoscopic::proc::{self, Mapping, Scale};
use upstream::dots::dilate;
use upstream::grid;

const X0: f64 = 33.5;
const Y0: f64 = 35.5;
const HEI: usize = 64;
const WID: usize = 64;
const DOT_DIST: f64 = 2.0;
const LIST_FACT: [f64; 2] = [1.0, -2.0e-3];
const LIST_FFACT: [f64; 2] = [1.0, 2.0e-3];

/// `setUp`'s `self.list_lines`.
fn list_lines() -> Vec<Array2<f64>> {
    grid::hor_lines(HEI, WID, DOT_DIST)
}

/// `setUp`'s `self.list_dlines`.
fn list_dlines() -> Vec<Array2<f64>> {
    grid::distort(&list_lines(), X0, Y0, &LIST_FACT)
}

/// The largest distance, along either axis, between two sets of lines.
fn max_error(list_clines: &[Array2<f64>], list_lines: &[Array2<f64>]) -> f64 {
    assert_eq!(list_clines.len(), list_lines.len());
    list_clines
        .iter()
        .zip(list_lines)
        .flat_map(|(cline, line)| (cline - line).into_iter())
        .fold(0.0, |max, v| v.abs().max(max))
}

fn max(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(f64::NEG_INFINITY, f64::max)
}

/// The square both image tests unwarp: `mat[4:-3, 4:-3] = 1.0`.
fn square() -> Array2<f32> {
    let mut mat = Array2::zeros((HEI, WID));
    mat.slice_mut(s![4..HEI - 3, 4..WID - 3]).fill(1.0);
    mat
}

/// `vals = np.mean(mat_warp, axis=0)[11:-10]`, then the assertion both image
/// tests make on it.
fn assert_bulges(mat_warp: ArrayView2<f32>) {
    let vals = mat_warp.mean_axis(Axis(0)).unwrap();
    let vals = vals.slice(s![11..vals.len() - 10]);
    let pos = vals.len() / 2;
    assert!(vals[0] < vals[pos] && vals[vals.len() - 1] < vals[pos]);
}

/// The stack of ten images of dilated columns both slice tests unwarp.
fn stripes() -> Array3<f32> {
    let mut mat = Array2::<f32>::zeros((HEI, WID));
    mat.slice_mut(s![.., 6..WID - 8;8]).fill(1.0);
    let mat = dilate(mat.view(), 1);
    let mut mat3d = Array3::zeros((10, HEI, WID));
    for mut image in mat3d.outer_iter_mut() {
        image.assign(&mat);
    }
    mat3d
}

/// `np.max(a - b)`.
fn max_diff(a: ArrayView2<f32>, b: ArrayView2<f32>) -> f32 {
    assert_eq!(a.dim(), b.dim());
    a.iter()
        .zip(b)
        .fold(f32::NEG_INFINITY, |max, (a, b)| max.max(a - b))
}

/// `np.polyfit(x, y, 1)[0]`.
fn slope(x: ArrayView1<f64>, y: ArrayView1<f64>) -> f64 {
    polyfit(x, y, 1).unwrap()[0]
}

/// A line of `num` points `[f(i), i]`, or `[i, f(i)]` when `vertical`.
fn line(num: usize, vertical: bool, f: impl Fn(f64) -> f64) -> Array2<f64> {
    Array2::from_shape_fn((num, 2), |(i, k)| {
        let i = i as f64;
        if (k == 0) == vertical {
            i
        } else {
            f(i)
        }
    })
}

/// The forward and the backward perspective coefficients of the lines.
fn perspective_coefs(
    list_hor_lines: &[Array2<f64>],
    list_ver_lines: &[Array2<f64>],
) -> (Array1<f64>, Array1<f64>) {
    let (source_points, target_points) = proc::generate_source_target_perspective_points(
        list_hor_lines,
        list_ver_lines,
        false,
        Scale::Mean,
        false,
    )
    .unwrap();
    let f_alias1 = proc::calc_perspective_coefficients;
    let pers_fcoef = f_alias1(&source_points, &target_points, Mapping::Forward).unwrap();
    let pers_bcoef = f_alias1(&source_points, &target_points, Mapping::Backward).unwrap();
    (pers_fcoef, pers_bcoef)
}

#[test]
fn test_unwarp_line_forward() {
    let list_clines = post::unwarp_line_forward(&list_dlines(), X0, Y0, &LIST_FFACT).unwrap();
    let error = max_error(&list_clines, &list_lines());
    assert!(error <= 1.0);
}

#[test]
fn test_unwarp_line_backward() {
    let list_clines = post::unwarp_line_backward(&list_dlines(), X0, Y0, &LIST_FACT).unwrap();
    let error = max_error(&list_clines, &list_lines());
    assert!(error <= 1.0);
}

#[test]
fn test_unwarp_image_backward() {
    let (x0, y0) = ((WID / 2) as f64, (HEI / 2) as f64);
    let list_fact = [1.0, 3.0e-3];
    let mat = square();
    let mat_warp =
        post::unwarp_image_backward(mat.view(), x0, y0, &list_fact, 1, Mode::Reflect).unwrap();
    assert_bulges(mat_warp.view());
}

#[test]
fn test_unwarp_image_forward() {
    let (x0, y0) = ((WID / 2) as f64, (HEI / 2) as f64);
    let list_fact = [1.0, -6.0e-3];
    let mat = square();
    let mat_warp = post::unwarp_image_forward(mat.view(), x0, y0, &list_fact).unwrap();
    let mat_warp = ndi::gaussian_filter(mat_warp.view(), 2.0, Extend::Reflect).unwrap();
    assert_bulges(mat_warp.view());
}

#[test]
fn test_unwarp_slice_backward() {
    let (x0, y0) = (WID / 2, HEI / 2);
    let list_fact = [1.0, 3.0e-3];
    let mat3d = stripes();
    let slice_warp =
        post::unwarp_slice_backward(mat3d.view(), x0 as f64, y0 as f64, &list_fact, y0 as isize)
            .unwrap();
    let error = max_diff(mat3d.index_axis(Axis(1), y0), slice_warp.view());
    assert!(error > 0.1);
}

#[test]
fn test_unwarp_chunk_slice_backward() {
    let (x0, y0) = (WID / 2, HEI / 2);
    let list_fact = [1.0, 3.0e-3];
    let mat3d = stripes();
    let chunk_warp = post::unwarp_chunk_slices_backward(
        mat3d.view(),
        x0 as f64,
        y0 as f64,
        &list_fact,
        y0 - 5,
        y0 + 5,
    )
    .unwrap();
    let last = chunk_warp.len_of(Axis(1)) - 1;
    let error1 = max_diff(
        mat3d.index_axis(Axis(1), y0 - 5),
        chunk_warp.index_axis(Axis(1), 0),
    );
    let error2 = max_diff(
        mat3d.index_axis(Axis(1), y0 + 5),
        chunk_warp.index_axis(Axis(1), last),
    );
    assert!(error1 > 0.1 && error2 > 0.1);
}

#[test]
fn test_calc_residual_hor() {
    let list_clines = post::unwarp_line_forward(&list_dlines(), X0, Y0, &LIST_FFACT).unwrap();
    let list_res = post::calc_residual_hor(&list_clines, X0, Y0).unwrap();
    let check = post::check_distortion(list_res.view());
    let error = max(list_res.column(1).iter().copied());
    assert!(error < 0.5 && !check);
}

#[test]
fn test_calc_residual_ver() {
    let list_fact = [1.0, -2.0e-2];
    let list_ver_lines = grid::ver_lines(HEI, WID, 2.0);
    let list_ver_dlines = grid::distort(&list_ver_lines, X0, Y0, &list_fact);

    let list_ver_clines = post::unwarp_line_backward(&list_ver_dlines, X0, Y0, &list_fact).unwrap();
    let list_res = post::calc_residual_ver(&list_ver_clines, X0, Y0).unwrap();
    let check = post::check_distortion(list_res.view());
    let error = max(list_res.column(1).iter().copied());
    assert!(error > 1.0 && check);
}

#[test]
fn test_correct_perspective_line() {
    let hor_line1 = line(32, false, |i| 10.0 + 2.0 * i / 32.0);
    let hor_line2 = line(32, false, |i| 26.0 - 5.0 * i / 32.0);
    let list_hor_lines = [hor_line1, hor_line2];
    let ver_line1 = line(32, true, |i| 0.0 + 3.0 * i / 32.0);
    let ver_line2 = line(32, true, |i| 20.0 - 3.0 * i / 32.0);
    let list_ver_lines = [ver_line1, ver_line2];

    let (pers_fcoef, pers_bcoef) = perspective_coefs(&list_hor_lines, &list_ver_lines);
    let (pers_fcoef, pers_bcoef) = (
        pers_fcoef.as_slice().unwrap(),
        pers_bcoef.as_slice().unwrap(),
    );

    let f_alias2 = post::correct_perspective_line;
    let list_hor_clines = f_alias2(&list_hor_lines, pers_fcoef).unwrap();
    let list_ver_clines = f_alias2(&list_ver_lines, pers_fcoef).unwrap();
    let list_hor_dlines = f_alias2(&list_hor_clines, pers_bcoef).unwrap();
    let list_ver_dlines = f_alias2(&list_ver_clines, pers_bcoef).unwrap();

    let val = 1.0e-6;
    for (line, dline) in list_hor_lines.iter().zip(&list_hor_dlines) {
        let h_slope_a = slope(line.column(1), line.column(0));
        let h_slope_b = slope(dline.column(1), dline.column(0));
        assert!((h_slope_a - h_slope_b).abs() < val);
    }
    for (line, dline) in list_ver_lines.iter().zip(&list_ver_dlines) {
        let v_slope_a = slope(line.column(0), line.column(1));
        let v_slope_b = slope(dline.column(0), dline.column(1));
        assert!((v_slope_a - v_slope_b).abs() < val);
    }
}

#[test]
fn test_correct_perspective_image() {
    let hor_line1 = line(64, false, |i| 10.0 + 2.0 * i / 32.0);
    let hor_line2 = line(64, false, |i| 60.0 - 5.0 * i / 32.0);
    let list_hor_lines = [hor_line1, hor_line2];
    let ver_line1 = line(64, true, |i| 5.0 + 3.0 * i / 32.0);
    let ver_line2 = line(64, true, |i| 60.0 - 3.0 * i / 32.0);
    let list_ver_lines = [ver_line1, ver_line2];

    let (pers_fcoef, pers_bcoef) = perspective_coefs(&list_hor_lines, &list_ver_lines);
    let (pers_fcoef, pers_bcoef) = (
        pers_fcoef.as_slice().unwrap(),
        pers_bcoef.as_slice().unwrap(),
    );

    let mut mat = Array2::<f32>::zeros((64, 64));
    let (pos1, pos2) = (10, 45);
    mat.row_mut(pos1).fill(1.0);
    mat.row_mut(pos2).fill(0.5);
    let num_positive = |list: &Array1<f32>| list.iter().filter(|&&v| v > 0.0).count();
    // `np.argmax`: the first of the largest.
    let argmax = |list: &Array1<f32>| {
        (0..list.len()).fold(0, |best, i| if list[i] > list[best] { i } else { best })
    };
    let list0 = mat.mean_axis(Axis(1)).unwrap();
    let num0 = num_positive(&list0);
    let max_pos0 = argmax(&list0);

    let mat_cor1 =
        post::correct_perspective_image(mat.view(), pers_bcoef, 1, Mode::Reflect, None).unwrap();
    let list1 = mat_cor1.mean_axis(Axis(1)).unwrap();
    let num1 = num_positive(&list1);
    assert!(num1 > num0);

    let mat_cor2 =
        post::correct_perspective_image(mat_cor1.view(), pers_fcoef, 1, Mode::Reflect, None)
            .unwrap();
    let list2 = mat_cor2.mean_axis(Axis(1)).unwrap();
    let max_pos2 = argmax(&list2);
    assert!(max_pos0 == max_pos2);
}
