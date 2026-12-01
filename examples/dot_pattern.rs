//! Calibrate from a dot-pattern image and print the result:
//! `cargo run --release --example dot_pattern -- <image> [out.txt]`.
//!
//! The flow of discorpy's `examples/example_01.py` without the perspective
//! step.

use orthoscopic::ndi::Mode;
use orthoscopic::prep::preprocessing::{self as prep, Dots};
use orthoscopic::{losa, post, proc};

fn max_residual(data: &ndarray::Array2<f64>) -> f64 {
    data.column(1).iter().fold(0.0, |m, v| m.max(v.abs()))
}

fn main() -> orthoscopic::Result<()> {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: dot_pattern <image> [out.txt]");
    let num_coef = 5;

    let mat0 = losa::load_image(&path)?;
    let mat1 = prep::binarization(mat0.view(), 0.3, None, true)?;
    let (dot_size, dot_dist) = prep::calc_size_distance(mat1.view(), 0.3)?;
    let mat1 = prep::select_dots_based_size(mat1.view(), dot_size, 0.3)?;
    let mat1 = prep::select_dots_based_ratio(mat1.view(), 0.5)?;
    let hor_slope = prep::calc_hor_slope(mat1.view(), 0.3)?;
    let ver_slope = prep::calc_ver_slope(mat1.view(), 0.3)?;
    let hor =
        prep::group_dots_hor_lines(Dots::Image(mat1.view()), hor_slope, dot_dist, 0.3, 6, 0.7)?;
    let ver =
        prep::group_dots_ver_lines(Dots::Image(mat1.view()), ver_slope, dot_dist, 0.3, 6, 0.7)?;
    let hor = prep::remove_residual_dots_hor(&hor, hor_slope, 2.0)?;
    let ver = prep::remove_residual_dots_ver(&ver, ver_slope, 2.0)?;

    let (xcenter, ycenter) = proc::find_cod_coarse(&hor, &ver)?;
    let fact = proc::calc_coef_backward(&hor, &ver, xcenter, ycenter, num_coef, false, 0.3)?;
    let fact = fact.as_slice().expect("contiguous");

    let uhor = post::unwarp_line_backward(&hor, xcenter, ycenter, fact)?;
    let uver = post::unwarp_line_backward(&ver, xcenter, ycenter, fact)?;
    let res_hor = max_residual(&post::calc_residual_hor(&uhor, xcenter, ycenter)?);
    let res_ver = max_residual(&post::calc_residual_ver(&uver, xcenter, ycenter)?);
    let corrected =
        post::unwarp_image_backward(mat0.view(), xcenter, ycenter, fact, 1, Mode::Reflect)?;

    println!("dot_size {dot_size:.12e}\ndot_dist {dot_dist:.12e}");
    println!("hor_slope {hor_slope:.12e}\nver_slope {ver_slope:.12e}");
    println!("lines {} {}", hor.len(), ver.len());
    println!("xcenter {xcenter:.12e}\nycenter {ycenter:.12e}");
    for (i, f) in fact.iter().enumerate() {
        println!("factor{i} {f:.12e}");
    }
    println!("residual_hor {res_hor:.12e}\nresidual_ver {res_ver:.12e}");
    println!(
        "corrected_mean {:.12e}",
        corrected.iter().map(|&v| f64::from(v)).sum::<f64>() / corrected.len() as f64
    );
    if let Some(out) = args.next() {
        losa::save_metadata_txt(out, xcenter, ycenter, fact, true)?;
    }
    Ok(())
}
