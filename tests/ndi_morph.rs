//! `ndi::{binary_dilation, binary_fill_holes}` against scipy
//! (fixtures from `tools/gen_fixtures_ndi.py`).

use std::path::PathBuf;

use ndarray::Array2;
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::ndi;

fn load<A: ReadNpyExt>(name: &str) -> A {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/ndi")
        .join(format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn dilation(name: &str) {
    let seeds: Array2<f32> = load("morph_seeds");
    let structure: Array2<f32> = load(&format!("morph_structure_{name}"));
    let want: Array2<bool> = load(&format!("morph_dilated_{name}"));
    let got = ndi::binary_dilation(seeds.view(), structure.view()).unwrap();
    assert_eq!(got, want);
}

fn fill_holes(name: &str) {
    let mat: Array2<f32> = load(&format!("morph_holes_{name}_mat"));
    let want: Array2<bool> = load(&format!("morph_holes_{name}_filled"));
    assert_eq!(ndi::binary_fill_holes(mat.view()), want);
}

#[test]
fn dilation_disk5() {
    dilation("disk5");
}

/// Even-sized structure: the centre is at `size / 2`.
#[test]
fn dilation_disk4() {
    dilation("disk4");
}

#[test]
fn dilation_disk7() {
    dilation("disk7");
}

/// Asymmetric, non-square structure.
#[test]
fn dilation_lshape() {
    dilation("lshape");
}

#[test]
fn dilation_rejects_empty_structure() {
    let seeds: Array2<f32> = load("morph_seeds");
    let structure = Array2::<f32>::zeros((0, 3));
    assert!(ndi::binary_dilation(seeds.view(), structure.view()).is_err());
}

#[test]
fn fill_holes_even_border() {
    fill_holes("even_border");
}

#[test]
fn fill_holes_odd_border() {
    fill_holes("odd_border");
}

#[test]
fn fill_holes_wide_inner() {
    fill_holes("wide_inner");
}

#[test]
fn fill_holes_tall_inner() {
    fill_holes("tall_inner");
}

#[test]
fn fill_holes_rings() {
    fill_holes("rings");
}
