//! Coefficient files and `find_file` of `losa` against discorpy (fixtures
//! from `tools/gen_fixtures_losa.py`): files byte for byte, numbers to the
//! bit, in both directions.
#![cfg(feature = "io")]

use std::path::{Path, PathBuf};

use ndarray::Array1;
use ndarray_npy::read_npy;
use orthoscopic::losa;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/losa")
        .join(name)
}

/// `[xcenter, ycenter, factors..]` as bit patterns, so `-0.0` counts.
fn model(name: &str) -> Vec<u64> {
    let values: Array1<f64> = read_npy(fixture(&format!("{name}.npy"))).unwrap();
    values.iter().map(|v| v.to_bits()).collect()
}

fn bits((xcenter, ycenter, list_fact): (f64, f64, Vec<f64>)) -> Vec<u64> {
    [xcenter, ycenter]
        .iter()
        .chain(&list_fact)
        .map(|v| v.to_bits())
        .collect()
}

fn floats(bits: &[u64]) -> Vec<f64> {
    bits.iter().map(|&b| f64::from_bits(b)).collect()
}

/// An empty folder under cargo's test directory.
fn scratch(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn name(path: PathBuf) -> String {
    path.file_name().unwrap().to_string_lossy().into_owned()
}

#[test]
fn load_metadata_matches() {
    for (file, expect) in [
        ("coef.txt", "meta_model"),
        ("coef_many.txt", "meta_many"),
        ("coef_dot_05.txt", "meta_dot_05"),
    ] {
        let got = losa::load_metadata_txt(fixture(file)).unwrap();
        assert_eq!(bits(got), model(expect), "{file}");
    }
    for (file, expect) in [("coef.json", "meta_model"), ("coef_many.json", "meta_many")] {
        let got = losa::load_metadata_json(fixture(file)).unwrap();
        assert_eq!(bits(got), model(expect), "{file}");
    }
    let empty = losa::load_metadata_json(fixture("coef_empty.json")).unwrap();
    assert_eq!(empty, (1.0, 2.5, vec![]));
    assert!(losa::load_metadata_txt(fixture("missing.txt")).is_err());
    assert!(losa::load_metadata_json(fixture("coef.txt")).is_err());
    assert!(losa::load_metadata_txt(fixture("coef.json")).is_err());
}

#[test]
fn save_metadata_writes_the_same_bytes() {
    let dir = scratch("losa_meta_bytes");
    for (stem, expect) in [("coef", "meta_model"), ("coef_many", "meta_many")] {
        let v = floats(&model(expect));
        let txt = losa::save_metadata_txt(dir.join(stem), v[0], v[1], &v[2..], true).unwrap();
        let want = std::fs::read(fixture(&format!("{stem}.txt"))).unwrap();
        assert!(std::fs::read(&txt).unwrap() == want, "{stem}.txt");
        let json = losa::save_metadata_json(dir.join(stem), v[0], v[1], &v[2..], true).unwrap();
        let want = std::fs::read(fixture(&format!("{stem}.json"))).unwrap();
        assert!(std::fs::read(&json).unwrap() == want, "{stem}.json");
    }
    let json = losa::save_metadata_json(dir.join("coef_empty"), 1.0, 2.5, &[], true).unwrap();
    assert_eq!(
        std::fs::read(json).unwrap(),
        std::fs::read(fixture("coef_empty.json")).unwrap()
    );
}

/// Python writes `nan` / `inf` and `NaN` / `Infinity`; the JSON ones do not
/// load here.
#[test]
fn metadata_non_finite() {
    let dir = scratch("losa_meta_non_finite");
    let fact = [f64::INFINITY, f64::NEG_INFINITY];
    let txt = losa::save_metadata_txt(dir.join("n.txt"), f64::NAN, 1.0, &fact, true).unwrap();
    assert_eq!(
        std::fs::read_to_string(&txt).unwrap(),
        "xcenter = nan\nycenter = 1.0\nfactor0 = inf\nfactor1 = -inf\n"
    );
    let (xcenter, ycenter, list_fact) = losa::load_metadata_txt(&txt).unwrap();
    assert!(xcenter.is_nan() && ycenter == 1.0 && list_fact == fact);
    let json = losa::save_metadata_json(dir.join("n.json"), f64::NAN, 1.0, &fact, true).unwrap();
    let text = std::fs::read_to_string(&json).unwrap();
    assert!(text.contains("\"xcenter\": NaN,") && text.contains("        -Infinity\n"));
    assert!(losa::load_metadata_json(&json).is_err());
}

#[test]
fn metadata_file_names() {
    let dir = scratch("losa_meta_names");
    let txt = |file: &str, overwrite| {
        name(losa::save_metadata_txt(dir.join(file), 1.0, 2.0, &[3.0], overwrite).unwrap())
    };
    assert_eq!(txt("sub/a.cfg", false), "a.txt");
    assert_eq!(txt("sub/a.cfg", false), "a_0000.txt");
    assert_eq!(txt("sub/a.cfg", false), "a_0001.txt");
    assert_eq!(txt("b.DAT", true), "b.DAT");
    let json = losa::save_metadata_json(dir.join("c.txt"), 1.0, 2.0, &[3.0], true).unwrap();
    assert_eq!(json, dir.canonicalize().unwrap().join("c.json"));
    // A relative path with `..` comes back resolved.
    let odd = dir.join("sub/../d.JSON");
    let json = losa::save_metadata_json(odd, 1.0, 2.0, &[3.0], true).unwrap();
    assert_eq!(json, dir.canonicalize().unwrap().join("d.JSON"));
}

#[test]
fn find_file_matches() {
    let dir = fixture("")
        .to_string_lossy()
        .trim_end_matches('/')
        .to_string();
    let found = |pattern: &str| losa::find_file(&format!("{dir}/{pattern}"));
    let names =
        |list: &[&str]| -> Vec<String> { list.iter().map(|n| format!("{dir}/{n}")).collect() };
    // What discorpy returns for the same pattern.
    let bmp = [
        "bit.bmp",
        "bit_inv.bmp",
        "gray.bmp",
        "pal.bmp",
        "pal4.bmp",
        "pal4_top.bmp",
        "rgb.bmp",
        "saved.bmp",
        "saved_rgb.bmp",
        "saved_rgba.bmp",
    ];
    assert_eq!(found("*.bmp").unwrap(), names(&bmp));
    let gray = ["gray16.png", "gray2.png", "gray4.png", "gray8.png"];
    assert_eq!(found("gray[0-9]*.png").unwrap(), names(&gray));
    assert_eq!(found("rgb?.png").unwrap(), names(&["rgba.png"]));
    assert_eq!(found("[!a-r]*.bmp").unwrap(), names(&bmp[7..]));
    assert_eq!(found("coef.txt").unwrap(), names(&["coef.txt"]));
    assert!(found("*.gif").is_err());
    assert!(losa::find_file("no/such/folder/*.png").is_err());
    // A Windows path typed without a raw string.
    let windows = format!("{dir}\\coef.txt");
    assert_eq!(losa::find_file(&windows).unwrap(), names(&["coef.txt"]));
}

/// Python reads with universal newlines and `str.splitlines`.
#[test]
fn load_metadata_txt_line_breaks() {
    let dir = scratch("meta_breaks");
    let path = dir.join("coef.txt");
    for text in [
        "xcenter = 1.5\rycenter = 2.5\rfactor0 = 1.0\r",
        "xcenter = 1.5\r\nycenter = 2.5\r\nfactor0 = 1.0",
        "xcenter = 1.5\nycenter = 2.5\x0cfactor0 = 1.0\n",
        "xcenter = 1.5\u{2028}ycenter = 2.5\u{85}factor0 = 1.0\x1c",
    ] {
        std::fs::write(&path, text).unwrap();
        let got = losa::load_metadata_txt(&path).unwrap();
        assert_eq!(got, (1.5, 2.5, vec![1.0]), "{text:?}");
    }
}
