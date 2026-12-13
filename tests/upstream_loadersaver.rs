//! discorpy's `tests/test_loadersaver.py`, test for test, without the tests
//! of the plot and pickle functions, which have no counterpart here. Files
//! that take h5py to write come from
//! `tools/gen_fixtures_upstream.py`; the rest are written under the target
//! folder, one folder per test where discorpy shares `./tmp/data`.
#![cfg(feature = "io")]

mod upstream {
    pub mod fixtures;
}

use std::path::{Path, PathBuf};

use ndarray::{Array2, Array3, Array4};
use orthoscopic::losa::{self, HdfData, HdfIndex};
use orthoscopic::Error;
use upstream::fixtures::{self, npy};

/// An empty `./tmp/data` for the test `name`.
fn tmp_data(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("upstream_loadersaver")
        .join(name);
    if dir.exists() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// `np.float32(np.random.rand(64, 64))`.
fn image() -> Array2<f32> {
    npy("losa_image")
}

/// `data.shape`.
fn shape(data: &HdfData) -> Vec<usize> {
    match data {
        HdfData::D2(mat) => mat.shape().to_vec(),
        HdfData::D3(mat) => mat.shape().to_vec(),
    }
}

/// `file_path + suffix`.
fn with_suffix(file_path: &Path, suffix: &str) -> PathBuf {
    let mut path = file_path.as_os_str().to_owned();
    path.push(suffix);
    PathBuf::from(path)
}

#[test]
fn test_load_image() {
    let dir = tmp_data("test_load_image");
    let file_path = dir.join("img.tif");
    losa::save_image(&file_path, image().view(), true).unwrap();
    let mat = losa::load_image(&file_path).unwrap();
    assert!(mat.dim() == (64, 64));

    let file_path = dir.join("img.png");
    losa::save_image_color(&file_path, Array3::ones((64, 64, 3)).view(), true).unwrap();
    let mat = losa::load_image(&file_path).unwrap();
    assert!(mat.dim() == (64, 64));

    assert!(losa::load_image(dir.join("img1.png")).is_err());
}

#[test]
fn test_get_hdf_information() {
    let (keys, shapes, types) =
        losa::get_hdf_information(fixtures::path("losa_info.hdf"), true).unwrap();
    // discorpy: three lists, the first of strings.
    assert!(!keys[0].is_empty());
    assert!(keys.len() == shapes.len() && keys.len() == types.len());
}

#[test]
fn test_find_hdf_key() {
    let file_path = fixtures::path("losa_key.hdf");
    let key = "entry/energy";
    let key2 = "entry/data";

    let results = losa::find_hdf_key(&file_path, key, true).unwrap();
    assert!(results.0[0] == key);

    let results = losa::find_hdf_key(&file_path, "data", true).unwrap();
    assert!(results.0[0] == key2);

    let results = losa::find_hdf_key(&file_path, "x_stage", true).unwrap();
    assert!(results.0[0] == "entry/stages/x_stage");
}

#[test]
fn test_load_hdf_file() {
    let dir = tmp_data("test_load_hdf_file");
    let f_alias = |file_path: &Path, key_path, index: HdfIndex, axis| {
        losa::load_hdf_file(file_path, key_path, &index, axis)
    };
    let data = f_alias(
        &fixtures::path("losa_2d.hdf"),
        Some("entry/data"),
        HdfIndex::All,
        0,
    )
    .unwrap();
    assert!(shape(&data) == [64, 64]);

    // discorpy fills the next three files with h5py; only their shapes and
    // keys are tested.
    let file_path = dir.join("data2.hdf");
    losa::save_hdf_file(
        &file_path,
        Array3::<f32>::zeros((32, 64, 64)).view(),
        "entry",
        true,
    )
    .unwrap();
    let data = f_alias(&file_path, None, HdfIndex::Step(0, 32, 2), 0).unwrap();
    assert!(shape(&data)[0] == 16);

    let data = f_alias(&file_path, None, HdfIndex::Step(0, 32, 2), 1).unwrap();
    assert!(shape(&data)[1] == 16);

    let data = f_alias(&file_path, None, HdfIndex::Step(0, 32, 2), 2).unwrap();
    assert!(shape(&data)[2] == 16);

    let data = f_alias(&file_path, None, HdfIndex::At(1), 0).unwrap();
    assert!(shape(&data) == [64, 64]);

    let data = f_alias(&file_path, None, HdfIndex::At(1), 1).unwrap();
    assert!(shape(&data) == [32, 64]);

    let data = f_alias(&file_path, None, HdfIndex::At(1), 2).unwrap();
    assert!(shape(&data) == [32, 64]);

    let data = f_alias(&file_path, None, HdfIndex::All, 0).unwrap();
    assert!(shape(&data) == [32, 64, 64]);

    let data = f_alias(&file_path, None, HdfIndex::Range(0, 10), 0).unwrap();
    assert!(shape(&data) == [10, 64, 64]);

    let data = f_alias(&file_path, None, HdfIndex::List(vec![1, 5, 7, 10]), 0).unwrap();
    assert!(shape(&data) == [4, 64, 64]);

    let data = f_alias(&file_path, None, HdfIndex::At(1), 1).unwrap();
    assert!(shape(&data) == [32, 64]);

    let file_path = dir.join("data3.hdf");
    losa::open_hdf_stream(&file_path, &[32, 64, 64], "entry/test", true, &[])
        .unwrap()
        .close()
        .unwrap();
    let invalid = f_alias(&file_path, None, HdfIndex::All, 0);
    assert!(matches!(invalid, Err(Error::InvalidParam(_))));
    let invalid = f_alias(&file_path, Some("entry/test1"), HdfIndex::All, 0);
    assert!(matches!(invalid, Err(Error::InvalidParam(_))));

    let file_path = dir.join("data4.hdf");
    losa::save_hdf_file(
        &file_path,
        Array4::<f32>::zeros((2, 32, 64, 64)).view(),
        "entry",
        true,
    )
    .unwrap();
    let invalid = f_alias(&file_path, None, HdfIndex::All, 0);
    assert!(matches!(invalid, Err(Error::InvalidParam(_))));
}

#[test]
fn test_load_hdf_object() {
    let file_path = fixtures::path("losa_2d.hdf");
    let data = losa::load_hdf_object(&file_path, "entry/data").unwrap();
    assert!(data.shape().unwrap() == [64, 64]);
    let invalid = losa::load_hdf_object(&file_path, "entry/data1");
    assert!(matches!(invalid, Err(Error::InvalidParam(_))));
}

#[test]
fn test_save_image() {
    let dir = tmp_data("test_save_image");
    let mat1 = image();
    // `np.float32(np.random.rand(64, 64, 3))`.
    let mat2 = Array3::from_shape_fn((64, 64, 3), |(i, j, k)| mat1[[(i + 5 * k) % 64, j]]);
    let file_path = dir.join("tmp/img.tif");
    losa::save_image(&file_path, mat1.view(), true).unwrap();
    assert!(file_path.is_file());

    let file_path = dir.join("tmp/img.tif");
    losa::save_image_color(&file_path, mat2.view(), true).unwrap();
    assert!(file_path.is_file());

    let file_path = dir.join("tmp/img.png");
    losa::save_image_color(&file_path, mat2.view(), true).unwrap();
    assert!(file_path.is_file());

    let path = losa::save_image(&file_path, mat1.view(), false).unwrap();
    assert!(path.is_file());

    let path1 = losa::save_image(&file_path, mat1.view(), false).unwrap();
    assert!(path1.is_file());
}

#[test]
fn test_save_hdf_file() {
    let dir = tmp_data("test_save_hdf_file");
    let mat = image();
    let file_path = dir.join("data2.hdf");
    losa::save_hdf_file(&file_path, mat.view(), "entry", true).unwrap();
    assert!(file_path.is_file());

    let path = losa::save_hdf_file(&file_path, mat.view(), "entry", false).unwrap();
    assert!(path != file_path);

    let file_path = dir.join("data3");
    losa::save_hdf_file(&file_path, mat.view(), "entry", true).unwrap();
    assert!(with_suffix(&file_path, ".hdf").is_file());
}

#[test]
fn test_open_hdf_stream() {
    let dir = tmp_data("test_open_hdf_stream");
    let f_alias = losa::open_hdf_stream;
    let _data_out = f_alias(dir.join("data.hdf"), &[64, 64], "entry/data", true, &[]).unwrap();

    let _data_out1 = f_alias(dir.join("data.hdf"), &[64, 64], "entry/data", false, &[]).unwrap();

    let file_path = dir.join("data2");
    let _data_out2 = f_alias(file_path.clone(), &[64, 64], "entry/data", true, &[]).unwrap();
    assert!(with_suffix(&file_path, ".hdf").is_file());

    let _data_out3 = f_alias(
        dir.join("data3.hdf"),
        &[64, 64],
        "entry/data",
        true,
        &[("entry/energy", &[25.0])],
    )
    .unwrap();

    let invalid = f_alias(
        dir.join("data4.hdf"),
        &[64, 64],
        "entry/data",
        true,
        &[("energy/entry/data", &[25.0])],
    );
    assert!(matches!(invalid, Err(Error::InvalidParam(_))));
}

#[test]
fn test_save_metadata_txt() {
    let dir = tmp_data("test_save_metadata_txt");
    let f_alias = losa::save_metadata_txt;
    let file_path = dir.join("coef.txt");
    f_alias(&file_path, 31.0, 32.0, &[1.0, 0.0], true).unwrap();
    assert!(file_path.is_file());

    let path = f_alias(&file_path, 31.0, 32.0, &[1.0, 0.0], false).unwrap();
    assert!(path != file_path);

    let file_path = dir.join("coef1");
    f_alias(&file_path, 31.0, 32.0, &[1.0, 0.0], true).unwrap();
    assert!(with_suffix(&file_path, ".txt").is_file());
}

#[test]
fn test_load_metadata_txt() {
    let file_path = tmp_data("test_load_metadata_txt").join("coef1.txt");
    losa::save_metadata_txt(&file_path, 31.0, 32.0, &[1.0, 0.0], true).unwrap();
    let (x, y, facts) = losa::load_metadata_txt(&file_path).unwrap();
    assert!(x == 31.0 && y == 32.0 && facts == [1.0, 0.0]);
}

#[test]
fn test_save_metadata_json() {
    let dir = tmp_data("test_save_metadata_json");
    let f_alias = losa::save_metadata_json;
    let file_path = dir.join("coef.json");
    f_alias(&file_path, 31.0, 32.0, &[1.0, 0.0], true).unwrap();
    assert!(file_path.is_file());

    let path = f_alias(&file_path, 31.0, 32.0, &[1.0, 0.0], false).unwrap();
    assert!(path != file_path);

    let file_path_no_ext = dir.join("coef1");
    f_alias(&file_path_no_ext, 31.0, 32.0, &[1.0, 0.0], true).unwrap();
    assert!(with_suffix(&file_path_no_ext, ".json").is_file());
}

#[test]
fn test_load_metadata_json() {
    let file_path = tmp_data("test_load_metadata_json").join("coef1.json");
    losa::save_metadata_json(&file_path, 31.0, 32.0, &[1.0, 0.0], true).unwrap();
    let (x, y, facts) = losa::load_metadata_json(&file_path).unwrap();
    assert!(x == 31.0 && y == 32.0 && facts == [1.0, 0.0]);
}
