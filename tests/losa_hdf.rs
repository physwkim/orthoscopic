//! The HDF5 functions of `losa` against discorpy / h5py (fixtures from
//! `tools/gen_fixtures_losa.py`); loaded data is compared to the bit.
#![cfg(feature = "io")]

use std::path::{Path, PathBuf};

use ndarray::{s, Array2, Array3, ArrayD};
use ndarray_npy::{read_npy, ReadNpyExt};
use orthoscopic::losa::{self, HdfData, HdfIndex, HdfInfo};
use serde_json::Value;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/losa")
        .join(name)
}

fn npy<A: ReadNpyExt>(name: &str) -> A {
    let path = fixture(&format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn json(name: &str) -> Value {
    serde_json::from_str(&std::fs::read_to_string(fixture(name)).unwrap()).unwrap()
}

/// Where the files go that `gen_fixtures_losa.py --check` reads back.
fn written(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("losa_written");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn dynamic(data: HdfData) -> ArrayD<f32> {
    match data {
        HdfData::D2(mat) => mat.into_dyn(),
        HdfData::D3(mat) => mat.into_dyn(),
    }
}

fn load(file: &str, key: Option<&str>, index: &HdfIndex, axis: isize) -> ArrayD<f32> {
    dynamic(losa::load_hdf_file(fixture(file), key, index, axis).unwrap())
}

/// A listing saved by the generator.
fn listing(value: &Value) -> HdfInfo {
    let items = |key: &str| value[key].as_array().unwrap().clone();
    let keys = items("keys")
        .iter()
        .map(|k| k.as_str().unwrap().to_string())
        .collect();
    let shapes = items("shapes")
        .iter()
        .map(|shape| {
            shape.as_array().map(|dims| {
                dims.iter()
                    .map(|d| d.as_u64().unwrap() as usize)
                    .collect::<Vec<usize>>()
            })
        })
        .collect();
    let types = items("types")
        .iter()
        .map(|t| t.as_str().map(str::to_string))
        .collect();
    (keys, shapes, types)
}

fn index_of(value: &Value) -> HdfIndex {
    let int = |v: &Value| v.as_i64().unwrap() as isize;
    match value {
        Value::Null => HdfIndex::All,
        Value::Array(list) => match list.as_slice() {
            [start, stop] => HdfIndex::Range(int(start), int(stop)),
            [start, stop, step] => HdfIndex::Step(int(start), int(stop), int(step)),
            list => HdfIndex::List(list.iter().map(int).collect()),
        },
        value => HdfIndex::At(int(value)),
    }
}

#[test]
fn get_hdf_information_matches() {
    let want = json("hdf_info.json");
    let got = losa::get_hdf_information(fixture("data.hdf"), false).unwrap();
    assert_eq!(got, listing(&want["info"]));
    let got = losa::find_hdf_key(fixture("data.hdf"), "data", true).unwrap();
    assert_eq!(got, listing(&want["find_data"]));
    let none = losa::find_hdf_key(fixture("data.hdf"), "no such key", true).unwrap();
    assert!(none.0.is_empty() && none.1.is_empty() && none.2.is_empty());
    assert!(losa::get_hdf_information(fixture("missing.hdf"), false).is_err());
}

#[test]
fn load_hdf_file_matches() {
    let cases = json("hdf_cases.json");
    let cases = cases.as_array().unwrap();
    assert_eq!(cases.len(), 17);
    for case in cases {
        let name = case[0].as_str().unwrap();
        let want: ArrayD<f32> = npy(&format!("hdf_{name}"));
        assert_eq!(want.ndim() as u64, case[4].as_u64().unwrap());
        let axis = case[3].as_i64().unwrap() as isize;
        let got = load("data.hdf", case[1].as_str(), &index_of(&case[2]), axis);
        assert_eq!(got, want, "{name}");
    }
}

/// Indices as h5py takes them, beyond the generator's cases.
#[test]
fn load_hdf_file_index_rules() {
    let full: Array3<f32> = npy("hdf_full");
    let key = Some("entry/data");
    let last = load("data.hdf", key, &HdfIndex::List(vec![-1]), 0);
    assert_eq!(last, full.slice(s![4, .., ..]).into_dyn());
    let pair = load("data.hdf", key, &HdfIndex::List(vec![0, 1]), -3);
    assert_eq!(pair, full.slice(s![..2, .., ..]).into_dyn());
    let two = load("data.hdf", key, &HdfIndex::List(vec![1, -1]), 1);
    assert_eq!(two, full.slice(s![.., 1..;4, ..]).into_dyn());
    for (index, axis) in [
        (HdfIndex::List(vec![3, 1]), 0),
        (HdfIndex::List(vec![1, 1]), 0),
        (HdfIndex::List(vec![1, 9]), 0),
        (HdfIndex::List(vec![]), 0),
        (HdfIndex::Range(3, 1), 0),
        (HdfIndex::Range(3, 3), 0),
        (HdfIndex::Range(-2, 5), 0),
        (HdfIndex::Step(4, 0, -2), 0),
        (HdfIndex::Step(0, 4, 0), 0),
        (HdfIndex::At(-6), 0),
        (HdfIndex::At(5), 0),
        // discorpy raises for one index along the last axis.
        (HdfIndex::Range(6, 7), 2),
    ] {
        let got = losa::load_hdf_file(fixture("data.hdf"), key, &index, axis);
        assert!(got.is_err(), "{index:?} along {axis}");
    }
}

#[test]
fn load_hdf_file_rejects() {
    let load = |file: &str, key| losa::load_hdf_file(fixture(file), key, &HdfIndex::All, 0);
    assert!(load("data.hdf", Some("entry/missing")).is_err());
    assert!(load("data.hdf", Some("entry")).is_err());
    assert!(load("data.hdf", Some("entry/sub/values")).is_err());
    // `data` in the root group is not found without its key.
    assert!(load("root_only.hdf", None).is_err());
    assert!(load("root_only.hdf", Some("data")).is_ok());
    assert!(load("missing.hdf", None).is_err());
    assert!(load("coef.txt", None).is_err());
}

#[test]
fn load_hdf_object_reads_blocks() {
    let full: Array3<f32> = npy("hdf_full");
    let data = losa::load_hdf_object(fixture("data.hdf"), "entry/data").unwrap();
    assert_eq!(data.shape().unwrap(), [5, 6, 7]);
    let block: Vec<f32> = data.read_slice(&[3, 0, 0], &[1, 6, 7]).unwrap();
    assert_eq!(
        block,
        full.slice(s![3, .., ..])
            .iter()
            .copied()
            .collect::<Vec<f32>>()
    );
    assert!(losa::load_hdf_object(fixture("data.hdf"), "entry/none").is_err());
}

#[test]
fn save_hdf_file_round_trip() {
    let cube: Array3<f32> = npy("hdf_saved");
    let image: Array2<f32> = npy("hdf_saved_nested");
    // discorpy's files.
    assert_eq!(
        load("saved.hdf", None, &HdfIndex::All, 0),
        cube.clone().into_dyn()
    );
    assert_eq!(
        load("saved_nested.h5", Some("a/b/data"), &HdfIndex::All, 0),
        image.clone().into_dyn()
    );
    // Ours, also read back by the generator's `--check`.
    let path = losa::save_hdf_file(written("rust.hdf"), cube.view(), "entry", true).unwrap();
    let got = losa::load_hdf_file(&path, None, &HdfIndex::All, 0).unwrap();
    assert_eq!(got, HdfData::D3(cube));
    let path = losa::save_hdf_file(written("rust_nested.h5"), image.view(), "a/b", true).unwrap();
    let got = losa::load_hdf_file(&path, Some("a/b/data"), &HdfIndex::All, 0).unwrap();
    assert_eq!(got, HdfData::D2(image));
    let theirs = losa::get_hdf_information(fixture("saved_nested.h5"), false).unwrap();
    assert_eq!(losa::get_hdf_information(&path, false).unwrap(), theirs);
}

#[test]
fn save_hdf_file_names() {
    let dir = written("hdf_names");
    let _ = std::fs::remove_dir_all(&dir);
    let mat = Array2::<f32>::zeros((2, 2));
    let name = |path: PathBuf| path.file_name().unwrap().to_string_lossy().into_owned();
    let save = |file: &str, overwrite| {
        name(losa::save_hdf_file(dir.join(file), mat.view(), "entry", overwrite).unwrap())
    };
    assert_eq!(save("d.dat", true), "d.hdf");
    assert_eq!(save("e.NXS", true), "e.NXS");
    assert_eq!(save("d.hdf", false), "d_0000.hdf");
    assert_eq!(save("d", false), "d_0001.hdf");
}

#[test]
fn open_hdf_stream_matches() {
    let full: Array3<f32> = npy("hdf_full");
    let want: Array3<f32> = npy("hdf_stream");
    assert_eq!(
        load("stream.hdf", Some("entry/data"), &HdfIndex::All, 0),
        want.clone().into_dyn()
    );
    let options: [(&str, &[f64]); 2] = [
        ("entry/angles", &[0.0, 1.0, 2.0]),
        ("entry/energy", &[53.0]),
    ];
    let stream = losa::open_hdf_stream(
        written("rust_stream.hdf"),
        &[3, 6, 7],
        "entry/data",
        true,
        &options,
    )
    .unwrap();
    stream.write(0, full.slice(s![0, .., ..])).unwrap();
    stream.write(2, full.slice(s![4, .., ..])).unwrap();
    assert!(stream.write(3, full.slice(s![0, .., ..])).is_err());
    assert!(stream.write(1, full.slice(s![0, ..5, ..])).is_err());
    let path = stream.path().to_path_buf();
    stream.close().unwrap();
    let got = losa::load_hdf_file(&path, Some("entry/data"), &HdfIndex::All, 0).unwrap();
    assert_eq!(got, HdfData::D3(want));
    let theirs = losa::get_hdf_information(fixture("stream.hdf"), false).unwrap();
    assert_eq!(losa::get_hdf_information(&path, false).unwrap(), theirs);

    let child: [(&str, &[f64]); 1] = [("entry/data/angles", &[0.0])];
    let refused = losa::open_hdf_stream(
        written("rust_refused.hdf"),
        &[3, 6, 7],
        "entry/data",
        true,
        &child,
    );
    assert!(refused.is_err());
}

/// h5py's `create_group` raises for these.
#[test]
fn save_hdf_file_needs_a_group_name() {
    let dir = written("hdf_no_group");
    let mat = Array2::<f32>::zeros((2, 2));
    for key in ["", "/", "//"] {
        assert!(losa::save_hdf_file(dir.join("d.hdf"), mat.view(), key, true).is_err());
    }
}
