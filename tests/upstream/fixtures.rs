//! Inputs dumped by `tools/gen_fixtures_upstream.py`.

use std::path::PathBuf;

use ndarray_npy::{read_npy, ReadNpyExt};

/// A file of `tests/fixtures/upstream`.
pub fn path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/upstream")
        .join(name)
}

pub fn npy<A: ReadNpyExt>(name: &str) -> A {
    let path = path(&format!("{name}.npy"));
    read_npy(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}
