//! HDF5 / NeXus files.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use ndarray::{Array2, Array3, ArrayView, Axis, Dimension};
use rust_hdf5::{ByteOrder, DatatypeMessage, H5Dataset, H5File, H5Group, H5Type};

use super::{get_path, invalid, output_path, prepare_output};
use crate::Result;

/// `(keys, shapes, types)` as discorpy lists them; shape and type are `None`
/// for a group, and a type is numpy's name for it (`float32`, `>f4`).
pub type HdfInfo = (Vec<String>, Vec<Option<Vec<usize>>>, Vec<Option<String>>);

/// What `load_hdf_file` returns.
#[derive(Debug, Clone, PartialEq)]
pub enum HdfData {
    D2(Array2<f32>),
    D3(Array3<f32>),
}

/// The `index` of `load_hdf_file`. In discorpy a list of two or three
/// numbers is a range; here `List` is always a list.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum HdfIndex {
    /// `None`: the whole dataset.
    #[default]
    All,
    /// One image; negative counts from the end.
    At(isize),
    /// `(start, stop)`.
    Range(isize, isize),
    /// `(start, stop, step)`.
    Step(isize, isize, isize),
    /// Increasing indices.
    List(Vec<isize>),
}

/// One object of the file, in the order `h5py`'s `visit` gives them.
struct Node {
    /// Path without the leading `/`.
    key: String,
    /// Shape and type, for a dataset.
    dataset: Option<(Vec<usize>, String)>,
    /// Names of a group's children.
    children: Vec<String>,
}

/// numpy's name of a dataset type.
fn dtype_name(datatype: &DatatypeMessage) -> String {
    let (kind, letter, size, order) = match datatype {
        DatatypeMessage::FloatingPoint {
            size, byte_order, ..
        } => ("float", 'f', *size, byte_order),
        DatatypeMessage::FixedPoint {
            size,
            byte_order,
            signed: true,
            ..
        } => ("int", 'i', *size, byte_order),
        DatatypeMessage::FixedPoint {
            size, byte_order, ..
        } => ("uint", 'u', *size, byte_order),
        _ => return "object".to_string(),
    };
    if size > 1 && matches!(order, ByteOrder::BigEndian) {
        format!(">{letter}{size}")
    } else {
        format!("{kind}{}", 8 * size)
    }
}

/// Appends the objects below `group` and returns the names of its children.
fn visit(file: &H5File, group: &H5Group, prefix: &str, out: &mut Vec<Node>) -> Result<Vec<String>> {
    let groups = group.group_names().map_err(invalid)?;
    let datasets = group.dataset_names().map_err(invalid)?;
    let mut names: Vec<(String, bool)> = groups
        .into_iter()
        .map(|name| (name, true))
        .chain(datasets.into_iter().map(|name| (name, false)))
        .collect();
    names.sort();
    for (name, is_group) in &names {
        let key = format!("{prefix}{name}");
        if *is_group {
            let at = out.len();
            out.push(Node {
                key: key.clone(),
                dataset: None,
                children: Vec::new(),
            });
            let child = group.group(name).map_err(invalid)?;
            out[at].children = visit(file, &child, &format!("{key}/"), out)?;
        } else {
            let data = file.dataset(&key).map_err(invalid)?;
            let datatype = data.datatype().map_err(invalid)?;
            out.push(Node {
                key,
                dataset: Some((dims(&data)?, dtype_name(&datatype))),
                children: Vec::new(),
            });
        }
    }
    Ok(names.into_iter().map(|(name, _)| name).collect())
}

fn open(file_path: &Path) -> Result<(H5File, Vec<Node>)> {
    let path = get_path(file_path, true)?;
    let file = H5File::open(&path).map_err(|e| invalid(format!("Error: {e}")))?;
    let mut nodes = Vec::new();
    visit(&file, &file.root_group(), "", &mut nodes)?;
    Ok((file, nodes))
}

/// The keys discorpy lists: every child of a group as `group/child`, an
/// empty group by its name, and a dataset once more by its absolute path.
fn list_keys(nodes: &[Node], pattern: Option<&str>) -> HdfInfo {
    let datasets: BTreeMap<&str, &(Vec<usize>, String)> = nodes
        .iter()
        .filter_map(|node| Some((node.key.as_str(), node.dataset.as_ref()?)))
        .collect();
    let mut keys = Vec::new();
    for node in nodes {
        if node.dataset.is_some() {
            keys.push(format!("/{}", node.key));
        } else if node.children.is_empty() {
            keys.push(node.key.clone());
        } else {
            keys.extend(node.children.iter().map(|c| format!("{}/{c}", node.key)));
        }
    }
    if let Some(pattern) = pattern {
        keys.retain(|key| key.contains(pattern));
    }
    let found = |key: &String| datasets.get(key.trim_start_matches('/')).copied();
    let shapes = keys.iter().map(|k| found(k).map(|d| d.0.clone())).collect();
    let types = keys.iter().map(|k| found(k).map(|d| d.1.clone())).collect();
    (keys, shapes, types)
}

/// The lines discorpy prints with `display=True`.
fn display(info: &HdfInfo, empty: &str) {
    let (keys, shapes, types) = info;
    if keys.is_empty() {
        println!("{empty}");
    }
    for ((key, shape), dtype) in keys.iter().zip(shapes).zip(types) {
        let shape = match shape.as_deref() {
            None => "None".to_string(),
            Some([one]) => format!("({one},)"),
            Some(dims) => {
                let dims: Vec<String> = dims.iter().map(usize::to_string).collect();
                format!("({})", dims.join(", "))
            }
        };
        println!("{key} : {shape} : {}", dtype.as_deref().unwrap_or("None"));
    }
}

/// discorpy's `get_hdf_information`; `display` prints the listing.
pub fn get_hdf_information(file_path: impl AsRef<Path>, display_info: bool) -> Result<HdfInfo> {
    let (_file, nodes) = open(file_path.as_ref())?;
    let info = list_keys(&nodes, None);
    if display_info {
        display(&info, "Empty file !!!");
    }
    Ok(info)
}

/// discorpy's `find_hdf_key`: the listing of `get_hdf_information` kept
/// where the key contains `pattern`.
pub fn find_hdf_key(
    file_path: impl AsRef<Path>,
    pattern: &str,
    display_info: bool,
) -> Result<HdfInfo> {
    let (_file, nodes) = open(file_path.as_ref())?;
    let info = list_keys(&nodes, Some(pattern));
    if display_info {
        display(
            &info,
            &format!("Can't find datasets with keys matching the pattern: {pattern}"),
        );
    }
    Ok(info)
}

/// discorpy's `_get_key`: the first group holding a dataset named `data`.
/// The root group is not looked at.
fn get_key(nodes: &[Node]) -> Option<String> {
    nodes.iter().find_map(|group| {
        let key = format!("{}/data", group.key);
        let is_data = |node: &Node| node.key == key && node.dataset.is_some();
        (group.dataset.is_none() && nodes.iter().any(is_data)).then(|| format!("/{key}"))
    })
}

/// The dimensions of `data`, as the `usize` this module indexes with.
fn dims(data: &H5Dataset) -> Result<Vec<usize>> {
    let shape = data.shape().map_err(invalid)?;
    Ok(shape.into_iter().map(|d| d as usize).collect())
}

/// Positions or extents as rust-hdf5 takes them.
fn wide(at: &[usize]) -> Vec<u64> {
    at.iter().map(|&d| d as u64).collect()
}

/// A block of any numeric dataset as `f32`, converted as numpy casts.
fn read_f32(data: &H5Dataset, starts: &[usize], counts: &[usize]) -> Result<Vec<f32>> {
    let (starts, counts) = (&wide(starts), &wide(counts));
    let floats = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect();
    match data.datatype().map_err(invalid)? {
        DatatypeMessage::FloatingPoint { .. } => data
            .read_numeric_slice_as::<f64>(starts, counts)
            .map(floats),
        DatatypeMessage::FixedPoint { signed: true, .. } => data
            .read_numeric_slice_as::<i64>(starts, counts)
            .map(|v| v.into_iter().map(|x| x as f32).collect()),
        DatatypeMessage::FixedPoint { .. } => data
            .read_numeric_slice_as::<u64>(starts, counts)
            .map(|v| v.into_iter().map(|x| x as f32).collect()),
        other => return Err(invalid(format!("not a numeric dataset: {other:?}"))),
    }
    .map_err(invalid)
}

/// An index as `h5py` takes it: negative counts from the end.
fn normalise(index: isize, len: usize) -> Result<usize> {
    let at = if index < 0 {
        index + len as isize
    } else {
        index
    };
    if at < 0 || at >= len as isize {
        return Err(invalid(format!(
            "Index ({index}) out of range for (0-{})",
            len as isize - 1
        )));
    }
    Ok(at as usize)
}

/// Python's `range(start, stop, step)`.
fn range(start: isize, stop: isize, step: isize) -> Result<Vec<isize>> {
    if step == 0 {
        return Err(invalid("range() arg 3 must not be zero"));
    }
    let mut out = Vec::new();
    let mut i = start;
    while (step > 0 && i < stop) || (step < 0 && i > stop) {
        out.push(i);
        i += step;
    }
    Ok(out)
}

/// discorpy's `load_hdf_file`, always as `f32`. Without `key_path` the first
/// group with a dataset named `data` is used. A 2-D dataset is returned
/// whole; from a 3-D one `index` picks images along `axis` (clipped to
/// 0..=2), and a single picked image is 2-D.
pub fn load_hdf_file(
    file_path: impl AsRef<Path>,
    key_path: Option<&str>,
    index: &HdfIndex,
    axis: isize,
) -> Result<HdfData> {
    let (file, nodes) = open(file_path.as_ref())?;
    let key_path = match key_path {
        Some(key) => key.to_string(),
        None => {
            get_key(&nodes).ok_or_else(|| invalid("Please provide the key path to the dataset!"))?
        }
    };
    let data = file.dataset(key_path.trim_matches('/')).map_err(|_| {
        invalid(format!(
            "Couldn't open object with the key path: {key_path}"
        ))
    })?;
    let shape = dims(&data)?;
    if shape.len() == 2 {
        let mat = read_f32(&data, &[0, 0], &shape)?;
        return Array2::from_shape_vec((shape[0], shape[1]), mat)
            .map(HdfData::D2)
            .map_err(invalid);
    }
    if shape.len() != 3 {
        return Err(invalid("Require a 2D or 3D dataset!"));
    }
    let axis = axis.clamp(0, 2) as usize;
    let list_index = match index {
        HdfIndex::All => {
            let mat = read_f32(&data, &[0, 0, 0], &shape)?;
            return Array3::from_shape_vec((shape[0], shape[1], shape[2]), mat)
                .map(HdfData::D3)
                .map_err(invalid);
        }
        HdfIndex::At(index) => vec![*index],
        HdfIndex::Range(start, stop) => range(*start, *stop, 1)?,
        HdfIndex::Step(start, stop, step) => range(*start, *stop, *step)?,
        HdfIndex::List(list) => list.clone(),
    };
    let list_index = list_index
        .into_iter()
        .map(|i| normalise(i, shape[axis]))
        .collect::<Result<Vec<usize>>>()?;
    if list_index.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(invalid("Indexing elements must be in increasing order"));
    }
    let mut out_shape = [shape[0], shape[1], shape[2]];
    out_shape[axis] = list_index.len();
    let mut image_shape = shape.clone();
    image_shape.remove(axis);
    let mut mat = Array3::<f32>::zeros(out_shape);
    for (k, &i) in list_index.iter().enumerate() {
        let (mut starts, mut counts) = ([0; 3], out_shape);
        starts[axis] = i;
        counts[axis] = 1;
        let image = read_f32(&data, &starts, &counts)?;
        let image =
            Array2::from_shape_vec((image_shape[0], image_shape[1]), image).map_err(invalid)?;
        mat.index_axis_mut(Axis(axis), k).assign(&image);
    }
    if matches!(index, HdfIndex::At(_)) {
        if image_shape[axis.min(1)] == 0 {
            return Err(invalid("Empty indices!"));
        }
        return Ok(HdfData::D2(mat.index_axis_move(Axis(axis), 0)));
    }
    match list_index.len() {
        0 => Err(invalid("Empty indices!")),
        // discorpy fails here too, with an IndexError.
        1 if axis == 2 => Err(invalid(
            "a single index along axis 2 is not supported; use an integer index",
        )),
        1 => Ok(HdfData::D2(mat.index_axis_move(Axis(axis), 0))),
        _ => Ok(HdfData::D3(mat)),
    }
}

/// discorpy's `load_hdf_object`, for datasets: the handle keeps the file
/// open and reads blocks on demand.
pub fn load_hdf_object(file_path: impl AsRef<Path>, key_path: &str) -> Result<H5Dataset> {
    let path = get_path(file_path.as_ref(), true)?;
    let file = H5File::open(&path).map_err(|e| invalid(format!("Error: {e}")))?;
    file.dataset(key_path.trim_matches('/'))
        .map_err(|_| invalid(format!("Couldn't open object with the key: {key_path}")))
}

/// The groups made so far in a file being written, by path.
type Groups = BTreeMap<String, H5Group>;

/// Makes the groups of `parts` that do not exist yet, outermost first.
fn create_groups(file: &H5File, made: &mut Groups, parts: &[&str]) -> Result<()> {
    let mut path = String::new();
    for part in parts {
        let parent = path.clone();
        if !path.is_empty() {
            path.push('/');
        }
        path.push_str(part);
        if !made.contains_key(&path) {
            let group = match made.get(&parent) {
                Some(parent) => parent.create_group(part),
                None => file.create_group(part),
            }
            .map_err(invalid)?;
            made.insert(path.clone(), group);
        }
    }
    Ok(())
}

/// A dataset at `key`, whose groups are made as needed.
fn create_dataset<T: H5Type>(
    file: &H5File,
    made: &mut Groups,
    key: &str,
    shape: &[usize],
) -> Result<H5Dataset> {
    let parts: Vec<&str> = key.split('/').filter(|part| !part.is_empty()).collect();
    let (name, groups) = parts
        .split_last()
        .ok_or_else(|| invalid(format!("not a key path: {key:?}")))?;
    create_groups(file, made, groups)?;
    match made.get(&groups.join("/")) {
        Some(group) => group.new_dataset::<T>().shape(wide(shape)).create(name),
        None => file.new_dataset::<T>().shape(wide(shape)).create(name),
    }
    .map_err(invalid)
}

fn create(file_path: &Path, overwrite: bool) -> Result<(PathBuf, H5File)> {
    let path = output_path(file_path, &[".hdf", ".h5", ".nxs", ".hdf5"], ".hdf")?;
    let path = prepare_output(path, overwrite)?;
    let file = H5File::create(&path).map_err(|e| {
        invalid(format!(
            "Couldn't write to file: {}. Error {e}",
            path.display()
        ))
    })?;
    Ok((path, file))
}

/// discorpy's `save_hdf_file`: `idata` goes to the dataset `data` of the
/// group `key_path`; the suffix becomes `.hdf` unless it is `.hdf`, `.h5`,
/// `.nxs` or `.hdf5`. Returns the path written.
pub fn save_hdf_file<D: Dimension>(
    file_path: impl AsRef<Path>,
    idata: ArrayView<f32, D>,
    key_path: &str,
    overwrite: bool,
) -> Result<PathBuf> {
    // h5py refuses to create the root group or one without a name.
    if key_path.split('/').all(str::is_empty) {
        return Err(invalid(format!("not a group name: {key_path:?}")));
    }
    let (path, file) = create(file_path.as_ref(), overwrite)?;
    let data = create_dataset::<f32>(
        &file,
        &mut Groups::new(),
        &format!("{key_path}/data"),
        idata.shape(),
    )?;
    data.write_raw(&idata.iter().copied().collect::<Vec<f32>>())
        .map_err(invalid)?;
    file.close().map_err(invalid)?;
    Ok(path)
}

/// The `float32` dataset `open_hdf_stream` leaves open for writing.
pub struct HdfStream {
    file: H5File,
    dataset: H5Dataset,
    shape: Vec<usize>,
    path: PathBuf,
}

impl HdfStream {
    /// The path of the file, which may not be the one asked for.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The dataset, for writes other than whole images.
    pub fn dataset(&self) -> &H5Dataset {
        &self.dataset
    }

    /// `stream[index] = mat`.
    pub fn write<D: Dimension>(&self, index: usize, mat: ArrayView<f32, D>) -> Result<()> {
        if self.shape.is_empty() || index >= self.shape[0] || mat.shape() != &self.shape[1..] {
            return Err(invalid(format!(
                "image {index} of shape {:?} does not fit a dataset of shape {:?}",
                mat.shape(),
                self.shape
            )));
        }
        let mut starts = vec![0; self.shape.len()];
        let mut counts = self.shape.clone();
        starts[0] = index;
        counts[0] = 1;
        self.dataset
            .write_slice(
                &wide(&starts),
                &wide(&counts),
                &mat.iter().copied().collect::<Vec<f32>>(),
            )
            .map_err(invalid)
    }

    /// `stream.file.close()`.
    pub fn close(self) -> Result<()> {
        drop(self.dataset);
        self.file.close().map_err(invalid)
    }
}

/// discorpy's `open_hdf_stream` for `float32` data: a dataset of
/// `data_shape` at `key_path` to write image by image, after the 1-D
/// metadata datasets of `options` (`(key, values)`), none of whose keys may
/// contain `key_path`.
pub fn open_hdf_stream(
    file_path: impl AsRef<Path>,
    data_shape: &[usize],
    key_path: &str,
    overwrite: bool,
    options: &[(&str, &[f64])],
) -> Result<HdfStream> {
    let (path, file) = create(file_path.as_ref(), overwrite)?;
    let mut made = Groups::new();
    for &(key, values) in options {
        if key.contains(key_path) {
            return Err(invalid(format!(
                "!!! Selected key path, '{key}', can not be a child key-path of '{key_path}' \
                 !!!\n!!! Change to make sure they are at the same level !!!"
            )));
        }
        create_dataset::<f64>(&file, &mut made, key, &[values.len()])?
            .write_raw(values)
            .map_err(invalid)?;
    }
    let dataset = create_dataset::<f32>(&file, &mut made, key_path, data_shape)?;
    Ok(HdfStream {
        file,
        dataset,
        shape: data_shape.to_vec(),
        path,
    })
}
