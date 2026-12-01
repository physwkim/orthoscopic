//! Image, HDF5 and coefficient-file I/O (`discorpy.losa.loadersaver`).
//!
//! The matplotlib (`save_plot_image`, `save_residual_plot`,
//! `save_plot_points`) and pickle (`load_python_list`, `save_python_list`)
//! functions are not ported.

use std::fmt::Display;
use std::path::{Component, Path, PathBuf};

use crate::{Error, Result};

mod hdf;
mod img;
mod meta;

pub use hdf::{
    find_hdf_key, get_hdf_information, load_hdf_file, load_hdf_object, open_hdf_stream,
    save_hdf_file, HdfData, HdfIndex, HdfInfo, HdfStream,
};
pub use img::{load_image, load_image_color, save_image, save_image_color};
pub use meta::{load_metadata_json, load_metadata_txt, save_metadata_json, save_metadata_txt};

/// discorpy turns every failure of this module into a `ValueError`.
fn invalid(what: impl Display) -> Error {
    Error::InvalidParam(what.to_string())
}

/// discorpy's `__correct_path`: a Windows path typed without a raw string,
/// whose `\t`, `\n`... became control characters.
fn correct_path(file_path: &str) -> PathBuf {
    let mut out = String::with_capacity(file_path.len());
    for c in file_path.chars() {
        match c {
            '\x07' => out.push_str("/a"),
            '\x08' => out.push_str("/b"),
            '\x0c' => out.push_str("/f"),
            '\n' => out.push_str("/n"),
            '\r' => out.push_str("/r"),
            '\t' => out.push_str("/t"),
            '\x0b' => out.push_str("/v"),
            '\0' => out.push_str("/0"),
            '\\' => out.push('/'),
            c => out.push(c),
        }
    }
    PathBuf::from(out)
}

/// discorpy's `__get_path`.
fn get_path(file_path: &Path, check_exist: bool) -> Result<PathBuf> {
    let path = if cfg!(windows) {
        correct_path(&file_path.to_string_lossy())
    } else {
        file_path.to_path_buf()
    };
    if check_exist && !path.exists() {
        return Err(invalid(format!("No such file: {}", path.display())));
    }
    Ok(path)
}

/// `pathlib.Path.resolve()`: absolute, `..` folded, symbolic links followed
/// as far as the path exists.
fn resolve(path: &Path) -> Result<PathBuf> {
    let absolute = std::path::absolute(path).map_err(invalid)?;
    let mut out = PathBuf::new();
    for part in absolute.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            part => {
                out.push(part);
                if out.is_symlink() {
                    if let Ok(target) = out.canonicalize() {
                        out = target;
                    }
                }
            }
        }
    }
    Ok(out)
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// `pathlib`'s `(stem, suffix)` of a file name: the suffix starts at the
/// last dot, unless that dot is the first or the last character.
fn split_suffix(name: &str) -> (&str, &str) {
    match name.rfind('.') {
        Some(i) if i > 0 && i < name.len() - 1 => name.split_at(i),
        _ => (name, ""),
    }
}

fn suffix(path: &Path) -> String {
    split_suffix(&file_name(path)).1.to_string()
}

/// `Path.with_suffix`.
fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let name = file_name(path);
    path.with_file_name(format!("{}{suffix}", split_suffix(&name).0))
}

/// The path a `save_*` function writes to: resolved, with `default_suffix`
/// unless its suffix is one of `allowed` (compared in lower case).
fn output_path(file_path: &Path, allowed: &[&str], default_suffix: &str) -> Result<PathBuf> {
    let path = resolve(&get_path(file_path, false)?)?;
    if allowed.contains(&suffix(&path).to_lowercase().as_str()) {
        Ok(path)
    } else {
        Ok(with_suffix(&path, default_suffix))
    }
}

/// discorpy's `_create_folder`. A path without a suffix is taken for the
/// folder itself.
fn create_folder(file_path: &Path) -> Result<()> {
    let path = resolve(file_path)?;
    let folder = if suffix(&path).is_empty() {
        path.as_path()
    } else {
        path.parent().unwrap_or(&path)
    };
    if !folder.exists() {
        std::fs::create_dir_all(folder)
            .map_err(|e| invalid(format!("Can't create : {}. Error: {e}", folder.display())))?;
    }
    Ok(())
}

/// discorpy's `_create_file_name`: the first free `name_0000.ext`,
/// `name_0001.ext`... when the file exists.
fn create_file_name(file_path: &Path) -> PathBuf {
    if !file_path.exists() {
        return file_path.to_path_buf();
    }
    let name = file_name(file_path);
    let (stem, ext) = split_suffix(&name);
    (0usize..)
        .map(|nfile| file_path.with_file_name(format!("{stem}_{nfile:04}{ext}")))
        .find(|path| !path.exists())
        .expect("an unused file name")
}

/// The folder is made and, unless `overwrite`, the name moved to a free one.
fn prepare_output(path: PathBuf, overwrite: bool) -> Result<PathBuf> {
    create_folder(&path)?;
    Ok(if overwrite {
        path
    } else {
        create_file_name(&path)
    })
}

/// `fnmatch` on one file name: `*`, `?`, `[seq]` and `[!seq]`.
fn fnmatch(pattern: &[char], name: &[char]) -> bool {
    let Some((&first, rest)) = pattern.split_first() else {
        return name.is_empty();
    };
    match first {
        '*' => (0..=name.len()).any(|skip| fnmatch(rest, &name[skip..])),
        '?' => !name.is_empty() && fnmatch(rest, &name[1..]),
        '[' => {
            // As in Python, a `]` right after `[` or `[!` is a member, and
            // a set that is never closed is a literal `[`.
            let negate = rest.first() == Some(&'!');
            let start = usize::from(negate);
            let close = rest
                .iter()
                .enumerate()
                .skip(start + 1)
                .find_map(|(i, &c)| (c == ']').then_some(i));
            let Some(close) = close else {
                return name.first() == Some(&'[') && fnmatch(rest, &name[1..]);
            };
            let Some((&c, tail)) = name.split_first() else {
                return false;
            };
            let set = &rest[start..close];
            let mut hit = false;
            let mut i = 0;
            while i < set.len() {
                if i + 2 < set.len() && set[i + 1] == '-' {
                    hit |= set[i] <= c && c <= set[i + 2];
                    i += 3;
                } else {
                    hit |= set[i] == c;
                    i += 1;
                }
            }
            hit != negate && fnmatch(&rest[close + 1..], tail)
        }
        c => name.first() == Some(&c) && fnmatch(rest, &name[1..]),
    }
}

/// discorpy's `find_file`: the sorted files of the parent folder whose name
/// matches the last part of `path`; only that part is a pattern.
pub fn find_file(path: &str) -> Result<Vec<String>> {
    let path = correct_path(path);
    let pattern: Vec<char> = file_name(&path).chars().collect();
    let parent = path.parent().unwrap_or(Path::new(""));
    let folder = if parent.as_os_str().is_empty() {
        Path::new(".")
    } else {
        parent
    };
    let mut found = Vec::new();
    if let Ok(entries) = std::fs::read_dir(folder) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if fnmatch(&pattern, &name.chars().collect::<Vec<char>>()) {
                let file: PathBuf = parent
                    .components()
                    .chain([Component::Normal(name.as_ref())])
                    .collect();
                found.push(file.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    if found.is_empty() {
        return Err(invalid(format!(
            "No files found matching: {}",
            path.display()
        )));
    }
    found.sort();
    Ok(found)
}
