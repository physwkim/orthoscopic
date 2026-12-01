//! Distortion coefficients as discorpy's text and JSON files.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use super::{get_path, invalid, output_path, prepare_output};
use crate::Result;

/// Python's `repr(float)`, which is what discorpy writes: the shortest
/// digits that read back to the same value, in scientific notation when the
/// decimal exponent is below -4 or at least 16.
fn repr_float(value: f64, nan: &str, inf: &str) -> String {
    if value.is_nan() {
        return nan.to_string();
    }
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value.is_infinite() {
        return format!("{sign}{inf}");
    }
    let shortest = format!("{:e}", value.abs());
    let (mantissa, exponent) = shortest.split_once('e').expect("an exponent");
    let exponent: i32 = exponent.parse().expect("a decimal exponent");
    let digits: String = mantissa.chars().filter(|&c| c != '.').collect();
    let body = if !(-4..16).contains(&exponent) {
        let (first, rest) = digits.split_at(1);
        let point = if rest.is_empty() { "" } else { "." };
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        format!("{first}{point}{rest}e{exponent_sign}{:02}", exponent.abs())
    } else if exponent < 0 {
        format!("0.{}{digits}", "0".repeat((-exponent - 1) as usize))
    } else {
        let whole = exponent as usize + 1;
        if digits.len() <= whole {
            format!("{digits}{}.0", "0".repeat(whole - digits.len()))
        } else {
            format!("{}.{}", &digits[..whole], &digits[whole..])
        }
    };
    format!("{sign}{body}")
}

/// discorpy's `save_metadata_txt`: `xcenter = ..`, `ycenter = ..`,
/// `factor0 = ..` lines; the suffix becomes `.txt` unless it is `.txt` or
/// `.dat`. Returns the path written.
pub fn save_metadata_txt(
    file_path: impl AsRef<Path>,
    xcenter: f64,
    ycenter: f64,
    list_fact: &[f64],
    overwrite: bool,
) -> Result<PathBuf> {
    let path = output_path(file_path.as_ref(), &[".txt", ".dat"], ".txt")?;
    let path = prepare_output(path, overwrite)?;
    let mut text = format!(
        "xcenter = {}\nycenter = {}\n",
        repr_float(xcenter, "nan", "inf"),
        repr_float(ycenter, "nan", "inf")
    );
    for (i, &fact) in list_fact.iter().enumerate() {
        let _ = writeln!(text, "factor{i} = {}", repr_float(fact, "nan", "inf"));
    }
    std::fs::write(&path, text).map_err(invalid)?;
    Ok(path)
}

/// discorpy's `load_metadata_txt`: the last word of every line is a number,
/// whatever separates it from the name.
pub fn load_metadata_txt(file_path: impl AsRef<Path>) -> Result<(f64, f64, Vec<f64>)> {
    let path = get_path(file_path.as_ref(), true)?;
    let text = std::fs::read_to_string(&path).map_err(invalid)?;
    let mut list_data = Vec::new();
    // The boundaries of Python's `str.splitlines`.
    let breaks = [
        '\n', '\r', '\x0b', '\x0c', '\x1c', '\x1d', '\x1e', '\u{85}', '\u{2028}', '\u{2029}',
    ];
    let text = text.replace("\r\n", "\n");
    let text = text.strip_suffix(breaks).unwrap_or(&text);
    for line in text.split(breaks) {
        let word = line
            .split_whitespace()
            .last()
            .ok_or_else(|| invalid(format!("empty line in {}", path.display())))?;
        list_data.push(
            word.parse::<f64>()
                .map_err(|e| invalid(format!("{word:?} in {}: {e}", path.display())))?,
        );
    }
    if list_data.len() < 2 {
        return Err(invalid(format!(
            "{} holds no xcenter and ycenter",
            path.display()
        )));
    }
    Ok((list_data[0], list_data[1], list_data[2..].to_vec()))
}

/// discorpy's `save_metadata_json`, byte for byte what `json.dump(..,
/// indent=4)` writes; the suffix becomes `.json`. Returns the path written.
pub fn save_metadata_json(
    file_path: impl AsRef<Path>,
    xcenter: f64,
    ycenter: f64,
    list_fact: &[f64],
    overwrite: bool,
) -> Result<PathBuf> {
    let path = output_path(file_path.as_ref(), &[".json"], ".json")?;
    let path = prepare_output(path, overwrite)?;
    let number = |v: f64| repr_float(v, "NaN", "Infinity");
    let mut text = format!(
        "{{\n    \"xcenter\": {},\n    \"ycenter\": {},\n    \"list_fact\": [",
        number(xcenter),
        number(ycenter)
    );
    for (i, &fact) in list_fact.iter().enumerate() {
        let comma = if i == 0 { "" } else { "," };
        let _ = write!(text, "{comma}\n        {}", number(fact));
    }
    text.push_str(if list_fact.is_empty() {
        "]\n}"
    } else {
        "\n    ]\n}"
    });
    std::fs::write(&path, text).map_err(invalid)?;
    Ok(path)
}

/// discorpy's `load_metadata_json`. Unlike Python's `json`, `NaN` and
/// `Infinity` are not read.
pub fn load_metadata_json(file_path: impl AsRef<Path>) -> Result<(f64, f64, Vec<f64>)> {
    let path = get_path(file_path.as_ref(), true)?;
    let text = std::fs::read_to_string(&path).map_err(invalid)?;
    let metadata: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
    let number = |value: &serde_json::Value, key: &str| {
        value
            .as_f64()
            .ok_or_else(|| invalid(format!("{}: '{key}' is not a number", path.display())))
    };
    let xcenter = number(&metadata["xcenter"], "xcenter")?;
    let ycenter = number(&metadata["ycenter"], "ycenter")?;
    let list_fact = metadata["list_fact"]
        .as_array()
        .ok_or_else(|| invalid(format!("{}: 'list_fact' is not a list", path.display())))?
        .iter()
        .map(|value| number(value, "list_fact"))
        .collect::<Result<Vec<f64>>>()?;
    Ok((xcenter, ycenter, list_fact))
}
