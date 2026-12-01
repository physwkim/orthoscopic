//! Every calibration flow of discorpy's examples against discorpy itself,
//! stage by stage (`tools/gen_e2e_examples.py` writes the references, which
//! are too big for the repository). Every stage starts from discorpy's
//! result of the one before, so a gap belongs to the function of that stage
//! alone.
//!
//! orthoscopic carries an image in `f32` and a line in `f64`. Where discorpy
//! hands a function a float64 image or float32 lines, the stage is compared
//! with what discorpy gives on the converted input (`f32_<stage>`,
//! `f64_<stage>`), and its distance to what discorpy gives on its own dtype
//! is printed as a known divergence. A stage that solves a least-squares
//! system is compared with `exact_<stage>`, discorpy with numpy's lstsq
//! replaced by the exact solution, in the same way.
//!
//!     ORTHOSCOPIC_E2E_DIR=<out_dir> cargo nextest run --test e2e_examples --no-capture
#![cfg(feature = "io")]

use std::path::PathBuf;

use ndarray::{s, Array, Array1, Array2, Array3, ArrayD, Axis, Dimension};
use ndarray_npy::read_npy;
use orthoscopic::ndi::{self, Mode, PadMode};
use orthoscopic::prep::linepattern::{self as lprep, CrossOptions, SlopeOptions};
use orthoscopic::prep::preprocessing::{self as prep, Background, Dots, ParabolaMask};
use orthoscopic::proc::{self, InputOrder, Mapping, Method, Scale};
use orthoscopic::util::{self, Pad, UnwarpColorOptions};
use orthoscopic::{losa, post, Result};

#[derive(Clone, Copy, Debug)]
enum Tol {
    /// `|got - want| <= t`
    Abs(f64),
    /// `|got - want| <= t * |want|`
    Rel(f64),
}

const EXACT: Tol = Tol::Abs(0.0);
/// Point coordinates, in pixels.
const POINT: Tol = Tol::Abs(1e-9);
/// Centres, slopes, sizes and distances.
const VALUE: Tol = Tol::Rel(1e-9);
/// Least-squares coefficients, against `exact_<stage>`: numpy's lstsq is
/// itself up to 3e-5 off on these condition-1e14 systems.
const COEF: Tol = Tol::Rel(1e-6);
/// Images of 0..255 grey levels.
const GREY: Tol = Tol::Abs(1e-3);
/// Images scaled to 0..1.
const UNIT: Tol = Tol::Abs(4e-6);

trait Num: Copy {
    fn to(self) -> f64;
    fn of(v: f64) -> Self;
}

impl Num for f32 {
    fn to(self) -> f64 {
        self as f64
    }
    fn of(v: f64) -> Self {
        v as f32
    }
}

impl Num for f64 {
    fn to(self) -> f64 {
        self
    }
    fn of(v: f64) -> Self {
        v
    }
}

/// `(number of values out of tolerance, largest gap of all values)`; the gap
/// is relative for `Tol::Rel`.
fn gap(got: impl Iterator<Item = f64>, want: impl Iterator<Item = f64>, tol: Tol) -> (usize, f64) {
    let (mut count, mut worst) = (0, 0.0f64);
    for (g, w) in got.zip(want) {
        if g.is_nan() && w.is_nan() {
            continue;
        }
        let d = (g - w).abs();
        let (limit, size) = match tol {
            Tol::Abs(t) => (t, d),
            Tol::Rel(t) => (t * w.abs(), if d == 0.0 { 0.0 } else { d / w.abs() }),
        };
        if d.is_nan() || d > limit {
            count += 1;
        }
        worst = if size.is_nan() {
            f64::INFINITY
        } else {
            worst.max(size)
        };
    }
    (count, worst)
}

/// Whether two-column rows that differ only do so by the order of rows
/// sharing a sort key: discorpy sorts with numpy's `argsort`, which leaves
/// equal keys in no defined order. Returns the number of displaced rows.
fn tied(got: &[f64], want: &[f64], tol: Tol) -> Option<usize> {
    let rows = |v: &[f64]| v.as_chunks::<2>().0.to_vec();
    let differs = |(g, w): (&[f64; 2], &[f64; 2])| gap(g.iter().copied(), w.iter().copied(), tol).0;
    let displaced = rows(got)
        .iter()
        .zip(&rows(want))
        .filter(|&pair| differs(pair) > 0)
        .count();
    (0..2).find_map(|key| {
        let (mut g, mut w) = (rows(got), rows(want));
        let mut start = 0;
        while start < w.len() {
            let run = w[start..]
                .iter()
                .take_while(|r| r[key] == w[start][key])
                .count();
            for part in [&mut g[start..start + run], &mut w[start..start + run]] {
                part.sort_by(|a, b| a[1 - key].total_cmp(&b[1 - key]));
            }
            start += run;
        }
        g.iter()
            .zip(&w)
            .all(|pair| differs(pair) == 0)
            .then_some(displaced)
    })
}

fn split(points: &Array2<f64>, lengths: &[usize]) -> Vec<Array2<f64>> {
    let mut start = 0;
    lengths
        .iter()
        .map(|&n| {
            start += n;
            points.slice(s![start - n..start, ..]).to_owned()
        })
        .collect()
}

struct Flow {
    name: &'static str,
    dir: PathBuf,
    stages: usize,
    diffs: Vec<String>,
    /// The measured gap of every stage, printed with
    /// `ORTHOSCOPIC_E2E_VERBOSE`.
    gaps: Vec<String>,
    /// Stages that agree with discorpy only on the dtype the port carries.
    known: Vec<String>,
}

impl Flow {
    fn open(name: &'static str) -> Option<Flow> {
        let Ok(root) = std::env::var("ORTHOSCOPIC_E2E_DIR") else {
            println!("{name}: skipped, ORTHOSCOPIC_E2E_DIR is not set");
            return None;
        };
        let dir = PathBuf::from(root).join(name);
        assert!(
            !dir.join("ERROR.txt").exists(),
            "{name}: discorpy itself did not finish this flow, see ERROR.txt"
        );
        Some(Flow {
            name,
            dir,
            stages: 0,
            diffs: Vec::new(),
            gaps: Vec::new(),
            known: Vec::new(),
        })
    }

    fn path(&self, file: &str) -> PathBuf {
        self.dir.join(file)
    }

    /// A reference array of whatever dtype discorpy produced.
    fn want(&self, stage: &str) -> ArrayD<f64> {
        let path = self.path(&format!("{stage}.npy"));
        if let Ok(a) = read_npy::<_, ArrayD<f64>>(&path) {
            return a;
        }
        if let Ok(a) = read_npy::<_, ArrayD<f32>>(&path) {
            return a.mapv(f64::from);
        }
        if let Ok(a) = read_npy::<_, ArrayD<u8>>(&path) {
            return a.mapv(f64::from);
        }
        read_npy::<_, ArrayD<i64>>(&path)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .mapv(|v| v as f64)
    }

    /// A reference used as an input of the flow.
    fn given<T: Num, D: Dimension>(&self, stage: &str) -> Array<T, D> {
        self.want(stage).mapv(T::of).into_dimensionality().unwrap()
    }

    fn report(&mut self, stage: &str, what: String) {
        self.diffs.push(format!("{stage}: {what}"));
    }

    /// The reference the port can be held to when it is not discorpy's own
    /// result: its name and what it is.
    fn converted(&self, stage: &str, suffix: &str) -> Option<(String, &'static str)> {
        [
            ("exact_", "with its least squares solved exactly"),
            ("f64_", "on float64 lines"),
            ("f32_", "on a float32 image"),
        ]
        .into_iter()
        .map(|(prefix, input)| (format!("{prefix}{stage}"), input))
        .find(|(name, _)| self.path(&format!("{name}{suffix}.npy")).exists())
    }

    /// Notes rows that agree but for the order of equal sort keys.
    fn tied(&mut self, stage: &str, got: &[f64], want: &[f64], tol: Tol) -> bool {
        let Some(displaced) = tied(got, want, tol) else {
            return false;
        };
        self.known.push(format!(
            "{stage}: {displaced} rows of equal sort key in another order"
        ));
        true
    }

    /// Notes how far a stage that agrees on the converted input is from
    /// discorpy on its own dtype.
    fn note(
        &mut self,
        stage: &str,
        input: &str,
        got: impl Iterator<Item = f64>,
        real: impl Iterator<Item = f64>,
        tol: Tol,
    ) {
        let (count, worst) = gap(got, real, tol);
        self.known.push(format!(
            "{stage}: {count} values past {tol:?}, largest gap {worst:.3e}; compared with discorpy {input}"
        ));
    }

    /// Compare a stage; returns discorpy's result, for the next stage.
    fn cmp<T: Num, D: Dimension>(
        &mut self,
        stage: &str,
        got: Result<Array<T, D>>,
        tol: Tol,
    ) -> Array<T, D> {
        self.stages += 1;
        let real = self.want(stage);
        let next = real.mapv(T::of).into_dimensionality().unwrap();
        let converted = self.converted(stage, "");
        let want = match &converted {
            Some((name, _)) => self.want(name),
            None => real.clone(),
        };
        let got = match got {
            Ok(got) => got,
            Err(e) => {
                self.report(stage, format!("orthoscopic failed: {e}"));
                return next;
            }
        };
        if got.shape() != want.shape() {
            let what = format!("shape {:?}, discorpy {:?}", got.shape(), want.shape());
            self.report(stage, what);
            return next;
        }
        if let Some((_, input)) = converted {
            if got.shape() == real.shape() {
                let values = got.iter().map(|v| v.to());
                self.note(stage, input, values, real.iter().copied(), tol);
            } else {
                self.known.push(format!(
                    "{stage}: shape {:?}, discorpy {:?}; compared with discorpy {input}",
                    got.shape(),
                    real.shape()
                ));
            }
        }
        let (count, worst) = gap(got.iter().map(|v| v.to()), want.iter().copied(), tol);
        self.gaps.push(format!("{stage}: {worst:.3e}"));
        let flat = |a: &mut dyn Iterator<Item = f64>| a.collect::<Vec<f64>>();
        let pairs = got.ndim() == 2 && got.shape()[1] == 2;
        let (g, w) = (
            flat(&mut got.iter().map(|v| v.to())),
            flat(&mut want.iter().copied()),
        );
        if count > 0 && !(pairs && self.tied(stage, &g, &w, tol)) {
            let mut what = format!(
                "{count} of {} values differ, largest gap {worst:.3e} (allowed {tol:?})",
                want.len()
            );
            if want.len() <= 8 {
                let got: Vec<f64> = got.iter().map(|v| v.to()).collect();
                let want: Vec<f64> = want.iter().copied().collect();
                what += &format!(": {got:?}, discorpy {want:?}");
            }
            self.report(stage, what);
        }
        next
    }

    fn vals<const N: usize>(&mut self, stage: &str, got: Result<[f64; N]>, tol: Tol) -> [f64; N] {
        let out = self.cmp(stage, got.map(|v| Array1::from(v.to_vec())), tol);
        std::array::from_fn(|i| out[i])
    }

    fn coef(&mut self, stage: &str, got: Result<Array1<f64>>, tol: Tol) -> Vec<f64> {
        self.cmp(stage, got, tol).to_vec()
    }

    fn read_lines(&self, stage: &str) -> (Array2<f64>, Vec<usize>) {
        let points: Array2<f64> = self.given(&format!("{stage}_points"));
        let lengths = self
            .want(&format!("{stage}_lengths"))
            .iter()
            .map(|&n| n as usize)
            .collect();
        (points, lengths)
    }

    fn lines(&mut self, stage: &str, got: Result<Vec<Array2<f64>>>, tol: Tol) -> Vec<Array2<f64>> {
        self.stages += 1;
        let (real_points, real_lengths) = self.read_lines(stage);
        let next = split(&real_points, &real_lengths);
        let converted = self.converted(stage, "_points");
        let (points, lengths) = match &converted {
            Some((name, _)) => self.read_lines(name),
            None => (real_points.clone(), real_lengths.clone()),
        };
        let want = split(&points, &lengths);
        let got = match got {
            Ok(got) => got,
            Err(e) => {
                self.report(stage, format!("orthoscopic failed: {e}"));
                return next;
            }
        };
        let got_lengths: Vec<usize> = got.iter().map(|l| l.nrows()).collect();
        if let Some((_, input)) = converted {
            if got_lengths == real_lengths {
                let values = got.iter().flat_map(|l| l.iter().copied());
                self.note(stage, input, values, real_points.iter().copied(), tol);
            } else {
                self.known.push(format!(
                    "{stage}: line membership differs; compared with discorpy {input}"
                ));
            }
        }
        if got_lengths != lengths {
            let first = got_lengths
                .iter()
                .zip(&lengths)
                .position(|(a, b)| a != b)
                .unwrap_or(got_lengths.len().min(lengths.len()));
            let what = format!(
                "line membership: {} lines of {} points, discorpy {} lines of {} points, first different line {first}",
                got.len(),
                got_lengths.iter().sum::<usize>(),
                want.len(),
                lengths.iter().sum::<usize>(),
            );
            self.report(stage, what);
            return next;
        }
        let (count, worst) = gap(
            got.iter().flat_map(|l| l.iter().copied()),
            points.iter().copied(),
            tol,
        );
        self.gaps.push(format!("{stage}: {worst:.3e}"));
        let flat = |l: &Array2<f64>| l.iter().copied().collect::<Vec<f64>>();
        let displaced: Option<usize> = got
            .iter()
            .zip(&want)
            .map(|(g, w)| tied(&flat(g), &flat(w), tol))
            .sum();
        if let Some(displaced) = displaced.filter(|_| count > 0) {
            self.known.push(format!(
                "{stage}: {displaced} points of equal sort key in another order"
            ));
        } else if count > 0 {
            let what = format!(
                "{count} of {} coordinates differ, largest gap {worst:.3e} (allowed {tol:?})",
                points.len()
            );
            self.report(stage, what);
        }
        next
    }

    fn grid(
        &mut self,
        hor: &str,
        ver: &str,
        got: Result<proc::GridLines>,
        tol: Tol,
    ) -> proc::GridLines {
        let (got_hor, got_ver) = match got {
            Ok((h, v)) => (Ok(h), Ok(v)),
            Err(e) => (Err(e.clone_message()), Err(e.clone_message())),
        };
        (self.lines(hor, got_hor, tol), self.lines(ver, got_ver, tol))
    }

    fn finish(self) {
        if std::env::var_os("ORTHOSCOPIC_E2E_VERBOSE").is_some() {
            for gap in &self.gaps {
                println!("{}: gap {gap}", self.name);
            }
        }
        for known in &self.known {
            println!("{}: known {known}", self.name);
        }
        if self.diffs.is_empty() {
            println!(
                "{}: matches discorpy in all {} stages, {} of them on converted input",
                self.name,
                self.stages,
                self.known.len()
            );
            return;
        }
        println!(
            "{}: {} of {} stages differ; first: {}",
            self.name,
            self.diffs.len(),
            self.stages,
            self.diffs[0]
        );
        for diff in &self.diffs[1..] {
            println!("{}:     then {diff}", self.name);
        }
        panic!("{}: first differing stage {}", self.name, self.diffs[0]);
    }
}

trait CloneMessage {
    fn clone_message(&self) -> orthoscopic::Error;
}

impl CloneMessage for orthoscopic::Error {
    fn clone_message(&self) -> orthoscopic::Error {
        orthoscopic::Error::Numerical(self.to_string())
    }
}

fn to_f32(mat: &Array2<f64>) -> Array2<f32> {
    mat.mapv(|v| v as f32)
}

/// Arguments of the dot-pattern stages; the defaults are discorpy's.
struct DotArgs {
    size: f64,
    sel_size: Option<f64>,
    sel_ratio: Option<f64>,
    slope: f64,
    /// `(ratio, num_dot_miss, accepted_ratio)`
    group_hor: (f64, usize, f64),
    group_ver: (f64, usize, f64),
    residual: Option<f64>,
}

impl Default for DotArgs {
    fn default() -> Self {
        Self {
            size: 0.3,
            sel_size: Some(0.3),
            sel_ratio: Some(0.3),
            slope: 0.3,
            group_hor: (0.3, 6, 0.65),
            group_ver: (0.3, 6, 0.75),
            residual: Some(2.5),
        }
    }
}

type Lines = Vec<Array2<f64>>;

/// Binary image to refined lines.
fn dots(f: &mut Flow, mut mat1: Array2<f32>, a: &DotArgs) -> (Lines, Lines) {
    let size = prep::calc_size_distance(mat1.view(), a.size).map(|(s, d)| [s, d]);
    let [dot_size, dot_dist] = f.vals("size_dist", size, VALUE);
    if let Some(ratio) = a.sel_size {
        let got = prep::select_dots_based_size(mat1.view(), dot_size, ratio);
        mat1 = f.cmp("sel_size", got, EXACT);
    }
    if let Some(ratio) = a.sel_ratio {
        let got = prep::select_dots_based_ratio(mat1.view(), ratio);
        mat1 = f.cmp("sel_ratio", got, EXACT);
    }
    let slopes = prep::calc_hor_slope(mat1.view(), a.slope)
        .and_then(|h| prep::calc_ver_slope(mat1.view(), a.slope).map(|v| [h, v]));
    let [hor_slope, ver_slope] = f.vals("slopes", slopes, VALUE);
    let (ratio, miss, accepted) = a.group_hor;
    let got = prep::group_dots_hor_lines(
        Dots::Image(mat1.view()),
        hor_slope,
        dot_dist,
        ratio,
        miss,
        accepted,
    );
    let mut hor = f.lines("grp_hor", got, POINT);
    let (ratio, miss, accepted) = a.group_ver;
    let got = prep::group_dots_ver_lines(
        Dots::Image(mat1.view()),
        ver_slope,
        dot_dist,
        ratio,
        miss,
        accepted,
    );
    let mut ver = f.lines("grp_ver", got, POINT);
    if let Some(residual) = a.residual {
        let got = prep::remove_residual_dots_hor(&hor, hor_slope, residual);
        hor = f.lines("hor", got, POINT);
        let got = prep::remove_residual_dots_ver(&ver, ver_slope, residual);
        ver = f.lines("ver", got, POINT);
    }
    (hor, ver)
}

fn residuals(f: &mut Flow, name: &str, hor: &Lines, ver: &Lines, xc: f64, yc: f64) {
    let got = post::calc_residual_hor(hor, xc, yc);
    let res_hor = f.cmp(&format!("{name}_res_hor"), got, POINT);
    let got = post::calc_residual_ver(ver, xc, yc);
    let res_ver = f.cmp(&format!("{name}_res_ver"), got, POINT);
    let check = [
        post::check_distortion(res_hor.view()),
        post::check_distortion(res_ver.view()),
    ];
    f.vals(
        &format!("{name}_check"),
        Ok(check.map(|c| c as u8 as f64)),
        EXACT,
    );
}

fn vanishing(f: &mut Flow, p: &str, hor: &Lines, ver: &Lines) -> (Lines, Lines, f64, f64) {
    let got = proc::find_center_based_vanishing_points_iteration(hor, ver, 2, Method::Mean);
    let center = f.coef(
        &format!("{p}center"),
        got.map(|(x, y)| ndarray::arr1(&[x, y])),
        VALUE,
    );
    let (xc, yc) = (center[0], center[1]);
    let got = proc::correct_perspective_effect(hor, ver, xc, yc, Method::Mean, Scale::Mean);
    let (hor, ver) = f.grid(&format!("{p}corr_hor"), &format!("{p}corr_ver"), got, POINT);
    (hor, ver, xc, yc)
}

fn parabola(f: &mut Flow, p: &str, hor: &Lines, ver: &Lines, perspective: bool) -> (Lines, Lines) {
    let got = proc::regenerate_grid_points_parabola(hor, ver, perspective, false);
    f.grid(
        &format!("{p}regen_hor"),
        &format!("{p}regen_ver"),
        got,
        POINT,
    )
}

fn coarse(f: &mut Flow, p: &str, hor: &Lines, ver: &Lines) -> (f64, f64) {
    let got = proc::find_cod_coarse(hor, ver);
    let center = f.coef(
        &format!("{p}center"),
        got.map(|(x, y)| ndarray::arr1(&[x, y])),
        VALUE,
    );
    let (xc, yc) = (center[0], center[1]);
    (xc, yc)
}

fn unwarped_lines(
    f: &mut Flow,
    name: &str,
    forward: bool,
    hor: &Lines,
    ver: &Lines,
    (xc, yc): (f64, f64),
    fact: &[f64],
) {
    let unwarp = if forward {
        post::unwarp_line_forward
    } else {
        post::unwarp_line_backward
    };
    let uhor = f.lines(&format!("{name}_uhor"), unwarp(hor, xc, yc, fact), POINT);
    let uver = f.lines(&format!("{name}_uver"), unwarp(ver, xc, yc, fact), POINT);
    residuals(f, name, &uhor, &uver, xc, yc);
}

fn backward(
    f: &mut Flow,
    p: &str,
    hor: &Lines,
    ver: &Lines,
    (xc, yc): (f64, f64),
    num_coef: usize,
    mat0: Option<&Array2<f32>>,
) -> Vec<f64> {
    let got = proc::calc_coef_backward(hor, ver, xc, yc, num_coef, false, 0.3);
    let fact = f.coef(&format!("{p}bw_fact"), got, COEF);
    unwarped_lines(f, &format!("{p}bw"), false, hor, ver, (xc, yc), &fact);
    if let Some(mat0) = mat0 {
        let got = post::unwarp_image_backward(mat0.view(), xc, yc, &fact, 1, Mode::Reflect);
        f.cmp(&format!("{p}bw_img"), got, GREY);
    }
    fact
}

fn forward(
    f: &mut Flow,
    p: &str,
    hor: &Lines,
    ver: &Lines,
    (xc, yc): (f64, f64),
    mat0: &Array2<f32>,
) {
    let got = proc::calc_coef_forward(hor, ver, xc, yc, 5, false, 0.3);
    let fact = f.coef(&format!("{p}fw_fact"), got, COEF);
    unwarped_lines(f, &format!("{p}fw"), true, hor, ver, (xc, yc), &fact);
    let got = post::unwarp_image_forward(mat0.view(), xc, yc, &fact);
    f.cmp(&format!("{p}fw_img"), got, GREY);
}

fn backward_from_forward(
    f: &mut Flow,
    p: &str,
    hor: &Lines,
    ver: &Lines,
    (xc, yc): (f64, f64),
    mat0: &Array2<f32>,
    forward_lines: bool,
) {
    let (ffact, bfact) =
        match proc::calc_coef_backward_from_forward(hor, ver, xc, yc, 5, false, 0.3) {
            Ok((ffact, bfact)) => (Ok(ffact), Ok(bfact)),
            Err(e) => (Err(e.clone_message()), Err(e.clone_message())),
        };
    let ffact = f.coef(&format!("{p}bf_ffact"), ffact, COEF);
    let bfact = f.coef(&format!("{p}bf_bfact"), bfact, COEF);
    let fact = if forward_lines { &ffact } else { &bfact };
    let name = format!("{p}bf");
    unwarped_lines(f, &name, forward_lines, hor, ver, (xc, yc), fact);
    let got = post::unwarp_image_backward(mat0.view(), xc, yc, &bfact, 1, Mode::Reflect);
    f.cmp(&format!("{p}bf_img"), got, GREY);
}

/// The two settings of the scripts' `perspective` flag.
fn branch(
    f: &mut Flow,
    perspective: bool,
    hor: &Lines,
    ver: &Lines,
    vanishing_points: bool,
) -> (&'static str, Lines, Lines, (f64, f64)) {
    let p = if perspective { "p1_" } else { "p0_" };
    if perspective && vanishing_points {
        let (hor, ver, xc, yc) = vanishing(f, p, hor, ver);
        return (p, hor, ver, (xc, yc));
    }
    let (hor, ver) = if perspective {
        parabola(f, p, hor, ver, true)
    } else {
        (hor.clone(), ver.clone())
    };
    let center = coarse(f, p, &hor, &ver);
    (p, hor, ver, center)
}

fn example_01(name: &'static str) {
    let Some(mut f) = Flow::open(name) else {
        return;
    };
    let mat0: Array2<f32> = f.given("input");
    let got = prep::binarization(mat0.view(), 0.3, None, true);
    let mat1 = f.cmp("binarized", got, EXACT);
    let check = prep::check_num_dots(mat1.view());
    f.vals("check_num_dots", Ok([check as u8 as f64]), EXACT);
    let args = DotArgs {
        sel_ratio: Some(0.5),
        group_hor: (0.3, 6, 0.7),
        group_ver: (0.3, 6, 0.7),
        residual: Some(2.0),
        ..DotArgs::default()
    };
    let (hor, ver) = dots(&mut f, mat1, &args);
    residuals(&mut f, "before", &hor, &ver, 0.0, 0.0);
    for perspective in [false, true] {
        let (p, h, v, center) = branch(&mut f, perspective, &hor, &ver, true);
        backward(&mut f, p, &h, &v, center, 5, Some(&mat0));
        forward(&mut f, p, &h, &v, center, &mat0);
        backward_from_forward(&mut f, p, &h, &v, center, &mat0, false);
    }
    f.finish();
}

#[test]
fn example_01_dot_pattern_01() {
    example_01("ex01_dot_01");
}

#[test]
fn example_01_dot_pattern_02() {
    example_01("ex01_dot_02");
}

#[test]
fn example_01_dot_pattern_03() {
    example_01("ex01_dot_03");
}

#[test]
fn example_01_dot_pattern_04() {
    example_01("ex01_dot_04");
}

#[test]
fn example_01_dot_pattern_05() {
    example_01("ex01_dot_05");
}

#[test]
fn example_01_dot_pattern_06() {
    example_01("ex01_dot_06");
}

/// `calc_distor_coef` of example_02 and example_04.
fn simple(name: &'static str, vanishing_points: bool, chunk: bool) {
    let Some(mut f) = Flow::open(name) else {
        return;
    };
    let mat0: Array2<f32> = f.given("input");
    let got = prep::binarization(mat0.view(), 0.3, None, true);
    let mat1 = f.cmp("binarized", got, EXACT);
    let (hor, ver) = dots(&mut f, mat1, &DotArgs::default());
    for perspective in [false, true] {
        let (p, h, v, (xc, yc)) = branch(&mut f, perspective, &hor, &ver, vanishing_points);
        let got = proc::calc_coef_backward(&h, &v, xc, yc, 5, false, 0.3);
        let fact = f.coef(&format!("{p}bw_fact"), got, COEF);
        if chunk {
            let (height, width) = mat0.dim();
            let mat3d = Array3::from_shape_fn((3, height, width), |(_, i, j)| mat0[[i, j]]);
            let got = post::unwarp_chunk_slices_backward(mat3d.view(), xc, yc, &fact, 14, 20);
            f.cmp(&format!("{p}chunk"), got, GREY);
        } else {
            let got = post::unwarp_image_backward(mat0.view(), xc, yc, &fact, 1, Mode::Reflect);
            f.cmp(&format!("{p}bw_img"), got, GREY);
        }
    }
    f.finish();
}

#[test]
fn example_02() {
    simple("ex02", true, false);
}

#[test]
fn example_04() {
    simple("ex04", false, true);
}

#[test]
fn example_03() {
    let Some(mut f) = Flow::open("ex03") else {
        return;
    };
    let mat0: Array2<f32> = f.given("input");
    let got = prep::normalization_fft_f64(mat0.view(), 5.0, 100, PadMode::Reflect);
    let norm = f.cmp("normalized", got, VALUE);
    let got = prep::binarization(to_f32(&norm).view(), 0.5, None, true);
    let mat1 = f.cmp("binarized", got, EXACT);
    let args = DotArgs {
        sel_size: Some(0.9),
        sel_ratio: Some(1.0),
        group_hor: (0.3, 10, 0.6),
        group_ver: (0.3, 10, 0.6),
        residual: Some(2.0),
        ..DotArgs::default()
    };
    let (hor, ver) = dots(&mut f, mat1, &args);
    residuals(&mut f, "before", &hor, &ver, 0.0, 0.0);
    for perspective in [false, true] {
        let (p, h, v, center) = branch(&mut f, perspective, &hor, &ver, true);
        backward_from_forward(&mut f, p, &h, &v, center, &mat0, true);
    }
    f.finish();
}

#[test]
fn example_05() {
    let Some(mut f) = Flow::open("ex05") else {
        return;
    };
    let got = losa::load_metadata_txt(f.path("coef_dot_05.txt"));
    let meta = got.map(|(xc, yc, fact)| Array1::from_iter([xc, yc].into_iter().chain(fact)));
    let meta = f.cmp("metadata", meta, EXACT);
    let (xc, yc, fact) = (meta[0], meta[1], &meta.as_slice().unwrap()[2..]);
    let mat0: Array2<f32> = f.given("input");
    let (height, width) = mat0.dim();
    let mat3d = Array3::from_shape_fn((3, height, width), |(_, i, j)| mat0[[i, j]]);
    let mut slices = Array3::<f32>::zeros((121, 3, width));
    let mut got = Ok(());
    let shifts = (-100..=100).step_by(20);
    let pairs = shifts
        .clone()
        .flat_map(|xs| shifts.clone().map(move |ys| (xs, ys)));
    for (k, (xs, ys)) in pairs.enumerate() {
        match post::unwarp_slice_backward(mat3d.view(), xc + xs as f64, yc + ys as f64, fact, 14) {
            Ok(slice) => slices.index_axis_mut(Axis(0), k).assign(&slice),
            Err(e) => got = Err(e),
        }
    }
    f.cmp("slices", got.map(|()| slices), GREY);
    f.finish();
}

/// examples/unwarp.py with `-f none` or `-f norm`, `-n 5`.
fn unwarp_script(name: &'static str, norm: bool) {
    let Some(mut f) = Flow::open(name) else {
        return;
    };
    let mat0: Array2<f32> = f.given("input");
    let mut mat1 = mat0.clone();
    if norm {
        let got = prep::normalization_fft_f64(mat0.view(), 5.0, 40, PadMode::Reflect);
        mat1 = to_f32(&f.cmp("normalized", got, VALUE));
    }
    let got = prep::binarization(mat1.view(), 0.3, None, true);
    let mat1 = f.cmp("binarized", got, EXACT);
    let args = DotArgs {
        size: 0.5,
        sel_size: Some(0.5),
        group_hor: (0.3, 6, 0.65),
        group_ver: (0.3, 6, 0.65),
        residual: Some(2.0),
        ..DotArgs::default()
    };
    let (hor, ver) = dots(&mut f, mat1, &args);
    residuals(&mut f, "before", &hor, &ver, 0.0, 0.0);
    for perspective in [false, true] {
        let (p, h, v, center) = branch(&mut f, perspective, &hor, &ver, false);
        backward_from_forward(&mut f, p, &h, &v, center, &mat0, false);
    }
    f.finish();
}

#[test]
fn unwarp_dot_pattern_01() {
    unwarp_script("unwarp_01_none", false);
}

#[test]
fn unwarp_dot_pattern_01_normalized() {
    unwarp_script("unwarp_01_norm", true);
}

#[test]
fn unwarp_dot_pattern_05() {
    unwarp_script("unwarp_05_none", false);
}

#[test]
fn unwarp_dot_pattern_05_normalized() {
    unwarp_script("unwarp_05_norm", true);
}

/// Slopes, distances and cross points of a line pattern.
fn cross_points(
    f: &mut Flow,
    mat: &Array2<f32>,
    slope: &SlopeOptions,
    cross_hor: &CrossOptions,
    cross_ver: &CrossOptions,
) -> ([f64; 2], [f64; 2], Array2<f64>, Array2<f64>) {
    let got = lprep::calc_slope_distance_hor_lines(mat.view(), slope).map(|(s, d)| [s, d]);
    let hor = f.vals("slope_dist_hor", got, VALUE);
    let got = lprep::calc_slope_distance_ver_lines(mat.view(), slope).map(|(s, d)| [s, d]);
    let ver = f.vals("slope_dist_ver", got, VALUE);
    let got = lprep::get_cross_points_hor_lines(mat.view(), ver[0], ver[1], cross_hor);
    let pts_hor = f.cmp("pts_hor", got, POINT);
    let got = lprep::get_cross_points_ver_lines(mat.view(), hor[0], hor[1], cross_ver);
    let pts_ver = f.cmp("pts_ver", got, POINT);
    (hor, ver, pts_hor, pts_ver)
}

/// Cross points to refined lines with `group_dots_*_lines`.
fn group_points(
    f: &mut Flow,
    (pts_hor, pts_ver): (&Array2<f64>, &Array2<f64>),
    (slope_hor, dist_hor): (f64, f64),
    (slope_ver, dist_ver): (f64, f64),
    group_hor: (f64, usize, f64),
    group_ver: (f64, usize, f64),
) -> (Lines, Lines) {
    let (ratio, miss, accepted) = group_hor;
    let dots = Dots::Points(pts_hor.view());
    let got = prep::group_dots_hor_lines(dots, slope_hor, dist_hor, ratio, miss, accepted);
    let hor = f.lines("grp_hor", got, POINT);
    let (ratio, miss, accepted) = group_ver;
    let dots = Dots::Points(pts_ver.view());
    let got = prep::group_dots_ver_lines(dots, slope_ver, dist_ver, ratio, miss, accepted);
    let ver = f.lines("grp_ver", got, POINT);
    let got = prep::remove_residual_dots_hor(&hor, slope_hor, 2.0);
    let hor = f.lines("hor", got, POINT);
    let got = prep::remove_residual_dots_ver(&ver, slope_ver, 2.0);
    let ver = f.lines("ver", got, POINT);
    (hor, ver)
}

/// line_pattern/example_01.py (`ratio = 1.0`) and demo_04 (`ratio = 0.5`).
fn line_pattern(name: &'static str, ratio: f64) {
    let Some(mut f) = Flow::open(name) else {
        return;
    };
    let mat0: Array2<f32> = f.given("input");
    let cross = CrossOptions {
        ratio,
        sensitive: 0.1,
        ..CrossOptions::default()
    };
    let (sd_hor, sd_ver, pts_hor, pts_ver) =
        cross_points(&mut f, &mat0, &SlopeOptions::default(), &cross, &cross);
    let (hor, ver) = group_points(
        &mut f,
        (&pts_hor, &pts_ver),
        (sd_hor[0], sd_hor[1]),
        (sd_ver[0], sd_ver[1]),
        (0.3, 6, 0.65),
        (0.3, 6, 0.75),
    );
    let (hor, ver) = parabola(&mut f, "", &hor, &ver, true);
    residuals(&mut f, "before", &hor, &ver, 0.0, 0.0);
    let center = coarse(&mut f, "", &hor, &ver);
    backward(&mut f, "", &hor, &ver, center, 5, Some(&mat0));
    f.finish();
}

#[test]
fn line_pattern_example_01() {
    line_pattern("line_ex01", 1.0);
}

#[test]
fn demo_04() {
    line_pattern("demo_04", 0.5);
}

struct FisheyeTail<'a> {
    pts_hor: Array2<f64>,
    pts_ver: Array2<f64>,
    /// `(slope, distance)`
    hor: (f64, f64),
    ver: (f64, f64),
    shape: (usize, usize),
    hor_margin: (i64, i64),
    ver_margin: (i64, i64),
    residual: f64,
    colour: &'a [&'a str],
}

fn fisheye_tail(f: &mut Flow, t: FisheyeTail) {
    let (height, width) = t.shape;
    let mask = ParabolaMask {
        hor_curviness: 0.4,
        ver_curviness: 0.3,
        hor_margin: t.hor_margin,
        ver_margin: t.ver_margin,
        rotate: 0.0,
    };
    let got = prep::remove_points_using_parabola_mask(t.pts_hor.view(), height, width, &mask);
    let pts_hor = f.cmp("masked_hor", got, POINT);
    let got = prep::remove_points_using_parabola_mask(t.pts_ver.view(), height, width, &mask);
    let pts_ver = f.cmp("masked_ver", got, POINT);
    f.cmp(
        "mask",
        prep::make_parabola_mask(height, width, &mask),
        EXACT,
    );
    let group = prep::PolyfitGrouping {
        ratio: 0.1,
        num_dot_miss: 3,
        accepted_ratio: 0.65,
        overlap_ratio: 0.5,
        order: 2,
    };
    let (slope_hor, dist_hor) = t.hor;
    let (slope_ver, dist_ver) = t.ver;
    let got = prep::group_dots_hor_lines_based_polyfit(pts_hor.view(), slope_hor, dist_hor, &group);
    let hor = f.lines("grp_hor", got, POINT);
    let got = prep::group_dots_ver_lines_based_polyfit(pts_ver.view(), slope_ver, dist_ver, &group);
    let ver = f.lines("grp_ver", got, POINT);
    let got = prep::remove_residual_dots_hor(&hor, slope_hor, t.residual);
    let hor = f.lines("hor", got, POINT);
    let got = prep::remove_residual_dots_ver(&ver, slope_ver, t.residual);
    let ver = f.lines("ver", got, POINT);
    let (hor, ver, xc, yc) = vanishing(f, "", &hor, &ver);
    let got = proc::calc_coef_backward(&hor, &ver, xc, yc, 5, false, 0.3);
    let fact = f.coef("bw_fact", got, COEF);
    let options = UnwarpColorOptions {
        pad: Pad::All(400),
        ..UnwarpColorOptions::default()
    };
    for name in t.colour {
        let img: Array3<f32> = f.given(name);
        let got = util::unwarp_color_image_backward(img.view(), xc, yc, &fact, &options);
        f.cmp(&format!("{name}_corr"), got, GREY);
    }
}

#[test]
fn fisheye_dot_pattern() {
    let Some(mut f) = Flow::open("fisheye_dot") else {
        return;
    };
    let img0: Array2<f32> = f.given("input");
    let got = prep::normalization_fft_f64(img0.view(), 10.0, 100, PadMode::Reflect);
    let norm = f.cmp("normalized", got, VALUE);
    let got = prep::binarization(to_f32(&norm).view(), 0.3, None, true);
    let mat1 = f.cmp("binarized", got, EXACT);
    let size = prep::calc_size_distance(mat1.view(), 0.3).map(|(s, d)| [s, d]);
    let [_, dot_dist] = f.vals("size_dist", size, VALUE);
    let slopes = prep::calc_hor_slope(mat1.view(), 0.3)
        .and_then(|h| prep::calc_ver_slope(mat1.view(), 0.3).map(|v| [h, v]));
    let [slope_hor, slope_ver] = f.vals("slopes", slopes, VALUE);
    let got = prep::get_points_dot_pattern(mat1.view(), false, 0.3, None);
    let points = f.cmp("points", got, POINT);
    let tail = FisheyeTail {
        pts_hor: points.clone(),
        pts_ver: points,
        hor: (slope_hor, dot_dist),
        ver: (slope_ver, dot_dist),
        shape: img0.dim(),
        hor_margin: (450, 100),
        ver_margin: (100, 100),
        residual: 2.0,
        colour: &["colour", "test"],
    };
    fisheye_tail(&mut f, tail);
    f.finish();
}

fn fisheye_lines(
    name: &'static str,
    chessboard: bool,
    sensitive: f64,
    hor_margin: (i64, i64),
    ver_margin: (i64, i64),
    colour: &[&str],
) {
    let Some(mut f) = Flow::open(name) else {
        return;
    };
    let img0: Array2<f32> = f.given("input");
    let got = prep::normalization_fft_f64(img0.view(), 10.0, 100, PadMode::Reflect);
    let norm = to_f32(&f.cmp("normalized", got, VALUE));
    let slope = SlopeOptions {
        chessboard,
        ..SlopeOptions::default()
    };
    let cross = CrossOptions {
        bgr: lprep::Background::Bright,
        chessboard,
        radius: 9,
        sensitive,
        ..CrossOptions::default()
    };
    let (sd_hor, sd_ver, pts_hor, pts_ver) = cross_points(&mut f, &norm, &slope, &cross, &cross);
    let tail = FisheyeTail {
        pts_hor,
        pts_ver,
        hor: (sd_hor[0], sd_hor[1]),
        ver: (sd_ver[0], sd_ver[1]),
        shape: img0.dim(),
        hor_margin,
        ver_margin,
        residual: 3.0,
        colour,
    };
    fisheye_tail(&mut f, tail);
    f.finish();
}

#[test]
fn fisheye_line_pattern() {
    fisheye_lines(
        "fisheye_line",
        false,
        0.1,
        (400, 300),
        (150, 200),
        &["colour"],
    );
}

#[test]
fn fisheye_chessboard() {
    let colour = ["colour", "test"];
    fisheye_lines(
        "fisheye_chessboard",
        true,
        0.3,
        (500, 450),
        (250, 250),
        &colour,
    );
}

/// `find_cod_bailey`, then the parabola regeneration. The demos also plot
/// `_para_fit_hor`, `_para_fit_ver` and
/// `_generate_non_perspective_parabola_coef`, which are private here as
/// there; their result is checked through `regenerate_grid_points_parabola`.
fn bailey_and_parabola(f: &mut Flow, hor: &Lines, ver: &Lines) -> (Lines, Lines) {
    let got = proc::find_cod_bailey(hor, ver, 2);
    f.vals("bailey", got.map(|(x, y)| [x, y]), VALUE);
    parabola(f, "", hor, ver, true)
}

/// demo_01, and demo_02 with its parabola regeneration.
fn demo_dots(name: &'static str, accepted_ratio: Option<f64>, bailey: bool) {
    let Some(mut f) = Flow::open(name) else {
        return;
    };
    let mat0: Array2<f32> = f.given("input");
    let got = prep::binarization(mat0.view(), 0.3, None, true);
    let mat1 = f.cmp("binarized", got, EXACT);
    let mut args = DotArgs::default();
    if let Some(accepted) = accepted_ratio {
        args.group_hor.2 = accepted;
        args.group_ver.2 = accepted;
    }
    let (mut hor, mut ver) = dots(&mut f, mat1, &args);
    residuals(&mut f, "before", &hor, &ver, 0.0, 0.0);
    if bailey {
        (hor, ver) = bailey_and_parabola(&mut f, &hor, &ver);
    }
    let center = coarse(&mut f, "", &hor, &ver);
    backward(&mut f, "", &hor, &ver, center, 5, Some(&mat0));
    f.finish();
}

#[test]
fn demo_01() {
    demo_dots("demo_01", None, false);
}

#[test]
fn demo_02() {
    demo_dots("demo_02", Some(0.8), true);
}

#[test]
fn demo_03() {
    let Some(mut f) = Flow::open("demo_03") else {
        return;
    };
    let mat0: Array2<f32> = f.given("input");
    let got = prep::normalization_fft_f64(mat0.view(), 20.0, 100, PadMode::Reflect);
    let norm = to_f32(&f.cmp("normalized", got, VALUE));
    let got = prep::calculate_threshold(norm.view(), Background::Bright, 3.0);
    let [threshold] = f.vals("threshold", got.map(|t| [t]), VALUE);
    let got = prep::binarization(norm.view(), 0.5, Some(threshold), true);
    let mat1 = f.cmp("binarized", got, EXACT);
    let args = DotArgs {
        sel_size: Some(0.8),
        sel_ratio: Some(0.8),
        group_hor: (0.3, 10, 0.65),
        group_ver: (0.3, 10, 0.65),
        residual: Some(2.0),
        ..DotArgs::default()
    };
    let (hor, ver) = dots(&mut f, mat1, &args);
    residuals(&mut f, "before", &hor, &ver, 0.0, 0.0);
    let (hor, ver) = parabola(&mut f, "", &hor, &ver, true);
    let center = coarse(&mut f, "", &hor, &ver);
    backward(&mut f, "", &hor, &ver, center, 5, Some(&mat0));
    f.finish();
}

#[test]
fn demo_05() {
    let Some(mut f) = Flow::open("demo_05") else {
        return;
    };
    let mat0: Array2<f32> = f.given("input");
    let got = prep::normalization_fft_f64(mat0.view(), 20.0, 100, PadMode::Reflect);
    let norm = to_f32(&f.cmp("normalized", got, VALUE));
    let got = prep::calculate_threshold(norm.view(), Background::Bright, 1.5);
    let [threshold] = f.vals("threshold", got.map(|t| [t]), VALUE);
    let got = prep::binarization(norm.view(), 0.3, Some(threshold), true);
    let mat1 = f.cmp("binarized", got, EXACT);
    let args = DotArgs {
        sel_size: None,
        sel_ratio: None,
        group_hor: (0.3, 2, 0.6),
        group_ver: (0.3, 2, 0.6),
        residual: None,
        ..DotArgs::default()
    };
    let (hor0, ver0) = dots(&mut f, mat1, &args);
    residuals(&mut f, "before", &hor0, &ver0, 0.0, 0.0);
    let (hor1, ver1) = bailey_and_parabola(&mut f, &hor0, &ver0);
    let (xc, yc) = coarse(&mut f, "", &hor1, &ver1);
    let got = proc::calc_coef_backward(&hor1, &ver1, xc, yc, 4, false, 0.3);
    let fact = f.coef("bw_fact", got, COEF);
    let (hor2, ver2) = parabola(&mut f, "np_", &hor0, &ver0, false);
    let got = post::unwarp_line_backward(&hor2, xc, yc, &fact);
    let uhor = f.lines("bw_uhor", got, POINT);
    let got = post::unwarp_line_backward(&ver2, xc, yc, &fact);
    let uver = f.lines("bw_uver", got, POINT);
    residuals(&mut f, "bw", &uhor, &uver, xc, yc);
    let got = post::unwarp_image_backward(mat0.view(), xc, yc, &fact, 1, Mode::Reflect);
    let mat_rad = f.cmp("bw_img", got, GREY);
    let (source, target) = match proc::generate_source_target_perspective_points(
        &uhor,
        &uver,
        true,
        Scale::Mean,
        false,
    ) {
        Ok((source, target)) => (Ok(source), Ok(target)),
        Err(e) => (Err(e.clone_message()), Err(e.clone_message())),
    };
    let source = f.cmp("pers_source", source, POINT);
    let target = f.cmp("pers_target", target, POINT);
    let got = proc::calc_perspective_coefficients(&source, &target, Mapping::Backward);
    let coef = f.coef("pers_coef", got, COEF);
    let got = post::correct_perspective_image(mat_rad.view(), &coef, 1, Mode::Reflect, None);
    f.cmp("pers_img", got, GREY);
    f.finish();
}

/// `apply(channel)` on each channel of a `[row, col, channel]` image.
fn per_channel(
    img: &Array3<f32>,
    apply: impl Fn(ndarray::ArrayView2<f32>) -> Result<Array2<f32>>,
) -> Result<Array3<f32>> {
    let mut out = img.clone();
    for i in 0..img.dim().2 {
        let channel = apply(img.index_axis(Axis(2), i))?;
        out.index_axis_mut(Axis(2), i).assign(&channel);
    }
    Ok(out)
}

fn unwarp_channels(f: &mut Flow, name: &str, xc: f64, yc: f64, fact: &[f64]) {
    let img: Array3<f32> = f.given(name);
    let got = per_channel(&img, |channel| {
        post::unwarp_image_backward(channel, xc, yc, fact, 1, Mode::Reflect)
    });
    f.cmp(&format!("{name}_corr"), got, GREY);
}

#[test]
fn demo_06() {
    let Some(mut f) = Flow::open("demo_06") else {
        return;
    };
    let mat0: Array2<f32> = f.given("input");
    let got =
        lprep::convert_chessboard_to_linepattern(mat0.view(), true, lprep::Background::Bright, 3.0);
    let mat1 = f.cmp("line_pattern", got, Tol::Rel(1e-5));
    let slope = SlopeOptions {
        radius: 15,
        sensitive: 0.5,
        ..SlopeOptions::default()
    };
    let cross = CrossOptions {
        ratio: 0.3,
        norm: true,
        bgr: lprep::Background::Bright,
        radius: 15,
        sensitive: 0.5,
        denoise: true,
        subpixel: true,
        ..CrossOptions::default()
    };
    let cross_hor = CrossOptions {
        offset: 450,
        ..cross
    };
    let cross_ver = CrossOptions {
        offset: 150,
        ..cross
    };
    let (sd_hor, sd_ver, pts_hor, pts_ver) =
        cross_points(&mut f, &mat1, &slope, &cross_hor, &cross_ver);
    let (hor, ver) = group_points(
        &mut f,
        (&pts_hor, &pts_ver),
        (sd_hor[0], sd_hor[1]),
        (sd_ver[0], sd_ver[1]),
        (0.1, 2, 0.8),
        (0.1, 2, 0.8),
    );
    residuals(&mut f, "before", &hor, &ver, 0.0, 0.0);
    let (hor, ver) = parabola(&mut f, "", &hor, &ver, true);
    let (xc, yc) = coarse(&mut f, "", &hor, &ver);
    let fact = backward(&mut f, "", &hor, &ver, (xc, yc), 5, Some(&mat0));
    unwarp_channels(&mut f, "colour", xc, yc, &fact);
    unwarp_channels(&mut f, "test", xc, yc, &fact);
    f.finish();
}

#[test]
fn demo_07() {
    let Some(mut f) = Flow::open("demo_07") else {
        return;
    };
    let mat: Array3<f32> = f.given("input");
    let points = ndarray::arr2(&[
        [180.0, 1920.0],
        [1500.0, 1602.0],
        [2754.0, 2430.0],
        [942.0, 3246.0],
    ]);
    let (source, target) = match proc::generate_4_source_target_perspective_points(
        &points,
        InputOrder::Xy,
        false,
        Scale::Mean,
    ) {
        Ok((source, target)) => (Ok(source), Ok(target)),
        Err(e) => (Err(e.clone_message()), Err(e.clone_message())),
    };
    let source = f.cmp("source", source, POINT);
    let target = f.cmp("target", target, POINT);
    let got = proc::calc_perspective_coefficients(&source, &target, Mapping::Backward);
    let coef = f.coef("coef", got, COEF);
    let got = per_channel(&mat, |channel| {
        post::correct_perspective_image(channel, &coef, 1, Mode::Reflect, None)
    });
    f.cmp("corrected", got, GREY);
    let (sin, cos) = 35.0f64.to_radians().sin_cos();
    let mut target2 = target.clone();
    for (mut row, point) in target2.rows_mut().into_iter().zip(target.rows()) {
        let (x, y) = (point[1], point[0]);
        row[0] = (x * sin + y * cos) * 1.5 - 1000.0;
        row[1] = (x * cos - y * sin) * 1.5 + 2600.0;
    }
    let target2 = f.cmp("target2", Ok(target2), POINT);
    let got = proc::calc_perspective_coefficients(&source, &target2, Mapping::Backward);
    let coef2 = f.coef("coef2", got, COEF);
    let got = per_channel(&mat, |channel| {
        post::correct_perspective_image(channel, &coef2, 3, Mode::Reflect, None)
    });
    f.cmp("adjusted", got, GREY);
    f.finish();
}

#[test]
fn demo_08() {
    let Some(mut f) = Flow::open("demo_08") else {
        return;
    };
    let mat0 = f.cmp("input", losa::load_image(f.path("F_R_hazcam.png")), EXACT);
    let max = mat0.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mat0 = mat0 / max;
    let (height, width) = mat0.dim();
    let mut line_pattern = Array2::<f32>::zeros((height, width));
    for i in (50..height - 50).step_by(40) {
        line_pattern.slice_mut(s![i - 2..i + 3, ..]).fill(1.0);
    }
    let pad = width / 2;
    let got = ndi::pad(line_pattern.view(), [(pad, pad), (pad, pad)], PadMode::Edge)
        .and_then(|padded| ndi::rotate(padded.view(), 2.0));
    let mat_pad = f.cmp("pattern", got, UNIT);
    let list_power = [1.0, 1e-4, 1e-7, 1e-10, 1e-13];
    let mut list_coef = [1.0f64; 5];
    let ffact =
        |coef: &[f64; 5]| -> Vec<f64> { coef.iter().zip(list_power).map(|(c, p)| c * p).collect() };

    let step = |f: &mut Flow, name: String, xc: f64, yc: f64, ffact: &[f64]| {
        let (px, py) = (xc + pad as f64, yc + pad as f64);
        let got = post::unwarp_image_backward(mat_pad.view(), px, py, ffact, 1, Mode::Reflect)
            .map(|m| m.slice(s![pad..pad + height, pad..pad + width]).to_owned());
        f.cmp(&format!("{name}_warped"), got, UNIT);
        let ref_points: Array2<f64> = f.given(&format!("{name}_ref"));
        let got =
            proc::transform_coef_backward_and_forward(ffact, Mapping::Backward, Some(&ref_points));
        let bfact = f.coef(&format!("{name}_bfact"), got, COEF);
        let got = post::unwarp_image_backward(mat0.view(), xc, yc, &bfact, 1, Mode::Reflect);
        f.cmp(&format!("{name}_unwarped"), got, UNIT);
    };

    let (mut xcenter, ycenter) = ((width / 2) as f64, (height / 2) as f64);
    for (idx, stop, best) in [(4, 30, 24.0), (3, 10, 2.0), (2, 10, 5.0)] {
        for num in [0, stop / 2, stop] {
            let mut estimate = list_coef;
            estimate[idx] += num as f64;
            let name = format!("coef{idx}_{num}");
            step(&mut f, name, xcenter, ycenter, &ffact(&estimate));
        }
        list_coef[idx] = best;
    }
    let ffact = ffact(&list_coef);
    for num in [-50, 0, 50] {
        let name = format!("xcenter_{}", num + 50);
        step(&mut f, name, xcenter + num as f64, ycenter, &ffact);
    }
    xcenter = 646.0;
    for num in [-50, 0, 50] {
        let name = format!("ycenter_{}", num + 50);
        step(&mut f, name, xcenter, ycenter + num as f64, &ffact);
    }
    let ref_points: Vec<[f64; 2]> = (0..height)
        .step_by(50)
        .flat_map(|i| {
            (0..width)
                .step_by(50)
                .map(move |j| [i as f64 - ycenter, j as f64 - xcenter])
        })
        .collect();
    let ref_points = Array2::from(ref_points);
    let got =
        proc::transform_coef_backward_and_forward(&ffact, Mapping::Backward, Some(&ref_points));
    let bfact = f.coef("final_bfact", got, COEF);
    for name in ["F_R_hazcam", "rock_core1", "rock_core2"] {
        unwarp_channels(&mut f, name, xcenter, ycenter, &bfact);
    }
    f.finish();
}
