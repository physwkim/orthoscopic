"""Whole-flow references: every calibration flow of discorpy's examples, run
with real discorpy on its own data, with the result of every stage saved for
tests/e2e_examples.rs. The output is too big for the repository:

    NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL" \
    PYTHONPATH=<discorpy> python tools/gen_e2e_examples.py <discorpy>/data <out_dir> [flow ...]
    ORTHOSCOPIC_E2E_DIR=<out_dir> cargo nextest run --test e2e_examples

Each flow gets a directory. The input is saved as discorpy decoded it (JPEG
decoders differ by a grey level), a group of lines as `<stage>_points.npy`
plus `<stage>_lengths.npy`. A flow discorpy cannot finish leaves `ERROR.txt`
naming the last stage it reached.

orthoscopic carries an image in float32 and a line in float64. Where discorpy
hands a function a float64 image (the result of `normalization_fft`) or
float32 lines (the result of `regenerate_grid_points_parabola`), the stage is
saved a second time as `f32_<stage>` or `f64_<stage>`: the same function on
the same input converted to the dtype the port has. A stage that solves a
least-squares system is saved as `exact_<stage>` too, see `exactly`.

Where a script only builds test data, the size is cut: the 600-projection
stack of example_04/05 is 3 deep, and demo_08's parameter scans keep their
first, middle and last step.
"""
import os
import shutil
import sys
import traceback
import warnings
from fractions import Fraction
from multiprocessing import Pool

import numpy as np
import scipy.ndimage as ndi

import discorpy.losa.loadersaver as losa
import discorpy.post.postprocessing as post
import discorpy.prep.linepattern as lprep
import discorpy.prep.preprocessing as prep
import discorpy.proc.processing as proc
import discorpy.util.utility as util

warnings.filterwarnings("ignore")
DATA, OUT = sys.argv[1], sys.argv[2]


class Rec:
    def __init__(self, flow):
        self.dir = os.path.join(OUT, flow)
        shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir)
        self.last = "(start)"

    def arr(self, name, a):
        a = np.asarray(a)
        if a.dtype == bool:
            a = a.astype(np.uint8)
        np.save(os.path.join(self.dir, name + ".npy"), a)
        self.last = name

    def binary(self, name, a):
        assert np.array_equal(a, np.uint8(a))
        self.arr(name, np.uint8(a))

    def vals(self, name, *v):
        self.arr(name, np.asarray(v, dtype=np.float64).ravel())

    def lines(self, name, lines):
        lines = [np.asarray(line, dtype=np.float64).reshape(-1, 2) for line in lines]
        points = np.concatenate(lines) if lines else np.zeros((0, 2))
        self.arr(name + "_points", points)
        self.arr(name + "_lengths", np.array([len(line) for line in lines], dtype=np.int64))
        self.last = name


def is32(lines):
    return len(lines) > 0 and getattr(lines[0], "dtype", None) == np.float32


def as64(lines):
    return [np.float64(line) for line in lines]


def exact_lstsq(a, b, rcond=None):
    """The least-squares solution in rational arithmetic, rounded to float64."""
    a, b = np.float64(a), np.float64(b)
    n = a.shape[1]
    rows = [[Fraction(float(v)) for v in row] for row in a]
    rhs = [Fraction(float(v)) for v in b]
    g = [[sum(row[i] * row[j] for row in rows) for j in range(n)] for i in range(n)]
    h = [sum(row[i] * v for row, v in zip(rows, rhs)) for i in range(n)]
    for i in range(n):
        p = next(k for k in range(i, n) if g[k][i] != 0)
        g[i], g[p], h[i], h[p] = g[p], g[i], h[p], h[i]
        for k in range(i + 1, n):
            f = g[k][i] / g[i][i]
            g[k] = [x - f * y for x, y in zip(g[k], g[i])]
            h[k] -= f * h[i]
    x = [Fraction(0)] * n
    for i in reversed(range(n)):
        x[i] = (h[i] - sum(g[i][j] * x[j] for j in range(i + 1, n))) / g[i][i]
    return (np.array([float(v) for v in x]),)


def exactly(func, *args, **kw):
    """`func` with discorpy's `np.linalg.lstsq` solved exactly, on float64
    lines: these systems have a condition number of 1e7 to 1e14, and numpy's
    own solution is up to 3e-5 from the exact one."""
    args = [as64(a) if getattr(a, "__len__", None) and is32(a) else a for a in args]
    real, np.linalg.lstsq = np.linalg.lstsq, exact_lstsq
    try:
        return func(*args, **kw)
    finally:
        np.linalg.lstsq = real


def on_image(r, name, func, mat, *args, **kw):
    """`func(mat, ...)`, and on the float32 copy of a float64 `mat`."""
    res = func(mat, *args, **kw)
    if mat.dtype == np.float64:
        alt = func(np.float32(mat), *args, **kw)
        if np.ndim(alt) == 2 and np.asarray(alt).shape[1] != 2:
            r.binary("f32_" + name, alt)
        elif np.ndim(alt) == 2:
            r.arr("f32_" + name, alt)
        else:
            r.vals("f32_" + name, *np.ravel(alt))
    return res


def load(r, rel, name="input", **kw):
    mat = losa.load_image(os.path.join(DATA, rel), **kw)
    r.arr(name, mat)
    return mat


def dots(r, mat1, size_kw, sel_size_kw, sel_ratio_kw, slope_kw, hor_kw, ver_kw, res_kw):
    """Binary image to refined lines; `None` for a `select_*` skips it."""
    dot_size, dot_dist = prep.calc_size_distance(mat1, **size_kw)
    r.vals("size_dist", dot_size, dot_dist)
    if sel_size_kw is not None:
        mat1 = prep.select_dots_based_size(mat1, dot_size, **sel_size_kw)
        r.binary("sel_size", mat1)
    if sel_ratio_kw is not None:
        mat1 = prep.select_dots_based_ratio(mat1, **sel_ratio_kw)
        r.binary("sel_ratio", mat1)
    hor_slope = prep.calc_hor_slope(mat1, **slope_kw)
    ver_slope = prep.calc_ver_slope(mat1, **slope_kw)
    r.vals("slopes", hor_slope, ver_slope)
    hor = prep.group_dots_hor_lines(mat1, hor_slope, dot_dist, **hor_kw)
    r.lines("grp_hor", hor)
    ver = prep.group_dots_ver_lines(mat1, ver_slope, dot_dist, **ver_kw)
    r.lines("grp_ver", ver)
    if res_kw is not None:
        hor = prep.remove_residual_dots_hor(hor, hor_slope, **res_kw)
        r.lines("hor", hor)
        ver = prep.remove_residual_dots_ver(ver, ver_slope, **res_kw)
        r.lines("ver", ver)
    return hor, ver


def residuals(r, name, hor, ver, xc, yc):
    res_hor = post.calc_residual_hor(hor, xc, yc)
    r.arr(name + "_res_hor", res_hor)
    res_ver = post.calc_residual_ver(ver, xc, yc)
    r.arr(name + "_res_ver", res_ver)
    r.vals(name + "_check", post.check_distortion(res_hor), post.check_distortion(res_ver))
    if is32(hor):
        res_hor = post.calc_residual_hor(as64(hor), xc, yc)
        r.arr("f64_" + name + "_res_hor", res_hor)
        res_ver = post.calc_residual_ver(as64(ver), xc, yc)
        r.arr("f64_" + name + "_res_ver", res_ver)


def vanishing(r, p, hor, ver):
    xc, yc = proc.find_center_based_vanishing_points_iteration(hor, ver, iteration=2)
    r.vals(p + "center", xc, yc)
    hor0, ver0 = hor, ver
    hor, ver = proc.correct_perspective_effect(hor, ver, xc, yc)
    r.lines(p + "corr_hor", hor)
    r.lines(p + "corr_ver", ver)
    alt = exactly(proc.correct_perspective_effect, hor0, ver0, xc, yc)
    r.lines("exact_" + p + "corr_hor", alt[0])
    r.lines("exact_" + p + "corr_ver", alt[1])
    return hor, ver, xc, yc


def parabola(r, p, hor, ver, perspective):
    hor, ver = proc.regenerate_grid_points_parabola(hor, ver, perspective=perspective)
    r.lines(p + "regen_hor", hor)
    r.lines(p + "regen_ver", ver)
    return hor, ver


def coarse(r, p, hor, ver):
    xc, yc = proc.find_cod_coarse(hor, ver)
    r.vals(p + "center", xc, yc)
    if is32(hor):
        r.vals("f64_" + p + "center", *proc.find_cod_coarse(as64(hor), as64(ver)))
    return xc, yc


def coef_backward(r, name, hor, ver, xc, yc, num_coef):
    fact = proc.calc_coef_backward(hor, ver, xc, yc, num_coef)
    r.arr(name, fact)
    if is32(hor):
        r.arr("f64_" + name, proc.calc_coef_backward(as64(hor), as64(ver), xc, yc, num_coef))
    r.arr("exact_" + name, exactly(proc.calc_coef_backward, hor, ver, xc, yc, num_coef))
    return fact


def unwarp_lines(r, name, func, lines, xc, yc, fact):
    out = func(lines, xc, yc, fact)
    r.lines(name, out)
    if is32(lines):
        r.lines("f64_" + name, func(as64(lines), xc, yc, fact))
    return out


def backward(r, p, hor, ver, xc, yc, num_coef, mat0, image=True):
    fact = coef_backward(r, p + "bw_fact", hor, ver, xc, yc, num_coef)
    uhor = unwarp_lines(r, p + "bw_uhor", post.unwarp_line_backward, hor, xc, yc, fact)
    uver = unwarp_lines(r, p + "bw_uver", post.unwarp_line_backward, ver, xc, yc, fact)
    residuals(r, p + "bw", uhor, uver, xc, yc)
    if image:
        r.arr(p + "bw_img", post.unwarp_image_backward(mat0, xc, yc, fact))
    return fact


def forward(r, p, hor, ver, xc, yc, num_coef, mat0):
    fact = proc.calc_coef_forward(hor, ver, xc, yc, num_coef)
    r.arr(p + "fw_fact", fact)
    if is32(hor):
        r.arr("f64_" + p + "fw_fact",
              proc.calc_coef_forward(as64(hor), as64(ver), xc, yc, num_coef))
    r.arr("exact_" + p + "fw_fact", exactly(proc.calc_coef_forward, hor, ver, xc, yc, num_coef))
    uhor = unwarp_lines(r, p + "fw_uhor", post.unwarp_line_forward, hor, xc, yc, fact)
    uver = unwarp_lines(r, p + "fw_uver", post.unwarp_line_forward, ver, xc, yc, fact)
    residuals(r, p + "fw", uhor, uver, xc, yc)
    r.arr(p + "fw_img", post.unwarp_image_forward(mat0, xc, yc, fact))


def backward_from_forward(r, p, hor, ver, xc, yc, num_coef, mat0, lines="backward"):
    ffact, bfact = proc.calc_coef_backward_from_forward(hor, ver, xc, yc, num_coef)
    r.arr(p + "bf_ffact", ffact)
    r.arr(p + "bf_bfact", bfact)
    if is32(hor):
        alt = proc.calc_coef_backward_from_forward(as64(hor), as64(ver), xc, yc, num_coef)
        r.arr("f64_" + p + "bf_ffact", alt[0])
        r.arr("f64_" + p + "bf_bfact", alt[1])
    alt = exactly(proc.calc_coef_backward_from_forward, hor, ver, xc, yc, num_coef)
    r.arr("exact_" + p + "bf_ffact", alt[0])
    r.arr("exact_" + p + "bf_bfact", alt[1])
    if lines == "backward":
        func, fact = post.unwarp_line_backward, bfact
    else:
        func, fact = post.unwarp_line_forward, ffact
    uhor = unwarp_lines(r, p + "bf_uhor", func, hor, xc, yc, fact)
    uver = unwarp_lines(r, p + "bf_uver", func, ver, xc, yc, fact)
    residuals(r, p + "bf", uhor, uver, xc, yc)
    r.arr(p + "bf_img", post.unwarp_image_backward(mat0, xc, yc, bfact))


def branch(r, perspective, hor, ver, how):
    """The two settings of the scripts' `perspective` flag."""
    p = "p1_" if perspective else "p0_"
    if perspective and how == "vanishing":
        hor, ver, xc, yc = vanishing(r, p, hor, ver)
    else:
        if perspective:
            hor, ver = parabola(r, p, hor, ver, True)
        xc, yc = coarse(r, p, hor, ver)
    return p, hor, ver, xc, yc


def example_01(r, name):
    mat0 = load(r, name)
    mat1 = prep.binarization(np.copy(mat0), ratio=0.3, thres=None)
    r.binary("binarized", mat1)
    r.vals("check_num_dots", prep.check_num_dots(mat1))
    hor, ver = dots(r, mat1, dict(ratio=0.3), dict(ratio=0.3), dict(ratio=0.5), dict(ratio=0.3),
                    dict(ratio=0.3, num_dot_miss=6, accepted_ratio=0.7),
                    dict(ratio=0.3, num_dot_miss=6, accepted_ratio=0.7), dict(residual=2.0))
    residuals(r, "before", hor, ver, 0.0, 0.0)
    for perspective in (False, True):
        p, h, v, xc, yc = branch(r, perspective, hor, ver, "vanishing")
        backward(r, p, h, v, xc, yc, 5, mat0)
        forward(r, p, h, v, xc, yc, 5, mat0)
        backward_from_forward(r, p, h, v, xc, yc, 5, mat0)


def simple(r, name, how, chunk):
    """`calc_distor_coef` of example_02 and example_04."""
    mat0 = load(r, name)
    mat1 = prep.binarization(mat0)
    r.binary("binarized", mat1)
    hor, ver = dots(r, mat1, {}, {}, {}, {}, {}, {}, {})
    for perspective in (False, True):
        p, h, v, xc, yc = branch(r, perspective, hor, ver, how)
        fact = coef_backward(r, p + "bw_fact", h, v, xc, yc, 5)
        if chunk:
            mat3d = np.zeros((3,) + mat0.shape, dtype=np.float32)
            mat3d[:] = mat0
            r.arr(p + "chunk", post.unwarp_chunk_slices_backward(mat3d, xc, yc, fact, 14, 20))
        else:
            r.arr(p + "bw_img", post.unwarp_image_backward(mat0, xc, yc, fact))


def example_03(r):
    mat0 = load(r, "dot_pattern_04.jpg")
    mat1 = prep.normalization_fft(mat0, sigma=5)
    r.arr("normalized", mat1)
    mat1 = on_image(r, "binarized", prep.binarization, mat1, ratio=0.5, thres=None)
    r.binary("binarized", mat1)
    hor, ver = dots(r, mat1, dict(ratio=0.3), dict(ratio=0.9), dict(ratio=1.0), dict(ratio=0.3),
                    dict(ratio=0.3, num_dot_miss=10, accepted_ratio=0.6),
                    dict(ratio=0.3, num_dot_miss=10, accepted_ratio=0.6), dict(residual=2.0))
    residuals(r, "before", hor, ver, 0.0, 0.0)
    for perspective in (False, True):
        p, h, v, xc, yc = branch(r, perspective, hor, ver, "vanishing")
        backward_from_forward(r, p, h, v, xc, yc, 5, mat0, lines="forward")


def example_05(r):
    shutil.copy(os.path.join(DATA, "coef_dot_05.txt"), r.dir)
    xc, yc, fact = losa.load_metadata_txt(os.path.join(DATA, "coef_dot_05.txt"))
    r.arr("metadata", np.concatenate([[xc, yc], fact]))
    mat0 = load(r, "dot_pattern_05.jpg")
    mat3d = np.zeros((3,) + mat0.shape, dtype=np.float32)
    mat3d[:] = mat0
    slices = [post.unwarp_slice_backward(mat3d, xc + xs, yc + ys, fact, 14)
              for xs in range(-100, 120, 20) for ys in range(-100, 120, 20)]
    r.arr("slices", np.asarray(slices))


def unwarp_script(r, name, flat):
    """examples/unwarp.py with `-f none` or `-f norm`, `-n 5`."""
    mat0 = load(r, name)
    mat1 = mat0
    if flat == "norm":
        mat1 = prep.normalization_fft(mat0, sigma=5, pad=40)
        r.arr("normalized", mat1)
    mat1 = on_image(r, "binarized", prep.binarization, mat1, ratio=0.3, thres=None)
    r.binary("binarized", mat1)
    hor, ver = dots(r, mat1, dict(ratio=0.5), dict(ratio=0.5), dict(ratio=0.3), dict(ratio=0.3),
                    dict(ratio=0.3, num_dot_miss=6, accepted_ratio=0.65),
                    dict(ratio=0.3, num_dot_miss=6, accepted_ratio=0.65), dict(residual=2.0))
    residuals(r, "before", hor, ver, 0.0, 0.0)
    for perspective in (False, True):
        p, h, v, xc, yc = branch(r, perspective, hor, ver, "parabola")
        backward_from_forward(r, p, h, v, xc, yc, 5, mat0)


def line_pattern(r, ratio):
    """line_pattern/example_01.py (`ratio=1.0`) and demo_04 (`ratio=0.5`)."""
    mat0 = load(r, "line_pattern_01.jpg")
    slope_hor, dist_hor = lprep.calc_slope_distance_hor_lines(mat0)
    r.vals("slope_dist_hor", slope_hor, dist_hor)
    slope_ver, dist_ver = lprep.calc_slope_distance_ver_lines(mat0)
    r.vals("slope_dist_ver", slope_ver, dist_ver)
    pts_hor = lprep.get_cross_points_hor_lines(mat0, slope_ver, dist_ver, ratio=ratio, sensitive=0.1)
    r.arr("pts_hor", pts_hor)
    pts_ver = lprep.get_cross_points_ver_lines(mat0, slope_hor, dist_hor, ratio=ratio, sensitive=0.1)
    r.arr("pts_ver", pts_ver)
    hor = prep.group_dots_hor_lines(pts_hor, slope_hor, dist_hor)
    r.lines("grp_hor", hor)
    ver = prep.group_dots_ver_lines(pts_ver, slope_ver, dist_ver)
    r.lines("grp_ver", ver)
    hor = prep.remove_residual_dots_hor(hor, slope_hor, 2.0)
    r.lines("hor", hor)
    ver = prep.remove_residual_dots_ver(ver, slope_ver, 2.0)
    r.lines("ver", ver)
    hor, ver = parabola(r, "", hor, ver, True)
    residuals(r, "before", hor, ver, 0.0, 0.0)
    xc, yc = coarse(r, "", hor, ver)
    backward(r, "", hor, ver, xc, yc, 5, mat0)


def fisheye_tail(r, pts_hor, pts_ver, slope_hor, slope_ver, dist_hor, dist_ver, height, width,
                 hor_margin, ver_margin, residual, colour):
    mask = dict(hor_curviness=0.4, ver_curviness=0.3, hor_margin=hor_margin, ver_margin=ver_margin)
    pts_hor = prep.remove_points_using_parabola_mask(pts_hor, height, width, **mask)
    r.arr("masked_hor", pts_hor)
    pts_ver = prep.remove_points_using_parabola_mask(pts_ver, height, width, **mask)
    r.arr("masked_ver", pts_ver)
    r.binary("mask", prep.make_parabola_mask(height, width, **mask))
    group = dict(ratio=0.1, num_dot_miss=3, accepted_ratio=0.65, order=2)
    hor = prep.group_dots_hor_lines_based_polyfit(pts_hor, slope_hor, dist_hor, **group)
    r.lines("grp_hor", hor)
    ver = prep.group_dots_ver_lines_based_polyfit(pts_ver, slope_ver, dist_ver, **group)
    r.lines("grp_ver", ver)
    hor = prep.remove_residual_dots_hor(hor, slope_hor, residual)
    r.lines("hor", hor)
    ver = prep.remove_residual_dots_ver(ver, slope_ver, residual)
    r.lines("ver", ver)
    hor, ver, xc, yc = vanishing(r, "", hor, ver)
    fact = coef_backward(r, "bw_fact", hor, ver, xc, yc, 5)
    for name, rel in colour:
        img = load(r, rel, name=name, average=False)
        r.arr(name + "_corr", util.unwarp_color_image_backward(img, xc, yc, fact, pad=400))


def fisheye_dot(r):
    img0 = load(r, "fisheye/GoPro8_dot_pattern.jpg")
    height, width = img0.shape
    img_norm = prep.normalization_fft(img0, 10)
    r.arr("normalized", img_norm)
    mat1 = on_image(r, "binarized", prep.binarization, img_norm, ratio=0.3)
    r.binary("binarized", mat1)
    dot_size, dist_dot = prep.calc_size_distance(mat1, ratio=0.3)
    r.vals("size_dist", dot_size, dist_dot)
    slope_hor = prep.calc_hor_slope(mat1, ratio=0.3)
    slope_ver = prep.calc_ver_slope(mat1, ratio=0.3)
    r.vals("slopes", slope_hor, slope_ver)
    points = prep.get_points_dot_pattern(mat1, binarize=False)
    r.arr("points", points)
    fisheye_tail(r, points, np.copy(points), slope_hor, slope_ver, dist_dot, dist_dot, height,
                 width, (450, 100), (100, 100), 2.0,
                 [("colour", "fisheye/GoPro8_dot_pattern.jpg"),
                  ("test", "fisheye/GoPro8_testing_image.jpg")])


def fisheye_lines(r, rel, chessboard, sensitive, hor_margin, ver_margin, colour):
    img0 = load(r, rel)
    height, width = img0.shape
    img_norm = prep.normalization_fft(img0, 10)
    r.arr("normalized", img_norm)
    slope_hor, dist_hor = on_image(r, "slope_dist_hor", lprep.calc_slope_distance_hor_lines,
                                   img_norm, chessboard=chessboard)
    r.vals("slope_dist_hor", slope_hor, dist_hor)
    slope_ver, dist_ver = on_image(r, "slope_dist_ver", lprep.calc_slope_distance_ver_lines,
                                   img_norm, chessboard=chessboard)
    r.vals("slope_dist_ver", slope_ver, dist_ver)
    cross = dict(bgr="bright", chessboard=chessboard, radius=9, sensitive=sensitive)
    pts_hor = on_image(r, "pts_hor", lprep.get_cross_points_hor_lines, img_norm, slope_ver,
                       dist_ver, **cross)
    r.arr("pts_hor", pts_hor)
    pts_ver = on_image(r, "pts_ver", lprep.get_cross_points_ver_lines, img_norm, slope_hor,
                       dist_hor, **cross)
    r.arr("pts_ver", pts_ver)
    fisheye_tail(r, pts_hor, pts_ver, slope_hor, slope_ver, dist_hor, dist_ver, height, width,
                 hor_margin, ver_margin, 3.0, colour)


def demo_dots(r, name, accepted_ratio, bailey):
    """demo_01, and demo_02 up to its parabola regeneration."""
    mat0 = load(r, name)
    mat1 = prep.binarization(mat0)
    r.binary("binarized", mat1)
    group = {} if accepted_ratio is None else dict(accepted_ratio=accepted_ratio)
    hor, ver = dots(r, mat1, {}, {}, {}, {}, group, group, {})
    residuals(r, "before", hor, ver, 0.0, 0.0)
    if bailey:
        hor, ver = bailey_and_parabola(r, hor, ver)
    xc, yc = coarse(r, "", hor, ver)
    backward(r, "", hor, ver, xc, yc, 5, mat0)


def bailey_and_parabola(r, hor, ver):
    xt, yt = proc.find_cod_bailey(hor, ver)
    r.vals("bailey", xt, yt)
    r.arr("para_hor", proc._para_fit_hor(hor, xt, yt)[0])
    r.arr("para_ver", proc._para_fit_ver(ver, xt, yt)[0])
    hor_corr, ver_corr = proc._generate_non_perspective_parabola_coef(hor, ver)[0:2]
    r.arr("para_hor_corr", hor_corr)
    r.arr("para_ver_corr", ver_corr)
    return parabola(r, "", hor, ver, True)


def demo_03(r):
    mat0 = load(r, "dot_pattern_04.jpg")
    mat1 = prep.normalization_fft(mat0, sigma=20)
    r.arr("normalized", mat1)
    threshold = on_image(r, "threshold", prep.calculate_threshold, mat1, bgr="bright", snr=3.0)
    r.vals("threshold", threshold)
    mat1 = on_image(r, "binarized", prep.binarization, mat1, ratio=0.5, thres=threshold)
    r.binary("binarized", mat1)
    group = dict(ratio=0.3, num_dot_miss=10, accepted_ratio=0.65)
    hor, ver = dots(r, mat1, {}, dict(ratio=0.8), dict(ratio=0.8), {}, group, group,
                    dict(residual=2.0))
    residuals(r, "before", hor, ver, 0.0, 0.0)
    hor, ver = parabola(r, "", hor, ver, True)
    xc, yc = coarse(r, "", hor, ver)
    backward(r, "", hor, ver, xc, yc, 5, mat0)


def demo_05(r):
    mat0 = load(r, "dot_pattern_06.jpg")
    mat1 = prep.normalization_fft(mat0, sigma=20)
    r.arr("normalized", mat1)
    threshold = on_image(r, "threshold", prep.calculate_threshold, mat1, bgr="bright", snr=1.5)
    r.vals("threshold", threshold)
    mat1 = on_image(r, "binarized", prep.binarization, mat1, thres=threshold)
    r.binary("binarized", mat1)
    group = dict(ratio=0.3, num_dot_miss=2, accepted_ratio=0.6)
    hor0, ver0 = dots(r, mat1, {}, None, None, {}, group, group, None)
    residuals(r, "before", hor0, ver0, 0.0, 0.0)
    hor1, ver1 = bailey_and_parabola(r, hor0, ver0)
    xc, yc = coarse(r, "", hor1, ver1)
    fact = coef_backward(r, "bw_fact", hor1, ver1, xc, yc, 4)
    hor2, ver2 = parabola(r, "np_", hor0, ver0, False)
    uhor = unwarp_lines(r, "bw_uhor", post.unwarp_line_backward, hor2, xc, yc, fact)
    uver = unwarp_lines(r, "bw_uver", post.unwarp_line_backward, ver2, xc, yc, fact)
    residuals(r, "bw", uhor, uver, xc, yc)
    mat_rad = post.unwarp_image_backward(mat0, xc, yc, fact)
    r.arr("bw_img", mat_rad)
    source, target = proc.generate_source_target_perspective_points(
        uhor, uver, equal_dist=True, scale="mean", optimizing=False)
    r.arr("pers_source", source)
    r.arr("pers_target", target)
    if is32(uhor):
        alt = proc.generate_source_target_perspective_points(
            as64(uhor), as64(uver), equal_dist=True, scale="mean", optimizing=False)
        r.arr("f64_pers_source", alt[0])
        r.arr("f64_pers_target", alt[1])
    pers_coef = perspective_coef(r, "pers_coef", source, target)
    r.arr("pers_img", post.correct_perspective_image(mat_rad, pers_coef))


def perspective_coef(r, name, source, target):
    coef = proc.calc_perspective_coefficients(source, target, mapping="backward")
    r.arr(name, coef)
    r.arr("exact_" + name,
          exactly(proc.calc_perspective_coefficients, source, target, mapping="backward"))
    return coef


def transformed_coef(r, name, ffact, ref_points):
    bfact = proc.transform_coef_backward_and_forward(ffact, ref_points=ref_points)
    r.arr(name, bfact)
    r.arr("exact_" + name,
          exactly(proc.transform_coef_backward_and_forward, ffact, ref_points=ref_points))
    return bfact


def unwarp_channels(r, name, rel, xc, yc, fact):
    img = load(r, rel, name=name, average=False)
    out = np.copy(img)
    for i in range(img.shape[-1]):
        out[:, :, i] = post.unwarp_image_backward(img[:, :, i], xc, yc, fact)
    r.arr(name + "_corr", out)


def demo_06(r):
    mat0 = load(r, "laptop_camera/chessboard.jpg")
    mat1 = lprep.convert_chessboard_to_linepattern(mat0)
    r.arr("line_pattern", mat1)
    slope_hor, dist_hor = lprep.calc_slope_distance_hor_lines(mat1, radius=15, sensitive=0.5)
    r.vals("slope_dist_hor", slope_hor, dist_hor)
    slope_ver, dist_ver = lprep.calc_slope_distance_ver_lines(mat1, radius=15, sensitive=0.5)
    r.vals("slope_dist_ver", slope_ver, dist_ver)
    cross = dict(ratio=0.3, norm=True, bgr="bright", radius=15, sensitive=0.5, denoise=True,
                 subpixel=True)
    pts_hor = lprep.get_cross_points_hor_lines(mat1, slope_ver, dist_ver, offset=450, **cross)
    r.arr("pts_hor", pts_hor)
    pts_ver = lprep.get_cross_points_ver_lines(mat1, slope_hor, dist_hor, offset=150, **cross)
    r.arr("pts_ver", pts_ver)
    group = dict(ratio=0.1, num_dot_miss=2, accepted_ratio=0.8)
    hor = prep.group_dots_hor_lines(pts_hor, slope_hor, dist_hor, **group)
    r.lines("grp_hor", hor)
    ver = prep.group_dots_ver_lines(pts_ver, slope_ver, dist_ver, **group)
    r.lines("grp_ver", ver)
    hor = prep.remove_residual_dots_hor(hor, slope_hor, 2.0)
    r.lines("hor", hor)
    ver = prep.remove_residual_dots_ver(ver, slope_ver, 2.0)
    r.lines("ver", ver)
    residuals(r, "before", hor, ver, 0.0, 0.0)
    hor, ver = parabola(r, "", hor, ver, True)
    xc, yc = coarse(r, "", hor, ver)
    fact = backward(r, "", hor, ver, xc, yc, 5, mat0)
    unwarp_channels(r, "colour", "laptop_camera/chessboard.jpg", xc, yc, fact)
    unwarp_channels(r, "test", "laptop_camera/test_image.jpg", xc, yc, fact)


def demo_07(r):
    mat = load(r, "demo/perspective_demo.jpg", average=False)
    points = [[180, 1920], [1500, 1602], [2754, 2430], [942, 3246]]
    source, target = proc.generate_4_source_target_perspective_points(
        points, input_order="xy", scale="mean", equal_dist=False)
    r.arr("source", source)
    r.arr("target", target)
    coef = perspective_coef(r, "coef", source, target)
    out = np.zeros_like(mat)
    for i in range(out.shape[-1]):
        out[:, :, i] = post.correct_perspective_image(mat[:, :, i], coef)
    r.arr("corrected", out)
    x, y = target[:, 1], target[:, 0]
    a = np.deg2rad(35.0)
    x_rot = (x * np.cos(a) - y * np.sin(a)) * 1.5 + 2600
    y_rot = (x * np.sin(a) + y * np.cos(a)) * 1.5 - 1000
    target2 = np.asarray(list(zip(y_rot, x_rot)))
    r.arr("target2", target2)
    coef2 = perspective_coef(r, "coef2", source, target2)
    out = np.zeros_like(mat)
    for i in range(out.shape[-1]):
        out[:, :, i] = post.correct_perspective_image(mat[:, :, i], coef2, order=3)
    r.arr("adjusted", out)


def demo_08(r):
    rel = "percy_cam/F_R_hazcam.png"
    shutil.copy(os.path.join(DATA, rel), r.dir)
    mat0 = load(r, rel)
    mat0 = mat0 / np.max(mat0)
    height, width = mat0.shape
    line_pattern = np.zeros((height, width), dtype=np.float32)
    for i in range(50, height - 50, 40):
        line_pattern[i - 2:i + 3] = 1.0
    xcenter, ycenter = width // 2, height // 2
    list_power = np.asarray([1.0, 10 ** (-4), 10 ** (-7), 10 ** (-10), 10 ** (-13)])
    list_coef = np.asarray([1.0, 1.0, 1.0, 1.0, 1.0])
    pad = width // 2
    mat_pad = ndi.rotate(np.pad(line_pattern, pad, mode="edge"), 2.0, reshape=False)
    r.arr("pattern", mat_pad)

    def step(name, xc, yc, ffact, ref_xc, ref_yc):
        warped = post.unwarp_image_backward(mat_pad, xc + pad, yc + pad, ffact)
        r.arr(name + "_warped", warped[pad:pad + height, pad:pad + width])
        hlines = np.int16(np.linspace(0, height, 40))
        vlines = np.int16(np.linspace(0, width, 50))
        ref_points = [[i - ref_yc, j - ref_xc] for i in hlines for j in vlines]
        r.arr(name + "_ref", np.asarray(ref_points, dtype=np.float64))
        bfact = transformed_coef(r, name + "_bfact", ffact, ref_points)
        r.arr(name + "_unwarped", post.unwarp_image_backward(mat0, xc, yc, bfact))

    def scan_coef(idx, stop):
        for num in (0, stop // 2, stop):
            est = np.copy(list_coef)
            est[idx] = est[idx] + num
            step("coef{}_{}".format(idx, num), xcenter, ycenter, list_power * est, xcenter, ycenter)

    def scan_center(axis):
        for num in (-50, 0, 50):
            dx, dy = (num, 0) if axis == "x" else (0, num)
            step("{}center_{}".format(axis, num + 50), xcenter + dx, ycenter + dy,
                 list_power * list_coef, xcenter, ycenter)

    scan_coef(4, 30)
    list_coef[4] = 24.0
    scan_coef(3, 10)
    list_coef[3] = 2.0
    scan_coef(2, 10)
    list_coef[2] = 5.0
    scan_center("x")
    xcenter = 646
    scan_center("y")
    ycenter = 480
    ffact = list_coef * list_power
    ref_points = [[i - ycenter, j - xcenter] for i in range(0, height, 50)
                  for j in range(0, width, 50)]
    bfact = transformed_coef(r, "final_bfact", ffact, ref_points)
    for name in ("F_R_hazcam", "rock_core1", "rock_core2"):
        unwarp_channels(r, name, "percy_cam/{}.png".format(name), xcenter, ycenter, bfact)


FLOWS = {"ex01_dot_{:02d}".format(i): (example_01, "dot_pattern_{:02d}.jpg".format(i))
         for i in range(1, 7)}
FLOWS.update({
    "ex02": (simple, "dot_pattern_01.jpg", "vanishing", False),
    "ex03": (example_03,),
    "ex04": (simple, "dot_pattern_05.jpg", "parabola", True),
    "ex05": (example_05,),
    "unwarp_01_none": (unwarp_script, "dot_pattern_01.jpg", "none"),
    "unwarp_01_norm": (unwarp_script, "dot_pattern_01.jpg", "norm"),
    "unwarp_05_none": (unwarp_script, "dot_pattern_05.jpg", "none"),
    "unwarp_05_norm": (unwarp_script, "dot_pattern_05.jpg", "norm"),
    "line_ex01": (line_pattern, 1.0),
    "fisheye_dot": (fisheye_dot,),
    "fisheye_line": (fisheye_lines, "fisheye/GoPro8_line_pattern.jpg", False, 0.1, (400, 300),
                     (150, 200), [("colour", "fisheye/GoPro8_line_pattern.jpg")]),
    "fisheye_chessboard": (fisheye_lines, "fisheye/GoPro8_chessboard_pattern.jpg", True, 0.3,
                           (500, 450), (250, 250),
                           [("colour", "fisheye/GoPro8_chessboard_pattern.jpg"),
                            ("test", "fisheye/GoPro8_testing_image.jpg")]),
    "demo_01": (demo_dots, "dot_pattern_01.jpg", None, False),
    "demo_02": (demo_dots, "dot_pattern_02.jpg", 0.8, True),
    "demo_03": (demo_03,),
    "demo_04": (line_pattern, 0.5),
    "demo_05": (demo_05,),
    "demo_06": (demo_06,),
    "demo_07": (demo_07,),
    "demo_08": (demo_08,),
})


def run(flow):
    func, *args = FLOWS[flow]
    r = Rec(flow)
    try:
        func(r, *args)
        return "{}: done".format(flow)
    except Exception as error:
        with open(os.path.join(r.dir, "ERROR.txt"), "w") as f:
            f.write("{}\n{!r}\n{}".format(r.last, error, traceback.format_exc()))
        return "{}: discorpy raised after stage {}: {!r}".format(flow, r.last, error)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with Pool(8) as pool:
        for line in pool.imap_unordered(run, sys.argv[3:] or list(FLOWS)):
            print(line, flush=True)
