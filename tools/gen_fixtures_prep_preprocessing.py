"""Fixtures for tests/prep_preprocessing*.rs from discorpy.prep.preprocessing.

Run with the reference environment:
    PYTHONPATH=<discorpy> python tools/gen_fixtures_prep_preprocessing.py

Grey images are stored as uint8 (the tests cast them to float32), binary
ones as packed bits, lists of lines
as (n, 3) arrays of [line index, y, x], scalars as float64 arrays. The
parameters of every case are repeated in the Rust tests, in the same order.
"""
import os
import warnings

import numpy as np
import scipy.ndimage as ndi

import discorpy.losa.loadersaver as losa
import discorpy.prep.preprocessing as prep
import discorpy.util.utility as util

warnings.simplefilter("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "tests", "fixtures", "prep_preprocessing")
DATA = os.path.join(os.path.dirname(os.path.dirname(losa.__file__)), "..", "data")
os.makedirs(OUT, exist_ok=True)


def save(name, arr, dtype=None):
    arr = np.ascontiguousarray(np.asarray(arr, dtype=dtype))
    np.save(os.path.join(OUT, name + ".npy"), arr)


def save_image(name, mat):
    """An image whose values are integers in 0..255."""
    mat = np.asarray(mat)
    assert np.all(mat == np.round(mat)) and mat.min() >= 0 and mat.max() <= 255
    save(name, mat, np.uint8)


def save_binary(name, mat):
    """A 0/1 image as packed bits after a 4-byte big-endian (rows, cols)."""
    mat = np.asarray(mat)
    assert np.all((mat == 0) | (mat == 1))
    (height, width) = mat.shape
    head = [height >> 8, height & 255, width >> 8, width & 255]
    save(name, np.concatenate((head, np.packbits(np.uint8(mat)))), np.uint8)


def save_lines(name, lines):
    rows = [[i, p[0], p[1]] for i, line in enumerate(lines) for p in line]
    save(name, np.asarray(rows, dtype=np.float64).reshape(-1, 3))


def load(name):
    return losa.load_image(os.path.join(DATA, name + ".jpg"))


def gray(mat):
    """What the Rust tests feed: the uint8 fixture cast to float32."""
    return np.float32(np.uint8(mat))


rng = np.random.default_rng(20240607)

# Stored where discorpy fails for want of dots (IndexError, or ValueError from
# np.fliplr on an empty list); the port returns an error there.
FAILED = 1e30


def or_failed(func, *args):
    try:
        return func(*args)
    except (IndexError, ValueError):
        return FAILED

# --- _select_roi -----------------------------------------------------------
ROI_CASES = [(0.3, False), (0.3, True), (1.0, False), (1.0, True),
             (0.01, False), (0.77, True), (0.5, False), (2.0, True)]
for tag, shape in (("odd", (37, 53)), ("even", (40, 30))):
    mat = np.float32(np.arange(shape[0] * shape[1]).reshape(shape))
    save("roi_%s_in" % tag, mat)
    for i, (ratio, square) in enumerate(ROI_CASES):
        save("roi_%s_%d" % (tag, i), prep._select_roi(mat, ratio, square))

# --- real and synthetic images ---------------------------------------------
real05_full = load("dot_pattern_05")
real01_full = load("dot_pattern_01")
real06_full = load("dot_pattern_06")
real02_full = load("dot_pattern_02")
real06_half = np.round(
    real06_full[:2464, :3280].reshape(1232, 2, 1640, 2).mean(axis=(1, 3)))

IMAGES = {
    "real05": real05_full[280:520, 490:790],
    "real01": real01_full[930:1230, 1100:1460],
    "real06": real06_half[436:796, 610:1030],
    # Dark dots (0) on a bright background (1), like discorpy's own demo.
    "synth": util.make_dot_pattern(height=200, width=240, dot_distance=20,
                                   dot_size=5, margin=20),
}
IMAGES = {k: gray(v) for k, v in IMAGES.items()}
for name, mat in IMAGES.items():
    save_image("img_" + name, mat)

# --- normalization, normalization_fft --------------------------------------
yy, xx = np.mgrid[:96, :120]
norm_in = gray(np.round(real01_full[900:996, 1100:1220]
                        * (0.45 + 0.004 * xx + 0.002 * yy)).clip(0, 255))
save_image("norm_in", norm_in)
for size in (51, 7):
    save("norm_median_%d" % size, prep.normalization(norm_in, size), np.float32)
FFT_CASES = [(10, 100, "reflect"), (5, 0, "reflect"), (8, 30, "edge"),
             (20, 40, "mean"), (10, 25, "constant"), (3, 17, "symmetric"),
             (12, 50, "linear_ramp")]
for i, (sigma, pad, mode) in enumerate(FFT_CASES):
    out = prep.normalization_fft(norm_in, sigma, pad, mode)
    assert out.dtype == np.float64
    save("norm_fft_%d" % i, out, np.float32)

# --- calculate_threshold ---------------------------------------------------
THRES_IMAGES = ["real05", "real01", "real06", "norm", "tall", "tiny"]
thres_inputs = dict(IMAGES, norm=norm_in, tall=np.ascontiguousarray(norm_in.T),
                    tiny=norm_in[:2, :3])
THRES_CASES = [("bright", 2.0), ("dark", 2.0), ("bright", 3.5), ("dark", 1.0)]
save("threshold", [[prep.calculate_threshold(thres_inputs[n], bgr, snr)
                    for (bgr, snr) in THRES_CASES] for n in THRES_IMAGES])

# --- binarization ----------------------------------------------------------
BIN_CASES = [
    ("real05", dict()),
    ("real05", dict(denoise=False)),
    ("real05", dict(thres=100.0, ratio=0.5)),
    ("real05", dict(thres=prep.calculate_threshold(IMAGES["real05"], "bright", 2.0),
                    denoise=False)),
    ("real01", dict()),
    ("real06", dict()),
    ("real06", dict(ratio=0.8)),
    ("synth", dict()),
    ("synth", dict(thres=0.5, denoise=False)),
]
BIN = []
for i, (name, kwargs) in enumerate(BIN_CASES):
    out = prep.binarization(IMAGES[name], **kwargs)
    assert out.dtype == np.int16 and out.max() == 1
    save_binary("bin_%d" % i, out)
    BIN.append(out)
# Polarity: real06 has bright dots, the others are inverted.
assert np.mean(IMAGES["real06"] > 128) < 0.5 < np.mean(IMAGES["real05"] > 128)

# Rotated synthetic patterns, binarized: the inputs of the slope and grouping
# cases.
ROT_ANGLES = [-7.3, 3.0, 12.5]
ROT = []
for i, angle in enumerate(ROT_ANGLES):
    mat = ndi.rotate(IMAGES["synth"], angle, reshape=False, order=1,
                     mode="nearest")
    out = prep.binarization(mat)
    save_binary("rot_%d" % i, out)
    ROT.append(out)

few = np.zeros((60, 70), dtype=np.int16)
few[10:13, 10:13] = 1
few[10:13, 40:43] = 1
few[40:43, 12:15] = 1
few[41:44, 42:45] = 1
save_binary("few", few)
one = np.zeros((30, 30), dtype=np.int16)
one[10:13, 10:13] = 1
save_binary("one", one)
empty = np.zeros((30, 30), dtype=np.int16)

BINARIES = [BIN[0], BIN[4], BIN[5], BIN[7], ROT[0], ROT[1], ROT[2], few]

# --- check_num_dots --------------------------------------------------------
save("check_num_dots", [prep.check_num_dots(b) for b in BINARIES + [empty]],
     np.float64)

# --- calc_size_distance ----------------------------------------------------
RATIOS = [0.3, 0.5, 1.0]
save("size_dist",
     [[np.broadcast_to(or_failed(prep.calc_size_distance, b, r), 2)
       for r in RATIOS] for b in BINARIES + [empty, one]])

# --- select_dots_based_size / ratio / distance -----------------------------
noisy = np.copy(ROT[1])
noisy[2:14, 2:14] = 1          # large square
noisy[3:6, 100:114] = 1        # bar
noisy[190:192, 5:7] = 1        # 2 x 2 speck
noisy[150:160, 228:229] = 1    # one-pixel-wide line
noisy[180:186, 120:122] = 1    # L shape
noisy[184:186, 120:127] = 1
noisy[30, 30] = 1              # single pixel
labels, _ = ndi.label(ROT[1])
for lab in (7, 23, 40):        # dots dropped from the grid
    noisy[labels == lab] = 0
for lab, shift in ((12, 7), (51, -6)):   # dots moved off the grid
    ys, xs = np.nonzero(labels == lab)
    noisy[ys, xs] = 0
    noisy[ys + shift, xs + shift // 2] = 1
save_binary("noisy", noisy)
SELECT_INPUTS = [noisy, BIN[0], BIN[5]]
SIZE_CASES = [0.3, 0.1, 1.5]
RATIO_CASES = [0.3, 0.05, 1.0]
DIST_CASES = [0.3, 0.1, 0.02]
for k, mat in enumerate(SELECT_INPUTS):
    dot_size, dot_dist = prep.calc_size_distance(mat, 0.5)
    save("select_%d_param" % k, [dot_size, dot_dist])
    for i, ratio in enumerate(SIZE_CASES):
        save_binary("select_%d_size_%d" % (k, i),
                   prep.select_dots_based_size(mat, dot_size, ratio))
    for i, ratio in enumerate(RATIO_CASES):
        save_binary("select_%d_ratio_%d" % (k, i),
                   prep.select_dots_based_ratio(mat, ratio))
    for i, ratio in enumerate(DIST_CASES):
        save_binary("select_%d_dist_%d" % (k, i),
                   prep.select_dots_based_distance(mat, dot_dist, ratio))

# --- calc_hor_slope / calc_ver_slope ---------------------------------------
SLOPE_RATIOS = [0.3, 0.6, 1.0]
save("slopes", [[[or_failed(prep.calc_hor_slope, b, r),
                   or_failed(prep.calc_ver_slope, b, r)]
                  for r in SLOPE_RATIOS] for b in BINARIES + [empty, one]])

# --- get_points_dot_pattern ------------------------------------------------
POINT_CASES = [("real05", dict()), ("real06", dict(ratio=0.5)),
               ("real01", dict(thres=90.0)), ("synth", dict())]
for i, (name, kwargs) in enumerate(POINT_CASES):
    save("points_%d" % i, prep.get_points_dot_pattern(IMAGES[name], **kwargs))
save("points_binary", prep.get_points_dot_pattern(np.float32(noisy), binarize=False))

# --- group_dots_hor_lines / group_dots_ver_lines ---------------------------
GROUP_CASES = [(0.3, 6, None), (0.2, 3, 0.9), (0.45, 1, 0.3)]


def lines_or_none(func, *args, **kwargs):
    """The lines, or an empty list where discorpy raises ValueError."""
    try:
        return func(*args, **kwargs), 1.0
    except ValueError:
        return [], 0.0


def group_cases(tag, mat, hor_slope, ver_slope, dot_dist):
    status = []
    for i, (ratio, miss, accepted) in enumerate(GROUP_CASES):
        for way, func, slope, default in (
                ("hor", prep.group_dots_hor_lines, hor_slope, 0.65),
                ("ver", prep.group_dots_ver_lines, ver_slope, 0.75)):
            lines, ok = lines_or_none(
                func, mat, slope, dot_dist, ratio, miss,
                default if accepted is None else accepted)
            save_lines("%s_%s_%d" % (tag, way, i), lines)
            status.append(ok)
    # Slopes, distance, then 1 where discorpy returned lines and 0 where it
    # raised ValueError, in the order hor, ver of each case.
    save(tag + "_param", [hor_slope, ver_slope, dot_dist] + status)


# Binary images.
for k, mat in enumerate([ROT[0], ROT[2], noisy]):
    _, dot_dist = prep.calc_size_distance(mat, 0.5)
    group_cases("group_img_%d" % k, mat, prep.calc_hor_slope(mat, 0.5),
                prep.calc_ver_slope(mat, 0.5), dot_dist)
# Points of real patterns at full resolution.
REAL_POINTS = {}
for tag, full in (("real05", real05_full[100:700, 200:1000]),
                  ("real02", real02_full)):
    mat = prep.binarization(full)
    _, dot_dist = prep.calc_size_distance(mat)
    hor_slope, ver_slope = prep.calc_hor_slope(mat), prep.calc_ver_slope(mat)
    points = prep.get_points_dot_pattern(mat, binarize=False)
    save("group_%s_points" % tag, points)
    group_cases("group_" + tag, points, hor_slope, ver_slope, dot_dist)
    REAL_POINTS[tag] = (points, hor_slope, ver_slope, dot_dist)
# Points on an exact integer grid: every sort key is tied many times.
gy, gx = np.mgrid[0:10, 0:12]
grid = np.column_stack((gy.ravel() * 10.0, gx.ravel() * 10.0))
grid = grid[rng.permutation(len(grid))[:-9]]
save("group_grid_points", grid)
group_cases("group_grid", grid, 0.0, 0.0, 10.0)

# --- remove_residual_dots_hor / remove_residual_dots_ver -------------------
points, hor_slope, ver_slope, dot_dist = REAL_POINTS["real02"]
hor_lines = prep.group_dots_hor_lines(points, hor_slope, dot_dist)
ver_lines = prep.group_dots_ver_lines(points, ver_slope, dot_dist)
for lines in (hor_lines, ver_lines):
    for line in lines[::3]:
        idx = rng.integers(0, len(line), 2)
        line[idx] += rng.uniform(-6.0, 6.0, (2, 2))
hor_lines.append(hor_lines[0][:2] + 300.0)   # fewer points than coefficients
ver_lines.append(ver_lines[0][:1] + 300.0)
save_lines("residual_hor_in", hor_lines)
save_lines("residual_ver_in", ver_lines)
RESIDUALS = [2.5, 0.5, 0.05]
for i, residual in enumerate(RESIDUALS):
    save_lines("residual_hor_%d" % i,
               prep.remove_residual_dots_hor(hor_lines, hor_slope, residual))
    save_lines("residual_ver_%d" % i,
               prep.remove_residual_dots_ver(ver_lines, ver_slope, residual))

# --- make_parabola_mask, remove_points_using_parabola_mask -----------------
MASK_SHAPE = (150, 200)
MASK_CASES = [
    dict(hor_margin=20, ver_margin=20),
    dict(hor_curviness=0.6, ver_curviness=0.1, hor_margin=(10, 40),
         ver_margin=(5, 30)),
    dict(hor_margin=20, ver_margin=20, rotate=7.5),
    dict(hor_curviness=0.5, ver_curviness=0.5, hor_margin=(-5, 25),
         ver_margin=(30, -8), rotate=-30.0),
    dict(hor_curviness=0.0, ver_curviness=0.0, hor_margin=100, ver_margin=75),
    dict(hor_margin=(0, 0), ver_margin=(0, 0), rotate=90.0),
]
mask_points = np.column_stack((rng.uniform(-0.99, MASK_SHAPE[0] - 0.01, 400),
                               rng.uniform(-0.99, MASK_SHAPE[1] - 0.01, 400)))
save("mask_points_in", mask_points)
for i, kwargs in enumerate(MASK_CASES):
    save_binary("mask_%d" % i, prep.make_parabola_mask(*MASK_SHAPE, **kwargs))
    save("mask_points_%d" % i, prep.remove_points_using_parabola_mask(
        mask_points, *MASK_SHAPE, **kwargs).reshape(-1, 2))
save_binary("mask_default", prep.make_parabola_mask(260, 300))

# --- rotate_points, remove_subset_points -----------------------------------
rot_in = rng.uniform(-50.0, 50.0, (40, 2))
save("rotate_in", rot_in)
save("rotate_deg", prep.rotate_points(rot_in, 33.3))
save("rotate_rad", prep.rotate_points(rot_in, -1.2, degree_unit=False))
subset_points = np.vstack((rot_in, rot_in[5:9], [[0.0, 1.0], [2.0, -0.0]]))
subset_selected = np.vstack((rot_in[3:20:2], rot_in[7:8], [[-0.0, 1.0], [9.0, 9.0]]))
save("subset_points", subset_points)
save("subset_selected", subset_selected)
save("subset_out", prep.remove_subset_points(subset_selected, subset_points))

# --- group_dots_*_lines_based_polyfit --------------------------------------
gy, gx = np.mgrid[-12:13, -15:16]
fish = np.column_stack((gy.ravel() * 20.0, gx.ravel() * 20.0))
radius2 = np.sum(fish ** 2, axis=1)
fish = fish / (1.0 + 2.2e-6 * radius2)[:, None]          # barrel distortion
fish = prep.rotate_points(fish, 4.0) + [300.0, 350.0]
fish = fish + rng.normal(0.0, 0.05, fish.shape)
fish = fish[rng.permutation(len(fish))[:-25]]
save("polyfit_fish_points", fish)
FISH_SLOPE = np.tan(np.deg2rad(4.0))
points05, hor05, ver05, dist05 = REAL_POINTS["real05"]
quirk = np.array([[0.0, 0.0], [1.0, 10.0], [20.0, 0.5], [21.0, 10.5],
                  [40.0, 80.0], [-30.0, -75.0]])
save("polyfit_quirk_points", quirk)
POLY_INPUTS = [
    ("fish", fish, FISH_SLOPE, -FISH_SLOPE, 20.0),
    ("real05", points05, hor05, ver05, dist05),
    ("grid", grid, 0.0, 0.0, 10.0),
    ("quirk", quirk, 0.1, -0.1, 10.0),
]
POLY_CASES = [
    dict(),
    dict(ratio=0.2, num_dot_miss=2, accepted_ratio=0.5, overlap_ratio=0.3,
         order=3),
    dict(ratio=0.15, num_dot_miss=1, accepted_ratio=0.2, overlap_ratio=1.5,
         order=1),
    dict(ratio=0.3, num_dot_miss=100000, accepted_ratio=0.8, overlap_ratio=0.0,
         order=2),
]
status = []
for tag, points, hor_slope, ver_slope, line_dist in POLY_INPUTS:
    save("polyfit_%s_param" % tag, [hor_slope, ver_slope, line_dist])
    for i, kwargs in enumerate(POLY_CASES):
        for way, func, slope in (
                ("hor", prep.group_dots_hor_lines_based_polyfit, hor_slope),
                ("ver", prep.group_dots_ver_lines_based_polyfit, ver_slope)):
            lines, ok = lines_or_none(func, points, slope, line_dist,
                                      **kwargs)
            status.append(ok)
            save_lines("polyfit_%s_%s_%d" % (tag, way, i), lines)
# 1 where discorpy returned lines, 0 where it raised ValueError.
save("polyfit_status", status)

total = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
print("%d files, %.2f MB" % (len(os.listdir(OUT)), total / 1e6))
print("polyfit status", status)
