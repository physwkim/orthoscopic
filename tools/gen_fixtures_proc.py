"""Regenerate tests/fixtures/proc/*.npy from discorpy.proc.processing.

    PYTHONPATH=/path/to/discorpy python tools/gen_fixtures_proc.py

Reference versions: numpy 1.26, scipy 1.13. Case names are mirrored in
tests/proc_*.rs. A group of lines is stored as its stacked points plus the
number of points per line (`<name>` and `<name>_len`); of a regenerated grid
only the horizontal lines are stored, the vertical ones being their
transpose. Lines are cast to float64 before every call, the dtype the Rust
API takes.

The radial systems have condition numbers of 1e12 to 1e14, so LAPACK's
answer carries a relative error of up to 1e-5 of its own. `<name>_exact`
is the least-squares solution of the system discorpy built, in rational
arithmetic.

discorpy hands `optimize.minimize` a float32 line pitch, and scipy then
keeps the variable, the objective and the finite-difference step in
float32; BFGS stops on "precision loss" about 1e-4 away from the minimum.
`<name>_x64` is the same call with that start value widened to float64.
"""
import contextlib
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np

import discorpy
import discorpy.losa.loadersaver as losa
import discorpy.prep.preprocessing as prep
import discorpy.proc.processing as proc

DATA = Path(discorpy.__file__).resolve().parent.parent / "data"
OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "proc"

SCALES = {"mean": "mean", "median": "median", "min": "min", "max": "max",
          "factor": 1.3}
METHODS = ("mean", "median", "min", "max")


def save(name, value):
    np.save(OUT / f"{name}.npy", np.asarray(value, dtype=np.float64))


def f64(lines):
    return [np.asarray(line, dtype=np.float64) for line in lines]


def save_lines(name, lines):
    save(name, np.vstack(lines))
    save(f"{name}_len", [len(line) for line in lines])


def save_grid(name, hor, ver):
    save_lines(f"{name}_hor", hor)
    save_lines(f"{name}_ver", ver)


def save_cross_grid(name, hor, ver):
    """A regenerated grid: `ver` is `hor` transposed, so only `hor` is kept."""
    assert np.array_equal(np.asarray(ver), np.swapaxes(np.asarray(hor), 0, 1))
    save_lines(name, hor)


def exact_lstsq(amatrix, bmatrix):
    """Least-squares solution by the normal equations over the rationals."""
    amatrix = [[Fraction(v) for v in row] for row in amatrix.tolist()]
    bmatrix = [Fraction(v) for v in bmatrix.tolist()]
    num = len(amatrix[0])
    aug = [[sum(row[i] * row[j] for row in amatrix) for j in range(num)]
           + [sum(row[i] * b for row, b in zip(amatrix, bmatrix))]
           for i in range(num)]
    for i in range(num):
        aug[i] = [v / aug[i][i] for v in aug[i]]
        for k in range(num):
            if k != i:
                fact = aug[k][i]
                aug[k] = [a - fact * b for a, b in zip(aug[k], aug[i])]
    return [float(aug[i][num]) for i in range(num)]


def save_with_exact(name, func, *args, **kwargs):
    """Save what `func` returns and the exact solution of its last system."""
    seen = []
    lstsq = np.linalg.lstsq

    def spy(amatrix, bmatrix, rcond=None):
        seen.append((np.asarray(amatrix, dtype=np.float64),
                     np.asarray(bmatrix, dtype=np.float64)))
        return lstsq(amatrix, bmatrix, rcond=rcond)

    np.linalg.lstsq = spy
    try:
        result = func(*args, **kwargs)
    finally:
        np.linalg.lstsq = lstsq
    save(name, result)
    save(f"{name}_exact", exact_lstsq(*seen[-1]))
    return result


@contextlib.contextmanager
def float64_start():
    """Widen the start value discorpy passes to `optimize.minimize`."""
    minimize = proc.optimize.minimize

    def widened(fun, x0, args=()):
        return minimize(fun, np.float64(x0), args=args)

    proc.optimize.minimize = widened
    try:
        yield
    finally:
        proc.optimize.minimize = minimize


def flag(value):
    return "t" if value else "f"


# ---------------------------------------------------------------- datasets

def lines_example_01():
    mat0 = losa.load_image(str(DATA / "dot_pattern_01.jpg"))
    mat1 = prep.binarization(mat0, ratio=0.3)
    (dot_size, dot_dist) = prep.calc_size_distance(mat1, ratio=0.3)
    mat1 = prep.select_dots_based_size(mat1, dot_size, ratio=0.3)
    mat1 = prep.select_dots_based_ratio(mat1, ratio=0.5)
    hor_slope = prep.calc_hor_slope(mat1, ratio=0.3)
    ver_slope = prep.calc_ver_slope(mat1, ratio=0.3)
    hor = prep.group_dots_hor_lines(mat1, hor_slope, dot_dist, ratio=0.3,
                                    num_dot_miss=6, accepted_ratio=0.7)
    ver = prep.group_dots_ver_lines(mat1, ver_slope, dot_dist, ratio=0.3,
                                    num_dot_miss=6, accepted_ratio=0.7)
    hor = prep.remove_residual_dots_hor(hor, hor_slope, residual=2.0)
    ver = prep.remove_residual_dots_ver(ver, ver_slope, residual=2.0)
    return f64(hor), f64(ver), dot_dist


def lines_example_04():
    mat0 = losa.load_image(str(DATA / "dot_pattern_05.jpg"))
    mat1 = prep.binarization(mat0)
    (dot_size, dot_dist) = prep.calc_size_distance(mat1)
    mat1 = prep.select_dots_based_size(mat1, dot_size)
    mat1 = prep.select_dots_based_ratio(mat1)
    hor_slope = prep.calc_hor_slope(mat1)
    ver_slope = prep.calc_ver_slope(mat1)
    hor = prep.group_dots_hor_lines(mat1, hor_slope, dot_dist)
    ver = prep.group_dots_ver_lines(mat1, ver_slope, dot_dist)
    hor = prep.remove_residual_dots_hor(hor, hor_slope)
    ver = prep.remove_residual_dots_ver(ver, ver_slope)
    return f64(hor), f64(ver), dot_dist


def lines_fisheye():
    img0 = losa.load_image(str(DATA / "fisheye" / "GoPro8_dot_pattern.jpg"))
    (height, width) = img0.shape
    img_norm = prep.normalization_fft(img0, 10)
    mat1 = prep.binarization(img_norm, ratio=0.3)
    (dot_size, dist_dot) = prep.calc_size_distance(mat1, ratio=0.3)
    slope_hor = prep.calc_hor_slope(mat1, ratio=0.3)
    slope_ver = prep.calc_ver_slope(mat1, ratio=0.3)
    points = prep.get_points_dot_pattern(mat1, binarize=False)
    points = prep.remove_points_using_parabola_mask(
        points, height, width, hor_curviness=0.4, ver_curviness=0.3,
        hor_margin=(450, 100), ver_margin=(100, 100))
    hor = prep.group_dots_hor_lines_based_polyfit(
        points, slope_hor, dist_dot, ratio=0.1, num_dot_miss=3,
        accepted_ratio=0.65, order=2)
    ver = prep.group_dots_ver_lines_based_polyfit(
        np.copy(points), slope_ver, dist_dot, ratio=0.1, num_dot_miss=3,
        accepted_ratio=0.65, order=2)
    hor = prep.remove_residual_dots_hor(hor, slope_hor, 2.0)
    ver = prep.remove_residual_dots_ver(ver, slope_ver, 2.0)
    return f64(hor), f64(ver), dist_dot


# Truth of the synthetic barrel grid; mirrored in tests/proc_processing.rs.
BARREL_CENTER = (653.4, 498.7)  # (xcenter, ycenter)
BARREL_FACT = (1.0, -3.0e-5, -1.2e-8)
BARREL_PITCH = 40.0


def lines_barrel(rng):
    """A grid distorted by a known backward model, plus centroid noise."""
    (xc, yc) = BARREL_CENTER
    idx_y = np.arange(-13, 13)
    idx_x = np.arange(-17, 16)
    yu, xu = np.meshgrid((idx_y + 0.3) * BARREL_PITCH,
                         (idx_x + 0.45) * BARREL_PITCH, indexing="ij")
    ru = np.sqrt(xu**2 + yu**2)
    fact = sum(k * ru**i for i, k in enumerate(BARREL_FACT))
    yd = yu * fact + yc + rng.normal(0, 0.02, yu.shape)
    xd = xu * fact + xc + rng.normal(0, 0.02, xu.shape)
    points = np.stack((yd, xd), axis=-1)
    hor = [points[i] for i in range(points.shape[0])]
    ver = [points[:, j] for j in range(points.shape[1])]
    return f64(hor), f64(ver), BARREL_PITCH


def lines_perspective(rng):
    """A rotated grid seen through a homography, plus centroid noise."""
    hmat = np.array([[1.02, 0.03, 12.0], [-0.02, 0.97, -7.0],
                     [9.0e-5, -6.0e-5, 1.0]])
    idx_y = np.arange(-5, 6)
    idx_x = np.arange(-7, 6)
    y, x = np.meshgrid(idx_y * 52.0 + 400.0, idx_x * 52.0 + 520.0,
                       indexing="ij")
    den = hmat[2, 0] * x + hmat[2, 1] * y + 1.0
    xp = (hmat[0, 0] * x + hmat[0, 1] * y + hmat[0, 2]) / den
    yp = (hmat[1, 0] * x + hmat[1, 1] * y + hmat[1, 2]) / den
    points = np.stack((yp + rng.normal(0, 0.03, y.shape),
                       xp + rng.normal(0, 0.03, x.shape)), axis=-1)
    hor = [points[i] for i in range(points.shape[0])]
    ver = [points[:, j] for j in range(points.shape[1])]
    return f64(hor), f64(ver), 52.0


# ------------------------------------------------------------------- cases

def gen_radial(ds, hor, ver, fine_dist):
    (xc, yc) = proc.find_cod_coarse(hor, ver)
    save(f"{ds}_cod_coarse", [xc, yc])
    if fine_dist is not None:
        save(f"{ds}_cod_fine",
             proc.find_cod_fine(hor, ver, xc, yc, fine_dist))
    for iteration in (0, 2, 5):
        save(f"{ds}_cod_bailey_{iteration}",
             proc.find_cod_bailey(hor, ver, iteration=iteration))
    for name, func in (("backward", proc.calc_coef_backward),
                       ("forward", proc.calc_coef_forward)):
        save_with_exact(f"{ds}_coef_{name}_5", func, hor, ver, xc, yc, 5)
        save_with_exact(f"{ds}_coef_{name}_3", func, hor, ver, xc, yc, 3)
        save(f"{ds}_coef_{name}_5_opt",
             func(hor, ver, xc, yc, 5, optimizing=True))
        # A threshold no spacing error reaches, and one every error does.
        save(f"{ds}_coef_{name}_4_opt_strict",
             func(hor, ver, xc, yc, 4, optimizing=True, threshold=1.0e-4))
        with float64_start():
            save_with_exact(f"{ds}_coef_{name}_5_opt_x64",
                            func, hor, ver, xc, yc, 5, optimizing=True)
            save_with_exact(f"{ds}_coef_{name}_4_opt_strict_x64",
                            func, hor, ver, xc, yc, 4, optimizing=True,
                            threshold=1.0e-4)
    (ffact, bfact) = proc.calc_coef_backward_from_forward(hor, ver, xc, yc, 5)
    save(f"{ds}_coef_bff_5_f", ffact)
    save(f"{ds}_coef_bff_5_b", bfact)
    (ffact, bfact) = proc.calc_coef_backward_from_forward(
        hor, ver, xc, yc, 4, optimizing=True)
    save(f"{ds}_coef_bff_4_opt_f", ffact)
    save(f"{ds}_coef_bff_4_opt_b", bfact)
    with float64_start():
        (ffact, bfact) = proc.calc_coef_backward_from_forward(
            hor, ver, xc, yc, 4, optimizing=True)
    save(f"{ds}_coef_bff_4_opt_x64_f", ffact)
    save(f"{ds}_coef_bff_4_opt_x64_b", bfact)
    bfact = proc.calc_coef_backward(hor, ver, xc, yc, 5)
    save_with_exact(f"{ds}_transform_backward",
                    proc.transform_coef_backward_and_forward, bfact)
    ref_points = np.vstack(hor) - np.array([yc, xc])
    save(f"{ds}_transform_ref_points", ref_points)
    save_with_exact(f"{ds}_transform_forward_ref",
                    proc.transform_coef_backward_and_forward,
                    ffact, mapping="forward", ref_points=ref_points)
    save(f"{ds}_transform_forward_ref_in", ffact)


PARABOLA_GRIDS = {"plain": {}, "center": {"find_center": True},
                  "pers": {"perspective": True}}


def gen_parabola_grid(ds, hor, ver, names):
    for name in names:
        save_cross_grid(f"{ds}_grid_parabola_{name}",
                        *proc.regenerate_grid_points_parabola(
                            hor, ver, **PARABOLA_GRIDS[name]))


def gen_vanishing(ds, hor, ver, all_options):
    save(f"{ds}_vanishing", proc.find_center_based_vanishing_points(hor, ver))
    for iteration in (0, 1, 2):
        save(f"{ds}_vanishing_iter_{iteration}_mean",
             proc.find_center_based_vanishing_points_iteration(
                 hor, ver, iteration=iteration))
    for method in METHODS[1:]:
        save(f"{ds}_vanishing_iter_2_{method}",
             proc.find_center_based_vanishing_points_iteration(
                 hor, ver, iteration=2, method=method))
    (xc, yc) = proc.find_center_based_vanishing_points_iteration(hor, ver)
    cases = [("mean", "mean")]
    if all_options:
        cases = ([(m, "mean") for m in METHODS]
                 + [("mean", s) for s in SCALES if s != "mean"])
    for method, scale in cases:
        save_grid(f"{ds}_pers_effect_{method}_{scale}",
                  *proc.correct_perspective_effect(
                      hor, ver, xc, yc, method=method, scale=SCALES[scale]))


def gen_linear(ds, hor, ver, all_options):
    save_cross_grid(f"{ds}_grid_linear",
                    *proc.regenerate_grid_points_linear(hor, ver))
    coef_hor = np.asarray([np.polyfit(l[:, 1], l[:, 0], 1) for l in hor])
    coef_ver = np.asarray([np.polyfit(l[:, 0], l[:, 1], 1) for l in ver])
    save(f"{ds}_line_coef_hor", coef_hor)
    save(f"{ds}_line_coef_ver", coef_ver)
    save_cross_grid(f"{ds}_grid_linear_coef",
                    *proc.regenerate_grid_points_linear(coef_hor, coef_ver,
                                                        is_coef=True))
    cases = [(True, "mean", True)]
    if all_options:
        cases = [(e, s, o) for e in (True, False) for s in SCALES
                 for o in (True, False)]
    for equal_dist, scale, optimizing in cases:
        tag = f"{flag(equal_dist)}_{scale}_{flag(optimizing)}"
        kwargs = {"equal_dist": equal_dist, "scale": SCALES[scale],
                  "optimizing": optimizing}
        save_cross_grid(f"{ds}_undist_{tag}",
                        *proc.generate_undistorted_perspective_lines(
                            hor, ver, **kwargs))
        (source, target) = proc.generate_source_target_perspective_points(
            hor, ver, **kwargs)
        save(f"{ds}_st_{tag}_source", source)
        save(f"{ds}_st_{tag}_target", target)
        if optimizing:
            with float64_start():
                save_cross_grid(f"{ds}_undist_{tag}_x64",
                                *proc.generate_undistorted_perspective_lines(
                                    hor, ver, **kwargs))
                (source, target) = \
                    proc.generate_source_target_perspective_points(
                        hor, ver, **kwargs)
            save(f"{ds}_st_{tag}_x64_target", target)
    for tag in ("", "_x64"):
        with float64_start() if tag else contextlib.nullcontext():
            (source, target) = \
                proc.generate_source_target_perspective_points(hor, ver)
        source = np.asarray(source, dtype=np.float64)
        target = np.asarray(target, dtype=np.float64)
        for mapping in ("backward", "forward"):
            save(f"{ds}_pers_coef_{mapping}{tag}",
                 proc.calc_perspective_coefficients(source, target,
                                                    mapping=mapping))
    save_lines(f"{ds}_update_center", proc.update_center(hor, 31.25, -7.5))


def gen_4_points(rng):
    quads = {
        "a": [[102.3, 80.1], [95.7, 910.4], [640.2, 60.9], [668.8, 935.5]],
        "b": [[812.5, 1040.25], [130.5, 220.75], [150.0, 1010.5],
              [790.25, 180.0]],
        # Exactly representable in float32, with a flat top edge.
        "c": [[64.0, 32.0], [64.0, 512.0], [448.0, 40.0], [460.0, 500.0]],
    }
    for name, quad in quads.items():
        points = np.asarray(quad)[rng.permutation(4)]
        save(f"quad_{name}", points)
        for scale in SCALES:
            for equal_dist in (False, True):
                (source, target) = \
                    proc.generate_4_source_target_perspective_points(
                        points, equal_dist=equal_dist, scale=SCALES[scale])
                tag = f"quad_{name}_{scale}_{flag(equal_dist)}"
                save(f"{tag}_source", source)
                save(f"{tag}_target", target)
        (source, target) = proc.generate_4_source_target_perspective_points(
            np.fliplr(points), input_order="xy")
        save(f"quad_{name}_xy_source", source)
        save(f"quad_{name}_xy_target", target)
        (source, target) = proc.generate_4_source_target_perspective_points(
            points)
        source = np.asarray(source, dtype=np.float64)
        for mapping in ("backward", "forward"):
            save(f"quad_{name}_pers_coef_{mapping}",
                 proc.calc_perspective_coefficients(source, target,
                                                    mapping=mapping))


def main():
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    for path in OUT.glob("*.npy"):
        path.unlink()
    rng = np.random.default_rng(20261201)

    datasets = {
        "dot01": lines_example_01(),
        "dot05": lines_example_04(),
        "fisheye": lines_fisheye(),
        "barrel": lines_barrel(rng),
        "pers": lines_perspective(rng),
    }
    for ds, (hor, ver, dist) in datasets.items():
        save_grid(ds, hor, ver)
        save(f"{ds}_dist", [dist])
        print(ds, len(hor), len(ver), sum(map(len, hor)), dist)

    (hor, ver, dist) = datasets["dot01"]
    gen_radial("dot01", hor, ver, dist)
    gen_parabola_grid("dot01", hor, ver, ("plain", "center"))
    gen_vanishing("dot01", hor, ver, False)
    gen_linear("dot01", hor, ver, False)

    (hor, ver, dist) = datasets["dot05"]
    gen_radial("dot05", hor, ver, None)
    gen_parabola_grid("dot05", hor, ver, ("pers",))
    gen_vanishing("dot05", hor, ver, False)

    (hor, ver, dist) = datasets["fisheye"]
    gen_radial("fisheye", hor, ver, None)
    gen_vanishing("fisheye", hor, ver, True)

    (hor, ver, dist) = datasets["barrel"]
    gen_radial("barrel", hor, ver, 6.0)
    gen_parabola_grid("barrel", hor, ver, PARABOLA_GRIDS)
    gen_vanishing("barrel", hor, ver, False)

    (hor, ver, dist) = datasets["pers"]
    gen_linear("pers", hor, ver, True)
    gen_4_points(rng)

    total = sum(p.stat().st_size for p in OUT.glob("*.npy"))
    print(f"{len(list(OUT.glob('*.npy')))} files, {total / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
