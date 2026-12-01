"""Regenerate tests/fixtures/ndi from scipy 1.13 / numpy 1.26.

    /home/stevek/micromamba/envs/tomo/bin/python tools/gen_fixtures_ndi.py

Every call below uses the arguments of a discorpy call site; the Rust tests
in tests/ndi_*.rs load the arrays by the names used here.
"""
import pathlib

import numpy as np
import scipy.fftpack as fftpack
import scipy.ndimage as ndi

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "ndi"
FAMILIES = []


def family(func):
    FAMILIES.append(func)
    return func


def save(name, arr, dtype):
    np.save(OUT / f"{name}.npy", np.ascontiguousarray(arr, dtype=dtype))


def grey(seed, shape):
    """Smooth structure plus noise, float32, a few hundred counts."""
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[: shape[0], : shape[1]]
    mat = 300.0 + 120.0 * np.sin(0.31 * x + 0.5) * np.cos(0.23 * y) + 0.9 * x
    return np.float32(mat + 40.0 * rng.random(shape))


def blobs(seed, shape, border):
    """Binary blobs; with border=False none of them touches the edge."""
    rng = np.random.default_rng(seed)
    field = ndi.gaussian_filter(rng.random(shape), 1.6)
    mat = np.float32(field > np.quantile(field, 0.72))
    if not border:
        mat[0, :] = mat[-1, :] = 0
        mat[:, 0] = mat[:, -1] = 0
    return mat


BINARY = {
    "even_border": lambda: blobs(1, (40, 56), True),
    "odd_border": lambda: blobs(2, (33, 33), True),
    "wide_inner": lambda: blobs(3, (24, 64), False),
    "tall_inner": lambda: blobs(4, (61, 27), False),
}


def u_shapes():
    """Components whose first pixel in raster order is not their leftmost,
    and two arms that only join on a later row."""
    mat = np.zeros((12, 20), np.float32)
    mat[1:6, 2] = mat[1:6, 6] = 1
    mat[5, 2:7] = 1
    mat[3, 9:12] = 1
    mat[2:9, 15] = 1
    mat[8, 10:16] = 1
    mat[4:9, 10] = 1
    mat[0, 19] = mat[11, 0] = 1
    mat[10, 4] = mat[11, 5] = 1  # diagonal neighbours stay separate
    return mat


# --- label, find_objects, sum, center_of_mass
@family
def measure():
    cases = {name: make() for name, make in BINARY.items()}
    cases["u_shapes"] = u_shapes()
    cases["empty"] = np.zeros((5, 6), np.float32)
    for name, mat in cases.items():
        labels, num = ndi.label(np.int16(mat))
        index = np.arange(1, num + 1)
        weights = grey(11, mat.shape)
        save(f"measure_{name}_mat", mat, np.float32)
        save(f"measure_{name}_weights", weights, np.float32)
        save(f"measure_{name}_labels", labels, np.int32)
        objects = [
            (-1, -1, -1, -1) if s is None else (s[0].start, s[0].stop, s[1].start, s[1].stop)
            for s in ndi.find_objects(labels)
        ]
        save(f"measure_{name}_objects", np.reshape(objects, (-1, 4)), np.int32)
        save(f"measure_{name}_sum", ndi.sum(mat, labels=labels, index=index), np.float64)
        save(f"measure_{name}_com",
             np.reshape(ndi.center_of_mass(mat, labels=labels, index=index), (-1, 2)),
             np.float64)
        save(f"measure_{name}_wsum", ndi.sum(weights, labels=labels, index=index), np.float64)
        save(f"measure_{name}_wcom",
             np.reshape(ndi.center_of_mass(weights, labels=labels, index=index), (-1, 2)),
             np.float64)
    # A label image with a gap, and an index list naming absent labels.
    mat = cases["even_border"]
    labels, num = ndi.label(np.int16(mat))
    labels[labels == 2] = 0
    index = np.array([num + 3, 1, 2, num])
    objects = [
        (-1, -1, -1, -1) if s is None else (s[0].start, s[0].stop, s[1].start, s[1].stop)
        for s in ndi.find_objects(labels)
    ]
    with np.errstate(all="ignore"):
        save("measure_gap_labels", labels, np.int32)
        save("measure_gap_index", index, np.int32)
        save("measure_gap_objects", np.reshape(objects, (-1, 4)), np.int32)
        save("measure_gap_sum", ndi.sum(mat, labels=labels, index=index), np.float64)
        save("measure_gap_com",
             np.reshape(ndi.center_of_mass(mat, labels=labels, index=index), (-1, 2)),
             np.float64)


GREY = {
    "even": lambda: grey(21, (48, 64)),
    "odd": lambda: grey(22, (31, 45)),
    "tiny": lambda: grey(23, (7, 9)),
}


# --- gaussian_filter, gaussian_filter1d, median_filter
@family
def filters():
    rng = np.random.default_rng(31)
    for name, make in GREY.items():
        mat = make()
        save(f"filters_{name}_mat", mat, np.float32)
        save(f"filters_{name}_gauss3_reflect", ndi.gaussian_filter(mat, 3), np.float32)
        save(f"filters_{name}_gauss3_nearest",
             ndi.gaussian_filter(mat, 3, mode="nearest"), np.float32)
        save(f"filters_{name}_gauss1p5_nearest",
             ndi.gaussian_filter(mat, 1.5, mode="nearest"), np.float32)
        save(f"filters_{name}_median51", ndi.median_filter(mat, 51, mode="reflect"), np.float32)
        save(f"filters_{name}_median5", ndi.median_filter(mat, 5, mode="reflect"), np.float32)
        save(f"filters_{name}_median2x2", ndi.median_filter(np.abs(mat), (2, 2)), np.float32)
    for name, size in (("long", 64), ("short", 9)):
        data = np.cumsum(rng.standard_normal(size)) + 5.0
        save(f"filters_{name}_line", data, np.float64)
        save(f"filters_{name}_line_gauss3", ndi.gaussian_filter(data, 3), np.float64)
        save(f"filters_{name}_line_gauss2", ndi.gaussian_filter1d(data, 2.0), np.float64)
        save(f"filters_{name}_line_gauss0p7", ndi.gaussian_filter1d(data, 0.7), np.float64)


def disk(size):
    """discorpy.util.utility.make_circle_mask(size, 1.0)."""
    radius = size // 2
    y, x = np.ogrid[-radius:size - radius, -radius:size - radius]
    return np.float32(x * x + y * y <= radius * radius)


# --- binary_dilation, binary_fill_holes
@family
def morph():
    seeds = np.zeros((30, 41), np.float32)
    seeds[4:27:9, 5:38:8] = 1
    seeds[0, 0] = seeds[29, 40] = seeds[0, 20] = seeds[15, 40] = 1
    lshape = np.float32([[1, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 0]])
    save("morph_seeds", seeds, np.float32)
    for name, structure in (("disk5", disk(5)), ("disk4", disk(4)), ("disk7", disk(7)),
                            ("lshape", lshape)):
        save(f"morph_structure_{name}", structure, np.float32)
        save(f"morph_dilated_{name}",
             ndi.binary_dilation(seeds, iterations=1, structure=structure), np.bool_)
    rings = np.zeros((36, 50), np.float32)
    y, x = np.ogrid[:36, :50]
    for cy, cx, r_out, r_in in ((10, 10, 7, 4), (24, 30, 10, 7), (24, 30, 4, 2),
                                (2, 44, 6, 3), (33, 3, 6, 4)):
        r2 = (y - cy) ** 2 + (x - cx) ** 2
        rings[(r2 <= r_out ** 2) & (r2 >= r_in ** 2)] = 1
    rings[10, 3:7] = 0  # opens the first ring
    rings[6:9, 20:23] = 1
    rings[7, 21] = 0  # a hole closed only diagonally stays a hole
    rings[13, 40], rings[14, 41], rings[13, 42], rings[12, 41] = 1, 1, 1, 1
    cases = {name: make() for name, make in BINARY.items()}
    cases["rings"] = rings
    for name, mat in cases.items():
        save(f"morph_holes_{name}_mat", mat, np.float32)
        save(f"morph_holes_{name}_filled", ndi.binary_fill_holes(mat), np.bool_)


def sample_points(rng, shape, count):
    """Coordinates inside, outside and exactly on the samples and edges."""
    h, w = shape
    ys = rng.uniform(-1.5 * h, 2.5 * h, count)
    xs = rng.uniform(-1.5 * w, 2.5 * w, count)
    inside = count // 2
    ys[:inside] = rng.uniform(0, h - 1, inside)
    xs[:inside] = rng.uniform(0, w - 1, inside)
    special_y = [0, h - 1, 0, h - 1, -0.5, h - 0.5, 2, 2.5, -1, h, -1e-16, h - 1 + 1e-9]
    special_x = [0, w - 1, w - 1, 0, 3, 3, -0.5, w - 0.5, -1, w, 1, 1]
    return np.concatenate([special_y, ys]), np.concatenate([special_x, xs])


MODES = ("reflect", "nearest", "constant", "mirror", "wrap")
GRID_MODES = ("grid-wrap", "grid-constant")


def grid_mode_points(rng, shape, count):
    """Every integer and half-integer from four periods below to five above,
    the edges of the image and of its period, and random points as far out."""
    def axis(n):
        steps = np.arange(-8 * n, 10 * n + 1) / 2.0
        edges = [0, n - 1, -1, n, -0.5, n - 0.5, -1e-9, n - 1 + 1e-9, -1 - 1e-9, n - 1e-9,
                 -0.25, n - 0.75, -n, 2 * n - 1, -n - 0.25, 2 * n - 0.75]
        return np.concatenate([steps, edges, rng.uniform(-4.5 * n, 5.5 * n, count),
                               rng.uniform(0, n - 1, count)])
    ys, xs = axis(shape[0]), axis(shape[1])
    # Pair each special value of one axis with inside and outside values of
    # the other.
    size = max(len(ys), len(xs))
    return rng.permutation(np.resize(ys, size)), np.resize(xs, size)


# --- map_coordinates
@family
def map_coordinates():
    rng = np.random.default_rng(41)
    for name, shape in (("grid", (37, 52)), ("small", (3, 4)), ("row", (1, 9))):
        mat = grey(42, shape)
        ys, xs = sample_points(rng, shape, 400)
        save(f"interp_{name}_mat", mat, np.float32)
        save(f"interp_{name}_ys", ys, np.float64)
        save(f"interp_{name}_xs", xs, np.float64)
        for order in range(6):
            for mode in MODES:
                out = ndi.map_coordinates(mat, (ys, xs), order=order, mode=mode)
                save(f"interp_{name}_o{order}_{mode}", out, np.float32)
            for mode in GRID_MODES:
                out = ndi.map_coordinates(mat, (ys, xs), order=order, mode=mode)
                save(f"interp_{name}_o{order}_{mode}", out, np.float32)
    # discorpy.post.unwarp_image_backward: float32 coordinates clipped to the
    # image, one per output pixel.
    mat = grey(43, (40, 48))
    height, width = mat.shape
    xcenter, ycenter = 22.3, 18.6
    list_fact = [1.0, -4.0e-3, 9.0e-5]
    xu, yu = np.meshgrid(np.arange(width) - xcenter, np.arange(height) - ycenter)
    ru = np.sqrt(xu ** 2 + yu ** 2)
    fact = np.sum(np.asarray([f * ru ** i for i, f in enumerate(list_fact)]), axis=0)
    xd = np.float32(np.clip(xcenter + fact * xu, 0, width - 1))
    yd = np.float32(np.clip(ycenter + fact * yu, 0, height - 1))
    indices = np.reshape(yd, (-1, 1)), np.reshape(xd, (-1, 1))
    save("interp_unwarp_mat", mat, np.float32)
    save("interp_unwarp_ys", yd.ravel(), np.float64)
    save("interp_unwarp_xs", xd.ravel(), np.float64)
    for order, mode in ((1, "reflect"), (3, "reflect"), (3, "nearest")):
        out = ndi.map_coordinates(mat, indices, order=order, mode=mode)
        save(f"interp_unwarp_o{order}_{mode}", out.ravel(), np.float32)
    # grid-wrap and grid-constant, in both dtypes; a generator of its own so
    # the arrays above do not move.
    rng = np.random.default_rng(44)
    for name, shape in (("odd", (5, 7)), ("even", (6, 8))):
        mat32 = grey(45, shape)
        mat64 = np.float64(mat32) + 1e-3 * rng.random(shape)
        ys, xs = grid_mode_points(rng, shape, 150)
        save(f"interp_gm_{name}_ys", ys, np.float64)
        save(f"interp_gm_{name}_xs", xs, np.float64)
        for tag, mat in (("f32", mat32), ("f64", mat64)):
            save(f"interp_gm_{name}_mat_{tag}", mat, mat.dtype)
            for order in range(6):
                for mode in GRID_MODES:
                    out = ndi.map_coordinates(mat, (ys, xs), order=order, mode=mode)
                    save(f"interp_gm_{name}_o{order}_{mode}_{tag}", out, mat.dtype)


# --- zoom, rotate
@family
def zoom_rotate():
    rng = np.random.default_rng(51)
    for name, length, size in (("down64", 64 * 48, 64), ("down45", 31 * 45, 45),
                               ("up", 10, 25), ("same", 7, 7), ("odd", 33, 12)):
        data = np.sort(rng.gamma(2.0, 50.0, length))
        factor = 1.0 * size / len(data)
        save(f"zoom_{name}_in", data, np.float64)
        save(f"zoom_{name}_factor", [factor], np.float64)
        save(f"zoom_{name}_out", ndi.zoom(data, factor, mode="nearest"), np.float64)
    y, x = np.ogrid[:40, :56]
    mask = np.float32((y > 0.02 * (x - 28) ** 2 + 4) & (y < 36) & (x > 5) & (x < 50))
    cases = {"mask": mask, "grey": grey(52, (33, 33)), "tall": grey(53, (45, 18))}
    for name, mat in cases.items():
        save(f"rotate_{name}_in", mat, np.float32)
        for tag, angle in (("p90", 90.0), ("m17p5", -17.5), ("p30", 30.0), ("p180", 180.0),
                           ("p45", 45.0), ("m270", -270.0), ("p3", 3.0)):
            save(f"rotate_{name}_{tag}", ndi.rotate(mat, angle, reshape=False), np.float32)


PAD_MODES = ("constant", "edge", "reflect", "symmetric", "mean", "linear_ramp",
             "wrap", "maximum", "minimum", "median")


# --- np.pad, np.gradient, fft2, ifft2
@family
def numpy_routines():
    rng = np.random.default_rng(61)
    mat = grey(62, (9, 12))
    line = np.cumsum(rng.standard_normal(11)) + 3.0
    save("pad_mat", mat, np.float32)
    save("pad_line", line, np.float64)
    zero = mat[:4, :6].copy()
    zero[0, 2] = zero[3, 4] = zero[1, 0] = zero[2, 5] = 0.0
    extra = {"single": mat[:1, :], "zero": zero, "dot": mat[4:5, 7:8],
             "big": grey(64, (20, 150))}
    for name, small in extra.items():
        save(f"pad_{name}", small, np.float32)
    for mode in PAD_MODES:
        save(f"pad_mat_{mode}_narrow", np.pad(mat, ((3, 5), (4, 2)), mode=mode), np.float32)
        save(f"pad_mat_{mode}_wide", np.pad(mat, ((20, 11), (13, 30)), mode=mode), np.float32)
        save(f"pad_mat_{mode}_onesided", np.pad(mat, ((0, 0), (2, 0)), mode=mode), np.float32)
        for name, small in extra.items():
            save(f"pad_{name}_{mode}", np.pad(small, ((2, 3), (1, 4)), mode=mode), np.float32)
        save(f"pad_line_{mode}_narrow", np.pad(line, (4, 4), mode), np.float64)
        save(f"pad_line_{mode}_wide", np.pad(line, (25, 13), mode), np.float64)
    for name, shape in (("odd", (17, 23)), ("even", (32, 20)), ("thin", (2, 5))):
        mat = grey(63, shape)
        d_row, d_col = np.gradient(mat)
        save(f"gradient_{name}_mat", mat, np.float32)
        save(f"gradient_{name}_row", d_row, np.float32)
        save(f"gradient_{name}_col", d_col, np.float32)
    for name, shape in (("even", (16, 24)), ("odd", (15, 21)), ("prime", (13, 64))):
        mat = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        for tag, arr in (("in", mat), ("fft2", fftpack.fft2(mat)), ("ifft2", fftpack.ifft2(mat))):
            save(f"fft_{name}_{tag}_re", arr.real, np.float64)
            save(f"fft_{name}_{tag}_im", arr.imag, np.float64)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for func in FAMILIES:
        func()
