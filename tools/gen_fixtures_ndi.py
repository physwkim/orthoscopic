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


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for func in FAMILIES:
        func()
