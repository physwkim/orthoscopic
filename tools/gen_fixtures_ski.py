"""Regenerate tests/fixtures/ski from scikit-image 0.25.

    /home/stevek/micromamba/envs/tomo/bin/python tools/gen_fixtures_ski.py

Every call below uses the arguments of a discorpy call site; the Rust tests
in tests/ski_*.rs load the arrays by the names used here.
"""
import pathlib
import warnings

import numpy as np
import scipy.ndimage as ndi
import skimage.measure as meas
import skimage.morphology as morph
from skimage.filters import threshold_otsu
from skimage.segmentation import clear_border
from skimage.transform import radon

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "ski"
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


def circle_mask(width, ratio):
    """discorpy.prep.linepattern._make_circle_mask."""
    mask = np.zeros((width, width), dtype=np.float32)
    center = width // 2
    radius = ratio * center
    y, x = np.ogrid[-center:width - center, -center:width - center]
    mask[x * x + y * y <= radius * radius] = 1.0
    return mask


def lines(shape, slope):
    """A line pattern, as the images discorpy takes the sinogram of."""
    y, x = np.ogrid[: shape[0], : shape[1]]
    mat = 200.0 + 150.0 * np.cos(2 * np.pi * (y - slope * x) / 7.3) ** 8
    return np.float32(mat + grey(71, shape) * 0.1)


# --- radon
@family
def radon_transform():
    coarse = np.arange(-10.0, 11.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # discorpy.prep.linepattern: masked square ROI, coarse then fine scan.
        for name, size in (("even", 48), ("odd", 41)):
            mat = lines((size, size), 0.04) * circle_mask(size, 0.92)
            fine = np.arange(91.0 - 1.0, 91.0 + 1.05, 0.05)
            save(f"radon_circle_{name}_mat", mat, np.float32)
            for tag, theta in (("hor", 90.0 + coarse), ("ver", coarse), ("fine", fine),
                               ("axes", np.array([0.0, 45.0, 90.0, 135.0, 180.0, 270.0]))):
                save(f"radon_circle_{name}_{tag}_theta", theta, np.float64)
                save(f"radon_circle_{name}_{tag}", radon(mat, theta=theta, circle=True),
                     np.float32)
        # Non-square input is cropped to the centred square.
        for name, shape in (("wide", (30, 47)), ("tall", (45, 32))):
            mat = lines(shape, -0.07)
            save(f"radon_circle_{name}_mat", mat, np.float32)
            save(f"radon_circle_{name}_hor_theta", 90.0 + coarse, np.float64)
            save(f"radon_circle_{name}_hor", radon(mat, theta=90.0 + coarse, circle=True),
                 np.float32)
    # discorpy.prep.preprocessing.calc_hor_slope / calc_ver_slope.
    wide = np.arange(-30.0, 31.0)
    for name, make in BINARY.items():
        mat = np.float32(np.int16(clear_border(make())))
        save(f"radon_full_{name}_mat", mat, np.float32)
        for tag, theta in (("hor", 90.0 + wide), ("ver", wide)):
            save(f"radon_full_{name}_{tag}_theta", theta, np.float64)
            save(f"radon_full_{name}_{tag}", radon(mat, theta=theta, circle=False), np.float32)


def otsu_images():
    rng = np.random.default_rng(81)
    dots = grey(82, (48, 64)) + 400.0 * blobs(5, (48, 64), True)
    ints = np.float32(rng.integers(0, 1024, (37, 51)))
    ints[ints > 600] += 2000
    offset = np.float32(1.0e4 + rng.normal(0.0, 0.01, (30, 30)) + 0.05 * blobs(6, (30, 30), True))
    return {
        "dots": dots,
        "denoised": ndi.median_filter(np.abs(dots), (2, 2)),
        "odd": grey(83, (31, 45)) - 350.0,
        "ints": ints,
        "offset": offset,
        "two_values": np.float32(blobs(7, (20, 33), True) * 3.0 - 1.0),
        "flat": np.full((9, 7), 12.5, np.float32),
    }


# --- threshold_otsu, clear_border, opening, regionprops axis lengths
@family
def segmentation():
    for name, mat in otsu_images().items():
        save(f"otsu_{name}_mat", mat, np.float32)
        save(f"otsu_{name}_512", [threshold_otsu(mat, nbins=512)], np.float32)
        save(f"otsu_{name}_256", [threshold_otsu(mat, nbins=256)], np.float32)

    cases = {name: make() for name, make in BINARY.items()}
    # Labels joined only diagonally, neighbours of different value, and
    # values that are not integers.
    mixed = np.zeros((9, 12), np.float32)
    mixed[0, 0], mixed[1, 1], mixed[2, 2] = 1, 1, 1
    mixed[3, 3], mixed[4, 4] = 2, 2
    mixed[6, 6:9], mixed[5, 9], mixed[4, 10], mixed[3, 11] = 1, 1, 1, 1
    mixed[7, 2], mixed[8, 2] = 0.5, 0.5
    mixed[1, 6], mixed[1, 7], mixed[0, 8] = 1.7, 1.2, 0.4
    mixed[6, 1], mixed[6, 0] = 3.0, -1.0
    mixed[4, 7] = 5.0
    cases["mixed"] = mixed
    cases["single_row"] = np.float32([[0, 1, 1, 0, 1]])
    for name, mat in cases.items():
        save(f"border_{name}_mat", mat, np.float32)
        save(f"border_{name}_cleared", clear_border(mat), np.float32)

    cases = {name: make() for name, make in BINARY.items()}
    cases["grey"] = grey(84, (27, 38))
    cases["single_row"] = np.float32([[0, 1, 1, 0, 1, 1, 1]])
    for name, mat in cases.items():
        save(f"opening_{name}_mat", mat, np.float32)
        save(f"opening_{name}_opened", morph.opening(mat, morph.disk(1)), np.float32)

    y, x = np.ogrid[:25, :32]
    u, v = (x - 15.3) * 0.8 + (y - 11.2) * 0.6, -(x - 15.3) * 0.6 + (y - 11.2) * 0.8
    two_labels = np.zeros((25, 32), np.int16)
    two_labels[3:9, 4:20] = 2
    two_labels[14:23, 10:13] = 1
    two_labels[20, 25:30] = 1  # same label, not connected
    shapes = {
        "disk": np.int16((x - 16) ** 2 + (y - 12) ** 2 <= 81),
        "ellipse": np.int16((u / 11.0) ** 2 + (v / 4.0) ** 2 <= 1),
        "pixel": np.int16((x == 7) & (y == 20)),
        "row_line": np.int16((y == 5) & (x > 2) & (x < 30)),
        "diagonal": np.int16(x == y + 3),
        "square2": np.int16((x >= 10) & (x < 12) & (y >= 4) & (y < 6)),
        "blobs": np.int16(blobs(8, (25, 32), True)),
        "two_labels": two_labels,
    }
    for name, mat in shapes.items():
        region = meas.regionprops(mat)[0]
        save(f"axes_{name}_mat", mat, np.float32)
        save(f"axes_{name}_lengths", [region.axis_major_length, region.axis_minor_length],
             np.float64)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for func in FAMILIES:
        func()
