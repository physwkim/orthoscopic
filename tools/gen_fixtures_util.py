"""Regenerate tests/fixtures/util from discorpy.util.utility.

    PYTHONPATH=/path/to/discorpy \
        /home/stevek/micromamba/envs/tomo/bin/python tools/gen_fixtures_util.py

The Rust tests in tests/util_*.rs load the arrays by the names used here.
"""
import pathlib
import warnings

import numpy as np

import discorpy.util.utility as util

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "util"

# [xcenter, ycenter, factor0, ...] for a 24 x 32 image.
MODELS = {
    # Shrinking backward model: the unwarped view overshoots every edge.
    "barrel": [15.4, 11.7, 1.0, -4.0e-3, -1.5e-4],
    # Off-centre, so only the right and bottom edges overshoot.
    "corner": [3.5, 2.25, 1.0, -2.0e-3, -4.0e-5, 6.0e-7],
    # Magnifying model: nothing overshoots, the automatic pad is zero.
    "pincushion": [15.4, 11.7, 1.0, 3.0e-3, 1.0e-4],
}


def save(name, arr, dtype):
    np.save(OUT / f"{name}.npy", np.ascontiguousarray(arr, dtype=dtype))


def bits_hash(mat):
    """Position-weighted sum of the float32 bit patterns, modulo 2**64."""
    bits = np.ascontiguousarray(mat, dtype=np.float32).ravel().view(np.uint32)
    k = np.arange(bits.size, dtype=np.uint64)
    with np.errstate(over="ignore"):
        weight = k * np.uint64(0x9E3779B97F4A7C15) + np.uint64(1)
        return np.sum(bits.astype(np.uint64) * weight, dtype=np.uint64)


def patterns():
    masks = [(0, 1.0), (1, 1.0), (2, 1.0), (5, 1.0), (8, 1.0), (15, 1.0), (16, 1.0),
             (15, 0.5), (16, 0.73), (9, 1.3), (12, 0.0)]
    save("mask_params", masks, np.float64)
    for k, (width, ratio) in enumerate(masks):
        save(f"mask_{k}", util.make_circle_mask(width, ratio), np.float32)

    # height, width, dot_distance, dot_size, vertical margin, horizontal margin
    dots = [(60, 80, 12, 5, 6, 6), (64, 64, 9, 40, 3, 7), (50, 70, 10, 1, 0, 0),
            (48, 48, 6, 6, 20, 2), (60, 80, 14, 6, 5, 9), (40, 40, 10, 4, 30, 30),
            (40, 90, 5, 5, 0, 1)]
    save("dot_params", dots, np.int64)
    for k, (h, w, dist, size, mv, mh) in enumerate(dots):
        save(f"dot_{k}", util.make_dot_pattern(h, w, dist, size, (mv, mh)), np.float32)
    assert np.array_equal(util.make_dot_pattern(60, 80, 12, 5, 6),
                          util.make_dot_pattern(60, 80, 12, 5, (6, 6)))

    lines = [(60, 80, 12, 3, 6, 6), (64, 64, 9, 40, 3, 7), (50, 70, 10, 1, 0, 0),
             (40, 40, 10, 4, 30, 30), (48, 90, 7, 2, 4, 11), (41, 43, 40, 5, 0, 0)]
    save("line_params", lines, np.int64)
    for k, (h, w, dist, size, mv, mh) in enumerate(lines):
        save(f"line_{k}", util.make_line_pattern(h, w, dist, size, (mv, mh)), np.float32)

    # height, width, size, margin, margin_grayscale
    boards = [(60, 80, 8, 6, 0.95), (64, 64, 10, 0, 0.5), (50, 70, 7, 3, 0.2),
              (30, 30, 20, 10, 0.95), (45, 47, 1, 2, 0.7)]
    save("board_params", boards, np.float64)
    for k, (h, w, size, margin, grey) in enumerate(boards):
        save(f"board_{k}", util.make_chessboard(h, w, size, margin, grey), np.float32)

    # discorpy's defaults are 1800 x 2000: compared through a hash.
    save("default_hash", [bits_hash(util.make_dot_pattern()),
                          bits_hash(util.make_line_pattern()),
                          bits_hash(util.make_chessboard())], np.uint64)


def points():
    rng = np.random.default_rng(5)
    pts = np.vstack([rng.uniform(-10, 60, (40, 2)), [[11.7, 15.4], [0, 0], [23, 31]]])
    save("points", pts, np.float64)
    for name, model in MODELS.items():
        xc, yc, fact = model[0], model[1], np.asarray(model[2:])
        save(f"model_{name}", model, np.float64)
        xy = [util.find_point_to_point(p, xc, yc, fact) for p in pts]
        yx = [util.find_point_to_point(p, xc, yc, fact, output_order="yx") for p in pts]
        save(f"points_xy_{name}", xy, np.float64)
        save(f"points_yx_{name}", yx, np.float64)


def colour():
    rng = np.random.default_rng(6)
    y, x = np.ogrid[:24, :32]
    mat = np.stack([200.0 + 50.0 * np.sin(0.4 * x + c) * np.cos(0.3 * y - c) + 2.0 * c * y
                    for c in range(3)], axis=-1)
    mat = np.float32(mat + 20.0 * rng.random(mat.shape))
    save("colour", mat, np.float32)
    # name, model, order, mode, pad, pad_mode
    cases = [
        ("default", "barrel", 1, "reflect", False, "constant"),
        ("auto", "barrel", 1, "reflect", True, "constant"),
        ("auto_corner", "corner", 1, "reflect", True, "edge"),
        ("auto_none", "pincushion", 1, "reflect", True, "constant"),
        ("all_reflect", "barrel", 3, "nearest", 5, "reflect"),
        ("all_symmetric", "barrel", 0, "constant", 4, "symmetric"),
        ("sides_mean", "barrel", 1, "mirror", (3, 0, 7, 2), "mean"),
        ("sides_ramp", "corner", 5, "wrap", (1, 6, 0, 4), "linear_ramp"),
        ("sides_edge", "pincushion", 2, "reflect", (0, 0, 9, 0), "edge"),
        ("auto_cubic", "barrel", 4, "mirror", True, "symmetric"),
    ]
    pads = []
    for name, model, order, mode, pad, pad_mode in cases:
        xc, yc, fact = MODELS[model][0], MODELS[model][1], np.asarray(MODELS[model][2:])
        out = util.unwarp_color_image_backward(mat, xc, yc, fact, order=order, mode=mode,
                                               pad=pad, pad_mode=pad_mode)
        save(f"colour_{name}", out, np.float32)
        pads.append(util._calc_pad(pad, 24, 32, xc, yc, fact))
        print(name, out.shape, pads[-1])
    save("colour_pads", pads, np.int64)
    # A 2-D image takes the same path as one channel.
    xc, yc, fact = MODELS["barrel"][0], MODELS["barrel"][1], np.asarray(MODELS["barrel"][2:])
    out = util.unwarp_color_image_backward(mat[:, :, 1], xc, yc, fact, pad=True, pad_mode="mean")
    save("colour_2d", out, np.float32)


if __name__ == "__main__":
    warnings.simplefilter("error")
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.npy"):
        old.unlink()
    patterns()
    points()
    colour()
    total = sum(f.stat().st_size for f in OUT.glob("*.npy"))
    print(f"{len(list(OUT.glob('*.npy')))} files, {total / 1024:.0f} kB")
