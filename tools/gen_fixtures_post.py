"""Regenerate tests/fixtures/post from discorpy.post.postprocessing.

    PYTHONPATH=/path/to/discorpy \
        /home/stevek/micromamba/envs/tomo/bin/python tools/gen_fixtures_post.py

Every expected array is the return value of the discorpy function named in
its file; the Rust tests in tests/post_*.rs load them by these names.
"""
import pathlib
import warnings

import numpy as np

import discorpy.post.postprocessing as post
import discorpy.proc.processing as proc
import discorpy.util.utility as util

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "post"
ORDERS = range(6)
MODES = ["reflect", "nearest", "constant", "mirror", "wrap"]

# [xcenter, ycenter, factor0, ...] for a 40 x 56 image.
MODELS = {
    # discorpy/data/coef_dot_05.txt with the centre moved into the image.
    "weak": [27.3, 19.6, 1.00227490554, -2.99523692178e-05, 8.99519088e-08,
             -1.57066461911e-10, 8.08880211618e-14],
    # Strong barrel distortion: the factor swings between 0.93 and 1.07.
    "strong": [27.3, 19.6, 1.0, -1.0e-3, 3.0e-5, -2.0e-7, 1.0e-9],
    # Magnifying model with an off-image centre: most sources are clipped.
    "clipped": [60.5, -4.25, 1.0, 4.0e-3, 2.0e-5],
    # Eight coefficients, to reach numpy's unrolled pairwise sum.
    "long": [30.0, 18.0, 1.0, -8.0e-4, 2.0e-5, -3.0e-7, 4.0e-9, -5.0e-11,
             3.0e-13, -1.0e-15],
}
# discorpy/data/coef_dot_05.txt at full scale, for the point functions.
DOT05 = [588.692801577, 462.092631791, 1.00227490554, -2.99523692178e-05,
         8.99519088e-08, -1.57066461911e-10, 8.08880211618e-14]
# Backward homography of a 40 x 56 image and a forward one of a 900 x 1200.
PERS_IMAGE = [1.02, 0.07, -1.9, -0.05, 0.97, 2.3, 4.0e-4, -6.0e-4]
PERS_LINE = [0.93, -0.11, 61.0, 0.08, 1.05, -40.0, 9.0e-5, -1.2e-4]


def save(name, arr, dtype):
    np.save(OUT / f"{name}.npy", np.ascontiguousarray(arr, dtype=dtype))


def grey(seed, shape):
    """Smooth structure plus noise, float32, a few hundred counts."""
    rng = np.random.default_rng(seed)
    y, x = np.ogrid[: shape[-2], : shape[-1]]
    mat = 300.0 + 120.0 * np.sin(0.31 * x + 0.5) * np.cos(0.23 * y) + 0.9 * x
    return np.float32(mat + 40.0 * rng.random(shape))


def flat(lines):
    """A list of (n, 2) arrays as one array plus the lengths."""
    return np.concatenate(lines), np.array([len(line) for line in lines])


def grid_lines(height, width, rows, cols, seed):
    """Horizontal and vertical lines of a jittered grid of points."""
    rng = np.random.default_rng(seed)
    ys = np.linspace(0.06 * height, 0.94 * height, rows)
    xs = np.linspace(0.05 * width, 0.95 * width, cols)
    pts = np.stack(np.meshgrid(ys, xs, indexing="ij"), axis=-1)
    pts = pts + 0.4 * rng.standard_normal(pts.shape)
    hor = [pts[i, : cols - i % 3].copy() for i in range(rows)]
    ver = [pts[j % 2:, j].copy() for j in range(cols)]
    return hor, ver


def images():
    mat = grey(1, (40, 56))
    save("image", mat, np.float32)
    for name, model in MODELS.items():
        xc, yc, fact = model[0], model[1], model[2:]
        save(f"model_{name}", model, np.float64)
        if name == "strong":
            out = [[post.unwarp_image_backward(mat, xc, yc, fact, order=order, mode=mode)
                    for mode in MODES] for order in ORDERS]
        else:
            # discorpy's defaults, and one prefiltered order.
            out = [post.unwarp_image_backward(mat, xc, yc, fact),
                   post.unwarp_image_backward(mat, xc, yc, fact, order=3, mode="constant")]
        save(f"image_backward_{name}", out, np.float32)
        save(f"image_forward_{name}", post.unwarp_image_forward(mat, xc, yc, fact), np.float32)


def full_scale():
    """coef_dot_05 on discorpy's default dot pattern; every 16th pixel kept."""
    mat = util.make_dot_pattern()
    out = post.unwarp_image_backward(mat, DOT05[0], DOT05[1], DOT05[2:])
    save("full_dot_backward", out[::16, ::16], np.float32)
    out = post.unwarp_image_backward(mat, DOT05[0], DOT05[1], DOT05[2:], order=3, mode="nearest")
    save("full_dot_backward_cubic", out[::16, ::16], np.float32)


def slices():
    stack = grey(2, (4, 40, 56))
    save("stack", stack, np.float32)
    indices = [-3, 0, 7, 19, 39, 50]
    save("slice_indices", indices, np.int64)
    chunks = [(0, 39), (5, 20), (12, 12), (30, 39), (0, 1)]
    save("chunk_indices", chunks, np.int64)
    for name, model in MODELS.items():
        xc, yc, fact = model[0], model[1], model[2:]
        out = [post.unwarp_slice_backward(stack, xc, yc, fact, i) for i in indices]
        save(f"slice_backward_{name}", out, np.float32)
        for k, (start, stop) in enumerate(chunks):
            out = post.unwarp_chunk_slices_backward(stack, xc, yc, fact, start, stop)
            assert out.shape == (4, stop - start + 1, 56)
            save(f"chunk_backward_{name}_{k}", out, np.float32)
    # start > stop is accepted and gives no rows; stop = -1 is always rejected.
    assert post.unwarp_chunk_slices_backward(stack, 27.3, 19.6, [1.0], 20, 5).shape == (4, 0, 56)
    for start, stop in [(0, -1), (0, 40), (40, 39)]:
        try:
            post.unwarp_chunk_slices_backward(stack, 27.3, 19.6, [1.0], start, stop)
        except ValueError:
            continue
        raise AssertionError((start, stop))


def lines():
    xc, yc, fact = DOT05[0], DOT05[1], np.asarray(DOT05[2:])
    hor, ver = grid_lines(900, 1200, 7, 9, 3)
    # A point on the centre takes the `rd == 0` branch of the backward unwarp.
    hor[3][4] = [yc, xc]
    points, lengths = flat(hor + ver)
    save("lines_points", points, np.float64)
    save("lines_lengths", lengths, np.int64)
    save("lines_model_backward", DOT05, np.float64)
    ffact = proc.transform_coef_backward_and_forward(fact, mapping="backward")
    save("lines_model_forward", [xc, yc, *ffact], np.float64)
    save("line_forward", flat(post.unwarp_line_forward(hor + ver, xc, yc, ffact))[0], np.float64)
    save("line_backward", flat(post.unwarp_line_backward(hor + ver, xc, yc, fact))[0], np.float64)

    # The small-image models on a small grid.
    hor_s, ver_s = grid_lines(40, 56, 5, 6, 4)
    points, lengths = flat(hor_s + ver_s)
    save("lines_small_points", points, np.float64)
    save("lines_small_lengths", lengths, np.int64)
    for name, model in MODELS.items():
        mxc, myc, mfact = model[0], model[1], np.asarray(model[2:])
        out = post.unwarp_line_forward(hor_s + ver_s, mxc, myc, mfact)
        save(f"line_forward_{name}", flat(out)[0], np.float64)
        out = post.unwarp_line_backward(hor_s + ver_s, mxc, myc, mfact)
        save(f"line_backward_{name}", flat(out)[0], np.float64)

    # Residuals of the still distorted and of the unwarped lines.
    uhor = post.unwarp_line_forward(hor, xc, yc, ffact)
    uver = post.unwarp_line_forward(ver, xc, yc, ffact)
    save("residual_lengths", [len(hor), len(ver)], np.int64)
    checks = []
    for name, (h, v) in {"raw": (hor, ver), "unwarped": (uhor, uver)}.items():
        res_hor = post.calc_residual_hor(h, xc, yc)
        res_ver = post.calc_residual_ver(v, xc, yc)
        assert len(np.unique(res_hor[:, 0])) == len(res_hor)
        assert len(np.unique(res_ver[:, 0])) == len(res_ver)
        save(f"residual_{name}_points", flat(h + v)[0], np.float64)
        save(f"residual_hor_{name}", res_hor, np.float64)
        save(f"residual_ver_{name}", res_ver, np.float64)
        checks += [post.check_distortion(res_hor), post.check_distortion(res_ver)]
    # The 15 % threshold itself: 3 of 20 is not above it, 4 of 20 is.
    for over in (3, 4):
        data = np.zeros((20, 2))
        data[:over, 1] = 1.5
        data[over:, 1] = 1.0
        save(f"check_data_{over}", data, np.float64)
        checks.append(post.check_distortion(data))
    save("check_distortion", checks, np.int64)

    out = post.correct_perspective_line(hor + ver, PERS_LINE)
    save("perspective_line_coef", PERS_LINE, np.float64)
    save("perspective_line", flat(out)[0], np.float64)


def perspective_image():
    mat = np.load(OUT / "image.npy")
    save("perspective_image_coef", PERS_IMAGE, np.float64)
    out = [[post.correct_perspective_image(mat, PERS_IMAGE, order=order, mode=mode)
            for mode in MODES] for order in ORDERS]
    save("perspective_image", out, np.float32)
    # A map built for another homography overrides `list_coef`.
    other = [1.0, 0.0, 3.5, 0.0, 1.0, -2.25, 0.0, 0.0]
    map_index = post._generate_perspective_map(mat, other)
    save("perspective_map_coef", other, np.float64)
    save("perspective_map_ys", map_index[0].ravel(), np.float64)
    save("perspective_map_xs", map_index[1].ravel(), np.float64)
    out = post.correct_perspective_image(mat, PERS_IMAGE, map_index=map_index)
    save("perspective_image_map", out, np.float32)
    # The caller's own map: float64, unclipped, partly outside the image.
    rows, cols = np.mgrid[0:mat.shape[0], 0:mat.shape[1]].astype(np.float64)
    own = (rows * 1.07 - 2.3 + 0.01 * cols).reshape(-1, 1), \
        (cols * 0.96 + 3.1 - 0.02 * rows).reshape(-1, 1)
    save("perspective_own_ys", own[0].ravel(), np.float64)
    save("perspective_own_xs", own[1].ravel(), np.float64)
    for order, mode in ((1, "reflect"), (3, "constant")):
        out = post.correct_perspective_image(mat, PERS_IMAGE, order=order,
                                             mode=mode, map_index=own)
        save(f"perspective_image_own_{order}_{mode}", out, np.float32)


if __name__ == "__main__":
    warnings.simplefilter("error")
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.npy"):
        old.unlink()
    images()
    full_scale()
    slices()
    lines()
    perspective_image()
    total = sum(f.stat().st_size for f in OUT.glob("*.npy"))
    print(f"{len(list(OUT.glob('*.npy')))} files, {total / 1024:.0f} kB")
