"""Regenerate tests/fixtures/prep_linepattern/*.npy from discorpy.

    PYTHONPATH=/path/to/discorpy python tools/gen_fixtures_prep_linepattern.py

Reference versions: numpy 1.26, scipy 1.13, scikit-image 0.25.

Every family writes `<family>_par.npy`, one row of numbers per case (the
column layouts are mirrored in tests/prep_linepattern.rs), and per case
`<family>_<k>_out.npy`. Inputs are stored once: images as uint8
(`img_<i>.npy`, handed to the functions as float32) and 1-D profiles in
their own dtype (`prof_<i>.npy`).

numpy dispatches argsort and exp to vectorised code on AVX-512 CPUs: equal
values come out in another order than from its portable introsort, which the
port follows, and exp differs from libm in the last bit. The fixtures are
generated with that dispatch off:

    NPY_DISABLE_CPU_FEATURES="AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL"
"""
import warnings
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
from skimage.transform import radon

import discorpy.losa.loadersaver as losa
import discorpy.prep.linepattern as lp
import discorpy.prep.preprocessing as prep
import discorpy.util.utility as util

DATA = Path(losa.__file__).resolve().parents[2] / "data"
OUT = (Path(__file__).resolve().parent.parent / "tests" / "fixtures"
       / "prep_linepattern")

PEAK_DEFAULT = dict(tol=0.2, sigma=0, use_offset=True)


def save(name, value, dtype=None):
    np.save(OUT / f"{name}.npy", np.asarray(value, dtype=dtype))


def as_u8(mat):
    return np.uint8(np.clip(np.round(mat), 0, 255))


def downsample(mat, k):
    h, w = (mat.shape[0] // k) * k, (mat.shape[1] // k) * k
    return mat[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def make_images():
    line = losa.load_image(str(DATA / "line_pattern_01.jpg"))
    gopro = losa.load_image(str(DATA / "fisheye" / "GoPro8_line_pattern.jpg"))
    chess = losa.load_image(str(DATA / "laptop_camera" / "chessboard.jpg"))
    syn_line = util.make_line_pattern(height=300, width=360, line_distance=30,
                                      line_size=3, margin=20)
    syn_line = 255.0 * syn_line / syn_line.max()
    syn_chess = util.make_chessboard(height=300, width=360, size=30, margin=30)
    syn_chess = 255.0 * syn_chess / syn_chess.max()
    images = [
        as_u8(downsample(line, 4)),                               # 0
        as_u8(downsample(gopro, 6)),                              # 1
        as_u8(downsample(chess, 4)),                              # 2
        as_u8(syn_line),                                          # 3
        as_u8(ndi.rotate(syn_line, 3.0, reshape=False, order=1,   # 4
                         mode="nearest")),
        as_u8(syn_chess),                                         # 5
        as_u8(downsample(chess, 4)[100:200, 300:420]),            # 6
        as_u8(downsample(line, 4)[:, :360]),                      # 7 (tall)
    ]
    for i, img in enumerate(images):
        save(f"img_{i}", img)
    return [np.float32(img) for img in images]


def peak_row(kw):
    kw = {**PEAK_DEFAULT, **kw}
    return [kw["tol"], kw["sigma"], float(kw["use_offset"])]


def profiles(images):
    """1-D inputs in the dtypes the pipeline produces them in."""
    rng = np.random.default_rng(2001)
    line = images[0]
    inv = np.max(line) - line
    smooth32 = ndi.gaussian_filter(inv, 3)
    norm64 = ndi.gaussian_filter(prep.normalization_fft(inv, 5), 3)
    roi = prep._select_roi(ndi.gaussian_filter(line, 3), 0.3, square=True)
    roi = np.max(roi) - roi
    mask = lp._make_circle_mask(roi.shape[0], 0.92)
    sino = radon(roi * mask, theta=np.array([90.0, 0.0]), circle=True)
    chess = images[2]
    chess_prof = lp.get_tilted_profile(ndi.gaussian_filter(chess, 3), 200,
                                       1.0, "vertical")[2]
    x = np.arange(240)
    plateau = np.float32(np.where((x % 40) < 4, 10.0, 200.0))
    out = {
        "line32": lp.get_tilted_profile(smooth32, 300, 0.5, "vertical")[2],
        "line64": lp.get_tilted_profile(norm64, 300, 0.5, "vertical")[2],
        "raw32": lp.get_tilted_profile(inv, 120, -0.7, "horizontal")[2],
        "sino_hor": sino[:, 0],
        "sino_ver": sino[:, 1],
        "chess32": chess_prof,
        "chess_slope32": lp.sliding_window_slope(chess_prof, size=3),
        "plateau32": plateau,
        "plateau64": np.float64(plateau),
        "noise64": rng.normal(100.0, 5.0, 200),
        "noise32": np.float32(rng.normal(100.0, 5.0, 150)),
        "ramp64": np.linspace(1.0, 9.0, 60) + 0.2 * np.sin(np.arange(60)),
        "tiny3": np.float32([3.0, 1.0, 2.0]),
        "tiny4": np.float64([3.0, 1.0, 2.0, 5.0]),
        "tiny9": np.float32([5, 4, 1, 4, 5, 6, 2, 6, 7]),
        "zeros32": np.zeros(40, np.float32),
    }
    assert out["line32"].dtype == np.float32
    assert out["line64"].dtype == np.float64
    assert out["sino_hor"].dtype == np.float32
    for i, data in enumerate(out.values()):
        save(f"prof_{i}", data)
    return out


def prof_row(prof, name):
    """Index and bit width of a stored profile."""
    return [list(prof).index(name), prof[name].dtype.itemsize * 8]


def gen_locate(prof):
    cases = [
        (np.float32([3, 1, 2]), "min"),
        (np.float32([1, 5, 4]), "max"),
        (np.float32([1, 2, 3]), "min"),
        (np.float32([2, 2, 2]), "min"),
        (np.float32([2, 2, 2]), "max"),
        (np.float64([9, 4, 1, 0, 1, 4, 9.5]), "min"),
        (np.float64([0, 1, 4, 9, 16]), "min"),
        (np.float64([0, 1, 4, 9, 16]), "max"),
        (np.float64([-5, -1, -4]), "max"),
        (np.float32([7, 1, 1]), "min"),
        (np.float32([1, 1, 7]), "min"),
        (np.float32([1, 7, 7]), "max"),
        (prof["line32"][100:103], "min"),
        (prof["line64"][40:51], "max"),
        (prof["noise64"][:15], "min"),
    ]
    par, out = [], []
    for k, (data, option) in enumerate(cases):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pos = lp.locate_subpixel_point(data, option=option)
        save(f"locate_{k}_in", data)
        par.append([data.dtype.itemsize * 8, float(option == "max")])
        out.append(pos)
    save("locate_par", par, np.float64)
    save("locate_out", out, np.float64)
    return len(cases)


def gen_sliding(prof):
    cases = [
        ("chess32", 3, True), ("chess32", 3, False), ("chess32", 4, True),
        ("chess32", 9, True), ("line64", 3, True), ("line64", 6, False),
        ("line64", 1, True), ("tiny3", 3, True), ("tiny4", 99, True),
        ("tiny9", 5, True), ("zeros32", 3, True), ("noise64", 11, True),
        ("plateau32", 3, True),
    ]
    par = []
    for k, (name, size, norm) in enumerate(cases):
        data = prof[name]
        res = lp.sliding_window_slope(data, size=size, norm=norm)
        assert res.dtype == data.dtype
        save(f"sliding_{k}_out", res)
        par.append(prof_row(prof, name) + [size, float(norm)])
    save("sliding_par", par, np.float64)
    return len(cases)


def gen_extrema(prof):
    base = dict(option="min", radius=7, sensitive=0.1, denoise=True,
                norm=True, subpixel=True, select_peaks=False)
    variants = [
        {}, {"option": "max"}, {"denoise": False}, {"norm": False},
        {"denoise": False, "norm": False},
        {"option": "max", "denoise": False, "norm": False},
        {"subpixel": False}, {"option": "max", "subpixel": False},
        {"radius": 3, "sensitive": 0.02}, {"radius": 500},
        {"radius": 0, "sensitive": 0.5},
        {"option": "max", "select_peaks": True},
        {"option": "max", "select_peaks": True, "denoise": False,
         "norm": False},
        {"option": "max", "select_peaks": True, "tol": 0.5, "sigma": 2},
        {"option": "max", "select_peaks": True, "use_offset": False,
         "subpixel": False},
        {"select_peaks": True, "tol": 1.0, "use_offset": False},
    ]
    names = ["line32", "line64", "raw32", "sino_hor", "sino_ver", "chess32",
             "chess_slope32", "plateau32", "plateau64", "noise64", "noise32",
             "ramp64", "zeros32"]
    cases = [(n, v) for n in names for v in variants]
    cases += [(n, v) for n in ("tiny3", "tiny4", "tiny9")
              for v in ({}, {"norm": False, "denoise": False},
                        {"option": "max", "norm": False})]
    par, count = [], 0
    for k, (name, var) in enumerate(cases):
        kw = {**base, **var}
        data = prof[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = lp.get_local_extrema_points(data, **kw)
        count += len(res)
        save(f"extrema_{k}_out", res, np.float64)
        par.append(prof_row(prof, name) + [float(kw["option"] == "max"),
                    kw["radius"], kw["sensitive"], float(kw["denoise"]),
                    float(kw["norm"]), float(kw["subpixel"]),
                    float(kw["select_peaks"])] + peak_row(kw))
    save("extrema_par", par, np.float64)
    print(f"extrema: {len(cases)} cases, {count} points")
    return len(cases)


def gen_select(prof):
    variants = [
        dict(), dict(radius=5), dict(radius=20, tol=0.5), dict(sigma=1.5),
        dict(use_offset=False), dict(tol=0.05), dict(tol=2.0, radius=2),
        dict(tol=5.0, radius=1), dict(tol=5.0, use_offset=False, sigma=3),
    ]
    names = ["line32", "line64", "raw32", "sino_hor", "chess_slope32",
             "plateau32", "noise64", "noise32", "ramp64", "zeros32"]
    par, kept = [], 0
    k = 0
    for name in names:
        data = prof[name]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            peaks = lp.get_local_extrema_points(
                data, option="max", denoise=False, norm=False, subpixel=False,
                sensitive=0.0)
        # Candidates near both ends and past the end exercise the clipping.
        peaks = np.concatenate([[0, 1, 2], np.int64(peaks),
                                [len(data) - 2, len(data) - 1, len(data) + 30]])
        for var in variants:
            kw = {**PEAK_DEFAULT, "radius": 11, **var}
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = lp.select_good_peaks(data, peaks, **kw)
            kept += len(res)
            save(f"select_{k}_out", res, np.int64)
            par.append(prof_row(prof, name) + [kw["radius"]] + peak_row(kw))
            k += 1
        save(f"select_peaks_{list(prof).index(name)}", peaks, np.int64)
    save("select_par", par, np.float64)
    print(f"select: {k} cases, {kept} peaks kept")
    return k


def slope_kw(var):
    return {**dict(ratio=0.3, search_range=30.0, radius=9, sensitive=0.1,
                   bgr="bright", denoise=True, norm=True, subpixel=True,
                   chessboard=False, select_peaks=False), **var}


def gen_slope(images):
    cases = []
    for img in (0, 1, 3, 4, 7):
        cases.append((img, False, {}))
    cases += [
        (0, True, {"bgr": "dark"}),
        (0, False, {"denoise": False}),
        (0, False, {"norm": False}),
        (0, False, {"subpixel": False}),
        (0, False, {"ratio": 0.5, "search_range": 10.0, "radius": 5}),
        (0, False, {"select_peaks": True}),
        (0, False, {"select_peaks": True, "tol": 0.5, "sigma": 1.0,
                    "use_offset": False}),
        (1, False, {"sensitive": 0.02, "ratio": 0.2}),
        (1, False, {"search_range": 5.5}),
        (4, False, {"ratio": 1.0}),
        (4, True, {"bgr": "dark", "denoise": False, "norm": False}),
        (2, False, {"chessboard": True}),
        (5, False, {"chessboard": True}),
        (5, False, {"chessboard": True, "select_peaks": True}),
        (2, False, {"chessboard": True, "ratio": 0.5, "radius": 5}),
        (3, False, {"ratio": 0.05}),
    ]
    par, out = [], []
    for img, invert, var in cases:
        kw = slope_kw(var)
        mat = 255.0 - images[img] if invert else images[img]
        mat = np.float32(mat)
        for hor in (True, False):
            func = (lp.calc_slope_distance_hor_lines if hor
                    else lp.calc_slope_distance_ver_lines)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                slope, dist = func(mat, **kw)
            par.append([img, float(invert), float(hor), kw["ratio"],
                        kw["search_range"], kw["radius"], kw["sensitive"],
                        float(kw["bgr"] == "bright"), float(kw["denoise"]),
                        float(kw["norm"]), float(kw["subpixel"]),
                        float(kw["chessboard"]), float(kw["select_peaks"])]
                       + peak_row(kw))
            out.append([slope, dist])
            print(f"slope img {img} hor {hor} {var}: {slope:.6f} {dist:.4f}")
    save("slope_par", par, np.float64)
    save("slope_out", out, np.float64)
    return len(par)


def gen_tilted(images):
    cases = [
        (0, 100, 0.0, "horizontal"), (0, 100, 0.0, "vertical"),
        (0, 250.5, 1.3, "horizontal"), (0, 250.5, -1.3, "horizontal"),
        (0, 310.25, 2.0, "vertical"), (0, 310.25, -2.0, "vertical"),
        (0, 0, -3.0, "horizontal"), (0, 539, 3.0, "horizontal"),
        (0, 0, 3.0, "vertical"), (0, 639, -3.0, "vertical"),
        (1, 200, 20.0, "horizontal"), (1, 300, -20.0, "vertical"),
        (7, 30, 12.0, "vertical"), (7, 400, 30.0, "horizontal"),
        (6, 80, 0.3, "horizontal"),
        # ValueError: 90 degrees, index outside the range, no valid range.
        (0, 100, 90.0, "horizontal"), (0, 100, -90.0, "vertical"),
        (0, 5, 3.0, "horizontal"), (0, 539, -3.0, "horizontal"),
        (0, 639, 3.0, "vertical"), (0, 2, -3.0, "vertical"),
        (0, -1, 0.0, "horizontal"), (0, 640, 0.0, "vertical"),
        (0, 100, 60.0, "horizontal"), (7, 100, -50.0, "vertical"),
    ]
    par = []
    for k, (img, index, angle, direction) in enumerate(cases):
        try:
            res = lp.get_tilted_profile(images[img], index, angle, direction)
            assert res[2].dtype == np.float32
            save(f"tilted_{k}_out", np.float64(res))
            ok = 1.0
        except ValueError:
            ok = 0.0
        par.append([img, index, angle, float(direction == "horizontal"), ok])
    save("tilted_par", par, np.float64)
    return len(cases)


def gen_chessboard(images):
    cases = [
        (6, True, "bright", 3), (6, True, "dark", 3), (6, False, "bright", 3),
        (6, False, "dark", 3), (6, True, "bright", 1.5),
    ]
    par = []
    for k, (img, smooth, bgr, sigma) in enumerate(cases):
        res = lp.convert_chessboard_to_linepattern(images[img], smooth=smooth,
                                                   bgr=bgr, sigma=sigma)
        assert res.dtype == np.float32
        save(f"chessboard_{k}_out", res)
        par.append([img, float(smooth), float(bgr == "bright"), sigma])
    save("chessboard_par", par, np.float64)
    # An image of many buffers (np.mean sums in runs of 8192); every sample
    # is divided by that mean, so a 16th of them shows its last bit.
    res = lp.convert_chessboard_to_linepattern(images[2])
    assert res.dtype == np.float32
    save("chessboard_runs_out", res[::16, ::16])
    return len(cases)


def cross_kw(var):
    return {**dict(ratio=0.3, norm=True, offset=0, bgr="bright", radius=11,
                   sensitive=0.1, denoise=True, subpixel=True,
                   chessboard=False, select_peaks=False), **var}


def gen_cross(images):
    # (image, invert, keywords of calc_slope_distance_*, keywords of
    # get_cross_points_*)
    cases = [
        (0, False, {}, {}),
        (0, False, {}, {"norm": False, "ratio": 0.8}),
        (0, False, {}, {"denoise": False, "ratio": 1.0}),
        (0, False, {}, {"norm": False, "denoise": False, "ratio": 1.0}),
        (0, False, {}, {"subpixel": False, "ratio": 1.0}),
        (0, False, {}, {"offset": 40, "ratio": 0.7, "radius": 5}),
        (0, False, {}, {"offset": 4000, "ratio": 0.5, "sensitive": 0.02}),
        (0, False, {}, {"select_peaks": True, "ratio": 0.8}),
        (0, False, {}, {"select_peaks": True, "ratio": 0.8, "norm": False,
                        "tol": 0.4, "sigma": 1.0, "use_offset": False}),
        (0, True, {"bgr": "dark"}, {"bgr": "dark", "ratio": 1.0}),
        (1, False, {}, {"ratio": 0.6}),
        (1, False, {}, {"ratio": 0.6, "norm": False, "sensitive": 0.05}),
        (3, False, {}, {}),
        (3, False, {}, {"norm": False, "denoise": False}),
        (3, False, {}, {"norm": False, "subpixel": False}),
        (4, False, {}, {"ratio": 0.5}),
        (4, False, {}, {"ratio": 0.5, "norm": False, "select_peaks": True}),
        (7, False, {}, {"ratio": 0.9}),
        (2, False, {"chessboard": True}, {"chessboard": True, "ratio": 0.9}),
        (2, False, {"chessboard": True},
         {"chessboard": True, "ratio": 0.9, "norm": False}),
        (2, False, {"chessboard": True},
         {"chessboard": True, "ratio": 0.5, "select_peaks": True}),
        (5, False, {"chessboard": True}, {"chessboard": True}),
        (5, False, {"chessboard": True},
         {"chessboard": True, "norm": False, "denoise": False,
          "select_peaks": True, "tol": 0.5}),
    ]
    par, k = [], 0
    for img, invert, svar, var in cases:
        mat = np.float32(255.0 - images[img] if invert else images[img])
        kw = cross_kw(var)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            slope_hor, dist_hor = lp.calc_slope_distance_hor_lines(
                mat, **slope_kw(svar))
            slope_ver, dist_ver = lp.calc_slope_distance_ver_lines(
                mat, **slope_kw(svar))
        for hor in (True, False):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if hor:
                    slope, dist = slope_ver, dist_ver
                    res = lp.get_cross_points_hor_lines(mat, slope, dist, **kw)
                else:
                    slope, dist = slope_hor, dist_hor
                    res = lp.get_cross_points_ver_lines(mat, slope, dist, **kw)
            save(f"cross_{k}_out", np.float64(res).reshape(-1, 2))
            par.append([img, float(invert), float(hor), slope, dist,
                        kw["ratio"], float(kw["norm"]), kw["offset"],
                        float(kw["bgr"] == "bright"), kw["radius"],
                        kw["sensitive"], float(kw["denoise"]),
                        float(kw["subpixel"]), float(kw["chessboard"]),
                        float(kw["select_peaks"])] + peak_row(kw))
            print(f"cross {k} img {img} hor {hor} {var}: {len(res)} points")
            k += 1
    save("cross_par", par, np.float64)
    return k


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.npy"):
        old.unlink()
    images = make_images()
    prof = profiles(images)
    gen_locate(prof)
    gen_sliding(prof)
    gen_extrema(prof)
    gen_select(prof)
    gen_tilted(images)
    gen_chessboard(images)
    gen_slope(images)
    gen_cross(images)
    total = sum(f.stat().st_size for f in OUT.glob("*.npy"))
    print(f"{len(list(OUT.glob('*.npy')))} files, {total / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
