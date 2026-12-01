"""Regenerate tests/fixtures/num/*.npy from numpy / scipy / discorpy.

    PYTHONPATH=/path/to/discorpy python tools/gen_fixtures_num.py

Reference versions: numpy 1.26, scipy 1.13.
"""
import math
import warnings
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy import optimize

import discorpy.post.postprocessing as post
import discorpy.proc.processing as proc

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "num"


def save(name, value):
    np.save(OUT / f"{name}.npy", np.asarray(value, dtype=np.float64))


def gen_polyfit(rng):
    # Case names are mirrored in tests/num_linalg.rs.
    cases = {}
    x = np.sort(rng.uniform(0.0, 2000.0, 40))
    cases["line"] = (x, 0.013 * x + 512.3 + rng.normal(0, 0.2, x.size), 1)
    x = np.linspace(-1010.0, 990.0, 35) + rng.normal(0, 0.3, 35)
    y = 3.1e-6 * x**2 - 2.2e-3 * x + 431.7 + rng.normal(0, 0.1, x.size)
    cases["parabola"] = (x, y, 2)
    x = np.arange(7, dtype=np.float64)
    cases["subpixel"] = (x, (x - 2.7) ** 2 + rng.normal(0, 0.05, 7), 2)
    x = np.linspace(20.0, 1900.0, 60)
    y = 400 + 30 * np.sin(x / 700.0) + rng.normal(0, 0.2, x.size)
    cases["order5"] = (x, y, 5)
    x = np.arange(12, dtype=np.float64)
    cases["index_quadratic"] = (x, 50 + 0.4 * x + 0.01 * x**2, 2)
    cases["exact_fit"] = (np.array([1.0, 2.0, 4.0]), np.array([3.0, -1.0, 2.5]), 2)
    cases["rank_deficient"] = (np.array([2.0, 2.0, 2.0, 2.0]),
                               np.array([1.0, 2.0, 3.0, 4.0]), 1)
    for name, (x, y, deg) in cases.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coef = np.polyfit(x, y, deg)
        xe = np.linspace(x.min() - 3.0, x.max() + 3.0, 17)
        save(f"polyfit_{name}_x", x)
        save(f"polyfit_{name}_y", y)
        save(f"polyfit_{name}_coef", coef)
        save(f"polyfit_{name}_xeval", xe)
        save(f"polyfit_{name}_yeval", np.poly1d(coef)(xe))


def gen_lstsq(rng):
    cases = {}
    # proc.processing._calc_coef_backward: powers of rd / Fb.
    rd = rng.uniform(5.0, 1400.0, 300)
    fb = 1.0 + 4.1e-8 * rd**2 - 2.0e-14 * rd**4 + rng.normal(0, 1e-5, rd.size)
    expo = np.arange(5)
    cases["radial"] = (np.power((rd / fb)[:, None], expo[None, :]), fb, 1e-64)
    # proc.processing._generate_non_perspective_parabola_coef / homography.
    src = rng.uniform(0.0, 2000.0, (12, 2))
    hom = np.array([[1.02, 0.03, 5.0], [-0.02, 0.98, -7.0], [2e-5, -1e-5, 1.0]])
    proj = np.c_[src, np.ones(12)] @ hom.T
    dst = proj[:, :2] / proj[:, 2:] + rng.normal(0, 0.05, (12, 2))
    rows = []
    for p1, p2 in zip(src, dst):
        rows.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0] * p1[0], -p2[0] * p1[1]])
        rows.append([0, 0, 0, p1[0], p1[1], 1, -p2[1] * p1[0], -p2[1] * p1[1]])
    cases["homography"] = (np.asarray(rows, dtype=np.float64), dst.flatten(), 1e-64)
    cases["homography_square"] = (cases["homography"][0][:8].copy(),
                                  cases["homography"][1][:8].copy(), 1e-64)
    a = rng.normal(0, 1, (20, 4))
    a[:, 3] = a[:, 0] - 2.0 * a[:, 1]
    cases["rank_deficient"] = (a, rng.normal(0, 1, 20), 1e-10)
    cases["wide"] = (rng.normal(0, 1, (3, 6)), rng.normal(0, 1, 3), 1e-64)
    for name, (a, b, rcond) in cases.items():
        save(f"lstsq_{name}_a", a)
        save(f"lstsq_{name}_b", b)
        save(f"lstsq_{name}_rcond", [rcond])
        save(f"lstsq_{name}_x", np.linalg.lstsq(a, b, rcond=rcond)[0])
    # cond(radial) ~ 6e12, so LAPACK's own answer is only good to ~1e-7;
    # the exact rational solution says which side a disagreement is on.
    a, b, _ = cases["radial"]
    save("lstsq_radial_x_exact", exact_lstsq(a, b))


def exact_lstsq(a, b):
    """Full-rank least squares in exact rational arithmetic."""
    m, n = a.shape
    fa = [[Fraction(float(v)) for v in row] for row in a]
    fb = [Fraction(float(v)) for v in b]
    aug = [[sum(fa[k][i] * fa[k][j] for k in range(m)) for j in range(n)]
           + [sum(fa[k][i] * fb[k] for k in range(m))] for i in range(n)]
    for i in range(n):
        pivot = aug[i][i]
        aug[i] = [v / pivot for v in aug[i]]
        for r in range(n):
            if r != i:
                f = aug[r][i]
                aug[r] = [u - f * v for u, v in zip(aug[r], aug[i])]
    return [float(aug[i][n]) for i in range(n)]


def gen_roots(rng):
    coefs = [
        # Differences of two parabola fits, as in
        # proc.processing._find_cross_point_between_parabolas_same_direction.
        [3.1e-6 - -2.4e-6, -2.2e-3 - 1.7e-3, 431.7 - 1620.4],
        [3.1e-6 - 2.9e-6, -2.2e-3 - -2.1e-3, 431.7 - 520.4],
        [1.0, -3.0, 2.0], [1.0, 2.0, 5.0], [1.0, 0.0, 4.0], [1.0, 0.0, -4.0],
        [2.0, 4.0, 2.0], [1.0, -2.0, 1.0 + 1e-12], [1.0, 1e8, 1.0],
        [0.0, 2.0, -3.0], [0.0, 0.0, 5.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0],
        [2.0, -5.0, 0.0], [0.0, 4.0, 0.0], [-1.5, 0.0, 0.0],
    ]
    coefs += (rng.normal(0, 1, (150, 3)) * 10.0 ** rng.integers(-6, 4, (150, 3))).tolist()
    out = np.full((len(coefs), 6), np.nan)
    for row, c in zip(out, coefs):
        r = np.roots(c)
        row[0], row[1] = r.size, np.iscomplexobj(r)
        for k, v in enumerate(r):
            row[2 + 2 * k], row[3 + 2 * k] = v.real, v.imag
    save("roots_coefs", coefs)
    save("roots_out", out)


def gen_stats(rng):
    lens = [1, 2, 3, 4, 5, 8, 23, 24, 100, 101]
    data = np.full((len(lens), max(lens)), np.nan)
    for row, n in zip(data, lens):
        row[:n] = np.abs(rng.normal(0, 0.3, n))
    qs = [0.0, 10.0, 25.0, 50.0, 80.0, 99.9, 100.0]
    save("stats_data", data)
    save("stats_len", lens)
    save("stats_q", qs)
    save("stats_percentile", [[np.percentile(row[:n], q) for q in qs]
                              for row, n in zip(data, lens)])
    save("stats_median", [np.median(row[:n]) for row, n in zip(data, lens)])


def _minimum(fun, x0, args=()):
    res = optimize.minimize(fun, x0, args=args)
    return list(res.x) + [res.fun, res.nit, res.status]


def _padded(rows):
    out = np.full((len(rows), max(len(r) for r in rows)), np.nan)
    for dst, src in zip(out, rows):
        dst[:len(src)] = src
    return out


def _rosenbrock(x):
    return 100.0 * (x[1] - x[0] ** 2) ** 2 + (1.0 - x[0]) ** 2


def _quadratic3(x):
    return ((x[0] - 1.0) ** 2 + 10.0 * (x[1] + 2.0) ** 2
            + 0.1 * (x[2] - 3.0) ** 2 + x[0] * x[1])


def _func_diff_products(ru, rd, *fact):
    """post._func_diff with the powers of ru as explicit products: numpy's
    array pow is neither libm pow nor repeated multiplication to the last
    bit, so the original cannot be repeated outside numpy."""
    ru2 = ru * ru
    powers = (1.0, ru, ru2, ru2 * ru, ru2 * ru2)
    total = 0.0
    for f, p in zip(fact, powers):
        total = total + f * p
    return (rd - ru * total) ** 2


def gen_minimize(rng):
    # proc.processing._calc_error: closest point of a parabola to the origin.
    args, out = [], []
    for _ in range(80):
        c = rng.uniform(-1100.0, 1100.0)
        coefs = (rng.normal(0, 3e-6), rng.normal(0, 0.03), c)
        args.append(coefs)
        out.append(_minimum(proc._func_dist, 0.0, coefs))
    save("minimize_dist_args", args)
    save("minimize_dist_out", out)

    # proc.processing._optimize_intercept(_perspective): line spacing.
    for name, fun in (("opt", proc._func_opt), ("opt_pers", proc._func_opt_pers)):
        args, out = [], []
        for _ in range(30):
            num = int(rng.integers(5, 40))
            pos = int(rng.integers(0, num))
            dist = rng.uniform(20.0, 120.0)
            idx = np.arange(num) - pos
            inter = (dist * idx * (1.0 + 2e-4 * idx * idx)
                     + rng.normal(0, 0.4, num) + rng.uniform(-0.4, 0.4) * dist)
            if name == "opt_pers":
                inter += rng.uniform(300.0, 1200.0)
            x0 = np.mean(np.abs(np.diff(inter[max(pos - 2, 0):pos + 3])))
            list_arg = [inter[pos], pos]
            list_arg.extend(inter)
            args.append([x0, pos, num] + list(inter))
            out.append(_minimum(fun, x0, tuple(list_arg)))
        save(f"minimize_{name}_args", _padded(args))
        save(f"minimize_{name}_out", out)

    # post.postprocessing.unwarp_line_backward: invert the radial polynomial.
    args, out, out_products = [], [], []
    for k in range(80):
        fact = [1.0, rng.normal(0, 3e-5), rng.normal(0, 3e-8),
                rng.normal(0, 3e-11), rng.normal(0, 3e-14)]
        rd = 0.0 if k == 0 else rng.uniform(0.5, 1600.0)
        args.append([rd] + fact)
        out.append(_minimum(post._func_diff, rd, tuple([rd] + fact)))
        out_products.append(_minimum(_func_diff_products, rd, tuple([rd] + fact)))
    save("minimize_diff_args", args)
    save("minimize_diff_out", out)
    save("minimize_diff_products_out", out_products)

    save("minimize_rosenbrock_out", _minimum(_rosenbrock, [-1.2, 1.0]))
    save("minimize_quadratic3_out", _minimum(_quadratic3, [0.0, 0.0, 0.0]))


def gen_fsolve(rng):
    # proc.processing._find_cross_point_between_parabolas.
    args, out = [], []
    for k in range(80):
        scale = 1.0 if k < 60 else 30.0
        coefs = [rng.normal(0, 3e-6) * scale, rng.normal(0, 0.03) * scale,
                 rng.uniform(-1100.0, 1100.0),
                 rng.normal(0, 3e-6) * scale, rng.normal(0, 0.03) * scale,
                 rng.uniform(-1100.0, 1100.0)]
        a1, b1, c1, a2, b2, c2 = coefs

        def equations(vals):
            x, y = vals
            return a1 * x ** 2 + b1 * x + c1 - y, a2 * y ** 2 + b2 * y + c2 - x

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            x, info, ier, _ = optimize.fsolve(equations, (0, 0), full_output=True)
        args.append(coefs)
        out.append(list(x) + [ier, info["nfev"]])
    save("fsolve_args", args)
    save("fsolve_out", out)


def _gauss(x, a, b, c, d):
    # prep.linepattern.__gauss_function (name-mangled, so repeated here).
    return a * np.exp(-np.power((x - c) / (2 * b ** 2), 2)) + d


def _gauss_products(x, a, b, c, d):
    # The same model in operations a port can repeat bit for bit: libm's exp
    # and explicit products. numpy's vectorised exp and its scalar `b ** 2`
    # (libm pow) each differ from these in the last bit now and then.
    out = []
    for xi in x.astype(float):
        t = (xi - c) / (2 * (b * b))
        out.append(a * math.exp(-(t * t)) + d)
    return np.array(out)


def gen_curve_fit(rng):
    # prep.linepattern._get_gauss_peak_fit on windows shaped as
    # select_good_peaks cuts them: up to 2 * radius + 1 points, shifted to
    # zero minimum and scaled by the standard deviation.
    width = 23
    data, out, out_products = [], [], []
    for k in range(100):
        npoint = width if k % 4 else int(rng.integers(5, width))
        pos = np.arange(npoint) - npoint // 2
        if k < 70:
            sub = rng.uniform(0.5, 5.0) * np.exp(
                -((pos - rng.normal(0, 1.5)) / rng.uniform(1.0, 4.0)) ** 2)
            sub += rng.uniform(0, 2.0) + rng.normal(0, 0.02, npoint)
        elif k < 85:
            sub = rng.normal(0, 1.0, npoint)
        else:
            sub = rng.uniform(-1, 1) * pos + rng.normal(0, 0.05, npoint)
        list_data = (sub - np.min(sub)) / np.std(sub)
        list_x = np.arange(npoint) - npoint // 2
        p0 = [1.0, 1.0, 0.0, 0.0]
        for func, rows in ((_gauss, out), (_gauss_products, out_products)):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    popt = optimize.curve_fit(func, list_x, list_data,
                                              p0=p0)[0]
                    check = 1.0
                except Exception:
                    popt, check = np.zeros(4), 0.0
                _, _, info, _, ier = optimize.leastsq(
                    lambda p: func(list_x, *p) - list_data, p0, full_output=1)
            rows.append(list(popt) + [check, ier, info["nfev"]])
        row = np.full(width + 1, np.nan)
        row[0] = npoint
        row[1:npoint + 1] = list_data
        data.append(row)
    save("curve_fit_data", data)
    save("curve_fit_out", out)
    save("curve_fit_products_out", out_products)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gen_polyfit(np.random.default_rng(1001))
    gen_lstsq(np.random.default_rng(1002))
    gen_roots(np.random.default_rng(1003))
    gen_stats(np.random.default_rng(1004))
    gen_minimize(np.random.default_rng(1005))
    gen_fsolve(np.random.default_rng(1006))
    gen_curve_fit(np.random.default_rng(1007))


if __name__ == "__main__":
    main()
