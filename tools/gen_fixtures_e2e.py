"""End-to-end reference: discorpy's example_01 flow (no perspective step) on
data/dot_pattern_05.jpg. The image is stored as PNG so both sides start from
the same pixels; JPEG decoders differ by one grey level.

    PYTHONPATH=<discorpy> python tools/gen_fixtures_e2e.py <discorpy>/data
"""
import os
import sys

import numpy as np
from PIL import Image

import discorpy.losa.loadersaver as losa
import discorpy.post.postprocessing as post
import discorpy.prep.preprocessing as prep
import discorpy.proc.processing as proc

out = os.path.join(os.path.dirname(__file__), "..", "tests", "fixtures", "e2e")
mat0 = losa.load_image(os.path.join(sys.argv[1], "dot_pattern_05.jpg"))
assert np.array_equal(mat0, np.uint8(mat0))
Image.fromarray(np.uint8(mat0)).save(os.path.join(out, "dot_pattern_05.png"), optimize=True)

m = prep.binarization(mat0, ratio=0.3, thres=None)
ds, dd = prep.calc_size_distance(m, ratio=0.3)
m = prep.select_dots_based_size(m, ds, ratio=0.3)
m = prep.select_dots_based_ratio(m, ratio=0.5)
hs = prep.calc_hor_slope(m, ratio=0.3)
vs = prep.calc_ver_slope(m, ratio=0.3)
hor = prep.group_dots_hor_lines(m, hs, dd, ratio=0.3, num_dot_miss=6, accepted_ratio=0.7)
ver = prep.group_dots_ver_lines(m, vs, dd, ratio=0.3, num_dot_miss=6, accepted_ratio=0.7)
hor = prep.remove_residual_dots_hor(hor, hs, 2.0)
ver = prep.remove_residual_dots_ver(ver, vs, 2.0)
xc, yc = proc.find_cod_coarse(hor, ver)
fact = proc.calc_coef_backward(hor, ver, xc, yc, 5)
uhor = post.unwarp_line_backward(hor, xc, yc, fact)
uver = post.unwarp_line_backward(ver, xc, yc, fact)
res_hor = post.calc_residual_hor(uhor, xc, yc)
res_ver = post.calc_residual_ver(uver, xc, yc)
corrected = post.unwarp_image_backward(mat0, xc, yc, fact)

save = lambda name, a: np.save(os.path.join(out, name + ".npy"), a)
save("hor_points", np.concatenate(hor))
save("hor_lengths", np.array([len(l) for l in hor], dtype=np.int64))
save("ver_points", np.concatenate(ver))
save("ver_lengths", np.array([len(l) for l in ver], dtype=np.int64))
save("center_fact", np.concatenate([[xc, yc], fact]))
save("res_hor", res_hor)
save("res_ver", res_ver)
# A central band keeps the fixture small.
save("corrected_rows", np.float32(corrected[400:440]))
