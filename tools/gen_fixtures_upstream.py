"""Regenerate tests/fixtures/upstream: the inputs of discorpy's own tests
that tests/upstream_*.rs cannot build in Rust (numpy random numbers, scipy
routines the crate has no counterpart of, pickles, h5py files).

    PYTHONPATH=/path/to/discorpy python tools/gen_fixtures_upstream.py

Each input is built as the discorpy test builds it, then stored in the type
the Rust function takes (an image is float32). The random draws are seeded
here; discorpy's tests leave most of them unseeded.
"""
import pathlib
import pickle

import h5py
import numpy as np
import scipy.ndimage as ndi

import discorpy.losa.loadersaver as losa

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "upstream"
DATA = pathlib.Path(losa.__file__).resolve().parent.parent.parent / "tests" / "data_for_test"


def save(name, arr, dtype):
    np.save(OUT / f"{name}.npy", np.ascontiguousarray(arr, dtype=dtype))


def preprocessing():
    hei = wid = 64
    mat = np.zeros((hei, wid), dtype=np.float32)
    mat[7:hei:10, 7:wid:10] = 1
    mat_dots = np.float32(ndi.binary_dilation(mat, iterations=2))

    # test_binarization, test_check_num_dots
    save("prep_binarization", mat_dots + 0.5 * np.random.rand(hei, wid), np.float32)
    save("prep_check_num_dots", mat_dots + 0.5 * np.random.rand(hei, wid), np.float32)

    # test_select_dots_based_size: the first 6 dots eroded.
    mat_label, _ = ndi.label(mat_dots)
    mat1 = np.zeros_like(mat_dots)
    for i, j in enumerate(ndi.find_objects(mat_label)):
        mat1[j] = mat_dots[j]
        if i < 6:
            mat1[j] = ndi.binary_erosion(mat_dots[j], iterations=2)
    save("prep_select_size", mat1, np.uint8)

    # test_calc_hor_slope, test_calc_ver_slope
    mat_rot = np.int16(np.ceil(ndi.rotate(mat_dots, -3.0, reshape=False, order=1)))
    save("prep_rotated", mat_rot, np.int16)

    # test_calculate_threshold
    mat = 0.2 * np.ones((64, 64))
    mat[16:30, 30:40] = 1.0
    save("prep_threshold", mat + 0.2 * np.random.rand(64, 64), np.float32)

    # test_get_points_dot_pattern
    save("prep_points_noise", mat_dots + 0.2 * np.random.rand(hei, wid), np.float32)

    # test_group_dots_based_polyfit
    with open(DATA / "data_for_grouping.pkl", "rb") as f:
        data = pickle.load(f)
    save("prep_grouping_params", [*data[0], *data[1]], np.float64)
    save("prep_grouping_points", data[2], np.float32)


def linepattern():
    # setUp
    hei, wid, pad, step = 128, 128, 4, 20
    mat = np.zeros((hei, wid), dtype=np.float32)
    for i in range(step + pad, hei - pad, step):
        mat[i - 2:i + 3, step + pad - 2:wid - pad - step + 3] = 1.0
    for i in range(step + pad, wid - pad, step):
        mat[step + pad - 2:hei - step - pad + 3, i - 2:i + 3] = 1.0
    mat_lines = ndi.gaussian_filter(1.0 - 0.2 * mat, 1)
    np.random.seed(1)
    save("lipa_mat", mat_lines + 0.05 * np.random.rand(hei, wid), np.float32)

    # test_get_local_extrema_points
    size = 800
    np.random.seed(1)
    list_data = np.ones(size)
    for i in range(10, size - 10, 50):
        list_data[i - 4: i + 4] = 0.0
    list_data = list_data + 0.2 * np.random.rand(size)
    save("lipa_extrema", ndi.gaussian_filter1d(list_data, 2), np.float64)

    # test_convert_chessboard_to_linepattern (0.4), test_get_tilted_profile
    # (0.2): the noise added to the chessboard.
    np.random.seed(1)
    save("lipa_chessboard_noise", np.random.rand(90, 120), np.float64)


def processing():
    with open(DATA / "data_for_pers_cod.pkl", "rb") as f:
        hor, ver = pickle.load(f)
    save("proc_pers_cod_hor", hor, np.float32)
    save("proc_pers_cod_ver", ver, np.float32)


def loadersaver():
    # test_load_image, test_save_image, test_save_hdf_file
    save("losa_image", np.random.rand(64, 64), np.float32)
    losa.save_image(str(OUT / "losa_rgb.png"), np.ones((64, 64, 3), dtype=np.uint8))

    # test_get_hdf_information
    with h5py.File(OUT / "losa_info.hdf", "w") as ifile:
        ifile.create_dataset("entry/data", data=np.float32(np.random.rand(64, 64)))
        ifile.create_dataset("entry/energy", data=25.0)
        ifile.create_group("entry/position/stage")

    # test_find_hdf_key
    with h5py.File(OUT / "losa_key.hdf", "w") as ifile:
        ifile.create_dataset("entry/energy", data=25.0)
        ifile.create_dataset("entry/data", data=np.random.rand(10))
        ifile.create_group("entry/stages/x_stage")
        ifile.create_group("entry/stages/y_stage")

    # test_load_hdf_file, test_load_hdf_object
    with h5py.File(OUT / "losa_2d.hdf", "w") as ifile:
        ifile.create_dataset("entry/data", data=np.random.rand(64, 64))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    np.random.seed(20240607)
    preprocessing()
    linepattern()
    processing()
    loadersaver()
