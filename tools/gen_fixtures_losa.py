"""Regenerate tests/fixtures/losa from discorpy.losa.loadersaver.

    PYTHONPATH=/path/to/discorpy \
        /home/stevek/micromamba/envs/tomo/bin/python tools/gen_fixtures_losa.py

The files are written by discorpy, PIL or h5py and the `.npy` / `.json`
expectations are what discorpy returns for them; tests/losa_*.rs load both.

    ... tools/gen_fixtures_losa.py --check DIR

loads with discorpy the files the Rust tests wrote into DIR (cargo's
`target/tmp/losa_written`) and compares them with what was saved.
"""
import json
import pathlib
import shutil
import struct
import sys
import tempfile
import warnings
import zlib

import h5py
import numpy as np
from PIL import Image

import discorpy.losa.loadersaver as losa

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "losa"
DATA = pathlib.Path(losa.__file__).resolve().parents[2] / "data"

# Values whose repr takes every branch of Python's float formatting.
MODEL = [588.692801577, 462.092631791, 1.00227490554, -2.99523692178e-05,
         8.99519088e-08, 1e-05, 0.0001, 1e16, 9999999999999998.0, 123456789012345680.0,
         -0.0, 5e-324, 1.7976931348623157e308, 0.1, 100.0, 1.5e-10, -3.0e22, 2.0 ** 53]


def save(name, arr, dtype):
    np.save(OUT / f"{name}.npy", np.ascontiguousarray(arr, dtype=dtype))


def write_png(path, arr, color_type, depth):
    """A PNG of a bit depth or colour type PIL cannot write."""
    def chunk(tag, body):
        crc = zlib.crc32(tag + body)
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", crc)
    height, width = arr.shape[:2]
    if depth == 16:
        rows = [b"\0" + arr[i].astype(">u2").tobytes() for i in range(height)]
    else:
        rows = [b"\0" + np.packbits(
            np.unpackbits(arr[i].astype(np.uint8)[:, None], axis=1)[:, 8 - depth:].ravel()
        ).tobytes() for i in range(height)]
    head = struct.pack(">IIBBBBB", width, height, depth, color_type, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head)
                     + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b""))


def write_tiff(path, arr, bits, photometric, extra=(), fill=1, order="<",
               fmt=1, more=()):
    """An uncompressed one-strip TIFF with the tags PIL does not write."""
    if arr.ndim == 2:
        arr = arr[:, :, None]
    height, width, samples = arr.shape
    if bits < 8:
        data = b""
        for line in arr.reshape(height, width * samples):
            packed = np.packbits(
                np.unpackbits(line.astype(np.uint8)[:, None], axis=1)[:, 8 - bits:].ravel())
            if fill == 2:
                packed = np.packbits(np.unpackbits(packed).reshape(-1, 8)[:, ::-1].ravel())
            data += packed.tobytes()
    else:
        data = arr.astype(f"{order}u{bits // 8}").tobytes()
        if fill == 2:
            data = np.packbits(np.unpackbits(
                np.frombuffer(data, dtype=np.uint8)).reshape(-1, 8)[:, ::-1].ravel()).tobytes()
    tags = [(256, [width]), (257, [height]), (258, [bits] * samples), (259, [1]),
            (262, [photometric]), (266, [fill]), (273, [0]), (277, [samples]),
            (278, [height]), (279, [len(data)]), (339, [fmt] * samples)]
    if extra:
        tags.append((338, list(extra)))
    if photometric == 3:
        tags.append((320, [257 * (37 * i % 256) for i in range(3 << bits)]))
    tags = sorted(tags + list(more))
    blob_at = 8 + 2 + 12 * len(tags) + 4
    blob = b""
    for at, (tag, values) in enumerate(tags):
        if tag in (273, 279):
            continue
        raw = struct.pack(f"{order}{len(values)}H", *values)
        if len(raw) > 4:
            tags[at] = (tag, values, struct.pack(f"{order}I", blob_at + len(blob)))
            blob += raw
        else:
            tags[at] = (tag, values, raw.ljust(4, b"\0"))
    entries = b""
    for tag, values, *raw in tags:
        if tag in (273, 279):
            value = blob_at + len(blob) if tag == 273 else len(data)
            entries += struct.pack(f"{order}HHII", tag, 4, 1, value)
        else:
            entries += struct.pack(f"{order}HHI", tag, 3, len(values)) + raw[0]
    magic = b"II*\0" if order == "<" else b"MM\0*"
    path.write_bytes(magic + struct.pack(f"{order}IH", 8, len(tags)) + entries
                     + b"\0\0\0\0" + blob + data)


def tiffs():
    """What PIL makes of the TIFF kinds in its `OPEN_INFO`; `.tiff` is what
    it does not open, or opens turned."""
    rng = np.random.default_rng(14)
    h, w = 12, 16
    g8 = rng.integers(0, 256, (h, w), dtype=np.uint8)
    g16 = rng.integers(0, 65536, (h, w), dtype=np.uint16)
    u32 = rng.integers(0, 2 ** 32, (h, w), dtype=np.uint32)
    x6 = rng.integers(0, 256, (h, w, 6), dtype=np.uint8)
    c16 = rng.integers(0, 65536, (h, w, 4), dtype=np.uint16)
    # Alpha of nothing, of everything, and below the colour it multiplies.
    x6[0, :, 3] = 0
    x6[1, :, 3] = 255
    c16[0, :, 3] &= 0x00ff
    c16[1, :, 3] |= 0xff00

    Image.fromarray(g8 > 127).save(OUT / "t_bit.tif")
    Image.fromarray(g8 > 127).save(OUT / "t_bit_g4.tif", compression="group4")
    pal = Image.frombytes("P", (w, h), (g8 % 7).tobytes())
    pal.putpalette(list(rng.integers(0, 256, 21, dtype=np.uint8)))
    pal.save(OUT / "t_pal.tif")
    pal.save(OUT / "t_pal_lzw.tif", compression="tiff_lzw")
    Image.merge("PA", [pal, Image.fromarray(g8)]).save(OUT / "t_pa.tif")
    Image.merge("LA", [Image.fromarray(x6[:, :, k]) for k in range(2)]).save(OUT / "t_la.tif")
    Image.fromarray(x6[:, :, :4]).save(OUT / "t_rgba.tif")
    cmyk = Image.frombytes("CMYK", (w, h), x6[:, :, :4].tobytes())
    cmyk.save(OUT / "t_cmyk.tif")
    cmyk.save(OUT / "t_cmyk_lzw.tif", compression="tiff_lzw")
    Image.fromarray(g8).save(OUT / "t_strips.tif", tiffinfo={278: 5})

    def hand(name, *args, **kwargs):
        write_tiff(OUT / f"t_{name}", *args, **kwargs)

    hand("bit_w0.tif", g8 % 2, 1, 0)
    hand("bit_rev.tif", g8 % 2, 1, 1, fill=2, order=">")
    hand("g2.tif", g8 % 4, 2, 1, order=">")
    hand("g2_w0_rev.tif", g8 % 4, 2, 0, fill=2)
    hand("g4_w0.tif", g8 % 16, 4, 0)
    hand("g4_rev.tif", g8 % 16, 4, 1, fill=2)
    hand("p1.tif", g8 % 2, 1, 3)
    hand("p4.tif", g8 % 16, 4, 3, order=">")
    hand("p8_rev.tif", g8, 8, 3, fill=2)
    hand("g8_w0.tif", g8, 8, 0)
    hand("g8_rev.tif", g8, 8, 1, fill=2)
    hand("g8_signed.tif", g8, 8, 1, fmt=2)
    hand("g16_w0.tif", g16, 16, 0)
    hand("g16_rev.tif", g16, 16, 1, fill=2)
    hand("g16_signed.tif", g16, 16, 1, fmt=2, order=">")
    hand("u32.tif", u32, 32, 1)
    hand("rgb_rev.tif", x6[:, :, :3], 8, 2, fill=2)
    hand("rgbx.tif", x6[:, :, :4], 8, 2, extra=(0,))
    hand("rgba_pre.tif", x6[:, :, :4], 8, 2, extra=(1,), order=">")
    hand("rgb6.tif", x6, 8, 2, extra=(0, 0, 0))
    hand("rgb6_pre.tif", x6, 8, 2, extra=(1, 0, 0))
    hand("rgb5_alpha.tif", x6[:, :, :5], 8, 2, extra=(2, 0))
    hand("rgb16.tif", c16[:, :, :3], 16, 2, order=">")
    hand("rgba16.tif", c16, 16, 2, extra=(2,))
    hand("rgba16_pre.tif", c16, 16, 2, extra=(1,))
    hand("cmyk6.tif", x6, 8, 5, extra=(0, 0))
    hand("cmyk16.tif", c16, 16, 5, order=">")
    hand("y8.tif", g8, 8, 6)
    hand("lab.tif", x6[:, :, :3], 8, 8)

    # What PIL knows no mode for.
    hand("la_bare.tiff", x6[:, :, :2], 8, 1)
    hand("la_rev.tiff", x6[:, :, :2], 8, 1, extra=(2,), fill=2)
    hand("g8_w0_rev.tiff", g8, 8, 0, fill=2)
    hand("p4_rev.tiff", g8 % 16, 4, 3, fill=2)
    hand("g16_w0.tiff", g16, 16, 0, order=">")
    hand("g16_rev.tiff", g16, 16, 1, fill=2, order=">")
    hand("u32.tiff", u32, 32, 1, order=">")
    hand("u32_w0.tiff", u32, 32, 0)
    hand("rgb_signed.tiff", x6[:, :, :3], 8, 2, fmt=2)
    hand("rgb5.tiff", x6[:, :, :5], 8, 2, extra=(0, 2))
    hand("cmyk_alpha.tiff", x6[:, :, :5], 8, 5, extra=(2,))
    hand("ycc.tiff", x6[:, :, :3], 8, 6)
    hand("planes.tiff", x6[:, :, :3].transpose(2, 0, 1), 8, 2, more=[(284, [2])])
    refused = sorted(path.name for path in OUT.glob("t_*.tiff"))
    for name in refused:
        try:
            with Image.open(OUT / name) as image:
                np.array(image)
        except Exception:
            continue
        raise AssertionError(f"PIL reads {name}")
    # Not the stored rows, which is all that is read here.
    hand("turned.tiff", g8, 8, 1, more=[(274, [3])])
    assert not np.array_equal(losa.load_image(OUT / "t_turned.tiff"), g8)
    refused.append("t_turned.tiff")
    (OUT / "tiff_refused.json").write_text(json.dumps(refused))


def images():
    tiffs()
    rng = np.random.default_rng(11)
    h, w = 12, 16
    g8 = rng.integers(0, 256, (h, w), dtype=np.uint8)
    g16 = rng.integers(0, 65536, (h, w), dtype=np.uint16)
    rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    rgba = rng.integers(0, 256, (h, w, 4), dtype=np.uint8)
    f32 = np.float32(rng.normal(1000.0, 300.0, (h, w)))
    # Smooth, so the JPEG codecs have little to disagree about.
    y, x = np.mgrid[:h, :w]
    smooth = np.uint8(120 + 60 * np.sin(0.4 * x) * np.cos(0.3 * y))
    smooth_rgb = np.stack([smooth, smooth[::-1], smooth[:, ::-1]], axis=-1)

    Image.fromarray(g8).save(OUT / "gray8.png")
    Image.fromarray(g16).save(OUT / "gray16.png")
    Image.fromarray(rgb).save(OUT / "rgb.png")
    Image.fromarray(rgba).save(OUT / "rgba.png")
    Image.merge("LA", [Image.fromarray(rgba[:, :, k]) for k in range(2)]).save(OUT / "la.png")
    pal = Image.frombytes("P", (w, h), (g8 % 7).tobytes())
    pal.putpalette(list(rng.integers(0, 256, 21, dtype=np.uint8)))
    pal.save(OUT / "pal.png")
    Image.fromarray(g8 > 127).save(OUT / "bit.png")
    write_png(OUT / "rgb16.png", rng.integers(0, 65536, (h, w, 3), dtype=np.uint16), 2, 16)
    write_png(OUT / "gray4.png", g8 % 16, 0, 4)
    write_png(OUT / "gray2.png", g8 % 4, 0, 2)
    # Shorter than it has channels: `argmin(shape)` picks the rows.
    Image.fromarray(rgb[:2]).save(OUT / "short.png")

    Image.fromarray(f32).save(OUT / "f32.tif")
    Image.fromarray(g8).save(OUT / "gray8.tif")
    Image.fromarray(g16).save(OUT / "gray16.tif")
    Image.fromarray(rgb).save(OUT / "rgb.tif")
    Image.fromarray(g16.astype(np.int32) * 40000 - 7).save(OUT / "i32.tif")
    Image.fromarray(g8).save(OUT / "lzw.tif", compression="tiff_lzw")

    Image.fromarray(g8).save(OUT / "gray.bmp")
    Image.fromarray(rgb).save(OUT / "rgb.bmp")
    pal.save(OUT / "pal.bmp")
    # Several pixels to the byte: PIL writes 1 bit, the rest is hand-made.
    Image.fromarray(g8 > 100).save(OUT / "bit.bmp")
    for name, bits, flip in (("bit_inv", 1, 1), ("pal4", 4, 1),
                             ("pal4_top", 4, -1)):
        idx = (np.arange(h * w).reshape(h, w) * 7 // 3) % (1 << bits)
        colours = [(255 - 60 * i % 256, 17 * i % 256, 90 * i % 256)
                   for i in range(1 << bits)]
        stride = (bits * w + 31) // 32 * 4
        rows = b""
        for line in idx[::-flip]:
            packed = np.zeros(stride, dtype=np.uint8)
            for x, v in enumerate(line):
                packed[x * bits // 8] |= int(v) << (8 - bits - x * bits % 8)
            rows += packed.tobytes()
        table = b"".join(bytes((b, g, r, 0)) for r, g, b in colours)
        offset = 14 + 40 + len(table)
        info = struct.pack("<IiiHHIIiiII", 40, w, h * flip, 1, bits, 0,
                           len(rows), 2835, 2835, len(colours), 0)
        (OUT / f"{name}.bmp").write_bytes(
            b"BM" + struct.pack("<IHHI", offset + len(rows), 0, 0, offset)
            + info + table + rows)

    Image.fromarray(smooth).save(OUT / "gray.jpg")
    Image.fromarray(smooth_rgb).save(OUT / "rgb.jpg")
    smooth_cmyk = np.dstack([smooth_rgb, smooth[::-1, ::-1]])
    Image.frombytes("CMYK", (w, h), smooth_cmyk.tobytes()).save(OUT / "cmyk.jpg")

    names = []
    for path in sorted(OUT.iterdir()):
        if path.suffix not in (".png", ".tif", ".bmp", ".jpg"):
            continue
        with Image.open(path) as image:
            mode = image.mode
        raw = losa.load_image(path, average=False)
        avg = losa.load_image(path)
        assert raw.dtype == np.float32 and avg.dtype == np.float32
        print(path.name, mode, raw.shape, avg.shape)
        save(f"image_{path.stem}_{path.suffix[1:]}_avg", avg, np.float32)
        if raw.ndim == 3:
            save(f"image_{path.stem}_{path.suffix[1:]}_raw", raw, np.float32)
        names.append([path.name, raw.ndim])
    (OUT / "images.json").write_text(json.dumps(names))

    # save_image: discorpy's files for one float image and one constant one.
    save("save_mat", f32, np.float32)
    flat = np.full((h, w), 7.9, dtype=np.float32)
    save("save_flat", flat, np.float32)
    for ext in ("tif", "png", "bmp", "jpg"):
        losa.save_image(OUT / f"saved.{ext}", f32)
        save(f"saved_{ext}", losa.load_image(OUT / f"saved.{ext}"), np.float32)
    losa.save_image(OUT / "saved_flat.png", flat)
    save("saved_flat_png", losa.load_image(OUT / "saved_flat.png"), np.float32)
    # A smooth image, to compare the JPEG encoders.
    save("save_smooth", np.float32(smooth) * 3.0 - 100.0, np.float32)
    losa.save_image(OUT / "saved_smooth.jpg", np.float32(smooth) * 3.0 - 100.0)
    save("saved_smooth_jpg", losa.load_image(OUT / "saved_smooth.jpg"), np.float32)

    # [row, col, channel] arrays: PIL makes LA, RGB or RGBA of 2, 3 or 4
    # channels; `.tif` gets the float mean over the shortest axis.
    color = np.float32(rng.normal(100.0, 30.0, (h, w, 4)))
    save("save_color", color, np.float32)
    # No JPEG: PIL halves the chroma of an RGB one, which the Rust encoder
    # does not, so `save_image_color` refuses it.
    for mode, formats in (("la", ("png",)), ("rgb", ("png", "bmp", "tif")),
                          ("rgba", ("png", "bmp"))):
        for ext in formats:
            path = OUT / f"saved_{mode}.{ext}"
            losa.save_image(path, color[:, :, :len(mode)])
            save(f"saved_{mode}_{ext}", losa.load_image(path, average=False), np.float32)
    # Nine channels: numpy sums a last axis that long in pairs.
    nine = np.float32(rng.normal(100.0, 30.0, (h, w, 9)))
    save("save_nine", nine, np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        # The mean over the rows, the columns and nine channels.
        for name, mat in (("rows", color[:2]), ("cols", color.transpose(0, 2, 1)),
                          ("nine", nine)):
            losa.save_image(tmp / f"{name}.tif", mat)
            save(f"saved_{name}_tif", losa.load_image(tmp / f"{name}.tif"), np.float32)
        # An upper-case suffix is no TIFF to discorpy: the bytes of the PNG.
        for mode in ("la", "rgb", "rgba"):
            losa.save_image(tmp / f"{mode}.TIF", color[:, :, :len(mode)])
            assert np.array_equal(losa.load_image(tmp / f"{mode}.TIF", average=False),
                                  np.load(OUT / f"saved_{mode}_png.npy")), mode
        # What PIL cannot make an image of, or cannot write.
        for name, channels in (("la.bmp", 2), ("la.jpg", 2), ("rgba.jpg", 4),
                               ("one.png", 1), ("five.png", 5)):
            try:
                losa.save_image(tmp / name, nine[:, :, :channels])
            except (ValueError, TypeError):
                assert not (tmp / name).exists(), name
                continue
            raise AssertionError(name)


def hdf():
    rng = np.random.default_rng(12)
    cube = np.float32(rng.normal(0.0, 50.0, (5, 6, 7)))
    with h5py.File(OUT / "data.hdf", "w") as f:
        f["entry/data"] = cube
        f["entry/counts"] = rng.integers(0, 65536, (6, 7), dtype=np.uint16)
        f.create_group("entry/empty")
        f["entry/sub/values"] = rng.normal(size=4)
        f["scan/data"] = rng.integers(-30000, 30000, (3, 4, 5), dtype=np.int16)
        f["big"] = rng.normal(size=(3, 4)).astype(">f4")
        f["wide"] = rng.normal(size=(2, 3, 4)) * 1e3
        f["long"] = rng.integers(-2 ** 40, 2 ** 40, (2, 2, 3), dtype=np.int64)
    with h5py.File(OUT / "root_only.hdf", "w") as f:
        f["data"] = cube[0]

    keys, shapes, types = losa.get_hdf_information(OUT / "data.hdf")
    info = {"keys": keys, "shapes": [None if s is None else list(s) for s in shapes],
            "types": [None if t is None else str(t) for t in types]}
    keys, shapes, types = losa.find_hdf_key(OUT / "data.hdf", "data")
    found = {"keys": keys, "shapes": [None if s is None else list(s) for s in shapes],
             "types": [None if t is None else str(t) for t in types]}
    (OUT / "hdf_info.json").write_text(json.dumps({"info": info, "find_data": found}))

    # name, key_path, index, axis
    cases = [
        ("auto", None, None, 0),
        ("full", "entry/data", None, 0),
        ("int0", "entry/data", 2, 0),
        ("int1", "entry/data", 5, 1),
        ("int2", "entry/data", 0, 2),
        ("int_neg", "entry/data", -2, 1),
        ("int_clip", "entry/data", 3, 7),
        ("range0", "entry/data", (1, 4), 0),
        ("step1", "entry/data", (0, 6, 2), 1),
        ("list2", "entry/data", [0, 3, 5, 6], 2),
        ("one1", "entry/data", [3], 1),
        ("counts", "entry/counts", None, 0),
        ("scan", "scan/data", (0, 3, 2), 0),
        ("big", "big", None, 0),
        ("wide", "wide", 1, 2),
        ("long", "long", None, 0),
        ("slash", "/entry/data", 4, 0),
    ]
    listing = []
    for name, key, index, axis in cases:
        out = losa.load_hdf_file(OUT / "data.hdf", key, index, axis)
        print(name, out.shape, out.dtype)
        save(f"hdf_{name}", out, np.float32)
        listing.append([name, key, index, axis, out.ndim])
    (OUT / "hdf_cases.json").write_text(json.dumps(listing))
    # What discorpy rejects; one index along the last axis is an IndexError.
    for key, index, axis in [("entry/data", (6, 7), 2), ("entry/missing", None, 0), ("entry/sub/values", None, 0),
                             ("entry/data", (3, 3), 0), ("entry/data", 5, 0)]:
        try:
            losa.load_hdf_file(OUT / "data.hdf", key, index, axis)
        except (ValueError, IndexError):
            continue
        raise AssertionError((key, index, axis))
    try:
        losa.load_hdf_file(OUT / "root_only.hdf")
    except ValueError:
        pass
    else:
        raise AssertionError("root_only")

    losa.save_hdf_file(OUT / "saved.hdf", cube[:2])
    losa.save_hdf_file(OUT / "saved_nested.h5", cube[1], key_path="a/b")
    save("hdf_saved", cube[:2], np.float32)
    save("hdf_saved_nested", cube[1], np.float32)
    stream = losa.open_hdf_stream(OUT / "stream.hdf", (3, 6, 7), key_path="entry/data",
                                  options={"entry/angles": np.arange(3.0),
                                           "entry/energy": [53.0]})
    stream[0] = cube[0]
    stream[2] = cube[4]
    stream.file.close()
    save("hdf_stream", losa.load_hdf_file(OUT / "stream.hdf", "entry/data"), np.float32)


def metadata():
    save("meta_model", MODEL, np.float64)
    losa.save_metadata_txt(OUT / "coef.txt", MODEL[0], MODEL[1], MODEL[2:])
    losa.save_metadata_json(OUT / "coef.json", MODEL[0], MODEL[1], MODEL[2:])
    losa.save_metadata_json(OUT / "coef_empty.json", 1.0, 2.5, [])
    # Many magnitudes, for the float formatting.
    rng = np.random.default_rng(13)
    many = rng.normal(size=400) * 10.0 ** rng.integers(-30, 30, 400)
    save("meta_many", many, np.float64)
    losa.save_metadata_txt(OUT / "coef_many.txt", float(many[0]), float(many[1]),
                           [float(v) for v in many[2:]])
    losa.save_metadata_json(OUT / "coef_many.json", float(many[0]), float(many[1]),
                            [float(v) for v in many[2:]])
    # discorpy's own sample file, written with " : " separators.
    shutil.copy(DATA / "coef_dot_05.txt", OUT / "coef_dot_05.txt")
    xc, yc, fact = losa.load_metadata_txt(OUT / "coef_dot_05.txt")
    save("meta_dot_05", [xc, yc, *fact], np.float64)
    for name in ("coef.txt", "coef_many.txt"):
        xc, yc, fact = losa.load_metadata_txt(OUT / name)
        expect = MODEL if name == "coef.txt" else many
        assert np.array_equal([xc, yc, *fact], expect)
    # The suffix rules and the `_0000` names.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        names = [pathlib.Path(losa.save_metadata_txt(tmp / "a.cfg", 1, 2, [3], overwrite=False)).name
                 for _ in range(3)]
        assert names == ["a.txt", "a_0000.txt", "a_0001.txt"], names
        assert pathlib.Path(losa.save_metadata_txt(tmp / "b.DAT", 1, 2, [3])).name == "b.DAT"
        assert pathlib.Path(losa.save_metadata_json(tmp / "c.txt", 1, 2, [3])).name == "c.json"
        assert pathlib.Path(losa.save_hdf_file(tmp / "d.dat", np.zeros((2, 2)))).name == "d.hdf"
        assert pathlib.Path(losa.save_hdf_file(tmp / "e.NXS", np.zeros((2, 2)))).name == "e.NXS"


def check(folder):
    """Files written by tests/losa_*.rs, read back with discorpy."""
    folder = pathlib.Path(folder)
    mat = np.load(OUT / "save_mat.npy")
    assert np.array_equal(losa.load_image(folder / "rust.tif"), mat)
    for ext in ("png", "bmp"):
        assert np.array_equal(losa.load_image(folder / f"rust.{ext}"),
                              np.load(OUT / f"saved_{ext}.npy")), ext
    for name in ("rust", "rust_smooth"):
        want = np.load(OUT / f"saved_{name[5:] or 'jpg'}{'_jpg' if name[5:] else ''}.npy")
        got = losa.load_image(folder / f"{name}.jpg")
        print(f"{name}.jpg read by PIL vs discorpy's own file: max |diff| = "
              f"{np.abs(got - want).max()}, mean = {np.abs(got - want).mean():.3f}")
    for name in ("la.png", "rgb.png", "rgb.bmp", "rgb.tif", "rgba.png", "rgba.bmp",
                 "la.TIF", "rgb.TIF", "rgba.TIF"):
        mode, ext = name.split(".")
        want = np.load(OUT / f"saved_{mode}_{'png' if ext == 'TIF' else ext}.npy")
        assert np.array_equal(losa.load_image(folder / f"rust_{name}", average=False), want), name
    for name in ("rows", "cols", "nine"):
        assert np.array_equal(losa.load_image(folder / f"rust_{name}.tif"),
                              np.load(OUT / f"saved_{name}_tif.npy")), name
    assert np.array_equal(losa.load_hdf_file(folder / "rust.hdf", "entry/data"),
                          np.load(OUT / "hdf_saved.npy"))
    assert np.array_equal(losa.load_hdf_file(folder / "rust_nested.h5", "a/b/data"),
                          np.load(OUT / "hdf_saved_nested.npy"))
    assert losa.load_hdf_file(folder / "rust.hdf").dtype == np.float32
    assert np.array_equal(losa.load_hdf_file(folder / "rust_stream.hdf", "entry/data"),
                          np.load(OUT / "hdf_stream.npy"))
    with h5py.File(folder / "rust_stream.hdf", "r") as f:
        assert np.array_equal(f["entry/angles"][:], np.arange(3.0))
        assert np.array_equal(f["entry/energy"][:], [53.0])
    want = losa.get_hdf_information(OUT / "stream.hdf")
    got = losa.get_hdf_information(folder / "rust_stream.hdf")
    assert got == want, (got, want)
    print("files written by Rust read back by discorpy: pass")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        check(sys.argv[2])
        sys.exit()
    warnings.simplefilter("error")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    images()
    hdf()
    metadata()
    total = sum(f.stat().st_size for f in OUT.iterdir())
    print(f"{len(list(OUT.iterdir()))} files, {total / 1024:.0f} kB")
