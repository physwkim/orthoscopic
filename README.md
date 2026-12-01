# orthoscopic

Camera calibration and lens-distortion correction in Rust: a port of
[discorpy](https://github.com/DiamondLightSource/discorpy) 1.7.0 (Nghia T. Vo,
Apache-2.0). Radial and perspective distortion are calibrated from a dot,
line or chessboard pattern and removed from images, projections and
reconstructed slices.

```toml
[dependencies]
orthoscopic = "0.1"
```

```rust,no_run
use orthoscopic::ndi::Mode;
use orthoscopic::{losa, post};

fn main() -> orthoscopic::Result<()> {
    // Coefficients written by discorpy or by this crate.
    let (xcenter, ycenter, fact) = losa::load_metadata_txt("coefficients.txt")?;
    let image = losa::load_image("projection.tif")?;
    let corrected =
        post::unwarp_image_backward(image.view(), xcenter, ycenter, &fact, 1, Mode::Reflect)?;
    losa::save_image("corrected.tif", corrected.view(), true)?;
    Ok(())
}
```

`examples/dot_pattern.rs` is a whole calibration from a dot-pattern image.

## Layout

The modules follow discorpy's: `prep` (pattern detection and grouping),
`proc` (centre of distortion, polynomial and perspective coefficients),
`post` (unwarping, residuals), `losa` (images, HDF5, coefficient files) and
`util`. `ndi`, `ski` and `num` hold the parts of scipy.ndimage, scikit-image
and numpy that discorpy relies on.

An image is `Array2<f32>` indexed `[row, col]`; a point is `[y, x]` in `f64`.
Coefficient files (`.txt`, `.json`) are interchangeable with discorpy's.

The `io` feature (default) provides `losa` and pulls in the image, TIFF and
HDF5 readers; without it the crate depends only on `ndarray`, `rustfft` and `thiserror`.

## Agreement with discorpy

Every function is tested against discorpy run under Python (numpy, scipy,
scikit-image, Pillow), and discorpy's own test suite and example scripts are
ported as tests. Known differences:

- Lines are kept in `f64` and images in `f32`; discorpy switches to
  `float32` lines after regenerating a grid and to `float64` images in
  `normalization_fft`.
- Least-squares fits are solved more accurately than numpy's `lstsq`
  (differences up to 3e-5 in the coefficients of ill-conditioned fits).
- JPEG is decoded and encoded by a different codec (a grey level or two).
- Unusual TIFF layouts, GIF and colour JPEG output are refused with an
  error instead of being read or written differently from Pillow.

Not ported: the matplotlib plots (`save_plot_image`, `save_residual_plot`,
`save_plot_points`), the OpenCV functions (`*_cv2`) and the pickle files
(`*_python_list`).

## License

Apache-2.0, as discorpy.
