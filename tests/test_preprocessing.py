import numpy as np
import pytest
import torch
from PIL import Image

from brain_tumor.data.preprocessing import (
    minmax_normalize,
    preprocess_pil_image,
    preprocess_slice,
    to_model_input,
)


def test_minmax_range_and_constant_image():
    out = minmax_normalize(np.array([[10.0, 20.0], [30.0, 50.0]]))
    assert out.min() == pytest.approx(0.0) and out.max() == pytest.approx(1.0, abs=1e-6)
    assert np.all(minmax_normalize(np.full((4, 4), 7.0)) == 0)  # no division by zero


def test_preprocess_slice_shape_dtype(rng):
    img = rng.normal(500, 100, (512, 512)).astype(np.float32)
    mask = (rng.random((512, 512)) > 0.9).astype(np.uint8)
    out_img, out_mask = preprocess_slice(img, mask, 224)
    assert out_img.shape == (224, 224) and out_img.dtype == np.uint8
    assert out_mask.shape == (224, 224) and out_mask.dtype == np.uint8
    assert set(np.unique(out_mask)) <= {0, 1}  # nearest-neighbour keeps the mask binary


def test_full_dynamic_range_on_smooth_image():
    """Min-max runs *before* the resize (as in the notebooks), so noisy images lose their extremes
    to area-averaging; a smooth gradient keeps the full 0-255 range."""
    gradient = np.tile(np.linspace(0, 4000, 512, dtype=np.float32), (512, 1))
    out, _ = preprocess_slice(gradient, None, 224)
    assert out.min() == 0 and out.max() >= 250


def test_preprocess_slice_handles_non_square_and_small(rng):
    out, _ = preprocess_slice(rng.random((256, 300)), None, 224)
    assert out.shape == (224, 224)


def test_preprocess_slice_without_mask_returns_none(rng):
    assert preprocess_slice(rng.random((32, 32)))[1] is None


@pytest.mark.parametrize("bad", [np.zeros((3, 4, 5)), np.zeros(5), np.zeros((0, 4))])
def test_preprocess_slice_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        preprocess_slice(bad)


def test_preprocess_slice_rejects_bad_size(rng):
    with pytest.raises(ValueError):
        preprocess_slice(rng.random((8, 8)), size=0)


def test_to_model_input_range_and_channels():
    img = np.array([[0, 255], [128, 64]], dtype=np.uint8)
    x1, x3 = to_model_input(img, 1), to_model_input(img, 3)
    assert x1.shape == (1, 2, 2) and x3.shape == (3, 2, 2)
    assert x1.min().item() == -1.0 and x1.max().item() == 1.0
    assert torch.equal(x3[0], x3[1]) and torch.equal(x3[1], x3[2])  # grayscale repeated
    with pytest.raises(ValueError):
        to_model_input(img, 2)


@pytest.mark.parametrize("mode", ["L", "RGB", "RGBA", "P"])
def test_preprocess_pil_image_any_mode(mode, rng):
    arr = (rng.random((100, 80)) * 255).astype(np.uint8)
    pil = Image.fromarray(arr).convert(mode)
    out = preprocess_pil_image(pil)
    assert out.shape == (224, 224) and out.dtype == np.uint8


def test_pil_and_slice_paths_agree(rng):
    """The app path and the training path must produce the same pixels for the same image."""
    arr = (rng.random((120, 120)) * 255).astype(np.uint8)
    via_pil = preprocess_pil_image(Image.fromarray(arr))
    via_slice, _ = preprocess_slice(arr.astype(np.float32), None, 224)
    assert np.array_equal(via_pil, via_slice)
