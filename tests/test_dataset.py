import numpy as np
import pytest
import torch

from brain_tumor.data.augmentation import augment_image_and_mask
from brain_tumor.data.dataset import (
    MRIDataset,
    SegDataset,
    build_classification_loaders,
    build_segmentation_loaders,
    cache_path,
    compute_class_weights,
    load_cache,
    save_cache,
)
from brain_tumor.exceptions import DatasetFormatError, DatasetNotFoundError


def test_mri_dataset_shapes_and_range(synthetic_data):
    X, _, y = synthetic_data["train"]
    for channels in (1, 3):
        x, label = MRIDataset(X, y, train=False, channels=channels)[0]
        assert x.shape == (channels, 224, 224) and isinstance(label, int)
        assert -1.0 <= x.min() and x.max() <= 1.0


def test_training_augmentation_keeps_shape_and_changes_pixels(synthetic_data):
    X, _, y = synthetic_data["train"]
    torch.manual_seed(0)
    plain = MRIDataset(X, y, train=False)[0][0]
    aug = MRIDataset(X, y, train=True)[0][0]
    assert aug.shape == plain.shape and not torch.equal(aug, plain)


def test_eval_dataset_is_deterministic(synthetic_data):
    X, _, y = synthetic_data["val"]
    ds = MRIDataset(X, y, train=False)
    assert torch.equal(ds[1][0], ds[1][0])


def test_seg_dataset_mask_stays_binary_after_augmentation(synthetic_data):
    X, M, _ = synthetic_data["train"]
    img, mask = SegDataset(X, M, train=True)[0]
    assert img.shape == (1, 224, 224) and mask.shape == (1, 224, 224)
    assert set(torch.unique(mask).tolist()) <= {0.0, 1.0}


def test_joint_augmentation_moves_image_and_mask_together():
    """A bright square and its mask must stay aligned after the random geometric transform."""
    img = torch.zeros(1, 64, 64)
    img[:, 20:40, 20:40] = 1
    mask = img.clone()
    import random

    random.seed(3)
    a_img, a_mask = augment_image_and_mask(img, mask, size=64)
    inside = a_mask > 0.5
    assert inside.any()
    assert a_img[inside].mean() > a_img[~inside].mean()  # tumour pixels are still the bright ones


def test_dataset_length_mismatch_rejected(synthetic_data):
    X, M, y = synthetic_data["train"]
    with pytest.raises(ValueError):
        MRIDataset(X, y[:-1])
    with pytest.raises(ValueError):
        SegDataset(X, M[:-1])
    with pytest.raises(ValueError):
        MRIDataset(X, y, channels=2)


def test_class_weights():
    w = compute_class_weights(np.array([0] * 50 + [1] * 25 + [2] * 25))
    assert w.shape == (3,) and w[0] < w[1] == w[2]
    assert w[0].item() == pytest.approx(100 / (3 * 50))
    with pytest.raises(ValueError):
        compute_class_weights(np.array([0, 0, 1, 1]))  # class 2 absent


def test_loaders(synthetic_data):
    loaders = build_classification_loaders(synthetic_data, channels=3, batch_size=4, num_workers=0, seed=0)
    x, y = next(iter(loaders["train"]))
    assert x.shape == (4, 3, 224, 224) and y.shape == (4,)
    sl = build_segmentation_loaders(synthetic_data, channels=1, batch_size=4, num_workers=0, seed=0)
    xi, m = next(iter(sl["test"]))
    assert xi.shape == (4, 1, 224, 224) and m.shape == (4, 1, 224, 224)


def test_shuffle_is_reproducible_with_same_seed(synthetic_data):
    def first_labels(seed):
        ld = build_classification_loaders(synthetic_data, 1, batch_size=12, num_workers=0, seed=seed)["train"]
        return next(iter(ld))[1].tolist()

    assert first_labels(5) == first_labels(5)


def test_cache_roundtrip_and_errors(synthetic_data, tmp_path):
    path = save_cache(cache_path(tmp_path, 224), synthetic_data)
    loaded = load_cache(path)
    assert np.array_equal(loaded["test"][0], synthetic_data["test"][0])
    with pytest.raises(DatasetNotFoundError, match="prepare_data"):
        load_cache(tmp_path / "missing.npz")
    np.savez(tmp_path / "broken.npz", train_X=np.zeros(1))
    with pytest.raises(DatasetFormatError):
        load_cache(tmp_path / "broken.npz")
    (tmp_path / "junk.npz").write_bytes(b"junk")
    with pytest.raises(DatasetFormatError):
        load_cache(tmp_path / "junk.npz")
