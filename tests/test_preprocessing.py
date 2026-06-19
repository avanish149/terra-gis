"""tests/test_preprocessing.py"""
import numpy as np
import pytest

from data_pipeline.preprocessing import (
    apply_nodata_mask,
    percentile_normalize,
    minmax_normalize,
    extract_patches,
)


@pytest.fixture
def dummy_array():
    rng = np.random.default_rng(1)
    return rng.random((5, 64, 64)).astype(np.float32) * 10_000


def test_nodata_mask_replaces_zeros(dummy_array):
    arr = dummy_array.copy()
    arr[0, 0, 0] = 0.0
    masked = apply_nodata_mask(arr, nodata=0.0)
    assert np.isnan(masked[0, 0, 0])


def test_percentile_normalize_range(dummy_array):
    norm = percentile_normalize(dummy_array)
    valid = norm[~np.isnan(norm)]
    assert valid.min() >= 0.0
    assert valid.max() <= 1.0


def test_minmax_normalize_range(dummy_array):
    norm = minmax_normalize(dummy_array)
    valid = norm[~np.isnan(norm)]
    assert valid.min() >= 0.0
    assert valid.max() <= 1.0


def test_extract_patches_count():
    image = np.ones((3, 512, 512), dtype=np.float32)
    label = np.zeros((512, 512), dtype=np.int64)
    patches, labels = extract_patches(image, label, patch_size=256, overlap=0)
    # (512 / 256)^2 = 4 patches with zero overlap and perfect division
    assert patches.shape[0] == 4
    assert labels.shape[0] == 4


def test_extract_patches_shape():
    image = np.ones((4, 300, 300), dtype=np.float32)
    label = np.zeros((300, 300), dtype=np.int64)
    patches, labels = extract_patches(image, label, patch_size=128, overlap=32)
    assert patches.shape[1] == 4
    assert patches.shape[2] == 128
    assert patches.shape[3] == 128


def test_extract_patches_empty_on_full_nan():
    image = np.full((3, 256, 256), np.nan, dtype=np.float32)
    label = np.zeros((256, 256), dtype=np.int64)
    patches, labels = extract_patches(image, label, patch_size=256, min_valid_ratio=0.7)
    assert patches.shape[0] == 0
