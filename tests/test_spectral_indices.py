"""tests/test_spectral_indices.py"""
import numpy as np
import pytest

from feature_engineering.spectral_indices import (
    compute_ndvi, compute_ndwi, compute_ndbi, compute_savi,
    stack_spectral_indices, extract_pixel_features,
)

# Minimal 10-band synthetic image (2×2 pixels)
@pytest.fixture
def dummy_image():
    rng  = np.random.default_rng(0)
    img  = rng.random((10, 4, 4)).astype(np.float32)
    # Set known values for band B4 (idx=2) and B8 (idx=6)
    img[2, :, :] = 0.1   # Red
    img[6, :, :] = 0.8   # NIR
    return img

@pytest.fixture
def dummy_cfg():
    return {
        "sentinel2": {"bands": ["B2","B3","B4","B5","B6","B7","B8","B8A","B11","B12"]},
        "spectral_indices": {
            "ndvi": {"red_band": "B4", "nir_band": "B8"},
            "ndwi": {"green_band": "B3", "nir_band": "B8"},
            "ndbi": {"swir_band": "B11", "nir_band": "B8"},
            "savi": {"red_band": "B4", "nir_band": "B8", "L": 0.5},
        },
    }


def test_ndvi_range(dummy_image):
    ndvi = compute_ndvi(dummy_image)
    assert ndvi.shape == (4, 4)
    valid = ndvi[~np.isnan(ndvi)]
    assert valid.min() >= -1.0
    assert valid.max() <= 1.0

def test_ndvi_known_value(dummy_image):
    # Red=0.1, NIR=0.8  → NDVI = (0.8 - 0.1) / (0.8 + 0.1) ≈ 0.7778
    ndvi = compute_ndvi(dummy_image)
    np.testing.assert_allclose(ndvi[0, 0], 0.7778, atol=1e-3)

def test_ndwi_range(dummy_image):
    ndwi = compute_ndwi(dummy_image)
    valid = ndwi[~np.isnan(ndwi)]
    assert valid.min() >= -1.0 and valid.max() <= 1.0

def test_ndbi_range(dummy_image):
    ndbi = compute_ndbi(dummy_image)
    valid = ndbi[~np.isnan(ndbi)]
    assert valid.min() >= -1.0 and valid.max() <= 1.0

def test_savi_output_shape(dummy_image):
    savi = compute_savi(dummy_image)
    assert savi.shape == (4, 4)

def test_stack_channels(dummy_image, dummy_cfg):
    stacked = stack_spectral_indices(dummy_image, dummy_cfg)
    assert stacked.shape[0] == 14   # 10 bands + 4 indices
    assert stacked.shape[1:] == dummy_image.shape[1:]

def test_extract_pixel_features(dummy_image, dummy_cfg):
    stacked   = stack_spectral_indices(dummy_image, dummy_cfg)
    valid_mask = np.ones((4, 4), dtype=bool)
    features   = extract_pixel_features(stacked, valid_mask)
    assert features.shape == (16, 14)   # 16 pixels, 14 features
