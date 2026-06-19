"""tests/test_ecological_sensitivity.py"""
import numpy as np
import pytest

from evaluation.ecological_sensitivity import (
    vegetation_density_layer,
    water_proximity_layer,
    protected_area_distance_layer,
    elevation_sensitivity_layer,
    slope_sensitivity_layer,
    habitat_connectivity_layer,
    compute_ecological_sensitivity,
    classify_sensitivity,
)

H, W = 32, 32

@pytest.fixture
def cfg():
    return {
        "auxiliary": {
            "protected_areas": {"buffer_distances_km": [1, 5, 10, 25]}
        },
        "ecological_sensitivity": {
            "weights": {
                "vegetation_density":    0.25,
                "water_proximity":       0.20,
                "protected_area_distance": 0.25,
                "elevation":             0.10,
                "slope":                 0.10,
                "habitat_connectivity":  0.10,
            },
            "sensitivity_classes": [
                {"name": "Critically Sensitive",  "range": [0.8, 1.0]},
                {"name": "Highly Sensitive",       "range": [0.6, 0.8]},
                {"name": "Moderately Sensitive",   "range": [0.4, 0.6]},
                {"name": "Low Sensitivity",        "range": [0.2, 0.4]},
                {"name": "Minimal Sensitivity",    "range": [0.0, 0.2]},
            ],
        },
    }


def test_vegetation_layer_range():
    ndvi = np.random.uniform(-1, 1, (H, W)).astype(np.float32)
    out  = vegetation_density_layer(ndvi)
    assert out.shape == (H, W)
    assert out.min() >= 0.0 and out.max() <= 1.0

def test_water_proximity_with_no_water():
    ndwi = np.full((H, W), -0.5, dtype=np.float32)  # all non-water
    out  = water_proximity_layer(ndwi)
    assert np.all(out == 0.0)

def test_water_proximity_with_water():
    ndwi = np.full((H, W), -0.5, dtype=np.float32)
    ndwi[H//2, W//2] = 0.5   # single water pixel
    out  = water_proximity_layer(ndwi)
    assert out[H//2, W//2] >= out[0, 0]   # centre should be most proximate

def test_pa_distance_layer():
    dist = np.linspace(0, 25000, H * W).reshape(H, W).astype(np.float32)
    out  = protected_area_distance_layer(dist)
    assert out.shape == (H, W)
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out[0, 0] >= out[-1, -1]   # closer = higher score

def test_habitat_connectivity_no_sensitive_class():
    lulc = np.full((H, W), 3, dtype=np.uint8)   # all Urban
    out  = habitat_connectivity_layer(lulc)
    assert np.all(out == 0.0)

def test_composite_ess_range(cfg):
    rng  = np.random.default_rng(42)
    ndvi = rng.uniform(-1, 1, (H, W)).astype(np.float32)
    ndwi = rng.uniform(-1, 1, (H, W)).astype(np.float32)
    dist = rng.uniform(0, 25000, (H, W)).astype(np.float32)
    elev = rng.uniform(0, 3000,  (H, W)).astype(np.float32)
    slope= rng.uniform(0, 45,    (H, W)).astype(np.float32)
    lulc = rng.integers(0, 7,    (H, W), dtype=np.uint8)

    ess, layers = compute_ecological_sensitivity(ndvi, ndwi, dist, elev, slope, lulc, cfg)
    assert ess.shape == (H, W)
    assert ess.min() >= 0.0 and ess.max() <= 1.0
    assert set(layers.keys()) == {
        "vegetation_density", "water_proximity", "protected_area_distance",
        "elevation", "slope", "habitat_connectivity"
    }

def test_classify_sensitivity_covers_all(cfg):
    ess = np.linspace(0.0, 1.0, H * W).reshape(H, W).astype(np.float32)
    class_map = classify_sensitivity(ess, cfg)
    assert class_map.shape == (H, W)
    assert class_map.dtype == np.uint8
