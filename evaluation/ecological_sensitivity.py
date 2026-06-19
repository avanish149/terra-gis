"""
evaluation/ecological_sensitivity.py

Ecological Sensitivity Score (ESS) computation.
Combines six spatial factors into a weighted 0–1 sensitivity raster:
  1. Vegetation density       (NDVI)
  2. Water proximity          (NDWI-derived)
  3. Distance from protected areas
  4. Elevation
  5. Slope
  6. Habitat connectivity     (spatial contiguity of sensitive classes)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_bounds
from scipy.ndimage import distance_transform_edt, label as ndlabel, uniform_filter

from utils.logger import get_logger

log = get_logger("eco_sensitivity")


# ---------------------------------------------------------------------------
# Individual factor layers (all return arrays normalised to [0, 1])
# ---------------------------------------------------------------------------

def _normalise_01(arr: np.ndarray) -> np.ndarray:
    """Min-max normalise ignoring NaN values."""
    lo, hi = np.nanmin(arr), np.nanmax(arr)
    if hi == lo:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def vegetation_density_layer(ndvi: np.ndarray) -> np.ndarray:
    """
    High NDVI → high sensitivity (dense vegetation is ecologically valuable).
    Returns [0, 1] where 1 = maximum sensitivity.
    """
    clipped = np.clip(ndvi, -1.0, 1.0)
    # Remap [-1, 1] → [0, 1] then treat high NDVI as high sensitivity
    return _normalise_01(clipped)


def water_proximity_layer(ndwi: np.ndarray, sigma_px: int = 20) -> np.ndarray:
    """
    Areas near water bodies (positive NDWI) have higher sensitivity.
    Uses a proximity decay based on distance to NDWI > 0 pixels.
    """
    water_mask = (ndwi > 0.0).astype(np.uint8)
    if water_mask.sum() == 0:
        return np.zeros_like(ndwi, dtype=np.float32)

    # Distance from every pixel to nearest water pixel (in pixels)
    dist = distance_transform_edt(1 - water_mask).astype(np.float32)
    # Invert: close to water → high score; normalise
    proximity = 1.0 - _normalise_01(dist)
    return proximity


def protected_area_distance_layer(
    dist_pa_metres: np.ndarray,
    max_distance_m: float = 25_000,
) -> np.ndarray:
    """
    Pixels close to or inside protected areas receive higher sensitivity scores.

    Parameters
    ----------
    dist_pa_metres : distance raster in metres (0 = inside PA)
    max_distance_m : distances beyond this receive score 0
    """
    clipped = np.clip(dist_pa_metres, 0.0, max_distance_m)
    # Invert so proximity → high score
    score = 1.0 - (clipped / max_distance_m)
    return score.astype(np.float32)


def elevation_sensitivity_layer(elevation: np.ndarray) -> np.ndarray:
    """
    Higher elevations are ecologically sensitive (mountain ecosystems).
    Simple percentile-normalised elevation.
    """
    return _normalise_01(elevation)


def slope_sensitivity_layer(slope: np.ndarray) -> np.ndarray:
    """
    Steep slopes are erosion-prone and ecologically fragile.
    """
    return _normalise_01(slope)


def habitat_connectivity_layer(
    lulc_map: np.ndarray,
    sensitive_classes: tuple[int, ...] = (0, 4),  # Forest, Wetlands
    min_patch_px: int = 100,
) -> np.ndarray:
    """
    Measure spatial connectivity of sensitive habitat patches.
    Large, contiguous patches receive higher connectivity scores.

    Parameters
    ----------
    lulc_map         : (H, W) int land-cover class map
    sensitive_classes: class IDs considered sensitive habitat
    min_patch_px     : patches smaller than this are ignored

    Returns
    -------
    (H, W) float32 connectivity score in [0, 1]
    """
    H, W = lulc_map.shape
    sensitive_mask = np.isin(lulc_map, sensitive_classes).astype(np.uint8)
    labeled, num_features = ndlabel(sensitive_mask)

    connectivity = np.zeros((H, W), dtype=np.float32)
    if num_features == 0:
        return connectivity

    patch_sizes = np.bincount(labeled.ravel(), minlength=num_features + 1)
    max_size    = patch_sizes.max()

    for patch_id in range(1, num_features + 1):
        size = patch_sizes[patch_id]
        if size < min_patch_px:
            continue
        # Score proportional to patch size (log-scaled to avoid dominance of huge patches)
        connectivity[labeled == patch_id] = np.log1p(size) / np.log1p(max_size)

    # Smooth the layer with a small window
    connectivity = uniform_filter(connectivity, size=5).astype(np.float32)
    return connectivity


# ---------------------------------------------------------------------------
# Composite ESS
# ---------------------------------------------------------------------------

def compute_ecological_sensitivity(
    ndvi:            np.ndarray,
    ndwi:            np.ndarray,
    dist_pa_metres:  np.ndarray,
    elevation:       np.ndarray,
    slope:           np.ndarray,
    lulc_map:        np.ndarray,
    cfg:             dict,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Compute the composite Ecological Sensitivity Score (ESS).

    Parameters
    ----------
    ndvi, ndwi       : (H, W) spectral index arrays
    dist_pa_metres   : (H, W) distance to protected areas in metres
    elevation, slope : (H, W) terrain arrays
    lulc_map         : (H, W) predicted land-cover class map
    cfg              : project config

    Returns
    -------
    ess       : (H, W) float32 composite score in [0, 1]
    layers    : dict of individual factor layers for inspection
    """
    weights = cfg["ecological_sensitivity"]["weights"]

    layers = {
        "vegetation_density":    vegetation_density_layer(ndvi),
        "water_proximity":       water_proximity_layer(ndwi),
        "protected_area_distance": protected_area_distance_layer(
            dist_pa_metres,
            max_distance_m=cfg["auxiliary"]["protected_areas"]["buffer_distances_km"][-1] * 1000,
        ),
        "elevation":             elevation_sensitivity_layer(elevation),
        "slope":                 slope_sensitivity_layer(slope),
        "habitat_connectivity":  habitat_connectivity_layer(lulc_map),
    }

    # Weighted sum
    ess = np.zeros_like(ndvi, dtype=np.float32)
    for layer_name, layer_arr in layers.items():
        w = weights.get(layer_name, 0.0)
        ess += w * layer_arr

    # Normalise to ensure [0, 1] even with rounding
    ess = np.clip(ess, 0.0, 1.0)
    log.info("Ecological Sensitivity Score computed")
    return ess, layers


# ---------------------------------------------------------------------------
# Classification of ESS into named sensitivity tiers
# ---------------------------------------------------------------------------

def classify_sensitivity(ess: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Map continuous ESS to discrete sensitivity class IDs (0 = least sensitive).

    Returns
    -------
    (H, W) uint8 sensitivity class map
    """
    thresholds = cfg["ecological_sensitivity"]["sensitivity_classes"]
    class_map  = np.zeros_like(ess, dtype=np.uint8)

    for class_id, tier in enumerate(reversed(thresholds)):  # 0 = highest sensitivity
        lo, hi = tier["range"]
        class_map[(ess >= lo) & (ess <= hi)] = class_id

    return class_map


# ---------------------------------------------------------------------------
# Raster export
# ---------------------------------------------------------------------------

def save_sensitivity_raster(
    ess: np.ndarray,
    reference_raster: str | Path,
    output_path: str | Path,
) -> None:
    """
    Save the ESS array as a GeoTIFF using the spatial reference of a template raster.

    Parameters
    ----------
    ess               : (H, W) float32 sensitivity score
    reference_raster  : path to a raster with the desired CRS and transform
    output_path       : destination GeoTIFF
    """
    with rasterio.open(reference_raster) as ref:
        profile = ref.profile.copy()

    profile.update(count=1, dtype="float32", nodata=-9999.0, compress="lzw")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(ess, 1)

    log.info(f"ESS raster saved → {output_path}")


def generate_sensitivity_report(
    ess: np.ndarray,
    class_map: np.ndarray,
    cfg: dict,
    output_path: str | Path,
) -> None:
    """Generate a CSV summary of area statistics per sensitivity tier."""
    import pandas as pd

    tiers     = cfg["ecological_sensitivity"]["sensitivity_classes"]
    n_pixels  = ess.size
    rows      = []

    for class_id, tier in enumerate(tiers):
        mask     = class_map == class_id
        count    = int(mask.sum())
        pct      = 100.0 * count / n_pixels
        mean_ess = float(ess[mask].mean()) if count > 0 else 0.0
        rows.append({
            "sensitivity_class": tier["name"],
            "class_id":          class_id,
            "pixel_count":       count,
            "area_percent":      round(pct, 2),
            "mean_ess":          round(mean_ess, 4),
        })

    df = pd.DataFrame(rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    log.info(f"Sensitivity area report saved → {output_path}")
    log.info(f"\n{df.to_string(index=False)}")
