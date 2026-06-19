"""
data_pipeline/preprocessing.py

Local (rasterio-based) preprocessing pipeline for downloaded GeoTIFF tiles.
Steps: band selection · normalization · spatial resampling · patch extraction.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.windows import Window

from utils.logger import get_logger

log = get_logger("preprocessing")


# ---------------------------------------------------------------------------
# Band reading
# ---------------------------------------------------------------------------

def read_raster(path: str | Path, bands: list[int] | None = None) -> tuple[np.ndarray, dict]:
    """
    Read a multi-band raster file.

    Parameters
    ----------
    path : str or Path
    bands : list of 1-indexed band numbers, or None for all bands.

    Returns
    -------
    array : np.ndarray  shape (C, H, W) float32
    meta  : dict  rasterio profile
    """
    with rasterio.open(path) as src:
        if bands:
            data = src.read(bands).astype(np.float32)
        else:
            data = src.read().astype(np.float32)
        meta = src.profile.copy()
    log.debug(f"Read raster {path} → shape {data.shape}")
    return data, meta


# ---------------------------------------------------------------------------
# Cloud masking
# ---------------------------------------------------------------------------

def apply_nodata_mask(array: np.ndarray, nodata: float = 0.0) -> np.ndarray:
    """Replace nodata pixels with NaN."""
    masked = array.copy()
    masked[masked == nodata] = np.nan
    return masked


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def percentile_normalize(
    array: np.ndarray,
    lower: float = 2.0,
    upper: float = 98.0,
    per_band: bool = True,
) -> np.ndarray:
    """
    Stretch each band to [0, 1] using percentile clipping.

    Parameters
    ----------
    array     : (C, H, W) float32
    lower     : lower percentile
    upper     : upper percentile
    per_band  : if True, normalise each band independently

    Returns
    -------
    np.ndarray  (C, H, W) float32, values in [0, 1]
    """
    result = np.zeros_like(array)
    for i in range(array.shape[0]):
        band = array[i]
        valid = band[~np.isnan(band)]
        if len(valid) == 0:
            continue
        lo, hi = np.percentile(valid, [lower, upper])
        if hi == lo:
            result[i] = 0.0
        else:
            result[i] = np.clip((band - lo) / (hi - lo), 0.0, 1.0)
    log.debug("Percentile normalisation applied")
    return result


def minmax_normalize(array: np.ndarray) -> np.ndarray:
    """Min-max normalise each band to [0, 1]."""
    result = np.zeros_like(array)
    for i in range(array.shape[0]):
        band = array[i]
        lo, hi = np.nanmin(band), np.nanmax(band)
        result[i] = np.clip((band - lo) / (hi - lo + 1e-9), 0.0, 1.0)
    return result


# ---------------------------------------------------------------------------
# Spatial resampling
# ---------------------------------------------------------------------------

def resample_raster(
    src_path: str | Path,
    dst_path: str | Path,
    target_res: float,
    resampling_method: Resampling = Resampling.bilinear,
) -> None:
    """
    Resample a raster to ``target_res`` (in the raster's native CRS units).

    Parameters
    ----------
    src_path        : input GeoTIFF
    dst_path        : output GeoTIFF
    target_res      : target pixel size (metres for projected CRS)
    resampling_method
    """
    with rasterio.open(src_path) as src:
        scale = src.res[0] / target_res
        new_h = int(src.height * scale)
        new_w = int(src.width * scale)

        profile = src.profile.copy()
        profile.update(
            height=new_h,
            width=new_w,
            transform=src.transform * src.transform.scale(
                src.width / new_w, src.height / new_h
            ),
        )

        data = src.read(
            out_shape=(src.count, new_h, new_w),
            resampling=resampling_method,
        )

    Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(data)

    log.info(f"Resampled {Path(src_path).name} → {target_res}m : {dst_path}")


# ---------------------------------------------------------------------------
# Patch extraction (for U-Net)
# ---------------------------------------------------------------------------

def extract_patches(
    image: np.ndarray,       # (C, H, W)
    label: np.ndarray,       # (H, W)
    patch_size: int = 256,
    overlap: int = 64,
    min_valid_ratio: float = 0.7,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Slide a window over image and label arrays to produce fixed-size patches.

    Parameters
    ----------
    image           : (C, H, W) float32
    label           : (H, W) int
    patch_size      : square patch side length
    overlap         : overlap in pixels between adjacent patches
    min_valid_ratio : patches with fewer valid (non-NaN) pixels are dropped

    Returns
    -------
    patches : np.ndarray  (N, C, patch_size, patch_size)
    labels  : np.ndarray  (N, patch_size, patch_size)
    """
    stride = patch_size - overlap
    _, H, W = image.shape
    img_patches, lbl_patches = [], []

    for y in range(0, H - patch_size + 1, stride):
        for x in range(0, W - patch_size + 1, stride):
            img_p = image[:, y : y + patch_size, x : x + patch_size]
            lbl_p = label[y : y + patch_size, x : x + patch_size]

            valid_ratio = np.sum(~np.isnan(img_p[0])) / (patch_size ** 2)
            if valid_ratio >= min_valid_ratio:
                img_patches.append(img_p)
                lbl_patches.append(lbl_p)

    if not img_patches:
        log.warning("No valid patches extracted — check min_valid_ratio or data coverage")
        return np.empty((0,) + image.shape[1:]), np.empty((0,) + label.shape[1:])

    patches_arr = np.stack(img_patches).astype(np.float32)
    labels_arr  = np.stack(lbl_patches).astype(np.int64)

    log.info(f"Extracted {len(patches_arr)} patches  (patch_size={patch_size}, overlap={overlap})")
    return patches_arr, labels_arr


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def run_preprocessing_pipeline(
    raw_dir: str | Path,
    processed_dir: str | Path,
    cfg: dict,
) -> None:
    """
    End-to-end local preprocessing:
      1. Read each raw GeoTIFF in raw_dir
      2. Apply nodata masking
      3. Percentile normalisation
      4. Resample to target resolution
      5. Save to processed_dir

    Parameters
    ----------
    raw_dir       : directory containing downloaded GeoTIFFs
    processed_dir : destination for processed tiles
    cfg           : project config dict
    """
    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    target_res = cfg["sentinel2"]["resolution"]
    tifs = sorted(raw_dir.glob("*.tif"))

    if not tifs:
        log.warning(f"No GeoTIFF files found in {raw_dir}")
        return

    for tif in tifs:
        log.info(f"Preprocessing: {tif.name}")
        data, meta = read_raster(tif)
        data = apply_nodata_mask(data)
        data = percentile_normalize(data)

        # Write normalised version first, then resample
        interim = processed_dir / ("norm_" + tif.name)
        meta.update(dtype="float32", nodata=np.nan)
        with rasterio.open(interim, "w", **meta) as dst:
            dst.write(data)

        out_path = processed_dir / tif.name
        resample_raster(interim, out_path, target_res)
        interim.unlink()  # remove intermediate file

    log.info(f"Preprocessing complete → {processed_dir}")
