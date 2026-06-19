"""
feature_engineering/spectral_indices.py

Compute NDVI, NDWI, NDBI, and SAVI from a multi-band NumPy array.
Band order matches the Sentinel-2 config: B2 B3 B4 B5 B6 B7 B8 B8A B11 B12.
"""
from __future__ import annotations

import numpy as np

from utils.logger import get_logger

log = get_logger("spectral_indices")

# Default band positions (0-indexed) for the 10-band S2 subset
_BAND_INDEX = {
    "B2": 0, "B3": 1, "B4": 2, "B5": 3, "B6": 4,
    "B7": 5, "B8": 6, "B8A": 7, "B11": 8, "B12": 9,
}


def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute a / b while suppressing divide-by-zero (returns NaN)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(b != 0, a / b, np.nan)
    return result.astype(np.float32)


def compute_ndvi(image: np.ndarray, red_idx: int = 2, nir_idx: int = 6) -> np.ndarray:
    """
    Normalised Difference Vegetation Index = (NIR - Red) / (NIR + Red).

    Parameters
    ----------
    image    : (C, H, W) float32
    red_idx  : band index for Red (B4)
    nir_idx  : band index for NIR (B8)

    Returns
    -------
    (H, W) float32 in [-1, 1]
    """
    red = image[red_idx]
    nir = image[nir_idx]
    ndvi = _safe_ratio(nir - red, nir + red)
    log.debug("NDVI computed")
    return ndvi


def compute_ndwi(image: np.ndarray, green_idx: int = 1, nir_idx: int = 6) -> np.ndarray:
    """
    Normalised Difference Water Index = (Green - NIR) / (Green + NIR).
    Positive values indicate water bodies.
    """
    green = image[green_idx]
    nir   = image[nir_idx]
    ndwi = _safe_ratio(green - nir, green + nir)
    log.debug("NDWI computed")
    return ndwi


def compute_ndbi(image: np.ndarray, swir_idx: int = 8, nir_idx: int = 6) -> np.ndarray:
    """
    Normalised Difference Built-up Index = (SWIR - NIR) / (SWIR + NIR).
    Positive values indicate built-up / urban land.
    """
    swir = image[swir_idx]
    nir  = image[nir_idx]
    ndbi = _safe_ratio(swir - nir, swir + nir)
    log.debug("NDBI computed")
    return ndbi


def compute_savi(
    image: np.ndarray,
    red_idx: int = 2,
    nir_idx: int = 6,
    L: float = 0.5,
) -> np.ndarray:
    """
    Soil-Adjusted Vegetation Index = ((NIR - Red) / (NIR + Red + L)) * (1 + L).
    L = 0.5 is the standard correction factor.
    """
    red = image[red_idx]
    nir = image[nir_idx]
    savi = _safe_ratio((nir - red) * (1 + L), nir + red + L)
    log.debug(f"SAVI computed (L={L})")
    return savi


def compute_evi(image: np.ndarray, blue_idx: int = 0, red_idx: int = 2, nir_idx: int = 6) -> np.ndarray:
    """
    Enhanced Vegetation Index = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1).
    More sensitive than NDVI in high-biomass regions.
    """
    blue = image[blue_idx]
    red  = image[red_idx]
    nir  = image[nir_idx]
    evi = 2.5 * _safe_ratio(nir - red, nir + 6 * red - 7.5 * blue + 1)
    log.debug("EVI computed")
    return evi


def stack_spectral_indices(image: np.ndarray, cfg: dict) -> np.ndarray:
    """
    Compute all configured spectral indices and stack them with the original bands.

    Parameters
    ----------
    image : (C, H, W) float32 — original Sentinel-2 bands
    cfg   : project config dict (uses cfg['spectral_indices'])

    Returns
    -------
    (C + 4, H, W) float32  — original bands + NDVI, NDWI, NDBI, SAVI
    """
    si_cfg = cfg.get("spectral_indices", {})

    ndvi = compute_ndvi(
        image,
        red_idx=_BAND_INDEX.get(si_cfg.get("ndvi", {}).get("red_band", "B4"), 2),
        nir_idx=_BAND_INDEX.get(si_cfg.get("ndvi", {}).get("nir_band", "B8"), 6),
    )
    ndwi = compute_ndwi(
        image,
        green_idx=_BAND_INDEX.get(si_cfg.get("ndwi", {}).get("green_band", "B3"), 1),
        nir_idx  =_BAND_INDEX.get(si_cfg.get("ndwi", {}).get("nir_band",   "B8"), 6),
    )
    ndbi = compute_ndbi(
        image,
        swir_idx=_BAND_INDEX.get(si_cfg.get("ndbi", {}).get("swir_band", "B11"), 8),
        nir_idx =_BAND_INDEX.get(si_cfg.get("ndbi", {}).get("nir_band",  "B8"),  6),
    )
    savi = compute_savi(
        image,
        red_idx=_BAND_INDEX.get(si_cfg.get("savi", {}).get("red_band", "B4"), 2),
        nir_idx=_BAND_INDEX.get(si_cfg.get("savi", {}).get("nir_band", "B8"), 6),
        L=float(si_cfg.get("savi", {}).get("L", 0.5)),
    )

    # Each index is (H, W) → add channel dim → (1, H, W)
    indices = np.stack([ndvi, ndwi, ndbi, savi], axis=0)
    stacked = np.concatenate([image, indices], axis=0)

    log.info(f"Feature stack: {image.shape[0]} bands + 4 indices → {stacked.shape[0]} channels")
    return stacked


# ---------------------------------------------------------------------------
# Tabular feature extraction (for classical ML)
# ---------------------------------------------------------------------------

def extract_pixel_features(
    image_stack: np.ndarray,   # (C, H, W)
    valid_mask: np.ndarray,    # (H, W) bool — True = valid pixel
) -> np.ndarray:
    """
    Flatten valid pixels to a 2-D feature matrix (N_pixels × C).

    Parameters
    ----------
    image_stack : (C, H, W) float32
    valid_mask  : (H, W) boolean

    Returns
    -------
    (N_pixels, C) float32
    """
    C, H, W = image_stack.shape
    # Reshape to (C, H*W) then transpose
    flat = image_stack.reshape(C, -1).T        # (H*W, C)
    flat_mask = valid_mask.reshape(-1)
    features = flat[flat_mask]
    log.debug(f"Pixel feature matrix: {features.shape}")
    return features
