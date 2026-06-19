"""
data_pipeline/dataset_builder.py

Build a labelled training dataset by aligning Sentinel-2 feature stacks
with ESA WorldCover land-cover labels (reclassified to project classes).
Supports both tabular (classical ML) and patch (U-Net) formats.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject
from sklearn.model_selection import train_test_split

from feature_engineering.spectral_indices import stack_spectral_indices, extract_pixel_features
from utils.logger import get_logger
from utils.config_loader import get_class_names

log = get_logger("dataset_builder")

# ---------------------------------------------------------------------------
# ESA WorldCover → project class remapping
# ---------------------------------------------------------------------------
# ESA codes: 10=Tree, 20=Shrub, 30=Grassland, 40=Cropland, 50=Built-up,
#            60=Bare/Sparse veg, 70=Snow/Ice, 80=Perm Water, 90=Herb Wetland,
#            95=Mangrove, 100=Moss/Lichen
_WORLDCOVER_REMAP = {
    10: 0,   # Forest
    20: 6,   # Grassland (shrub → grassland)
    30: 6,   # Grassland
    40: 2,   # Agriculture
    50: 3,   # Urban
    60: 5,   # Barren Land
    70: 5,   # Barren Land (snow/ice treated as barren)
    80: 1,   # Water
    90: 4,   # Wetlands
    95: 0,   # Forest (mangrove)
    100: 6,  # Grassland (moss)
}


def remap_worldcover(label_array: np.ndarray) -> np.ndarray:
    """Reclassify WorldCover pixel values to project class IDs (0–6)."""
    remapped = np.full_like(label_array, fill_value=255, dtype=np.uint8)
    for wc_code, proj_code in _WORLDCOVER_REMAP.items():
        remapped[label_array == wc_code] = proj_code
    # Mark unmapped pixels as nodata
    return remapped


# ---------------------------------------------------------------------------
# Label alignment
# ---------------------------------------------------------------------------

def align_label_to_image(
    image_path: str | Path,
    label_path: str | Path,
    output_path: str | Path,
) -> None:
    """
    Reproject and resample the label raster to exactly match
    the spatial extent and resolution of the image raster.
    """
    with rasterio.open(image_path) as src:
        img_meta = src.profile.copy()
        img_transform = src.transform
        img_crs = src.crs
        img_shape = (src.height, src.width)

    with rasterio.open(label_path) as lbl_src:
        label_data = lbl_src.read(1)
        label_meta = lbl_src.profile.copy()
        label_transform = lbl_src.transform
        label_crs = lbl_src.crs

    aligned = np.zeros(img_shape, dtype=np.uint8)
    reproject(
        source=label_data,
        destination=aligned,
        src_transform=label_transform,
        src_crs=label_crs,
        dst_transform=img_transform,
        dst_crs=img_crs,
        resampling=Resampling.nearest,
    )

    out_meta = img_meta.copy()
    out_meta.update(count=1, dtype="uint8", nodata=255)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **out_meta) as dst:
        dst.write(aligned, 1)

    log.info(f"Label aligned → {output_path}  shape={img_shape}")


# ---------------------------------------------------------------------------
# Tabular dataset (classical ML)
# ---------------------------------------------------------------------------

def build_tabular_dataset(
    processed_dir: str | Path,
    labels_dir: str | Path,
    cfg: dict,
    max_samples_per_class: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build a pixel-level feature matrix and label series for classical ML.

    Parameters
    ----------
    processed_dir        : directory of preprocessed GeoTIFFs
    labels_dir           : directory of aligned WorldCover label GeoTIFFs
    cfg                  : project config dict
    max_samples_per_class: downsample dominant classes for balance

    Returns
    -------
    X : pd.DataFrame  shape (N, n_features)
    y : pd.Series     shape (N,)
    """
    processed_dir = Path(processed_dir)
    labels_dir    = Path(labels_dir)
    n_classes     = len(cfg["land_cover_classes"])
    spc           = max_samples_per_class or cfg["training"]["samples_per_class"]

    feature_frames, label_series = [], []
    feature_names: list[str] | None = None

    for img_path in sorted(processed_dir.glob("*.tif")):
        lbl_path = labels_dir / img_path.name
        if not lbl_path.exists():
            log.warning(f"No label found for {img_path.name} — skipping")
            continue

        # Read image
        with rasterio.open(img_path) as src:
            image = src.read().astype(np.float32)

        # Compute spectral index stack
        image_stack = stack_spectral_indices(image, cfg)

        # Build feature names once
        if feature_names is None:
            s2_bands = cfg["sentinel2"]["bands"]
            feature_names = s2_bands + ["NDVI", "NDWI", "NDBI", "SAVI"]

        # Read label
        with rasterio.open(lbl_path) as src:
            label = src.read(1)

        # Valid pixel mask: not NaN and not nodata label
        valid_mask = (~np.isnan(image_stack[0])) & (label != 255)

        feats  = extract_pixel_features(image_stack, valid_mask)  # (N, C)
        labels = label[valid_mask]                                  # (N,)

        # Per-class sampling
        for cls in range(n_classes):
            cls_idx = np.where(labels == cls)[0]
            if len(cls_idx) == 0:
                continue
            if len(cls_idx) > spc:
                cls_idx = np.random.choice(cls_idx, spc, replace=False)
            feature_frames.append(feats[cls_idx])
            label_series.append(labels[cls_idx])

    if not feature_frames:
        raise RuntimeError("No training samples collected — check data paths")

    X = pd.DataFrame(np.vstack(feature_frames), columns=feature_names)
    y = pd.Series(np.concatenate(label_series), name="class_id")

    log.info(f"Tabular dataset built: {X.shape[0]:,} samples × {X.shape[1]} features")
    log.info(f"Class distribution:\n{y.value_counts().sort_index()}")
    return X, y


# ---------------------------------------------------------------------------
# Train / val / test split
# ---------------------------------------------------------------------------

def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    cfg: dict,
) -> tuple[pd.DataFrame, ...]:
    """
    Split into train / val / test sets, preserving class stratification.

    Returns
    -------
    X_train, X_val, X_test, y_train, y_val, y_test
    """
    seed       = cfg["project"]["seed"]
    test_size  = cfg["training"]["test_size"]
    val_size   = cfg["training"]["val_size"]

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    # val fraction of the remaining data
    val_frac = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_frac, random_state=seed, stratify=y_temp
    )

    log.info(
        f"Split → train={len(X_train):,}  val={len(X_val):,}  test={len(X_test):,}"
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
