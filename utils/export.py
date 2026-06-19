"""
utils/export.py

Geospatial output export utilities:
  - Classified land-cover map → GeoTIFF
  - Classified map → vectorised GeoJSON polygons
  - Conservation suitability map → GeoTIFF
  - Summary statistics → CSV
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes
from rasterio.transform import from_bounds
from shapely.geometry import shape

from utils.logger import get_logger

log = get_logger("export")


# ---------------------------------------------------------------------------
# GeoTIFF export
# ---------------------------------------------------------------------------

def save_classification_raster(
    classification: np.ndarray,   # (H, W) uint8
    reference_raster: str | Path,
    output_path: str | Path,
    class_descriptions: dict[int, str] | None = None,
) -> None:
    """
    Save a land-cover classification array as a GeoTIFF.

    Parameters
    ----------
    classification     : (H, W) integer class map
    reference_raster   : template raster for CRS, transform, bounds
    output_path        : destination .tif
    class_descriptions : optional mapping of class IDs to names (stored in tags)
    """
    with rasterio.open(reference_raster) as ref:
        profile = ref.profile.copy()

    profile.update(count=1, dtype="uint8", nodata=255, compress="lzw")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(classification.astype(np.uint8), 1)
        if class_descriptions:
            tags = {f"class_{k}": v for k, v in class_descriptions.items()}
            dst.update_tags(**tags)

    log.info(f"Classification raster saved → {output_path}")


def save_probability_raster(
    probability_stack: np.ndarray,  # (C, H, W) float32 — one band per class
    reference_raster: str | Path,
    output_path: str | Path,
    class_names: list[str] | None = None,
) -> None:
    """
    Save per-class probability maps as a multi-band GeoTIFF.
    """
    with rasterio.open(reference_raster) as ref:
        profile = ref.profile.copy()

    C = probability_stack.shape[0]
    profile.update(count=C, dtype="float32", nodata=-9999.0, compress="lzw")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(probability_stack.astype(np.float32))
        if class_names:
            for i, name in enumerate(class_names, start=1):
                dst.update_tags(i, name=name)

    log.info(f"Probability raster saved ({C} bands) → {output_path}")


# ---------------------------------------------------------------------------
# GeoJSON vectorisation
# ---------------------------------------------------------------------------

def raster_to_geojson(
    raster_path: str | Path,
    output_path: str | Path,
    class_names: dict[int, str] | None = None,
    min_area_m2: float = 900.0,   # ~1 pixel at 30 m; filter tiny slivers
) -> gpd.GeoDataFrame:
    """
    Vectorise a classified raster into a GeoJSON FeatureCollection.

    Parameters
    ----------
    raster_path   : classified GeoTIFF (single-band integer)
    output_path   : destination .geojson
    class_names   : optional dict mapping class IDs to string names
    min_area_m2   : polygons smaller than this are discarded

    Returns
    -------
    GeoDataFrame of vectorised features
    """
    with rasterio.open(raster_path) as src:
        data      = src.read(1).astype(np.int32)
        transform = src.transform
        crs       = src.crs
        nodata    = src.nodata or 255

    mask = (data != nodata).astype(np.uint8)
    features = []

    for geom_dict, value in shapes(data, mask=mask, transform=transform):
        geom = shape(geom_dict)
        if geom.area < min_area_m2:
            continue
        props = {"class_id": int(value)}
        if class_names:
            props["class_name"] = class_names.get(int(value), "Unknown")
        features.append({"geometry": geom, **props})

    gdf = gpd.GeoDataFrame(features, crs=crs)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(output_path, driver="GeoJSON")

    log.info(f"GeoJSON exported: {len(gdf):,} features → {output_path}")
    return gdf


# ---------------------------------------------------------------------------
# Conservation suitability raster
# ---------------------------------------------------------------------------

def save_conservation_map(
    sensitivity_map: np.ndarray,   # (H, W) float32 ESS
    lulc_map: np.ndarray,          # (H, W) uint8 land-cover classes
    reference_raster: str | Path,
    output_dir: str | Path,
    cfg: dict,
) -> None:
    """
    Produce and save a conservation suitability composite GeoTIFF.
    High sensitivity + non-urban land → highest conservation priority.

    Suitability = ESS * (1 - urban_penalty)
    """
    urban_id = 3   # Urban class
    urban_penalty = np.where(lulc_map == urban_id, 0.8, 0.0).astype(np.float32)
    suitability = np.clip(sensitivity_map - urban_penalty, 0.0, 1.0)

    out_path = Path(output_dir) / "conservation_suitability.tif"
    save_classification_raster(
        (suitability * 100).astype(np.uint8),
        reference_raster=reference_raster,
        output_path=out_path,
    )
    log.info(f"Conservation suitability map saved → {out_path}")


# ---------------------------------------------------------------------------
# CSV summary
# ---------------------------------------------------------------------------

def export_area_statistics(
    classification: np.ndarray,
    class_names: dict[int, str],
    pixel_area_m2: float,
    output_path: str | Path,
) -> pd.DataFrame:
    """
    Compute pixel counts and areas per land-cover class and export to CSV.

    Parameters
    ----------
    classification : (H, W) class map
    class_names    : mapping of class IDs to names
    pixel_area_m2  : area of one pixel in m²
    output_path    : destination CSV
    """
    rows = []
    total_valid = int(np.sum(classification != 255))

    for class_id, name in sorted(class_names.items()):
        count    = int(np.sum(classification == class_id))
        area_ha  = round(count * pixel_area_m2 / 10_000, 2)
        area_km2 = round(area_ha / 100, 4)
        pct      = round(100.0 * count / (total_valid + 1e-9), 2)
        rows.append({
            "class_id":    class_id,
            "class_name":  name,
            "pixel_count": count,
            "area_ha":     area_ha,
            "area_km2":    area_km2,
            "coverage_pct": pct,
        })

    df = pd.DataFrame(rows)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    log.info(f"Area statistics CSV saved → {output_path}")
    log.info(f"\n{df.to_string(index=False)}")
    return df
