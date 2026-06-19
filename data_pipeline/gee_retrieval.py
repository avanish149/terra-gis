"""
data_pipeline/gee_retrieval.py

Google Earth Engine data retrieval module.
Handles Sentinel-2 SR imagery, ESA WorldCover, SRTM DEM,
and WDPA protected-area boundaries.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import ee

from utils.logger import get_logger
from utils.config_loader import load_config

log = get_logger("gee_retrieval")


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def init_gee(cfg: dict) -> None:
    """Authenticate and initialise the GEE Python API."""
    gee_cfg = cfg["gee"]
    creds_path = gee_cfg.get("credentials_path", "")
    project = gee_cfg.get("project_id", "")

    if creds_path and os.path.exists(creds_path):
        credentials = ee.ServiceAccountCredentials(
            gee_cfg["service_account"], creds_path
        )
        ee.Initialize(credentials, project=project)
        log.info("GEE initialised via service account")
    else:
        ee.Authenticate()
        ee.Initialize(project=project)
        log.info("GEE initialised via interactive auth")


# ---------------------------------------------------------------------------
# Area of Interest
# ---------------------------------------------------------------------------

def build_aoi(cfg: dict) -> ee.Geometry:
    """Construct GEE geometry from config bbox."""
    bbox = cfg["aoi"]["bbox"]  # [min_lon, min_lat, max_lon, max_lat]
    geom = ee.Geometry.BBox(*bbox)
    log.info(f"AOI built: {bbox}")
    return geom


# ---------------------------------------------------------------------------
# Sentinel-2 imagery
# ---------------------------------------------------------------------------

def _mask_s2_clouds(image: ee.Image) -> ee.Image:
    """
    Apply SCL-based cloud / cloud-shadow / snow masking
    (Sentinel-2 SR L2A scene classification layer).
    """
    scl = image.select("SCL")
    # Keep: 4=Vegetation, 5=Bare soils, 6=Water, 11=Snow(ok for some uses)
    mask = (
        scl.neq(1)   # Saturated / Defective
        .And(scl.neq(2))   # Dark Area Pixels
        .And(scl.neq(3))   # Cloud Shadow
        .And(scl.neq(8))   # Cloud Medium Probability
        .And(scl.neq(9))   # Cloud High Probability
        .And(scl.neq(10))  # Thin Cirrus
    )
    return image.updateMask(mask)


def get_sentinel2_composite(cfg: dict, aoi: ee.Geometry) -> ee.Image:
    """
    Build a cloud-free Sentinel-2 SR median composite for the AOI and
    date range specified in config.

    Returns
    -------
    ee.Image
        Multi-band image with requested bands + SCL retained.
    """
    s2_cfg = cfg["sentinel2"]
    bands = s2_cfg["bands"]

    collection = (
        ee.ImageCollection(s2_cfg["collection"])
        .filterBounds(aoi)
        .filterDate(s2_cfg["start_date"], s2_cfg["end_date"])
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", s2_cfg["cloud_threshold"]))
        .map(_mask_s2_clouds)
        .select(bands + ["SCL"])
        .median()
        .clip(aoi)
    )

    log.info(
        f"S2 composite built | bands={bands} | "
        f"{s2_cfg['start_date']} → {s2_cfg['end_date']}"
    )
    return collection


# ---------------------------------------------------------------------------
# ESA WorldCover
# ---------------------------------------------------------------------------

def get_worldcover(cfg: dict, aoi: ee.Geometry) -> ee.Image:
    """Return ESA WorldCover v200 clipped to the AOI."""
    wc_cfg = cfg["auxiliary"]["worldcover"]
    image = ee.ImageCollection(wc_cfg["collection"]).first().clip(aoi)
    log.info("ESA WorldCover loaded")
    return image


# ---------------------------------------------------------------------------
# SRTM DEM + derived terrain layers
# ---------------------------------------------------------------------------

def get_terrain_layers(cfg: dict, aoi: ee.Geometry) -> ee.Image:
    """
    Load SRTM DEM and compute slope, aspect, and hillshade bands.

    Returns
    -------
    ee.Image
        Bands: elevation, slope, aspect, hillshade
    """
    srtm_cfg = cfg["auxiliary"]["srtm"]
    dem = ee.Image(srtm_cfg["collection"]).clip(aoi)
    terrain = ee.Terrain.products(dem)

    result = dem.rename("elevation").addBands(
        [
            terrain.select("slope"),
            terrain.select("aspect"),
            terrain.select("hillshade"),
        ]
    )
    log.info("SRTM terrain layers computed (elevation, slope, aspect, hillshade)")
    return result


# ---------------------------------------------------------------------------
# WDPA Protected Areas
# ---------------------------------------------------------------------------

def get_protected_areas(cfg: dict, aoi: ee.Geometry) -> ee.FeatureCollection:
    """Return WDPA protected area polygons intersecting the AOI."""
    source = cfg["auxiliary"]["protected_areas"]["source"]
    pa = ee.FeatureCollection(source).filterBounds(aoi)
    log.info("WDPA protected areas loaded")
    return pa


def get_distance_to_protected_areas(
    pa: ee.FeatureCollection, aoi: ee.Geometry, resolution: int = 30
) -> ee.Image:
    """
    Compute a continuous distance-to-nearest-protected-area raster (metres).
    """
    pa_image = pa.reduceToImage(properties=[], reducer=ee.Reducer.count()).gt(0)
    distance = (
        pa_image.unmask(0)
        .Not()
        .cumulativeCost(
            source=pa_image.unmask(0),
            maxDistance=50000,  # 50 km max search
        )
        .clip(aoi)
        .rename("dist_protected_area_m")
    )
    log.info("Distance-to-protected-areas raster computed")
    return distance


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def export_image_to_drive(
    image: ee.Image,
    description: str,
    folder: str,
    aoi: ee.Geometry,
    scale: int = 10,
    crs: str = "EPSG:4326",
) -> ee.batch.Task:
    """Start a GEE export-to-Drive task and return the task object."""
    task = ee.batch.Export.image.toDrive(
        image=image,
        description=description,
        folder=folder,
        region=aoi,
        scale=scale,
        crs=crs,
        maxPixels=1e13,
        fileFormat="GeoTIFF",
    )
    task.start()
    log.info(f"Export task started: {description} → Drive/{folder}")
    return task


def export_image_to_asset(
    image: ee.Image,
    asset_id: str,
    aoi: ee.Geometry,
    scale: int = 10,
    crs: str = "EPSG:4326",
) -> ee.batch.Task:
    """Start a GEE export-to-Asset task and return the task object."""
    task = ee.batch.Export.image.toAsset(
        image=image,
        description=asset_id.split("/")[-1],
        assetId=asset_id,
        region=aoi,
        scale=scale,
        crs=crs,
        maxPixels=1e13,
    )
    task.start()
    log.info(f"Asset export task started: {asset_id}")
    return task
