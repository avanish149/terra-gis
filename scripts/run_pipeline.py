"""
scripts/run_pipeline.py

End-to-end CLI orchestrator for the LULC + Ecological Sensitivity pipeline.

Usage examples
--------------
  # Full pipeline with Random Forest
  python scripts/run_pipeline.py --stage all --model rf

  # Download data only
  python scripts/run_pipeline.py --stage download

  # Train + evaluate with XGBoost
  python scripts/run_pipeline.py --stage train_eval --model xgb

  # Run inference + generate sensitivity map on processed tiles
  python scripts/run_pipeline.py --stage infer --model rf --model-path outputs/rf_model.pkl
"""
from __future__ import annotations

import sys
from pathlib import Path

import click
import numpy as np

# Add project root to path so imports work when run from any directory
sys.path.insert(0, str(Path(__file__).parents[1]))

from utils.config_loader import load_config, get_class_names
from utils.logger import get_logger

log = get_logger("run_pipeline")


# ---------------------------------------------------------------------------
# Stage helpers
# ---------------------------------------------------------------------------

def stage_download(cfg: dict) -> None:
    """Initialise GEE and export Sentinel-2 composite + auxiliary layers."""
    log.info("=== STAGE: Download ===")
    from data_pipeline.gee_retrieval import (
        init_gee, build_aoi, get_sentinel2_composite,
        get_worldcover, get_terrain_layers,
        get_protected_areas, get_distance_to_protected_areas,
        export_image_to_drive,
    )

    init_gee(cfg)
    aoi = build_aoi(cfg)

    s2   = get_sentinel2_composite(cfg, aoi)
    wc   = get_worldcover(cfg, aoi)
    dem  = get_terrain_layers(cfg, aoi)
    pa   = get_protected_areas(cfg, aoi)
    dist = get_distance_to_protected_areas(pa, aoi)

    folder = cfg["aoi"]["name"]
    export_image_to_drive(s2,   "sentinel2_composite", folder, aoi, scale=10)
    export_image_to_drive(wc,   "worldcover_labels",   folder, aoi, scale=10)
    export_image_to_drive(dem,  "srtm_terrain",         folder, aoi, scale=30)
    export_image_to_drive(dist, "dist_protected_area",  folder, aoi, scale=30)

    log.info("GEE export tasks submitted. Monitor at https://code.earthengine.google.com/tasks")


def stage_preprocess(cfg: dict) -> None:
    """Preprocess raw downloaded tiles."""
    log.info("=== STAGE: Preprocess ===")
    from data_pipeline.preprocessing import run_preprocessing_pipeline

    run_preprocessing_pipeline(
        raw_dir       = Path(cfg["project"]["output_dir"]) / "raw",
        processed_dir = "data/processed",
        cfg           = cfg,
    )


def stage_build_dataset(cfg: dict) -> tuple:
    """Build labelled tabular dataset for classical ML."""
    log.info("=== STAGE: Build Dataset ===")
    from data_pipeline.dataset_builder import (
        build_tabular_dataset, split_dataset,
        align_label_to_image, remap_worldcover,
    )
    import rasterio

    processed_dir = Path("data/processed")
    labels_dir    = Path("data/labels")
    labels_dir.mkdir(parents=True, exist_ok=True)

    # Align WorldCover labels to processed imagery
    for img_path in sorted(processed_dir.glob("*.tif")):
        raw_lbl = Path("data/raw") / ("worldcover_labels_" + img_path.name)
        if raw_lbl.exists():
            aligned_lbl = labels_dir / img_path.name
            align_label_to_image(img_path, raw_lbl, aligned_lbl)
            # Remap ESA codes to project classes
            with rasterio.open(aligned_lbl) as src:
                data    = src.read(1)
                profile = src.profile.copy()
            remapped = remap_worldcover(data)
            with rasterio.open(aligned_lbl, "w", **profile) as dst:
                dst.write(remapped, 1)

    X, y = build_tabular_dataset(processed_dir, labels_dir, cfg)
    splits = split_dataset(X, y, cfg)
    log.info("Dataset ready")
    return splits


def stage_train(model_type: str, cfg: dict, splits: tuple) -> object:
    """Train the selected model."""
    log.info(f"=== STAGE: Train ({model_type.upper()}) ===")
    X_train, X_val, X_test, y_train, y_val, y_test = splits

    if model_type == "rf":
        from models.classical_ml.random_forest_model import RandomForestModel
        model = RandomForestModel(cfg)
        model.train(X_train, y_train, X_val, y_val)
        model.save("outputs/rf_model.pkl")

    elif model_type == "xgb":
        from models.classical_ml.xgboost_model import XGBoostModel
        model = XGBoostModel(cfg)
        model.train(X_train, y_train, X_val, y_val)
        model.save("outputs/xgb_model.pkl")

    elif model_type == "unet":
        from models.deep_learning.unet import build_unet
        from models.deep_learning.trainer import UNetTrainer
        from models.deep_learning.dataset import build_dataloaders

        unet   = build_unet(cfg)
        loaders = build_dataloaders("data/patches", cfg["unet"]["batch_size"])
        trainer = UNetTrainer(unet, cfg)
        trainer.train(loaders["train"], loaders["val"])
        model = trainer

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model


def stage_evaluate(model_type: str, model, cfg: dict, splits: tuple) -> dict:
    """Evaluate on the held-out test set."""
    log.info("=== STAGE: Evaluate ===")
    from evaluation.metrics import (
        compute_metrics, plot_confusion_matrix,
        plot_per_class_metrics, save_evaluation_report,
    )

    X_train, X_val, X_test, y_train, y_val, y_test = splits
    class_names = get_class_names(cfg)

    y_pred = np.array(model.predict(X_test))
    metrics = compute_metrics(np.array(y_test), y_pred, class_names)

    out_dir = Path("outputs/reports")
    save_evaluation_report(metrics, out_dir, model_name=model_type)
    plot_confusion_matrix(
        metrics["confusion_matrix"], class_names,
        output_path=out_dir / f"{model_type}_confusion_matrix.png",
    )
    plot_per_class_metrics(
        metrics["per_class"],
        output_path=out_dir / f"{model_type}_per_class_metrics.png",
    )
    return metrics


def stage_infer_sensitivity(model_type: str, model_path: str, cfg: dict) -> None:
    """Run full inference + ecological sensitivity map generation."""
    log.info("=== STAGE: Inference + Sensitivity Map ===")
    import rasterio
    from feature_engineering.spectral_indices import stack_spectral_indices
    from evaluation.ecological_sensitivity import (
        compute_ecological_sensitivity, classify_sensitivity,
        save_sensitivity_raster, generate_sensitivity_report,
    )
    from utils.export import (
        save_classification_raster, raster_to_geojson,
        save_conservation_map, export_area_statistics,
    )

    processed_dir = Path("data/processed")
    class_names   = cfg["land_cover_classes"]

    if model_type == "rf":
        from models.classical_ml.random_forest_model import RandomForestModel
        model = RandomForestModel.load(model_path, cfg)
    elif model_type == "xgb":
        from models.classical_ml.xgboost_model import XGBoostModel
        model = XGBoostModel.load(model_path, cfg)
    else:
        raise ValueError(f"Inference currently supports rf/xgb; got {model_type}")

    for tif in sorted(processed_dir.glob("*.tif")):
        log.info(f"Inferring on {tif.name}")
        with rasterio.open(tif) as src:
            image = src.read().astype(np.float32)

        image_stack = stack_spectral_indices(image, cfg)  # (C, H, W)
        H, W = image.shape[1], image.shape[2]

        # Flatten → predict → reshape
        import pandas as pd
        feature_names = cfg["sentinel2"]["bands"] + ["NDVI", "NDWI", "NDBI", "SAVI"]
        flat = image_stack.reshape(image_stack.shape[0], -1).T
        X_inf = pd.DataFrame(flat, columns=feature_names)
        y_pred_flat = np.array(model.predict(X_inf))
        lulc_map = y_pred_flat.reshape(H, W).astype(np.uint8)

        stem = tif.stem

        # ── Save classification raster ──
        cls_out = Path("outputs/geotiff") / f"{stem}_lulc.tif"
        save_classification_raster(lulc_map, tif, cls_out, class_names)

        # ── Vectorise to GeoJSON ──
        json_out = Path("outputs/geojson") / f"{stem}_lulc.geojson"
        raster_to_geojson(cls_out, json_out, class_names)

        # ── Area statistics CSV ──
        csv_out = Path("outputs/reports") / f"{stem}_area_stats.csv"
        export_area_statistics(lulc_map, class_names, pixel_area_m2=100, output_path=csv_out)

        # ── Ecological sensitivity ──
        ndvi_band = image_stack[10]  # NDVI is index 10 (after 10 S2 bands)
        ndwi_band = image_stack[11]  # NDWI is index 11

        # Try to load auxiliary terrain data
        dem_tif = processed_dir.parent / "raw" / f"srtm_terrain_{stem}.tif"
        dist_tif = processed_dir.parent / "raw" / f"dist_protected_area_{stem}.tif"

        if dem_tif.exists() and dist_tif.exists():
            with rasterio.open(dem_tif) as src:
                elevation = src.read(1).astype(np.float32)
                slope     = src.read(3).astype(np.float32)  # band 3 = slope
            with rasterio.open(dist_tif) as src:
                dist_pa = src.read(1).astype(np.float32)

            # Resize to match LULC map
            from skimage.transform import resize
            elevation = resize(elevation, (H, W), preserve_range=True).astype(np.float32)
            slope     = resize(slope,     (H, W), preserve_range=True).astype(np.float32)
            dist_pa   = resize(dist_pa,   (H, W), preserve_range=True).astype(np.float32)
        else:
            log.warning("Terrain / PA-distance rasters not found — using placeholder zeros")
            elevation = np.zeros((H, W), dtype=np.float32)
            slope     = np.zeros((H, W), dtype=np.float32)
            dist_pa   = np.full((H, W), fill_value=25_000.0, dtype=np.float32)

        ess, layers = compute_ecological_sensitivity(
            ndvi=ndvi_band, ndwi=ndwi_band, dist_pa_metres=dist_pa,
            elevation=elevation, slope=slope, lulc_map=lulc_map, cfg=cfg,
        )
        sensitivity_class_map = classify_sensitivity(ess, cfg)

        ess_out = Path("outputs/geotiff") / f"{stem}_ecological_sensitivity.tif"
        save_sensitivity_raster(ess, tif, ess_out)

        cons_dir = Path("outputs/geotiff")
        save_conservation_map(ess, lulc_map, tif, cons_dir, cfg)

        rep_out = Path("outputs/reports") / f"{stem}_sensitivity_report.csv"
        generate_sensitivity_report(ess, sensitivity_class_map, cfg, rep_out)

    log.info("Inference + sensitivity mapping complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

@click.command()
@click.option("--config",     default="config/config.yaml", show_default=True,
              help="Path to config YAML")
@click.option("--stage",      default="all",
              type=click.Choice(["download", "preprocess", "build_dataset",
                                  "train_eval", "infer", "all"]),
              show_default=True, help="Pipeline stage to run")
@click.option("--model",      default="rf",
              type=click.Choice(["rf", "xgb", "unet"]),
              show_default=True, help="Model type")
@click.option("--model-path", default=None,
              help="Path to saved model for inference stage")
def main(config: str, stage: str, model: str, model_path: str | None) -> None:
    cfg = load_config(config)

    if stage in ("download", "all"):
        stage_download(cfg)

    if stage in ("preprocess", "all"):
        stage_preprocess(cfg)

    splits = None
    if stage in ("build_dataset", "train_eval", "all"):
        splits = stage_build_dataset(cfg)

    trained_model = None
    if stage in ("train_eval", "all"):
        if splits is None:
            splits = stage_build_dataset(cfg)
        trained_model = stage_train(model, cfg, splits)
        stage_evaluate(model, trained_model, cfg, splits)

    if stage == "infer":
        if model_path is None:
            model_path = f"outputs/{model}_model.pkl"
        stage_infer_sensitivity(model, model_path, cfg)


if __name__ == "__main__":
    main()
