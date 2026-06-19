# 🛰️ TERRA-GIS — AI-Powered Land Cover Classification & Ecological Sensitivity Mapping

> End-to-end ML system for Sentinel-2 satellite imagery classification, ecological sensitivity scoring, and conservation planning support.

---

## Overview

TERRA-GIS classifies land use and land cover (LULC) from Sentinel-2 multispectral imagery and generates **ecological sensitivity maps** to support conservation planning and Environmental Impact Assessment (EIA).

**Land cover classes:** Forest · Water · Agriculture · Urban · Wetlands · Barren Land · Grassland

**Ecological sensitivity factors:** Distance from protected areas · Vegetation density (NDVI) · Water proximity (NDWI) · Elevation · Slope · Habitat connectivity

---

## Project Structure

```
terra-gis/
├── config/
│   └── config.yaml              # Master configuration
├── data/
│   ├── raw/                     # Downloaded GeoTIFFs from GEE
│   ├── processed/               # Preprocessed tiles
│   └── labels/                  # Aligned WorldCover labels
├── data_pipeline/
│   ├── gee_retrieval.py         # Sentinel-2, WorldCover, SRTM, WDPA via GEE
│   ├── preprocessing.py         # Cloud masking, normalisation, resampling
│   └── dataset_builder.py       # Tabular & patch dataset construction
├── feature_engineering/
│   └── spectral_indices.py      # NDVI, NDWI, NDBI, SAVI, EVI, MNDWI
├── models/
│   ├── classical_ml/
│   │   ├── random_forest_model.py
│   │   └── xgboost_model.py
│   └── deep_learning/
│       ├── unet.py              # PyTorch U-Net semantic segmentation
│       ├── dataset.py           # Patch DataLoader with augmentation
│       └── trainer.py           # Training loop, Dice+CE loss, MLflow
├── evaluation/
│   ├── metrics.py               # OA, Kappa, F1, IoU, confusion matrix
│   └── ecological_sensitivity.py # ESS computation & sensitivity tiers
├── utils/
│   ├── logger.py                # Loguru-based structured logging
│   ├── config_loader.py         # YAML config loader with env overrides
│   └── export.py                # GeoTIFF / GeoJSON / CSV export helpers
├── scripts/
│   └── run_pipeline.py          # CLI orchestrator (Click)
├── notebooks/
│   ├── 01_data_exploration.py   # Band stats, index visualisation
│   └── 02_model_training.py     # Train RF & XGBoost, compare results
├── tests/                       # pytest test suite
├── outputs/
│   ├── geotiff/                 # Classification & sensitivity rasters
│   ├── geojson/                 # Vectorised land-cover polygons
│   └── reports/                 # CSV metrics, confusion matrices, charts
├── requirements.txt
├── setup.py
├── Makefile
└── .env.example
```

---

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/your-org/terra-gis.git
cd terra-gis
pip install -r requirements.txt
# or editable install:
pip install -e .
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env with your GEE project ID and credentials path
```

Edit `config/config.yaml` to set your AOI, date range, and model parameters.

### 3. Authenticate GEE

```bash
earthengine authenticate
# or use a service account — set GEE_CREDENTIALS_PATH in .env
```

### 4. Run the full pipeline

```bash
# Random Forest (default)
python scripts/run_pipeline.py --stage all --model rf

# XGBoost
python scripts/run_pipeline.py --stage all --model xgb

# U-Net (requires GPU recommended)
python scripts/run_pipeline.py --stage all --model unet
```

### 5. Run individual stages

```bash
# Download data from GEE only
python scripts/run_pipeline.py --stage download

# Preprocess only
python scripts/run_pipeline.py --stage preprocess

# Train + evaluate only
python scripts/run_pipeline.py --stage train_eval --model rf

# Inference + sensitivity map on existing processed tiles
python scripts/run_pipeline.py --stage infer --model rf --model-path outputs/rf_model.pkl
```

### 6. View MLflow experiments

```bash
mlflow ui --backend-store-uri mlruns --port 5000
# Open http://localhost:5000
```

---

## Frontend — TERRA-GIS Web App

The project includes `ai.html` — a standalone browser-based report generator that requires **no server**.

1. Open `ai.html` in any modern browser
2. Enter a location name and analysis focus
3. Optionally provide an Anthropic API key for AI-enhanced analysis
4. Click **Generate Report** — produces a formatted policy report with:
   - Multi-label suitability index
   - Spectral sensor data basis
   - Key thematic findings
   - Disaster & environmental risk matrix
   - Policy & zoning recommendations

---

## Models

| Model | Backend | Use case |
|-------|---------|----------|
| Random Forest | scikit-learn | Fast baseline, pixel-level tabular features |
| XGBoost | xgboost | Higher accuracy, handles class imbalance |
| U-Net | PyTorch | Spatial context, patch-based segmentation |

All models log to **MLflow**: parameters, per-class metrics, confusion matrices, and model artifacts.

---

## Outputs

| File | Description |
|------|-------------|
| `outputs/geotiff/*_lulc.tif` | Classified land-cover raster |
| `outputs/geotiff/*_ecological_sensitivity.tif` | ESS score raster (0–1) |
| `outputs/geotiff/conservation_suitability.tif` | Conservation priority map |
| `outputs/geojson/*_lulc.geojson` | Vectorised land-cover polygons |
| `outputs/reports/*_area_stats.csv` | Area per class (ha, km², %) |
| `outputs/reports/*_sensitivity_report.csv` | ESS tier breakdown |
| `outputs/reports/*_overall_metrics.csv` | OA, Kappa, F1, IoU |
| `outputs/reports/*_confusion_matrix.png` | Normalised confusion matrix |

---

## Testing

```bash
pytest tests/ -v
# With coverage:
pytest tests/ --cov=. --cov-report=term-missing
```

---

## Configuration Reference

Key sections in `config/config.yaml`:

| Section | Purpose |
|---------|---------|
| `gee` | GEE project ID and credentials |
| `aoi` | Bounding box or GeoJSON path for the study area |
| `sentinel2` | Date range, bands, cloud threshold |
| `auxiliary` | WorldCover, SRTM, WDPA sources |
| `spectral_indices` | Band assignments for each index |
| `land_cover_classes` | Class ID → name mapping |
| `training` | Train/val/test splits, patch size, samples per class |
| `random_forest` / `xgboost` / `unet` | Model hyperparameters |
| `ecological_sensitivity` | Factor weights and sensitivity tier thresholds |
| `mlflow` | Tracking URI and experiment name |

---

## Technical Stack

- **Python 3.10+**
- **GEE API** — Sentinel-2, WorldCover, SRTM, WDPA
- **Rasterio / GDAL / GeoPandas** — geospatial I/O
- **scikit-learn / XGBoost** — classical ML
- **PyTorch** — U-Net deep learning
- **MLflow** — experiment tracking
- **Dask** — parallel raster processing
- **Click** — CLI
- **Loguru** — structured logging
- **pytest** — unit testing

---

## License

MIT License — see `LICENSE` for details.
