# %% [markdown]
# # 01 – Data Exploration & Visualisation
# Sentinel-2 composite + spectral index analysis for the AOI

# %%
import sys; sys.path.insert(0, "..")
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import rasterio
from pathlib import Path

from utils.config_loader import load_config
from feature_engineering.spectral_indices import (
    compute_ndvi, compute_ndwi, compute_ndbi, compute_savi, stack_spectral_indices
)

cfg = load_config("../config/config.yaml")
print("Config loaded:", cfg["project"]["name"])

# %%
# --- Load a sample tile -------------------------------------------------------
SAMPLE_TILE = Path("../data/processed").glob("*.tif").__next__()

with rasterio.open(SAMPLE_TILE) as src:
    image = src.read().astype(np.float32)
    meta  = src.profile
    transform = src.transform

print(f"Tile: {SAMPLE_TILE.name} | Shape: {image.shape} | CRS: {meta['crs']}")

# %%
# --- True-colour RGB preview --------------------------------------------------
# Sentinel-2 bands: B4=Red(idx2), B3=Green(idx1), B2=Blue(idx0)
def to_display(band: np.ndarray, p: float = 2.0) -> np.ndarray:
    lo, hi = np.nanpercentile(band, p), np.nanpercentile(band, 100 - p)
    return np.clip((band - lo) / (hi - lo + 1e-9), 0, 1)

rgb = np.stack([
    to_display(image[2]),   # Red
    to_display(image[1]),   # Green
    to_display(image[0]),   # Blue
], axis=-1)

plt.figure(figsize=(8, 8))
plt.imshow(rgb)
plt.title("Sentinel-2 True Colour RGB")
plt.axis("off")
plt.tight_layout()
plt.show()

# %%
# --- Spectral indices ---------------------------------------------------------
ndvi = compute_ndvi(image)
ndwi = compute_ndwi(image)
ndbi = compute_ndbi(image)
savi = compute_savi(image)

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
idx_data = [
    (ndvi, "NDVI", "RdYlGn"),
    (ndwi, "NDWI", "Blues"),
    (ndbi, "NDBI", "RdBu_r"),
    (savi, "SAVI", "YlGn"),
]
for ax, (arr, title, cmap) in zip(axes.ravel(), idx_data):
    im = ax.imshow(arr, cmap=cmap, vmin=-1, vmax=1)
    ax.set_title(title, fontsize=14)
    ax.axis("off")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

plt.suptitle("Spectral Indices", fontsize=16)
plt.tight_layout()
plt.show()

# %%
# --- Band statistics table ----------------------------------------------------
import pandas as pd

band_names = cfg["sentinel2"]["bands"] + ["NDVI", "NDWI", "NDBI", "SAVI"]
stacked    = stack_spectral_indices(image, cfg)

stats = []
for i, name in enumerate(band_names):
    b = stacked[i]
    stats.append({
        "band":  name,
        "mean":  round(float(np.nanmean(b)), 4),
        "std":   round(float(np.nanstd(b)),  4),
        "min":   round(float(np.nanmin(b)),  4),
        "max":   round(float(np.nanmax(b)),  4),
        "p2":    round(float(np.nanpercentile(b, 2)),  4),
        "p98":   round(float(np.nanpercentile(b, 98)), 4),
    })

stats_df = pd.DataFrame(stats)
print(stats_df.to_string(index=False))
