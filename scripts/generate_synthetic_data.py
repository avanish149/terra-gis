# scripts/generate_synthetic_data.py
"""Generate synthetic Sentinel‑2‑like tiles and matching land‑cover labels.

Creates three tiles under `data/processed/` and label masks under `data/labels/`.
Each tile:
- 10 bands, 512×512 pixels, float32
- CRS EPSG:32643
- Simple affine transform (10 m pixel size)
Label masks:
- Single band, uint8, values 0‑6 (7 classes)
"""
import os
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.crs import CRS

def main():
    # Directories
    processed_dir = os.path.join('data', 'processed')
    labels_dir = os.path.join('data', 'labels')
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(labels_dir, exist_ok=True)

    # Common raster metadata
    width, height = 512, 512
    pixel_size = 10  # 10 m resolution
    # Arbitrary origin (easting, northing)
    origin_x, origin_y = 500_000, 1_000_000
    transform = from_origin(origin_x, origin_y, pixel_size, pixel_size)
    crs = CRS.from_epsg(32643)

    for idx in range(1, 4):
        # Synthetic Sentinel‑2 data: 10 bands of random float32 values
        data = np.random.rand(10, height, width).astype('float32')
        tile_path = os.path.join(processed_dir, f'sample_tile_{idx:02d}.tif')
        with rasterio.open(
            tile_path,
            'w',
            driver='GTiff',
            height=height,
            width=width,
            count=10,
            dtype='float32',
            crs=crs,
            transform=transform,
        ) as dst:
            for b in range(10):
                dst.write(data[b], b + 1)
        # Label mask: integer class 0‑6
        labels = np.random.randint(0, 7, size=(height, width), dtype='uint8')
        label_path = os.path.join(labels_dir, f'sample_tile_{idx:02d}.tif')
        with rasterio.open(
            label_path,
            'w',
            driver='GTiff',
            height=height,
            width=width,
            count=1,
            dtype='uint8',
            crs=crs,
            transform=transform,
        ) as dst:
            dst.write(labels, 1)
        print(f'Created {tile_path} and {label_path}')

if __name__ == '__main__':
    main()
