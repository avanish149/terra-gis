import sys

def check_import(pkg_name):
    try:
        __import__(pkg_name)
        print(f"[OK] {pkg_name} imported successfully")
    except Exception as e:
        print(f"[FAIL] Failed to import {pkg_name}: {e}")

packages = [
    "rasterio",
    "geopandas",
    "torch",
    "sklearn",
    "xgboost",
    "mlflow",
]

for pkg in packages:
    check_import(pkg)

print("Python version:", sys.version)
