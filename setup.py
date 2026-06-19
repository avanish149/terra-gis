from setuptools import setup, find_packages

setup(
    name="terra-gis",
    version="1.0.0",
    description="AI-Powered Satellite Image-Based LULC Classification for Ecological Sensitivity Mapping",
    packages=find_packages(exclude=["tests*", "notebooks*"]),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "pandas>=2.0",
        "scikit-learn>=1.3",
        "xgboost>=2.0",
        "torch>=2.1",
        "rasterio>=1.3",
        "geopandas>=0.14",
        "earthengine-api>=0.1.380",
        "mlflow>=2.8",
        "pyyaml>=6.0",
        "python-dotenv>=1.0",
        "loguru>=0.7",
        "click>=8.1",
        "tqdm>=4.66",
    ],
    entry_points={
        "console_scripts": [
            "terra-gis=scripts.run_pipeline:main",
        ]
    },
)
