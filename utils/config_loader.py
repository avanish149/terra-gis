"""
utils/config_loader.py
Loads and validates the central YAML configuration.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

_DEFAULT_CONFIG = Path(__file__).parents[1] / "config" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """
    Parse the project YAML config and apply any environment-variable overrides.

    Parameters
    ----------
    path : str or Path, optional
        Explicit path to a config file.  Defaults to ``config/config.yaml``
        relative to the project root.

    Returns
    -------
    dict
        Nested configuration dictionary.
    """
    config_path = Path(path) if path else _DEFAULT_CONFIG
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as fh:
        cfg: dict = yaml.safe_load(fh)

    # Environment-variable overrides -----------------------------------------
    # GEE credentials
    if gee_proj := os.getenv("GEE_PROJECT_ID"):
        cfg["gee"]["project_id"] = gee_proj
    if gee_creds := os.getenv("GEE_CREDENTIALS_PATH"):
        cfg["gee"]["credentials_path"] = gee_creds

    # MLflow tracking URI
    if mlflow_uri := os.getenv("MLFLOW_TRACKING_URI"):
        cfg["mlflow"]["tracking_uri"] = mlflow_uri

    return cfg


def get_class_names(cfg: dict) -> list[str]:
    """Return ordered list of land-cover class names from config."""
    classes = cfg["land_cover_classes"]
    return [classes[k] for k in sorted(classes.keys())]
