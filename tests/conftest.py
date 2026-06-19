"""tests/conftest.py — shared pytest fixtures and sys.path setup."""
import sys
from pathlib import Path

# Ensure project root is on the Python path for all tests
sys.path.insert(0, str(Path(__file__).parents[1]))
