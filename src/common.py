"""Configuration, paths and risk segments shared by training and serving."""
import sys
from pathlib import Path

import yaml

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent

# The saved pipeline refers to the module name `features`, so src/ must be importable.
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def load_config():
    with open(SRC_DIR / "config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve(path):
    """Resolve a path from config.yaml against the repository root."""
    return ROOT_DIR / path


def risk_segment(probability):
    if probability < 0.3:
        return "Low Risk"
    if probability < 0.6:
        return "Medium Risk"
    if probability < 0.8:
        return "High Risk"
    return "Very High Risk"
