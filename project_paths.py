from pathlib import Path
import os

PROJECT_ROOT = Path(_file_).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
CONFIG_PATH = PROJECT_ROOT / "config" / "settings.toml"