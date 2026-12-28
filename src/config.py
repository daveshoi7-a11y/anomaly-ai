"""Load the project configuration from ``configs/config.yaml``."""

from pathlib import Path
from typing import Any

import yaml

# תיקיית הפרויקט הראשית ומיקום קובץ ההגדרות
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "config.yaml"


# קורא את config.yaml ומחזיר מילון של הגדרות
def load_config(path: Path | None = None) -> dict[str, Any]:
    """Read the YAML config file and return it as a dictionary.

    Args:
        path: Config file to read. Defaults to ``configs/config.yaml``.

    Returns:
        The parsed configuration (empty dict if the file is empty).
    """
    config_path = path or DEFAULT_CONFIG_PATH
    with config_path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}
