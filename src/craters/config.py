"""Loading experiment configs and finding the data folder."""

import logging
import os
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

# Each machine keeps its data somewhere different, so the location comes
# from an environment variable instead of a path written in code.
DATA_DIR_ENV_VAR = "CRATERS_DATA_DIR"


def load_config(path: str | Path) -> dict:
    """Read a YAML experiment config into a plain dict.

    A plain dict (rather than a custom class) is easy to inspect, and easy to
    copy into a run's results folder later so every result records its settings.
    """
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # An empty file loads as None; a list at the top level is almost certainly a
    # typo. Either way the run would break later in a confusing place, so stop now.
    if not isinstance(config, dict):
        raise ValueError(f"Config {path} must contain key: value pairs at the top level")

    logger.info("Loaded config %s", path)
    return config


def get_data_dir() -> Path:
    """Return the data folder named by the CRATERS_DATA_DIR environment variable.

    Fails loudly if the variable is unset or the folder doesn't exist, because a
    wrong data path otherwise shows up much later as "file not found" deep in a run.
    """
    value = os.environ.get(DATA_DIR_ENV_VAR)
    if not value:
        raise RuntimeError(
            f"{DATA_DIR_ENV_VAR} is not set. Point it at your data folder, "
            f"e.g. in PowerShell: setx {DATA_DIR_ENV_VAR} C:\\path\\to\\craters_data "
            "(then open a new terminal). See README: 'Set up on a new machine'."
        )

    data_dir = Path(value)
    if not data_dir.is_dir():
        raise FileNotFoundError(f"{DATA_DIR_ENV_VAR} points to {data_dir}, which is not a folder")

    return data_dir
