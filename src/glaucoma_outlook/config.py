"""Project-wide paths. The data directory can be overridden with OUTLOOK_DATA_DIR."""

from __future__ import annotations

import os
from pathlib import Path

ENV_DATA_DIR = "OUTLOOK_DATA_DIR"


def default_data_dir() -> Path:
    """`$OUTLOOK_DATA_DIR` if set, otherwise `./data` relative to the working directory."""
    env = os.environ.get(ENV_DATA_DIR)
    return Path(env).expanduser().resolve() if env else (Path.cwd() / "data").resolve()
