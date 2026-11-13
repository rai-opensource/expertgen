"""Asset locations, independent of the current working directory."""

import os
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
ASSET_ROOT = Path(os.environ.get("EXPERTGEN_ASSET_ROOT", DATA_DIR / "assets")).expanduser().resolve()
ANYTASK_ASSETS = ASSET_ROOT / "anytask" / "assets"
