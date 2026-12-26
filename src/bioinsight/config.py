"""Settings, read from environment variables so containers need no code changes."""

import os
from pathlib import Path

DATA_DIR = Path(os.getenv("BIOINSIGHT_DATA_DIR", "data"))
MODEL_DIR = Path(os.getenv("BIOINSIGHT_MODEL_DIR", "models"))
DATABASE_URL = os.getenv("BIOINSIGHT_DATABASE_URL", "sqlite:///bioinsight.db")
MAX_UPLOAD_MB = int(os.getenv("BIOINSIGHT_MAX_UPLOAD_MB", "200"))
RANDOM_SEED = 42
