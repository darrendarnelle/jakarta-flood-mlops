import sys
from pathlib import Path

# src/ scripts import siblings as top-level modules (e.g. `from mlflow_config import ...`),
# because they are normally run as `python src/<script>.py`.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
