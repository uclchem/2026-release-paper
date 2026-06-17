"""Generate data files for Figure H: KIDA24 vs UMIST22 network comparison.

Runs three standard models (static cloud, phase-1 collapse, phase-2 hot core)
twice — once with the default UMIST22 network and once with the KIDA24 network.
The KIDA24 build lives in a separate venv (.venv-kida24/) built via::

    make install-kida24

Run this script with:
    python run.py
    python run.py --no-rerun   # skip models already saved

Outputs:
    data/figure_h_umist22.h5
    data/figure_h_kida24.h5
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

LOG_FILE = DATA_DIR / "figure_h.log"
logger = logging.getLogger("figure_h")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fh = logging.FileHandler(LOG_FILE)
    fh.setLevel(logging.INFO)
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
    fh.setFormatter(fmt)
    ch.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(ch)

parser = argparse.ArgumentParser(description="Generate data for Figure H")
parser.add_argument(
    "--no-rerun",
    action="store_true",
    help="Do not re-run models already present in the output HDF5 files",
)
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).parent.parent
VENV_KIDA24 = REPO_ROOT / ".venv-kida24"
KIDA24_PYTHON = VENV_KIDA24 / "bin" / "python"
RUN_MODELS = Path(__file__).parent / "run_models.py"

UMIST22_H5 = DATA_DIR / "figure_h_umist22.h5"
KIDA24_H5 = DATA_DIR / "figure_h_kida24.h5"

# ---------------------------------------------------------------------------
# Sanity check: KIDA24 venv must exist
# ---------------------------------------------------------------------------
if not KIDA24_PYTHON.exists():
    logger.error(
        "KIDA24 venv not found at %s\n"
        "  Build it first with:  make install-kida24",
        KIDA24_PYTHON,
    )
    sys.exit(1)

extra = ["--no-rerun"] if args.no_rerun else []

# ---------------------------------------------------------------------------
# UMIST22 models — use the current Python interpreter
# ---------------------------------------------------------------------------
logger.info("=== Running UMIST22 models ===")
cmd_umist22 = [sys.executable, str(RUN_MODELS), "--output", str(UMIST22_H5)] + extra
result = subprocess.run(cmd_umist22, text=True)
if result.returncode != 0:
    logger.error("UMIST22 model run failed (exit %d)", result.returncode)
    sys.exit(result.returncode)
logger.info("UMIST22 models complete.")

# ---------------------------------------------------------------------------
# KIDA24 models — use the kida24 venv Python
# ---------------------------------------------------------------------------
logger.info("=== Running KIDA24 models ===")
cmd_kida24 = [str(KIDA24_PYTHON), str(RUN_MODELS), "--output", str(KIDA24_H5)] + extra
result = subprocess.run(cmd_kida24, text=True)
if result.returncode != 0:
    logger.error("KIDA24 model run failed (exit %d)", result.returncode)
    sys.exit(result.returncode)
logger.info("KIDA24 models complete.")

logger.info("All done. Data written to %s and %s", UMIST22_H5, KIDA24_H5)
