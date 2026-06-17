"""Generate data for Figure I: all six PrestellarCore (hot core) mass models.

Stage 1: cloud_freefall collapse (same precursor for all hot core models).
Stage 2: PrestellarCore with temp_indx 1–6 (1, 5, 10, 15, 25, 60 Msun).

Run with:
    python run.py [--no-rerun]
"""
import argparse
import logging
from pathlib import Path

from uclchem.model import Cloud, PrestellarCore, load_model

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

LOG_FILE = DATA_DIR / "figure_i.log"
logger = logging.getLogger("figure_i")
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

parser = argparse.ArgumentParser(description="Generate data for Figure I")
parser.add_argument("--no-rerun", action="store_true",
                    help="Skip models already saved in data/figure_i_models.h5")
args = parser.parse_args()

SAVE_FILE = DATA_DIR / "figure_i_models.h5"

# 6 mass templates: (temp_indx, label)
MASS_MODELS = [
    (1, "1msun"),
    (2, "5msun"),
    (3, "10msun"),
    (4, "15msun"),
    (5, "25msun"),
    (6, "60msun"),
]
MAX_TEMPERATURE = 300.0


def model_exists(save_file, name):
    if not save_file.exists():
        return False
    try:
        load_model(file=str(save_file), name=name)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    if args.no_rerun:
        logger.info("--no-rerun: skipping models already present in %s", SAVE_FILE)

    # ------------------------------------------------------------------ #
    # Stage 1: free-fall cloud collapse (shared precursor)
    # ------------------------------------------------------------------ #
    stage1_params = {
        "endAtFinalDensity": False,
        "freefall": True,
        "initialDens": 1e2,
        "finalDens": 1e6,
        "initialTemp": 10.0,
        "finalTime": 6.0e6,
        "rout": 0.1,
        "baseAv": 1.0,
        "writeTimestepInfo": True,
    }

    if args.no_rerun and model_exists(SAVE_FILE, "cloud_freefall"):
        logger.info("Loaded (no-rerun): cloud_freefall")
        cloud = load_model(file=str(SAVE_FILE), name="cloud_freefall")
    else:
        logger.info("Start: cloud_freefall")
        try:
            cloud = Cloud(param_dict=stage1_params, timepoints=3000)
            if getattr(cloud, "success_flag", 0) < 0:
                logger.error("Failed: cloud_freefall (flag=%s)", cloud.success_flag)
                cloud = None
            else:
                logger.info("Completed: cloud_freefall")
                cloud.save_model(file=str(SAVE_FILE), name="cloud_freefall", overwrite=True)
                logger.info("Saved: cloud_freefall")
        except Exception:
            logger.exception("Failed: cloud_freefall")
            cloud = None

    if cloud is None:
        logger.error("Cannot proceed without cloud_freefall precursor — aborting.")
        raise SystemExit(1)

    # ------------------------------------------------------------------ #
    # Stage 2: all six PrestellarCore (hot core) mass models
    # ------------------------------------------------------------------ #
    stage2_params = {
        "endAtFinalDensity": False,
        "freefall": False,
        "initialDens": 1e6,
        "finalDens": 1e6,
        "initialTemp": 10.0,
        "finalTime": 1e6,
        "rout": 0.1,
        "baseAv": 1.0,
        "freezeFactor": 0.0,
        "reltol": 1e-12,
        "abstol_factor": 1e-16,
        "abstol_min": 1e-25,
        "abstol_ice_factor": 1e-14,
        "abstol_ice_min": 1e-25,
        "writeTimestepInfo": True,
    }

    for temp_indx, model_name in MASS_MODELS:
        if args.no_rerun and model_exists(SAVE_FILE, model_name):
            logger.info("Loaded (no-rerun): %s", model_name)
            continue

        logger.info("Start: %s (temp_indx=%d, max_temp=%.0f K)", model_name, temp_indx, MAX_TEMPERATURE)
        try:
            model = PrestellarCore(
                param_dict=stage2_params,
                temp_indx=temp_indx,
                max_temperature=MAX_TEMPERATURE,
                previous_model=cloud,
                timepoints=3000,
            )
            if getattr(model, "success_flag", 0) < 0:
                logger.error("Failed: %s (flag=%s)", model_name, model.success_flag)
            else:
                logger.info("Completed: %s", model_name)
                model.save_model(file=str(SAVE_FILE), name=model_name, overwrite=True)
                logger.info("Saved: %s", model_name)
        except Exception:
            logger.exception("Failed: %s", model_name)

    logger.info("Done. Models saved to %s", SAVE_FILE)
    print("Data generation complete. Models saved to:", SAVE_FILE)
