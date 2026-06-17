"""Generate data files for Figure C: H2 diffusion barrier comparison.

This script demonstrates the effect of diffusion barrier choices on ice chemistry.
Five Cloud simulations (freefall=False) are run, varying the diffusion-to-binding
ratio (α), H2 formation treatment, and H2 desorption.

Run this script with:
    python run.py

Outputs are written to `data/` as HDF5 files.
"""
import argparse
import logging
from pathlib import Path

import numpy as np

from uclchem.model import Cloud, load_model

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Logging setup: one-line start and success/failure messages; full tracebacks go to log file
LOG_FILE = DATA_DIR / "figure_c.log"
logger = logging.getLogger("figure_c")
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

parser = argparse.ArgumentParser(description="Generate data for Figure C")
parser.add_argument('--no-rerun', action='store_true', help='Do not re-run models already present in data/figure_c_models.h5')
parser.add_argument('--debug', action='store_true', help='Enable DEBUG logging')
args = parser.parse_args()

if args.debug:
    logger.setLevel(logging.DEBUG)
    for h in logger.handlers:
        h.setLevel(logging.DEBUG)

# Models file used for persistence
save_file = DATA_DIR / "figure_c_models.h5"
if args.no_rerun:
    logger.info("--no-rerun: will skip models already present in %s", save_file)


def model_exists_in_file(save_file, name):
    """Return True if a model with `name` exists and can be loaded from `save_file`.
    Uses uclchem.model.load_model and treats any exception as 'not present'.
    """
    if not save_file.exists():
        return False
    try:
        load_model(file=str(save_file), name=name)
        return True
    except Exception:
        return False



def run_or_load(var_name, hdf5_name, param_dict, timepoints=10000):
    """Run a Cloud model or load from disk if --no-rerun is set.

    Args:
        var_name:   Human-readable label for log messages (e.g. "freefall_standard").
        hdf5_name:  Key used in the HDF5 save file (e.g. "model_10K_alpha_05").
        param_dict: Parameter dict passed to Cloud().
        timepoints: Number of time points passed to Cloud() (default 10000).

    Returns the model on success, or the failed model object if success_flag < 0.
    Exceptions from Cloud(), load_model(), or save_model() propagate to the caller.
    """
    if args.no_rerun and model_exists_in_file(save_file, hdf5_name):
        logger.info("Loaded (no-rerun): %s", hdf5_name)
        return load_model(file=str(save_file), name=hdf5_name)

    logger.info("Start: %s", var_name)
    model = Cloud(param_dict=param_dict, timepoints=timepoints)

    if getattr(model, "success_flag", 0) < 0:
        logger.error("Failed: %s (flag=%d)", var_name, model.success_flag)
        return model

    logger.info("Completed: %s", var_name)
    model.save_model(file=str(save_file), name=hdf5_name, overwrite=True)
    logger.info("Saved: %s", hdf5_name)
    return model


# Base parameters shared by all models
PARAM_DICT_BASE = {
    "endAtFinalDensity": False,
    "freefall": False,
    "initialDens": 1e4,
    "initialTemp": 10.0,
    "finalTime": 1e7,
    "rout": 0.1,
    # "baseAv": 8.0,
    "reltol": 1e-06,
    "abstol_factor": 1e-12,
    "abstol_min": 1e-20,
    "writeTimestepInfo": True,
}
if __name__ == "__main__":

    # Models 1–3: vary diffToBindRatio (α) with BE(#H)=650 K, T=10 K
    # ─────────────────────────────────────────────────────────────────────────────
    # diffToBindRatio sets E_diff = α * E_bind for all ice species.
    # For #H (BE=650 K): α=0.25→162.5 K, α=0.5→325 K, α=0.75→487.5 K.
    #
    # α=0.75 is UCLCHEM's default (see constants.py: difftobindratio=0.75) and is
    # used as the reference/baseline model throughout figure_c.
    #
    # diffToBindRatio is passed via param_dict and correctly serialized into the
    # subprocess that Cloud() spawns (run_type="managed" uses mp.spawn). In the
    # subprocess, chemistry.f90 sets HdiffusionBarrier = diffToBindRatio * BE(#H)
    # since HdiffusionBarrier starts at its default -1.0.

    freefall_alpha025 = run_or_load(
        "alpha025", "model_10K_alpha_025",
        {**PARAM_DICT_BASE, "diffToBindRatio": 0.25},
    )

    freefall_alpha05 = run_or_load(
        "alpha05", "model_10K_alpha_05",
        {**PARAM_DICT_BASE, "diffToBindRatio": 0.5},
    )

    freefall_alpha075 = run_or_load(
        "alpha075", "model_10K_alpha_075",
        {**PARAM_DICT_BASE, "diffToBindRatio": 0.75},
    )

    # Model 4: parameterizeH2Form=1 (always on), T=10 K
    # ─────────────────────────────────────────────────────────────────────────────
    # Default is parameterizeH2Form=2 (explicit LH/ER below maxGrainTemp,
    # parameterized above). Setting to 1 forces the parameterized H2 formation
    # rate at all temperatures.

    freefall_h2form_param = run_or_load(
        "freefall_h2form_param", "model_10K_H2FormParam1",
        {**PARAM_DICT_BASE, "diffToBindRatio": 0.75, "parameterizeH2Form": 1},
    )

    # Model 6: h2desorb=True, T=10 K
    # ─────────────────────────────────────────────────────────────────────────────
    # Default is h2desorb=False. Turning it on enables non-thermal desorption
    # of ice species triggered by H2 formation on grain surfaces.

    freefall_h2desorb = run_or_load(
        "freefall_h2desorb", "model_10K_H2Desorb",
        {**PARAM_DICT_BASE, "diffToBindRatio": 0.75, "h2desorb": True},
    )
