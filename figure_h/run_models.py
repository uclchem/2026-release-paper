"""Standalone model runner for Figure H.

Runs the three standard test models (static cloud, phase-1 collapse, phase-2 hot core)
and saves them to an HDF5 file. Called by run.py as a subprocess so that it can be
invoked with either the UMIST22 venv or the KIDA24 venv.

Usage:
    python run_models.py --output data/figure_h_umist22.h5 [--no-rerun]
"""

import argparse
import logging
import sys
from pathlib import Path

import uclchem

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("figure_h_models")


def model_exists_in_file(save_file, name):
    """Return True if a model with `name` exists and can be loaded from `save_file`."""
    if not Path(save_file).exists():
        return False
    try:
        uclchem.model.load_model(file=str(save_file), name=name)
        return True
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(description="Run three standard models for Figure H")
    parser.add_argument("--output", required=True, help="Path to output HDF5 file")
    parser.add_argument(
        "--no-rerun",
        action="store_true",
        help="Skip models already present in the output file",
    )
    args = parser.parse_args()

    save_file = Path(args.output)
    save_file.parent.mkdir(parents=True, exist_ok=True)

    if args.no_rerun:
        logger.info("--no-rerun: will skip models already present in %s", save_file)

    # ------------------------------------------------------------------
    # Static cloud model (no collapse)
    # ------------------------------------------------------------------
    name = "static"
    if args.no_rerun and model_exists_in_file(save_file, name):
        logger.info("Skipping '%s' (already in %s)", name, save_file)
        static_model = uclchem.model.load_model(file=str(save_file), name=name)
    else:
        logger.info("Running '%s'...", name)
        params = {
            "endAtFinalDensity": False,
            "freefall": False,
            "initialDens": 1e4,
            "initialTemp": 10.0,
            "finalDens": 1e5,
            "finalTime": 5.0e6,
            "writeTimeStepInfo": True,
            "reltol": 1e-4,
        }
        static_model = uclchem.model.Cloud(
            param_dict=params, timepoints=5000
        )
        static_model.save_model(file=str(save_file), name=name, overwrite=True)
        logger.info("'%s' done.", name)

    # ------------------------------------------------------------------
    # Phase 1: collapsing cloud to build up initial abundances
    # ------------------------------------------------------------------
    name = "phase1"
    if args.no_rerun and model_exists_in_file(save_file, name):
        logger.info("Skipping '%s' (already in %s)", name, save_file)
        phase1_model = uclchem.model.load_model(file=str(save_file), name=name)
    else:
        logger.info("Running '%s'...", name)
        params = {
            "endAtFinalDensity": True,
            "freefall": True,
            "initialDens": 1e2,
            "initialTemp": 10.0,
            "finalDens": 1e5,
            "finalTime": 5e6,
            "writeTimeStepInfo": True,
            "reltol": 1e-4,
            "abstol_factor": 1e-6,
            "abstol_ice_factor": 1e-6,  # MUST match gas — freeze-out moves species between phases
            "abstol_min": 1e-20,
            "abstol_ice_min": 1e-25,
            "mxstep": 100_000,
        }
        phase1_model = uclchem.model.Cloud(
            param_dict=params, timepoints=5000
        )
        phase1_model.save_model(file=str(save_file), name=name, overwrite=True)
        logger.info("'%s' done.", name)

    # ------------------------------------------------------------------
    # Phase 2: prestellar core warm-up using phase-1 abundances
    # ------------------------------------------------------------------
    name = "phase2"
    if args.no_rerun and model_exists_in_file(save_file, name):
        logger.info("Skipping '%s' (already in %s)", name, save_file)
    else:
        logger.info("Running '%s'...", name)
        params = {
            "initialDens": 1e5,
            "freezeFactor": 0.0,
            "endAtFinalDensity": False,
            "freefall": False,
            "finalTime": 1e6,
            "writeTimeStepInfo": True,
            "reltol": 1e-4,
            "abstol_factor": 1e-6,
            "abstol_ice_factor": 1e-6,  # MUST match gas — freeze-out moves species between phases
            "abstol_min": 1e-20,
            "abstol_ice_min": 1e-25,
            "mxstep": 500_000,
            "runtime_conservation_tolerance": 5.0,
        }
        phase2_model = uclchem.model.PrestellarCore(
            temp_indx=3,
            max_temperature=300.0,
            param_dict=params,
            previous_model=phase1_model,
        )
        phase2_model.save_model(file=str(save_file), name=name, overwrite=True)
        logger.info("'%s' done.", name)

    logger.info("All models saved to %s", save_file)


if __name__ == "__main__":
    main()
