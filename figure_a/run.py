"""Generate the data files for Figure A using the adapter OO-style interface.

Run this script with:
    python run.py

Outputs are written to `data/` as CSV files.
"""
import logging
from pathlib import Path

from uclchem.model import Cloud, Collapse, CShock, JShock, PrestellarCore, load_model

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Logging setup: one-line start and success/failure messages; full tracebacks go to log file
LOG_FILE = DATA_DIR / "figure_a.log"
logger = logging.getLogger("figure_a")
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

# HOTCORE (stage 1: collapse/cloud; stage 2: hot core)
import argparse

parser = argparse.ArgumentParser(description="Generate data for Figure A")
parser.add_argument('--no-rerun', action='store_true', help='Do not re-run models already present in data/figure_a_models.h5')
args = parser.parse_args()

# Models file used for persistence
save_file = DATA_DIR / "figure_a_models.h5"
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

if __name__ == "__main__":

    param_dict = { 
        "endAtFinalDensity": False,
        "freefall": True,
        "initialDens": 1e2,
        "finalDens": 1e6,
        "initialTemp": 10.0,
        "finalTime": 6.0e6,
        "rout": 0.1,
        "baseAv": 1.0,
        "writeTimestepInfo": True
    }

    # Stage 1: Cloud in freefall (this is the "freefall collapse" you requested)
    param_dict = dict(param_dict)
    param_dict["freefall"] = True
    if args.no_rerun and model_exists_in_file(save_file, "cloud_freefall"):
        logger.info("Loaded (no-rerun): cloud_freefall")
        try:
            cloud_freefall = load_model(file=str(save_file), name="cloud_freefall")
        except Exception:
            logger.exception("Failed to load cloud_freefall from file; will attempt to re-run")
            cloud_freefall = None
    else:
        logger.info("Start: cloud_freefall")
        try:
            cloud_freefall = Cloud(param_dict=param_dict, timepoints=3000)
            if getattr(cloud_freefall, "success_flag", 0) < 0:
                logger.error(f"Failed: cloud_freefall (flag={cloud_freefall.success_flag})")
                logger.warning("Warning: cloud_freefall failed and will be skipped. Please resolve before re-running full suite. See data/figure_a.log for details.")
            else:
                logger.info("Completed: cloud_freefall")
                # Persist this result immediately so --no-rerun can detect it later
                try:
                    cloud_freefall.save_model(file=str(save_file), name="cloud_freefall", overwrite=True)
                    logger.info("Saved: cloud_freefall")
                except Exception:
                    logger.exception("Failed to save model cloud_freefall")
        except Exception:
            logger.exception("Failed: cloud_freefall")
            logger.warning("Warning: cloud_freefall encountered an exception and will be skipped. See data/figure_a.log for traceback.")
            cloud_freefall = None

    # Stage 2: Prestellar core (formerly HotCore) initialized from freefall result
    param_dict2 = dict(param_dict)
    param_dict2["initialDens"] = 1e6
    param_dict2["finalTime"] = 1e6
    param_dict2["freefall"] = False
    param_dict2["freezeFactor"] = 0.0
    # Tighter tolerances needed: hot-core chemistry is very stiff (rapid thermal
    # desorption + warm-gas reactions from ices built up in stage 1).
    param_dict2["reltol"] = 1e-16
    param_dict2["abstol_factor"] = 1e-15
    param_dict2["abstol_min"] = 1e-25
    param_dict2["abstol_ice_factor"] = 1e-15
    param_dict2["abstol_ice_min"] = 1e-25
    if args.no_rerun and model_exists_in_file(save_file, "prestellar_core"):
        logger.info("Loaded (no-rerun): prestellar_core")
        try:
            prestellar = load_model(file=str(save_file), name="prestellar_core")
        except Exception:
            logger.exception("Failed to load prestellar_core from file; will attempt to re-run")
            prestellar = None
    else:
        logger.info("Start: prestellar_core")
        try:
            prestellar = PrestellarCore(param_dict=param_dict2, temp_indx=3, max_temperature=300.0, previous_model=cloud_freefall)
            if getattr(prestellar, "success_flag", 0) < 0:
                logger.error(f"Failed: prestellar_core (flag={prestellar.success_flag})")
                logger.warning("Warning: prestellar_core failed and will be skipped. Please resolve before re-running full suite. See data/figure_a.log for details.")
            else:
                logger.info("Completed: prestellar_core")
                try:
                    prestellar.save_model(file=str(save_file), name="prestellar_core", overwrite=True)
                    logger.info("Saved: prestellar_core")
                except Exception:
                    logger.exception("Failed to save model prestellar_core")
        except Exception:
            logger.exception("Failed: prestellar_core")
            logger.warning("Warning: prestellar_core encountered an exception and will be skipped. See data/figure_a.log for traceback.")
            prestellar = None

    # Save models to a single models file using save_model API
    # If the user requested --no-rerun we keep the file and don't remove it so existing
    # models can be detected and skipped.
    save_file = DATA_DIR / "figure_a_models.h5"
    if not args.no_rerun and save_file.exists():
        save_file.unlink()

    for name, model_obj in [("cloud_freefall", cloud_freefall), ("prestellar_core", prestellar)]:
        if model_obj is None:
            logger.error(f"Skipped save (no object): {name}")
            logger.warning(f"Warning: skipped saving {name} because the model object is missing. Check earlier log entries in data/figure_a.log for failure details.")
            continue
        logger.info(f"Start: save {name}")
        try:
            model_obj.save_model(file=str(save_file), name=name, overwrite=True)
            logger.info(f"Saved: {name}")
        except Exception:
            logger.exception(f"Failed to save model {name}")
            logger.warning(f"Warning: failed to save model {name}. See data/figure_a.log for details.")
            # continue with other models


    # CSHOCK
    param_dict = {
        "endAtFinalDensity": False,
        "freefall": True,
        "initialDens": 1e2,
        "finalDens": 1e4,
        "initialTemp": 10.0,
        "finalTime": 6.0e6,
        "rout": 0.01,
        "baseAv": 1.0,    
        "reltol": 1e-08,
        "abstol_factor": 1e-14,
        "abstol_min": 1e-25,
        "abstol_ice_factor": 1e-10,
        "abstol_ice_min": 1e-20,
    }

    if args.no_rerun and model_exists_in_file(save_file, "shock_start"):
        logger.info("Loaded (no-rerun): shock_start")
        try:
            pre_cshock = load_model(file=str(save_file), name="shock_start")
            df_stage1_physics, df_stage1_chemistry = pre_cshock.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed to load shock_start from file; will attempt to re-run")
            pre_cshock = None
    else:
        logger.info("Start: shock_start")
        try:
            pre_cshock = Cloud(param_dict=param_dict, timepoints=2000)
            if getattr(pre_cshock, "success_flag", 0) < 0:
                logger.error(f"Failed: shock_start (flag={pre_cshock.success_flag})")
                logger.warning("Warning: shock_start failed and will be skipped. See data/figure_a.log for details.")
            else:
                logger.info("Completed: shock_start")
                try:
                    pre_cshock.save_model(file=str(save_file), name="shock_start", overwrite=True)
                    logger.info("Saved: shock_start")
                except Exception:
                    logger.exception("Failed to save model shock_start")
            df_stage1_physics, df_stage1_chemistry = pre_cshock.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed: shock_start")
            logger.warning("Warning: shock_start encountered an exception and will be skipped. See data/figure_a.log for traceback.")
            pre_cshock = None

    param_dict2 = dict(param_dict)
    param_dict2["initialDens"] = 1e4
    param_dict2["freefall"] = False
    param_dict2["finalTime"] = 1e6

    if args.no_rerun and model_exists_in_file(save_file, "cshock"):
        logger.info("Loaded (no-rerun): cshock")
        try:
            cshock = load_model(file=str(save_file), name="cshock")
            df_cshock_physics, df_cshock_chemistry = cshock.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed to load cshock from file; will attempt to re-run")
            cshock = None
    else:
        logger.info("Start: cshock")
        try:
            cshock = CShock(shock_vel=40, param_dict=param_dict2, previous_model=pre_cshock, timepoints=3000)
            if getattr(cshock, "success_flag", 0) < 0:
                logger.error(f"Failed: cshock (flag={cshock.success_flag})")
                logger.warning("Warning: cshock failed and will be skipped. See data/figure_a.log for details.")
            else:
                logger.info("Completed: cshock")
                try:
                    cshock.save_model(file=str(save_file), name="cshock", overwrite=True)
                    logger.info("Saved: cshock")
                except Exception:
                    logger.exception("Failed to save model cshock")
            df_cshock_physics, df_cshock_chemistry = cshock.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed: cshock")
            logger.warning("Warning: cshock encountered an exception and will be skipped. See data/figure_a.log for traceback.")
            cshock = None

    # Save cshock models to file
    for name, model_obj in [("shock_start", pre_cshock), ("cshock", cshock)]:
        if model_obj is None:
            logger.error(f"Skipped save (no object): {name}")
            logger.warning(f"Warning: skipped saving {name} because the model object is missing. Check earlier log entries in data/figure_a.log for failure details.")
            continue
        logger.info(f"Start: save {name}")
        try:
            model_obj.save_model(file=str(save_file), name=name, overwrite=True)
            logger.info(f"Saved: {name}")
        except Exception:
            logger.exception(f"Failed to save model {name}")
            logger.warning(f"Warning: failed to save model {name}. See data/figure_a.log for details.")

    # JSHOCK
    param_dict["reltol"] = 1e-12
    shock_vel = 10.0

    if args.no_rerun and model_exists_in_file(save_file, "shock_start_j"):
        logger.info("Loaded (no-rerun): shock_start_j")
        try:
            pre_jshock = load_model(file=str(save_file), name="shock_start_j")
            df_stage1_physics, df_stage1_chemistry = pre_jshock.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed to load shock_start_j from file; will attempt to re-run")
            pre_jshock = Cloud(param_dict=param_dict, timepoints=2000)
            df_stage1_physics, df_stage1_chemistry = pre_jshock.get_dataframes(point=0, joined=False)
    else:
        pre_jshock = Cloud(param_dict=param_dict, timepoints=2000)
        df_stage1_physics, df_stage1_chemistry = pre_jshock.get_dataframes(point=0, joined=False)

    # Attempt to skip jshock itself if present
    if args.no_rerun and model_exists_in_file(save_file, "jshock"):
        logger.info("Loaded (no-rerun): jshock")
        try:
            jshock = load_model(file=str(save_file), name="jshock")
            df_jshock_physics, df_jshock_chemistry = jshock.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed to load jshock from file; will attempt to re-run")
            jshock = JShock(shock_vel=shock_vel, param_dict=param_dict, previous_model=pre_jshock, timepoints=5000)
            df_jshock_physics, df_jshock_chemistry = jshock.get_dataframes(point=0, joined=False)
    else:
        jshock = JShock(shock_vel=shock_vel, param_dict=param_dict, previous_model=pre_jshock, timepoints=5000)
        df_jshock_physics, df_jshock_chemistry = jshock.get_dataframes(point=0, joined=False)

    # Persist shock_start_j and jshock when newly created
    try:
        if not model_exists_in_file(save_file, "shock_start_j"):
            pre_jshock.save_model(file=str(save_file), name="shock_start_j", overwrite=True)
            logger.info("Saved: shock_start_j")
    except Exception:
        logger.exception("Failed to save model shock_start_j")

    try:
        if not model_exists_in_file(save_file, "jshock"):
            jshock.save_model(file=str(save_file), name="jshock", overwrite=True)
            logger.info("Saved: jshock")
    except Exception:
        logger.exception("Failed to save model jshock")

    # Save jshock models
    for name, model_obj in [("shock_start_j", pre_jshock), ("jshock", jshock)]:
        if model_obj is None:
            logger.error(f"Skipped save (no object): {name}")
            continue
        logger.info(f"Start: save {name}")
        try:
            model_obj.save_model(file=str(save_file), name=name, overwrite=True)
            logger.info(f"Saved: {name}")
        except Exception:
            logger.exception(f"Failed to save model {name}")
            # continue

    # COLLAPSE-BASED MODELS (explicit Collapse class usage)
    param_dict = {
        "endAtFinalDensity": True,
        # "initialDens": 1e2,
        # "finalDens": 1e6,
        "initialTemp": 10.0,
        # "finalTime": 6.0e6,
        "rout": 0.005,
        "baseAv": 1.0,
    }

    # be1
    if args.no_rerun and model_exists_in_file(save_file, "be1"):
        logger.info("Loaded (no-rerun): be1")
        try:
            be1 = load_model(file=str(save_file), name="be1")
            df_be1_physics, df_be1_chemistry = be1.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed to load be1 from file; will attempt to re-run")
            be1 = Collapse(collapse="BE1.1", param_dict=param_dict, timepoints=3000)
            df_be1_physics, df_be1_chemistry = be1.get_dataframes(point=0, joined=False)
    else:
        logger.info("Start: be1 (Collapse BE1.1)")
        try:
            be1 = Collapse(collapse="BE1.1", param_dict=param_dict, timepoints=3000)
            if getattr(be1, "success_flag", 0) < 0:
                logger.error(f"Failed: be1 (flag={be1.success_flag})")
            else:
                logger.info("Completed: be1")
                try:
                    be1.save_model(file=str(save_file), name="be1", overwrite=True)
                    logger.info("Saved: be1")
                except Exception:
                    logger.exception("Failed to save model be1")
            df_be1_physics, df_be1_chemistry = be1.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed: be1")
            be1 = None

    # be4
    if args.no_rerun and model_exists_in_file(save_file, "be4"):
        logger.info("Loaded (no-rerun): be4")
        try:
            be4 = load_model(file=str(save_file), name="be4")
            df_be4_physics, df_be4_chemistry = be4.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed to load be4 from file; will attempt to re-run")
            be4 = Collapse(collapse="BE4", param_dict=param_dict, timepoints=3000)
            df_be4_physics, df_be4_chemistry = be4.get_dataframes(point=0, joined=False)
    else:
        logger.info("Start: be4 (Collapse BE4)")
        try:
            be4 = Collapse(collapse="BE4", param_dict=param_dict, timepoints=3000)
            if getattr(be4, "success_flag", 0) < 0:
                logger.error(f"Failed: be4 (flag={be4.success_flag})")
            else:
                logger.info("Completed: be4")
                try:
                    be4.save_model(file=str(save_file), name="be4", overwrite=True)
                    logger.info("Saved: be4")
                except Exception:
                    logger.exception("Failed to save model be4")
            df_be4_physics, df_be4_chemistry = be4.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed: be4")
            be4 = None

    # ambipolar
    if args.no_rerun and model_exists_in_file(save_file, "ambipolar"):
        logger.info("Loaded (no-rerun): ambipolar")
        try:
            ambipolar = load_model(file=str(save_file), name="ambipolar")
            df_ambipolar_physics, df_ambipolar_chemistry = ambipolar.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed to load ambipolar from file; will attempt to re-run")
            ambipolar = Collapse(collapse="ambipolar", param_dict=param_dict, timepoints=10000)
            df_ambipolar_physics, df_ambipolar_chemistry = ambipolar.get_dataframes(point=0, joined=False)
    else:
        logger.info("Start: ambipolar (Collapse)")
        try:
            ambipolar = Collapse(collapse="ambipolar", param_dict=param_dict, timepoints=10000)
            if getattr(ambipolar, "success_flag", 0) < 0:
                logger.error(f"Failed: ambipolar (flag={ambipolar.success_flag})")
            else:
                logger.info("Completed: ambipolar")
                try:
                    ambipolar.save_model(file=str(save_file), name="ambipolar", overwrite=True)
                    logger.info("Saved: ambipolar")
                except Exception:
                    logger.exception("Failed to save model ambipolar")
            df_ambipolar_physics, df_ambipolar_chemistry = ambipolar.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed: ambipolar")
            ambipolar = None

    param_dict2 = dict(param_dict)
    # param_dict2["initialDens"] = 300
    # param_dict2["finalTime"] = 1.3e6
    if args.no_rerun and model_exists_in_file(save_file, "filament"):
        logger.info("Loaded (no-rerun): filament")
        try:
            filament = load_model(file=str(save_file), name="filament")
            df_filament_physics, df_filament_chemistry = filament.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed to load filament from file; will attempt to re-run")
            filament = Collapse(collapse="filament", param_dict=param_dict2, timepoints=3000)
            df_filament_physics, df_filament_chemistry = filament.get_dataframes(point=0, joined=False)
    else:
        logger.info("Start: filament (Collapse)")
        try:
            filament = Collapse(collapse="filament", param_dict=param_dict2, timepoints=3000)
            if getattr(filament, "success_flag", 0) < 0:
                logger.error(f"Failed: filament (flag={filament.success_flag})")
            else:
                logger.info("Completed: filament")
                try:
                    filament.save_model(file=str(save_file), name="filament", overwrite=True)
                    logger.info("Saved: filament")
                except Exception:
                    logger.exception("Failed to save model filament")
            df_filament_physics, df_filament_chemistry = filament.get_dataframes(point=0, joined=False)
        except Exception:
            logger.exception("Failed: filament")
            filament = None

    # Save collapse-based models to file (BE1.1, BE4, ambipolar, filament)
    for name, model_obj in [("be1", be1), ("be4", be4), ("ambipolar", ambipolar), ("filament", filament)]:
        if model_obj is None:
            logger.error(f"Skipped save (no object): {name}")
            logger.warning(f"Warning: skipped saving {name} because the model object is missing. Check earlier log entries in data/figure_a.log for failure details.")
            continue
        logger.info(f"Start: save {name}")
        try:
            model_obj.save_model(file=str(save_file), name=name, overwrite=True)
            logger.info(f"Saved: {name}")
        except Exception:
            logger.exception(f"Failed to save model {name}")
            logger.warning(f"Warning: failed to save model {name}. See data/figure_a.log for details.")

    print("Data generation complete. Models saved to:")
    print(" -", save_file)
    print("You can load models later with `uclchem.model.load_model(file=..., name=...)` for plotting or analysis.")
