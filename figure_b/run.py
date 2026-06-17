"""Generate benchmark data for Figure B: coolant toggle comparison.

Runs parameter sweeps for TWO scenarios using HeatingSettings coolant toggle:
  - scenario_7:  Only the original 7 coolants enabled
  - scenario_35: All 35 superset coolants enabled

Uses UCLCHEM's GridModels class to handle parallelization and HDF5 output.
Coolants are reconfigured via HeatingSettings between scenarios.

IMPORTANT: UCLCHEM must be pre-built with the superset (scenario3) network
via makerates. The toggle then selectively disables coolants at runtime.

Usage:
    python run.py                  # Full sweep, both scenarios
    python run.py --test-run       # Quick test (small grid per scenario)
    python run.py --scenario 7     # Run only the 7-coolant scenario
    python run.py --scenario 35    # Run only the 35-coolant scenario
    python run.py --max-workers 4  # Use 4 parallel workers (default: 96)

Outputs:
    data/scenario_7/   - Individual HDF5 files (model_0.h5, model_1.h5, ...) for 7-coolant run
    data/scenario_35/  - Individual HDF5 files for 35-coolant run
"""

import argparse
import logging
import os
import tracemalloc
from pathlib import Path

import uclchem

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

console_handler = logging.StreamHandler()
console_handler.setLevel(logging.WARNING)
console_fmt = logging.Formatter("[%(levelname)s] %(message)s")
console_handler.setFormatter(console_fmt)
logger.addHandler(console_handler)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------
ORIGINAL_7_COOLANTS = ["H", "C+", "O", "C", "CO", "p-H2", "o-H2"]

SUPERSET_COOLANTS = [
    "H", "C", "C+", "C3H2", "CH+", "CH3CN", "CH3OH", "CN", "CO", "CS",
    "H3O+", "HC3N", "HCL", "HCN", "HCO+", "HCS+", "HNC", "HNCO", "N+",
    "N2H+", "NH", "NH3", "NO", "NO+", "NS+", "O", "O2", "OCS", "OH",
    "OH+", "p-H2", "o-H2", "S", "SIC2", "SI", "SIO", "SIS", "SO", "SO2",
]

SCENARIOS = {
    "scenario_7": {
        "description": "Original 7 coolants only",
        "enabled_coolants": ORIGINAL_7_COOLANTS,
    },
    "scenario_35": {
        "description": "Full 35-coolant superset",
        "enabled_coolants": SUPERSET_COOLANTS,
    },
}

# Extra params applied when --rerun-failed is used; empty because the
# corrected tolerances are now in the default param_dict.
RERUN_TOLERANCES = {}

# ---------------------------------------------------------------------------
# Parameter grid (matching archive/run.py)
# ---------------------------------------------------------------------------
FULL_TEMPS = [10, 100, 300]
FULL_DENSITIES = [1e6, 1e4, 1e2]
FULL_ZETA = [1.0, 1e1, 1e2, 1e3, 1e4, 1e5]
FULL_RADFIELD = [1.0, 1e1, 1e2, 1e3, 1e4]

TEST_TEMPS = [10, 100, 300]
TEST_DENSITIES = [1e3, 1e5]
TEST_ZETA = [0.0, 1.0]
TEST_RADFIELD = [0.0, 1.0]

# ---------------------------------------------------------------------------
# Model parameters
# ---------------------------------------------------------------------------
FINAL_TIME = 1e6  # years
TIMEPOINTS = 3000


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------
def _strip_ortho_para_prefix(name: str) -> str:
    """Strip ortho/para prefix from a coolant name.

    E.g. 'o-NH3' -> 'NH3', 'p-CH3CN' -> 'CH3CN', 'CO' -> 'CO'.
    """
    if name.startswith(("o-", "p-")):
        return name[2:]
    return name


def _coolant_is_available(coolant: str, available: dict) -> bool:
    """Check if a coolant is available, accounting for ortho/para variants.

    A coolant like 'NH3' is considered available if 'o-NH3' or 'p-NH3'
    exists in the available dict.
    """
    if coolant in available:
        return True
    return any(
        _strip_ortho_para_prefix(name) == coolant for name in available
    )


def parse_model_ids(spec: str) -> list[int]:
    """Parse a comma-separated list of model IDs and ranges into a sorted list.

    Examples:
        '8'         -> [8]
        '8,14,19'   -> [8, 14, 19]
        '8-11'      -> [8, 9, 10, 11]
        '0-3,8,14'  -> [0, 1, 2, 3, 8, 14]
    """
    ids = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            start, end = part.split("-", 1)
            ids.update(range(int(start), int(end) + 1))
        else:
            ids.add(int(part))
    return sorted(ids)


def find_failed_model_ids(scenario_name: str) -> list[int]:
    """Return sorted list of model IDs whose success_flag < 0 in the data directory."""
    from uclchem.model import load_model

    scenario_dir = DATA_DIR / scenario_name
    if not scenario_dir.exists():
        raise FileNotFoundError(f"No data directory for {scenario_name}: {scenario_dir}")

    failed = []
    for h5_path in sorted(
        scenario_dir.glob("model_*.h5"),
        key=lambda p: int(p.stem.split("_")[1]),
    ):
        mid = int(h5_path.stem.split("_")[1])
        m = load_model(file=str(h5_path), name=h5_path.stem)
        if m.success_flag is not None and m.success_flag < 0:
            failed.append(mid)
    return failed


def check_uclchem_build():    
    """Verify UCLCHEM is built with the superset network.

    Queries HeatingSettings.get_coolant_active() and checks that all
    superset coolants are present, accounting for ortho/para variants
    (e.g. 'o-NH3' and 'p-NH3' satisfy the requirement for 'NH3').
    """
    from uclchem.advanced import HeatingSettings

    settings = HeatingSettings()
    available = settings.get_coolant_active()
    missing = [c for c in SUPERSET_COOLANTS if not _coolant_is_available(c, available)]
    if missing:
        logger.error(f"UCLCHEM not built with superset. Missing coolants: {missing}")
        logger.error("Run makerates with scenario3 config first.")
        raise SystemExit(1)
    logger.info(f"UCLCHEM build verified: {len(available)} coolants available")
    return available


def configure_coolants(scenario_name):
    """Configure HeatingSettings for the given scenario.

    Resets to defaults, then disables all coolants except those in the
    scenario's enabled list.
    """
    from uclchem.advanced import HeatingSettings

    settings = HeatingSettings()
    settings.reset_to_defaults()

    all_coolants = settings.get_coolant_active()
    enabled_set = set(SCENARIOS[scenario_name]["enabled_coolants"])

    for name in all_coolants:
        # Match both exact name and parent species (e.g. 'o-NH3' matches 'NH3')
        parent = _strip_ortho_para_prefix(name)
        settings.set_coolant_active(name, name in enabled_set or parent in enabled_set)

    active = {k: v for k, v in settings.get_coolant_active().items() if v}
    logger.info(
        f"Configured {scenario_name}: {len(active)} coolants active: "
        f"{list(active.keys())}"
    )
    return settings


def build_grid_parameters(test_run=False, extra_params=None):
    """Build the full_parameters dict for GridModels.

    Any parameter whose value is a list/array will be gridded automatically
    by GridModels via meshgrid.
    """
    if test_run:
        temps = TEST_TEMPS
        densities = TEST_DENSITIES
        zeta_vals = TEST_ZETA
        radfield_vals = TEST_RADFIELD
    else:
        temps = FULL_TEMPS
        densities = FULL_DENSITIES
        zeta_vals = FULL_ZETA
        radfield_vals = FULL_RADFIELD

    full_parameters = {
        "param_dict": {
            "initialTemp": temps,
            "initialDens": densities,
            "zeta": zeta_vals,
            "radfield": radfield_vals,
            "finalTime": FINAL_TIME,
            "writeStep": 1,
            "rout": 0.1,
            "baseAv": 1.0,
            "heatingFlag": True,
            "writeTimestepInfo": True,  # Print basic info in CLI
            "abstol_ice_factor": 1e-14,  # symmetric with gas (default 1e-10 caused conservation errors)
            "abstol_ice_min":    1e-25,  # symmetric with gas (default 1e-20)
            "mxstep":            100_000,
        },
        "timepoints": TIMEPOINTS,
    }

    if extra_params:
        full_parameters["param_dict"].update(extra_params)

    n_models = len(temps) * len(densities) * len(zeta_vals) * len(radfield_vals)
    logger.info(f"Grid: {len(temps)} temps x {len(densities)} densities "
                f"x {len(zeta_vals)} zeta x {len(radfield_vals)} radfield "
                f"= {n_models} models")
    return full_parameters


def run_scenario(scenario_name, test_run=False, max_workers=8, model_ids=None, extra_params=None):
    """Run the full parameter sweep for one scenario using GridModels.

    1. Configure coolants via HeatingSettings
    2. Build parameter grid
    3. Run via IndividualFilesGridModels (parallel execution, one HDF5 per model)
    """
    import multiprocessing as mp
    import os
    import signal as _signal

    from uclchem.model import GridRunner, load_model

    class IndividualFilesGridModels(GridRunner):
        """GridRunner variant that saves each model to its own HDF5 file.

        Avoids the write-contention slowdown of appending all models to a
        single shared HDF5 file.  Output layout:
            {output_dir}/model_0.h5
            {output_dir}/model_1.h5
            ...
        """

        def __init__(self, output_dir: str, **kwargs):
            kwargs.pop("delay_run", None)  # we manage the run() call ourselves
            os.makedirs(output_dir, exist_ok=True)
            # Pass a dummy grid_file so the parent __init__ is happy; it won't
            # be written to because we override run() and _load_model_data().
            super().__init__(
                grid_file=str(Path(output_dir) / "_unused.h5"),
                delay_run=True,
                **kwargs,
            )
            self.output_dir = output_dir
            self.run()

        def run(self):
            _signal.signal(_signal.SIGINT, self._handler)
            n_total = int(self.flat_grids.shape[1])
            self._log_main(f"Grid started: {n_total} models, {self.max_workers} workers")

            # Capture advanced settings so spawned workers start with the
            # same Fortran module state (heating/cooling/network config).
            from uclchem.advanced.worker_state import (
                _pool_initializer,
                create_snapshot,
            )
            settings = uclchem.advanced.GeneralSettings()
            settings.cloud_mod.timestep_resolution_factor_mid.set(10.0)


            snapshot = create_snapshot()

            pending = self.grid_iter(
                self.full_parameters,
                list(self.parameters_to_grid.keys()),
                self.flat_grids,
                self.model_type,
            )

            ctx = mp.get_context("spawn")
            with ctx.Pool(
                self.max_workers,
                initializer=_pool_initializer,
                initargs=(snapshot,),
                maxtasksperchild=1,
            ) as pool:
                completed = 0

                def on_result(result):
                    nonlocal completed
                    completed += 1
                    model_id, model_object, rss_before, rss_after = result
                    try:
                        save_name = f"{self.model_name_prefix}{model_id}"
                        model_object.un_pickle()
                        failed = (
                            model_object.success_flag is not None
                            and model_object.success_flag < 0
                        )
                        mem_str = (
                            f"RSS: {_format_bytes(rss_before)} -> {_format_bytes(rss_after)} "
                            f"(delta={_format_bytes(rss_after - rss_before)})"
                        )
                        if failed:
                            from uclchem.utils import check_error as _check_error
                            msg = _check_error(model_object.success_flag, raise_on_error=False)
                            self._log_main(
                                f"model_{model_id} failed ({completed}/{n_total}), "
                                f"{mem_str}: {msg} — saving for inspection"
                            )
                        else:
                            self._log_main(
                                f"model_{model_id} completed ({completed}/{n_total}), "
                                f"{mem_str}"
                            )
                        # Each model gets its own file — no write contention.
                        # Failed models (success_flag < 0) are saved as-is so they
                        # can be inspected with inspect_model.py.
                        model_file = os.path.join(self.output_dir, f"{save_name}.h5")
                        model_object.save_model(
                            file=model_file,
                            name=save_name,
                            overwrite=True,
                        )
                        self.model_id_dict[model_id] = save_name
                    except Exception as e:
                        print(f"Error saving model {model_id}: {e}")
                        import traceback
                        traceback.print_exc()

                def on_error(_exc, _model_id):
                    """Called when the worker process raises an uncaught Python exception.

                    _run_grid_model_with_memory will have already saved any partial model
                    to disk if the model object existed at crash time.  We write a small
                    sentinel .error file for cases where no model object existed (e.g. the
                    model constructor itself failed) so the failure is still visible in the
                    output directory and inspect_model.py.
                    """
                    import traceback as _tb
                    msg = f"{type(_exc).__name__}: {_exc}"
                    self._log_main(f"model_{_model_id} crashed ({msg})")
                    print(f"error: {msg}; for model: {_model_id}")
                    # Only write sentinel when no HDF5 was saved.
                    hdf5_path = os.path.join(
                        self.output_dir,
                        f"{self.model_name_prefix}{_model_id}.h5",
                    )
                    if not os.path.exists(hdf5_path):
                        sentinel = os.path.join(
                            self.output_dir,
                            f"{self.model_name_prefix}{_model_id}.error",
                        )
                        try:
                            with open(sentinel, "w") as _sf:
                                _sf.write(f"{msg}\n")
                                _tb.print_exc(file=_sf)
                        except Exception:
                            pass

                for pending_model in pending:
                    model_id = pending_model.pop("id")
                    if self.model_ids is not None and model_id not in self.model_ids:
                        continue
                    self._log_main(f"model_{model_id} started")
                    pool.apply_async(
                        _run_grid_model_with_memory,
                        args=(model_id, self.model_type, pending_model, self.log_dir,
                              self.output_dir),
                        callback=on_result,
                        error_callback=lambda exc, _mid=model_id: on_error(exc, _mid),
                    )

                pool.close()
                pool.join()

            _signal.signal(_signal.SIGINT, self._orig_sigint)
            self._log_main(f"Grid finished: {len(self.model_id_dict)} models completed")
            self.models = [
                {"Model": v}
                for _, v in sorted(self.model_id_dict.items(), key=lambda item: item[1])
            ]
            self._load_params()

        def _load_model_data(self, model: str):
            model_file = os.path.join(self.output_dir, f"{model}.h5")
            return load_model(file=model_file, name=model)

    configure_coolants(scenario_name)

    output_dir = str(DATA_DIR / scenario_name)
    full_parameters = build_grid_parameters(test_run, extra_params=extra_params)

    desc = SCENARIOS[scenario_name]["description"]
    if model_ids is not None:
        desc += f" [models: {model_ids}]"
    logger.info(f"Starting IndividualFilesGridModels for {scenario_name}: {desc}")
    print(f"Running {scenario_name}: {desc}")

    grid = IndividualFilesGridModels(
        output_dir=output_dir,
        model_type="Cloud",
        full_parameters=full_parameters,
        max_workers=max_workers,
        model_name_prefix="model_",
        log_dir=str(LOG_DIR / scenario_name),
        model_ids=model_ids,
    )

    # Report results
    n_successful = sum(
        1 for m in grid.models if m.get("Successful") is True
    )
    n_total = len(grid.models)
    logger.info(f"{scenario_name}: {n_successful}/{n_total} models succeeded")
    print(f"  {n_successful}/{n_total} models succeeded -> {output_dir}/")

    return grid


def _get_rss_bytes():
    """Return current (not peak) RSS in bytes."""
    if os.uname().sysname == "Darwin":
        import ctypes
        import ctypes.util

        libc = ctypes.CDLL(ctypes.util.find_library("c"))
        mach_task_self = ctypes.c_uint32.in_dll(libc, "mach_task_self_")

        class _MachTaskBasicInfo(ctypes.Structure):
            _fields_ = [
                ("virtual_size", ctypes.c_uint64),
                ("resident_size", ctypes.c_uint64),
                ("resident_size_max", ctypes.c_uint64),
                ("user_time_seconds", ctypes.c_int32),
                ("user_time_microseconds", ctypes.c_int32),
                ("system_time_seconds", ctypes.c_int32),
                ("system_time_microseconds", ctypes.c_int32),
                ("policy", ctypes.c_int32),
                ("suspend_count", ctypes.c_int32),
            ]

        info = _MachTaskBasicInfo()
        count = ctypes.c_uint32(ctypes.sizeof(info) // 4)
        libc.task_info(mach_task_self, 20, ctypes.byref(info), ctypes.byref(count))
        return info.resident_size
    else:
        # Linux: read current RSS from /proc/self/status
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024  # VmRSS is in kB
        return 0


def _run_grid_model_with_memory(model_id, model_type, pending_model, log_dir, output_dir):
    """Run a single model, measure RSS delta, and return the pickled model.

    On a Python exception (e.g. OOM, pickling failure), any partial model
    that was created is saved directly to *output_dir* before re-raising so
    that inspect_model.py can show results up to the point of the crash.
    """
    import contextlib

    import uclchemwrap

    from uclchem._fortran_capture import capture_fortran_output
    from uclchem.model import REGISTRY

    # Set timestep resolution directly in worker (snapshot doesn't capture 0-d arrays yet)
    uclchemwrap.cloud_mod.timestep_resolution_factor_mid = 10.0

    log_file = None
    if log_dir is not None:
        log_file = os.path.join(str(log_dir), f"model_{model_id}.log")

    cls = REGISTRY.get(model_type)
    rss_before = _get_rss_bytes()
    model_obj = None

    try:
        with capture_fortran_output(label=f"model_{model_id}", log_file=log_file):
            model_obj = cls(**pending_model, run_type="external")
            model_obj.run()
        model_obj._coordinator_unlink_memory()
        model_obj.pickle()
        rss_after = _get_rss_bytes()
        return model_id, model_obj, rss_before, rss_after
    except Exception:
        rss_after = _get_rss_bytes()
        if model_obj is not None:
            # Save whatever partial results the model has directly from the worker.
            save_name = f"model_{model_id}"
            model_file = os.path.join(str(output_dir), f"{save_name}.h5")
            try:
                with contextlib.suppress(Exception):
                    model_obj._coordinator_unlink_memory()
                model_obj.save_model(file=model_file, name=save_name, overwrite=True)
            except Exception as save_exc:
                print(f"  [worker] could not save partial model_{model_id}: {save_exc}")
        raise  # triggers on_error for logging


def _format_bytes(n_bytes):
    """Format a byte count as a human-readable string."""
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n_bytes) < 1024:
            return f"{n_bytes:.1f} {unit}"
        n_bytes /= 1024
    return f"{n_bytes:.1f} TiB"


def run_sweep(scenarios=None, test_run=False, max_workers=8, model_ids=None, extra_params=None):
    """Run parameter sweeps for selected scenarios."""
    check_uclchem_build()

    tracemalloc.start()

    if scenarios is None:
        scenarios = list(SCENARIOS.keys())[::-1]

    for scenario_name in scenarios:
        logger.info(f"=== Starting {scenario_name} ===")

        snapshot_before = tracemalloc.take_snapshot()
        current_before, peak_before = tracemalloc.get_traced_memory()

        run_scenario(scenario_name, test_run=test_run, max_workers=max_workers,
                     model_ids=model_ids, extra_params=extra_params)

        current_after, peak_after = tracemalloc.get_traced_memory()
        print(f"  Memory [{scenario_name}]: "
              f"current={_format_bytes(current_after)}, "
              f"peak={_format_bytes(peak_after)}, "
              f"delta={_format_bytes(current_after - current_before)}")

        # Reset coolants between scenarios
        from uclchem.advanced import HeatingSettings

        HeatingSettings().reset_to_defaults()
        logger.info(f"=== Finished {scenario_name} ===")

    current_final, peak_final = tracemalloc.get_traced_memory()
    print(f"\nMemory summary: current={_format_bytes(current_final)}, peak={_format_bytes(peak_final)}")
    tracemalloc.stop()

    print("All scenarios complete.")


def main():
    parser = argparse.ArgumentParser(
        description="Run coolant toggle comparison for Figure B"
    )
    parser.add_argument(
        "--test-run",
        action="store_true",
        help="Quick test with a small parameter grid per scenario",
    )
    parser.add_argument(
        "--scenario",
        type=int,
        choices=[7, 35],
        help="Run only one scenario (7 or 35 coolants)",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help=(
            "Comma-separated model IDs or ranges to run, e.g. '8', '8,14,19', '0-3,8'. "
            "IDs are 0-based indices into the parameter grid. "
            "Omit to run all models."
        ),
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=96,
        help="Maximum number of parallel workers (default: 96)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable DEBUG logging to console",
    )
    parser.add_argument(
        "--rerun-failed",
        action="store_true",
        help=(
            "Detect all CONSERVATION_ERROR / solver-failure models in the data directory "
            "and re-run them with RERUN_TOLERANCES (reltol=1e-4, symmetric abstol=1e-6). "
            "Overwrites existing HDF5 files for the recovered models. "
            "Can be combined with --scenario and --models to restrict the scope."
        ),
    )
    args = parser.parse_args()

    if args.debug:
        console_handler.setLevel(logging.DEBUG)

    scenarios = None
    if args.scenario == 7:
        scenarios = ["scenario_7"]
    elif args.scenario == 35:
        scenarios = ["scenario_35"]

    model_ids = parse_model_ids(args.models) if args.models else None
    if model_ids is not None:
        print(f"Running subset: models {model_ids}")
        logger.info(f"Model subset requested: {model_ids}")

    if args.rerun_failed:
        if scenarios is None:
            scenarios = list(SCENARIOS.keys())

        all_failed: dict[str, list[int]] = {}
        for sname in scenarios:
            try:
                fids = find_failed_model_ids(sname)
            except FileNotFoundError:
                print(f"  {sname}: no data directory found, skipping.")
                continue
            all_failed[sname] = fids
            print(f"  {sname}: {len(fids)} failed models -> {fids}")

        if not any(all_failed.values()):
            print("No failed models found.")
            return

        print(f"Rerunning with tolerances: {RERUN_TOLERANCES}")
        check_uclchem_build()
        for sname in scenarios:
            fids = all_failed.get(sname, [])
            if not fids:
                continue
            ids_to_run = sorted(set(fids) & set(model_ids)) if model_ids else fids
            print(f"Rerunning {len(ids_to_run)} models in {sname}")
            run_scenario(
                sname,
                test_run=args.test_run,
                max_workers=args.max_workers,
                model_ids=ids_to_run,
                extra_params=RERUN_TOLERANCES,
            )
        return

    run_sweep(
        scenarios=scenarios,
        test_run=args.test_run,
        max_workers=args.max_workers,
        model_ids=model_ids,
    )


if __name__ == "__main__":
    main()
