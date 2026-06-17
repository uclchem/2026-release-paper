"""Generate UCLCHEM models for Figure F: solver statistics and rates analysis.

This script runs a parameter sweep across temperatures and densities to demonstrate:
- Solver statistics (NST, NFE, NJE, CPU_TIME, etc.)
- Rate constants and reaction rates

Run with:
    python run.py
    python run.py --no-rerun     # Skip existing models
    python run.py --benchmark    # Time each model 10× and save to benchmarks/
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import uclchem

# Parameter space
TEMPERATURES = [10, 30, 50, 75, 100, 200, 300]  # K
DENSITIES = [1e2, 1e4, 1e6]  # cm^-3
SAMPLING_STEPS = [1]  # Steps per decade for time sampling (low vs high resolution)

# Output directory
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Benchmark output directory
BENCHMARK_DIR = Path("benchmarks")
BENCHMARK_DIR.mkdir(exist_ok=True)

# Number of repeated runs for benchmarking
BENCHMARK_N_REPEATS = 10


def model_file_path(temp, dens, steps):
    """Generate model file path."""
    return DATA_DIR / f"model_{int(temp)}K_{dens:.0e}_{int(steps)}steps.h5"


def run_model(temp, dens, steps, no_rerun=False):
    """Run a single model at given temperature, density, and sampling resolution.

    Parameters
    ----------
    temp : float
        Initial temperature in K
    dens : float
        Initial density in cm^-3
    steps : int
        Sampling steps per decade
    no_rerun : bool
        If True, skip if model file already exists

    Returns
    -------
    bool
        True if model ran successfully, False otherwise
    """
    output_file = model_file_path(temp, dens, steps)

    # Check if model already exists
    if no_rerun and output_file.exists():
        print(f"  Skipping T={temp}K, n={dens:.0e}, steps={steps} (already exists)")
        return True

    print(f"  Running T={temp}K, n={dens:.0e}, steps={steps}...", end=" ", flush=True)

    param_dict = {
        "endAtFinalDensity": False,
        "freefall": False,
        "initialDens": dens,
        "initialTemp": temp,
        "finalTime": 1e6,  # 1 million years
        "writeTimestepInfo": True,  # Print basic info in CLI
        # "min_rate": 1e-30,
        # "reltol": 1e-06,
        # "abstol_factor": 1e-12,
        # "abstol_min": 1e-20,
    }

    try:
        # Configure cloud module time sampling parameters (only for non-default resolution)
        if steps != 1:
            # Non-default: set custom timestep_resolution_factor_mid
            settings = uclchem.advanced.GeneralSettings()
            settings.cloud_mod.timestep_resolution_factor_mid.set(float(steps))

        # Run model (will use default settings if steps == 1)
        model = uclchem.model.Cloud(param_dict=param_dict, timepoints=5000)

        # Check success
        if hasattr(model, 'success_flag') and model.success_flag < 0:
            print(f"FAILED (flag={model.success_flag})")
            return False

        # Save model
        model.save_model(file=str(output_file), name="model", overwrite=True)
        print("Done")
        return True

    except Exception as e:
        print(f"ERROR: {e}")
        return False


def run_model_timed(temp, dens, steps):
    """Run a single model and return wall-clock time in seconds.

    Does NOT save the model; only measures runtime.

    Parameters
    ----------
    temp : float
        Initial temperature in K
    dens : float
        Initial density in cm^-3
    steps : int
        Sampling steps per decade

    Returns
    -------
    float or None
        Wall-clock time in seconds, or None on failure
    """
    param_dict = {
        "endAtFinalDensity": False,
        "freefall": False,
        "initialDens": dens,
        "initialTemp": temp,
        "finalTime": 1e6,
        "writeTimestepInfo": False,
        # "reltol": 1e-06,
        # "abstol_factor": 1e-12,
        # "abstol_min": 1e-20,
        # "min_rate": 1e30,

    }

    try:
        if steps != 1:
            settings = uclchem.advanced.GeneralSettings()
            settings.cloud_mod.timestep_resolution_factor_mid.set(float(steps))

        t0 = time.perf_counter()
        model = uclchem.model.Cloud(param_dict=param_dict, timepoints=5000)
        t1 = time.perf_counter()

        if hasattr(model, 'success_flag') and model.success_flag < 0:
            return None
        return t1 - t0

    except Exception as e:
        print(f"    ERROR: {e}")
        return None


def run_benchmark():
    """Benchmark every model in the parameter space.

    Each (temp, dens, steps) combination is run BENCHMARK_N_REPEATS times.
    Results are saved to benchmarks/benchmark_<timestamp>.json
    and also to benchmarks/benchmarks_latest.json (overwritten each time).
    """
    import datetime

    print("Figure F: Benchmark Mode")
    print("=" * 50)
    print(f"Parameter space: {len(TEMPERATURES)} temperatures × {len(DENSITIES)} densities × {len(SAMPLING_STEPS)} steps")
    print(f"Repeats per model: {BENCHMARK_N_REPEATS}")
    total_runs = len(TEMPERATURES) * len(DENSITIES) * len(SAMPLING_STEPS) * BENCHMARK_N_REPEATS
    print(f"Total model runs: {total_runs}")
    print()

    results = {}  # key: "T{temp}_n{dens:.0e}_s{steps}" -> list of runtimes

    for temp in TEMPERATURES:
        for dens in DENSITIES:
            for steps in SAMPLING_STEPS:
                key = f"T{int(temp)}_n{dens:.0e}_s{int(steps)}"
                print(f"  Benchmarking {key}:", end=" ", flush=True)
                times = []
                for rep in range(BENCHMARK_N_REPEATS):
                    t = run_model_timed(temp, dens, steps)
                    if t is not None:
                        times.append(t)
                        print(f"{t:.2f}s", end=" ", flush=True)
                    else:
                        print("FAIL", end=" ", flush=True)
                print()
                results[key] = {
                    "temp": temp,
                    "dens": dens,
                    "steps": steps,
                    "times": times,
                    "mean": float(np.mean(times)) if times else None,
                    "std": float(np.std(times)) if times else None,
                }

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = BENCHMARK_DIR / f"benchmark_{timestamp}.json"
    latest_file = BENCHMARK_DIR / "benchmarks_latest.json"

    for fpath in [out_file, latest_file]:
        with open(fpath, "w") as f:
            json.dump(results, f, indent=2)

    print()
    print("=" * 50)
    print(f"Benchmark complete. Results saved to:")
    print(f"  {out_file}")
    print(f"  {latest_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate UCLCHEM models for figure_f"
    )
    parser.add_argument(
        '--no-rerun',
        action='store_true',
        help='Skip models that already exist'
    )
    parser.add_argument(
        '--benchmark',
        action='store_true',
        help=f'Run each model {BENCHMARK_N_REPEATS}× and save timing to benchmarks/'
    )
    args = parser.parse_args()

    if args.benchmark:
        run_benchmark()
        return

    print("Figure F: Solver Statistics and Rates")
    print("=" * 50)
    print(f"Parameter space: {len(TEMPERATURES)} temperatures × {len(DENSITIES)} densities × {len(SAMPLING_STEPS)} sampling resolutions")
    print(f"Total models: {len(TEMPERATURES) * len(DENSITIES) * len(SAMPLING_STEPS)}")
    print()

    success_count = 0
    total_count = 0

    for temp in TEMPERATURES:
        for dens in DENSITIES:
            for steps in SAMPLING_STEPS:
                total_count += 1
                if run_model(temp, dens, steps, no_rerun=args.no_rerun):
                    success_count += 1

    # Special run: High-resolution model for chemistry convergence comparison
    print()
    print("=" * 50)
    print("Running high-resolution model for chemistry convergence:")
    print("  T=75K, n=1e4 cm^-3, resolution=10× (for comparison plot)")
    highres_success = run_model(75, 1e4, 10, no_rerun=args.no_rerun)
    if highres_success:
        print("  High-resolution model complete!")

    print()
    print("=" * 50)
    print(f"Complete: {success_count}/{total_count} grid models successful")
    if highres_success:
        print("High-resolution comparison model: success")
    print(f"Data saved to: {DATA_DIR.absolute()}")


if __name__ == "__main__":
    main()
