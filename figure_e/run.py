import os

# Must be set before importing numpy/uclchem to prevent Fortran/BLAS
# from pinning all worker processes to the same core.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import uclchem

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

SECONDS_PER_YEAR = 3.16e7

# Column definitions for the 16-column NEATH SPH output format.
# Derived from the Fortran read statement that reads:
#   time, (junk x3), density, (junk x3), Tgas, (junk x3), N_H, N_H2, N_CO
# with Tdust appended as the 16th column.
NEATH_COLUMNS = [
    "time",  # seconds (converted to years before passing to UCLCHEM)
    "x", "y", "z",
    "density",  # cm^-3
    "vx", "vy", "vz",
    "Tgas",  # K
    "xH2",  # H2 abundance fraction (unused by UCLCHEM)
    "xCO",  # CO abundance fraction (unused by UCLCHEM)
    "col12",  # unused
    "N_H",  # H column density (cm^-2)
    "N_H2",  # H2 column density (cm^-2)
    "N_CO",  # CO column density (cm^-2)
    "Tdust",  # K
]

OUT_SPECIES = [
    "H+", "H2", "H", "CO", "HCO+", "CH3OH",
    "H2O", "CH4", "NH3", "H3O+", "C+", "O", "C",
]

MAX_WORKERS = 8


def create_synthetic_data(n_samples=10000):
    """
    Create synthetic data with varying physical parameters to showcase postprocessing.

    Parameters:
    - 10000 time samples linearly from 0 to 10e6 yr
    - Density from 1e2 to 1e6 using logspace
    - Temperature fluctuating as sine between 10 and 300K with period of 2.5 Myr
    - Dust temperature following along with max of 100K
    - Zeta decreasing from 1000 to 0.01 with logspace
    - Radiation field increasing with cosine function with period of 5 Myr between 0 and 100
    """
    time_array = np.linspace(0, 1e7, n_samples)
    density_array = np.logspace(2, 6, n_samples)

    period_temp = 2.5e6
    temp_min, temp_max = 10, 300
    temp_mean = (temp_min + temp_max) / 2
    temp_amplitude = (temp_max - temp_min) / 2
    gas_temperature_array = temp_mean + temp_amplitude * np.sin(
        2 * np.pi * time_array / period_temp
    )
    dust_temperature_array = np.minimum(gas_temperature_array, 100.0)

    zeta_array = np.logspace(3, -2, n_samples)
    radfield_array = 50 + 50 * np.cos(2 * np.pi * time_array / (5e6))

    return {
        "time": time_array,
        "density": density_array,
        "gas_temperature": gas_temperature_array,
        "dust_temperature": dust_temperature_array,
        "zeta": zeta_array,
        "radfield": radfield_array,
    }


def load_neath_data(filepath):
    """Load NEATH SPH data and split into particles."""
    df = pd.read_csv(
        filepath, sep=r"\s+", header=None, dtype=np.float64,
    )
    df.columns = NEATH_COLUMNS
    df["particle_id"] = (df["time"] == 0.0).astype(int).cumsum()
    df["time"] = df["time"] / SECONDS_PER_YEAR
    return df


def _run_synthetic(model_file, n_samples=2000):
    """Run postprocessing on synthetic data."""
    if os.path.exists(model_file):
        print(f"  synthetic: cached ({model_file})")
        return model_file

    data = create_synthetic_data(n_samples=n_samples)
    model = uclchem.model.Postprocess(
        param_dict={"writeTimestepInfo": True},
        time_array=data["time"],
        density_array=data["density"],
        gas_temperature_array=data["gas_temperature"],
        dust_temperature_array=data["dust_temperature"],
        zeta_array=data["zeta"],
        radfield_array=data["radfield"],
        coldens_H_array=None,
        coldens_H2_array=None,
        coldens_CO_array=None,
        coldens_C_array=None,
    )
    model.save_model(file=model_file)
    print(f"  synthetic: done -> {model_file}")
    return model_file


def _run_neath_particle(particle_df, model_file):
    """Run postprocessing on a single NEATH particle."""
    if os.path.exists(model_file):
        print(f"  neath: cached ({model_file})")
        return model_file

    model = uclchem.model.Postprocess(
        param_dict={"writeTimestepInfo": True},
        time_array=particle_df["time"].values,
        density_array=particle_df["density"].values,
        gas_temperature_array=particle_df["Tgas"].values,
        dust_temperature_array=particle_df["Tdust"].values,
        zeta_array=1.0,
        radfield_array=1.0,
        coldens_H_array=particle_df["N_H"].values,
        coldens_H2_array=particle_df["N_H2"].values,
        coldens_CO_array=particle_df["N_CO"].values,
        coldens_C_array=0.0,
    )
    model.save_model(file=model_file)
    print(f"  neath: done -> {model_file}")
    return model_file


def _run_freefall_collapse(model_file):
    """Run a standard UCLCHEM free-fall collapse to finalDens=1e6 cm^-3."""
    if os.path.exists(model_file):
        print(f"  freefall: cached ({model_file})")
        return model_file

    model = uclchem.model.Cloud(
        param_dict={
            "initialDens": 1e2,
            "finalDens": 1e6,
            "initialTemp": 10.0,
            "freefall": True,
            "finalTime": 6e6,
        },
    )
    model.save_model(file=model_file)
    print(f"  freefall: done -> {model_file}")
    return model_file


if __name__ == "__main__":
    start = datetime.now()

    # --- run free-fall collapse reference model ---
    print("Running free-fall collapse model...")
    _run_freefall_collapse(DATA_DIR / "freefall_collapse.h5")

    # --- run synthetic model ---
    print("Running synthetic model...")
    _run_synthetic(DATA_DIR / "postprocess_model.h5", 2000)

    # --- run all NEATH particles in parallel ---
    neath_file = "neath_example_data_250430.out"
    neath_df = load_neath_data(neath_file)
    particle_ids = neath_df["particle_id"].unique()
    print(f"\nLoaded NEATH data: {len(particle_ids)} particles, "
          f"{len(neath_df) // len(particle_ids)} timesteps each")

    print(f"Running {len(particle_ids)} NEATH particles "
          f"in parallel ({MAX_WORKERS} workers)...")
    []
    # Parallel(n_jobs=MAX_WORKERS, backend="loky")(
    #     delayed(_run_neath_particle)(
    #         neath_df.query(f"particle_id == {pid}"),
    #         DATA_DIR / f"postprocess_neath_p{pid}.h5",
    #     )
    #     for pid in particle_ids
    # )
    # Just run sequentially for now:
    for pid in particle_ids:
        _run_neath_particle(
            neath_df.query(f"particle_id == {pid}"),
        DATA_DIR / f"postprocess_neath_p{pid}.h5",
        )

    elapsed = (datetime.now() - start).total_seconds()
    print(f"\nAll done in {elapsed:.1f}s")
