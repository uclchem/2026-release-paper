import argparse
import logging
from pathlib import Path
from typing import Dict

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from uclchem.model import load_model

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Colormaps: prefer cmcrameri, fallback to matplotlib
try:
    import cmcrameri as cmc

    CMAP_TEMP = cmc.cm.vik
    CMAP_DENSITY = cmc.cm.batlowS   # categorical: discrete line colours by density
    CMAP_HEATMAP = cmc.cm.lisbon
except ImportError:
    CMAP_TEMP = plt.cm.RdBu_r
    CMAP_DENSITY = plt.cm.tab10
    CMAP_HEATMAP = plt.cm.plasma

try:
    _MECH_CMAP = cmc.cm.batlow
except NameError:
    _MECH_CMAP = plt.cm.tab10


def _make_palette(n, split=False):
    """Resample batlow to n distinct colours.

    If split=True (cooling): resample to n//2 colours; second half cycles
    through the same colours with '...' hatch to indicate the repeat.
    If split=False (heating): each mechanism gets its own unique colour.
    """
    if n == 0:
        return []
    if split:
        half = max(n // 2, 1)
        cmap = _MECH_CMAP.resampled(half)
        colors = [cmap(i / max(half - 1, 1)) for i in range(half)]
        return [(colors[k % half], "..." if k >= half else "") for k in range(n)]
    else:
        cmap = _MECH_CMAP.resampled(n)
        return [(cmap(i / max(n - 1, 1)), "") for i in range(n)]

# ---------------------------------------------------------------------------
# Publication rcParams (matching figure_a, figure_c)
# ---------------------------------------------------------------------------
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "lines.linewidth": 1.5,
        "text.usetex": True,
    }
)

# ---------------------------------------------------------------------------
# Two-segment log normalisation: vmin→0, vcenter→0.5, vmax→1
# ---------------------------------------------------------------------------
class _TwoSegLogNorm(mpl.colors.Normalize):
    """Piecewise log norm with a midpoint: vmin→0, vcenter→0.5, vmax→1."""

    def __init__(self, vmin, vcenter, vmax):
        super().__init__(vmin=vmin, vmax=vmax)
        self._vcenter = vcenter

    def __call__(self, value, clip=None):
        v = np.ma.asarray(value, dtype=float)
        valid = np.isfinite(v) & (v > 0)
        out = np.ma.masked_where(~valid, np.zeros_like(v, dtype=float))
        lo = valid & (v <= self._vcenter)
        hi = valid & (v > self._vcenter)
        out[lo] = 0.5 * (np.log(v[lo]) - np.log(self.vmin)) / (
            np.log(self._vcenter) - np.log(self.vmin)
        )
        out[hi] = 0.5 + 0.5 * (np.log(v[hi]) - np.log(self._vcenter)) / (
            np.log(self.vmax) - np.log(self._vcenter)
        )
        return np.ma.clip(out, 0, 1)

    def inverse(self, value):
        v = np.asarray(value, dtype=float)
        out = np.empty_like(v)
        lo = v <= 0.5
        out[lo] = np.exp(
            np.log(self.vmin) + v[lo] / 0.5 * (np.log(self._vcenter) - np.log(self.vmin))
        )
        out[~lo] = np.exp(
            np.log(self._vcenter)
            + (v[~lo] - 0.5) / 0.5 * (np.log(self.vmax) - np.log(self._vcenter))
        )
        return out


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
OUT_DIR = Path(__file__).parent / "figures"
OUT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Scenario display configuration
# ---------------------------------------------------------------------------
SCENARIO_NAMES = ["scenario_7", "scenario_35"]

SCENARIO_LABELS = {
    "scenario_7": "7 coolants (original)",
    "scenario_35": "35 coolants (superset)",
}
SCENARIO_COLORS = {
    "scenario_7": "#1f77b4",
    "scenario_35": "#d62728",
}
SCENARIO_LINESTYLES = {
    "scenario_7": "-",
    "scenario_35": "--",
}

# ---------------------------------------------------------------------------
# Plot 1: Temperature evolution comparison
# ---------------------------------------------------------------------------
PLOT1_FIGSIZE = (7.0, 5.5)
PLOT1_XLIM = (1e0, 1e5)
PLOT1_YLIM = (5, 2000)
PLOT1_XLABEL = r"Time (yr)"
PLOT1_YLABEL = r"Gas Temperature (K)"
PLOT1_LINEWIDTH = 1.5
PLOT1_ALPHA = 0.7
PLOT1_GRID_ALPHA = 0.3

# Linestyles for initial temperatures (cycled within each scenario)
PLOT1_TEMP_LINESTYLES = ["-", "--", "-.", ":"]

# ---------------------------------------------------------------------------
# Plot 2: Heating/cooling mechanisms time series
# ---------------------------------------------------------------------------
PLOT2_FIGSIZE = (7.0, 5.0)
PLOT2_TARGET_DENSITY = 1e4
PLOT2_TARGET_TEMP = 10.0
PLOT2_TARGET_ZETA = 1e5
PLOT2_TARGET_RADFIELD = 1e4
PLOT2_XLIM = (1e0, 1e5)
PLOT2_YLIM = (-1e-20, 1e-20)
PLOT2_LINTHRESH = 1e-30
PLOT2_XLABEL = r"Time (yr)"
PLOT2_YLABEL = r"Rate (erg\,s$^{-1}$\,cm$^{-3}$)"
PLOT2_HEATING_LINEWIDTH = 1.5
PLOT2_COOLING_LINEWIDTH = 1.5
PLOT2_NET_LINEWIDTH = 2.5
PLOT2_NET_ALPHA = 0.25
PLOT2_HEATING_LINESTYLE = "-"
PLOT2_COOLING_LINESTYLE = "--"
PLOT2_GRID_ALPHA = 0.3
PLOT2_LEGEND_FONTSIZE = 6
PLOT2_LEGEND_NCOL = 3
PLOT2_LEGEND_LOC = "upper center"
PLOT2_LEGEND_BBOX = (0.5, 1.15)

# ---------------------------------------------------------------------------
# Plot 3: Equilibrium temperature comparison
# ---------------------------------------------------------------------------
PLOT3_FIGSIZE = (7.0, 5.0)  # double-column width, compact 3-row layout
PLOT3_ANNOT_FMT = ".0f"
PLOT3_ANNOT_FONTSIZE = 7
PLOT3_CBAR_LABEL = r"Equilibrium Temperature (K)"
PLOT3_CMAP = CMAP_HEATMAP
PLOT3_TMAX_VMIN    = 10.0   # K — colormap lower bound  (maps to 0.0)
PLOT3_TMAX_VCENTER = 300.0  # K — colormap midpoint     (maps to 0.5)
PLOT3_TMAX_VMAX    = 1000.0 # K — colormap upper bound  (maps to 1.0)

# ---------------------------------------------------------------------------
# Plot 4: Dominant mechanisms
# ---------------------------------------------------------------------------
PLOT4_FIGSIZE = (9.0, 8.0)
PLOT4_TARGET_TEMP = 10.0
PLOT4_TARGET_DENSITIES = [1e2, 1e4, 1e6]   # columns (low → high)
PLOT4_TIME_SNAPS = [1e4, 1e5, 1e6]          # rows (years); peak-T is the 4th row
PLOT4_LEGEND_FONTSIZE = 7
PLOT4_LEGEND_NCOL = 6

# ---------------------------------------------------------------------------
# Plot 5: 3-pane high-radiation high-zeta (single model from scenario_35)
# ---------------------------------------------------------------------------
PLOT5_FIGSIZE = (7.0, 10.0)
PLOT5_TARGET_DENSITY = 1e4
PLOT5_TARGET_TEMP = 10.0  # warm
PLOT5_TARGET_ZETA = 1e5
PLOT5_TARGET_RADFIELD = 1e4
PLOT5_SCENARIO = "scenario_35"
PLOT5_XLIM = (1e0, 1e5)
PLOT5_XLABEL = r"Time (yr)"
PLOT5_GRID_ALPHA = 0.3
PLOT5_LINEWIDTH = 1.5
PLOT5_MIN_RATE_THRESHOLD = 1e-35  # Hide mechanisms below this

# ---------------------------------------------------------------------------
# Temperature labels (cold / warm / hot) — must match run.py FULL_TEMPS
# ---------------------------------------------------------------------------
TEMP_LABELS = {10: "cold", 100: "warm", 300: "hot"}
WARM_TEMP = 100  # K — used to select the single "warm" model in equilibrium plots
COLD_TEMP = 10   # K — used to select the cold model in eq-comparison (plot 3)

# ---------------------------------------------------------------------------
# Plot 7: Heating/cooling breakdown per initial temperature
# ---------------------------------------------------------------------------
PLOT7_FIGSIZE = (10.0, 14.0)
PLOT7_TARGET_DENSITY = 1e2
PLOT7_TARGET_TEMP = 10
PLOT7_TARGET_ZETA = 1.0
PLOT7_RADFIELDS = [1.0, 10.0, 100.0, 1000.0]
PLOT7_XLIM = (1e0, 1e6)
PLOT7_XLABEL = r"Time (yr)"
PLOT7_YLABEL = r"Rate (erg s$^{-1}$ cm$^{-3}$)"
PLOT7_LINEWIDTH = 1.2
PLOT7_GRID_ALPHA = 0.3
PLOT7_LEGEND_FONTSIZE = 6
PLOT7_LEGEND_NCOL = 3
PLOT7_MIN_RATE = 1e-40

# ---------------------------------------------------------------------------
# Plot 8: Thermal scenario classification map
# ---------------------------------------------------------------------------
PLOT8_FIGSIZE_PER_PANEL = (2.5, 2.2)  # (width, height) per (zeta x radfield) panel
PLOT8_EQ_N_AVG = 20            # final timesteps used for derivative analysis
PLOT8_DERIV_TOL = 0.01         # |d(logT)/d(logt)| threshold; below = "near zero"
                                # 0.01 means T changes <1% per decade of time
PLOT8_BISTABLE_SIGN_CHANGES = 3  # min sign changes in last-N derivative to call bistable

PLOT8_SCENARIO_COLORS = {
    "stable":          "#2ca02c",   # green
    "bistable":        "#ff7f0e",   # orange
    "not_equilibrized": "#d62728",  # red
}
PLOT8_SCENARIO_LABELS = {
    "stable":          "Stable",
    "bistable":        "Bistable",
    "not_equilibrized": "Not yet equilibrized",
}

# ---------------------------------------------------------------------------
# Mechanism ordering (for consistent legend order)
# Actual mechanisms are discovered dynamically from the data.
# ---------------------------------------------------------------------------
HEATING_MECHANISM_ORDER = [
    "Photoelectric Heating",
    "Cosmic Ray Heating",
    "H2Formation Heating",
    "Chemical Heating",
    "FUVPumping Heating",
    "Photodissociation Heating",
    "CIonization Heating",
    "Turbulent Heating",
    "Gas-Grain Collisions Heating",
]
COOLING_MECHANISM_ORDER = [
    "Atomic Cooling",
    "Collisionally Induced Emission Cooling",
    "Gas-Grain Collisions Cooling",
]
# Individual line coolant names (e.g., "H Line Cooling") are discovered
# dynamically from the data columns.

# ---------------------------------------------------------------------------
# Output format
# ---------------------------------------------------------------------------
SAVE_DPI_PDF = 300
SAVE_DPI_PNG = 150
SAVE_FORMATS = ["pdf", "png"]


# ===========================================================================
# Data loading
# ===========================================================================
def load_scenario_models(scenario_name):
    """Load all models from individual HDF5 files in data/{scenario_name}/.

    Returns:
        Tuple of (physics, heating, chemistry, params) as xarray DataArrays.
    """
    scenario_dir = DATA_DIR / scenario_name
    if not scenario_dir.is_dir():
        raise FileNotFoundError(
            f"Scenario directory not found: {scenario_dir}"
        )

    # Discover individual model files, sorted by numeric model ID
    def _model_sort_key(p):
        part = p.stem.split("_")[1]
        return int(part) if part.isdigit() else part

    model_files = sorted(
        [p for p in scenario_dir.glob("model_*.h5") if p.stem != "_unused"],
        key=_model_sort_key,
    )
    if not model_files:
        raise FileNotFoundError(
            f"No model files found in {scenario_dir}"
        )

    logger.info(f"Loading {len(model_files)} models from {scenario_dir.name}/")

    models_data = []
    failed = []
    for model_file in model_files:
        model_name = model_file.stem
        try:
            model = load_model(file=str(model_file), name=model_name)

            # Skip models where the UCLCHEM solver reported failure.
            if (
                model.success_flag is not None
                and model.success_flag < 0
            ):
                failed.append(model_name)
                logger.warning(
                    f"Skipped {model_name}: success_flag={model.success_flag} (run failed)"
                )
                continue

            dfs = model.get_dataframes(
                point=0, joined=False, with_rate_constants=False,
                with_heating=True, with_level_populations=True,
            )
            phys_df = dfs[0]
            heating_df = dfs[2] if len(dfs) > 2 else None

            params = {
                "temp": model._param_dict["initialtemp"],
                "density": model._param_dict["initialdens"],
                "zeta": model._param_dict["zeta"],
                "radfield": model._param_dict["radfield"],
            }

            chem_df = dfs[1] if len(dfs) > 1 else None
            levpop_df = dfs[3] if len(dfs) > 3 else None

            models_data.append({
                "name": model_name,
                "physics": phys_df,
                "heating": heating_df,
                "chemistry": chem_df,
                "levpop": levpop_df,
                "params": params,
            })
        except Exception as e:
            failed.append(model_name)
            logger.warning(f"Failed to load {model_name}: {e}")

    if failed:
        logger.warning(f"Skipped {len(failed)} models")
    logger.info(f"Loaded {len(models_data)} models for {scenario_name}")

    if not models_data:
        raise RuntimeError(f"No models loaded for {scenario_name}")

    # Build arrays
    n_models = len(models_data)
    max_time = max(len(m["physics"]) for m in models_data)

    first = models_data[0]
    physics_cols = list(first["physics"].columns)
    heating_cols = list(first["heating"].columns) if first["heating"] is not None else []
    chemistry_cols = list(first["chemistry"].columns) if first["chemistry"] is not None else []
    levpop_cols = list(first["levpop"].columns) if first["levpop"] is not None else []

    physics_arr = np.zeros((n_models, max_time, len(physics_cols)))
    heating_arr = np.zeros((n_models, max_time, len(heating_cols)))
    chemistry_arr = np.zeros((n_models, max_time, len(chemistry_cols)))
    levpop_arr = np.zeros((n_models, max_time, len(levpop_cols)))

    for i, md in enumerate(models_data):
        nt = len(md["physics"])
        physics_arr[i, :nt, :] = md["physics"].values
        if md["heating"] is not None:
            nt_h = len(md["heating"])
            heating_arr[i, :nt_h, :] = md["heating"].values
        if md["chemistry"] is not None:
            nt_c = len(md["chemistry"])
            chemistry_arr[i, :nt_c, :] = md["chemistry"].values
        if md["levpop"] is not None:
            nt_l = len(md["levpop"])
            levpop_arr[i, :nt_l, :] = md["levpop"].values

    params_arr = np.zeros((n_models, 4))
    for i, md in enumerate(models_data):
        p = md["params"]
        params_arr[i] = [p["temp"], p["density"], p["zeta"], p["radfield"]]

    physics = xr.DataArray(
        physics_arr,
        dims=["model", "time", "physics_var"],
        coords={"physics_var": physics_cols},
    )
    heating = xr.DataArray(
        heating_arr,
        dims=["model", "time", "heating_var"],
        coords={"heating_var": heating_cols},
    )
    chemistry = xr.DataArray(
        chemistry_arr,
        dims=["model", "time", "chem_var"],
        coords={"chem_var": chemistry_cols},
    )
    levpop = xr.DataArray(
        levpop_arr,
        dims=["model", "time", "levpop_var"],
        coords={"levpop_var": levpop_cols},
    )
    params = xr.DataArray(
        params_arr,
        dims=["model", "param"],
        coords={"param": ["temp", "density", "zeta", "radfield"]},
    )

    logger.info(
        f"  Arrays: physics{physics.shape}, heating{heating.shape}, "
        f"chemistry{chemistry.shape}, levpop{levpop.shape}, params{params.shape}"
    )
    return physics, heating, chemistry, levpop, params


def load_both_scenarios():
    """Load models for both scenarios.

    Returns:
        dict mapping scenario name to (physics, heating, chemistry, params) tuple.
    """
    data = {}
    for name in SCENARIO_NAMES:
        try:
            data[name] = load_scenario_models(name)
        except FileNotFoundError:
            logger.warning(f"No data for {name}, skipping")
    if not data:
        raise RuntimeError("No scenario data found. Run run.py first.")
    return data


def _find_temp_column(physics):
    """Find the temperature column name in physics data."""
    for col in ["gasTemp", "Temperature", "gas_temp"]:
        if col in physics.coords["physics_var"].values:
            return col
    raise ValueError("Could not find temperature column in physics data")


def _extract_arrays(physics, heating, params):
    """Extract commonly-used numpy arrays from xarray data."""
    temp_col = _find_temp_column(physics)
    time = physics.sel(physics_var="Time").values
    gas_temp = physics.sel(physics_var=temp_col).values
    av = physics.sel(physics_var="Av").values[:, 0]
    initial_temps = params.sel(param="temp").values
    density = params.sel(param="density").values
    zeta = params.sel(param="zeta").values
    radfield = params.sel(param="radfield").values
    return time, gas_temp, av, initial_temps, density, zeta, radfield


def _discover_mechanisms(heating):
    """Discover heating and cooling mechanism names from data columns."""
    all_vars = [str(v) for v in heating.coords["heating_var"].values]
    heat_mechs = [v for v in all_vars if "Heating" in v and v != "Time"]
    cool_mechs = [v for v in all_vars if "Cooling" in v and v != "Time"]
    return heat_mechs, cool_mechs


def _sort_mechanisms(mechanisms, order):
    """Sort mechanisms by preferred order, unknown mechanisms at the end."""
    order_map = {m: i for i, m in enumerate(order)}
    return sorted(mechanisms, key=lambda m: order_map.get(m, 999))


def _classify_single_model(T, t, n_avg, deriv_tol, bistable_n_sign_changes):
    """Classify a single model's end-state from its temperature time series.

    Uses the log-derivative d(logT)/d(logt) over the last *n_avg* timesteps:

    - **not_equilibrized**: max |d(logT)/d(logt)| >= *deriv_tol*  — still moving.
    - **bistable**:         derivative is small but changes sign >= *bistable_n_sign_changes*
                            times — oscillating around equilibrium.
    - **stable**:           derivative is small and monotone (few sign changes).

    Returns (label, eq_temp) where eq_temp is mean(T[-n_avg:]) or nan.
    """
    if len(T) < n_avg + 1:
        return "not_equilibrized", np.nan

    T_last = T[-n_avg:]
    t_last = t[-n_avg:]
    eq_temp = float(np.mean(T_last))

    log_T = np.log(np.maximum(T_last, 1e-30))
    log_t = np.log(np.maximum(t_last, 1e-30))
    dlogt = np.diff(log_t)
    valid = dlogt > 0
    if not valid.any():
        return "not_equilibrized", np.nan

    deriv = np.diff(log_T)[valid] / dlogt[valid]
    max_abs = np.max(np.abs(deriv))

    if max_abs >= deriv_tol:
        return "not_equilibrized", np.nan

    # Derivative is near zero — check for oscillation (sign changes)
    signs = np.sign(deriv)
    sign_changes = int(np.sum(np.abs(np.diff(signs)) > 0))
    if sign_changes >= bistable_n_sign_changes:
        return "bistable", eq_temp
    return "stable", eq_temp


def classify_thermal_scenarios(physics, heating, params,
                                n_avg=PLOT8_EQ_N_AVG,
                                deriv_tol=PLOT8_DERIV_TOL,
                                bistable_n_sign_changes=PLOT8_BISTABLE_SIGN_CHANGES):
    """Classify each model individually, then aggregate per (density, zeta, radfield).

    Each model is classified via its log-derivative d(logT)/d(logt) over the last
    *n_avg* timesteps:

    - **not_equilibrized**: temperature still changing (|d(logT)/d(logt)| >= *deriv_tol*).
    - **bistable**:         derivative is near zero but repeatedly changes sign
                            (>= *bistable_n_sign_changes* times) — oscillating.
    - **stable**:           derivative near zero and monotone — cleanly settled.

    Condition-level aggregation: if any model in a (density, zeta, radfield) group
    is not_equilibrized → not_equilibrized; else if any is bistable → bistable;
    else stable.

    Returns
    -------
    classification : dict
        Maps (density, zeta, radfield) -> 'stable' | 'bistable' | 'not_equilibrized'
    unique_density, unique_zeta, unique_radfield : ndarray
        Sorted arrays of unique parameter values.
    """
    time, gas_temp, _av, initial_temps, density, zeta, radfield = _extract_arrays(
        physics, heating, params
    )

    n_models = len(gas_temp)
    model_class = np.empty(n_models, dtype=object)
    model_eq_temp = np.full(n_models, np.nan)

    for i in range(n_models):
        valid = time[i] > 0
        T = gas_temp[i, valid]
        t = time[i, valid]
        label, eq = _classify_single_model(T, t, n_avg, deriv_tol, bistable_n_sign_changes)
        model_class[i] = label
        model_eq_temp[i] = eq

    unique_density  = np.unique(density[density > 0])
    unique_zeta     = np.unique(zeta[zeta >= 0])
    unique_radfield = np.unique(radfield[radfield >= 0])

    classification = {}
    for d in unique_density:
        for z in unique_zeta:
            for rf in unique_radfield:
                mask = (density == d) & (zeta == z) & (radfield == rf)
                if not mask.any():
                    continue
                classes = model_class[mask]
                if "not_equilibrized" in classes:
                    classification[(d, z, rf)] = "not_equilibrized"
                elif "bistable" in classes:
                    classification[(d, z, rf)] = "bistable"
                else:
                    classification[(d, z, rf)] = "stable"

    return classification, unique_density, unique_zeta, unique_radfield


# ===========================================================================
# Plot 2: Heating/cooling mechanisms time series
# ===========================================================================
# ===========================================================================
# Plot 3: Equilibrium temperature comparison
# ===========================================================================
def plot_equilibrium_comparison(data: Dict) -> plt.Figure:
    """Final and maximum gas temperature heatmaps for scenario_35 at T0=10 K.

    Left column: final temperature (last timestep) per (zeta × radfield) cell.
    Right column: maximum temperature reached per (zeta × radfield) cell.
    One row per density.
    """
    try:
        import seaborn as sns
    except ImportError:
        logger.warning("seaborn not available, skipping equilibrium heatmap")
        return None

    def _pow10_label(v):
        exp = int(round(np.log10(v)))
        return rf"$10^{{{exp}}}$"

    ref_name = "scenario_35" if "scenario_35" in data else list(data.keys())[0]
    ref_physics, ref_heating, _ref_chem, _ref_levpop, ref_params = data[ref_name]
    _, _, _, _, density, zeta, radfield = _extract_arrays(
        ref_physics, ref_heating, ref_params
    )
    unique_density = np.unique(density[density > 0])
    unique_zeta = np.unique(zeta[zeta >= 0])
    unique_radfield = np.unique(radfield[radfield >= 0])

    n_densities = min(len(unique_density), 6)
    n_cols = 2  # final temperature | max temperature
    n_rows = n_densities

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=PLOT3_FIGSIZE,
        squeeze=False,
        constrained_layout=True,
    )

    # Pull scenario_35 data (last timestep for final temperature)
    sc35_name = "scenario_35" if "scenario_35" in data else list(data.keys())[0]
    physics_7, heating_7, _chem_7, _levpop_7, params_7 = data[sc35_name]
    time_7, gas_temp_7, _av7, _it7, _d7, _z7, _rf7 = _extract_arrays(
        physics_7, heating_7, params_7
    )

    # Final temperature: last valid timestep per model
    final_temp_7 = np.array([
        gas_temp_7[i, time_7[i] > 0][-1] if (time_7[i] > 0).any() else np.nan
        for i in range(len(gas_temp_7))
    ])

    # vmin/vmax for left column from cold-start models only
    mask_cold = _it7 == COLD_TEMP
    valid_final = final_temp_7[mask_cold]
    valid_final = valid_final[np.isfinite(valid_final) & (valid_final > 0)]
    vmin = valid_final.min() if len(valid_final) > 0 else 1
    vmax = valid_final.max() if len(valid_final) > 0 else 100

    # Two-segment log norm shared by both columns
    norm_maxt = _TwoSegLogNorm(
        vmin=PLOT3_TMAX_VMIN, vcenter=PLOT3_TMAX_VCENTER, vmax=PLOT3_TMAX_VMAX
    )

    xtick_labels = [_pow10_label(rf) for rf in unique_radfield]
    ytick_labels = [_pow10_label(z) for z in unique_zeta]

    for d_idx in range(n_densities):
        dens_val = unique_density[d_idx]
        row = d_idx
        exp_d = int(round(np.log10(dens_val)))

        # --- Left: final temperature (last step, cold start) ---
        final_grid = np.full((len(unique_zeta), len(unique_radfield)), np.nan)
        for i, z in enumerate(unique_zeta):
            for j, rf in enumerate(unique_radfield):
                mask = (
                    (_d7 == dens_val) & (_z7 == z) & (_rf7 == rf) & (_it7 == COLD_TEMP)
                )
                if mask.any():
                    final_grid[i, j] = final_temp_7[mask][0]

        ax_eq = axes[row, 0]
        sns.heatmap(
            final_grid, ax=ax_eq, cmap=PLOT3_CMAP,
            norm=norm_maxt,
            annot=True, fmt=PLOT3_ANNOT_FMT,
            annot_kws={"fontsize": PLOT3_ANNOT_FONTSIZE},
            cbar=False,
            xticklabels=xtick_labels,
            yticklabels=ytick_labels,
        )
        ax_eq.set_aspect("auto")  # override seaborn's square-cell default
        ax_eq.invert_yaxis()
        if row == 0:
            ax_eq.set_title(r"Final temperature at $t=1$ Myr", fontsize=9)
        ax_eq.set_ylabel(
            rf"$n=10^{{{exp_d}}}$ cm$^{{-3}}$" "\n"
            r"CRIR $\zeta$ ($\zeta_0$)",
            fontsize=8,
        )
        ax_eq.set_xlabel(
            r"Radiation field $F_\mathrm{UV}$ (Habing)" if row == n_rows - 1 else ""
        )

        # --- Right: max temperature (cold start, all time) ---
        max_grid = np.full((len(unique_zeta), len(unique_radfield)), np.nan)
        for i, z in enumerate(unique_zeta):
            for j, rf in enumerate(unique_radfield):
                mask = (
                    (_d7 == dens_val) & (_z7 == z) & (_rf7 == rf) & (_it7 == COLD_TEMP)
                )
                for m in np.where(mask)[0]:
                    valid = time_7[m] > 0
                    if valid.any():
                        mt = float(np.max(gas_temp_7[m, valid]))
                        max_grid[i, j] = (
                            mt if np.isnan(max_grid[i, j])
                            else max(max_grid[i, j], mt)
                        )

        ax_mt = axes[row, 1]
        ax_mt.pcolormesh(max_grid, cmap=PLOT3_CMAP, norm=norm_maxt)
        for i in range(len(unique_zeta)):
            for j in range(len(unique_radfield)):
                val = max_grid[i, j]
                if np.isfinite(val):
                    ax_mt.text(
                        j + 0.5, i + 0.5, f"{val:.0f}",
                        ha="center", va="center",
                        fontsize=PLOT3_ANNOT_FONTSIZE,
                        color="white" if (0.299 * (_c := PLOT3_CMAP(norm_maxt(val)))[0] + 0.587 * _c[1] + 0.114 * _c[2]) < 0.5 else "black",
                    )
        ax_mt.set_xticks(np.arange(len(unique_radfield)) + 0.5)
        ax_mt.set_xticklabels(xtick_labels, fontsize=8)
        ax_mt.set_yticks(np.arange(len(unique_zeta)) + 0.5)
        ax_mt.set_yticklabels(ytick_labels, fontsize=8)
        ax_mt.set_ylabel("")
        if row == 0:
            ax_mt.set_title(r"Maximum temperature", fontsize=9)
        ax_mt.set_xlabel(
            r"Radiation field $F_\mathrm{UV}$ (Habing)" if row == n_rows - 1 else ""
        )

    # fig.suptitle(
    #     rf"Temperature for 35-coolant models with $T_0={COLD_TEMP}$ K",
    #     fontsize=11,
    # )
    return fig


# ===========================================================================
# Plot 4: Dominant mechanisms
# ===========================================================================
def plot_dominant_comparison(data: Dict) -> plt.Figure:
    """Dominant mechanism maps: rows = time snapshots, columns = density.

    Layout: 4 rows × 3 columns.
      Rows  : t = 10⁴ yr, 10⁵ yr, 10⁶ yr, peak-T snapshot
      Columns: n = 10², 10⁴, 10⁶ cm⁻³
    Each cell is a (ζ × χ) colour map with the interleaved convention:
      left half-pixel  = dominant cooling mechanism
      right half-pixel = dominant heating mechanism

    Dominance is the maximum instantaneous rate at the snapshot time.
    MolecularLine Cooling is expanded to its dominant sub-coolant.
    The legend lists only mechanisms that appear in the figure.
    """
    # Prefer scenario_35, fall back to first available
    ref_name = next(
        (n for n in data if "35" in n), list(data.keys())[0]
    )
    physics, heating, _chem, _levpop, params = data[ref_name]
    time_arr, gas_temp, _av, initial_temps, dens, z_arr, rf_arr = _extract_arrays(
        physics, heating, params
    )

    heat_mechs, cool_mechs = _discover_mechanisms(heating)
    heat_mechs = _sort_mechanisms(heat_mechs, HEATING_MECHANISM_ORDER)
    cool_mechs = _sort_mechanisms(cool_mechs, COOLING_MECHANISM_ORDER)

    unique_zeta = np.unique(z_arr[z_arr >= 0])
    unique_radfield = np.unique(rf_arr[rf_arr >= 0])
    nz = len(unique_zeta)
    nrf = len(unique_radfield)

    # Individual line coolants (exclude the MolecularLine aggregate)
    line_cool_mechs = [
        m for m in cool_mechs
        if " Line Cooling" in m and "MolecularLine" not in m
    ]

    # Row specs needed by the pre-pass and the render loop
    row_specs = [(t, False) for t in PLOT4_TIME_SNAPS] + [(None, True)]

    # Pass 1: find which mechanisms are actually dominant anywhere in this figure
    present_mechs: set = set()
    for _snap_yr, _use_peak in row_specs:
        for _dens_val in PLOT4_TARGET_DENSITIES:
            for _i, _z in enumerate(unique_zeta):
                for _j, _rf in enumerate(unique_radfield):
                    _mask = (
                        (dens == _dens_val)
                        & (initial_temps == PLOT4_TARGET_TEMP)
                        & (z_arr == _z)
                        & (rf_arr == _rf)
                    )
                    if not _mask.any():
                        continue
                    _m = int(np.where(_mask)[0][0])
                    _valid = time_arr[_m] > 0
                    if not _valid.any():
                        continue
                    _t = time_arr[_m, _valid]
                    _sidx = (
                        int(np.argmax(gas_temp[_m, _valid])) if _use_peak
                        else int(np.argmin(np.abs(_t - _snap_yr)))
                    )

                    def _pre_score(mn, _m=_m, _valid=_valid, _sidx=_sidx):
                        d = heating.sel(heating_var=mn).values[_m, _valid]
                        return float(d[_sidx]) if len(d) > _sidx else -np.inf

                    _bh = max(heat_mechs, key=_pre_score, default=None)
                    _bc = max(cool_mechs, key=_pre_score, default=None)
                    if _bc and "MolecularLine" in _bc and line_cool_mechs:
                        _bc = max(line_cool_mechs, key=_pre_score)
                    if _bh:
                        present_mechs.add(_bh)
                    if _bc:
                        present_mechs.add(_bc)

    _present_heat = [m for m in heat_mechs if m in present_mechs]
    # line_cool_mechs is already a subset of cool_mechs — do not add it again
    _present_cool = [m for m in cool_mechs if m in present_mechs and m not in heat_mechs]
    _hp = _make_palette(len(_present_heat))
    _cp = _make_palette(len(_present_cool), split=True)
    mech_to_color: Dict[str, tuple] = {m: _hp[k][0] for k, m in enumerate(_present_heat)}
    mech_to_color.update({m: _cp[k][0] for k, m in enumerate(_present_cool)})
    mech_to_hatch: Dict[str, str] = {m: _hp[k][1] for k, m in enumerate(_present_heat)}
    mech_to_hatch.update({m: _cp[k][1] for k, m in enumerate(_present_cool)})

    def _pow10_label(v):
        exp = int(round(np.log10(v))) if v >= 2 else int(round(v))
        return rf"$10^{{{exp}}}$" if v >= 2 else str(int(v))

    row_labels = [
        rf"$t = 10^{{{int(round(np.log10(t)))}}}$ yr" for t in PLOT4_TIME_SNAPS
    ] + [r"Peak $T$"]

    # Column specs: densities
    col_labels = [
        rf"$n = 10^{{{int(round(np.log10(dn)))}}}\ \mathrm{{cm}}^{{-3}}$"
        for dn in PLOT4_TARGET_DENSITIES
    ]

    n_rows = len(row_specs)
    n_cols = len(PLOT4_TARGET_DENSITIES)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=PLOT4_FIGSIZE, squeeze=False)

    for row, (snap_yr, use_peak_T) in enumerate(row_specs):
        for col, dens_val in enumerate(PLOT4_TARGET_DENSITIES):
            ax = axes[row, col]

            # Interleaved patches: 2*j = cooling (plain), 2*j+1 = heating (hatched)
            ax.set_xlim(0, 2 * nrf)
            ax.set_ylim(0, nz)

            for i, z in enumerate(unique_zeta):
                for j, rf in enumerate(unique_radfield):
                    mask = (
                        (dens == dens_val)
                        & (initial_temps == PLOT4_TARGET_TEMP)
                        & (z_arr == z)
                        & (rf_arr == rf)
                    )
                    if not mask.any():
                        continue

                    m_idx = int(np.where(mask)[0][0])
                    valid = time_arr[m_idx] > 0
                    if not valid.any():
                        continue

                    t = time_arr[m_idx, valid]

                    if use_peak_T:
                        snap_idx = int(np.argmax(gas_temp[m_idx, valid]))
                    else:
                        snap_idx = int(np.argmin(np.abs(t - snap_yr)))

                    def _score(mech_name: str) -> float:
                        d = heating.sel(heating_var=mech_name).values[m_idx, valid]
                        return float(d[snap_idx]) if len(d) > snap_idx else -np.inf

                    best_h = max(heat_mechs, key=_score, default=None)
                    best_c = max(cool_mechs, key=_score, default=None)

                    # Expand MolecularLine to dominant sub-coolant
                    if best_c and "MolecularLine" in best_c and line_cool_mechs:
                        best_c = max(line_cool_mechs, key=_score)

                    c_color = mech_to_color[best_c][:3] if best_c and best_c in mech_to_color else None
                    h_color = mech_to_color[best_h][:3] if best_h and best_h in mech_to_color else None
                    c_extra = mech_to_hatch.get(best_c, "") if best_c else ""
                    h_extra = mech_to_hatch.get(best_h, "") if best_h else ""

                    # Cooling: plain fill (left half)
                    ax.add_patch(mpl.patches.Rectangle(
                        (2 * j, i), 1, 1,
                        facecolor=c_color if c_color is not None else "white",
                        edgecolor="white", linewidth=0.3,
                        hatch=c_extra or None,
                    ))
                    if c_color is None:
                        ax.plot(2 * j + 0.5, i + 0.5, "x", color="black", ms=5, mew=1.5)
                    # Heating: hatched (right half)
                    ax.add_patch(mpl.patches.Rectangle(
                        (2 * j + 1, i), 1, 1,
                        facecolor=h_color if h_color is not None else "white",
                        edgecolor="white", linewidth=0.3,
                        hatch=("//" + h_extra) if h_color is not None else None,
                    ))
                    if h_color is None:
                        ax.plot(2 * j + 1.5, i + 0.5, "x", color="black", ms=5, mew=1.5)

            # Black borders between cooling/heating pairs and between zeta rows
            for _j in range(1, nrf):
                ax.axvline(2 * _j, color="black", lw=0.8, zorder=5)
            for _i in range(1, nz):
                ax.axhline(_i, color="black", lw=0.8, zorder=5)

            ax.set_xticks([2 * j + 1 for j in range(nrf)])
            ax.set_xticklabels(
                [_pow10_label(rf) for rf in unique_radfield], fontsize=7
            )
            # Y-axis labels centred in each row
            ax.set_yticks([_i + 0.5 for _i in range(nz)])
            ax.tick_params(axis="y", length=0)
            if col == 0:
                ax.set_yticklabels(
                    [_pow10_label(z) for z in unique_zeta], fontsize=7
                )
                ax.set_ylabel(
                    rf"{row_labels[row]}" "\n"
                    r"CRIR $\zeta$ ($\zeta_0$)",
                    fontsize=8,
                )
            else:
                ax.set_yticklabels([])
            if row == 0:
                ax.set_title(col_labels[col], fontsize=9)
            if row == n_rows - 1:
                ax.set_xlabel(r"Radiation field $F_\mathrm{UV}$ (Habing)", fontsize=8)

    # Legend — only mechanisms present in this figure
    legend_elements = []
    for mech in heat_mechs:
        if mech in present_mechs:
            legend_elements.append(
                mpl.patches.Patch(
                    facecolor=mech_to_color[mech], edgecolor="white",
                    hatch="//" + mech_to_hatch[mech],
                    label=f"H: {_clean_mechanism_label(mech)}")
            )
    for mech in cool_mechs:
        if mech in present_mechs:
            mech_label = (
                _format_line_cooling_species(mech) if mech in line_cool_mechs
                else _clean_mechanism_label(mech)
            )
            legend_elements.append(
                mpl.patches.Patch(
                    facecolor=mech_to_color[mech], edgecolor="white",
                    hatch=mech_to_hatch[mech] or None,
                    label=f"C: {mech_label}")
            )

    fig.legend(
        handles=legend_elements,
        loc="upper center",
        ncol=PLOT4_LEGEND_NCOL,
        bbox_to_anchor=(0.5, 1.06),
        fontsize=PLOT4_LEGEND_FONTSIZE,
        columnspacing=0.8,
        handlelength=2.5,
    )
    plt.tight_layout()
    return fig


# ===========================================================================
# Plot 5: 3-pane temperature + heating + cooling for high-rad high-zeta model
# ===========================================================================
def _clean_mechanism_label(name: str) -> str:
    """Clean mechanism name for display in legend."""
    name = name.replace(" Heating", "").replace(" Cooling", "")
    name = name.replace(" Line", "").replace("Line", "")
    name = name.replace("Emission", "").strip()
    # Shorten common prefixes
    renames = {
        "PhotoelectricBakes": "PE (Bakes)",
        "PhotoelectricWeingartner": "PE (Weingartner)",
        "H2Formation": r"H$_2$ Formation",
        "H2Photodissociation": r"H$_2$ Photodiss.",
        "H2FUVPumping": r"H$_2$ $F_\mathrm{UV}$ Pumping",
        "CarbonIonization": "C Ionization",
        "CosmicRay": "Cosmic Ray",
        "GasGrainCollisions": "Gas--Grain",
        "Chemical": "Chemical",
        "Turbulent": "Turbulent",
        "AtomicLineEmission": "Atomic",
        "H2CollisionallyInduced": r"H$_2$ Collisional Induced",
        "Compton": "Compton",
        "ContinuumEmission": "Continuum",
        "MolecularLine": "Molecular",
    }
    # Try exact match first, then substring
    if name in renames:
        return renames[name]
    for key, val in renames.items():
        if key in name:
            return val
    return name


def _format_species(species: str) -> str:
    """Format species name with proper chemical notation using standard LaTeX.
    
    Handles ionized species by adding ^+ for ions and ortho/para prefixes.
    """
    # Extract ortho/para prefix if present
    prefix = ""
    if species.startswith("o-"):
        prefix = "o-"
        species = species[2:]
    elif species.startswith("p-"):
        prefix = "p-"
        species = species[2:]
    
    # Handle ionized species
    if species.endswith("+"):
        base = species[:-1]
        species_labels = {
            "H": r"H$^+$",
            "C": r"C$^+$",
            "O": r"O$^+$",
            "N": r"N$^+$",
            "S": r"S$^+$",
            "Si": r"Si$^+$",
            "Fe": r"Fe$^+$",
            "He": r"He$^+$",
        }
        if base in species_labels:
            return prefix + species_labels[base]
        # Generic ionized species
        return prefix + base + r"$^+$"
    
    # Neutral species mapping
    species_labels = {
        "CO": "CO",
        "HCO": "HCO",
        "H2CO": r"H$_2$CO",
        "CH3OH": r"CH$_3$OH",
        "H2O": r"H$_2$O",
        "H2": r"H$_2$",
        "H": "H",
        "C": "C",
        "O": "O",
        "N": "N",
        "SI": "Si",
        "SIO": "SiO",
        "SIO2": r"SiO$_2$",
        "OH": "OH",
        "CH": "CH",
        "CN": "CN",
        "O2": r"O$_2$",
        "N2": r"N$_2$",
        "NH": "NH",
        "NH2": r"NH$_2$",
        "NH3": r"NH$_3$",
        "CH2": r"CH$_2$",
        "CH3": r"CH$_3$",
        "CH4": r"CH$_4$",
        "e-": r"e$^-$",
    }
    return prefix + species_labels.get(species, species)


def _format_line_cooling_species(coolant_name: str) -> str:
    """Extract species from line cooling mechanism name and format with proper notation."""
    # Extract species from "X Line Cooling" pattern
    species = coolant_name.replace(" Line Cooling", "")
    # Special cases
    remap = {
        "CH3CN_fullH2": "CH3CN",
    }
    species = remap.get(species, species)
    # Note: o- and p- prefixes are now preserved by _format_species
    return _format_species(species)


def _coolant_to_species(coolant_name: str) -> str:
    """Map a coolant line name to its chemistry column name."""
    # Extract species from "X Line Cooling" pattern
    species = coolant_name.replace(" Line Cooling", "")
    # ortho/para prefixed species map to the combined species
    if species.startswith("o-") or species.startswith("p-"):
        species = species[2:]
    # Special cases
    remap = {
        "CH3CN_fullH2": "CH3CN",
    }
    species = remap.get(species, species)
    return species


def plot_high_rad_zeta(data: Dict) -> plt.Figure:
    """4-pane summary for a single high-radiation, high-zeta model.

    Panel (a): Dust and gas temperature evolution
    Panel (b): Heating and cooling mechanisms (no line cooling),
               sorted by log-average importance
    Panel (c): Top 10 heating/cooling lines, sorted by log-average importance
    Panel (d): Abundances of the top 10 line coolant species
    """
    scenario_name = PLOT5_SCENARIO
    if scenario_name not in data:
        logger.warning(
            f"{scenario_name} not available, skipping plot 5"
        )
        return None

    physics, heating, chemistry, _levpop, params = data[scenario_name]
    time_arr, gas_temp, av, initial_temps, density, zeta, radfield = (
        _extract_arrays(physics, heating, params)
    )

    # Find matching model
    mask = (
        (density == PLOT5_TARGET_DENSITY)
        & (initial_temps == PLOT5_TARGET_TEMP)
        & (np.isclose(zeta, PLOT5_TARGET_ZETA))
        & (np.isclose(radfield, PLOT5_TARGET_RADFIELD))
    )
    if not mask.any():
        logger.warning(
            f"No model for target condition in {scenario_name}"
        )
        return None

    m = np.where(mask)[0][0]
    valid = time_arr[m] > 0
    t = time_arr[m, valid]

    # --- Log-average importance sorting ---
    FLOOR = 1e-40  # lower display boundary for rates

    def _log_avg_importance(mech):
        vals = np.abs(heating.sel(heating_var=mech).values[m, valid])
        pos = vals[vals > 0]
        if len(pos) == 0:
            return -np.inf
        return np.mean(np.log10(pos))

    def _touches_floor(mech):
        """True if the mechanism drops below FLOOR at any valid timestep."""
        vals = np.abs(heating.sel(heating_var=mech).values[m, valid])
        return np.any(vals < FLOOR)

    # Discover mechanisms
    heat_mechs, cool_mechs = _discover_mechanisms(heating)

    log_avg = {mc: _log_avg_importance(mc) for mc in heat_mechs + cool_mechs}

    # Split cooling into aggregate vs individual lines
    aggregate_cool = [
        mc for mc in cool_mechs if " Line Cooling" not in mc
    ]
    line_cool = [
        mc for mc in cool_mechs if " Line Cooling" in mc
    ]

    # Filter and sort by log-average importance (most important only)
    active_heat = sorted(
        [mc for mc in heat_mechs if log_avg[mc] > -np.inf],
        key=lambda mc: -log_avg[mc],
    )
    active_agg_cool = sorted(
        [mc for mc in aggregate_cool if log_avg[mc] > -np.inf],
        key=lambda mc: -log_avg[mc],
    )
    active_lines = sorted(
        [mc for mc in line_cool if log_avg[mc] > -np.inf],
        key=lambda mc: -log_avg[mc],
    )[:10]  # Top 10 lines

    def _starred_label(mc, prefix=""):
        """Add star to label if mechanism touches the floor."""
        label = _clean_mechanism_label(mc)
        star = r"$\star$" if _touches_floor(mc) else ""
        return f"{prefix}{label}{star}"

    # Filter mechanisms for panel (b): keep only those with values >= plot lower bound
    _b_lo = 1e-30
    active_heat_b = [
        mc for mc in active_heat
        if np.any(np.abs(heating.sel(heating_var=mc).values[m, valid]) >= _b_lo)
    ]
    active_agg_cool_b = [
        mc for mc in active_agg_cool
        if np.any(np.abs(heating.sel(heating_var=mc).values[m, valid]) >= _b_lo)
    ]

    # --- Color assignments — heating and cooling each reset to 0 ---
    _hp = _make_palette(len(active_heat_b))
    _cp = _make_palette(len(active_agg_cool_b), split=True)
    panel_b_colors = {mc: _hp[k][0] for k, mc in enumerate(active_heat_b)}
    panel_b_colors.update({mc: _cp[k][0] for k, mc in enumerate(active_agg_cool_b)})
    panel_b_hatch = {mc: _hp[k][1] for k, mc in enumerate(active_heat_b)}
    panel_b_hatch.update({mc: _cp[k][1] for k, mc in enumerate(active_agg_cool_b)})
    _lp = _make_palette(len(active_lines))
    line_colors = {mc: _lp[k][0] for k, mc in enumerate(active_lines)}
    line_hatch = {mc: _lp[k][1] for k, mc in enumerate(active_lines)}

    # Sample dark blue and red from cmcrameri
    # try:
    cmap_br = cmc.cm.roma
    color_blue = cmap_br(0.05)  # Dark blue from near start
    color_red = cmap_br(0.95)   # Dark red from near end
    # except:
    #    color_blue = "#0173B2"
    #    color_red = "#E63946"

    fig, axes = plt.subplots(
        5, 1,
        figsize=PLOT5_FIGSIZE,
        sharex=True,
        gridspec_kw={'height_ratios': [1, 2, 0.4, 2, 2]},
    )

    # --- Panel (a): Temperature evolution (scenario_35 only) ---
    ax_a = axes[0]

    # Gas temperature
    gas_vals = gas_temp[m, valid]
    gas_t_avg = np.mean(gas_vals[-5:])
    ax_a.plot(
        t, gas_vals, ls="-", lw=PLOT5_LINEWIDTH,
        color=color_red, label="Gas temperature",
    )
    ax_a.annotate(
        rf"$T_{{\mathrm{{gas}}}} = {gas_t_avg:.1f}$ K",
        xy=(t[-1], gas_vals[-1]),
        xytext=(-80, 10),
        textcoords="offset points", fontsize=7, color=color_red,
    )

    # Dust temperature
    sc_phys_vars = list(physics.coords["physics_var"].values)
    if "dustTemp" in sc_phys_vars:
        dust_vals = physics.sel(physics_var="dustTemp").values[m, valid]
        dust_t_avg = np.mean(dust_vals[-5:])
        ax_a.plot(
            t, dust_vals, ls="-", lw=PLOT5_LINEWIDTH,
            color=color_blue, label="Dust temperature",
        )
        ax_a.annotate(
            rf"$T_{{\mathrm{{dust}}}} = {dust_t_avg:.1f}$ K",
            xy=(t[-1], dust_vals[-1]),
            xytext=(-80, -14),
            textcoords="offset points", fontsize=7, color=color_blue,
        )

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(PLOT5_XLIM)
    ax_a.set_ylabel(r"Temperature (K)")
    ax_a.grid(True, alpha=PLOT5_GRID_ALPHA)
    ax_a.legend(fontsize=11, loc="best", ncol=2)
    ax_a.text(
        0.02, 0.95, r"a)",
        transform=ax_a.transAxes, fontsize=11, va="top",
    )

    # --- Panel (b): Heating + aggregate cooling (no line cooling) ---
    ax_b = axes[1]
    panel_b_handles = []
    for mc in active_heat_b:
        d = heating.sel(heating_var=mc).values[m, valid]
        line, = ax_b.plot(
            t, d, ls=":" if panel_b_hatch[mc] else "-", lw=PLOT5_LINEWIDTH,
            color=panel_b_colors[mc], label=f"H: {_clean_mechanism_label(mc)}",
        )
        panel_b_handles.append(line)
    for mc in active_agg_cool_b:
        d = heating.sel(heating_var=mc).values[m, valid]
        line, = ax_b.plot(
            t, d, ls=":" if panel_b_hatch[mc] else "--", lw=PLOT5_LINEWIDTH,
            color=panel_b_colors[mc], label=f"C: {_clean_mechanism_label(mc)}",
        )
        panel_b_handles.append(line)

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(PLOT5_XLIM)
    ax_b.set_ylim(1e-26, 1e-18)
    ax_b.set_ylabel(r"Cooling \& heating rate (erg s$^{-1}$ cm$^{-3}$)")
    ax_b.grid(True, alpha=PLOT5_GRID_ALPHA)
    ax_b.text(
        0.02, 0.95, r"b)",
        transform=ax_b.transAxes, fontsize=11, va="top",
    )


    # --- Legend axis for panel (b) ---
    ax_legend_b = axes[2]
    ax_legend_b.axis('off')
    if panel_b_handles:
        ax_legend_b.legend(
            handles=panel_b_handles,
            loc="center",
            ncol=3,
            fontsize=11,
            columnspacing=0.8,
            handlelength=2.0,
            frameon=False,
        )

    # --- Panel (c): Top 10 line coolants ---
    ax_c = axes[3]
    panel_c_handles = []
    for mc in active_lines:
        d = heating.sel(heating_var=mc).values[m, valid]
        line, = ax_c.plot(
            t, d, ls=":" if line_hatch[mc] else "-", lw=PLOT5_LINEWIDTH,
            color=line_colors[mc], label=_format_line_cooling_species(mc),
        )
        panel_c_handles.append(line)

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(PLOT5_XLIM)
    ax_c.set_ylim(1e-28, 1e-18)
    ax_c.set_ylabel(r"Cooling rate (erg s$^{-1}$ cm$^{-3}$)")
    ax_c.grid(True, alpha=PLOT5_GRID_ALPHA)
    ax_c.text(
        0.02, 0.95, r"c)",
        transform=ax_c.transAxes, fontsize=11, va="top",
    )

    # --- Panel (d): Abundances of top 10 line coolant species ---
    ax_d = axes[4]
    chem_vars = list(chemistry.coords["chem_var"].values)
    seen = set()
    top_species = []
    for mc in active_lines:
        sp = _coolant_to_species(mc)
        if sp not in seen:
            seen.add(sp)
            top_species.append((sp, mc))

    for sp, mc in top_species:
        col = sp if sp in chem_vars else None
        if col is None:
            for prefix in ["", "#"]:
                candidate = f"{prefix}{sp}"
                if candidate in chem_vars:
                    col = candidate
                    break
        if col is None:
            logger.warning(f"Species {sp} not in chemistry data")
            continue

        abund = chemistry.sel(chem_var=col).values[m, valid]
        ax_d.plot(
            t, abund, ls="-", lw=PLOT5_LINEWIDTH,
            color=line_colors[mc], label=_format_line_cooling_species(mc),
        )

    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlim(PLOT5_XLIM)
    ax_d.set_ylim(bottom=1e-12)
    ax_d.set_ylabel(r"Fractional abundance $x_i\;(-)$")
    ax_d.set_xlabel(PLOT5_XLABEL)
    ax_d.grid(True, alpha=PLOT5_GRID_ALPHA)
    ax_d.text(
        0.02, 0.95, r"d)",
        transform=ax_d.transAxes, fontsize=11, va="top",
    )

    # Legend at lower left of panel c
    if panel_c_handles:
        ax_c.legend(
            handles=panel_c_handles,
            loc="lower left",
            fontsize=11,
            ncol=4,
            columnspacing=0.8,
            handlelength=2.0,
        )
    plt.tight_layout(rect=[0, 0, 1, 1.0])
    return fig


# ===========================================================================
# Plot 6: Standalone dust temperature heatmaps
# ===========================================================================
def plot_dust_temperature(data: Dict) -> plt.Figure:
    """Show equilibrium dust temperature as (zeta x radfield) heatmaps.

    One panel per density. Uses scenario_35 (falls back to first available).
    """
    try:
        import seaborn as sns
    except ImportError:
        logger.warning("seaborn not available, skipping dust temperature plot")
        return None

    N_AVG = 5

    sc_name = "scenario_35" if "scenario_35" in data else list(data.keys())[0]
    physics, heating, _chem, _levpop, params = data[sc_name]

    sc_phys_vars = list(physics.coords["physics_var"].values)
    if "dustTemp" not in sc_phys_vars:
        logger.warning("No dustTemp column in physics data, skipping dust temperature plot")
        return None

    time_arr, _gas_temp, _av, initial_temps, density, zeta, radfield = _extract_arrays(
        physics, heating, params
    )
    unique_density = np.unique(density[density > 0])
    unique_zeta = np.unique(zeta[zeta >= 0])
    unique_radfield = np.unique(radfield[radfield >= 0])

    dust_temp_arr = physics.sel(physics_var="dustTemp").values
    eq_dust = np.array([
        np.mean(dust_temp_arr[i, time_arr[i] > 0][-N_AVG:])
        if (time_arr[i] > 0).sum() >= N_AVG else (
            dust_temp_arr[i, time_arr[i] > 0][-1] if (time_arr[i] > 0).any() else np.nan
        )
        for i in range(len(dust_temp_arr))
    ])

    n_densities = len(unique_density)
    fig, axes = plt.subplots(
        1, n_densities,
        figsize=(PLOT3_FIGSIZE[0] * n_densities / 2, PLOT3_FIGSIZE[1]),
        squeeze=False,
        constrained_layout=True,
    )

    # Pre-compute global min/max across all panels for consistent colorbar
    all_grids = []
    for dens_val in unique_density:
        g_tmp = np.full((len(unique_zeta), len(unique_radfield)), np.nan)
        for i, z in enumerate(unique_zeta):
            for j, rf in enumerate(unique_radfield):
                mask = (density == dens_val) & (zeta == z) & (radfield == rf) & (initial_temps == COLD_TEMP)
                if mask.any():
                    g_tmp[i, j] = eq_dust[mask][0]
        all_grids.append(g_tmp)
    all_vals = np.concatenate([g[np.isfinite(g)] for g in all_grids])
    global_min = float(np.min(all_vals)) if len(all_vals) > 0 else PLOT3_TMAX_VMIN
    global_max = float(np.max(all_vals)) if len(all_vals) > 0 else PLOT3_TMAX_VMAX

    for d_idx, (dens_val, grid) in enumerate(zip(unique_density, all_grids)):
        ax = axes[0, d_idx]
        g = sns.heatmap(
            grid, ax=ax, cmap=PLOT3_CMAP,
            norm=_TwoSegLogNorm(
                vmin=PLOT3_TMAX_VMIN, vcenter=PLOT3_TMAX_VCENTER, vmax=PLOT3_TMAX_VMAX
            ),
            annot=True, fmt=PLOT3_ANNOT_FMT,
            annot_kws={"fontsize": PLOT3_ANNOT_FONTSIZE},
            cbar=False,
            xticklabels=[f"{rf:.0f}" for rf in unique_radfield],
            yticklabels=[f"{z:.0f}" for z in unique_zeta],
        )
        if d_idx == n_densities - 1:
            # Build a colormap that covers only [global_min, global_max] by sampling
            # the original norm+cmap at 256 evenly-spaced temperatures in that range.
            # This ensures colorbar colors are pixel-identical to heatmap cell colors.
            norm_ref = _TwoSegLogNorm(vmin=PLOT3_TMAX_VMIN, vcenter=PLOT3_TMAX_VCENTER, vmax=PLOT3_TMAX_VMAX)
            temp_samples = np.linspace(global_min, global_max, 256)
            colors = plt.get_cmap(PLOT3_CMAP)(norm_ref(temp_samples))
            cmap_sliced = mpl.colors.LinearSegmentedColormap.from_list('dust_cb', colors)
            sm = mpl.cm.ScalarMappable(
                norm=mpl.colors.Normalize(vmin=global_min, vmax=global_max),
                cmap=cmap_sliced,
            )
            sm.set_array([])
            cbar = plt.colorbar(sm, ax=ax, label=r"Dust temperature (K)")
            raw_ticks = [10, 30, 100, 300, 500, 1000]
            tick_vals = [global_min] + [t for t in raw_ticks if global_min < t < global_max] + [global_max]
            cbar.set_ticks(tick_vals)  # data values, not normalized positions
            cbar.set_ticklabels([f"{t:.0f}" for t in tick_vals])
        s = f"{dens_val:.1e}".replace("e+0", "e").replace("e+", "e").replace("e-0", "e-")
        mant, exp = s.split("e")
        ax.set_title(rf"$n = {mant} \times 10^{{{int(exp)}}}$ cm$^{{-3}}$", fontsize=9)
        ax.set_xlabel(r"Radiation field $F_\mathrm{UV}$ (Habing)")
        ax.invert_yaxis()
        if d_idx == 0:
            ax.set_ylabel(r"CRIR $\zeta$ ($\zeta_0$)")

    # fig.suptitle(
    #     rf"Equilibrium Dust Temperature (cold model, $T_0 = {COLD_TEMP}$ K, last {N_AVG} steps)",
    #     fontsize=12, y=1.01,
    # )
    return fig


# ===========================================================================
# Plot 8: Thermal scenario classification maps
# ===========================================================================
# ===========================================================================
# Output utilities
# ===========================================================================
def save_figure(fig, name):
    """Save figure in both PDF and PNG formats."""
    for fmt in SAVE_FORMATS:
        dpi = SAVE_DPI_PDF if fmt == "pdf" else SAVE_DPI_PNG
        outfile = OUT_DIR / f"{name}.{fmt}"
        fig.savefig(outfile, format=fmt, dpi=dpi, bbox_inches="tight")
        logger.info(f"Saved {outfile}")


# ===========================================================================
# Main
# ===========================================================================
PLOT_FUNCTIONS = {
    1: ("figure_b_eq_comparison", plot_equilibrium_comparison),
    2: ("figure_b_dominant", plot_dominant_comparison),
    3: ("figure_b_high_rad_zeta", plot_high_rad_zeta),
    4: ("figure_b_dust_temp", plot_dust_temperature),
}


def generate_plots(which_plots=None):
    if which_plots is None:
        which_plots = list(PLOT_FUNCTIONS.keys())

    logger.info("Loading scenario data...")
    data = load_both_scenarios()

    for num in which_plots:
        name, func = PLOT_FUNCTIONS[num]
        logger.info(f"Generating plot {num}: {name}")
        fig = func(data)
        if fig is not None:
            save_figure(fig, name)
            plt.close(fig)
        else:
            logger.warning(f"Plot {num} returned None, skipping")


def main():
    parser = argparse.ArgumentParser(description="Generate Figure B comparison plots")
    parser.add_argument(
        "--which",
        type=int,
        nargs="+",
        choices=list(PLOT_FUNCTIONS.keys()),
        help="Which plots to generate (1-4), default: all",
    )
    args = parser.parse_args()
    generate_plots(which_plots=args.which)


if __name__ == "__main__":
    main()
