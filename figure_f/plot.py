import json
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

USE_TEX = os.environ.get("UCLCHEM_USE_TEX", "1") == "1"

import uclchem

# Publication-quality styling
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "lines.linewidth": 1.5,
        "text.usetex": USE_TEX,
        **({"text.latex.preamble": r"\usepackage{mhchem}"} if USE_TEX else {}),
    }
)

# Use cmcrameri colormap for publication quality (with fallback)
try:
    import cmcrameri as cmc
    CMAP_TEMPS = cmc.cm.vik  # Divergent colormap for better distinction
    CMAP_RXN = cmc.cm.roma
    _dens_cmap = cmc.cm.batlow
    HAS_CMCRAMERI = True
except ImportError:
    CMAP_TEMPS = plt.cm.RdBu_r  # Divergent fallback
    CMAP_RXN = plt.cm.tab10
    _dens_cmap = plt.cm.viridis
    HAS_CMCRAMERI = False

# Three density levels sampled from batlow at 0.2, 0.5, 0.8
_DENSITY_LEVELS = [1e2, 1e4, 1e6]
DENSITY_COLORS = {
    d: mpl.colors.to_hex(_dens_cmap(v))
    for d, v in zip(_DENSITY_LEVELS, [0.2, 0.5, 0.8])
}

# Generate temperature colors
TEMPERATURES_COLORS = {
    temp: mpl.colors.to_hex(CMAP_TEMPS(val))
    for temp, val in zip(
        [10, 30, 50, 75, 100, 200, 300],
        np.linspace(0.1, 0.9, 7)
    )
}

# ============================================================================
# CONFIGURATION - Edit parameters here to customize plots
# ============================================================================

# Data configuration
DATA_DIR = Path("data")
OUTPUT_DIR = Path(__file__).parent / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)
TEMPERATURES = [10, 30, 50, 75, 100, 200, 300]  # K
FIXED_DENSITY = 1e4  # cm^-3 (use this density for temperature comparison)
DEFAULT_SAMPLING_STEPS = 1  # Default sampling steps per decade to load

# Two-column paper dimensions (typical values in inches)
SINGLE_COLUMN_WIDTH = 3.5  # inches
DOUBLE_COLUMN_WIDTH = 7.0  # inches

# --- Figure 1: Solver Performance (focused on key statistics) ---
# Use 2x2 grid for 4 key DVODE statistics
SOLVER_FIG_SIZE = (DOUBLE_COLUMN_WIDTH, DOUBLE_COLUMN_WIDTH * 0.7)  # ~7x4.9 inches (2x2 grid)
SOLVER_FIG_DPI_PDF = 300
SOLVER_FIG_DPI_PNG = 150
SOLVER_GRIDSPEC = {"hspace": 0.30, "wspace": 0.25, "left": 0.10, "right": 0.95, "top": 0.92, "bottom": 0.10}

# Solver statistics to plot (in order) - Focused on key diagnostics
# Cumulative: EIGENVALUE_RATIO, NCFN, CPU_TIME
# Instantaneous: NQU
SOLVER_STATS = [
    ("EIGENVALUE_RATIO", "Stiffness (Eigenvalue Ratio)", "Ratio"),
    ("NCFN", "Convergence Failures", "Failures"),
    ("CPU_TIME", "Compute Time", "Time (s)"),
    ("NQU", "Method Order Used", "Order"),
]

# Common styling for all solver stat panels
SOLVER_PANEL_LINEWIDTH = 1.0
SOLVER_PANEL_ALPHA = 0.75
SOLVER_PANEL_GRID_ALPHA = 0.25
SOLVER_PANEL_GRID_LINEWIDTH = 0.5
SOLVER_PANEL_LABEL_FONTSIZE = 8
SOLVER_PANEL_TITLE_FONTSIZE = 9
SOLVER_PANEL_TICK_FONTSIZE = 7
SOLVER_PANEL_LEGEND_FONTSIZE = 6
SOLVER_PANEL_LEGEND_NCOL = 2

# --- Appendix solver figure (b, c, d panels only) ---
SOLVER_APPENDIX_STATS = [
    ("NCFN", "Convergence Failures", "Failures"),
    ("CPU_TIME", "Compute Time", "Time (s)"),
    ("NQU", "Method Order Used", "Order"),
]
SOLVER_APPENDIX_FIG_SIZE = (SINGLE_COLUMN_WIDTH, SINGLE_COLUMN_WIDTH * 1.85)  # ~3.5x6.5 in (3×1, shared x)
SOLVER_APPENDIX_GRIDSPEC = {"hspace": 0.10, "wspace": 0.30, "left": 0.22, "right": 0.97, "top": 0.79, "bottom": 0.11}

# --- Runtime benchmark figure ---
BENCHMARK_DIR = Path("benchmarks")
RUNTIME_AND_STIFFNESS_FIG_SIZE = (SINGLE_COLUMN_WIDTH, SINGLE_COLUMN_WIDTH * 2.1)  # ~3.5x7.35 in (2×1 single column)
RUNTIME_FIG_DPI_PDF = 300
RUNTIME_FIG_DPI_PNG = 150
RUNTIME_MARKER = "o"
RUNTIME_MARKERSIZE = 4
RUNTIME_CAPSIZE = 3
RUNTIME_GRID_ALPHA = 0.25
RUNTIME_LABEL_FONTSIZE = 8
RUNTIME_TICK_FONTSIZE = 7
RUNTIME_LEGEND_FONTSIZE = 6

# --- Stiffness ratio figure ---
STIFFNESS_FIG_SIZE = (DOUBLE_COLUMN_WIDTH, DOUBLE_COLUMN_WIDTH * 0.5)  # ~7x3.5 in
STIFFNESS_FIG_DPI_PDF = 300
STIFFNESS_FIG_DPI_PNG = 150
STIFFNESS_LINEWIDTH = 1.0
STIFFNESS_ALPHA = 0.8
STIFFNESS_GRID_ALPHA = 0.25
STIFFNESS_LABEL_FONTSIZE = 8
STIFFNESS_TICK_FONTSIZE = 7
STIFFNESS_LEGEND_FONTSIZE = 6

# --- Figure 2: Rates Deep Dive (3 panels) ---
# Use single column width (constrained_layout will adjust height as needed for legends)
RATES_FIG_SIZE = (SINGLE_COLUMN_WIDTH, SINGLE_COLUMN_WIDTH * 2.25)  # ~3.5x7 inches
RATES_FIG_DPI_PDF = 300
RATES_FIG_DPI_PNG = 300
RATES_ANALYZE_SPECIES = "HCO+"
RATES_ANALYZE_TEMP = 75  # K
RATES_N_TOP_REACTIONS = 5  # Deprecated - now using threshold-based filtering
RATES_FILTER_WINDOW = (1e3, 1e6)  # Analysis window for filtering reactions
RATES_FILTER_THRESHOLD = 0.1  # Include reactions > threshold × max_rate at any timestep
RATES_MAX_SPECIES_SHOW = 100
RATES_SUPTITLE_FONTSIZE = 10
RATES_SUPTITLE_Y = 0.98

# Panel A: Species abundances
RATES_A_YLABEL = "Relative Abundance $x_i(-)$"
RATES_A_TITLE = "a)"
RATES_A_XLIM = (1e3, 1e6)
RATES_A_YLIM = (1e-15, 1e-3)
RATES_A_XSCALE = "log"
RATES_A_YSCALE = "log"
RATES_A_TARGET_LINEWIDTH = 1.5  # Linewidth for target species (HCO+)
RATES_A_TARGET_COLOR = "black"
RATES_A_TARGET_ALPHA = 0.9
RATES_A_PRODUCT_LINEWIDTH = 1.3  # Linewidth for reactant species (determines reaction rate)
RATES_A_PRODUCT_ALPHA = 0.9  # Alpha for reactant species
RATES_A_OTHER_LINEWIDTH = 1.0
RATES_A_OTHER_ALPHA = 0.5  # Reduced alpha for non-reactant species (products only)
RATES_A_LEGEND_FONTSIZE = 7
RATES_A_LEGEND_NCOL = 4
RATES_A_LEGEND_LOC = "lower center"
RATES_A_LEGEND_BBOX_TO_ANCHOR = (-0.25, 1.01, 1.25, 0.30)  # (x, y) for legend placement
RATES_A_LEGEND_MODE = "expand"
RATES_A_GRID_ALPHA = 0.25
RATES_A_GRID_LINEWIDTH = 0.5
RATES_A_LABEL_FONTSIZE = 9
RATES_A_TITLE_FONTSIZE = 10
RATES_A_TICK_FONTSIZE = 8

# Panel B: Reaction rates bar plot (middle panel)
RATES_B_XLABEL = "Time (yr)"
RATES_B_YLABEL = r"Reaction rate $r_i(\mathrm{cm}^{-3} \mathrm{s}^{-1})$"
RATES_B_TITLE = "c)"
RATES_B_XLIM = (1e3, 1e6)
RATES_B_YLIM = (1e-20, 1e-16)
RATES_B_XSCALE = "log"
RATES_B_YSCALE = "log"
RATES_B_LINEWIDTH = 1.0
RATES_B_ALPHA = 0.85
RATES_B_RXN_LABEL_MAXLEN = 30  # Max length for reaction string in label
RATES_B_LEGEND_FONTSIZE = 5
RATES_B_LEGEND_BBOX = (0.0, 0.01, 1.0, 0.45)  # inside lower portion of rates panel
RATES_B_LEGEND_LOC = "lower center"
RATES_B_LEGEND_MODE = "expand"
RATES_B_LEGEND_NCOL = 2
RATES_B_GRID_ALPHA = 0.25
RATES_B_GRID_LINEWIDTH = 0.5
RATES_B_LABEL_FONTSIZE = 9
RATES_B_TITLE_FONTSIZE = 10
RATES_B_TICK_FONTSIZE = 8
RATES_B_FILTER_FREEZE = True  # Filter out freeze reactions

# Panel C: Production and destruction rates (bottom panel)
RATES_C_TITLE = "b)"
RATES_C_XLABEL = "Reaction"
RATES_C_YLABEL = r"Rate constant $k_i (\mathrm{cm}^3 \mathrm{s}^{-1})$"
RATES_C_XSCALE = "linear"
RATES_C_YSCALE = "log"
RATES_C_LINEWIDTH = 0.0
RATES_C_LABEL_FONTSIZE = 9
RATES_C_TITLE_FONTSIZE = 10
RATES_C_TICK_FONTSIZE = 7
RATES_C_GRID_ALPHA = 0.25
RATES_C_GRID_LINEWIDTH = 0.5
RATES_C_BAR_WIDTH = 0.6
RATES_C_PROD_COLOR = "#1f77b4"  # blue
RATES_C_DEST_COLOR = "#ff7f0e"  # orange

# --- Figure 3: All Reactions Overview (2 panels side-by-side) ---
RATES_ALL_FIG_SIZE = (DOUBLE_COLUMN_WIDTH, SINGLE_COLUMN_WIDTH * 0.8)  # ~7x2.8 inches
RATES_ALL_DPI_PDF = 300
RATES_ALL_DPI_PNG = 300
RATES_ALL_XLIM = (1e3, 1e6)  # Display window for x-axis
RATES_ALL_YLIM = (1e-29, 1e-15)  # Y-axis limits (None = auto)
RATES_ALL_FILTER_WINDOW = (1e3, 1e6)  # Analysis window for filtering reactions
RATES_ALL_FILTER_THRESHOLD = 0.1  # Include reactions > threshold × max_rate at any timestep
RATES_ALL_ALPHA_MIN = 0.15  # Min alpha for least important reactions
RATES_ALL_ALPHA_MAX = 0.95  # Max alpha for most important reactions
RATES_ALL_LINEWIDTH = 1.0
RATES_ALL_LEGEND_FONTSIZE = 5
RATES_ALL_LEGEND_NCOL = 3
RATES_ALL_LEGEND_Y = 1.5  # Y position for legend (higher = more space below)

# --- Figure 4: Chemistry Convergence (comparing sampling resolutions) ---
CHEM_CONV_FIG_SIZE = (DOUBLE_COLUMN_WIDTH, DOUBLE_COLUMN_WIDTH * 0.8)  # ~7x5.6 inches
CHEM_CONV_DPI_PDF = 300
CHEM_CONV_DPI_PNG = 150
CHEM_CONV_TEMP = 75  # K - temperature for comparison
CHEM_CONV_DENS = 1e4  # cm^-3 - density for comparison (same as FIXED_DENSITY)
CHEM_CONV_XLIM = (1e-1, 1e6)  # Time range to display
CHEM_CONV_LINEWIDTH = 1.5
CHEM_CONV_ALPHA = 0.8
CHEM_CONV_GRID_ALPHA = 0.25
CHEM_CONV_GRID_LINEWIDTH = 0.5
CHEM_CONV_LABEL_FONTSIZE = 9
CHEM_CONV_TITLE_FONTSIZE = 10
CHEM_CONV_TICK_FONTSIZE = 8
CHEM_CONV_LEGEND_FONTSIZE = 8
CHEM_CONV_GRIDSPEC = {"hspace": 0.30, "wspace": 0.25, "left": 0.08, "right": 0.98, "top": 0.94, "bottom": 0.08}

# Key species to compare (abundant and chemically important)
CHEM_CONV_SPECIES = ["CO", "H2O", "HCO+", "NH3", "CH4", "H3+"]

# --- Figure 5: Jacobian Matrix Structure ---
JACOBIAN_FIG_SIZE = (SINGLE_COLUMN_WIDTH, SINGLE_COLUMN_WIDTH * 1.3)  # Taller for 2 panels
JACOBIAN_DPI_PDF = 300
JACOBIAN_DPI_PNG = 150
JACOBIAN_TIME = 1e4  # Years - timestep to visualize
JACOBIAN_TEMP = 75  # K
JACOBIAN_DENS = 1e4  # cm^-3
JACOBIAN_HEIGHT_RATIOS = [3, 1]  # Jacobian:abundance ratio
JACOBIAN_ABUNDANCE_LINEWIDTH = 1.5
JACOBIAN_ABUNDANCE_ALPHA = 0.8
JACOBIAN_ABUNDANCE_VLINE_COLOR = 'red'
JACOBIAN_ABUNDANCE_VLINE_LINESTYLE = '--'
JACOBIAN_ABUNDANCE_VLINE_LINEWIDTH = 1.5
JACOBIAN_ABUNDANCE_VLINE_ALPHA = 0.7
JACOBIAN_ABUNDANCE_XLIM = (1e0, 1e6)
JACOBIAN_ABUNDANCE_YLIM = (1e-13, 1e-4)
JACOBIAN_ABUNDANCE_LABEL_FONTSIZE = 8
JACOBIAN_ABUNDANCE_TICK_FONTSIZE = 7
JACOBIAN_ABUNDANCE_LEGEND_FONTSIZE = 7

def model_file_path(temp, dens, steps=DEFAULT_SAMPLING_STEPS):
    """Generate model file path."""
    return DATA_DIR / f"model_{int(temp)}K_{dens:.0e}_{int(steps)}steps.h5"


def compute_jacobian(
    flux_row, abun_row, incidence, reactant_mask
):
    """Compute Jacobian matrix at a single timestep.

    J[i, j] = Σ_r incidence[i, r] * dr_dn[r, j]
    where dr_dn[r, j] = flux[r] / abun[j] for reactant j of reaction r.

    Parameters
    ----------
    flux_row : numpy.ndarray
        Reaction fluxes at one timestep (n_reactions,)
    abun_row : numpy.ndarray
        Species abundances at one timestep (n_species,)
    incidence : numpy.ndarray
        Incidence matrix (n_reactions, n_species)
    reactant_mask : numpy.ndarray
        Boolean mask for reactants (n_reactions, n_species)

    Returns
    -------
    numpy.ndarray
        Jacobian matrix (n_species, n_species)
    """
    # Compute dr/dn: dr_dn[r, j] = flux[r] / abun[j] * reactant_mask[r, j]
    safe_abun = np.where(np.abs(abun_row) > 1e-40, abun_row, np.inf)
    dr_dn = (flux_row[:, np.newaxis] / safe_abun[np.newaxis, :]) * reactant_mask
    np.nan_to_num(dr_dn, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    # J = incidence.T @ dr_dn
    incidence_T = incidence.T
    J = incidence_T @ dr_dn

    return J


def compute_jacobian_eigenvalues(J):
    """Compute eigenvalue ratio and maximum eigenvalue for a Jacobian matrix.

    Parameters
    ----------
    J : numpy.ndarray
        Jacobian matrix (n_species, n_species)

    Returns
    -------
    tuple of (float, float)
        (|λ_max| / |λ_min|, |λ_max|), or (nan, nan) if computation fails
    """
    from scipy import linalg

    try:
        eigenvalues = linalg.eigvals(J)
    except linalg.LinAlgError:
        return np.nan, np.nan

    eig_abs = np.abs(eigenvalues)
    eig_abs = eig_abs[np.isfinite(eig_abs) & (eig_abs > 1e-40)]

    if len(eig_abs) > 1:
        return np.max(eig_abs) / np.min(eig_abs), np.max(eig_abs)
    else:
        return 1.0, np.nan


_JAC_CACHE_DIR = DATA_DIR / "jac_cache"
if DATA_DIR.exists():
    _JAC_CACHE_DIR.mkdir(exist_ok=True)


def _jacobian_cache_path(phys_df, chem_df, rates_df):
    """Return a cache file path based on a hash of the input data shapes and first/last rows."""
    import hashlib
    key = (
        phys_df.shape,
        chem_df.shape,
        rates_df.shape,
        phys_df.iloc[0].values.tobytes(),
        phys_df.iloc[-1].values.tobytes(),
    )
    h = hashlib.md5(str(key).encode()).hexdigest()[:12]
    return _JAC_CACHE_DIR / f"jac_{h}.npz"


def rate_constants_to_jacobian_eigenvalues(
    phys_df, chem_df, rates_df, network
):
    """Compute Jacobian eigenvalue ratios using UCLCHEM network infrastructure.

    For each reaction with flux r, computes ∂r/∂n_j = r/n_j for each reactant j,
    then builds the Jacobian J_ij = Σ_r (incidence[r,i] * ∂r/∂n_j).

    Parameters
    ----------
    phys_df : DataFrame
        Physical conditions
    chem_df : DataFrame
        Species abundances
    rates_df : DataFrame
        Rate constants
    network : Network
        Reaction network

    Returns
    -------
    numpy.ndarray
        Eigenvalue ratio at each timestep
    """
    cache_path = _jacobian_cache_path(phys_df, chem_df, rates_df)
    if cache_path.exists():
        cached = np.load(cache_path)
        return cached["eigenvalue_ratios"], cached["eigenvalue_max"]

    from uclchem.analysis import construct_incidence, rate_constants_to_dy_and_rates

    # Get species and reactions from network
    species = network.get_species_list()
    reactions = network.get_reaction_list()

    # Compute rates using existing UCLCHEM infrastructure
    dy, flux = rate_constants_to_dy_and_rates(
        phys_df, chem_df, rates_df, network=network
    )

    # Construct incidence matrix
    incidence = construct_incidence(species, reactions)

    # Precompute reactant mask: reactant_mask[r, j] = True if species j is a reactant in reaction r
    species_names = [s.get_name() for s in species]
    n_species = len(species_names)
    name_to_idx = {name: i for i, name in enumerate(species_names)}
    n_reactions_network = len(reactions)
    reactant_mask = np.zeros((n_reactions_network, n_species), dtype=bool)
    for r_idx, reaction in enumerate(reactions):
        for reactant_j in reaction.get_sorted_reactants():
            if reactant_j in name_to_idx:
                reactant_mask[r_idx, name_to_idx[reactant_j]] = True

    # Drop "Point" column if present (carried over from rates_df)
    if "Point" in flux.columns:
        flux = flux.drop(columns=["Point"])

    # Use flux column names to identify network vs swap columns.
    # rate_constants_to_dy_and_rates may produce fewer network columns than
    # len(reactions) if rate_constants has fewer columns (e.g. 82 vs 83
    # SURFSWAP slots). Use SWAP_GEOMETRIC marker to split reliably.
    swap_col_mask = flux.columns.str.contains("SWAP_GEOMETRIC")
    n_network_in_flux = int((~swap_col_mask).sum())
    n_swap = int(swap_col_mask.sum())

    # Truncate incidence/reactant_mask to match actual network columns in flux
    incidence = incidence[:n_network_in_flux]
    reactant_mask = reactant_mask[:n_network_in_flux]

    if n_swap > 0:
        # Parse swap columns directly from flux to get correct ordering
        swap_cols = flux.columns[swap_col_mask]
        swap_incidence = np.zeros((n_swap, n_species), dtype=np.int8)
        swap_reactant_mask = np.zeros((n_swap, n_species), dtype=bool)
        for s_idx, col_name in enumerate(swap_cols):
            # Column names like "@C + BULKSWAP_GEOMETRIC -> #C" or "#C + SURFSWAP_GEOMETRIC -> @C"
            parts = col_name.split(" -> ")
            if len(parts) == 2:
                reactant_name = parts[0].split(" + ")[0].strip()
                product_name = parts[1].strip()
                if reactant_name in name_to_idx:
                    swap_incidence[s_idx, name_to_idx[reactant_name]] = -1
                    swap_reactant_mask[s_idx, name_to_idx[reactant_name]] = True
                if product_name in name_to_idx:
                    swap_incidence[s_idx, name_to_idx[product_name]] = 1

        incidence = np.vstack([incidence, swap_incidence])
        reactant_mask = np.vstack([reactant_mask, swap_reactant_mask])

    # Convert to numpy arrays for vectorized computation
    flux_all = flux.values  # (n_timesteps, n_reactions + n_swap)
    abun_all = chem_df[species_names].values  # (n_timesteps, n_species)

    eigenvalue_ratios = np.empty(len(phys_df))
    eigenvalue_max = np.empty(len(phys_df))

    # Compute eigenvalue ratio per timestep using helper functions
    for idx in tqdm(range(len(phys_df)), desc="Jacobian eigenvalues", unit="step", leave=False):
        J = compute_jacobian(flux_all[idx], abun_all[idx], incidence, reactant_mask)
        eigenvalue_ratios[idx], eigenvalue_max[idx] = compute_jacobian_eigenvalues(J)

    np.savez(cache_path, eigenvalue_ratios=eigenvalue_ratios, eigenvalue_max=eigenvalue_max)
    return eigenvalue_ratios, eigenvalue_max


def compute_eigenvalue_ratio_from_timescales(chem_df, dy_df):
    """Compute approximate Jacobian eigenvalue ratio from chemical timescales.

    For chemical systems, eigenvalues λ ≈ -1/τ where τ = |y/(dy/dt)| is the timescale.
    The stiffness ratio |λ_max|/|λ_min| ≈ τ_max/τ_min.

    Parameters
    ----------
    chem_df : DataFrame
        Species abundances (y)
    dy_df : DataFrame
        Time derivatives (dy/dt)

    Returns
    -------
    numpy.ndarray
        Eigenvalue ratio at each timestep
    """
    eigenvalue_ratios = []

    for idx in range(len(chem_df)):
        abundances = chem_df.iloc[idx]
        derivatives = dy_df.iloc[idx]

        # Compute timescales: τ = |y / (dy/dt)|
        timescales = []
        for species in abundances.index:
            if species in derivatives.index:
                y = abundances[species]
                dydt = derivatives[species]

                # Filter out very small values to avoid numerical issues
                if abs(y) > 1e-30 and abs(dydt) > 1e-40:
                    tau = abs(y / dydt)
                    if np.isfinite(tau) and tau > 0:
                        timescales.append(tau)

        if len(timescales) > 1:
            # Eigenvalue ratio ≈ timescale ratio
            ratio = max(timescales) / min(timescales)
        else:
            ratio = 1.0

        eigenvalue_ratios.append(ratio)

    return np.array(eigenvalue_ratios)


def load_model_data(temp, dens, steps=DEFAULT_SAMPLING_STEPS):
    """Load model and return dataframes.

    Parameters
    ----------
    temp : float
        Temperature in K
    dens : float
        Density in cm^-3
    steps : int
        Sampling steps per decade (default: 100)

    Returns
    -------
    tuple
        (physics_df, chemistry_df, rates_df, stats_df) or None if loading fails
    """
    model_file = model_file_path(temp, dens, steps)
    if not model_file.exists():
        print(f"Warning: Model file not found: {model_file}")
        return None

    try:
        model = uclchem.model.load_model(file=str(model_file), name="model")
        dfs = model.get_dataframes(
            point=0, joined=False, with_rate_constants=True, with_stats=True
        )
        # dfs returns: [physics, chemistry, rates, stats]
        if len(dfs) >= 4:
            return dfs[0], dfs[1], dfs[2], dfs[3]
        else:
            print(f"Warning: Not enough dataframes for T={temp}K, n={dens}")
            return None
    except Exception as e:
        print(f"Error loading model T={temp}K, n={dens}: {e}")
        return None


def plot_runtime_and_stiffness():
    """Combined figure: (a) model wall-clock runtime and (b) Jacobian stiffness vs time.

    Top panel    – mean runtime per (temperature, density) on a log temperature axis.
    Bottom panel – Jacobian eigenvalue ratio vs time for all (temperature, density) pairs.
    Both panels share the same temperature colormap and density linestyle convention.
    """
    import json as _jsona

    from uclchem.makerates.network import Network

    densities = [1e2, 1e4, 1e6]
    linestyle_map = {1e2: '-', 1e4: '--', 1e6: ':'}
    density_labels = {
        1e2: r'$n_\mathrm{H}=10^2\ \mathrm{cm}^{-3}$',
        1e4: r'$n_\mathrm{H}=10^4\ \mathrm{cm}^{-3}$',
        1e6: r'$n_\mathrm{H}=10^6\ \mathrm{cm}^{-3}$',
    }
    density_colors = DENSITY_COLORS
    marker_map = {1e2: 'o', 1e4: 'o', 1e6: 'o'}
    lambda_max_marker = 'D'  # diamond to distinguish λ_max from wall-clock dots

    fig, (ax_rt, ax_st) = plt.subplots(2, 1, figsize=RUNTIME_AND_STIFFNESS_FIG_SIZE)
    # fig.subplots_adjust(left=0.18, right=0.97, bottom=0.09, top=0.97, hspace=0.32)

    # ------------------------------------------------------------------ #
    # Top panel – runtime
    # ------------------------------------------------------------------ #
    latest = BENCHMARK_DIR / "benchmarks_latest.json"
    if latest.exists():
        with open(latest) as f:
            results = json.load(f)

        for dens in densities:
            color = density_colors[dens]
            means, x_vals = [], []
            for temp in TEMPERATURES:
                key = f"T{int(temp)}_n{dens:.0e}_s1"
                means.append(np.mean(results[key]["times"]) if
                             key in results and results[key]["times"] else np.nan)
                x_vals.append(temp)
            ax_rt.plot(x_vals, means,
                       marker=marker_map[dens], color=color,
                       markersize=RUNTIME_MARKERSIZE + 1,
                       linewidth=0.8, linestyle='-',
                       zorder=3)

        ax_rt.set_xscale("log")
        ax_rt.set_yscale("log")
        ax_rt.set_xticks(TEMPERATURES)
        ax_rt.set_xticklabels([str(t) for t in TEMPERATURES],
                              fontsize=RUNTIME_TICK_FONTSIZE, rotation=45, ha='right')
        ax_rt.set_xlabel("Temperature (K)", fontsize=RUNTIME_LABEL_FONTSIZE)
        ax_rt.set_ylabel("Wall-clock time (s)", fontsize=RUNTIME_LABEL_FONTSIZE)
        ax_rt.grid(True, alpha=RUNTIME_GRID_ALPHA, linewidth=SOLVER_PANEL_GRID_LINEWIDTH)
        ax_rt.tick_params(labelsize=RUNTIME_TICK_FONTSIZE)
    else:
        ax_rt.text(0.5, 0.5, 'No benchmark data\nRun python run.py --benchmark',
                   transform=ax_rt.transAxes, ha='center', va='center',
                   fontsize=RUNTIME_LABEL_FONTSIZE, color='0.5')
    ax_rt.text(0.02, 0.97, 'a)', transform=ax_rt.transAxes,
               fontsize=SOLVER_PANEL_TITLE_FONTSIZE, fontweight='bold',
               va='top', ha='left')

    # ------------------------------------------------------------------ #
    # Bottom panel – stiffness
    # Collect median λ_max per (temp, dens) for the top panel dual axis.
    # ------------------------------------------------------------------ #
    print("  Computing eigenvalue ratios for stiffness panel...")
    network = Network.from_csv()
    lambda_max_medians = {}  # (temp, dens) -> max |λ_max| across time
    for temp in tqdm(TEMPERATURES, desc="Stiffness ratios", unit="T"):
        color = TEMPERATURES_COLORS.get(temp, "#333333")
        for dens in densities:
            data = load_model_data(temp, dens, steps=1)
            if data is None:
                continue
            phys_df, chem_df, rates_df, stats_df = data
            eigenvalue_ratios, eigenvalue_max = rate_constants_to_jacobian_eigenvalues(
                phys_df, chem_df, rates_df, network
            )
            mask = phys_df["Time"] > 0
            ax_st.plot(phys_df["Time"][mask], eigenvalue_ratios[mask],
                       color=color, linestyle=linestyle_map[dens],
                       linewidth=STIFFNESS_LINEWIDTH, alpha=STIFFNESS_ALPHA)
            lambda_max_medians[(temp, dens)] = np.nanmax(eigenvalue_max[mask])

    ax_st.set_xscale("log")
    ax_st.set_yscale("log")
    ax_st.set_xlabel("Time (yr)", fontsize=STIFFNESS_LABEL_FONTSIZE)
    ax_st.set_ylabel(r"Eigenvalue ratio $|\lambda_{\max}| / |\lambda_{\min}|$",
                     fontsize=STIFFNESS_LABEL_FONTSIZE)
    ax_st.grid(True, alpha=STIFFNESS_GRID_ALPHA, linewidth=SOLVER_PANEL_GRID_LINEWIDTH)
    ax_st.tick_params(labelsize=STIFFNESS_TICK_FONTSIZE)
    ax_st.text(0.02, 0.97, 'b)', transform=ax_st.transAxes,
               fontsize=SOLVER_PANEL_TITLE_FONTSIZE, fontweight='bold',
               va='top', ha='left')

    # ------------------------------------------------------------------ #
    # Top panel dual axis – median |λ_max| vs temperature (right y-axis)
    # ------------------------------------------------------------------ #
    ax_lmax = ax_rt.twinx()
    for dens in densities:
        color = density_colors[dens]
        x_vals = [t for t in TEMPERATURES if (t, dens) in lambda_max_medians]
        y_vals = [lambda_max_medians[(t, dens)] for t in x_vals]
        ax_lmax.plot(x_vals, y_vals,
                     marker=lambda_max_marker, color=color,
                     markersize=RUNTIME_MARKERSIZE + 1,
                     linewidth=0.8, linestyle='--',
                     alpha=0.7, zorder=2)
    ax_lmax.set_yscale("log")
    ax_lmax.set_ylabel(r"Max $|\lambda_{\max}|$ (s$^{-1}$)",
                       fontsize=RUNTIME_LABEL_FONTSIZE)
    ax_lmax.tick_params(labelsize=RUNTIME_TICK_FONTSIZE)

    # ------------------------------------------------------------------ #
    # Panel a legend – density (colors + markers), lower left
    # Wall-clock: filled dot; λ_max: diamond
    # ------------------------------------------------------------------ #
    rt_dens_handles = [
        plt.Line2D([0], [0], color=density_colors[d], linewidth=1.2,
                   linestyle='-', marker='o',
                   markersize=RUNTIME_MARKERSIZE + 1,
                   label=density_labels[d])
        for d in densities
    ]
    lmax_handle = plt.Line2D([0], [0], color='0.4', linewidth=0.8,
                             linestyle='--', marker=lambda_max_marker,
                             markersize=RUNTIME_MARKERSIZE + 1,
                             label=r"Max $|\lambda_{\max}|$")
    ax_rt.legend(
        handles=rt_dens_handles + [lmax_handle],
        fontsize=STIFFNESS_LEGEND_FONTSIZE,
        loc='lower left',
        framealpha=0.9,
        handlelength=1.4,
        columnspacing=0.6,
        handletextpad=0.4,
        borderpad=0.5,
    )

    # ------------------------------------------------------------------ #
    # Panel b legend – temperature colors + density linestyles, bottom centre, 3 cols
    # ------------------------------------------------------------------ #
    temp_handles = [
        plt.Line2D([0], [0], color=TEMPERATURES_COLORS.get(t, '#333'), linewidth=1.4,
                   linestyle='-', label=f"$T={t}$ K")
        for t in TEMPERATURES
    ]
    dens_ls_handles = [
        plt.Line2D([0], [0], color='0.15', linewidth=1.4,
                   linestyle=linestyle_map[d], label=density_labels[d])
        for d in densities
    ]
    ax_st.legend(
        handles=temp_handles + dens_ls_handles,
        fontsize=STIFFNESS_LEGEND_FONTSIZE,
        loc='lower center',
        framealpha=0.9,
        handlelength=1.4,
        columnspacing=0.6,
        handletextpad=0.4,
        borderpad=0.5,
        ncol=3,
    )

    output_file = OUTPUT_DIR / "figure_f_runtime_stiffness.pdf"
    fig.savefig(output_file, format="pdf", dpi=STIFFNESS_FIG_DPI_PDF, bbox_inches="tight")
    print(f"Saved: {output_file}")
    output_png = OUTPUT_DIR / "figure_f_runtime_stiffness.png"
    fig.savefig(output_png, format="png", dpi=STIFFNESS_FIG_DPI_PNG, bbox_inches="tight")
    print(f"Saved: {output_png}")
    plt.close(fig)


def _escape_species_name(name):
    """Return a LaTeX-safe string for a raw UCLCHEM species name.

    Replaces '#' (surface ice) with the safe escape '\\#' and strips '@' (bulk
    ice) — '@' would expand to the LaTeX internal \\@ macro if escaped, so we
    drop it and append '(b)' instead.  Used for tick labels and titles where
    \\ce{} is not appropriate.
    """
    if not USE_TEX:
        return name
    if name.startswith('#'):
        return r'\#' + name[1:]
    if name.startswith('@'):
        return name[1:] + r'(b)'
    return name


def format_chemical_formula(formula):
    """Format chemical formula with LaTeX ce command and bold HCO.

    Parameters
    ----------
    formula : str
        Raw chemical formula (e.g., 'HCO+', 'H2O', 'CH3OH', '#CH4', '@CH3OH')

    Returns
    -------
    str
        LaTeX formatted formula with ce{} and bold HCO if present
    """
    if not USE_TEX:
        return formula

    # Electron: UCLCHEM uses 'E-'
    if formula == 'E-':
        return r'$\mathrm{e}^-$'

    # Strip UCLCHEM phase prefixes and add a text tag instead
    # '#' = surface ice, '@' = bulk ice
    prefix = ''
    bare = formula
    if formula.startswith('#'):
        prefix = r's\,'  # surface ice marker
        bare = formula[1:]
    elif formula.startswith('@'):
        prefix = r'b\,'  # bulk ice marker
        bare = formula[1:]

    # Handle special case for HCO+ with bold HCO (not HCO2+, etc.)
    if bare == 'HCO' or bare == 'HCO+':
        inner = bare.replace('HCO', r'\mathbf{HCO}')
        return r'$' + prefix + r'\ce{' + inner + r'}$'
    else:
        return r'$' + prefix + r'\ce{' + bare + r'}$'


def format_reaction_label(reaction_str, k_mean):
    """Format reaction label with chemical formulas and rate constant.

    Parameters
    ----------
    reaction_str : str
        Reaction string (e.g., 'H + CO -> HCO')
    k_mean : float
        Mean rate constant

    Returns
    -------
    str
        Formatted label with LaTeX chemical formulas
    """
    # Replace species with formatted versions
    # Split on common delimiters
    parts = reaction_str.split()
    formatted_parts = []

    for part in parts:
        if part == '->':
            formatted_parts.append(r'$\rightarrow$')
        elif part in ['+', ',']:
            formatted_parts.append(part)
        elif part in ['PHOTON', 'CRP', 'CRPHOT', 'UV']:
            formatted_parts.append(part)
        else:
            # This is a species - format it
            formatted_parts.append(format_chemical_formula(part))

    # Join with minimal spacing (no spaces around + and ->)
    reaction_latex = ''
    for i, part in enumerate(formatted_parts):
        if part in ['+', r'$\rightarrow$']:
            # No space around operators
            reaction_latex += part
        else:
            # Add thin space before species (except first element)
            if i > 0 and formatted_parts[i-1] not in ['+', r'$\rightarrow$']:
                reaction_latex += ' '
            reaction_latex += part

    return reaction_latex


def plot_rates_deepdive():
    """Proposal 2: Chemical Rates Deep Dive for HCO+ (2 panels).

    Panel A: Abundances of species in top reactions
    Panel B: Production (solid) and destruction (dashed) rates
    """
    from uclchem.analysis import (
        get_production_and_destruction,
        rate_constants_to_dy_and_rates,
    )
    from uclchem.makerates.network import Network

    species = RATES_ANALYZE_SPECIES
    n_top_reactions = RATES_N_TOP_REACTIONS
    analyze_temp = RATES_ANALYZE_TEMP

    # Use high resolution data because it looks nicer
    data = load_model_data(analyze_temp, FIXED_DENSITY, steps=10)
    if data is None:
        print(f"Warning: Could not load data for T={analyze_temp}K")
        return

    phys_df, chem_df, rates_df, stats_df = data

    # Convert rate constants to actual rates (flux)
    network = Network.from_csv()
    dy, flux = rate_constants_to_dy_and_rates(
        phys_df, chem_df, rates_df, network=network
    )

    # Get production and destruction
    production_flux, destruction_flux = get_production_and_destruction(species, flux)
    production_k, destruction_k = get_production_and_destruction(species, rates_df)

    # Filter time
    mask = phys_df["Time"] > 0
    time = phys_df["Time"][mask]

    # Get dataframes for all times (for plotting)
    prod_flux_masked = production_flux[mask]
    prod_k_masked = production_k[mask]
    dest_flux_masked = destruction_flux[mask].abs()
    dest_k_masked = destruction_k[mask].abs()

    # Filter out freeze reactions if configured
    if RATES_B_FILTER_FREEZE:
        prod_flux_masked = prod_flux_masked[[col for col in prod_flux_masked.columns
                                             if 'FREEZE' not in col.upper()]]
        dest_flux_masked = dest_flux_masked[[col for col in dest_flux_masked.columns
                                              if 'FREEZE' not in col.upper()]]
        prod_k_masked = prod_k_masked[[col for col in prod_k_masked.columns
                                       if 'FREEZE' not in col.upper()]]
        dest_k_masked = dest_k_masked[[col for col in dest_k_masked.columns
                                       if 'FREEZE' not in col.upper()]]

    # Filter reactions based on threshold criterion (same as figure_f_rates)
    # Only include reactions that exceed threshold × max_rate at ANY timestep in filter window
    filter_mask = (time >= RATES_FILTER_WINDOW[0]) & (time <= RATES_FILTER_WINDOW[1])

    # Production reactions
    prod_flux_window = prod_flux_masked[filter_mask]
    prod_reactions_to_keep = []
    for rxn in prod_flux_window.columns:
        max_rate_per_timestep = prod_flux_window.max(axis=1)
        threshold_per_timestep = RATES_FILTER_THRESHOLD * max_rate_per_timestep
        if (prod_flux_window[rxn] > threshold_per_timestep).any():
            prod_reactions_to_keep.append(rxn)

    # Destruction reactions
    dest_flux_window = dest_flux_masked[filter_mask]
    dest_reactions_to_keep = []
    for rxn in dest_flux_window.columns:
        max_rate_per_timestep = dest_flux_window.max(axis=1)
        threshold_per_timestep = RATES_FILTER_THRESHOLD * max_rate_per_timestep
        if (dest_flux_window[rxn] > threshold_per_timestep).any():
            dest_reactions_to_keep.append(rxn)

    # Sort by maximum flux (descending order)
    prod_flux_filtered = prod_flux_window[prod_reactions_to_keep]
    dest_flux_filtered = dest_flux_window[dest_reactions_to_keep]

    prod_max_in_window = prod_flux_filtered.max().sort_values(ascending=False)
    dest_max_in_window = dest_flux_filtered.max().sort_values(ascending=False)

    top_prod_reactions = prod_max_in_window.index
    top_dest_reactions = dest_max_in_window.index

    print(f"  Filtered to {len(top_prod_reactions)} production reactions (threshold={RATES_FILTER_THRESHOLD})")
    print(f"  Filtered to {len(top_dest_reactions)} destruction reactions (threshold={RATES_FILTER_THRESHOLD})")

    # Extract reactants from reactions
    def extract_reactants_from_reaction(rxn_string):
        """Extract reactant species from a reaction string (left side of arrow)."""
        reactants = []
        if '->' in rxn_string:
            reactants_part = rxn_string.split('->')[0]
            for part in reactants_part.split('+'):
                sp = part.strip()
                if sp and sp not in ['PHOTON', 'CRP', 'CRPHOT', 'UV', 'FREEZE']:
                    reactants.append(sp)
        return reactants

    # Extract only reactants from the top reactions (not all species)
    reactant_species_set = set()
    for rxn in list(top_prod_reactions) + list(top_dest_reactions):
        reactants = extract_reactants_from_reaction(rxn)
        reactant_species_set.update(reactants)

    # Sort for stable ordering and filter to existing species
    reaction_species = sorted(list(reactant_species_set))
    reaction_species = [sp for sp in reaction_species if sp in chem_df.columns][:RATES_MAX_SPECIES_SHOW]

    # Build mapping: reactant species -> list of (reaction_type,) tuples
    reactant_to_reactions = {}

    for i, rxn in enumerate(top_prod_reactions):
        for react in extract_reactants_from_reaction(rxn):
            reactant_to_reactions.setdefault(react, []).append(('production', i))

    for i, rxn in enumerate(top_dest_reactions):
        for react in extract_reactants_from_reaction(rxn):
            reactant_to_reactions.setdefault(react, []).append(('destruction', i))

    # Assign colors and linestyles: 6 colors × 2 linestyles = 12 unique combinations.
    plotted_species = [sp for sp in reaction_species
                       if sp in chem_df.columns and sp != species
                       and (chem_df[sp][mask] > 0).any()]
    _palette = [mpl.colors.to_hex(cmc.cm.batlow(v))
                for v in np.linspace(0.05, 0.95, 6)]
    _linestyles = ['-', '--']
    species_color = {sp: _palette[i % 6] for i, sp in enumerate(plotted_species)}
    species_linestyle = {sp: _linestyles[i // 6] for i, sp in enumerate(plotted_species)}

    # Create figure with 3 subplots (height ratio 3:3:1)
    fig = plt.figure(figsize=RATES_FIG_SIZE, constrained_layout=True)
    gs = fig.add_gridspec(3, 1, height_ratios=[3, 1, 3])
    ax_a = fig.add_subplot(gs[0])
    ax_b = fig.add_subplot(gs[2])
    ax_c = fig.add_subplot(gs[1])

    # Panel A: Species abundances
    # First plot target species (HCO+) as thick black line
    if species in chem_df.columns:
        abundance = chem_df[species][mask]
        ax_a.plot(time, abundance, label=format_chemical_formula(species),
                 linewidth=RATES_A_TARGET_LINEWIDTH,
                 color=RATES_A_TARGET_COLOR,
                 alpha=RATES_A_TARGET_ALPHA, zorder=10)

    # Then plot other species; color and linestyle assigned by index for uniqueness.
    for sp in plotted_species:
        abundance = chem_df[sp][mask]
        color = species_color[sp]
        linestyle = species_linestyle[sp]
        if sp in reactant_to_reactions:
            linewidth = RATES_A_PRODUCT_LINEWIDTH
            alpha = RATES_A_PRODUCT_ALPHA
        else:
            linewidth = RATES_A_OTHER_LINEWIDTH
            alpha = RATES_A_OTHER_ALPHA

        ax_a.plot(time, abundance, label=format_chemical_formula(sp),
                 linewidth=linewidth, color=color, alpha=alpha, linestyle=linestyle)

    ax_a.set_ylabel(RATES_A_YLABEL, fontsize=RATES_A_LABEL_FONTSIZE)
    ax_a.text(0.02, 0.98, RATES_A_TITLE, transform=ax_a.transAxes,
              fontsize=RATES_A_TITLE_FONTSIZE, verticalalignment='top', weight='bold')
    ax_a.set_xscale(RATES_A_XSCALE)
    ax_a.set_yscale(RATES_A_YSCALE)
    if RATES_A_XLIM:
        ax_a.set_xlim(RATES_A_XLIM)
    if RATES_A_YLIM:
        ax_a.set_ylim(RATES_A_YLIM)
    ax_a.grid(True, alpha=RATES_A_GRID_ALPHA, linewidth=RATES_A_GRID_LINEWIDTH)
    ax_a.legend(fontsize=RATES_A_LEGEND_FONTSIZE, loc=RATES_A_LEGEND_LOC, mode=RATES_A_LEGEND_MODE,
                bbox_to_anchor=RATES_A_LEGEND_BBOX_TO_ANCHOR, ncol=RATES_A_LEGEND_NCOL, framealpha=0.9)
    ax_a.tick_params(labelsize=RATES_A_TICK_FONTSIZE)
    ax_a.set_xticklabels([])  # Remove x-axis tick labels from top panel

    # Panel B: Production (solid) and Destruction (dashed) rates
    # Calculate total production and destruction
    total_production = prod_flux_masked.sum(axis=1)
    total_destruction = dest_flux_masked.sum(axis=1)

    # Plot total formation (thick black solid line)
    ax_b.plot(time, total_production,
              linewidth=1.5, color='black',
              alpha=0.5, linestyle='-', zorder=10, label='Total Formation')

    # Calculate "Other production reactions" (sum of non-top reactions)
    other_prod_reactions = [rxn for rxn in prod_flux_masked.columns if rxn not in top_prod_reactions]
    if other_prod_reactions:
        other_production = prod_flux_masked[other_prod_reactions].sum(axis=1)
        ax_b.plot(time, other_production,
                  linewidth=1.5, color='gray',
                  alpha=0.6, linestyle=':', zorder=9, label='Other Formation')

    # Production reactions (solid lines)
    n_prod = len(top_prod_reactions)
    for i, rxn in enumerate(top_prod_reactions):
        k_mean = prod_k_masked[rxn].mean()
        label = format_reaction_label(rxn, k_mean)
        color = mpl.colors.to_hex(CMAP_RXN(i / max(n_prod - 1, 1)))
        ax_b.plot(time, prod_flux_masked[rxn],
                  linewidth=RATES_B_LINEWIDTH, color=color,
                  alpha=RATES_B_ALPHA, linestyle='-', label=label)

    # Plot total destruction (thick black dashed line)
    ax_b.plot(time, total_destruction,
              linewidth=1.5, color='black',
              alpha=0.5, linestyle='--', zorder=10, label='Total Destruction')

    # Calculate "Other destruction reactions" (sum of non-top reactions)
    other_dest_reactions = [rxn for rxn in dest_flux_masked.columns if rxn not in top_dest_reactions]
    if other_dest_reactions:
        other_destruction = dest_flux_masked[other_dest_reactions].sum(axis=1)
        ax_b.plot(time, other_destruction,
                  linewidth=1.5, color='gray',
                  alpha=0.6, linestyle='-.', zorder=9, label='Other Destruction')

    # Destruction reactions (dashed lines, same color cycle)
    n_dest = len(top_dest_reactions)
    for i, rxn in enumerate(top_dest_reactions):
        k_mean = dest_k_masked[rxn].mean()
        label = format_reaction_label(rxn, k_mean)
        color = mpl.colors.to_hex(CMAP_RXN(i / max(n_dest - 1, 1)))
        ax_b.plot(time, dest_flux_masked[rxn],
                  linewidth=RATES_B_LINEWIDTH, color=color,
                  alpha=RATES_B_ALPHA, linestyle='--', label=label)

    legend_b = ax_b.legend(
              # bbox_to_anchor=RATES_B_LEGEND_BBOX,
              loc="upper center",
              mode="expand",
              ncol=RATES_B_LEGEND_NCOL, fontsize=RATES_B_LEGEND_FONTSIZE, framealpha=0.9,
              handlelength=3.5)

    # Make legend line segments thicker for easier reference to bar chart
    for handle in legend_b.legend_handles:
        handle.set_linewidth(1.75)

    ax_b.set_xlabel(RATES_B_XLABEL, fontsize=RATES_B_LABEL_FONTSIZE)
    ax_b.set_ylabel(RATES_B_YLABEL, fontsize=RATES_B_LABEL_FONTSIZE)
    ax_b.text(0.02, 0.98, RATES_B_TITLE, transform=ax_b.transAxes,
              fontsize=RATES_B_TITLE_FONTSIZE, verticalalignment='top', weight='bold')
    ax_b.set_xscale(RATES_B_XSCALE)
    ax_b.set_yscale(RATES_B_YSCALE)
    if RATES_B_XLIM:
        ax_b.set_xlim(RATES_B_XLIM)
    if RATES_B_YLIM:
        ax_b.set_ylim(RATES_B_YLIM)
    ax_b.grid(True, alpha=RATES_B_GRID_ALPHA, linewidth=RATES_B_GRID_LINEWIDTH)
    ax_b.tick_params(labelsize=RATES_B_TICK_FONTSIZE)

    # Create legend between b and c with simplified labels (no k values)
    # Collect handles and labels from ax_b, but simplify labels
    ax_b_handles, ax_b_labels = ax_b.get_legend_handles_labels()
    simplified_labels = []
    bar_colors = []
    bar_handles = []

    for handle, label in zip(ax_b_handles, ax_b_labels):
        # Remove the k= part from the label (keep just the reaction)
        if '(' in label and '$k$' in label:
            # Extract just the reaction part before the rate constant
            simplified_label = label[:label.index('(')-1].strip()
        else:
            simplified_label = label
        simplified_labels.append(simplified_label)
        bar_handles.append(handle)
        # Extract color from line
        bar_colors.append(handle.get_color())

    # Panel C: Bar plot of mean rate coefficients for top reactions
    prod_rates_mean = prod_k_masked[list(top_prod_reactions)].mean()
    dest_rates_mean = dest_k_masked[list(top_dest_reactions)].mean()

    # Create x positions for bars
    n_prod = len(top_prod_reactions)
    n_dest = len(top_dest_reactions)
    x_prod = np.arange(n_prod)
    x_dest = np.arange(n_prod, n_prod + n_dest)

    # Generate colors for bars (same as in Panel B, matching individual reactions only)
    prod_colors = [mpl.colors.to_hex(CMAP_RXN(i / max(n_prod - 1, 1))) for i in range(n_prod)]
    dest_colors = [mpl.colors.to_hex(CMAP_RXN(i / max(n_dest - 1, 1))) for i in range(n_dest)]

    # Plot bars with colors matching the individual reaction lines from ax_b
    ax_c.bar(x_prod, prod_rates_mean.values, width=RATES_C_BAR_WIDTH,
             color=prod_colors, alpha=0.8)

    ax_c.bar(x_dest, dest_rates_mean.values, width=RATES_C_BAR_WIDTH,
             color=dest_colors, alpha=0.8)

    # Set x-axis labels to show "Production" and "Destruction" at midpoints
    prod_midpoint = n_prod / 2.0 - 0.5  # Center of production bars
    dest_midpoint = n_prod + n_dest / 2.0 - 0.5  # Center of destruction bars

    ax_c.set_xticks([prod_midpoint, dest_midpoint])
    ax_c.set_xticklabels(['Production', 'Destruction'], fontsize=RATES_C_TICK_FONTSIZE)
    ax_c.set_ylabel(RATES_C_YLABEL, fontsize=RATES_C_LABEL_FONTSIZE)
    ax_c.text(0.02, 0.98, RATES_C_TITLE, transform=ax_c.transAxes,
              fontsize=RATES_C_TITLE_FONTSIZE, verticalalignment='top', weight='bold')
    ax_c.set_yscale(RATES_C_YSCALE)
    ax_c.grid(True, alpha=RATES_C_GRID_ALPHA, linewidth=RATES_C_GRID_LINEWIDTH, axis='y')
    ax_c.tick_params(labelsize=RATES_C_TICK_FONTSIZE)

    # Save
    output_file = OUTPUT_DIR / "figure_f_hcoplus_rates.pdf"
    fig.savefig(output_file, format="pdf", dpi=RATES_FIG_DPI_PDF, bbox_inches="tight")
    print(f"Saved: {output_file}")

    output_png = OUTPUT_DIR / "figure_f_hcoplus_rates.png"
    fig.savefig(output_png, format="png", dpi=RATES_FIG_DPI_PNG, bbox_inches="tight")
    print(f"Saved: {output_png}")

    # Generate LaTeX table of final reaction rates at t=1e6 years
    import pandas as pd

    # Helper function to format numbers in LaTeX scientific notation
    def format_sci_notation(value):
        """Convert float to LaTeX scientific notation: 1.23 × 10^{-4}"""
        if value == 0:
            return '$0$'
        exp_str = f"{value:.2e}"
        mantissa, exponent = exp_str.split('e')
        exponent = int(exponent)
        return f"${mantissa} \\times 10^{{{exponent}}}$"

    # Find index closest to 1e6 years
    final_idx = (time - 1e6).abs().argmin()
    final_time = time.iloc[final_idx]

    # Collect data for table
    table_data = []

    # Production reactions
    for rxn in top_prod_reactions:
        table_data.append({
            'Reaction': format_reaction_label(rxn, 0),  # No k in label
            'Type': 'Production',
            'Rate (s$^{-1}$)': format_sci_notation(prod_flux_masked[rxn].iloc[final_idx]),
            'k (s$^{-1}$)': format_sci_notation(prod_k_masked[rxn].iloc[final_idx])
        })

    # Other production
    if other_prod_reactions:
        other_prod_rate = prod_flux_masked[other_prod_reactions].sum(axis=1).iloc[final_idx]
        table_data.append({
            'Reaction': 'Other Production',
            'Type': 'Production',
            'Rate (s$^{-1}$)': format_sci_notation(other_prod_rate),
            'k (s$^{-1}$)': '---'
        })

    # Destruction reactions
    for rxn in top_dest_reactions:
        table_data.append({
            'Reaction': format_reaction_label(rxn, 0),
            'Type': 'Destruction',
            'Rate (s$^{-1}$)': format_sci_notation(dest_flux_masked[rxn].iloc[final_idx]),
            'k (s$^{-1}$)': format_sci_notation(dest_k_masked[rxn].iloc[final_idx])
        })

    # Other destruction
    if other_dest_reactions:
        other_dest_rate = dest_flux_masked[other_dest_reactions].sum(axis=1).iloc[final_idx]
        table_data.append({
            'Reaction': 'Other Destruction',
            'Type': 'Destruction',
            'Rate (s$^{-1}$)': format_sci_notation(other_dest_rate),
            'k (s$^{-1}$)': '---'
        })

    # Create DataFrame
    df_table = pd.DataFrame(table_data)

    # Save to LaTeX using pandas to_latex
    output_tex = OUTPUT_DIR / "figure_f_rates_table.tex"

    # Format caption with proper scientific notation
    time_exp = int(f"{final_time:.0e}".split('e')[1])
    dens_exp = int(f"{FIXED_DENSITY:.0e}".split('e')[1])
    caption = f'Reaction rates for {species} at $t=10^{{{time_exp}}}$ years (T={analyze_temp} K, $n=10^{{{dens_exp}}}$ cm$^{{-3}}$)'

    latex_str = df_table.to_latex(
        index=False,
        escape=False,
        caption=caption,
        label='tab:rates_deepdive',
        position='htbp'
    )
    with open(output_tex, 'w') as f:
        f.write(latex_str)
    print(f"Saved: {output_tex}")

    plt.close(fig)


def plot_jacobian_structure():
    """Plot Jacobian matrix structure with abundance evolution.

    Top panel: Chemical Jacobian matrix J_ij = ∂(dn_i/dt)/∂n_j at t=10^4 years
    for the 75K, 1e4 cm^-3 model using a logarithmic colormap.
    Bottom panel: Total abundance evolution of gas, surface (@), and bulk (#) species
    over time, with vertical line marking the Jacobian timestep.
    """
    from matplotlib.colors import LogNorm
    from matplotlib.gridspec import GridSpec

    from uclchem.analysis import construct_incidence, rate_constants_to_dy_and_rates
    from uclchem.makerates.network import Network

    # Load model
    print(f"  Loading T={JACOBIAN_TEMP}K, n={JACOBIAN_DENS:.0e} model...")
    data = load_model_data(JACOBIAN_TEMP, JACOBIAN_DENS, steps=10)
    if data is None:
        print(f"Warning: Could not load data for T={JACOBIAN_TEMP}K, n={JACOBIAN_DENS:.0e}")
        return

    phys_df, chem_df, rates_df, stats_df = data

    # Find timestep closest to target time
    mask = phys_df["Time"] > 0
    time = phys_df["Time"][mask].values
    idx = np.argmin(np.abs(time - JACOBIAN_TIME))
    actual_time = time[idx]
    print(f"  Selected timestep at t={actual_time:.2e} years (target: {JACOBIAN_TIME:.0e})")

    # Get network
    network = Network.from_csv()
    species = network.get_species_list()
    reactions = network.get_reaction_list()
    species_names = [s.get_name() for s in species]
    n_species = len(species_names)
    name_to_idx = {name: i for i, name in enumerate(species_names)}

    # Classify species by type (gas, surface #, bulk @)
    gas_species_idx = []
    surface_species_idx = []
    bulk_species_idx = []

    for i, name in enumerate(species_names):
        if name.startswith('#'):
            surface_species_idx.append(i)
        elif name.startswith('@'):
            bulk_species_idx.append(i)
        else:
            gas_species_idx.append(i)

    print(f"  Species breakdown: {len(gas_species_idx)} gas, {len(surface_species_idx)} surface, {len(bulk_species_idx)} bulk")

    # Compute flux
    dy, flux = rate_constants_to_dy_and_rates(
        phys_df, chem_df, rates_df, network=network
    )

    # Build incidence and reactant mask
    incidence = construct_incidence(species, reactions)
    n_reactions_network = len(reactions)
    reactant_mask = np.zeros((n_reactions_network, n_species), dtype=bool)
    for r_idx, reaction in enumerate(reactions):
        for reactant_j in reaction.get_sorted_reactants():
            if reactant_j in name_to_idx:
                reactant_mask[r_idx, name_to_idx[reactant_j]] = True

    # Drop Point column if present
    if "Point" in flux.columns:
        flux = flux.drop(columns=["Point"])

    # Split network vs swap columns
    swap_col_mask = flux.columns.str.contains("SWAP_GEOMETRIC")
    n_network_in_flux = int((~swap_col_mask).sum())
    n_swap = int(swap_col_mask.sum())

    # Truncate to match flux dimensions
    incidence = incidence[:n_network_in_flux]
    reactant_mask = reactant_mask[:n_network_in_flux]

    # Handle swap columns
    if n_swap > 0:
        swap_cols = flux.columns[swap_col_mask]
        swap_incidence = np.zeros((n_swap, n_species), dtype=np.int8)
        swap_reactant_mask = np.zeros((n_swap, n_species), dtype=bool)
        for s_idx, col_name in enumerate(swap_cols):
            parts = col_name.split(" -> ")
            if len(parts) == 2:
                reactant_name = parts[0].split(" + ")[0].strip()
                product_name = parts[1].strip()
                if reactant_name in name_to_idx:
                    swap_incidence[s_idx, name_to_idx[reactant_name]] = -1
                    swap_reactant_mask[s_idx, name_to_idx[reactant_name]] = True
                if product_name in name_to_idx:
                    swap_incidence[s_idx, name_to_idx[product_name]] = 1

        incidence = np.vstack([incidence, swap_incidence])
        reactant_mask = np.vstack([reactant_mask, swap_reactant_mask])

    # Compute Jacobian at selected timestep
    print(f"  Computing Jacobian matrix ({n_species} × {n_species})...")
    flux_all = flux.values
    abun_all = chem_df[species_names].values

    # Get index in masked arrays
    mask_indices = np.where(mask)[0]
    selected_idx = mask_indices[idx]

    # Compute Jacobian using helper function
    J = compute_jacobian(flux_all[selected_idx], abun_all[selected_idx], incidence, reactant_mask)

    # Take absolute value for visualization
    J_abs = np.abs(J)

    # Diagnostic output
    print(f"  Jacobian shape: {J_abs.shape}")
    print(f"  incidence shape: {incidence.shape}")
    print(f"  n_species: {n_species}")

    # Compute eigenvalues for diagnostics
    eigenvalue_ratio, _ = compute_jacobian_eigenvalues(J)
    if np.isfinite(eigenvalue_ratio):
        print(f"  Eigenvalue ratio (stiffness): {eigenvalue_ratio:.2e}")
    else:
        print("  Warning: Could not compute eigenvalues")

    # Create figure with GridSpec for 2 rows (Jacobian and abundance)
    fig = plt.figure(figsize=JACOBIAN_FIG_SIZE)
    gs = GridSpec(2, 1, figure=fig, height_ratios=JACOBIAN_HEIGHT_RATIOS, hspace=0.1)
    ax = fig.add_subplot(gs[0, 0])
    ax_abun = fig.add_subplot(gs[1, 0])

    # Plot with logarithmic colormap using cmcrameri
    # Set vmin at 5th percentile of non-zero values
    nonzero_values = J_abs[J_abs > 0]
    if len(nonzero_values) > 0:
        vmin = np.percentile(nonzero_values, 5)
    else:
        vmin = 1e-30
    vmax = np.max(J_abs)

    # Use cmcrameri colormap if available
    if HAS_CMCRAMERI:
        try:
            import cmcrameri as cmc
            cmap = cmc.cm.batlow  # Sequential colormap, publication quality
        except (ImportError, AttributeError):
            cmap = 'viridis'
    else:
        cmap = 'viridis'

    J_masked = np.ma.masked_where(J_abs <= 0, J_abs)
    im = ax.pcolormesh(J_masked, cmap=cmap, norm=LogNorm(vmin=vmin, vmax=vmax))

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Jacobian Magnitude (s$^{-1}$)', fontsize=9)
    cbar.ax.tick_params(labelsize=7)

    # Add region separators and labels
    # Boundaries between gas/surface/bulk
    gas_end = len(gas_species_idx) - 0.5
    surface_end = gas_end + len(surface_species_idx)
    # Draw vertical and horizontal lines to separate regions
    ax.axvline(gas_end, color='gray', linewidth=0.5, linestyle='-', alpha=0.5)
    ax.axhline(gas_end, color='gray', linewidth=0.5, linestyle='-', alpha=0.5)

    if len(bulk_species_idx) > 0:
        ax.axvline(surface_end, color='gray', linewidth=0.5, linestyle='-', alpha=0.5)
        ax.axhline(surface_end, color='gray', linewidth=0.5, linestyle='-', alpha=0.5)

    # Top axis labels (for columns)
    ax2 = ax.twiny()

    # Calculate center positions for each region
    gas_center = len(gas_species_idx) / 2
    surface_center = gas_end + len(surface_species_idx) / 2
    bulk_center = surface_end + len(bulk_species_idx) / 2 if len(bulk_species_idx) > 0 else None

    # Add region labels at top (escape @ and # for LaTeX)
    label_y = n_species + n_species * 0.02
    ax.text(gas_center, label_y, 'Gas', ha='center', va='bottom',
           fontsize=9, weight='bold')
    ax.text(surface_center, label_y, r'Surface', ha='center', va='bottom',
           fontsize=9, weight='bold')
    if bulk_center is not None:
        ax.text(bulk_center, label_y, r'Bulk', ha='center', va='bottom',
               fontsize=9, weight='bold')

    # Configure main axes
    ax.set_xlabel("")
    ax.set_ylabel("Species", fontsize=9)
    ax.set_xlim(-0.5, n_species - 0.5)
    ax.set_ylim(-0.5, n_species - 0.5)
    ax.set_xticks([])
    ax.set_yticks([])

    # Top twin axis: no ticks
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks([])

    # --- Bottom panel: Total abundance evolution with top species ---
    # Compute total abundance for each species type over time
    total_surface = np.zeros(len(phys_df))
    total_bulk = np.zeros(len(phys_df))

    # Also track individual species abundances
    surface_species_data = {}
    bulk_species_data = {}

    for i in tqdm(range(len(phys_df)), desc="Computing totals", unit="step", leave=False):
        for idx_surf in surface_species_idx:
            name = species_names[idx_surf]
            abund = chem_df[name].iloc[i]
            total_surface[i] += abund
            if name not in surface_species_data:
                surface_species_data[name] = []
            surface_species_data[name].append(abund)

        for idx_bulk in bulk_species_idx:
            name = species_names[idx_bulk]
            abund = chem_df[name].iloc[i]
            total_bulk[i] += abund
            if name not in bulk_species_data:
                bulk_species_data[name] = []
            bulk_species_data[name].append(abund)

    # Extract full time array (not masked)
    time_full = phys_df["Time"].values

    # Plot totals with solid and dashed lines
    ax_abun.plot(time_full, total_surface, color='black', linestyle='-', linewidth=JACOBIAN_ABUNDANCE_LINEWIDTH, alpha=JACOBIAN_ABUNDANCE_ALPHA)
    ax_abun.plot(time_full, total_bulk, color='black', linestyle='--', linewidth=JACOBIAN_ABUNDANCE_LINEWIDTH, alpha=JACOBIAN_ABUNDANCE_ALPHA)

    # Add vertical line at JACOBIAN_TIME
    ax_abun.axvline(JACOBIAN_TIME, color=JACOBIAN_ABUNDANCE_VLINE_COLOR, linestyle=JACOBIAN_ABUNDANCE_VLINE_LINESTYLE,
                   linewidth=JACOBIAN_ABUNDANCE_VLINE_LINEWIDTH, alpha=JACOBIAN_ABUNDANCE_VLINE_ALPHA)

    # Configure abundance panel
    ax_abun.set_xlabel("Time (yr)", fontsize=JACOBIAN_ABUNDANCE_LABEL_FONTSIZE)
    ax_abun.set_ylabel("Abundance", fontsize=JACOBIAN_ABUNDANCE_LABEL_FONTSIZE)
    ax_abun.set_xscale("log")
    ax_abun.set_yscale("log")
    ax_abun.set_xlim(JACOBIAN_ABUNDANCE_XLIM)
    ax_abun.set_ylim(JACOBIAN_ABUNDANCE_YLIM)
    ax_abun.tick_params(labelsize=JACOBIAN_ABUNDANCE_TICK_FONTSIZE)

    ax_abun.legend(["Surface", "Bulk"], fontsize=JACOBIAN_ABUNDANCE_LEGEND_FONTSIZE, framealpha=0.9)

    # Save outputs
    output_file = OUTPUT_DIR / "figure_f_jacobian.pdf"
    fig.savefig(output_file, format="pdf", dpi=JACOBIAN_DPI_PDF, bbox_inches="tight")
    print(f"Saved: {output_file}")

    output_png = OUTPUT_DIR / "figure_f_jacobian.png"
    fig.savefig(output_png, format="png", dpi=JACOBIAN_DPI_PNG, bbox_inches="tight")
    print(f"Saved: {output_png}")
    plt.close(fig)


def main():
    if not DATA_DIR.exists():
        print(f"Error: Data directory not found: {DATA_DIR}")
        print("Please run run.py first to generate model data.")
        return

    plot_runtime_and_stiffness()
    plot_rates_deepdive()
    plot_jacobian_structure()


if __name__ == "__main__":
    main()
