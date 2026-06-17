import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

USE_TEX = os.environ.get("UCLCHEM_USE_TEX", "1") == "1"
import numpy as np
from matplotlib.lines import Line2D

from uclchem.model import load_model

# Global time limit for x-axis
xlim_r = 1e7

# --- Rates Deep Dive configuration (CH3OH) ---
RATES_ANALYZE_SPECIES = "#CH3OH"          # Surface methanol is the key species
RATES_FILTER_WINDOW = (1e3, 1e7)          # Full freefall collapse window
RATES_FILTER_THRESHOLD = 0.1             # Include reactions > 10% of max rate at any timestep
RATES_B_FILTER_FREEZE = False            # Keep freeze reactions (important for ice formation)
RATES_MIN_RATE = 1e-30                   # Drop reactions whose peak flux is below this floor
RATES_FIG_SIZE = (3.5, 3.5 * 2.25)
RATES_FIG_DPI_PDF = 300
RATES_FIG_DPI_PNG = 150
# Panel A
RATES_A_YLABEL = "Relative Abundance $x_i(-)$"
RATES_A_TITLE = "a)"
RATES_A_XLIM = (1e0, 1e7)
RATES_A_YLIM = (1e-15, 1e-4)
RATES_A_XSCALE = "log"
RATES_A_YSCALE = "log"
RATES_A_TARGET_LINEWIDTH = 1.5
RATES_A_TARGET_COLOR = "black"
RATES_A_TARGET_ALPHA = 0.9
RATES_A_PRODUCT_LINEWIDTH = 1.3
RATES_A_PRODUCT_ALPHA = 0.9
RATES_A_PRODUCT_MULTI_COLORS = ["#4A4A4A", "#8B7355", "#708090"]
RATES_A_OTHER_LINEWIDTH = 1.0
RATES_A_OTHER_ALPHA = 0.5
RATES_A_LEGEND_FONTSIZE = 7
RATES_A_LEGEND_NCOL = 7
RATES_A_LEGEND_LOC = "lower center"
RATES_A_LEGEND_BBOX_TO_ANCHOR = (-0.25, 1.01, 1.25, 0.15)
RATES_A_LEGEND_MODE = "expand"
RATES_A_GRID_ALPHA = 0.25
RATES_A_GRID_LINEWIDTH = 0.5
RATES_A_LABEL_FONTSIZE = 9
RATES_A_TITLE_FONTSIZE = 10
RATES_A_TICK_FONTSIZE = 8
# Panel B
RATES_B_XLABEL = "Time (yr)"
RATES_B_YLABEL = r"Reaction rate $r_i\,(\mathrm{cm}^{-3}\,\mathrm{s}^{-1})$"
RATES_B_TITLE = "b)"
RATES_B_XLIM = (1e0, xlim_r)
RATES_B_YLIM = None
RATES_B_XSCALE = "log"
RATES_B_YSCALE = "log"
RATES_B_LINEWIDTH = 1.0
RATES_B_ALPHA = 0.85
RATES_B_LEGEND_FONTSIZE = 5
RATES_B_LEGEND_BBOX = (-0.25, 1.01, 1.25, 0.50)
RATES_B_LEGEND_NCOL = 2
RATES_B_GRID_ALPHA = 0.25
RATES_B_GRID_LINEWIDTH = 0.5
RATES_B_LABEL_FONTSIZE = 9
RATES_B_TITLE_FONTSIZE = 10
RATES_B_TICK_FONTSIZE = 8
# Panel C
RATES_C_TITLE = "c)"
RATES_C_YLABEL = r"Mean rate $\bar{r}_i\,(\mathrm{cm}^{-3}\,\mathrm{s}^{-1})$"
RATES_C_YSCALE = "log"
RATES_C_LABEL_FONTSIZE = 9
RATES_C_TITLE_FONTSIZE = 10
RATES_C_TICK_FONTSIZE = 7
RATES_C_GRID_ALPHA = 0.25
RATES_C_GRID_LINEWIDTH = 0.5
RATES_C_BAR_WIDTH = 0.6
# Colormap for reaction lines (matching figure_f)
CMAP_RXN = plt.cm.tab10

# Publication-quality styling (matching figure_f)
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
        "text.usetex": USE_TEX,
        **({"text.latex.preamble": r"\usepackage{mhchem}"} if USE_TEX else {}),
    }
)

# Use cmcrameri colormap for publication quality (with fallback)
try:
    import cmcrameri as cmc
    CMAP = cmc.cm.vik  # Diverging colormap for model distinction
    HAS_CMCRAMERI = True
except ImportError:
    CMAP = plt.cm.tab10
    HAS_CMCRAMERI = False
    print("Fallback: cmcrameri not found, using matplotlib's tab10 colormap. For improved aesthetics, consider installing cmcrameri via pip: pip install cmcrameri")

# Configuration
DATA_DIR = Path("data")
OUTPUT_DIR = Path(__file__).parent / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)
SINGLE_COLUMN_WIDTH = 3.5  # inches
FIG_SIZE = (SINGLE_COLUMN_WIDTH * 1.2, 4.5)
DPI_PDF = 300
DPI_PNG = 150

# Time at which ice composition legend values (monolayers, surface fraction) are sampled
ICE_COMPOSITION_SAMPLE_TIME = 2e6  # yr

# Three distinct colors for the three alpha models
if HAS_CMCRAMERI:
    MODEL_COLORS = [CMAP(0.15), CMAP(0.5), CMAP(0.85)]
else:
    MODEL_COLORS = [CMAP(0), CMAP(1), CMAP(2)]

# Model names and colors  (BE(#H)=650 K; E_diff = alpha * 650)
# α=0.75 is UCLCHEM's default (constants.py: difftobindratio=0.75) and is used
# as the reference/baseline model throughout this figure.
MODELS = {
    "model_10K_alpha_025": {
        "name": r"$\alpha=0.25$ (162.5 K)",
        "color": MODEL_COLORS[0],
    },
    "model_10K_alpha_05": {
        "name": r"$\alpha=0.5$ (325 K)",
        "color": MODEL_COLORS[1],
    },
    "model_10K_alpha_075": {
        "name": r"$\alpha=0.75$ (487.5 K, default)",
        "color": MODEL_COLORS[2],
    },
}

# Species phase markers (distinguished by linestyle)
PHASE_MARKERS = {
    "gas": {
        "prefix": "",
        "linestyle": "-",
        "linewidth_mod": 1.0,
    },
    "surface": {
        "prefix": "#",
        "linestyle": "--",
        "linewidth_mod": 1.2,
    },
    "bulk": {
        "prefix": "@",
        "linestyle": ":",
        "linewidth_mod": 1.0,
    },
}

# --- Ice deviation bar plot configuration ---
DEVIATION_N_TOP = 10              # Number of top deviating species to display (configurable)
DEVIATION_TIME_RANGE = (10, 1e7)  # Time window (yr) for mean ice computation
DEVIATION_MIN_ABUNDANCE = 1e-15   # Min mean abundance (either model) to include a species
DEVIATION_CLAMP = 1e-20           # Floor value to avoid log(0) in ratio


def load_model_data(model_name, with_rates=False):
    """Load UCLCHEM model data from HDF5 file.

    Args:
        model_name: Name of the model to load
        with_rates: If True, also return the rate-constants dataframe

    Returns:
        tuple: (phys_df, chem_df) or (phys_df, chem_df, rates_df) if with_rates=True,
               or None if loading fails
    """
    model_file = DATA_DIR / "figure_c_models.h5"
    if not model_file.exists():
        print(f"Error: Model file not found: {model_file}")
        return None

    try:
        model = load_model(file=str(model_file), name=model_name)
        dfs = model.get_dataframes(
            point=0, joined=False, with_rate_constants=True, with_stats=True
        )
        if with_rates:
            if len(dfs) >= 3:
                return dfs[0], dfs[1], dfs[2]
            return None
        if len(dfs) >= 2:
            return dfs[0], dfs[1]
        return None
    except Exception as e:
        print(f"Error loading model {model_name}: {e}")
        return None


def compute_ice_species(chem_df):
    """Extract and combine ice species (surface # and bulk @).

    Returns:
        dict: {species_name: combined_abundance_array}
    """
    ice_species = {}
    for col in chem_df.columns:
        if col.startswith("#") or col.startswith("@"):
            species_name = col[1:]
            if species_name not in ice_species:
                ice_species[species_name] = np.zeros_like(chem_df[col].values, dtype=float)
            ice_species[species_name] += chem_df[col].values
    return ice_species


def plot_ice_composition_layers():
    """Create stacked area plot of ice species composition in monolayers over time.

    Identical to plot_ice_composition but the y-axis shows the number of
    monolayers (using the same conversion as plot_monolayers) rather than
    fractional abundance relative to H.  Legend entries show the final
    monolayer count for each species.
    """

    print("Loading standard barrier model...")
    data = load_model_data("model_10K_alpha_075")

    if data is None:
        print("Warning: Could not load standard barrier model")
        return

    phys_df, chem_df = data
    time = phys_df["Time"].values
    ice_species = compute_ice_species(chem_df)

    if not ice_species:
        print("Warning: No ice species found")
        return

    # Convert abundance → monolayers
    ice_layers = {
        sp: abund * _GAS_DUST_DENSITY_RATIO / _NUM_SITES_PER_GRAIN
        for sp, abund in ice_species.items()
    }

    # Index of the timestep nearest to the sampling time
    sample_idx = int(np.argmin(np.abs(time - ICE_COMPOSITION_SAMPLE_TIME)))
    print(f"  sample_idx={sample_idx}, time[sample_idx]={time[sample_idx]:.3e} yr  (target: {ICE_COMPOSITION_SAMPLE_TIME:.3e} yr, time range: {time[0]:.3e}–{time[-1]:.3e})")

    # Sort by monolayer count at sampling time (descending)
    sample_layers = {sp: lyr[sample_idx] for sp, lyr in ice_layers.items()}
    sorted_all = sorted(ice_layers.items(),
                        key=lambda x: sample_layers[x[0]],
                        reverse=True)

    sorted_species = sorted_all[:20]
    in_range_species = {sp: lyr for sp, lyr in sorted_species}

    # Create figure
    fig, ax = plt.subplots(figsize=FIG_SIZE, constrained_layout=True)

    # Prepare data for stacked area plot
    species_names = []
    species_data = []

    for sp_name, sp_layers in sorted_species:
        sample_val = sample_layers[sp_name]
        layer_str = f"{sample_val:.1f}" if sample_val >= 0.01 else format_sci_notation(sample_val)
        species_names.append(f"{format_chemical_formula(sp_name)} ({layer_str})")
        species_data.append(sp_layers)

    # Add "Other" if there are species below threshold
    if len(ice_layers) > len(in_range_species):
        other_layers = np.zeros_like(time, dtype=float)
        for sp, lyr in ice_layers.items():
            if sp not in in_range_species:
                other_layers += lyr
        other_val = other_layers[sample_idx]
        other_str = f"{other_val:.1f}" if other_val >= 0.01 else format_sci_notation(other_val)
        species_names.append(f"Other ({other_str})")
        species_data.append(other_layers)

    species_data = np.array(species_data)
    species_data_plot = np.where(species_data > 0, species_data, np.nan)

    # Colors — cyclic cmcrameri colormap for perceptual uniformity
    _ice_cmap = cmc.cm.romaO if HAS_CMCRAMERI else plt.cm.tab20
    colors = list(_ice_cmap(np.linspace(0, 1, len(species_names), endpoint=False)))
    other_entries = [n for n in species_names if n.startswith("Other")]
    for name in other_entries:
        idx = species_names.index(name)
        colors[idx] = (0.7, 0.7, 0.7, 0.8)

    ax.stackplot(time, species_data_plot, labels=species_names, alpha=0.8, colors=colors)

    # Vertical line marking the sampling time
    ax.axvline(ICE_COMPOSITION_SAMPLE_TIME, color="black", linestyle="--", linewidth=1.0, label=None)

    # Configure axes
    ax.set_xlabel(r"Time (yr)", fontsize=11)
    ax.set_ylabel(r"Number of ice monolayers", fontsize=11)
    ax.set_xscale("log")
    ax.grid(True, alpha=0.25, linewidth=0.5, which="both")
    ax.tick_params(labelsize=9)
    ax.set_xlim(1e3, xlim_r)

    # Legend
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles, labels,
        fontsize=8,
        framealpha=0.95,
        loc="best",
        ncol=3,
        mode="expand",
        bbox_to_anchor=(-0.2, 1.0, 1.2, 0.45),
    )

    fig.tight_layout()

    # Save outputs
    output_pdf = OUTPUT_DIR / "figure_c_ice_composition_layers.pdf"
    fig.savefig(output_pdf, format="pdf", dpi=DPI_PDF)
    print(f"Saved: {output_pdf}")

    output_png = OUTPUT_DIR / "figure_c_ice_composition_layers.png"
    fig.savefig(output_png, format="png", dpi=DPI_PNG)
    print(f"Saved: {output_png}")

    plt.close(fig)



def format_sci_notation(value):
    """Format a float as a LaTeX string: x.x \\cdot 10^{y}."""
    if value <= 0:
        return r"$0$"
    s = f"{value:.1e}"
    mantissa, exp = s.split("e")
    exp_int = int(exp)
    return rf"${mantissa} \cdot 10^{{{exp_int}}}$"


_ELEMENT_CASE = {
    "HE": "He", "LI": "Li", "BE": "Be", "NE": "Ne", "NA": "Na", "MG": "Mg",
    "AL": "Al", "SI": "Si", "CL": "Cl", "AR": "Ar", "CA": "Ca", "FE": "Fe",
    "NI": "Ni", "CU": "Cu", "ZN": "Zn",
}


def _fix_element_case(token):
    """Replace all-caps UCLCHEM element tokens with proper chemical case."""
    return _ELEMENT_CASE.get(token, token)


def format_chemical_formula(formula):
    """Format a chemical formula with LaTeX \\ce{} notation, preserving # and @ phase prefixes."""
    if not USE_TEX:
        return formula
    prefix = ""
    core = formula
    if formula.startswith("#"):
        prefix = r"\#"
        core = formula[1:]
    elif formula.startswith("@"):
        prefix = "@"
        core = formula[1:]
    core = _fix_element_case(core)
    return r"$" + prefix + r"\ce{" + core + r"}$"


# Grain constants (from surfacereactions.f90) for monolayer calculation
_GRAIN_RADIUS = 1e-5          # cm
_GRAIN_DENSITY = 3.0          # g cm⁻³
_GAS_DUST_MASS_RATIO = 100.0
_AMU = 1.66054e-24            # g
_SURFACE_SITE_DENSITY = 1.5e15  # cm⁻²
_GAS_DUST_DENSITY_RATIO = (
    4.0 * np.pi * (_GRAIN_RADIUS**3) * _GRAIN_DENSITY * _GAS_DUST_MASS_RATIO
) / (3.0 * _AMU)
_NUM_SITES_PER_GRAIN = _GRAIN_RADIUS**2 * _SURFACE_SITE_DENSITY * 4.0 * np.pi
_NUM_MONOLAYERS_IS_SURFACE = 2.0  # surface/bulk boundary


def plot_ice_formation_comparison():
    """Compare ice formation of H, OH, H2O, and CO across all three alpha models.

    Single-panel figure: each species gets a distinct cmcrameri colour;
    linestyles distinguish alpha models: solid = α=0.75 (baseline), dashed = α=0.25, dotted = α=0.5.
    """
    target_species = ["H", "OH", "H2O", "CO", "HCO", "CH3OH"]

    # Assign perceptually distinct colours from cmcrameri batlow
    species_cmap = cmc.cm.batlow if HAS_CMCRAMERI else plt.cm.tab10
    species_colors = {
        sp: species_cmap(val)
        for sp, val in zip(target_species, np.linspace(0.10, 0.90, len(target_species)))
    }

    print("Loading all three alpha models for ice formation comparison...")
    data_alpha025 = load_model_data("model_10K_alpha_025")
    data_alpha05 = load_model_data("model_10K_alpha_05")
    data_alpha075 = load_model_data("model_10K_alpha_075")

    if data_alpha025 is None or data_alpha05 is None or data_alpha075 is None:
        print("Warning: Could not load all three models")
        return

    phys_025, chem_025 = data_alpha025
    phys_05, chem_05 = data_alpha05
    phys_075, chem_075 = data_alpha075

    time_025 = phys_025["Time"].values
    time_05 = phys_05["Time"].values
    time_075 = phys_075["Time"].values

    ice_025 = compute_ice_species(chem_025)
    ice_05 = compute_ice_species(chem_05)
    ice_075 = compute_ice_species(chem_075)

    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_WIDTH * 1.2, 3.5))

    # Linestyles for each alpha (dashed/dotted = comparisons, solid = baseline α=0.75)
    linestyles = {
        "model_10K_alpha_025": "--",
        "model_10K_alpha_05": ":",
        "model_10K_alpha_075": "-",
    }
    model_data = {
        "model_10K_alpha_025": (time_025, ice_025),
        "model_10K_alpha_05": (time_05, ice_05),
        "model_10K_alpha_075": (time_075, ice_075),
    }

    for sp in target_species:
        color = species_colors[sp]
        label_ce = format_chemical_formula(sp)

        # Plot for each alpha model
        for model_key in ["model_10K_alpha_025", "model_10K_alpha_05", "model_10K_alpha_075"]:
            time, ice_dict = model_data[model_key]
            if sp in ice_dict:
                ax.plot(
                    time, ice_dict[sp],
                    color=color, linestyle=linestyles[model_key], linewidth=1.5,
                    label=label_ce if model_key == "model_10K_alpha_025" else "",
                    alpha=0.9,
                )

    ax.set_xlabel(r"Time (yr)")
    ax.set_ylabel(r"Relative ice abundance $x_i(-)$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e0, xlim_r)
    ax.set_ylim(1e-12, 1e0)
    ax.grid(True, alpha=0.25, linewidth=0.5, which="both")

    # Legend: species colours + linestyle meaning
    species_handles = [
        Line2D([0], [0], color=species_colors[sp], linewidth=1.8,
               label=format_chemical_formula(sp))
        for sp in target_species
    ]
    style_handles = [
        Line2D([0], [0], color="grey", linestyle="--", linewidth=1.5,
               label=MODELS["model_10K_alpha_025"]["name"]),
        Line2D([0], [0], color="grey", linestyle=":", linewidth=1.5,
               label=MODELS["model_10K_alpha_05"]["name"]),
        Line2D([0], [0], color="grey", linestyle="-",  linewidth=1.5,
               label=MODELS["model_10K_alpha_075"]["name"]),
    ]
    ax.legend(
        handles=species_handles + style_handles,
        fontsize=7, framealpha=0.95,
        loc="best", ncol=2,
    )

    fig.tight_layout()

    # Save outputs
    output_pdf = OUTPUT_DIR / "figure_c_ice_formation_comparison.pdf"
    fig.savefig(output_pdf, format="pdf", dpi=DPI_PDF)
    print(f"Saved: {output_pdf}")

    output_png = OUTPUT_DIR / "figure_c_ice_formation_comparison.png"
    fig.savefig(output_png, format="png", dpi=DPI_PNG)
    print(f"Saved: {output_png}")

    plt.close(fig)



def main():
    if not DATA_DIR.exists():
        print(f"Error: Data directory not found: {DATA_DIR}")
        print("Please run run.py first to generate model data.")
        return

    plot_ice_composition_layers()
    plot_ice_formation_comparison()


if __name__ == "__main__":
    main()

