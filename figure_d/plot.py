import pickle
import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Suppress StringDtype warnings during pickle loading
warnings.filterwarnings('ignore')

mpl.rcParams.update(
    {
        "text.usetex": True,
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
    }
)

# ============================================================================
# CONFIGURATION - Edit parameters here to customize plots
# ============================================================================

# Data configuration
DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)

# Figure dimensions (inches)
SINGLE_COLUMN_WIDTH = 3.5
COMPARISON_FIG_SIZE = (18, 12)  # 2×3 grid comparison plots
RATIO_FIG_SIZE = (18, 6)        # 1×3 grid ratio plot
PUBLICATION_FIG_SIZE = (SINGLE_COLUMN_WIDTH, 5.5)  # 2×1 stacked single-column

# Cosmic ray ionization rate labels
ZETA_LABELS = ["low", "medium", "high"]
ZETA_DISPLAY = {
    "low": r"$\zeta = 10^0 \zeta_0$",
    "medium": r"$\zeta = 10^2 \zeta_0$",
    "high": r"$\zeta = 10^4 \zeta_0$",
}

# Publication plot configuration
PUB_ZETA_CASES = [
    ("low", r"$\zeta = 1 \zeta_0$", "a)"),
    ("high", r"$\zeta = 10^4 \zeta_0$", "b)")
]

# Species to plot for each figure type
PLOT_SPECIES_SETS = {
    "ions": {
        "title": "Ion Abundances (GAR affects recombination on grains)",
        "species": ["E-", "H+", "C+", "S+", "SI+", "HE+", "HCO+", "H3+"],
    },
    "neutrals": {
        "title": "Neutral Atoms (Products of GAR)",
        "species": ["H", "H2", "C", "S", "SI", "HE", "O", "N"],
    },
    "molecules": {
        "title": "Molecular Abundances",
        "species": ["CO", "$CO", "H2O", "$H2O", "CH3OH", "$CH3OH", "CS", "$CS"],
    },
}

# Publication plot ion species (for main figure)
PUB_ION_SPECIES = ["E-", "H+", "C+", "HCO+", "H3+"]

# Species labels with proper notation (LaTeX-enabled)
SPECIES_LABELS = {
    "E-": r"e$^-$",
    "H+": r"H$^+$",
    "C+": r"C$^+$",
    "HCO+": r"HCO$^+$",
    "H3+": r"H$_3^+$",
}

# Ratio plot configuration
RATIO_KEY_IONS = ["E-", "H+", "C+", "S+"]

# Axis limits
ABUNDANCE_YLIM = (1e-14, 1e-3)
ABUNDANCE_XLIM = (1, 1e6)
RATIO_YLIM = (0.1, 10)

# Styling parameters
COMPARISON_LINEWIDTH = 1.5
PUBLICATION_LINEWIDTH = 1.0
GRID_ALPHA = 0.3
GRID_LINEWIDTH = 0.5

# Legend parameters
PUB_LEGEND_FONTSIZE = 8
PUB_LEGEND_NCOL = 4
PUB_LEGEND_BBOX = (-0.2, 1.05, 1.2, 0.2)  # Above top panel
PUB_LEGEND_LOC = 'lower center'

# Panel label parameters
PUB_PANEL_LABEL_FONTSIZE = 10
PUB_TITLE_FONTSIZE = 10

# Colormap settings (for publication plot)
# Options: cmc.roma (diverging), cmc.bamako (diverging), cmc.batlowK (categorical)
# Positions to sample from colormap for distinct colors
PUB_COLORMAP_NAME = 'roma'  # Diverging colormap for better color distinction
PUB_COLOR_POSITIONS = [0.1, 0.3, 0.5, 0.7, 0.9]  # Well-separated positions

# DPI settings
SAVE_DPI = 300

# ============================================================================
# END CONFIGURATION
# ============================================================================

# Paths for data loading and plot saving
data_dir = DATA_DIR
output_dir = OUTPUT_DIR

print("=" * 80)
print("Loading model results...")
print("=" * 80)

# Custom unpickler to handle StringDtype compatibility
import sys


class CompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # Handle StringDtype compatibility
        if module == 'pandas.core.arrays.string_' and name == 'StringDtype':
            try:
                return super().find_class(module, name)
            except AttributeError:
                # If StringDtype causes issues, return a dummy
                import pandas as pd
                return pd.StringDtype
        return super().find_class(module, name)

# Load baseline (no GAR) results
try:
    with open(data_dir / "baseline_no_gar_results.pkl", "rb") as f:
        results_no_gar = CompatUnpickler(f).load()
except Exception as e:
    print(f"Error with CompatUnpickler: {e}")
    with open(data_dir / "baseline_no_gar_results.pkl", "rb") as f:
        results_no_gar = pickle.load(f)

# Load GAR-enabled results
try:
    with open(data_dir / "with_gar_results.pkl", "rb") as f:
        results_with_gar = CompatUnpickler(f).load()
except Exception as e:
    print(f"Error with CompatUnpickler: {e}")
    with open(data_dir / "with_gar_results.pkl", "rb") as f:
        results_with_gar = pickle.load(f)

print("✓ Results loaded successfully")

# Create plots for each species set
for plot_type, config in PLOT_SPECIES_SETS.items():
    print(f"\nCreating {plot_type} comparison plot...")

    fig, axes = plt.subplots(2, 3, figsize=COMPARISON_FIG_SIZE, tight_layout=True)
    axes = axes.flatten()

    for i, zeta_label in enumerate(ZETA_LABELS):
        # Top row: No GAR
        ax_no_gar = axes[i]
        df_no_gar = results_no_gar[zeta_label]["dataframe"]

        # Bottom row: With GAR
        ax_with_gar = axes[i + 3]
        df_with_gar = results_with_gar[zeta_label]["dataframe"]

        # Plot species for no GAR (solid lines)
        for species in config["species"]:
            if species in df_no_gar.columns:
                ax_no_gar.plot(
                    df_no_gar["Time"],
                    df_no_gar[species],
                    label=species,
                    linewidth=2,
                )

        # Overlay GAR results on no-GAR panel (translucent, no legend)
        for species in config["species"]:
            if species in df_with_gar.columns:
                ax_no_gar.plot(
                    df_with_gar["Time"],
                    df_with_gar[species],
                    label='_nolegend_',  # Suppress legend entry
                    linewidth=2,
                    linestyle="-",
                    alpha=0.3,  # Translucent overlay
                )

        # Plot species for with GAR (solid lines)
        for species in config["species"]:
            if species in df_with_gar.columns:
                ax_with_gar.plot(
                    df_with_gar["Time"],
                    df_with_gar[species],
                    label=species,
                    linewidth=2,
                    linestyle="-",
                )

        # Configure axes
        for ax in [ax_no_gar, ax_with_gar]:
            ax.set(
                xscale="log",
                yscale="log",
                ylim=(1e-30, 1),
                xlim=(1e-6, 1e6),
                xlabel="Time [yr]",
                ylabel=r"Fractional abundance $x_i=n_i/n_{{\mathrm{{H,nuclei}}}}\;(-)$",
            )
            ax.grid(True, alpha=0.3)

        # Titles
        ax_no_gar.set_title(f"No GAR - {ZETA_DISPLAY[zeta_label]}", fontsize=12, fontweight='bold')
        ax_with_gar.set_title(f"With GAR - {ZETA_DISPLAY[zeta_label]}", fontsize=12, fontweight='bold')

        # Add legend to first column only
        if i == 0:
            ax_no_gar.legend(bbox_to_anchor=(-0.25, 0.5), loc="center right", fontsize=9)
            ax_with_gar.legend(bbox_to_anchor=(-0.25, 0.5), loc="center right", fontsize=9)

    # Add row labels
    axes[0].text(
        0.02, 0.98, "WITHOUT GAR",
        transform=axes[0].transAxes,
        fontsize=14, fontweight='bold',
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    )
    axes[3].text(
        0.02, 0.98, "WITH GAR",
        transform=axes[3].transAxes,
        fontsize=14, fontweight='bold',
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8)
    )

    # Overall title
    fig.suptitle(
        f"{config['title']}\nComparison across cosmic ray ionization rates",
        fontsize=16, fontweight='bold', y=0.995
    )

    # Save figure
    output_file = output_dir / f"gar_comparison_{plot_type}.png"
    fig.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved to: {output_file}")

# Create a difference plot showing the effect of GAR
print("\nCreating GAR effect (difference) plot...")
fig, axes = plt.subplots(1, 3, figsize=RATIO_FIG_SIZE, tight_layout=True)

# Focus on ions most affected by GAR
key_ions = RATIO_KEY_IONS

for i, zeta_label in enumerate(ZETA_LABELS):
    ax = axes[i]

    df_no_gar = results_no_gar[zeta_label]["dataframe"]
    df_with_gar = results_with_gar[zeta_label]["dataframe"]

    for species in key_ions:
        if species in df_no_gar.columns and species in df_with_gar.columns:
            # Calculate ratio: with_GAR / no_GAR
            ratio = df_with_gar[species] / (df_no_gar[species] + 1e-30)  # Add small value to avoid division by zero
            ax.plot(
                df_with_gar["Time"],
                ratio,
                label=species,
                linewidth=2,
            )

    ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1, alpha=0.5, label='No change')
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="Time [yr]",
        ylabel="Abundance ratio (with GAR / no GAR)",
        title=f"{ZETA_DISPLAY[zeta_label]}",
        xlim=(1, 1e6),
    )
    ax.grid(True, alpha=0.3)

    if i == 0:
        ax.legend(loc='best', fontsize=10)

fig.suptitle(
    "Effect of GAR: Abundance Ratio (with GAR / without GAR)\nRatio < 1 means GAR reduces ion abundance",
    fontsize=14, fontweight='bold'
)

output_file = output_dir / "gar_effect_ratio.png"
fig.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"  ✓ Saved to: {output_file}")

print("\n" + "=" * 80)
print("✓ All comparison plots created successfully!")
print("=" * 80)
print(f"\nPlots saved to: {output_dir}/")
print("  - gar_comparison_ions.png")
print("  - gar_comparison_neutrals.png")
print("  - gar_comparison_molecules.png")
print("  - gar_effect_ratio.png")
print("\nGAR (Grain-Assisted Recombination) provides an additional pathway for ions")
print("to recombine on grain surfaces, particularly important at high cosmic ray rates.")

# =============================================================================
# Publication-ready plot (2x1 stacked panels with overlay)
# =============================================================================
print("\n" + "=" * 80)
print("Creating publication-ready GAR comparison plot...")
print("=" * 80)

try:
    import cmcrameri.cm as cmc
    import scienceplots  # noqa: F401

    # Set style
    plt.style.use(['science', 'no-latex'])

    # Use configured ion species for publication plot
    ion_species = PUB_ION_SPECIES

    # Generate colors from diverging colormap for better distinction
    # Use configured colormap and positions from configuration section
    colormap = getattr(cmc, PUB_COLORMAP_NAME)
    colors = [colormap(pos) for pos in PUB_COLOR_POSITIONS[:len(ion_species)]]

    # Create figure with 2x1 layout (stacked vertically)
    fig, axes = plt.subplots(2, 1, figsize=PUBLICATION_FIG_SIZE, sharex=True)

    # Top row: low zeta (1e0), Bottom row: high zeta (1e4)
    zeta_cases = PUB_ZETA_CASES

    for row, (zeta_label, zeta_title, panel_label_top) in enumerate(zeta_cases):
        ax_abundance = axes[row]
        df_no_gar = results_no_gar[zeta_label]["dataframe"]
        df_with_gar = results_with_gar[zeta_label]["dataframe"]

        # Plot each species in abundance panel
        for species, color in zip(ion_species, colors):
            if species in df_no_gar.columns and species in df_with_gar.columns:
                # With GAR: solid line (plot first so it appears in legend)
                ax_abundance.plot(
                    df_with_gar["Time"],
                    df_with_gar[species],
                    linestyle="-",
                    color=color,
                    linewidth=PUBLICATION_LINEWIDTH,
                    label=SPECIES_LABELS.get(species, species) if row == 0 else ""
                )
                # Without GAR: dashed line (plot second, no label)
                ax_abundance.plot(
                    df_no_gar["Time"],
                    df_no_gar[species],
                    linestyle="--",
                    color=color,
                    linewidth=PUBLICATION_LINEWIDTH,
                )

        # Configure abundance axes
        ax_abundance.set(
            xscale="log",
            yscale="log",
            ylim=ABUNDANCE_YLIM,
            xlim=ABUNDANCE_XLIM,
            ylabel=r"Fractional abundance $x_i\;(-)$",
        )

        # Only add x-label to bottom panel
        if row == 1:
            ax_abundance.set_xlabel("Time (yr)")

        ax_abundance.grid(True, alpha=GRID_ALPHA, linewidth=GRID_LINEWIDTH)

        # Panel title
        ax_abundance.set_title(zeta_title, fontsize=PUB_TITLE_FONTSIZE)

        # Panel label (a), (b)
        ax_abundance.text(
            0.03, 0.9, panel_label_top,
            transform=ax_abundance.transAxes,
            fontsize=PUB_PANEL_LABEL_FONTSIZE,
            verticalalignment='top',
            horizontalalignment='left',
            fontweight='bold'
        )

    # Create combined legend for abundance panels
    # First, add species legend entries (from top panel)
    handles, labels = axes[0].get_legend_handles_labels()

    # Add line style legend entries
    from matplotlib.lines import Line2D
    style_handles = [
        Line2D([0], [0], color='gray', linestyle='--', linewidth=1.0, label='No GAR'),
        Line2D([0], [0], color='gray', linestyle='-', linewidth=1.0, label='With GAR'),
    ]

    # Combine legends: species + line styles
    all_handles = handles + style_handles
    all_labels = labels + ['No GAR', 'With GAR']

    # Place legend above top panel with 5 columns
    axes[0].legend(
        all_handles, all_labels,
        bbox_to_anchor=PUB_LEGEND_BBOX,
        loc=PUB_LEGEND_LOC,
        fontsize=PUB_LEGEND_FONTSIZE,
        mode="expand",
        # frameon=False,
        ncol=PUB_LEGEND_NCOL
    )

    # Adjust layout
    plt.tight_layout()

    # Save figure
    output_pdf = output_dir / "gar_comparison_publication.pdf"
    output_png = output_dir / "gar_comparison_publication.png"

    fig.savefig(output_pdf, dpi=SAVE_DPI, bbox_inches='tight')
    fig.savefig(output_png, dpi=SAVE_DPI, bbox_inches='tight')

    print(f"  ✓ Saved to: {output_pdf}")
    print(f"  ✓ Saved to: {output_png}")
    print("\n✓ Publication-ready plot created successfully!")

except ImportError as e:
    print(f"\n⚠ Could not create publication-ready plot: {e}")
    print("  Install required packages: pip install SciencePlots cmcrameri")
except Exception as e:
    print(f"\n⚠ Error creating publication-ready plot: {e}")
    import traceback
    traceback.print_exc()
