from pathlib import Path

import cmcrameri as cmc
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import uclchem

DATA_DIR = Path("data")
OUT_DIR = Path(__file__).parent / "figures"
OUT_DIR.mkdir(exist_ok=True)
SAVE_FILE = DATA_DIR / "figure_a_models.h5"

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 11,
        "axes.titlesize": 14,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "lines.linewidth": 1.5,
        "text.usetex": True,
    }
)

# Generate colors using cmcrameri
try:
    # Define model groups that should share colors
    model_groups = [
        ["cloud_freefall", "prestellar_core"],
        ["pre_cshock", "cshock"],
        ["jshock"],
        ["be1"],
        ["be4"],
        ["ambipolar"],
        ["filament"],
    ]
    cmap = cmc.cm.batlow
    # Manually specify colormap positions for better color separation
    vals = [0.05, 0.25, 0.55, 0.65, 0.75, 0.85, 0.95]
    group_colors = [mpl.colors.to_hex(cmap(v)) for v in vals]

    COLOR_MAP = {}
    for group, color in zip(model_groups, group_colors):
        for model in group:
            COLOR_MAP[model] = color
except Exception:
    # Fallback to original colors if cmcrameri fails
    COLOR_MAP = {
        "cloud_freefall": "#1b9e77",
        "prestellar_core": "#1b9e77",
        "pre_cshock": "#d95f02",
        "cshock": "#d95f02",
        "jshock": "#7570b3",
        "be1": "#e7298a",
        "be4": "#66a61e",
        "ambipolar": "#e6ab02",
        "filament": "#a6761d",
    }

STAGE1 = [
    "cloud_freefall",
    "be1",
    "be4",
    "ambipolar",
    "filament",
]
STAGE2 = [
    "prestellar_core",
    "cshock",
    "jshock",
]

# Separate color map for temperatures using a different colormap
try:
    temp_cmap = cmc.cm.vik  # Use vik colormap for temperatures
    temp_vals = np.linspace(0.2, 0.8, len(STAGE2))
    TEMP_COLOR_MAP = {
        name: mpl.colors.to_hex(temp_cmap(v)) for name, v in zip(STAGE2, temp_vals)
    }
except Exception:
    TEMP_COLOR_MAP = {
        "prestellar_core": "#d62728",
        "cshock": "#ff7f0e",
        "jshock": "#9467bd",
    }

SPECIES = ["CO", "HCO", "H2CO", "CH3OH"]
try:
    cmap = cmc.cm.batlow
    vals = np.linspace(0.15, 0.85, len(SPECIES))
    cmap_colors = [mpl.colors.to_hex(cmap(v)) for v in vals]
    SPECIES_COLORS = dict(zip(SPECIES, cmap_colors))
except Exception:
    SPECIES_COLORS = {
        "CO": "#1f77b4",
        "HCO": "#ff7f0e",
        "H2CO": "#ff7f0e",
        "CH3OH": "#2ca02c",
    }

PHYSICAL_FIGSIZE = (3.5, 5.5)
PHYSICAL_GRIDSPEC = {
    "left": 0.15,
    "right": 0.95,
    "top": 0.93,
    "bottom": 0.12,
    "hspace": 0.15,
}
CHEMISTRY_FIGSIZE = (3.5, 5.5)
CHEMISTRY_GRIDSPEC = {
    "left": 0.18,
    "right": 0.95,
    "top": 0.93,
    "bottom": 0.12,
    "hspace": 0.25,
}

SPECIES_LABELS = {
    "CO": r"CO",
    "HCO": r"HCO",
    "H2CO": r"H$_2$CO",
    "CH3OH": r"CH$_3$OH",
}

STAGE1_PHYS = {"xscale": "log", "yscale": "log", "xlim": (1e3, 5e7), "ylim": (1e2, 1e9)}
STAGE2_PHYS = {"xscale": "log", "yscale": "log", "xlim": (1e-8, 5e7),}

# Broken x-axis ranges for Stage 2
STAGE2_LEFT_XLIM = (1e-7, 1e-5)
STAGE2_RIGHT_XLIM = (1e1, 2e7)

STAGE1_CHEM = {
    "xscale": "log",
    "yscale": "log",
    "xlim": (1e6, 1e7),
    "ylim": (1e-15, 1e-3),
}
STAGE2_CHEM = {
    "xscale": "log",
    "yscale": "log",
    "xlim": (1e3, 1e7),
    "ylim": (1e-10, 1e-3),
}

# Default annotation settings
ANNOTATION_OFFSET = (6, 0)
ANNOTATION_FONTSIZE = 7

# Nice labels for model names
LABEL_MAP = {
    "cloud_freefall": "Free-fall",
    "prestellar_core": "Protostellar core",
    "pre_cshock": "Pre-shock",
    "cshock": "C-shock",
    "jshock": "J-shock",
    "be1": "Bonnor-Ebert 1.1",
    "be4": "Bonnor-Ebert 4",
    "ambipolar": "Ambipolar diffusion",
    "filament": "Filament",
}

# Custom label offsets for Stage 1 physical parameters (density)
LABEL_OFFSET_STAGE1_PHYS = {
    "cloud_freefall": (2, 5),
    "be1": (2, 5),
    "be4": (2, 5),
    "ambipolar": (2, 5),
    "filament": (2, -5),
}

# Custom label offsets for Stage 2 physical parameters (density)
LABEL_OFFSET_STAGE2_DENSITY = {
    "prestellar_core": (-2, -5),
    "cshock": (-2, -5),
    "jshock": (-2, +5),
}

# Custom label offsets for Stage 2 physical parameters (temperature)
LABEL_OFFSET_STAGE2_TEMP = {
    "prestellar_core": (6, 15),
    "cshock": (6, 0),
    "jshock": (6, -15),
}

# Custom label offsets for Stage 1 chemistry (ice)
LABEL_OFFSET_STAGE1_CHEM_ICE = {
    "CO": (3, -8),
    "HCO": (3, -8),
    "H2CO": (3, -8),
    "CH3OH": (3, -8),
}

# Custom label offsets for Stage 1 chemistry (gas)
LABEL_OFFSET_STAGE1_CHEM_GAS = {
    "CO": (3, 0),
    "HCO": (3, -2.5),
    "H2CO": (3, -9),
    "CH3OH": (3, 1),
}

# Custom label offsets for Stage 2 chemistry (gas)
LABEL_OFFSET_STAGE2_GAS = {
    "CO": (3, 0),
    "HCO": (3, 0),
    "H2CO": (3, 0),
    "CH3OH": (3, 0),
}

LINESTYLE_GAS = "-"
LINESTYLE_ICE = "--"
LINESTYLE_STAGE2_GAS = "-"
LINESTYLE_STAGE2_ICE = "--"
LINEWIDTH_PRIMARY = 1.4
LINEWIDTH_SECONDARY = 1.2
LINEWIDTH_ICE = 1.0


def load_physics_df(name):
    if SAVE_FILE.exists():
        try:
            model_obj = uclchem.model.load_model(file=str(SAVE_FILE), name=name)
            phys_df = model_obj.get_dataframes(joined=False)[0]
            return phys_df
        except Exception:
            pass
    for suffix in ["_physics.csv", "_stage2_physics.csv", "_stage1_physics.csv"]:
        path = DATA_DIR / f"{name}{suffix}"
        if path.exists():
            return pd.read_csv(path)
    return None


def load_chem_df(name):
    """Return a chemistry dataframe with a Time column attached (if available).
    The saved model get_dataframes(joined=False) returns [phys_df, chem_df].
    """
    if SAVE_FILE.exists():
        try:
            model_obj = uclchem.model.load_model(file=str(SAVE_FILE), name=name)
            dfs = model_obj.get_dataframes(joined=False)
            if len(dfs) > 1:
                phys_df = dfs[0]
                chem_df = dfs[1].copy()
                chem_df["Time"] = phys_df["Time"].values
                return chem_df
        except Exception:
            pass
    for suffix in ["_species.csv", "_chemistry.csv"]:
        path = DATA_DIR / f"{name}{suffix}"
        if path.exists():
            df = pd.read_csv(path)
            if "Time" not in df.columns:
                p = load_physics_df(name)
                if p is not None and "Time" in p.columns and len(p) == len(df):
                    df["Time"] = p["Time"].values
            return df
    return None


def plot_physical_figure(savefile=None, show=False, save_png=True):
    if savefile is None:
        savefile = OUT_DIR / "figure_a_physical.pdf"
    fig = plt.figure(figsize=PHYSICAL_FIGSIZE)

    # Width ratios for the broken x-axis (Stage 2) columns, computed up front so
    # a single GridSpec can be shared by both rows. Using one GridSpec (rather
    # than a nested subgridspec for row 2 only) guarantees that the top panel's
    # right edge and the bottom-right panel's right edge land on the exact same
    # "right" boundary, since they're both derived from the same column layout.
    left_log_range = np.log10(STAGE2_LEFT_XLIM[1]) - np.log10(STAGE2_LEFT_XLIM[0])
    right_log_range = np.log10(STAGE2_RIGHT_XLIM[1]) - np.log10(STAGE2_RIGHT_XLIM[0])
    left_width = left_log_range
    right_width = right_log_range
    width_ratios = [left_width, right_width]

    gs = fig.add_gridspec(
        2,
        2,
        **{
            "left": PHYSICAL_GRIDSPEC["left"],
            "right": PHYSICAL_GRIDSPEC["right"],
            "top": PHYSICAL_GRIDSPEC["top"],
            "bottom": PHYSICAL_GRIDSPEC["bottom"],
            "hspace": PHYSICAL_GRIDSPEC["hspace"],
            "wspace": 0.05,
            "height_ratios": [1, 1],
            "width_ratios": width_ratios,
        },
    )
    ax_t1 = fig.add_subplot(gs[0, :])
    ax_t1.tick_params(labelsize=8)

    # Plot Stage 1
    for name in STAGE1:
        df = load_physics_df(name)
        if df is None or "Time" not in df.columns or "Density" not in df.columns:
            continue
        color = COLOR_MAP.get(name, "#333333")
        (line,) = ax_t1.plot(
            df["Time"], df["Density"], color=color, linewidth=LINEWIDTH_PRIMARY
        )
        mask = np.isfinite(df["Time"]) & np.isfinite(df["Density"])
        if mask.any():
            t_vals = df["Time"].values[mask]
            d_vals = df["Density"].values[mask]
            x_anchor = float(STAGE1_PHYS["xlim"][0])
            idx_t = int(np.argmin(np.abs(t_vals - x_anchor)))
            x = x_anchor
            y = float(d_vals[idx_t])
            offset = LABEL_OFFSET_STAGE1_PHYS.get(name, ANNOTATION_OFFSET)
            label = LABEL_MAP.get(name, name.replace("_", " "))
            ax_t1.annotate(
                label,
                xy=(x, y),
                xytext=offset,
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=ANNOTATION_FONTSIZE,
                color=color,
                annotation_clip=False,
            )
    ax_t1.set_xscale(STAGE1_PHYS["xscale"])
    ax_t1.set_yscale(STAGE1_PHYS["yscale"])
    ax_t1.set_xlim(STAGE1_PHYS["xlim"])

    # Broken x-axis for Stage 2: same GridSpec as the top row, just the bottom row's
    # two columns (side-by-side, equal height).
    ax2a = fig.add_subplot(gs[1, 0])  # Early times
    ax2b = fig.add_subplot(gs[1, 1])  # Late times

    # Vertical position for the Density/Temperature legend, floated in the gap
    # between the top and bottom rows but weighted to sit just above the bottom
    # panels rather than centered (or hugging the top panel).
    LEGEND_GAP_FRACTION = 0.25  # 0 = at bottom-row top edge, 1 = at top-row bottom edge
    gap_top = ax_t1.get_position().y0       # bottom edge of the top row
    gap_bottom = ax2a.get_position().y1     # top edge of the bottom row
    legend_gap_y = gap_bottom + (gap_top - gap_bottom) * LEGEND_GAP_FRACTION

    # Set scales and limits
    for ax in (ax2a, ax2b):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.tick_params(labelsize=8)

    # Set x-limits for each segment
    ax2a.set_xlim(STAGE2_LEFT_XLIM)
    ax2b.set_xlim(STAGE2_RIGHT_XLIM)

    # Create twin axes for temperature
    ax2a_temp = ax2a.twinx()
    ax2b_temp = ax2b.twinx()
    ax2a_temp.set_yscale("log")
    ax2b_temp.set_yscale("log")

    # Plot Stage 2 data
    for name in STAGE2:
        df = load_physics_df(name)
        if df is None or "Time" not in df.columns:
            continue
        color = COLOR_MAP.get(name, "#333333")
        if "Density" in df.columns:
            ax2a.plot(
                df["Time"], df["Density"], color=color, linewidth=LINEWIDTH_PRIMARY
            )
            ax2b.plot(
                df["Time"], df["Density"], color=color, linewidth=LINEWIDTH_PRIMARY
            )
            # Annotate on ax2b (late times)
            mask = np.isfinite(df["Time"]) & np.isfinite(df["Density"])
            if mask.any():
                x = float(df["Time"].values[mask][-1])
                y = float(df["Density"].values[mask][-1])
                offset = LABEL_OFFSET_STAGE2_DENSITY.get(name, ANNOTATION_OFFSET)
                label = LABEL_MAP.get(name, name.replace("_", " "))
                ax2b.annotate(
                    label,
                    xy=(x, y),
                    xytext=offset,
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=ANNOTATION_FONTSIZE,
                    color=color,
                    annotation_clip=False,
                )
        if "gasTemp" in df.columns:
            ax2a_temp.plot(
                df["Time"],
                df["gasTemp"],
                color=color,
                linestyle="--",
                linewidth=LINEWIDTH_ICE,
            )
            ax2b_temp.plot(
                df["Time"],
                df["gasTemp"],
                color=color,
                linestyle="--",
                linewidth=LINEWIDTH_ICE,
            )

    # Hide spines and ticks at the break
    ax2a.spines["right"].set_visible(False)
    ax2b.spines["left"].set_visible(False)
    ax2a_temp.spines["right"].set_visible(False)
    ax2b_temp.spines["left"].set_visible(False)

    # Hide ticks and labels at the interior break
    ax2a.yaxis.set_ticks_position("left")
    ax2b.yaxis.set_ticks_position("none")  # No ticks for ax2b density (hidden)
    ax2a_temp.yaxis.set_ticks_position("left")
    ax2b_temp.yaxis.set_ticks_position("right")

    # Remove any right-side ticks from left panels and left-side ticks from right panels
    ax2a.tick_params(labeltop=False, labelright=False)
    ax2b.tick_params(labelleft=False, labelright=False)  # No labels on ax2b
    ax2a_temp.yaxis.set_visible(False)
    ax2b_temp.tick_params(labelleft=False)

    # Add diagonal break markers on x-axis (rotated 90 degrees for horizontal break)
    d = 0.3  # proportion of horizontal extent of the slanted line
    kwargs = dict(
        marker=[(-d, 1), (d, -1)],
        markersize=10,
        linestyle="none",
        color="k",
        mec="k",
        mew=1,
        clip_on=False,
    )
    ax2a.plot([1, 1], [0, 1], transform=ax2a.transAxes, **kwargs)
    ax2b.plot([0, 0], [0, 1], transform=ax2b.transAxes, **kwargs)

    # Set labels
    ax2b_temp.set_ylabel("Temperature (K)")

    # Float the Density/Temperature legend in the gap between the top and bottom rows
    proxy_lines = [
        Line2D([0], [0], color="0.2", linestyle="-", linewidth=LINEWIDTH_PRIMARY),
        Line2D([0], [0], color="0.2", linestyle="--", linewidth=LINEWIDTH_ICE),
    ]
    leg = fig.legend(
        proxy_lines,
        ["Density", "Temperature"],
        bbox_to_anchor=(0.5, legend_gap_y),
        loc="center",
        ncols=2,
        fontsize=8,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        edgecolor="black",
    )

    # Add figure-level labels
    fig.supylabel(r"Number density $n_{{\mathrm{{H,nuclei}}}}\;$(cm$^{-3}$)", fontsize=11)
    fig.supxlabel("Time (yr)", fontsize=11)
    fig.savefig(savefile, format="pdf", dpi=300, bbox_inches="tight")
    print(f"Saved physical parameters figure to {savefile}")

    if save_png:
        png_file = savefile.with_suffix(".png")
        fig.savefig(png_file, format="png", dpi=150, bbox_inches="tight")
        print(f"Saved PNG to {png_file}")

    if show:
        plt.show()


def plot_chemistry_figure(savefile=None, show=False, save_png=True):
    if savefile is None:
        savefile = OUT_DIR / "figure_a_chemistry.pdf"
    fig = plt.figure(figsize=CHEMISTRY_FIGSIZE)
    gs = fig.add_gridspec(
        2,
        1,
        **{
            "left": CHEMISTRY_GRIDSPEC["left"],
            "right": CHEMISTRY_GRIDSPEC["right"],
            "top": CHEMISTRY_GRIDSPEC["top"],
            "bottom": CHEMISTRY_GRIDSPEC["bottom"],
            "hspace": CHEMISTRY_GRIDSPEC["hspace"],
            "height_ratios": [1, 1],
        },
    )
    ax_m1 = fig.add_subplot(gs[0])
    ax_m2 = fig.add_subplot(gs[1])
    for ax in (ax_m1, ax_m2):
        ax.tick_params(labelsize=8)
    chem_left = load_chem_df("cloud_freefall")
    if chem_left is not None and "Time" in chem_left.columns:
        for sp in SPECIES:
            # Plot gas phase if available
            if sp in chem_left.columns:
                line1 = ax_m1.plot(
                    chem_left["Time"],
                    chem_left[sp],
                    color=SPECIES_COLORS[sp],
                    linestyle=LINESTYLE_STAGE2_GAS,
                    linewidth=LINEWIDTH_SECONDARY,
                )[0]
                mask = np.isfinite(chem_left["Time"]) & np.isfinite(chem_left[sp])
                if mask.any():
                    x = float(chem_left["Time"].values[mask][-1])
                    y = float(chem_left[sp].values[mask][-1])
                    offset = LABEL_OFFSET_STAGE1_CHEM_GAS.get(sp, ANNOTATION_OFFSET)
                    ax_m1.annotate(
                        SPECIES_LABELS[sp],
                        xy=(x, y),
                        xytext=offset,
                        textcoords="offset points",
                        ha="left",
                        va="center",
                        fontsize=ANNOTATION_FONTSIZE,
                        color=SPECIES_COLORS[sp],
                        annotation_clip=False,
                    )
            # Plot ice phase
            ice = None
            surf = f"#{sp}"
            bulk = f"@{sp}"
            if surf in chem_left.columns:
                ice = chem_left[surf].fillna(0).copy()
            if bulk in chem_left.columns:
                ice = (
                    chem_left[bulk].fillna(0).copy()
                    if ice is None
                    else ice + chem_left[bulk].fillna(0).copy()
                )
            if ice is not None:
                ax_m1.plot(
                    chem_left["Time"],
                    ice,
                    color=SPECIES_COLORS[sp],
                    linestyle=LINESTYLE_STAGE2_ICE,
                    linewidth=LINEWIDTH_ICE,
                )
        ax_m1.set_xscale(STAGE1_CHEM["xscale"])
        ax_m1.set_yscale(STAGE1_CHEM["yscale"])
        ax_m1.set_xlim(STAGE1_CHEM["xlim"])
        ax_m1.set_ylim(STAGE1_CHEM["ylim"])
        # Add subplot label
        ax_m1.text(0.02, 0.98, "a) Free-fall collapse", transform=ax_m1.transAxes,
                   fontsize=9, va='top', ha='left')
    else:
        ax_m1.text(
            0.5, 0.5, "No chemistry for cloud_freefall", ha="center", va="center"
        )
    chem_right = load_chem_df("prestellar_core")
    if chem_right is not None and "Time" in chem_right.columns:
        for sp in SPECIES:
            if sp in chem_right.columns:
                line3 = ax_m2.plot(
                    chem_right["Time"],
                    chem_right[sp],
                    color=SPECIES_COLORS[sp],
                    linestyle=LINESTYLE_STAGE2_GAS,
                    linewidth=LINEWIDTH_SECONDARY,
                )[0]
                mask = np.isfinite(chem_right["Time"]) & np.isfinite(chem_right[sp])
                if mask.any():
                    x = float(chem_right["Time"].values[mask][-1])
                    y = float(chem_right[sp].values[mask][-1])
                    offset = LABEL_OFFSET_STAGE2_GAS.get(sp, ANNOTATION_OFFSET)
                    ax_m2.annotate(
                        SPECIES_LABELS[sp],
                        xy=(x, y),
                        xytext=offset,
                        textcoords="offset points",
                        ha="left",
                        va="center",
                        fontsize=ANNOTATION_FONTSIZE,
                        color=SPECIES_COLORS[sp],
                        annotation_clip=False,
                    )
            ice = None
            surf = f"#{sp}"
            bulk = f"@{sp}"
            if surf in chem_right.columns:
                ice = chem_right[surf].fillna(0).copy()
            if bulk in chem_right.columns:
                ice = (
                    chem_right[bulk].fillna(0).copy()
                    if ice is None
                    else ice + chem_right[bulk].fillna(0).copy()
                )
            if ice is not None:
                line4 = ax_m2.plot(
                    chem_right["Time"],
                    ice,
                    color=SPECIES_COLORS[sp],
                    linestyle=LINESTYLE_STAGE2_ICE,
                    linewidth=LINEWIDTH_ICE,
                )[0]
        ax_m2.set_xscale(STAGE2_CHEM["xscale"])
        ax_m2.set_yscale(STAGE2_CHEM["yscale"])
        ax_m2.set_xlim(STAGE2_CHEM["xlim"])
        ax_m2.set_ylim(STAGE2_CHEM["ylim"])
        ax_m2.set_xlabel("Time (yr)")
        # Add subplot label
        ax_m2.text(0.02, 0.98, "b) Protostellar core", transform=ax_m2.transAxes,
                   fontsize=9, va='top', ha='left')
        # Add legend between plots
        proxy_lines = [
            Line2D([0], [0], color="0.2", linestyle=LINESTYLE_STAGE2_GAS),
            Line2D([0], [0], color="0.2", linestyle=LINESTYLE_STAGE2_ICE),
        ]
        ax_m1.legend(
            proxy_lines,
            ["Gas", "Ice"],
            bbox_to_anchor=(0.0, 0.0),
            loc="lower left",
            ncols=1,
            fontsize=8,
            frameon=True,
            fancybox=False,
            framealpha=1.0,
            edgecolor="black",
        )
        fig.supylabel(r"Fractional abundance $x_i=n_i/n_{{\mathrm{{H,nuclei}}}}\;(-)$", fontsize=11)
    else:
        ax_m2.text(
            0.5, 0.5, "No chemistry for prestellar_core", ha="center", va="center"
        )
    fig.savefig(savefile, format="pdf", dpi=300, bbox_inches="tight")
    print(f"Saved chemistry figure to {savefile}")

    if save_png:
        png_file = savefile.with_suffix(".png")
        fig.savefig(png_file, format="png", dpi=300, bbox_inches="tight")
        print(f"Saved PNG to {png_file}")

    if show:
        plt.show()


if __name__ == "__main__":
    plot_physical_figure()
    plot_chemistry_figure()
