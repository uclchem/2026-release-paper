import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from uclchem.model import load_model

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path("data")
OUT_DIR = Path(__file__).parent / "figures"
OUT_DIR.mkdir(exist_ok=True)

UMIST22_H5 = DATA_DIR / "figure_h_umist22.h5"
KIDA24_H5 = DATA_DIR / "figure_h_kida24.h5"

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
USE_TEX = os.environ.get("UCLCHEM_USE_TEX", "1") == "1"

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        **({"text.usetex": True, "text.latex.preamble": r"\usepackage{chemformula}"} if USE_TEX else {}),
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "lines.linewidth": 1.5,
    }
)

# ---------------------------------------------------------------------------
# Species and colours
# ---------------------------------------------------------------------------
SPECIES = ["OH", "OCS", "CO", "CS", "CH3OH"]

SPECIES_LABELS = {
    sp: (r"\ch{" + sp + r"}" if USE_TEX else sp)
    for sp in SPECIES
}

try:
    import cmcrameri.cm as cmc
    _cmap = cmc.batlow
except ImportError:
    _cmap = mpl.colormaps["tab10"]

SPECIES_COLORS = {
    sp: mpl.colors.to_hex(_cmap(v))
    for sp, v in zip(SPECIES, np.linspace(0.1, 0.9, len(SPECIES)))
}

# ---------------------------------------------------------------------------
# Model stages to plot
# ---------------------------------------------------------------------------
STAGES = [
    ("static",  "Static cloud"),
    ("phase1",  "Stage 1: Collapse"),
    ("phase2",  "Stage 2: Warm-up"),
]

# Custom x-axis ranges for each stage
XLIM_RANGES = {
    "static": (1.0, None),           # default (no upper limit)
    "phase1": (1e4, 1e7),            # Phase 1 collapse
    "phase2": (1e3, 1e6),            # Phase 2 warm-up
}


def get_time_gas_ice(h5_file, model_name, species_list):
    """Return (time_yr, gas_dict, ice_dict) where ice = surface + bulk."""
    model = load_model(file=str(h5_file), name=model_name)
    phys_df, chem_df = model.get_dataframes(joined=False)[:2]
    time = phys_df["Time"].values
    gas, ice = {}, {}
    for sp in species_list:
        if sp in chem_df.columns:
            gas[sp] = chem_df[sp].values
        surf = chem_df.get("#" + sp)
        bulk = chem_df.get("@" + sp)
        if surf is not None and bulk is not None:
            ice[sp] = surf.values + bulk.values
        elif surf is not None:
            ice[sp] = surf.values
        elif bulk is not None:
            ice[sp] = bulk.values
    return time, gas, ice


EXAMPLE_SPECIES = ["H", "H2", "H2O", "CO", "CH3OH"]
EXAMPLE_ICE_PREFIXES = ("#", "@")  # surface, bulk


def uclchem_example(h5_file, output_dir):
    """Plot chemistry over time for the static model — gas (solid) and ice (dashed)."""
    model = load_model(file=str(h5_file), name="static")
    phys_df, chem_df = model.get_dataframes(joined=False)[:2]
    time = phys_df["Time"].values
    mask = time >= 1.0
    t = time[mask]

    try:
        import cmcrameri.cm as cmc
        cmap = cmc.batlow
    except ImportError:
        cmap = mpl.colormaps["tab10"]

    colors = {
        sp: mpl.colors.to_hex(cmap(v))
        for sp, v in zip(EXAMPLE_SPECIES, np.linspace(0.1, 0.9, len(EXAMPLE_SPECIES)))
    }

    fig, ax = plt.subplots(figsize=(3.5, 2.75), constrained_layout=True)

    for sp in EXAMPLE_SPECIES:
        color = colors[sp]
        if sp in chem_df.columns:
            ax.plot(t, chem_df[sp].values[mask], color=color, linestyle="solid")
        ice = None
        for prefix in EXAMPLE_ICE_PREFIXES:
            col = prefix + sp
            if col in chem_df.columns:
                ice = chem_df[col].values[mask] if ice is None else ice + chem_df[col].values[mask]
        if ice is not None:
            ax.plot(t, ice, color=color, linestyle="dashed")

    example_labels = {sp: (r"\ch{" + sp + r"}" if USE_TEX else sp) for sp in EXAMPLE_SPECIES}
    handles_sp = [
        mpl.lines.Line2D([0], [0], color=colors[sp], linewidth=1.5, label=example_labels[sp])
        for sp in EXAMPLE_SPECIES
    ]
    handles_ls = [
        mpl.lines.Line2D([0], [0], color="0.3", linewidth=1.5, linestyle="solid",  label="Gas"),
        mpl.lines.Line2D([0], [0], color="0.3", linewidth=1.5, linestyle="dashed", label="Ice"),
    ]
    ax.legend(handles=handles_sp + handles_ls, fontsize=8, framealpha=0.7)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(bottom=1e-14)
    ax.set_xlim(1e0, 5e6)
    ax.set_xlabel("Time (yr)")
    ax.set_ylabel(r"Fractional abundance $x_i\;(-)$")
    ax.grid(True, alpha=0.25, linewidth=0.5)

    out_path = output_dir / "uclchem_example.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.close(fig)


def plot_conservation_multipane(h5_file_umist, h5_file_kida, output_dir):
    """Plot conservation of species abundances across stages (multipane)."""
    fig, axes = plt.subplots(
        1, 3, figsize=(14, 4), sharey=True
    )
    fig.subplots_adjust(hspace=0.3, wspace=0.15, left=0.1, right=0.96, top=0.85, bottom=0.15)

    for stage_idx, (model_name, stage_label) in enumerate(STAGES):
        ax = axes[stage_idx]
        
        # Plot UMIST22
        try:
            model_u = load_model(file=str(h5_file_umist), name=model_name)
            phys_df_u, chem_df_u = model_u.get_dataframes(joined=False)[:2]
            time_u = phys_df_u["Time"].values
            
            for sp in SPECIES:
                total_u = np.zeros_like(time_u)
                if sp in chem_df_u.columns:
                    total_u += chem_df_u[sp].values
                surf_u = chem_df_u.get("#" + sp)
                bulk_u = chem_df_u.get("@" + sp)
                if surf_u is not None:
                    total_u += surf_u.values
                if bulk_u is not None:
                    total_u += bulk_u.values
                
                if np.any(total_u > 0):
                    normalized_u = (total_u / total_u[0] - 1.0) * 100  # percent change
                    ax.plot(time_u, normalized_u, label=sp, color=SPECIES_COLORS[sp],
                           linewidth=1.5, linestyle="solid", alpha=0.8)
        except Exception as e:
            print(f"Error loading UMIST22 {model_name}: {e}")
        
        # Plot KIDA24  
        try:
            model_k = load_model(file=str(h5_file_kida), name=model_name)
            phys_df_k, chem_df_k = model_k.get_dataframes(joined=False)[:2]
            time_k = phys_df_k["Time"].values
            
            for sp in SPECIES:
                total_k = np.zeros_like(time_k)
                if sp in chem_df_k.columns:
                    total_k += chem_df_k[sp].values
                surf_k = chem_df_k.get("#" + sp)
                bulk_k = chem_df_k.get("@" + sp)
                if surf_k is not None:
                    total_k += surf_k.values
                if bulk_k is not None:
                    total_k += bulk_k.values
                
                if np.any(total_k > 0):
                    normalized_k = (total_k / total_k[0] - 1.0) * 100  # percent change
                    ax.plot(time_k, normalized_k, color=SPECIES_COLORS[sp],
                           linewidth=1.5, linestyle="dashed", alpha=0.6, label="_")
        except Exception as e:
            print(f"Error loading KIDA24 {model_name}: {e}")
        
        # Configure axis
        ax.set_xscale("log")
        ax.set_xlabel("Time (yr)", fontsize=10)
        if stage_idx == 0:
            ax.set_ylabel("Relative Change (%)", fontsize=10)
        ax.set_title(stage_label, fontsize=11, weight="bold", loc="left")
        ax.grid(True, alpha=0.25, linewidth=0.5)
        ax.tick_params(labelsize=9)
        ax.axhline(y=0, color="k", linewidth=0.7, alpha=0.4, linestyle="--")
    
    # Single legend at the top
    handles_sp = [
        mpl.lines.Line2D([0], [0], color=SPECIES_COLORS[sp], linewidth=1.5, label=SPECIES_LABELS[sp])
        for sp in SPECIES
    ]
    handles_net = [
        mpl.lines.Line2D([0], [0], color="0.3", linewidth=1.5, linestyle="solid", label="UMIST22"),
        mpl.lines.Line2D([0], [0], color="0.3", linewidth=1.5, linestyle="dashed", label="KIDA24"),
    ]
    fig.legend(handles=handles_sp + handles_net, loc="upper center", ncol=7, 
              bbox_to_anchor=(0.5, 0.98), fontsize=9, framealpha=0.9)
    
    fig.suptitle(
        "Conservation of Species Abundances (Gas + Ice)",
        fontsize=12, weight="bold", y=0.98
    )
    
    out_path = output_dir / "figure_h_conservation.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved {out_path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Build figure: 3 rows × 2 columns
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(
    nrows=3, ncols=2, figsize=(10.0, 8.5), sharex="row", constrained_layout=True
)

col_titles = ["Gas phase", "Total ice (surface + bulk)"]
for col_idx, col_title in enumerate(col_titles):
    axes[0, col_idx].set_title(col_title, fontsize=11, pad=6)

for row_idx, (model_name, stage_label) in enumerate(STAGES):
    ax_gas = axes[row_idx, 0]
    ax_ice = axes[row_idx, 1]

    try:
        time_u, gas_u, ice_u = get_time_gas_ice(UMIST22_H5, model_name, SPECIES)
        time_k, gas_k, ice_k = get_time_gas_ice(KIDA24_H5,  model_name, SPECIES)
    except Exception as exc:
        for ax in (ax_gas, ax_ice):
            ax.text(
                0.5, 0.5, f"Data not found:\n{exc}",
                ha="center", va="center", transform=ax.transAxes, fontsize=8,
            )
        continue

    # Clip times to [1 yr, max]
    mask_u = time_u >= 1.0
    mask_k = time_k >= 1.0
    tu = time_u[mask_u]
    tk = time_k[mask_k]

    for sp in SPECIES:
        color = SPECIES_COLORS[sp]
        if sp in gas_u:
            ax_gas.plot(tu, gas_u[sp][mask_u], color=color, linestyle="solid",  label=sp)
        if sp in gas_k:
            ax_gas.plot(tk, gas_k[sp][mask_k], color=color, linestyle="dashed", label="_")
        if sp in ice_u:
            ax_ice.plot(tu, ice_u[sp][mask_u], color=color, linestyle="solid",  label=sp)
        if sp in ice_k:
            ax_ice.plot(tk, ice_k[sp][mask_k], color=color, linestyle="dashed", label="_")

    for ax in (ax_gas, ax_ice):
        ax.set_yscale("log")
        ax.set_xscale("log")
        ax.set_ylim(bottom=1e-14)
        # Apply custom x-range for this stage
        xlim = XLIM_RANGES.get(model_name, (1.0, None))
        ax.set_xlim(left=xlim[0])
        if xlim[1] is not None:
            ax.set_xlim(right=xlim[1])

    # Add inset zoom for stage1 (phase1) ice plot: final 1e6 years on linear x, log y scale
    if row_idx == 1:  # phase1
        ax_inset = inset_axes(ax_ice, width="45%", height="45%", loc="upper center", borderpad=1.0)
        
        # Get final 1e6 years
        time_max_u = time_u[-1] if len(time_u) > 0 else 0
        time_min_u = max(time_max_u - 1e6, time_u[0]) if len(time_u) > 0 else 0
        mask_inset_u = (time_u >= time_min_u) & (time_u <= time_max_u)
        
        time_max_k = time_k[-1] if len(time_k) > 0 else 0
        time_min_k = max(time_max_k - 1e6, time_k[0]) if len(time_k) > 0 else 0
        mask_inset_k = (time_k >= time_min_k) & (time_k <= time_max_k)
        
        # Plot inset data with linear x-scale, log y-scale
        for sp in SPECIES:
            color = SPECIES_COLORS[sp]
            if sp in ice_u and np.any(mask_inset_u):
                ax_inset.plot(time_u[mask_inset_u], ice_u[sp][mask_inset_u], 
                             color=color, linestyle="solid", linewidth=1.0, alpha=0.9)
            if sp in ice_k and np.any(mask_inset_k):
                ax_inset.plot(time_k[mask_inset_k], ice_k[sp][mask_inset_k], 
                             color=color, linestyle="dashed", linewidth=1.0, alpha=0.7)
        
        # Configure inset: linear x-scale, log y-scale, same bottom limit as parent
        ax_inset.set_xscale("linear")
        ax_inset.set_yscale("log")
        ax_inset.set_ylim(bottom=1e-14)
        ax_inset.tick_params(labelsize=7)
        ax_inset.grid(True, alpha=0.2, linewidth=0.5)
        
        # Use scientific notation for x-axis
        ax_inset.xaxis.set_major_formatter(ScalarFormatter(useMathText=True))
        ax_inset.ticklabel_format(style='sci', axis='x', scilimits=(6, 6))
        
        # Add zoom indicator
        ax_ice.indicate_inset_zoom(ax_inset, edgecolor="black")
    
    # Stage label on the right side of each row
    ax_ice.annotate(
        stage_label,
        xy=(1.02, 0.5), xycoords="axes fraction",
        va="center", ha="left", fontsize=9, rotation=270,
    )

# x-axis labels only on bottom row
for col in range(2):
    axes[-1, col].set_xlabel("")

# Add super labels
fig.supxlabel("Time (yr)", fontsize=11)
fig.supylabel(r"Fractional abundance $x_i\;(-)$", fontsize=11)

# ---------------------------------------------------------------------------
# Legends
# ---------------------------------------------------------------------------
handles_sp = [
    mpl.lines.Line2D([0], [0], color=SPECIES_COLORS[sp], linewidth=1.5, label=SPECIES_LABELS[sp])
    for sp in SPECIES
]
axes[0, 0].legend(handles=handles_sp, loc="lower right", title="Species", framealpha=0.7)

handles_net = [
    mpl.lines.Line2D([0], [0], color="0.3", linewidth=1.5, linestyle="solid",  label="UMIST22"),
    mpl.lines.Line2D([0], [0], color="0.3", linewidth=1.5, linestyle="dashed", label="KIDA24"),
]
axes[-1, 0].legend(handles=handles_net, loc="lower right", title="Network", framealpha=0.7)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
for suffix in ("pdf", "png"):
    out_path = OUT_DIR / f"figure_h.{suffix}"
    fig.savefig(out_path)
    print(f"Saved {out_path}")

plt.close(fig)

# ---------------------------------------------------------------------------
# Conservation plots for each model and stage (single multipane plot)
# ---------------------------------------------------------------------------
plot_conservation_multipane(UMIST22_H5, KIDA24_H5, OUT_DIR)
uclchem_example(UMIST22_H5, OUT_DIR)
