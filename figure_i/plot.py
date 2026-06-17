from pathlib import Path

import cmcrameri as cmc
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import uclchem

DATA_DIR = Path("data")
OUT_DIR = Path(__file__).parent / "figures"
OUT_DIR.mkdir(exist_ok=True)
SAVE_FILE = DATA_DIR / "figure_i_models.h5"

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "lines.linewidth": 1.5,
    }
)

# Model definitions — (temp_indx, save_name, display_label)
MASS_MODELS = [
    (1, "1msun",  r"1 M$_\odot$"),
    (2, "5msun",  r"5 M$_\odot$"),
    (3, "10msun", r"10 M$_\odot$"),
    (4, "15msun", r"15 M$_\odot$"),
    (5, "25msun", r"25 M$_\odot$"),
    (6, "60msun", r"60 M$_\odot$"),
]

# Temperature profile parameters from hotcore.f90 (Viti et al. 2004)
TEMPA = [1.927e-1, 4.856e-2, 7.847e-3, 9.6966e-4, 1.706e-4, 4.74e-7]
TEMPB = [0.5339,   0.6255,   0.8395,   1.085,     1.289,    1.98]

MAX_TEMPERATURE = 300.0

# Colors: batlow colormap, 6 evenly-spaced values
cmap = cmc.cm.batlow
_vals = np.linspace(0.05, 0.90, len(MASS_MODELS))
COLORS = [mpl.colors.to_hex(cmap(v)) for v in _vals]

LINEWIDTH_GAS  = 1.5
LINEWIDTH_ICE  = 1.0
ANNOTATION_FS  = 7


def load_model_dfs(name):
    """Return (phys_df, chem_df) with Time attached to chem_df, or (None, None)."""
    if not SAVE_FILE.exists():
        return None, None
    try:
        m = uclchem.model.load_model(file=str(SAVE_FILE), name=name)
        phys, chem = m.get_dataframes(joined=False)
        chem = chem.copy()
        chem["Time"] = phys["Time"].values
        return phys, chem
    except Exception:
        return None, None


def ice_abundance(chem_df, species):
    """Return total ice (surface + bulk) for species, or None."""
    surf = f"#{species}"
    bulk = f"@{species}"
    ice = None
    if surf in chem_df.columns:
        ice = chem_df[surf].fillna(0).copy()
    if bulk in chem_df.columns:
        add = chem_df[bulk].fillna(0)
        ice = add if ice is None else ice + add
    return ice


def plot_figure(savefile=None, show=False, save_png=True):
    if savefile is None:
        savefile = OUT_DIR / "figure_i.pdf"

    fig, axes = plt.subplots(
        2, 1,
        figsize=(3.5, 5.5),
        gridspec_kw={"left": 0.15, "right": 0.95, "top": 0.93, "bottom": 0.10, "hspace": 0.05},
    )
    ax_temp, ax_chem = axes

    any_plotted_temp = False
    any_plotted_chem = False

    for (idx, name, label), color in zip(MASS_MODELS, COLORS):
        phys, chem = load_model_dfs(name)
        if phys is None:
            print(f"  Warning: no data for {name} — skipping")
            continue

        # ---- temperature panel ----
        if "gasTemp" in phys.columns and "Time" in phys.columns:
            mask = np.isfinite(phys["Time"]) & np.isfinite(phys["gasTemp"])
            t = phys["Time"].values[mask]
            T = phys["gasTemp"].values[mask]
            ax_temp.plot(t, T, color=color, linewidth=LINEWIDTH_GAS, label=label)
            any_plotted_temp = True

        # ---- chemistry panel: CH3OH ----
        if chem is None or "Time" not in chem.columns:
            continue
        t_c = chem["Time"].values
        if "CH3OH" in chem.columns:
            gas = chem["CH3OH"].values
            valid = np.isfinite(t_c) & np.isfinite(gas) & (gas > 0)
            if valid.any():
                ax_chem.plot(t_c[valid], gas[valid], color=color,
                             linestyle="-", linewidth=LINEWIDTH_GAS)
        ice = ice_abundance(chem, "CH3OH")
        if ice is not None:
            valid = np.isfinite(t_c) & np.isfinite(ice.values) & (ice.values > 0)
            if valid.any():
                ax_chem.plot(t_c[valid], ice.values[valid], color=color,
                             linestyle="--", linewidth=LINEWIDTH_ICE)
        any_plotted_chem = True



    # ---- axis styling ----
    ax_temp.set_xscale("log")
    ax_temp.set_yscale("log")
    ax_temp.set_xlim(1e2, 1e6)
    ax_temp.set_ylim(8, 600)
    ax_temp.set_ylabel("Temperature (K)")
    ax_temp.set_xlabel("Time (yr)")
    ax_temp.legend(fontsize=8, loc="best")
    ax_temp.text(0.02, 0.97, "a)", transform=ax_temp.transAxes,
                 fontsize=9, va="top", ha="left", weight="bold")

    ax_chem.set_xscale("log")
    ax_chem.set_yscale("log")
    ax_chem.set_xlim(1e2, 1e6)
    ax_chem.set_ylim(1e-12, 1e-4)
    ax_chem.set_ylabel(r"CH$_3$OH Fractional Abundance")
    ax_chem.set_xlabel("Time (yr)")
    ax_chem.text(0.02, 0.97, "b)", transform=ax_chem.transAxes,
                 fontsize=9, va="top", ha="left", weight="bold")

    # ---- legend ----
    proxy = [
        Line2D([0], [0], color="0.3", linestyle="-",  linewidth=LINEWIDTH_GAS, label="gas"),
        Line2D([0], [0], color="0.3", linestyle="--", linewidth=LINEWIDTH_ICE, label="ice"),
    ]
    ax_chem.legend(handles=proxy, fontsize=8, loc="lower right")

    fig.savefig(savefile, format="pdf", dpi=300, bbox_inches="tight")
    print(f"Saved to {savefile}")
    if save_png:
        png = savefile.with_suffix(".png")
        fig.savefig(png, format="png", dpi=150, bbox_inches="tight")
        print(f"Saved PNG to {png}")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    plot_figure()
