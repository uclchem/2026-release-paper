import glob
import logging
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np

try:
    import scienceplots  # noqa: F401
    _HAS_SCIENCEPLOTS = True
except ImportError:
    _HAS_SCIENCEPLOTS = False

from cmcrameri import cm as cmc

import uclchem

logging.getLogger().addFilter(
    lambda r: "is missing physical parameters" not in r.getMessage()
)

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "figures"
OUTPUT_DIR.mkdir(exist_ok=True)

USE_TEX = os.environ.get("UCLCHEM_USE_TEX", "1") == "1"

if _HAS_SCIENCEPLOTS:
    plt.style.use(["science"] if USE_TEX else ["science", "no-latex"])
mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        **({"text.latex.preamble": r"\usepackage{chemformula}"} if USE_TEX else {}),
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "lines.linewidth": 1.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)

# Map column/species names to formatted labels
CE_LABELS = {
    "H": r"\ch{H}" if USE_TEX else "H",
    "H+": r"\ch{H^+}" if USE_TEX else "H+",
    "H2": r"\ch{H2}" if USE_TEX else "H2",
    "CO": r"\ch{CO}" if USE_TEX else "CO",
    "HCO+": r"\ch{HCO^+}" if USE_TEX else "HCO+",
    "CH3OH": r"\ch{CH3OH}" if USE_TEX else "CH3OH",
}

LABEL_POSITIONS = {
    "a": (0.05, 0.95),
    "b": (0.05, 0.90),
    "c": (0.05, 0.95),
    "d": (0.05, 0.95),
    "e": (0.15, 0.95),
    "f": (0.15, 0.95),
}

SINGLE_COLUMN_WIDTH = 3.5  # inches
FIG_SIZE = (SINGLE_COLUMN_WIDTH * 1.5, 4.5)


def _plot_species_in_axis(
    ax, chemistry_df, time_myr, species_list, subplot_label,
    show_xlabel=True, ylabel_species=None,
):
    """Plot species phases in a given axis using cmcrameri colors.

    ylabel_species: list of species to show in the y-label. Defaults to
        species_list. Use this to exclude species that are only identified
        via the legend (e.g. HCO+).
    """
    all_colors = cmc.batlow(np.linspace(0.1, 0.9, 6))

    phase_labels = ["Gas", "Surface", "Bulk"]
    phase_prefixes = ["", "#", "@"]
    # Special phase label overrides per species
    PHASE_OVERRIDES = {
        "H+": {"Gas": "Ionized"},
    }
    # Species whose legend labels show only the molecule name (not phase)
    LEGEND_NAME_ONLY = {"HCO+"}

    color_idx = 0
    for species in species_list:
        overrides = PHASE_OVERRIDES.get(species, {})
        for prefix, phase in zip(phase_prefixes, phase_labels):
            species_name = f"{prefix}{species}"
            if species_name in chemistry_df.columns:
                if species in LEGEND_NAME_ONLY:
                    label = CE_LABELS.get(species, species)
                else:
                    label = overrides.get(phase, phase)
                ax.semilogy(
                    time_myr,
                    chemistry_df[species_name].values,
                    color=all_colors[color_idx],
                    linewidth=1.5,
                    label=label,
                )
                color_idx += 1

    if show_xlabel:
        ax.set_xlabel("Time (Myr)")

    # Build y-label with molecule name(s)
    label_species = ylabel_species if ylabel_species is not None else species_list
    ce_names = [CE_LABELS.get(s, s) for s in label_species]
    molecule_str = ", ".join(ce_names)
    ax.set_ylabel(rf"{molecule_str} abundance $x_i\;(-)$")

    label_key = subplot_label.strip("()\n ").rstrip(")")
    x_pos, y_pos = LABEL_POSITIONS[label_key]
    ax.text(
        x_pos, y_pos, subplot_label,
        transform=ax.transAxes, fontsize=12, fontweight="bold", va="top",
    )

    n_cols = min(2, color_idx)
    ax.legend(
        loc="upper center", bbox_to_anchor=(-0.15, 1.0, 1.15, 0.3),
        ncol=n_cols, frameon=True, fontsize=7, mode="expand",
    )


def plot_results(
    physics_df, chemistry_df, output_file=OUTPUT_DIR / "postprocessing_example.png"
):
    """Create a 3x2 plot with all species and physical parameters."""
    fig = plt.figure(figsize=(FIG_SIZE[0], FIG_SIZE[1] * 1.5), layout="compressed")
    gs = fig.add_gridspec(3, 2)

    time_myr = physics_df["Time"] / 1e6

    ax1 = fig.add_subplot(gs[0, 0])
    _plot_species_in_axis(
        ax1, chemistry_df, time_myr,
        species_list=["H", "H+"], subplot_label="a)", show_xlabel=False,
    )

    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    _plot_species_in_axis(
        ax2, chemistry_df, time_myr,
        species_list=["H2"], subplot_label="b)", show_xlabel=False,
    )

    ax3 = fig.add_subplot(gs[1, 0], sharex=ax1, sharey=ax1)
    _plot_species_in_axis(
        ax3, chemistry_df, time_myr,
        species_list=["CO", "HCO+"], subplot_label="c)", show_xlabel=False,
        ylabel_species=["CO"],
    )

    ax4 = fig.add_subplot(gs[1, 1], sharex=ax2, sharey=ax1)
    _plot_species_in_axis(
        ax4, chemistry_df, time_myr,
        species_list=["CH3OH"], subplot_label="d)", show_xlabel=False,
    )

    # Row 3, Col 1: Density & Radiation Field
    ax5 = fig.add_subplot(gs[2, 0], sharex=ax1)
    color_density = cmc.batlow(0.3)
    color_rad = cmc.batlow(0.7)

    ax5.set_xlabel("Time (Myr)")
    ax5.set_ylabel(r"Number density (cm$^{-3}$)", color=color_density)
    ax5.semilogy(
        time_myr, physics_df["Density"],
        color=color_density, linewidth=1.5,
    )
    ax5.tick_params(axis="y", labelcolor=color_density)

    radfield = physics_df["radfield"]
    if radfield.nunique() == 1:
        print(f"  F_UV = {radfield.iloc[0]:.4g} Habing (constant)")
    else:
        ax5_rad = ax5.twinx()
        ax5_rad.plot(time_myr, radfield, color=color_rad, linewidth=1.5)
        ax5_rad.set_ylabel("")
        ax5_rad.tick_params(axis="y", labelcolor=color_rad)
        ax5_rad.text(
            0.95, 0.05, r"$F_{\mathrm{UV}}$",
            transform=ax5_rad.transAxes, fontsize=7, color=color_rad,
            va="bottom", ha="right",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1),
        )

    x_pos, y_pos = LABEL_POSITIONS["e"]
    ax5.text(
        x_pos, y_pos, "e)",
        transform=ax5.transAxes, fontsize=12, fontweight="bold", va="top",
    )

    # Row 3, Col 2: Temperatures & CRIR
    ax6 = fig.add_subplot(gs[2, 1], sharex=ax2)
    color_gas = cmc.vik(0.1)
    color_dust = cmc.vik(0.3)
    color_crir = cmc.batlow(0.7)

    ax6.set_xlabel("Time (Myr)")
    ax6.set_ylabel("Temperature (K)", color="black")
    ax6.plot(
        time_myr, physics_df["gasTemp"],
        color=color_gas, label="Gas", linewidth=1.5,
    )
    ax6.plot(
        time_myr, physics_df["dustTemp"],
        color=color_dust, label="Dust", linewidth=1.5,
    )
    ax6.tick_params(axis="y", labelcolor="black")

    zeta = physics_df["zeta"]
    if zeta.nunique() == 1:
        print(f"  zeta = {zeta.iloc[0]:.4g} s^-1 (constant)")
    else:
        ax6_twin = ax6.twinx()
        ax6_twin.semilogy(time_myr, zeta, color=color_crir, linewidth=1.5)
        ax6_twin.set_ylabel("")
        ax6_twin.tick_params(axis="y", labelcolor=color_crir)
        ax6_twin.text(
            0.90, 0.05, r"$\zeta$",
            transform=ax6_twin.transAxes, fontsize=7, color=color_crir,
            va="bottom", ha="right",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1),
        )

    x_pos, y_pos = LABEL_POSITIONS["f"]
    ax6.text(
        x_pos, y_pos, "f)",
        transform=ax6.transAxes, fontsize=12, fontweight="bold", va="top",
    )

    ax6.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, frameon=True, fontsize=7,
    )
    output_file = Path(output_file)
    plt.savefig(
        output_file.with_suffix(".pdf"), dpi=300, bbox_inches="tight",
    )
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"Saved {output_file}")
    plt.close()


def _load_neath_particles():
    """Load all NEATH particle models, returning lists of (physics_df, chemistry_df)."""
    h5_files = sorted(glob.glob(str(DATA_DIR / "postprocess_neath_p*.h5")))
    print(f"  Loading {len(h5_files)} NEATH particle models...")
    physics_list, chemistry_list = [], []
    for f in h5_files:
        model = uclchem.model.load_model(file=f)
        phys, chem = model.get_dataframes(joined=False)
        physics_list.append(phys)
        chemistry_list.append(chem)
    return physics_list, chemistry_list


def plot_neath_profiles(physics_list, output_file=OUTPUT_DIR / "neath_profiles.png"):
    """Plot density, gas temperature and dust temperature for all NEATH particles."""
    fig, axes = plt.subplots(1, 3, figsize=FIG_SIZE)

    configs = [
        ("Density", r"Number density (cm$^{-3}$)", True),
        ("gasTemp", "Gas temperature (K)", False),
        ("dustTemp", "Dust temperature (K)", False),
    ]

    for ax, (col, ylabel, use_log) in zip(axes, configs):
        for physics_df in physics_list:
            time_myr = physics_df["Time"] / 1e6
            if use_log:
                ax.semilogy(time_myr, physics_df[col], linewidth=0.3, alpha=0.3,
                            color=cmc.batlow(0.3))
            else:
                ax.plot(time_myr, physics_df[col], linewidth=0.3, alpha=0.3,
                        color=cmc.batlow(0.3))
        ax.set_xlabel("Time (Myr)")
        ax.set_ylabel(ylabel)

    plt.tight_layout()
    output_file = Path(output_file)
    plt.savefig(
        output_file.with_suffix(".pdf"), dpi=300, bbox_inches="tight",
    )
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"Saved {output_file}")
    plt.close()


def plot_methanol_comparison(
    physics_list, chemistry_list,
    freefall_physics=None, freefall_chemistry=None,
    output_file=OUTPUT_DIR / "methanol_comparison.png",
):
    """Compare methanol phases against physical parameter distributions."""
    # NEATH: darker shades — the primary data
    C_DENS = cmc.batlow(0.18)
    C_GAS  = cmc.vik(0.05)
    C_DUST = cmc.vik(0.93)
    C_GASM = cmc.batlow(0.15)
    C_ICEM = cmc.batlow(0.72)

    # Freefall: lighter shades of the same families — accent / reference
    C_DENS_FF = cmc.batlow(0.42)
    C_GAS_FF  = cmc.vik(0.27)
    C_DUST_FF = cmc.vik(0.73)
    C_GASM_FF = cmc.batlow(0.37)
    C_ICEM_FF = cmc.batlow(0.57)

    # linestyle encodes dataset: solid = NEATH, dashed = freefall
    neath_kw = dict(linewidth=0.3, alpha=0.3, linestyle="-")
    ff_kw    = dict(linewidth=1.5, linestyle="--", zorder=5)

    METHANOL_YLIM = (1e-20, 1e-1)
    N_HIST_BINS = 25

    def _total_ice(chem):
        return chem.get("#CH3OH", 0.0) + chem.get("@CH3OH", 0.0)

    def _get_final_ice(chem):
        total = _total_ice(chem)
        return total.iloc[-1] if hasattr(total, "iloc") else float(total)

    def _add_hist(ax_h, neath_vals, color, ff_val=None, ff_color=None,
                  ylim=None, n_bins=N_HIST_BINS):
        """Horizontal histogram of NEATH final values with optional freefall line."""
        arr = np.array(neath_vals, dtype=float)
        arr = arr[np.isfinite(arr) & (arr > 0)]
        if len(arr) == 0:
            return
        y_lo, y_hi = ax_h.get_ylim() if ylim is None else ylim
        if y_lo <= 0 or y_lo >= y_hi:
            return
        arr = np.clip(arr, y_lo, y_hi)
        bins = np.logspace(np.log10(y_lo), np.log10(y_hi), n_bins + 1)
        ax_h.hist(arr, bins=bins, orientation="horizontal",
                  histtype="step", color=color, linewidth=0.8)
        if ff_val is not None and np.isfinite(ff_val) and ff_val > 0:
            ax_h.axhline(ff_val, color=ff_color, linewidth=1.5,
                         linestyle="--", zorder=5)

    # Flat 2×5 gridspec: [main | hist | spacer | main | hist] per row.
    # A single flat grid lets constrained_layout align columns 0/2 (left mains)
    # and columns 3/4 (right mains) across rows without interference from
    # nested subgridspecs.
    fig = plt.figure(figsize=(8.2, 4.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 5, width_ratios=[5, 1, 0.7, 5, 1], wspace=0.05)

    def _make_pair(row, main_col, hist_col):
        ax_m = fig.add_subplot(gs[row, main_col])
        ax_h = fig.add_subplot(gs[row, hist_col], sharey=ax_m)
        ax_h.tick_params(left=False, labelleft=False, bottom=False, labelbottom=False)
        return ax_m, ax_h

    ax_a, ax_a_h = _make_pair(0, 0, 1)
    ax_b, ax_b_h = _make_pair(0, 3, 4)
    ax_c, ax_c_h = _make_pair(1, 0, 1)
    ax_d, ax_d_h = _make_pair(1, 3, 4)

    # Collect final-timestep values across all NEATH particles for histograms
    final_dens   = [p["Density"].iloc[-1]  for p in physics_list]
    final_gas_t  = [p["gasTemp"].iloc[-1]  for p in physics_list]
    final_dust_t = [p["dustTemp"].iloc[-1] for p in physics_list]
    final_gasm   = [c["CH3OH"].iloc[-1] if "CH3OH" in c.columns else np.nan
                    for c in chemistry_list]
    final_icem   = [_get_final_ice(c) for c in chemistry_list]

    ff_dens_f  = freefall_physics["Density"].iloc[-1]  if freefall_physics  is not None else None
    ff_gast_f  = freefall_physics["gasTemp"].iloc[-1]  if freefall_physics  is not None else None
    ff_dust_f  = freefall_physics["dustTemp"].iloc[-1] if freefall_physics  is not None else None
    ff_gasm_f  = (freefall_chemistry["CH3OH"].iloc[-1]
                  if freefall_chemistry is not None and "CH3OH" in freefall_chemistry.columns
                  else None)
    ff_icem_f  = _get_final_ice(freefall_chemistry) if freefall_chemistry is not None else None

    # ── (a) density ──────────────────────────────────────────────────────────
    for phys in physics_list:
        ax_a.semilogy(phys["Time"] / 1e6, phys["Density"],
                      color=C_DENS, **neath_kw)
    if freefall_physics is not None:
        ax_a.semilogy(freefall_physics["Time"] / 1e6,
                      freefall_physics["Density"], color=C_DENS_FF, **ff_kw)
    ax_a.set_ylabel(r"$n_\mathrm{H}$ (cm$^{-3}$)")
    ax_a.text(0.03, 0.97, "(a)", transform=ax_a.transAxes,
              fontsize=9, fontweight="bold", va="top", ha="left")
    ax_a.legend(
        handles=[
            mlines.Line2D([], [], color=C_DENS,    linewidth=1.2,
                          linestyle="-",  label="NEATH"),
            mlines.Line2D([], [], color=C_DENS_FF, linewidth=1.2,
                          linestyle="--", label="Free-fall"),
        ],
        loc="upper left", frameon=True, handlelength=1.8,
    )
    _add_hist(ax_a_h, final_dens, C_DENS, ff_dens_f, C_DENS_FF)

    # ── (b) gas + dust temperature ───────────────────────────────────────────
    for phys in physics_list:
        t = phys["Time"] / 1e6
        ax_b.semilogy(t, phys["gasTemp"],  color=C_GAS,  **neath_kw)
        ax_b.semilogy(t, phys["dustTemp"], color=C_DUST, **neath_kw)
    if freefall_physics is not None:
        t = freefall_physics["Time"] / 1e6
        ax_b.semilogy(t, freefall_physics["gasTemp"],  color=C_GAS_FF,  **ff_kw)
        ax_b.semilogy(t, freefall_physics["dustTemp"], color=C_DUST_FF, **ff_kw)
    ax_b.set_ylabel(r"Temperature $T$ (K)")
    ax_b.text(0.03, 0.97, "(b)", transform=ax_b.transAxes,
              fontsize=9, fontweight="bold", va="top", ha="left")
    ax_b.legend(
        handles=[
            mlines.Line2D([], [], color=C_GAS,  linewidth=1.5, label="Gas"),
            mlines.Line2D([], [], color=C_DUST, linewidth=1.5, label="Dust"),
        ],
        loc="upper right", frameon=True, handlelength=1.5,
    )
    b_ylim = ax_b_h.get_ylim()
    _add_hist(ax_b_h, final_gas_t,  C_GAS,  ff_gast_f, C_GAS_FF,  ylim=b_ylim)
    _add_hist(ax_b_h, final_dust_t, C_DUST, ff_dust_f, C_DUST_FF, ylim=b_ylim)

    # ── (c) CH3OH gas ────────────────────────────────────────────────────────
    for phys, chem in zip(physics_list, chemistry_list):
        if "CH3OH" in chem.columns:
            ax_c.semilogy(phys["Time"] / 1e6, chem["CH3OH"],
                          color=C_GASM, **neath_kw)
    if freefall_chemistry is not None and "CH3OH" in freefall_chemistry.columns:
        ax_c.semilogy(freefall_physics["Time"] / 1e6,
                      freefall_chemistry["CH3OH"], color=C_GASM_FF, **ff_kw)
    ax_c.set_ylabel(r"CH$_3$OH abundance $x_i\;(-)$")
    ax_c.set_ylim(*METHANOL_YLIM)
    ax_c.text(0.03, 0.97, "(c) gas phase", transform=ax_c.transAxes,
              fontsize=9, fontweight="bold", va="top", ha="left")
    _add_hist(ax_c_h, final_gasm, C_GASM, ff_gasm_f, C_GASM_FF, ylim=METHANOL_YLIM)

    # ── (d) CH3OH total ice (grain + bulk) ───────────────────────────────────
    for phys, chem in zip(physics_list, chemistry_list):
        ax_d.semilogy(phys["Time"] / 1e6, _total_ice(chem),
                      color=C_ICEM, **neath_kw)
    if freefall_chemistry is not None:
        ax_d.semilogy(freefall_physics["Time"] / 1e6,
                      _total_ice(freefall_chemistry), color=C_ICEM_FF, **ff_kw)
    ax_d.set_ylim(*METHANOL_YLIM)
    ax_d.set_ylabel(r"CH$_3$OH abundance $x_i\;(-)$")
    ax_d.text(0.03, 0.97, "(d) ice phase", transform=ax_d.transAxes,
              fontsize=9, fontweight="bold", va="top", ha="left")
    _add_hist(ax_d_h, final_icem, C_ICEM, ff_icem_f, C_ICEM_FF, ylim=METHANOL_YLIM)

    # ── shared axes decoration ───────────────────────────────────────────────
    for ax in [ax_a, ax_b]:
        ax.tick_params(labelbottom=False)
    for ax in [ax_c, ax_d]:
        ax.set_xlabel("Time (Myr)")
    for ax_h in [ax_c_h, ax_d_h]:
        ax_h.set_xlabel("Final\ndistribution", fontsize=10)

    output_file = Path(output_file)
    fig.savefig(
        output_file.with_suffix(".pdf"), dpi=300, bbox_inches="tight",
    )
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    print(f"Saved {output_file}")
    plt.close(fig)


if __name__ == "__main__":
    print("Plotting synthetic model results...")
    model = uclchem.model.load_model(file=DATA_DIR / "postprocess_model.h5")
    physics_df, chemistry_df = model.get_dataframes(joined=False)
    plot_results(physics_df, chemistry_df)

    # Plot NEATH model results for selected particles
    for pid in [1, 371]:
        print(f"\nPlotting NEATH particle {pid} results...")
        model = uclchem.model.load_model(file=DATA_DIR / f"postprocess_neath_p{pid}.h5")
        physics_df, chemistry_df = model.get_dataframes(joined=False)
        plot_results(
            physics_df, chemistry_df,
            output_file=OUTPUT_DIR / f"postprocessing_neath_p{pid}.png",
        )

    # Load all NEATH particles once for the overview plots
    print("\nLoading all NEATH particles...")
    physics_list, chemistry_list = _load_neath_particles()

    print("\nPlotting all NEATH particle profiles...")
    plot_neath_profiles(physics_list)

    print("\nPlotting methanol comparison...")
    ff_model = uclchem.model.load_model(file=DATA_DIR / "freefall_collapse.h5")
    ff_physics, ff_chemistry = ff_model.get_dataframes(joined=False)
    plot_methanol_comparison(
        physics_list, chemistry_list,
        freefall_physics=ff_physics, freefall_chemistry=ff_chemistry,
    )

    print("\nAll plots done!")
