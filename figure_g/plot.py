from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

import uclchem

DATA_DIR = Path("data")
OUT_DIR = Path(__file__).parent / "figures"
OUT_DIR.mkdir(exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "text.usetex": True,
    }
)

CONFIGS = [
    (1e1, 0.015, 0.005, 1e8, 1e6),
    (1e2, 0.03, 0.005, 1e8, 1e6),
    (1e3, 0.06, 0.03, 1e7, 1e6),
    (1e4, 0.1, 0.05, 1e7, 1e6),
    (1e5, 0.2, 0.05, 1e7, 1e6),
    (1e6, 0.5, 0.05, 1e7, 1e6),
]

N_MODELS = 5


def sci_notation(number, sig_fig=2):
    ret_string = "{0:.{1:d}e}".format(number, sig_fig)
    a, b = ret_string.split("e")
    b = int(b)
    if float(a) == 1.0:
        return "10^" + str(b)
    else:
        return a + "\\times 10^" + str(b)


def model_name(stage, Lstar):
    return f"{stage}_L{Lstar:.0e}"


def load_model_dfs(name):
    lstar_tag = name.split("_L", 1)[1]
    save_file = DATA_DIR / f"figure_g_L{lstar_tag}.h5"
    model = uclchem.model.load_model(file=str(save_file), name=name)
    phys_df, chem_df = model.get_dataframes(joined=False)[:2]
    return phys_df, chem_df


def get_point_series(df, point, column):
    mask = df["Point"] == point
    return df.loc[mask, column].values


def plot_physical_evolution(
    Lstar=1e3,
    rout=None,
    rflat=None,
    n0=None,
    tstop=None,
    savefile=None,
    show=False,
    save_png=True,
):
    mpl.rcParams.update({"text.usetex": True})

    label = f"L{Lstar:.0e}"
    if savefile is None:
        savefile = OUT_DIR / f"figure_g_physical_{label}.pdf"

    start_name = model_name("start", Lstar)
    hotcore_name = model_name("hotcore", Lstar)
    try:
        phys_s, chem_s = load_model_dfs(start_name)
        has_start = True
    except Exception as e:
        print(f"Stage 1 (start) not available for Lstar={Lstar:.0e}: {e}")
        phys_s = chem_s = None
        has_start = False
    try:
        phys_hc, chem_hc = load_model_dfs(hotcore_name)
        has_hotcore = True
    except Exception as e:
        print(f"Stage 2 (hotcore) not available for Lstar={Lstar:.0e}: {e}")
        phys_hc = chem_hc = None
        has_hotcore = False
    if not has_start and not has_hotcore:
        print(f"Skipping physical evolution plot for Lstar={Lstar:.0e}: no data")
        return

    if rout is None or rflat is None or n0 is None or tstop is None:
        for cfg in CONFIGS:
            if cfg[0] == Lstar:
                rout = rout or cfg[1]
                rflat = rflat or cfg[2]
                n0 = n0 or cfg[3]
                tstop = tstop or cfg[4]
                break
    if rout is None:
        raise ValueError(f"No config found for Lstar={Lstar}")

    print(
        "$L_{\\ast}=%s\\,L_{\\odot}$, "
        "$r_{\\rm out}=%s\\,\\rm pc$, "
        "$r_{\\rm flat}=%s\\,\\rm pc$, "
        "$n_0=%s\\,\\rm cm^{-3}$"
        % (sci_notation(Lstar, 1), sci_notation(rout, 1),
           sci_notation(rflat, 1), sci_notation(n0, 1))
    )

    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.gridspec import GridSpec
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    ref_df = phys_s if has_start else phys_hc
    n_points = int(ref_df["Point"].max())

    _gas_cmap = LinearSegmentedColormap.from_list("gas", ["darkred", "orange"])
    _ice_cmap = LinearSegmentedColormap.from_list("ice", ["navy",    "lightskyblue"])
    gas_colors = _gas_cmap(np.linspace(0, 1, n_points))
    ice_colors = _ice_cmap(np.linspace(0, 1, n_points))

    r_values = np.linspace(rout / 100, rout, n_points)

    fig = plt.figure(figsize=(8.27, 8.27))

    gs = GridSpec(2, 2, figure=fig, width_ratios=(3, 2), wspace=0, hspace=0.12)

    def style_split_axes(ax_c, ax_h):
        ax_h.set_xscale("log")
        ax_c.spines["right"].set_visible(False)
        ax_h.spines["left"].set_visible(False)
        ax_c.tick_params(axis="y", which="both", right=False, labelright=False)
        ax_h.tick_params(
            axis="y", which="both",
            left=False, right=False, labelleft=False, labelright=False,
        )

    ax_dens_c = fig.add_subplot(gs[0, 0])
    ax_dens_h = fig.add_subplot(gs[0, 1], sharey=ax_dens_c)
    style_split_axes(ax_dens_c, ax_dens_h)

    ax_temp_c = ax_dens_c.twinx()
    ax_temp_h = ax_dens_h.twinx()
    ax_temp_h.sharey(ax_temp_c)
    ax_temp_c.spines["right"].set_visible(False)
    ax_temp_h.spines["left"].set_visible(False)
    ax_temp_c.tick_params(
        axis="y", which="both",
        left=False, right=False, labelleft=False, labelright=False,
    )
    ax_temp_h.tick_params(axis="y", which="both", left=False, labelleft=False)
    # twinx() re-enables left ticks suppressed above — re-suppress
    ax_dens_h.tick_params(
        axis="y", which="both",
        left=False, right=False, labelleft=False, labelright=False,
    )

    ax_abund_c = fig.add_subplot(gs[1, 0])
    ax_abund_h = fig.add_subplot(gs[1, 1], sharey=ax_abund_c)
    style_split_axes(ax_abund_c, ax_abund_h)
    ax_abund_c.sharex(ax_dens_c)
    ax_abund_h.sharex(ax_dens_h)

    for i in range(n_points):
        pt = i + 1
        gc = gas_colors[i]
        ic = ice_colors[i]

        if has_start:
            t1 = get_point_series(phys_s, pt, "Time")
            t1_shifted = t1 / 1e6 - t1.max() / 1e6
            ax_dens_c.semilogy(t1_shifted, get_point_series(phys_s, pt, "Density"), color="k",       lw=0.8)
            ax_temp_c.semilogy(t1_shifted, get_point_series(phys_s, pt, "gasTemp"), color="tab:red", lw=0.8)
            ice_s = (get_point_series(chem_s, pt, "#CH3OH")
                     + get_point_series(chem_s, pt, "@CH3OH"))
            ax_abund_c.semilogy(t1_shifted, get_point_series(chem_s, pt, "CH3OH"), color=gc, lw=0.8, zorder=3)
            ax_abund_c.semilogy(t1_shifted, ice_s,                                 color=ic, lw=0.8, zorder=2)

        if has_hotcore:
            t2 = get_point_series(phys_hc, pt, "Time")
            ax_dens_h.semilogy(t2, get_point_series(phys_hc, pt, "Density"), color="k",       lw=0.8)
            ax_temp_h.semilogy(t2, get_point_series(phys_hc, pt, "gasTemp"), color="tab:red", lw=0.8)
            ice_hc = (get_point_series(chem_hc, pt, "#CH3OH")
                      + get_point_series(chem_hc, pt, "@CH3OH"))
            ax_abund_h.semilogy(t2, get_point_series(chem_hc, pt, "CH3OH"), color=gc, lw=0.8, zorder=3)
            ax_abund_h.semilogy(t2, ice_hc,                                  color=ic, lw=0.8, zorder=2)

    for ax in [ax_dens_c, ax_dens_h, ax_abund_c, ax_abund_h]:
        ax.margins(x=0)

    if not has_start:
        for ax in [ax_dens_c, ax_temp_c, ax_abund_c]:
            ax.set_visible(False)
    if not has_hotcore:
        for ax in [ax_dens_h, ax_temp_h, ax_abund_h]:
            ax.set_visible(False)

    if has_start:
        for ax in [ax_dens_c, ax_abund_c]:
            ax.axvline(x=0, ls="--", color="k", alpha=0.5)

    if has_start:
        collapse_xmin, _ = ax_dens_c.get_xlim()
        ax_dens_c.set_xlim(collapse_xmin, 0.0)
        collapse_ticks = set(ax_abund_c.get_xticks()) | {0.0}
        ax_abund_c.set_xticks(sorted(t for t in collapse_ticks if t >= collapse_xmin))
    if has_hotcore:
        _, hotcore_xmax = ax_dens_h.get_xlim()
        ax_dens_h.set_xlim(1e-6, hotcore_xmax)
        for ax in [ax_dens_h, ax_abund_h]:
            ax.axvline(x=1e-6, ls="--", color="k", alpha=0.5)

    ax_dens_c.set_ylabel(r"$n_{\rm H}\,(\rm cm^{-3})$")
    ax_temp_h.set_ylabel(r"$T_{\rm gas}\,(\rm K)$", color="tab:red")
    ax_temp_h.tick_params(axis="y", colors="tab:red")
    ax_abund_c.set_ylabel(r"CH$_3$OH fractional abundance $x_i$")
    ax_abund_c.set_xlabel(r"Time (Myr)")
    ax_abund_h.set_xlabel(r"Time (yr)")
    for ax in [ax_dens_c, ax_dens_h, ax_temp_c, ax_temp_h]:
        ax.tick_params(labelbottom=False)

    ax_abund_c.set_ylim([1e-18, 1e-1])

    cb_img = np.stack([gas_colors, ice_colors], axis=1)
    dr = r_values[1] - r_values[0]
    y0, y1 = r_values[0] - dr / 2, r_values[-1] + dr / 2

    cax = inset_axes(
        ax_abund_h, width="12%", height="95%",
        loc="lower left",
        bbox_to_anchor=(1.03, 0, 1, 1),
        bbox_transform=ax_abund_h.transAxes,
        borderpad=0,
    )
    cax.imshow(
        cb_img, aspect="auto", origin="lower",
        extent=[-0.5, 1.5, y0, y1],
        interpolation="nearest",
    )
    cax.axvline(0.5, color="white", lw=0.8)
    cax.set_xticks([0, 1])
    cax.set_xticklabels(["gas", "ice"], fontsize=7)
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    cax.yaxis.set_ticks_position("right")
    cax.yaxis.set_label_position("right")
    cax.set_yticks(r_values)
    cax.set_yticklabels([f"{r:.2g}" for r in r_values], fontsize=5.5)
    cax.set_ylabel(r"radius $r\,(\rm pc)$", fontsize=8)

    fig.savefig(savefile, format="pdf", dpi=300, bbox_inches="tight")
    if save_png:
        fig.savefig(
            savefile.with_suffix(".png"), format="png", dpi=150, bbox_inches="tight"
        )
    print(f"Saved composite plot to {savefile}")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    for Lstar, rout, rflat, n0, tstop in sorted(CONFIGS, key=lambda c: (c[3], c[0])):
        plot_physical_evolution(Lstar=Lstar, rout=rout, rflat=rflat, n0=n0, tstop=tstop)
