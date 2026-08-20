"""Shared style for the reconstructed model-output t-stat plots (dual-axis /
single-axis percentage histograms, no KDE) -- one definition so all of them stay
visually consistent. Reference: figures_new_palette/deepseek_v4_pro_tstat_distribution_dualaxis_reconstruction.png
"""
BLUE = "#005493"     # matches MS_submission/slides.tex sciblue
ORANGE = "#d9730d"   # separated from BLUE by lightness, not just hue -- grayscale/colorblind safe
GRIDLINE = "#e1e0d9"
TEXT_MUTED = "#898781"
TEXT_PRIMARY = "#0b0b0b"
SURFACE = "#fcfcfb"
SIGNIFICANCE_LEVEL = 0.10
FONT_SCALE = 1.3
CRIT_LINEWIDTH = 1.6


def apply_font_scale(plt):
    plt.rcParams["font.size"] = plt.rcParams["font.size"] * FONT_SCALE


def style_axis(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRIDLINE, linewidth=1)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)


def pct_ticks(ax, ticks, axis="y"):
    setter = ax.set_yticks if axis == "y" else ax.set_xticks
    label_setter = ax.set_yticklabels if axis == "y" else ax.set_xticklabels
    setter(ticks)
    label_setter([f"{int(v)}%" for v in ticks])
