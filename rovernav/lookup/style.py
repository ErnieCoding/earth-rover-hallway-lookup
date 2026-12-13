"""Shared figure style: Arial-metric font, recessive axes, one fixed colour per method."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Validated categorical set (light surface); aqua is below 3:1 contrast, so always direct-label it
METHOD_COLORS = {"megaloc_lightglue": "#7b3fc4", "orb": "#eb6834", "sift": "#1baf7a"}
METHOD_LABELS = {"megaloc_lightglue": "MegaLoc + LightGlue", "orb": "ORB", "sift": "SIFT"}
SERIES = ["#2a78d6", "#eb6834"]  # generic two-series charts (telemetry)
INK, INK_2, INK_3 = "#0b0b0b", "#52514e", "#8a8984"
GRID = "#e6e5e1"
ACCENT = "#57068c"
SHADE = "#ecebe7"

plt.rcParams.update(
    {
        "font.family": "Liberation Sans",
        "font.size": 10,
        "axes.edgecolor": INK_3,
        "axes.labelcolor": INK_2,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)
