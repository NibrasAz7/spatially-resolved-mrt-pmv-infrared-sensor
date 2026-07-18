"""Publication-quality matplotlib style for journal figures.

Usage:
    from src.plot_style import apply_journal_style
    apply_journal_style()

Configures:
- 300 DPI output
- IEEE/Elsevier-compatible font sizes
- Color-blind safe palette
- Consistent figure dimensions (single column = 8.5 cm, double = 17.5 cm)
"""

import matplotlib.pyplot as plt
from matplotlib import rcParams

# Color-blind safe palette (ColorBrewer Set1 + Set2 + custom)
JOURNAL_COLORS = [
    "#1B9E77",  # teal
    "#D95F02",  # orange
    "#7570B3",  # purple
    "#E7298A",  # magenta
    "#66A61E",  # green
    "#E6AB02",  # brown
    "#A6761D",  # tan
    "#666666",  # grey
]

# Line/marker styles for up to 8 series
JOURNAL_LINESTYLES = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
JOURNAL_MARKERS = ["o", "s", "^", "D", "v", "p", "*", "h"]


def apply_journal_style():
    """Apply publication-quality matplotlib defaults."""
    rcParams.update({
        # Font
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        # Lines
        "lines.linewidth": 1.2,
        "lines.markersize": 4,
        "axes.linewidth": 0.8,
        # Tick marks
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.minor.width": 0.5,
        "ytick.minor.width": 0.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        # Layout
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        # Color cycle
        "axes.prop_cycle": plt.cycler(color=JOURNAL_COLORS),
    })


def single_column_fig(aspect: float = 1.0) -> tuple:
    """Create a single-column figure (8.5 cm wide).

    Args:
        aspect: Height/width ratio (default 1.0).

    Returns:
        (fig, ax) tuple.
    """
    width_cm = 8.5
    height_cm = width_cm * aspect
    fig, ax = plt.subplots(figsize=(width_cm / 2.54, height_cm / 2.54))
    return fig, ax


def double_column_fig(aspect: float = 0.5) -> tuple:
    """Create a double-column figure (17.5 cm wide).

    Args:
        aspect: Height/width ratio (default 0.5).

    Returns:
        (fig, ax) tuple.
    """
    width_cm = 17.5
    height_cm = width_cm * aspect
    fig, ax = plt.subplots(figsize=(width_cm / 2.54, height_cm / 2.54))
    return fig, ax
