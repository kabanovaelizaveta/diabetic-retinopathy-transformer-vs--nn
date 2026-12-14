"""Figure style of the original manuscript (seaborn darkgrid, bold titles,
green = correct / red = wrong, 'Number of samples', Blues heatmaps)."""
import matplotlib.pyplot as plt

CORRECT = "#2ca02c"
WRONG = "#ff3b3b"
MODEL_COLORS = {"densenet121": "#4c72b0", "densenet121_acbam": "#dd8452", "swin_tiny": "#55a868"}


def apply() -> None:
    try:
        import seaborn as sns
        sns.set_theme(style="darkgrid")
    except ImportError:  # pragma: no cover
        plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams.update({"axes.titleweight": "bold", "axes.titlesize": 12,
                         "savefig.bbox": "tight", "savefig.dpi": 200})


def panel_labels(fig, axes, y: float = -0.22) -> None:
    """(a), (b), (c) under each panel, as in Fig. 6."""
    for i, ax in enumerate(axes):
        ax.text(0.5, y, f"({chr(97 + i)})", transform=ax.transAxes, ha="center", va="top",
                fontsize=12)
