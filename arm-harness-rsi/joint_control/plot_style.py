"""Shared print dimensions and Chinese font settings for the figures."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt

CM = 1 / 2.54
WIDTH = 15.0  # Printed figure width in centimetres.
BLUE = "#326797"
GREEN = "#08776D"
ORANGE = "#C16033"
SLATE = "#718091"


def use_chinese_font(custom: Path | None) -> None:
    if custom:
        font_manager.fontManager.addfont(custom)
        name = font_manager.FontProperties(fname=custom).get_name()
    else:
        available = {font.name for font in font_manager.fontManager.ttflist}
        families = [
            "Microsoft YaHei",
            "Noto Sans CJK SC",
            "Noto Sans SC",
            "PingFang SC",
            "SimHei",
        ]
        name = next((family for family in families if family in available), None)
        if not name:
            raise SystemExit("Specify a Simplified Chinese font file with --font.")
    plt.rcParams.update(
        {
            "font.family": name,
            "font.size": 8.5,
            "axes.unicode_minus": False,
            "text.color": "black",
            "axes.labelcolor": "black",
            "xtick.color": "black",
            "ytick.color": "black",
        }
    )


def canvas(height: float):
    return plt.figure(figsize=(WIDTH * CM, height * CM), dpi=360, facecolor="white")
