"""Shared configuration constants, split boundaries, categorical schemas, and plotting helpers."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 42
ZONES = ["DE-LU", "AT", "IT-North", "FR"]
ZONE_LABELS = {
    "DE-LU": "DE-LU (Germany/Lux)",
    "AT": "AT (Austria)",
    "IT-North": "IT-North (Italy North)",
    "FR": "FR (France)",
}
HOURS = np.arange(1, 25)
QUARTERS = np.arange(1, 5)
MARKET_TZ = "Europe/Zurich"

TRAIN_END = pd.Timestamp("2026-07-31")
VERIFY_START = pd.Timestamp("2026-08-01")
VERIFY_END = pd.Timestamp("2026-09-30")
UNSEEN_START = pd.Timestamp("2026-10-01")

CATEGORIES = {
    "market_id": ZONES,
    "hour_index": list(range(1, 25)),
    "quarter_index": list(range(1, 5)),
    "day_of_week": list(range(7)),
    "month": list(range(1, 13)),
}

PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "amber": "#E69F00",
    "sky": "#56B4E9",
    "gray": "#595959",
    "dark": "#1F2937",
}


def configure_plotting() -> None:
    """Apply clean publication-grade vector styling for Matplotlib figures."""
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "pdf.fonttype": 42,
    })


def save_pdf(fig: plt.Figure, filename: str, assets_dir: Path = Path("assets")) -> Path:
    """Export figure as both publication vector PDF and raster PNG (for GitHub README) inside `assets/`."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = assets_dir / f"{filename}.pdf"
    png_path = assets_dir / f"{filename}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=180, bbox_inches="tight")
    return pdf_path
