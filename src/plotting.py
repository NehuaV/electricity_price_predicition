"""Focused figure builders exporting 6 clean PDF + PNG charts to `assets/`."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PALETTE, ZONES, ZONE_LABELS, save_pdf


def _hour_axis(df: pd.DataFrame) -> np.ndarray:
    """Map (hour_index 1..24, quarter_index 1..4) onto quarter-hour midpoints in [0, 24)."""
    return (df["hour_index"].to_numpy("float64") - 1.0) + (df["quarter_index"].to_numpy("float64") - 0.5) / 4.0


def plot_hourly_problem(df: pd.DataFrame, assets_dir: Path = Path("assets")) -> plt.Figure:
    """Figure 1: Why flat hourly prices miss intra-hour ramps + average deviation by hour."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4))
    seen = df[df["split"] != "unseen"].copy()

    # Pick a representative high-ramp day from the seen period (same day used across clean demos)
    sample_date = pd.Timestamp("2026-06-24")
    if not ((seen["delivery_date"] == sample_date) & (seen["market_id"] == "DE-LU")).any():
        daily_range = seen[seen["market_id"] == "DE-LU"].groupby("delivery_date")["target_spread"].apply(lambda s: s.abs().mean())
        sample_date = daily_range.idxmax()
    day = seen[(seen["delivery_date"] == sample_date) & (seen["market_id"] == "DE-LU")].sort_values(["hour_index", "quarter_index"])
    t = _hour_axis(day)

    ax = axes[0]
    for h_i in range(1, 25):
        h_val = float(day.loc[day["hour_index"] == h_i, "hourly_price_eur_mwh"].iloc[0])
        ax.hlines(h_val, h_i - 1, h_i, color=PALETTE["orange"], lw=2.2, label="Hourly average (flat)" if h_i == 1 else None)
    ax.plot(t, day["price_eur_mwh"], color=PALETTE["blue"], lw=1.7, marker="o", markersize=2.6, label="Actual 15-min price")
    ax.set_title(f"A. Hourly vs. 15-min prices (DE-LU, {sample_date.date()})")
    ax.set_xlabel("Hour of day (CET/CEST)")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlim(0, 24)
    ax.grid(alpha=0.25, ls="--")
    ax.legend(loc="upper left", fontsize=8.8)

    ax = axes[1]
    seen["abs_spread"] = np.abs(seen["target_spread"])
    prof = seen.groupby(["market_id", "hour_index"], observed=True)["abs_spread"].mean().unstack(0)
    colors = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"]]
    ax.axvspan(6, 9, color=PALETTE["amber"], alpha=0.10, label="Morning ramp")
    ax.axvspan(17, 21, color=PALETTE["purple"], alpha=0.10, label="Evening ramp")
    for z, c in zip(ZONES, colors):
        if z in prof.columns:
            ax.plot(prof.index, prof[z], color=c, lw=1.8, marker="o", markersize=3.0, label=ZONE_LABELS[z])
    ax.set_title("B. Average gap between 15-min and hourly prices (Oct 2025 – Sep 2026)")
    ax.set_xlabel("Hour index (1–24)")
    ax.set_ylabel("Mean |15-min − hourly| (EUR/MWh)")
    ax.set_xticks(range(1, 25, 2))
    ax.set_xlim(1, 24)
    ax.grid(alpha=0.25, ls="--")
    ax.legend(loc="upper left", fontsize=8.0, ncol=2)

    fig.tight_layout()
    save_pdf(fig, "01_hourly_problem", assets_dir)
    return fig


def plot_makima_baseline(
    verify_df: pd.DataFrame,
    makima_1_prices: np.ndarray,
    makima_2_prices: np.ndarray,
    amp_df: pd.DataFrame,
    assets_dir: Path = Path("assets"),
) -> plt.Figure:
    """Figure 2: Makima spline baseline vs actual evening ramp + training amplitude check."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.4), gridspec_kw={"width_ratios": [1.45, 1.0]})
    work = verify_df.copy()
    work["mak1"] = makima_1_prices
    work["mak2"] = makima_2_prices

    sample_date = pd.Timestamp("2026-09-14")
    if not ((work["delivery_date"] == sample_date) & (work["market_id"] == "DE-LU")).any():
        sample_date = work["delivery_date"].min()
    sub = work[(work["delivery_date"] == sample_date) & (work["market_id"] == "DE-LU")].sort_values(["hour_index", "quarter_index"])
    sub = sub[sub["hour_index"].between(17, 22)]
    t = _hour_axis(sub)

    ax = axes[0]
    for h_i in range(17, 23):
        h_val = float(sub.loc[sub["hour_index"] == h_i, "hourly_price_eur_mwh"].iloc[0])
        ax.hlines(h_val, h_i - 1, h_i, color=PALETTE["gray"], lw=1.4, ls=":", label="Hourly average" if h_i == 17 else None)
    ax.plot(t, sub["price_eur_mwh"], color=PALETTE["dark"], lw=2.2, marker="o", markersize=3.8, label="Actual 15-min")
    ax.plot(t, sub["mak1"], color=PALETTE["sky"], lw=1.8, ls="-.", marker="^", markersize=3.5, label="Makima (A=1.0)")
    ax.plot(t, sub["mak2"], color=PALETTE["orange"], lw=2.0, ls="--", marker="s", markersize=3.5, label="Makima (A=2.0, tuned)")
    ax.set_title(f"A. Evening ramp zoom (DE-LU, {sample_date.date()})")
    ax.set_xlabel("Hour of day (CET/CEST)")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_xticks(range(16, 23))
    ax.grid(alpha=0.25, ls="--")
    ax.legend(loc="upper left", fontsize=8.6)

    ax = axes[1]
    amps = amp_df["Amplitude_A"].to_numpy()
    maes = amp_df["Train_MAE"].to_numpy()
    bar_colors = [PALETTE["orange"] if np.isclose(a, 2.0) else PALETTE["sky"] for a in amps]
    bars = ax.bar([f"{a:.1f}x" for a in amps], maes, color=bar_colors, edgecolor=PALETTE["dark"], lw=0.7, width=0.58)
    for b, v in zip(bars, maes):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.3f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax.set_ylim(max(0.0, float(maes.min()) - 0.6), float(maes.max()) + 0.45)
    ax.set_title("B. Amplitude scaling on train data (Oct 2025 – Jul 2026)")
    ax.set_xlabel("Makima scaling factor A")
    ax.set_ylabel("Train MAE (EUR/MWh)")
    ax.grid(axis="y", alpha=0.25, ls="--")

    fig.tight_layout()
    save_pdf(fig, "02_makima_baseline", assets_dir)
    return fig


def plot_neighbor_coupling_results(
    lozo_df: pd.DataFrame,
    eu_own_history_mae: float | None = None,
    assets_dir: Path = Path("assets"),
) -> plt.Figure:
    """Figure 3: Leave-one-zone-out Swiss proxy results vs. Makima across all 4 neighbors."""
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6), gridspec_kw={"width_ratios": [1.35, 1.0]})

    zones = lozo_df["Held_Out_Zone"].tolist()
    x = np.arange(len(zones))
    w = 0.155
    series = [
        ("MAKIMA_1_MAE", "Makima (1.0x)", PALETTE["gray"]),
        ("MAKIMA_2_MAE", "Makima (2.0x)", PALETTE["orange"]),
        ("Naive_54f_MAE", "Naive ML (no neighbor hist)", "#94A3B8"),
        ("Coupled_88f_MAE", "Neighbors <D (88f)", PALETTE["blue"]),
        ("SDAC_89f_MAE", "Neighbors + same-day 15m (89f)", PALETTE["green"]),
    ]

    ax = axes[0]
    for i, (col, label, color) in enumerate(series):
        vals = lozo_df[col].to_numpy("float64")
        bars = ax.bar(x + (i - 2) * w, vals, width=w, color=color, edgecolor=PALETTE["dark"], lw=0.45, label=label)
        if col in ("Coupled_88f_MAE", "SDAC_89f_MAE"):
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, color=PALETTE["dark"])
    ax.set_xticks(x)
    ax.set_xticklabels(zones, fontweight="bold")
    ax.set_ylabel("Unseen Test MAE (EUR/MWh)")
    ax.set_ylim(0, float(lozo_df["MAKIMA_1_MAE"].max()) + 1.4)
    ax.set_title("A. Holding out each country to mimic Switzerland")
    ax.grid(axis="y", alpha=0.25, ls="--")
    ax.legend(loc="upper right", fontsize=7.8, ncol=1)

    ax = axes[1]
    means = [float(lozo_df[col].mean()) for col, _, _ in series]
    mak2_mean = float(lozo_df["MAKIMA_2_MAE"].mean())
    labels_short = ["Makima\n(1.0x)", "Naive ML\n(54f)", "Makima\n(2.0x)", "Neighbors\n<D (88f)", "+ Same-day\n15m (89f)"]
    order = [0, 2, 1, 3, 4]
    ordered_vals = [means[k] for k in order]
    ordered_colors = [series[k][2] for k in order]
    bars = ax.bar(labels_short, ordered_vals, color=ordered_colors, edgecolor=PALETTE["dark"], lw=0.65, width=0.62)
    ax.axhline(mak2_mean, color=PALETTE["orange"], ls="--", lw=1.2, alpha=0.8)
    if eu_own_history_mae is not None:
        ax.axhline(eu_own_history_mae, color=PALETTE["purple"], ls=":", lw=1.8, label=f"Own-history ref (101f): {eu_own_history_mae:.2f}")
        ax.legend(loc="upper right", fontsize=8.1)
    for b, v in zip(bars, ordered_vals):
        delta = 100.0 * (mak2_mean - v) / mak2_mean
        note = f"{v:.2f}\n({delta:+.1f}%)" if abs(delta) > 0.05 else f"{v:.2f}\n(baseline)"
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, note, ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.set_ylim(0, max(ordered_vals) + 1.55)
    ax.set_ylabel("4-Country Mean Unseen MAE (EUR/MWh)")
    ax.set_title("B. Average error vs. tuned Makima (48 unseen days)")
    ax.grid(axis="y", alpha=0.25, ls="--")

    fig.tight_layout()
    save_pdf(fig, "03_neighbor_coupling_results", assets_dir)
    return fig


def plot_actual_vs_predictions(
    unseen_df: pd.DataFrame,
    preds_by_model: dict[str, np.ndarray],
    peak_date: str | pd.Timestamp = "2026-11-09",
    typical_date: str | pd.Timestamp | None = None,
    zone: str = "DE-LU",
    assets_dir: Path = Path("assets"),
) -> plt.Figure:
    """Figure 4: Direct curve comparison on a typical day and peak day + error by quarter-hour."""
    work = unseen_df[["delivery_date", "market_id", "hour_index", "quarter_index", "hourly_price_eur_mwh", "price_eur_mwh"]].copy()
    for name, arr in preds_by_model.items():
        work[name] = np.asarray(arr, dtype="float64")

    if typical_date is None:
        z_days = work[work["market_id"] == zone].groupby("delivery_date")["price_eur_mwh"].apply(lambda s: s.max() - s.min())
        med_range = z_days.median()
        typ_d = (z_days - med_range).abs().idxmin()
    else:
        typ_d = pd.Timestamp(typical_date).normalize()
    pk_d = pd.Timestamp(peak_date).normalize()

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.5), gridspec_kw={"width_ratios": [1.15, 1.15, 0.9]})
    style_map = {
        "MAKIMA (A=2.0)": (PALETTE["orange"], "--", 1.7),
        "Neighbors <D (88f)": (PALETTE["blue"], "-", 1.6),
        "Neighbors + same-day 15m (89f)": (PALETTE["green"], "-", 1.9),
    }

    for ax, d_val, tag in [(axes[0], typ_d, "A. Typical day"), (axes[1], pk_d, "B. High-volatility day")]:
        sub = work[(work["delivery_date"] == d_val) & (work["market_id"] == zone)].sort_values(["hour_index", "quarter_index"])
        t = _hour_axis(sub)
        ax.plot(t, sub["price_eur_mwh"], color=PALETTE["dark"], lw=2.2, label="Actual 15-min")
        for name in preds_by_model:
            if name == "Flat Hourly":
                continue
            color, ls, lw = style_map.get(name, (PALETTE["purple"], "-.", 1.5))
            ax.plot(t, sub[name], color=color, ls=ls, lw=lw, alpha=0.92, label=name)
        ax.set_title(f"{tag} ({zone}, {d_val.date()})")
        ax.set_xlabel("Hour of day (CET/CEST)")
        ax.set_ylabel("Price (EUR/MWh)")
        ax.set_xticks(range(0, 25, 4))
        ax.set_xlim(0, 24)
        ax.grid(alpha=0.25, ls="--")
        ax.legend(loc="upper left", fontsize=7.8)

    ax = axes[2]
    q_cols = [k for k in ("Flat Hourly", "MAKIMA (A=2.0)", "Neighbors <D (88f)", "Neighbors + same-day 15m (89f)") if k in work.columns]
    q_colors = {
        "Flat Hourly": PALETTE["gray"],
        "MAKIMA (A=2.0)": PALETTE["orange"],
        "Neighbors <D (88f)": PALETTE["blue"],
        "Neighbors + same-day 15m (89f)": PALETTE["green"],
    }
    x = np.arange(4)
    bw = 0.80 / max(1, len(q_cols))
    for i, col in enumerate(q_cols):
        q_mae = np.abs(work[col] - work["price_eur_mwh"]).groupby(work["quarter_index"]).mean().reindex([1, 2, 3, 4]).to_numpy()
        ax.bar(x + (i - (len(q_cols) - 1) / 2) * bw, q_mae, width=bw, color=q_colors.get(col, PALETTE["purple"]), edgecolor=PALETTE["dark"], lw=0.45, label=col)
    ax.set_xticks(x)
    ax.set_xticklabels([":00\n(Q1)", ":15\n(Q2)", ":30\n(Q3)", ":45\n(Q4)"])
    ax.set_ylabel("Mean |Error| (EUR/MWh)")
    ax.set_title("C. Error by quarter-hour (48 unseen days)")
    ax.grid(axis="y", alpha=0.25, ls="--")
    ax.legend(loc="upper center", fontsize=7.3)

    fig.tight_layout()
    save_pdf(fig, "04_actual_vs_predictions", assets_dir)
    return fig


def plot_error_distribution(
    daily_mae_df: pd.DataFrame,
    baseline_key: str = "MAKIMA (A=2.0)",
    model_key: str = "Neighbors + same-day 15m (89f)",
    alt_model_key: str | None = "Neighbors <D (88f)",
    assets_dir: Path = Path("assets"),
) -> plt.Figure:
    """Figure 5: Day-by-day comparison vs. Makima across all 192 (zone, day) unseen pairs."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5))

    x_vals = daily_mae_df[baseline_key].to_numpy("float64")
    y_vals = daily_mae_df[model_key].to_numpy("float64")
    lim_max = float(max(np.quantile(x_vals, 0.99), np.quantile(y_vals, 0.99))) * 1.10
    win_pct = 100.0 * float(np.mean(y_vals < x_vals))
    win_n = int(np.sum(y_vals < x_vals))
    n_tot = len(x_vals)

    ax = axes[0]
    ax.scatter(x_vals, y_vals, s=22, alpha=0.68, color=PALETTE["green"], edgecolor="white", lw=0.35, label=f"{model_key}")
    ax.plot([0, lim_max], [0, lim_max], color=PALETTE["orange"], ls="--", lw=1.4, label="Tie with Makima (2.0x)")
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.text(
        0.04, 0.92,
        f"Below line (better): {win_n} / {n_tot} ({win_pct:.1f}%)",
        transform=ax.transAxes,
        fontsize=8.8,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": PALETTE["green"], "alpha": 0.92},
    )
    ax.set_title("A. Daily MAE vs. tuned Makima (all 4 zones, 48 days)")
    ax.set_xlabel("Makima (2.0x) daily MAE (EUR/MWh)")
    ax.set_ylabel(f"{model_key} daily MAE (EUR/MWh)")
    ax.grid(alpha=0.25, ls="--")
    ax.legend(loc="lower right", fontsize=8.3)

    ax = axes[1]
    diff_main = x_vals - y_vals
    ax.hist(diff_main, bins=26, color=PALETTE["green"], alpha=0.62, edgecolor=PALETTE["dark"], lw=0.45, label=f"{model_key} (med {np.median(diff_main):+.2f})")
    if alt_model_key and alt_model_key in daily_mae_df.columns:
        diff_alt = x_vals - daily_mae_df[alt_model_key].to_numpy("float64")
        ax.hist(diff_alt, bins=26, color=PALETTE["blue"], alpha=0.38, edgecolor=PALETTE["dark"], lw=0.45, label=f"{alt_model_key} (med {np.median(diff_alt):+.2f})")
    ax.axvline(0.0, color=PALETTE["orange"], ls="--", lw=1.5, label="No improvement (0)")
    ax.set_title("B. Daily MAE saved vs. Makima (2.0x)")
    ax.set_xlabel("Makima MAE − Model MAE (EUR/MWh; > 0 is better)")
    ax.set_ylabel("Number of (zone, day) pairs")
    ax.grid(axis="y", alpha=0.25, ls="--")
    ax.legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    save_pdf(fig, "05_error_distribution", assets_dir)
    return fig


def plot_switzerland_example(
    ch_day_df: pd.DataFrame,
    ch_source: str,
    is_proxy: bool = True,
    assets_dir: Path = Path("assets"),
) -> plt.Figure:
    """Figure 6: Illustrative 96-slot day reconstruction for Switzerland (CH)."""
    sub = ch_day_df.sort_values(["hour_index", "quarter_index"]).copy()
    t = _hour_axis(sub)
    date_str = str(pd.Timestamp(sub["delivery_date"].iloc[0]).date())
    max_err_88 = float(np.max(np.abs(sub.groupby("hour_index")["pred_88f"].mean() - sub.groupby("hour_index")["hourly_price_eur_mwh"].mean())))
    max_err_89 = float(np.max(np.abs(sub.groupby("hour_index")["pred_89f"].mean() - sub.groupby("hour_index")["hourly_price_eur_mwh"].mean())))

    fig, ax = plt.subplots(figsize=(12.2, 4.6))
    for h_i in range(1, 25):
        h_val = float(sub.loc[sub["hour_index"] == h_i, "hourly_price_eur_mwh"].iloc[0])
        ax.hlines(h_val, h_i - 1, h_i, color=PALETTE["gray"], lw=1.6, ls=":", label="CH hourly schedule" if h_i == 1 else None)
    if "makima_2x" in sub.columns:
        ax.plot(t, sub["makima_2x"], color=PALETTE["orange"], lw=1.6, ls="--", alpha=0.85, label="Makima (2.0x)")
    ax.plot(t, sub["pred_88f"], color=PALETTE["blue"], lw=1.8, marker=".", markersize=3.5, label="Neighbors <D (88f)")
    ax.plot(t, sub["pred_89f"], color=PALETTE["green"], lw=2.0, marker="o", markersize=2.6, label="Neighbors + same-day 15m (89f)")

    status_tag = "ILLUSTRATIVE PROXY — no CH 15m ground truth" if is_proxy else "Live CH hourly input — no CH 15m ground truth"
    ax.set_title(f"Example Swiss (CH) 15-min reconstruction on {date_str} ({status_tag})")
    ax.set_xlabel("Hour of day (CET/CEST)")
    ax.set_ylabel("Price (EUR/MWh)")
    ax.set_xticks(range(0, 25, 2))
    ax.set_xlim(0, 24)
    ax.grid(alpha=0.25, ls="--")
    ax.legend(loc="upper left", fontsize=8.8)
    fig.text(
        0.5, -0.02,
        f"Input source: {ch_source} | Max hourly mean error: 88f = {max_err_88:.1e}, 89f = {max_err_89:.1e} EUR/MWh",
        ha="center", fontsize=8.2, color=PALETTE["gray"],
    )

    fig.tight_layout()
    save_pdf(fig, "06_switzerland_example", assets_dir)
    return fig
