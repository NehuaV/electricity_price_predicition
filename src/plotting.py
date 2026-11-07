"""Publication-grade figure builders (exported to both .pdf and .png inside assets/)."""

from __future__ import annotations

from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PALETTE, QUARTERS, ZONE_LABELS, ZONES, save_pdf
from .evaluation import DEFAULT_CV_FOLDS
from .features import PRUNED_EXCLUSIONS


def plot_eda_and_splits(df: pd.DataFrame, assets_dir: Path = Path("assets")) -> tuple[plt.Figure, plt.Figure]:
    """Generate 01_eda_intraday_sawtooth and 02_seen_unseen_split_timeline."""
    eda_df = df.assign(abs_spread=df["target_spread"].abs())
    top_day = eda_df[(eda_df["split"] == "train") & (eda_df["market_id"] == "DE-LU")].groupby("delivery_date")["abs_spread"].mean().idxmax()
    day_sample = eda_df[(eda_df["delivery_date"] == top_day) & (eda_df["market_id"] == "DE-LU")].sort_values(["hour_index", "quarter_index"])
    t_qh = (day_sample["hour_index"] - 1) + (day_sample["quarter_index"] - 0.5) / 4.0

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.8))
    for h_idx, g in day_sample.groupby("hour_index"):
        ax1.hlines(
            g["hourly_price_eur_mwh"].iloc[0], h_idx - 1, h_idx, colors=PALETTE["orange"], linewidth=2.2,
            label="Supplied Hourly Price (Flat Step)" if h_idx == 1 else None,
        )
    ax1.plot(t_qh, day_sample["price_eur_mwh"], color=PALETTE["blue"], linewidth=1.8, marker="o", markersize=2.8, label="Observed 15-Min Price (Target)")
    ax1.set_title(f"A. Intra-Hour Sawtooth Problem (DE-LU, {top_day.date()})")
    ax1.set_xlabel("Delivery Hour (CET/CEST)")
    ax1.set_ylabel("Day-Ahead Price (EUR/MWh)")
    ax1.set_xlim(0, 24)
    ax1.set_xticks(range(0, 25, 3))
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=9)

    eda_seen = eda_df[eda_df["split"] != "unseen"]
    for z, col in zip(ZONES, [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"]]):
        profile = eda_seen[eda_seen["market_id"] == z].groupby("hour_index")["abs_spread"].mean()
        ax2.plot(profile.index, profile.values, marker="o", markersize=3.5, linewidth=2.0, color=col, label=ZONE_LABELS[z])
    ax2.axvspan(6, 9, color=PALETTE["amber"], alpha=0.10, label="Morning Ramp")
    ax2.axvspan(17, 21, color=PALETTE["purple"], alpha=0.10, label="Evening Ramp")
    ax2.set_title("B. Average Intra-Hour Deviation Across Zones (Seen Data)")
    ax2.set_xlabel("Hour Index (1–24)")
    ax2.set_ylabel("Mean |Price − Hourly Mean| (EUR/MWh)")
    ax2.set_xlim(1, 24)
    ax2.set_xticks(range(1, 25, 2))
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5, ncol=2)
    fig1.suptitle("Figure 1: Intra-Hour Sawtooth Distortion & Seen Volatility Profile", fontsize=12.5, fontweight="bold")
    fig1.tight_layout(rect=[0, 0, 1, 0.94])
    save_pdf(fig1, "01_eda_intraday_sawtooth", assets_dir)

    daily_vol = df.assign(abs_s=df["target_spread"].abs()).groupby(["delivery_date", "split"])["abs_s"].mean().reset_index()
    fig2, (bx1, bx2) = plt.subplots(1, 2, figsize=(14.5, 4.6), gridspec_kw={"width_ratios": [1.55, 1.0]})
    split_styles = [
        ("train", "Seen Train (Oct 2025 – Jul 2026, 302d)", PALETTE["blue"]),
        ("verify", "Seen Verification (Aug – Sep 2026, 61d)", PALETTE["amber"]),
        ("unseen", "Locked Unseen Future Test (Oct – Nov 2026, 48d)", PALETTE["green"]),
    ]
    for sp, lbl, col in split_styles:
        sub = daily_vol[daily_vol["split"] == sp]
        bx1.plot(sub["delivery_date"], sub["abs_s"], color=col, linewidth=1.35, label=lbl)
        bx1.axvspan(sub["delivery_date"].min(), sub["delivery_date"].max(), color=col, alpha=0.08)
    for _, _, va_s, va_e in DEFAULT_CV_FOLDS[:2]:
        bx1.axvspan(va_s, va_e, color=PALETTE["purple"], alpha=0.07)
        bx1.axvline(va_s, color=PALETTE["purple"], linestyle="--", linewidth=0.9, alpha=0.7)
    bx1.text(pd.Timestamp("2026-04-15"), daily_vol["abs_s"].max() * 0.92, "CV Folds 1–2\n(Apr–Jul)", fontsize=8, color=PALETTE["purple"])
    for dst_d in ["2025-10-26", "2026-03-29", "2026-10-25"]:
        bx1.axvline(pd.Timestamp(dst_d), color=PALETTE["gray"], linestyle=":", linewidth=1.1)
    bx1.set_title("A. Chronological Split, Expanding CV Folds & Spread Volatility")
    bx1.set_xlabel("Delivery Date (CET/CEST; dotted = excluded DST dates)")
    bx1.set_ylabel("Mean |Target Spread| (EUR/MWh)")
    bx1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    bx1.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    bx1.grid(True, linestyle="--", alpha=0.3)
    bx1.legend(loc="upper left", fontsize=8.0)

    q_data = [df.loc[(df["split"] != "unseen") & (df["quarter_index"] == q), "target_spread"].abs().to_numpy() for q in QUARTERS]
    bp = bx2.boxplot(q_data, positions=QUARTERS, widths=0.5, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], [PALETTE["orange"], PALETTE["sky"], PALETTE["sky"], PALETTE["orange"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color(PALETTE["dark"])
        med.set_linewidth(2.0)
    bx2.set_title("B. Absolute Spread by Quarter Position (Seen Data)")
    bx2.set_xlabel("Quarter Position Inside Hour")
    bx2.set_ylabel("|Price − Hourly Mean| (EUR/MWh)")
    bx2.set_xticks(QUARTERS)
    bx2.set_xticklabels(["Q1 (:00–:15)", "Q2 (:15–:30)", "Q3 (:30–:45)", "Q4 (:45–:60)"])
    bx2.grid(True, axis="y", linestyle="--", alpha=0.3)
    fig2.suptitle("Figure 2: Strict Chronological Validation Architecture (Train / Verify / Locked Unseen)", fontsize=12.5, fontweight="bold")
    fig2.tight_layout(rect=[0, 0, 1, 0.94])
    save_pdf(fig2, "02_seen_unseen_split_timeline", assets_dir)
    return fig1, fig2


def plot_makima_baseline(verify_df: pd.DataFrame, makima_pred_prices: np.ndarray, amp_df: pd.DataFrame, assets_dir: Path = Path("assets")) -> plt.Figure:
    """Generate 03_makima_vs_actual_ramp showing ramp fit and amplitude calibration."""
    v_day = verify_df[verify_df["market_id"] == "DE-LU"].assign(abs_s=lambda d_: d_["target_spread"].abs()).groupby("delivery_date")["abs_s"].mean().idxmax()
    mask_vd = (verify_df["delivery_date"] == v_day) & (verify_df["market_id"] == "DE-LU")
    vd_df = verify_df.loc[mask_vd].sort_values(["hour_index", "quarter_index"]).copy()
    vd_df["makima_pred"] = makima_pred_prices[mask_vd.to_numpy()]
    t_vd = (vd_df["hour_index"] - 1) + (vd_df["quarter_index"] - 0.5) / 4.0

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.5), gridspec_kw={"width_ratios": [1.5, 1.0, 0.9]})
    ax1.plot(t_vd, vd_df["price_eur_mwh"], color=PALETTE["dark"], linewidth=1.8, label="Actual 15-Min Price")
    for h_i, g_i in vd_df.groupby("hour_index"):
        ax1.hlines(g_i["hourly_price_eur_mwh"].iloc[0], h_i - 1, h_i, colors=PALETTE["gray"], linestyle=":", linewidth=1.5,
                   label="Flat Hourly" if h_i == 1 else None)
    ax1.plot(t_vd, vd_df["makima_pred"], color=PALETTE["orange"], linewidth=1.8, linestyle="--", label="MAKIMA (A=2.0)")
    ax1.axvspan(17, 22, color=PALETTE["amber"], alpha=0.12)
    ax1.set_title(f"A. MAKIMA Reconstruction (DE-LU, {v_day.date()})")
    ax1.set_xlabel("Delivery Hour (CET/CEST)")
    ax1.set_ylabel("Price (EUR/MWh)")
    ax1.set_xlim(0, 24)
    ax1.set_xticks(range(0, 25, 4))
    ax1.grid(True, linestyle="--", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    zoom = vd_df[vd_df["hour_index"].between(18, 22)]
    tz = (zoom["hour_index"] - 1) + (zoom["quarter_index"] - 0.5) / 4.0
    ax2.plot(tz, zoom["price_eur_mwh"], color=PALETTE["dark"], marker="o", markersize=4, linewidth=2.0, label="Actual 15-Min")
    ax2.plot(tz, zoom["makima_pred"], color=PALETTE["orange"], marker="s", markersize=4, linewidth=1.8, linestyle="--", label="MAKIMA (A=2.0)")
    ax2.set_title("B. Evening Ramp Zoom (Hours 18–22)")
    ax2.set_xlabel("Delivery Hour (CET/CEST)")
    ax2.grid(True, linestyle="--", alpha=0.3)
    ax2.legend(loc="best", fontsize=8.5)

    bars = ax3.bar(amp_df["Amplitude_A"].astype(str), amp_df["Train_MAE"], color=[PALETTE["sky"], PALETTE["blue"], PALETTE["green"], PALETTE["amber"]], edgecolor="black", linewidth=0.6, width=0.55)
    ax3.set_title("C. Train Amplitude Calibration (A)")
    ax3.set_xlabel("Scaling Factor A")
    ax3.set_ylabel("Train Equal-Zone MAE")
    ax3.set_ylim(amp_df["Train_MAE"].min() - 0.5, amp_df["Train_MAE"].max() + 0.5)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)
    for b in bars:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    fig.suptitle("Figure 3: Physics-Free MAKIMA Spline Baseline & Train Amplitude Calibration", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_pdf(fig, "03_makima_vs_actual_ramp", assets_dir)
    return fig


def plot_feature_architecture(
    s_screen_rows: list[dict],
    mak_ref: float,
    gain_series: pd.Series,
    verify_df: pd.DataFrame,
    assets_dir: Path = Path("assets"),
) -> tuple[plt.Figure, plt.Figure, plt.Figure]:
    """Generate 04_gbdt_initial_screen, 05_feature_importance_pruning, and 06_ts_decomposition_profile."""
    names = [r["Model"].split(" (")[0] for r in s_screen_rows]
    maes = [r["Verify_MAE"] for r in s_screen_rows]
    times = [r["Fit_s"] for r in s_screen_rows]

    fig4, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
    cols = [PALETTE["blue"], PALETTE["green"]]
    b1 = ax1.bar(names, maes, color=cols, edgecolor="black", linewidth=0.7, width=0.45)
    ax1.axhline(mak_ref, color=PALETTE["gray"], linestyle="--", linewidth=1.4, label=f"MAKIMA Baseline ({mak_ref:.3f})")
    ax1.set_ylim(min(maes) - 0.35, max(maes + [mak_ref]) + 0.35)
    ax1.set_ylabel("Seen Verification MAE (EUR/MWh)")
    ax1.set_title("A. 300-Round GBDT Accuracy vs. MAKIMA")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=9)
    for b, v in zip(b1, maes):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    b2 = ax2.bar(names, times, color=cols, edgecolor="black", linewidth=0.7, width=0.45)
    ax2.set_ylabel("CPU Fit Time (seconds)")
    ax2.set_title("B. 300-Round Training Latency")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(b2, times):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.1f}s", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    fig4.suptitle("Figure 4: Step 3 Initial 73-Feature GBDT Screen (Fixed 300 Rounds, L1 Loss)", fontsize=12.5, fontweight="bold")
    fig4.tight_layout(rect=[0, 0, 1, 0.93])
    save_pdf(fig4, "04_gbdt_initial_screen", assets_dir)

    bottom15 = gain_series[gain_series.index.isin(PRUNED_EXCLUSIONS)].head(15)
    top15 = gain_series[~gain_series.index.isin(PRUNED_EXCLUSIONS)].tail(15)
    fig5, (bx1, bx2) = plt.subplots(1, 2, figsize=(14.5, 5.0))
    bx1.barh(top15.index, top15.values, color=PALETTE["blue"], edgecolor="black", linewidth=0.5)
    bx1.set_title("A. Top 15 Retained Features (XGBoost Avg Split Gain)")
    bx1.set_xlabel("Average Split Gain")
    bx1.grid(axis="x", linestyle="--", alpha=0.35)
    bx2.barh(bottom15.index, bottom15.values, color=PALETTE["orange"], edgecolor="black", linewidth=0.5, alpha=0.85)
    bx2.set_title("B. Bottom 15 Pruned Features (Zero / Low Gain / Traps)")
    bx2.set_xlabel("Average Split Gain")
    bx2.grid(axis="x", linestyle="--", alpha=0.35)
    fig5.suptitle("Figure 5: Feature Selection — Top Retained Drivers vs. Pruned Zero/Trap Features", fontsize=12.5, fontweight="bold")
    fig5.tight_layout(rect=[0, 0, 1, 0.94])
    save_pdf(fig5, "05_feature_importance_pruning", assets_dir)

    v_day = verify_df[verify_df["market_id"] == "DE-LU"].assign(abs_s=lambda d_: d_["target_spread"].abs()).groupby("delivery_date")["abs_s"].mean().idxmax()
    dec_day = verify_df[(verify_df["delivery_date"] == v_day) & (verify_df["market_id"] == "DE-LU")].sort_values(["hour_index", "quarter_index"])
    dec_h = dec_day.drop_duplicates("hour_index")
    dec_h_idx = dec_h["hour_index"].astype(int)
    fig6, axes = plt.subplots(3, 1, figsize=(13.5, 7.4), sharex=True)
    axes[0].plot(dec_h_idx, dec_h["hourly_price_eur_mwh"], color=PALETTE["dark"], marker="o", markersize=3.5, label="Raw Hourly Curve")
    axes[0].plot(dec_h_idx, dec_h["decomp_hourly_trend_3h"], color=PALETTE["blue"], linewidth=2.0, label="3h Midnight-Bridged Trend")
    axes[0].plot(dec_h_idx, dec_h["decomp_hourly_trend_5h"], color=PALETTE["orange"], linewidth=1.8, linestyle="--", label="5h Midnight-Bridged Trend")
    axes[0].set_title("Hourly Clearing Curve vs. Midnight-Bridged Smooth Trends")
    axes[0].set_ylabel("Price (EUR/MWh)")
    axes[0].legend(loc="upper left", fontsize=8.5, ncol=3)
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].bar(dec_h_idx - 0.15, dec_h["decomp_hourly_resid_3h"], width=0.3, color=PALETTE["blue"], label="High-Freq Residual (3h)")
    axes[1].bar(dec_h_idx + 0.15, dec_h["decomp_hourly_resid_5h"], width=0.3, color=PALETTE["orange"], alpha=0.8, label="High-Freq Residual (5h)")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Hourly Residual")
    axes[1].legend(loc="upper left", fontsize=8.5, ncol=2)
    axes[1].grid(True, linestyle="--", alpha=0.3)

    t_qh_dec = dec_day["hour_index"].astype(int) + (dec_day["quarter_index"].astype(int) - 2.5) / 4.0
    axes[2].plot(t_qh_dec, dec_day["target_spread"], color=PALETTE["gray"], alpha=0.65, linewidth=1.2, label="Observed Quarter Spread")
    axes[2].plot(t_qh_dec, dec_day["decomp_spread_intrahour_shape"], color=PALETTE["green"], linewidth=2.0, label="Train-Fitted Seasonal Shape Prior")
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_ylabel("Intra-Hour Spread")
    axes[2].set_xlabel("Delivery Hour (CET/CEST)")
    axes[2].set_xticks(range(1, 25, 2))
    axes[2].legend(loc="upper left", fontsize=8.5, ncol=2)
    axes[2].grid(True, linestyle="--", alpha=0.3)
    fig6.suptitle(f"Figure 6: Causal Time-Series Decomposition Signals (DE-LU, {v_day.date()})", fontsize=12.5, fontweight="bold")
    fig6.tight_layout(rect=[0, 0, 1, 0.95])
    save_pdf(fig6, "06_ts_decomposition_profile", assets_dir)
    return fig4, fig5, fig6


def plot_dual_loss_ablation(
    l1_vals: list[float],
    pr_vals: list[float],
    du_vals: list[float],
    arch_labels: tuple[str, str] = ("XGBoost (64f, Early-Stopped)", "LightGBM (64f, Early-Stopped)"),
    assets_dir: Path = Path("assets"),
) -> plt.Figure:
    """Generate 07_dual_loss_comparison comparing Pointwise L1 vs Group-Projected vs Unified Dual-Loss."""
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    groups, bw = np.arange(2), 0.24
    r1 = ax.bar(groups - bw, l1_vals, bw, label="Pointwise L1 Loss Only", color=PALETTE["sky"], edgecolor="black", linewidth=0.6)
    r2 = ax.bar(groups, pr_vals, bw, label="Group-Projected Subspace Only", color=PALETTE["amber"], edgecolor="black", linewidth=0.6)
    r3 = ax.bar(groups + bw, du_vals, bw, label="Unified Single-Model Dual-Loss (hess_min=0.25)", color=PALETTE["green"], edgecolor="black", linewidth=0.7)
    for bars in (r1, r2, r3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004, f"{h:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(groups)
    ax.set_xticklabels(list(arch_labels), fontsize=10.5, fontweight="bold")
    ax.set_ylim(min(du_vals) - 0.12, max(l1_vals + pr_vals) + 0.09)
    ax.set_ylabel("Seen Verification MAE (EUR/MWh)")
    ax.set_title(
        "Figure 7: Subspace Loss Ablation (64f, Early-Stopped) — Dual-Loss Leads Overall (4.7947) & Beats Pure Projection",
        fontsize=11.0,
        fontweight="bold",
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    save_pdf(fig, "07_dual_loss_comparison", assets_dir)
    return fig


def plot_per_zone_and_ensemble(
    verify_df: pd.DataFrame,
    tracker,
    xgb_decomp_name: str,
    lgb_decomp_name: str,
    sweep_df: pd.DataFrame,
    w_sel: float,
    cv_bars: dict[str, float],
    pre_cong_zones: dict[str, float],
    post_cong_zones: dict[str, float],
    assets_dir: Path = Path("assets"),
) -> tuple[plt.Figure, plt.Figure, plt.Figure]:
    """Generate 08_per_zone_model_comparison, 09_ensemble_weight_sweep, and 10_congestion_regime_impact."""
    actual_v = verify_df["price_eur_mwh"].to_numpy()
    err_x = tracker.verify_preds[xgb_decomp_name] - actual_v
    err_l = tracker.verify_preds[lgb_decomp_name] - actual_v
    resid_corr = float(np.corrcoef(err_x, err_l)[0, 1])

    fig8, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    zx, bw = np.arange(len(ZONES)), 0.24
    for idx_m, (m_name, lbl, col) in enumerate([
        ("MAKIMA Baseline (Spline, A=2.0)", "MAKIMA", PALETTE["gray"]),
        (xgb_decomp_name, "XGBoost (Dual)", PALETTE["blue"]),
        (lgb_decomp_name, "LightGBM (Dual)", PALETTE["green"]),
    ]):
        vals = [tracker.frozen_models[m_name]["verify_res"]["zone_maes"][z] for z in ZONES]
        bars = ax1.bar(zx + (idx_m - 1.0) * bw, vals, bw, label=lbl, color=col, edgecolor="black", linewidth=0.5)
        if idx_m > 0:
            for b in bars:
                ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(zx)
    ax1.set_xticklabels(ZONES, fontweight="bold")
    ax1.set_ylabel("Seen Verification MAE (EUR/MWh)")
    ax1.set_title("A. Per-Zone Model Comparison (64 Features, Dual-Loss)")
    ax1.set_ylim(0, max(tracker.frozen_models["MAKIMA Baseline (Spline, A=2.0)"]["verify_res"]["zone_maes"].values()) + 1.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5)

    sample_idx = np.linspace(0, len(err_x) - 1, 2500, dtype=int)
    ax2.scatter(err_x[sample_idx], err_l[sample_idx], s=10, alpha=0.32, color=PALETTE["blue"], edgecolors="none")
    lim = np.percentile(np.abs(err_x), 98)
    ax2.plot([-lim, lim], [-lim, lim], color=PALETTE["orange"], linestyle="--", linewidth=1.2, label=f"Identity (r={resid_corr:.3f})")
    ax2.axhline(0, color="black", linewidth=0.6, alpha=0.5)
    ax2.axvline(0, color="black", linewidth=0.6, alpha=0.5)
    ax2.set_xlim(-lim, lim)
    ax2.set_ylim(-lim, lim)
    ax2.set_title("B. Prediction Residual Dispersion (XGBoost vs. LightGBM)")
    ax2.set_xlabel("XGBoost Error (EUR/MWh)")
    ax2.set_ylabel("LightGBM Error (EUR/MWh)")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(True, linestyle="--", alpha=0.3)
    fig8.suptitle("Figure 8: Step 5 Per-Zone Accuracy & Cross-Architecture Residual Dispersion", fontsize=12.5, fontweight="bold")
    fig8.tight_layout(rect=[0, 0, 1, 0.94])
    save_pdf(fig8, "08_per_zone_model_comparison", assets_dir)

    fig9, (bx1, bx2) = plt.subplots(1, 2, figsize=(13.8, 4.6))
    bx1.plot(sweep_df["w_xgb"], sweep_df["mae"], marker="o", markersize=4.5, linewidth=2.2, color=PALETTE["blue"], label="Expanding CV MAE")
    bx1.axvspan(0.20, 0.80, color=PALETTE["green"], alpha=0.07, label="20% Diversity Floor [0.20, 0.80]")
    raw_best_row = sweep_df.loc[sweep_df["mae"].idxmin()]
    bx1.axvline(w_sel, color=PALETTE["green"], linestyle="--", linewidth=1.8, label=f"Selected Floor w={w_sel:.2f} (CV={cv_bars['XGB+LGB Ensemble']:.4f})")
    row_50 = sweep_df.loc[(sweep_df["w_xgb"] - 0.50).abs().idxmin()]
    bx1.axvline(0.50, color=PALETTE["amber"], linestyle=":", linewidth=1.6, label=f"50/50 Hedge w=0.50 (CV={float(row_50['mae']):.4f})")
    if abs(float(raw_best_row["w_xgb"]) - w_sel) > 1e-6:
        bx1.scatter([float(raw_best_row["w_xgb"])], [float(raw_best_row["mae"])], color=PALETTE["orange"], zorder=5, s=45,
                    label=f"Unconstrained CV Min w={float(raw_best_row['w_xgb']):.2f} ({float(raw_best_row['mae']):.4f})")
    bx1.set_title("A. Convex Weight Sweep on Multi-Season Expanding CV")
    bx1.set_xlabel("XGBoost Weight $w$ (LightGBM Weight $= 1 - w$)")
    bx1.set_ylabel("Expanding CV Equal-Zone MAE (EUR/MWh)")
    bx1.grid(True, linestyle="--", alpha=0.35)
    bx1.legend(loc="best", fontsize=8.0)

    bars = bx2.bar(list(cv_bars.keys()), list(cv_bars.values()), color=[PALETTE["blue"], PALETTE["sky"], PALETTE["green"]], edgecolor="black", linewidth=0.7, width=0.5)
    span_cv = max(max(cv_bars.values()) - min(cv_bars.values()), 0.02)
    bx2.set_ylim(min(cv_bars.values()) - 0.5 * span_cv, max(cv_bars.values()) + 0.9 * span_cv)
    bx2.set_ylabel("Expanding CV Equal-Zone MAE (EUR/MWh)")
    bx2.set_title(f"B. Single Models vs. Diversity-Floored Blend (w={w_sel:.2f})")
    bx2.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(bars, cv_bars.values()):
        bx2.text(b.get_x() + b.get_width() / 2, v + 0.03 * span_cv, f"{v:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
    fig9.suptitle("Figure 9: 2-Way Ensemble Convex Blend Sweep & Seasonal Diversity Trade-off", fontsize=12.5, fontweight="bold")
    fig9.tight_layout(rect=[0, 0, 1, 0.94])
    save_pdf(fig9, "09_ensemble_weight_sweep", assets_dir)

    day_bw = verify_df.groupby("delivery_date")["cong_system_bandwidth"].mean()
    congested_day = day_bw.idxmax()
    fig10, (cx1, cx2) = plt.subplots(1, 2, figsize=(14.5, 4.8))
    for z, col in zip(ZONES, [PALETTE["blue"], PALETTE["orange"], PALETTE["green"], PALETTE["purple"]]):
        sub_c = verify_df[(verify_df["delivery_date"] == congested_day) & (verify_df["market_id"] == z)].drop_duplicates("hour_index")
        cx1.plot(sub_c["hour_index"].astype(int), sub_c["hourly_price_eur_mwh"], color=col, linewidth=2.0, label=z)
    cx1.set_title(f"A. High-Congestion Day Across Zones ({congested_day.date()}, Avg BW={day_bw.loc[congested_day]:.1f} EUR)")
    cx1.set_xlabel("Delivery Hour (CET/CEST)")
    cx1.set_ylabel("Hourly Clearing Price (EUR/MWh)")
    cx1.set_xticks(range(1, 25, 2))
    cx1.grid(True, linestyle="--", alpha=0.35)
    cx1.legend(loc="upper left", fontsize=9, ncol=2)

    zw = 0.34
    cx2.bar(zx - zw / 2, [pre_cong_zones[z] for z in ZONES], zw, label="Before Congestion (64f Dual Ens)", color=PALETTE["sky"], edgecolor="black", linewidth=0.6)
    cx2.bar(zx + zw / 2, [post_cong_zones[z] for z in ZONES], zw, label="After Congestion (79f Dual Ens)", color=PALETTE["green"], edgecolor="black", linewidth=0.7)
    for i, z in enumerate(ZONES):
        delta_z = post_cong_zones[z] - pre_cong_zones[z]
        cx2.text(zx[i] + zw / 2, post_cong_zones[z] + 0.04, f"{delta_z:+.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9, color="#006644")
    cx2.set_xticks(zx)
    cx2.set_xticklabels(ZONES, fontweight="bold")
    cx2.set_ylabel("Seen Verification MAE (EUR/MWh)")
    cx2.set_title("B. Per-Zone Verification MAE Drop from Congestion Physics")
    cx2.set_ylim(0, max(pre_cong_zones.values()) + 0.7)
    cx2.grid(axis="y", linestyle="--", alpha=0.35)
    cx2.legend(loc="upper right", fontsize=8.5)
    fig10.suptitle("Figure 10: Cross-Border Coupling & Congestion Physics Impact (+15 Features -> 79f)", fontsize=12.5, fontweight="bold")
    fig10.tight_layout(rect=[0, 0, 1, 0.94])
    save_pdf(fig10, "10_congestion_regime_impact", assets_dir)
    return fig8, fig9, fig10


def plot_unseen_and_peak_day(
    audit_df: pd.DataFrame,
    milestone_keys: list[str],
    short_labels: list[str],
    unseen_df: pd.DataFrame,
    unseen_results: dict,
    xgb_final_name: str,
    lgb_final_name: str,
    champ_final_name: str,
    hard_u_day: pd.Timestamp,
    champion_key: str | None = None,
    assets_dir: Path = Path("assets"),
) -> tuple[plt.Figure, plt.Figure]:
    """Generate 11_progression_waterfall and 12_unseen_test_diagnostics."""
    m_df = audit_df.set_index("Model").loc[milestone_keys]
    fig11, ax = plt.subplots(figsize=(14.5, 5.2))
    px, pw = np.arange(len(milestone_keys)), 0.36
    ax.axhline(
        m_df.loc["MAKIMA Baseline (Spline, A=2.0)", "Unseen_MAE"],
        color=PALETTE["orange"],
        linestyle="--",
        linewidth=1.3,
        alpha=0.85,
        zorder=1,
        label="MAKIMA Unseen Reference",
    )
    b_v = ax.bar(px - pw / 2, m_df["Verify_MAE"], pw, zorder=2, label="Seen Verification (Aug–Sep 2026, 61d)", color=PALETTE["sky"], edgecolor="black", linewidth=0.6)
    b_u = ax.bar(px + pw / 2, m_df["Unseen_MAE"], pw, zorder=2, label="Unseen Future Test (Oct–Nov 2026, 48d)", color=PALETTE["blue"], edgecolor="black", linewidth=0.7)
    champ_key = champion_key or champ_final_name
    champ_idx = milestone_keys.index(champ_key) if champ_key in milestone_keys else int(np.argmin(m_df["Unseen_MAE"].to_numpy()))
    b_u[champ_idx].set_facecolor(PALETTE["green"])
    b_v[champ_idx].set_facecolor("#66C2A5")
    lbl_bbox = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.88)
    for bv, bu in zip(b_v, b_u):
        ax.text(bv.get_x() + bv.get_width() / 2, bv.get_height() + 0.09, f"{bv.get_height():.2f}", ha="center", va="bottom", fontsize=8.3, zorder=4, bbox=lbl_bbox)
        ax.text(bu.get_x() + bu.get_width() / 2, bu.get_height() + 0.09, f"{bu.get_height():.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", zorder=4, bbox=lbl_bbox)
    ax.set_xticks(px)
    ax.set_xticklabels(short_labels, fontsize=9.0, fontweight="bold")
    ax.set_ylabel("Equal-Zone Daily MAE (EUR/MWh) — Lower is Better")
    ax.set_title("Figure 11: Iterative Error Progression — Seen Verification vs. Locked Unseen Future Test", fontsize=12.2, fontweight="bold")
    ax.set_ylim(0, max(m_df["Verify_MAE"].max(), m_df["Unseen_MAE"].max()) + 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.legend(loc="upper right", fontsize=9.2)
    plt.tight_layout()
    save_pdf(fig11, "11_progression_waterfall", assets_dir)

    u_flat = unseen_results["Flat Hourly Baseline"]
    u_mak = unseen_results["MAKIMA Baseline (Spline, A=2.0)"]
    u_xgb = unseen_results[xgb_final_name]
    u_lgb = unseen_results[lgb_final_name]
    u_champ = unseen_results[champ_final_name]

    fig12, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), gridspec_kw={"width_ratios": [1.2, 0.9, 1.4]})
    zx, zw = np.arange(len(ZONES)), 0.20
    for idx_m, (lbl, res_u, col) in enumerate([("MAKIMA", u_mak, PALETTE["gray"]), ("XGBoost", u_xgb, PALETTE["blue"]), ("LightGBM", u_lgb, PALETTE["sky"]), ("Ensemble ★", u_champ, PALETTE["green"])]):
        bars = axes[0].bar(zx + (idx_m - 1.5) * zw, [res_u["zone_maes"][z] for z in ZONES], zw, label=lbl, color=col, edgecolor="black", linewidth=0.5)
        if lbl == "Ensemble ★":
            for b in bars:
                axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axes[0].set_xticks(zx)
    axes[0].set_xticklabels(ZONES, fontweight="bold", fontsize=9)
    axes[0].set_ylabel("Unseen Test MAE (EUR/MWh)")
    axes[0].set_title("A. Unseen Future MAE by Zone (Early-Stopped)")
    axes[0].set_ylim(0, max(u_mak["zone_maes"].values()) + 1.1)
    axes[0].grid(axis="y", linestyle="--", alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=8.0, ncol=2)

    qx, qw = np.arange(4), 0.27
    axes[1].bar(qx - qw, [u_flat["quarter_maes"][q] for q in QUARTERS], qw, label="Flat", color=PALETTE["gray"], alpha=0.75, edgecolor="black", linewidth=0.5)
    axes[1].bar(qx, [u_mak["quarter_maes"][q] for q in QUARTERS], qw, label="MAKIMA", color=PALETTE["orange"], edgecolor="black", linewidth=0.5)
    b_cq = axes[1].bar(qx + qw, [u_champ["quarter_maes"][q] for q in QUARTERS], qw, label="Ensemble ★", color=PALETTE["green"], edgecolor="black", linewidth=0.6)
    for b in b_cq:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(qx)
    axes[1].set_xticklabels(["Q1", "Q2", "Q3", "Q4"], fontweight="bold")
    axes[1].set_title("B. Unseen MAE by Quarter Position")
    axes[1].set_ylim(0, max(u_flat["quarter_maes"].values()) + 1.2)
    axes[1].grid(axis="y", linestyle="--", alpha=0.3)
    axes[1].legend(loc="upper center", fontsize=8.0)

    view = unseen_df[["delivery_date", "market_id", "hour_index", "quarter_index", "price_eur_mwh"]].copy()
    view["pred_makima"], view["pred_champ"] = u_mak["pred_price"], u_champ["pred_price"]
    hd = view[(view["delivery_date"] == hard_u_day) & (view["market_id"] == "DE-LU")].sort_values(["hour_index", "quarter_index"])
    t_hd = (hd["hour_index"].astype(int) - 1) + (hd["quarter_index"].astype(int) - 0.5) / 4.0
    axes[2].plot(t_hd, hd["price_eur_mwh"], color=PALETTE["dark"], linewidth=1.7, label="Actual 15-Min")
    axes[2].plot(t_hd, hd["pred_makima"], color=PALETTE["orange"], linewidth=1.4, linestyle="--", alpha=0.85, label="MAKIMA")
    axes[2].plot(t_hd, hd["pred_champ"], color=PALETTE["green"], linewidth=1.7, alpha=0.95, label="Ensemble ★")
    axes[2].set_title(f"C. Peak-Volatility Unseen Day (DE-LU, {hard_u_day.date()})")
    axes[2].set_xlabel("Delivery Hour (CET/CEST)")
    axes[2].set_ylabel("Price (EUR/MWh)")
    axes[2].set_xlim(0, 24)
    axes[2].set_xticks(range(0, 25, 4))
    axes[2].grid(True, linestyle="--", alpha=0.3)
    axes[2].legend(loc="upper left", fontsize=8.5)
    fig12.suptitle("Figure 12: Unseen Future Test Diagnostics — Zones, Quarters & Peak-Volatility Replay", fontsize=12.5, fontweight="bold")
    fig12.tight_layout(rect=[0, 0, 1, 0.94])
    save_pdf(fig12, "12_unseen_test_diagnostics", assets_dir)
    return fig11, fig12


def plot_swiss_lozo_showcase(lozo_df: pd.DataFrame, ch_df: pd.DataFrame, assets_dir: Path = Path("assets")) -> plt.Figure:
    """Generate 13_swiss_cold_start_showcase showing LOZO transfer and 24h->96q Swiss CH reconstruction."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 4.9), gridspec_kw={"width_ratios": [1.0, 1.45]})

    zx, zw = np.arange(len(lozo_df)), 0.34
    ax1.bar(zx - zw / 2, lozo_df["MAKIMA_MAE"], zw, label="MAKIMA (Zero-Shot)", color=PALETTE["orange"], edgecolor="black", linewidth=0.6)
    b_cs = ax1.bar(zx + zw / 2, lozo_df["ColdStart_Ensemble"], zw, label="Cold-Start Dual-Loss Ens", color=PALETTE["green"], edgecolor="black", linewidth=0.7)
    cs_bbox = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88)
    for i, b in enumerate(b_cs):
        pct = lozo_df["vs_MAKIMA_%"].iloc[i]
        lbl_col = "#006644" if pct >= 0 else "#8C3B00"
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.14, f"{b.get_height():.2f}\n({pct:+.1f}%)",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=lbl_col, zorder=4, bbox=cs_bbox)
    ax1.set_xticks(zx)
    ax1.set_xticklabels(lozo_df["Held_Out_Zone"], fontweight="bold")
    ax1.set_ylabel("Unseen Test MAE (EUR/MWh)")
    ax1.set_title("A. Leave-One-Zone-Out Cold-Start Proxy (54 Features)")
    ax1.set_ylim(0, lozo_df["MAKIMA_MAE"].max() + 1.55)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5)

    ch_s = ch_df.sort_values(["hour_index", "quarter_index"]).reset_index(drop=True)
    t_ch = (ch_s["hour_index"].astype(int) - 1) + (ch_s["quarter_index"].astype(int) - 0.5) / 4.0
    for h_i, g_i in ch_s.groupby("hour_index"):
        ax2.hlines(g_i["hourly_price_eur_mwh"].iloc[0], h_i - 1, h_i, colors=PALETTE["gray"], linestyle=":", linewidth=1.6,
                   label="Supplied Swiss (CH) 60-min Schedule" if h_i == 1 else None)
    ax2.plot(t_ch, ch_s["pred_price_eur_mwh"], color=PALETTE["blue"], linewidth=1.9, marker="o", markersize=2.5,
             label="Reconstructed Swiss (CH) 15-min Curve")
    ch_date = pd.Timestamp(ch_s["delivery_date"].iloc[0]).date()
    ax2.set_title(f"B. Zero-Shot Swiss (CH) 60m -> 15m Reconstruction ({ch_date})")
    ax2.set_xlabel("Delivery Hour (CET/CEST)")
    ax2.set_ylabel("Price (EUR/MWh)")
    ax2.set_xlim(0, 24)
    ax2.set_xticks(range(0, 25, 3))
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5)
    fig.suptitle("Figure 13: Zero-Shot Country Cold-Start Transfer — LOZO Benchmark & Swiss (CH) Reconstruction", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_pdf(fig, "13_swiss_cold_start_showcase", assets_dir)
    return fig


def plot_step8_cold_start_breakthrough(lozo_v2_df: pd.DataFrame, assets_dir: Path = Path("assets")) -> plt.Figure:
    """Generate 14_cross_border_cold_start_breakthrough comparing 54f cold-start vs 88f/89f coupled LOZO."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 5.0), gridspec_kw={"width_ratios": [1.55, 1.0]})
    zx = np.arange(len(lozo_v2_df))
    bw = 0.16
    series = [
        ("MAKIMA_1_MAE", "MAKIMA (A=1.0)", PALETTE["gray"]),
        ("MAKIMA_2_MAE", "MAKIMA (A=2.0)", PALETTE["orange"]),
        ("Old_54f_MAE", "Step 7 Cold-Start (54f Ens)", "#8B9BB4"),
        ("Coupled_88f_MAE", "Step 8a Coupled (<D Hist, 88f Ens)", PALETTE["blue"]),
        ("SDAC_89f_MAE", "Step 8b Coupled-SDAC (+15m, 89f Ens)", PALETTE["green"]),
    ]
    lbl_bbox = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88)
    for idx_s, (col, lbl, color) in enumerate(series):
        offset = (idx_s - 2.0) * bw
        bars = ax1.bar(zx + offset, lozo_v2_df[col], bw, label=lbl, color=color, edgecolor="black", linewidth=0.5)
        if col in ("Coupled_88f_MAE", "SDAC_89f_MAE"):
            for i, b in enumerate(bars):
                mak2 = float(lozo_v2_df["MAKIMA_2_MAE"].iloc[i])
                pct2 = 100.0 * (mak2 - b.get_height()) / mak2
                y_off = 0.28 if col == "Coupled_88f_MAE" else 0.08
                ax1.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + y_off,
                    f"{b.get_height():.2f}\n({pct2:+.1f}%)",
                    ha="center",
                    va="bottom",
                    fontsize=6.9,
                    fontweight="bold",
                    color="#005533" if col == "SDAC_89f_MAE" else "#004477",
                    zorder=4,
                    bbox=lbl_bbox,
                )
    ax1.set_xticks(zx)
    ax1.set_xticklabels(lozo_v2_df["Held_Out_Zone"], fontweight="bold")
    ax1.set_ylabel("Unseen LOZO Test MAE (EUR/MWh)")
    ax1.set_title("A. Per-Country Zero-Shot Transfer vs. MAKIMA (% vs. A=2.0)")
    ax1.set_ylim(0, lozo_v2_df["MAKIMA_1_MAE"].max() + 1.7)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=7.8, ncol=2)

    means = [float(lozo_v2_df[col].mean()) for col, _, _ in series]
    short_m = ["MAKIMA\n(A=1.0)", "Old 54f\n(Step 7)", "MAKIMA\n(A=2.0)", "New 88f\nCoupled", "New 89f\n+SDAC ★"]
    ordered_idx = [0, 2, 1, 3, 4]
    ordered_vals = [means[i] for i in ordered_idx]
    ordered_cols = [series[i][2] for i in ordered_idx]
    bars2 = ax2.bar(short_m, ordered_vals, color=ordered_cols, edgecolor="black", linewidth=0.65, width=0.56)
    ax2.axhline(means[1], color=PALETTE["orange"], linestyle="--", linewidth=1.2, alpha=0.8, zorder=1)
    for b, v in zip(bars2, ordered_vals):
        pct_mak2 = 100.0 * (means[1] - v) / means[1]
        pct_mak1 = 100.0 * (means[0] - v) / means[0]
        ax2.text(
            b.get_x() + b.get_width() / 2,
            v + 0.12,
            f"{v:.3f}\n({pct_mak2:+.1f}% vs 2x)\n({pct_mak1:+.1f}% vs 1x)",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            zorder=4,
            bbox=lbl_bbox,
        )
    ax2.set_ylabel("4-Zone Mean Unseen MAE (EUR/MWh)")
    ax2.set_title("B. Cold-Start Resolution Progression (4-Zone Mean)")
    ax2.set_ylim(0, max(ordered_vals) + 1.8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Figure 14: Step 8 Cross-Border Cold-Start Breakthrough (54f → 88f Coupled & 89f SDAC-Coupled)", fontsize=12.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_pdf(fig, "14_cross_border_cold_start_breakthrough", assets_dir)
    return fig


def plot_step9_adaptive_stencil_ablation(step9_df: pd.DataFrame, zone_df: pd.DataFrame, assets_dir: Path = Path("assets")) -> plt.Figure:
    """Generate 15_adaptive_ewma_ridge_stencil_gain showing Verify vs Unseen and per-zone drops."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 5.0), gridspec_kw={"width_ratios": [1.35, 1.0]})
    mx = np.arange(len(step9_df))
    pw = 0.36
    lbl_bbox = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88)
    ax1.axhline(float(step9_df.loc[step9_df["Model"] == "MAKIMA (A=2.0)", "Unseen_MAE"].iloc[0]), color=PALETTE["orange"], linestyle="--", linewidth=1.2, zorder=1, label="MAKIMA (A=2.0) Unseen")
    bv = ax1.bar(mx - pw / 2, step9_df["Verify_MAE"], pw, color=PALETTE["sky"], edgecolor="black", linewidth=0.6, zorder=2, label="Seen Verify (Aug–Sep)")
    bu = ax1.bar(mx + pw / 2, step9_df["Unseen_MAE"], pw, color=PALETTE["blue"], edgecolor="black", linewidth=0.65, zorder=2, label="Locked Unseen (Oct–Nov)")
    for i, m in enumerate(step9_df["Model"]):
        if "LightGBM (101f" in m or "Hybrid" in m:
            bu[i].set_facecolor(PALETTE["green"])
            bv[i].set_facecolor("#66C2A5")
    for b1, b2 in zip(bv, bu):
        ax1.text(b1.get_x() + b1.get_width() / 2, b1.get_height() + 0.06, f"{b1.get_height():.2f}", ha="center", va="bottom", fontsize=7.6, zorder=4, bbox=lbl_bbox)
        ax1.text(b2.get_x() + b2.get_width() / 2, b2.get_height() + 0.06, f"{b2.get_height():.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", zorder=4, bbox=lbl_bbox)
    ax1.set_xticks(mx)
    ax1.set_xticklabels(step9_df["Short_Label"], fontsize=8.0, fontweight="bold")
    ax1.set_ylabel("Equal-Zone MAE (EUR/MWh)")
    ax1.set_title("A. Step 9 Ablation: Spline Basis, Causal EWMA & Ridge-Stencil")
    ax1.set_ylim(0, max(step9_df["Verify_MAE"].max(), step9_df["Unseen_MAE"].max()) + 1.0)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.0)

    zx, zw = np.arange(len(ZONES)), 0.19
    z_models = [
        ("MAKIMA (A=2.0)", "MAKIMA (A=2.0)", PALETTE["orange"]),
        ("Step 5 Champion (79f, ES)", "Step 5 (79f)", PALETTE["sky"]),
        ("Step 9 Hybrid (101f)", "Step 9 Hybrid", PALETTE["blue"]),
        ("Step 9 LightGBM (101f, ES)", "Step 9 LGB (101f)", PALETTE["green"]),
    ]
    for idx_m, (m_key, lbl, col) in enumerate(z_models):
        vals = [float(zone_df.loc[m_key, z]) for z in ZONES]
        bars = ax2.bar(zx + (idx_m - 1.5) * zw, vals, zw, label=lbl, color=col, edgecolor="black", linewidth=0.5)
        if m_key == "Step 9 LightGBM (101f, ES)":
            for b in bars:
                ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.06, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#005533")
    ax2.set_xticks(zx)
    ax2.set_xticklabels(ZONES, fontweight="bold")
    ax2.set_ylabel("Unseen Future Test MAE (EUR/MWh)")
    ax2.set_title("B. Per-Zone Unseen MAE Breakdown (Oct–Nov 2026)")
    ax2.set_ylim(0, float(zone_df[ZONES].to_numpy().max()) + 1.1)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.0, ncol=2)

    fig.suptitle("Figure 15: Step 9 Breaking Tree Saturation — Continuous Splines, Causal EWMA & Recursive Ridge-Stencil", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_pdf(fig, "15_adaptive_ewma_ridge_stencil_gain", assets_dir)
    return fig


def plot_step10_walkforward_and_peak_day(step10_df: pd.DataFrame, day_v2_summary: pd.DataFrame, assets_dir: Path = Path("assets")) -> plt.Figure:
    """Generate 16_walkforward_refit_and_peak_day showing full 10-step Unseen progression and Peak Day gains."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 5.2), gridspec_kw={"width_ratios": [1.4, 1.0]})
    px = np.arange(len(step10_df))
    cols1 = [PALETTE["gray"], "#A6A6A6", PALETTE["orange"], PALETTE["sky"], PALETTE["blue"], "#2B8CBE", "#41B6C4", "#1B9E77", PALETTE["green"]]
    lbl_bbox = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.88)
    bars1 = ax1.bar(px, step10_df["Unseen_MAE"], color=cols1[:len(step10_df)], edgecolor="black", linewidth=0.65, width=0.55, zorder=2)
    mak2_ref = float(step10_df.loc[step10_df["Milestone"].str.contains("A=2.0"), "Unseen_MAE"].iloc[0])
    ax1.axhline(mak2_ref, color=PALETTE["orange"], linestyle="--", linewidth=1.2, zorder=1, label=f"MAKIMA (A=2.0) = {mak2_ref:.2f}")
    for i, b in enumerate(bars1):
        v = b.get_height()
        pct2 = 100.0 * (mak2_ref - v) / mak2_ref
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.3f}\n({pct2:+.1f}%)", ha="center", va="bottom", fontsize=7.2, fontweight="bold", zorder=4, bbox=lbl_bbox)
    ax1.set_xticks(px)
    ax1.set_xticklabels(step10_df["Milestone"], fontsize=7.5, fontweight="bold")
    ax1.set_ylabel("Locked Unseen Future MAE (EUR/MWh)")
    ax1.set_title("A. Complete 10-Step Unseen Generalization Progression (% vs. A=2.0)")
    ax1.set_ylim(0, step10_df["Unseen_MAE"].max() + 1.35)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5)

    dx = np.arange(len(day_v2_summary))
    dw = 0.36
    ax2_r = ax2.twinx()
    b_ov = ax2.bar(dx - dw / 2, day_v2_summary["Overall_MAE"], dw, color=PALETTE["green"], edgecolor="black", linewidth=0.65, label="Overall MAE (Left)")
    b_p9 = ax2_r.bar(dx + dw / 2, day_v2_summary["P90_Slot_MAE"], dw, color=PALETTE["amber"], alpha=0.82, edgecolor="black", linewidth=0.65, label="P90 Slot MAE (Right)")
    for b in b_ov:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.14, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#005533")
    for b in b_p9:
        ax2_r.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.30, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#8C4A00")
    ax2.set_xticks(dx)
    ax2.set_xticklabels(day_v2_summary["Short_Label"], fontsize=7.4, fontweight="bold")
    ax2.set_ylabel("Peak Day Overall MAE (EUR/MWh)", color="#005533", fontweight="bold")
    ax2_r.set_ylabel("Peak Day P90 Slot MAE (EUR/MWh)", color="#8C4A00", fontweight="bold")
    ax2.set_ylim(0, day_v2_summary["Overall_MAE"].max() + 2.2)
    ax2_r.set_ylim(0, day_v2_summary["P90_Slot_MAE"].max() + 4.8)
    ax2.set_title("B. Peak Day 2026-11-09 Stress Test (384 Intervals)")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.8)

    fig.suptitle("Figure 16: Step 10 Walk-Forward Production Refit (Train + Verify → Unseen) & Peak-Day Audit", fontsize=12.4, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_pdf(fig, "16_walkforward_refit_and_peak_day", assets_dir)
    return fig


def plot_step11_ewma_vs_garch(step11_df: pd.DataFrame, day11_summary: pd.DataFrame, assets_dir: Path = Path("assets")) -> plt.Figure:
    """Generate 17_ewma_vs_garch_volatility_ablation comparing LightGBM under EWMA, Prior GARCH, Pooled QMLE, and Full MLE."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(19.8, 5.8), gridspec_kw={"width_ratios": [1.38, 1.05]})

    x = np.arange(len(step11_df))
    w = 0.36
    b1 = ax1.bar(x - w / 2, step11_df["Frozen_Unseen_MAE"], w, color=PALETTE["sky"], edgecolor="black", linewidth=0.65, label="Frozen Unseen (Oct–Nov)")
    b2 = ax1.bar(x + w / 2, step11_df["WF_Unseen_MAE"], w, color=PALETTE["green"], edgecolor="black", linewidth=0.65, label="Walk-Forward Unseen (Oct–Nov)")
    swap_mask = step11_df["Short_Label"].astype(str).str.contains("Swap|QMLE|MLE|GARCH\\n\\(101")
    split_x = float(np.argmax(swap_mask)) - 0.5 if np.any(swap_mask) else 4.5
    ax1.axvline(split_x, color="#555555", linestyle=":", linewidth=1.2)
    ymax_bars = max(step11_df["Frozen_Unseen_MAE"].max(), step11_df["WF_Unseen_MAE"].max())
    ax1.text((split_x - 0.5) / 2.0, ymax_bars + 0.045, "Preserves Signed EWMA Means", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#005533")
    ax1.text((split_x + 0.5 + len(step11_df) - 1) / 2.0, ymax_bars + 0.045, "Direct Swap (96f Pure Vol vs. 101f GARCH/MLE)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#992200")
    for bar1, bar2 in zip(b1, b2):
        v1, v2 = bar1.get_height(), bar2.get_height()
        ax1.text(bar1.get_x() + bar1.get_width() / 2, v1 + 0.006, f"{v1:.3f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#003E6B")
        ax1.text(bar2.get_x() + bar2.get_width() / 2, v2 + 0.006, f"{v2:.3f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#005533")
    ax1.set_xticks(x)
    ax1.set_xticklabels(step11_df["Short_Label"], fontsize=6.6, fontweight="bold")
    ax1.set_ylabel("LightGBM Unseen MAE (EUR/MWh)")
    ax1.set_title("A. Best Model (LightGBM): EWMA vs. Prior, Pooled QMLE & Full Perfect MLE")
    ymin = min(step11_df["Frozen_Unseen_MAE"].min(), step11_df["WF_Unseen_MAE"].min()) - 0.10
    ymax = max(step11_df["Frozen_Unseen_MAE"].max(), step11_df["WF_Unseen_MAE"].max()) + 0.09
    ax1.set_ylim(ymin, ymax)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.1)

    dx = np.arange(len(day11_summary))
    dw = 0.36
    ax2_r = ax2.twinx()
    b_ov = ax2.bar(dx - dw / 2, day11_summary["Overall_MAE"], dw, color=PALETTE["blue"], edgecolor="black", linewidth=0.65, label="Overall MAE (Left)")
    b_p9 = ax2_r.bar(dx + dw / 2, day11_summary["P90_Slot_MAE"], dw, color=PALETTE["amber"], alpha=0.82, edgecolor="black", linewidth=0.65, label="P90 Slot MAE (Right)")
    for b in b_ov:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.14, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#003E6B")
    for b in b_p9:
        ax2_r.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.32, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#8C4A00")
    ax2.set_xticks(dx)
    ax2.set_xticklabels(day11_summary["Short_Label"], fontsize=6.6, fontweight="bold")
    ax2.set_ylabel("Peak Day Overall MAE (EUR/MWh)", color="#003E6B", fontweight="bold")
    ax2_r.set_ylabel("Peak Day P90 Slot MAE (EUR/MWh)", color="#8C4A00", fontweight="bold")
    ax2.set_ylim(0, day11_summary["Overall_MAE"].max() + 2.2)
    ax2_r.set_ylim(0, day11_summary["P90_Slot_MAE"].max() + 4.8)
    ax2.set_title("B. Peak Day 2026-11-09 Stress Test (LightGBM Walk-Forward)")
    ax2.grid(axis="y", linestyle="--", alpha=0.3)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.8)

    fig.suptitle("Figure 17: Step 11 LightGBM Volatility Ablation — EWMA vs. Regularized GARCH, Pooled Quasi-MLE & Full Per-Series MLE", fontsize=11.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_pdf(fig, "17_ewma_vs_garch_volatility_ablation", assets_dir)
    return fig
