"""Single-pass, strictly causal (< D) feature engineering for progressive ablations and day-ahead inference."""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd

from .config import CATEGORIES, HOURS, QUARTERS, TRAIN_END, ZONES

LAG_DAYS = (1, 2, 3, 7, 14)
ROLL_WINDOWS = (3, 7, 14)
SLOPE_WINDOW = 28
SLOPE_MIN_OBS = 7
SLOPE_RIDGE = 1.0
EPS = 1e-5

# 22 low-gain, static indicator, single-year calendar trap, fragile boundary, and stale 14d lag features pruned in Step 6
PRUNED_EXCLUSIONS = {
    "is_first_hour", "is_last_hour", "is_nonpositive_price",
    "is_daytime", "is_morning_ramp", "is_solar_peak", "is_evening_peak",
    "prev_day_tail_available", "history_days_available",
    "week_of_year", "day_of_year", "doy_sin", "doy_cos", "dow_sin", "dow_cos",
    "prev_day_last_qh_price", "prev_day_last_qh_spread", "prev_day_last_qh_gap",
    "spread_lag_14d", "spread_roll14d_mean", "spread_roll14d_median", "spread_roll14d_std",
}


def apply_categories(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply consistent categorical dtypes across train, verification, unseen, and cold-start inference frames."""
    out = frame.copy()
    for col, cats in CATEGORIES.items():
        if col in out.columns:
            if col == "market_id":
                vals = out[col].astype(str)
                valid_cats = list(cats) + [z for z in vals.unique() if z not in cats]
                out[col] = pd.Categorical(vals, categories=valid_cats)
            else:
                out[col] = pd.Categorical(out[col].astype("int64"), categories=cats)
    return out


def _shift_rows(arr: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(arr, np.nan)
    if k < arr.shape[0]:
        out[k:] = arr[: arr.shape[0] - k]
    return out


def _lag_stack(arr: np.ndarray, ks) -> np.ndarray:
    return np.stack([_shift_rows(arr, k) for k in ks])


def _rolling_centered_causal(ext_26: np.ndarray, half_w: int) -> np.ndarray:
    """Centered rolling mean over hours 1..24 bridging into D-1 hours 23-24 without using D+1."""
    out = np.empty((ext_26.shape[0], 24), dtype="float64")
    for h_idx in range(24):
        pos = h_idx + 2
        win = ext_26[:, max(0, pos - half_w) : min(26, pos + half_w + 1)]
        cnt = np.sum(~np.isnan(win), axis=1)
        out[:, h_idx] = np.where(cnt > 0, np.nansum(win, axis=1) / np.maximum(cnt, 1), np.nan)
    return out


def _build_hourly_grid_features(
    hourly_df: pd.DataFrame, zones: list[str] = ZONES, include_pruned_traps: bool = True
) -> pd.DataFrame:
    """Compute hourly curve geometry, midnight-bridged intraday TS trends, and cross-zone congestion features."""
    h_clean = hourly_df[["delivery_date", "market_id", "hour_index", "hourly_price_eur_mwh"]].drop_duplicates(
        ["delivery_date", "market_id", "hour_index"]
    )
    w = (
        h_clean.pivot(index=["delivery_date", "market_id"], columns="hour_index", values="hourly_price_eur_mwh")
        .reindex(columns=HOURS)
        .sort_index()
    )
    prev_idx = pd.MultiIndex.from_arrays([w.index.get_level_values(0) - pd.Timedelta(days=1), w.index.get_level_values(1)])
    tail = w[[23, 24]].reindex(prev_idx).to_numpy("float64")
    H = w.to_numpy("float64")
    n = len(w)

    ext_26 = np.concatenate([tail, H], axis=1)
    ext = np.concatenate([ext_26, np.full((n, 2), np.nan)], axis=1)
    h_m2, h_m1, h_p1, h_p2 = ext[:, 0:24], ext[:, 1:25], ext[:, 3:27], ext[:, 4:28]

    diff_prev_1h, diff_next_1h = H - h_m1, h_p1 - H
    central = 0.5 * (h_p1 - h_m1)
    slope = np.where(np.isnan(central), np.where(np.isnan(diff_next_1h), diff_prev_1h, diff_next_1h), central)

    d_mean = H.mean(axis=1, keepdims=True)
    d_std = H.std(axis=1, ddof=0, keepdims=True)
    d_min, d_max = H.min(axis=1, keepdims=True), H.max(axis=1, keepdims=True)
    d_skew = w.skew(axis=1).to_numpy("float64")[:, None]
    ones = np.ones((1, 24))
    t3, t5 = _rolling_centered_causal(ext_26, 1), _rolling_centered_causal(ext_26, 2)

    geo = pd.DataFrame({
        "delivery_date": np.repeat(w.index.get_level_values(0), 24),
        "market_id": np.repeat(w.index.get_level_values(1), 24),
        "hour_index": np.tile(HOURS, n),
        "hourly_price_eur_mwh": H.ravel(),
        "diff_prev_1h": diff_prev_1h.ravel(),
        "diff_prev_2h": (H - h_m2).ravel(),
        "diff_next_1h": diff_next_1h.ravel(),
        "diff_next_2h": (h_p2 - H).ravel(),
        "slope_centered": slope.ravel(),
        "curvature_1h": (h_p1 - 2.0 * H + h_m1).ravel(),
        "daily_mean": (d_mean * ones).ravel(),
        "daily_std": (d_std * ones).ravel(),
        "daily_min": (d_min * ones).ravel(),
        "daily_max": (d_max * ones).ravel(),
        "daily_skew": (d_skew * ones).ravel(),
        "daily_range": ((d_max - d_min) * ones).ravel(),
        "h_minus_daily_mean": (H - d_mean).ravel(),
        "h_minmax_pos": ((H - d_min) / (d_max - d_min + EPS)).ravel(),
        "h_zscore": ((H - d_mean) / (d_std + EPS)).ravel(),
        "decomp_hourly_trend_3h": t3.ravel(),
        "decomp_hourly_trend_5h": t5.ravel(),
        "decomp_hourly_resid_3h": (H - t3).ravel(),
        "decomp_hourly_resid_5h": (H - t5).ravel(),
        "decomp_hourly_trend_ratio": (H / (np.abs(t3) + 1e-4)).ravel(),
    })
    if include_pruned_traps:
        geo["is_first_hour"] = (np.tile(HOURS, n) == 1).astype("int8")
        geo["is_last_hour"] = (np.tile(HOURS, n) == 24).astype("int8")
        geo["prev_day_tail_available"] = np.repeat(~np.isnan(tail[:, 1]), 24).astype("int8")
        geo["is_nonpositive_price"] = (H <= 0).ravel().astype("int8")

    # Causal calendar-grid 7-day daily_mean trend (< D only)
    dm = geo[["delivery_date", "market_id", "daily_mean"]].drop_duplicates(["delivery_date", "market_id"])
    dm_piv = dm.pivot(index="delivery_date", columns="market_id", values="daily_mean")
    all_dates = pd.date_range(dm_piv.index.min(), dm_piv.index.max(), freq="D")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        trend_7d = np.nanmean(_lag_stack(dm_piv.reindex(all_dates).to_numpy("float64"), range(1, 8)), axis=0)
    dm["decomp_multiday_price_trend_7d"] = trend_7d[
        all_dates.get_indexer(pd.DatetimeIndex(dm["delivery_date"])),
        dm_piv.columns.get_indexer(dm["market_id"]),
    ]
    dm["decomp_multiday_price_resid"] = dm["daily_mean"] - dm["decomp_multiday_price_trend_7d"]
    geo = geo.merge(
        dm[["delivery_date", "market_id", "decomp_multiday_price_trend_7d", "decomp_multiday_price_resid"]],
        on=["delivery_date", "market_id"],
        how="left",
    )

    # Cross-zone system summary & congestion features
    piv = geo.pivot(index=["delivery_date", "hour_index"], columns="market_id", values="hourly_price_eur_mwh")
    ref_zones = [z for z in zones if z in piv.columns]
    sys_vals = piv[ref_zones].to_numpy("float64")
    sys_df = pd.DataFrame({
        "delivery_date": piv.index.get_level_values(0),
        "hour_index": piv.index.get_level_values(1),
        "sys_mean_hourly": np.nanmean(sys_vals, axis=1),
        "sys_std_hourly": np.nanstd(sys_vals, axis=1, ddof=0),
        "cong_system_bandwidth": np.nanmax(sys_vals, axis=1) - np.nanmin(sys_vals, axis=1),
        "cong_system_median": np.nanmedian(sys_vals, axis=1),
        "_h_min": np.nanmin(sys_vals, axis=1),
        "_h_max": np.nanmax(sys_vals, axis=1),
    })
    for z in ref_zones:
        sys_df[f"_ref_{z}"] = piv[z].to_numpy("float64")

    slope_stats = (
        geo[geo["market_id"].isin(ref_zones)]
        .groupby(["delivery_date", "hour_index"], sort=False)["slope_centered"]
        .agg(sys_mean_slope="mean", sys_std_slope=lambda s: float(np.std(s, ddof=0)))
        .reset_index()
    )
    geo = geo.merge(sys_df, on=["delivery_date", "hour_index"], how="left").merge(
        slope_stats, on=["delivery_date", "hour_index"], how="left"
    )

    hz = geo["hourly_price_eur_mwh"].to_numpy("float64")
    geo["h_spread_vs_system"] = hz - geo["sys_mean_hourly"].to_numpy("float64")
    geo["slope_spread_vs_system"] = geo["slope_centered"] - geo["sys_mean_slope"]
    geo["cong_spread_zscore"] = geo["h_spread_vs_system"] / (geo["sys_std_hourly"].to_numpy("float64") + 1e-4)
    geo["cong_pos_ratio"] = (hz - geo["_h_min"].to_numpy("float64")) / (geo["cong_system_bandwidth"].to_numpy("float64") + 1e-4)
    geo["cong_spread_vs_median"] = hz - geo["cong_system_median"].to_numpy("float64")
    geo["cong_spread_to_cheapest"] = hz - geo["_h_min"].to_numpy("float64")
    geo["cong_spread_to_highest"] = hz - geo["_h_max"].to_numpy("float64")
    for z in zones:
        col_z = z.replace("-", "_")
        ref_col = f"_ref_{z}"
        geo[f"cong_spread_to_{col_z}"] = (
            np.where(geo["market_id"] == z, 0.0, hz - geo[ref_col].to_numpy("float64"))
            if ref_col in geo.columns
            else np.nan
        )

    # Fixed congestion gradient & curvature (midnight-bridged on prev, causal on next)
    sp_piv = geo.pivot(index=["delivery_date", "market_id"], columns="hour_index", values="h_spread_vs_system").reindex(columns=HOURS).sort_index()
    bw_piv = geo.pivot(index=["delivery_date", "market_id"], columns="hour_index", values="cong_system_bandwidth").reindex(columns=HOURS).sort_index()
    sp_prev_idx = pd.MultiIndex.from_arrays([sp_piv.index.get_level_values(0) - pd.Timedelta(days=1), sp_piv.index.get_level_values(1)])
    SP, BW = sp_piv.to_numpy("float64"), bw_piv.to_numpy("float64")
    sp_ext = np.concatenate([sp_piv[[24]].reindex(sp_prev_idx).to_numpy("float64"), SP, np.full((len(SP), 1), np.nan)], axis=1)
    bw_ext = np.concatenate([bw_piv[[24]].reindex(sp_prev_idx).to_numpy("float64"), BW], axis=1)

    cong_prev, cong_next = SP - sp_ext[:, 0:24], sp_ext[:, 2:26] - SP
    r_sp = sp_piv.index.get_indexer(pd.MultiIndex.from_arrays([geo["delivery_date"], geo["market_id"]]))
    c_sp = geo["hour_index"].to_numpy("int64") - 1
    geo["cong_spread_grad_prev"] = cong_prev[r_sp, c_sp]
    geo["cong_spread_grad_next"] = cong_next[r_sp, c_sp]
    geo["cong_bandwidth_grad_prev"] = (BW - bw_ext[:, 0:24])[r_sp, c_sp]
    geo["cong_spread_curvature"] = (cong_next - cong_prev)[r_sp, c_sp]

    return geo.drop(columns=["_h_min", "_h_max"] + [f"_ref_{z}" for z in ref_zones])


def _add_calendar_and_quarter_interactions(rows: pd.DataFrame, include_pruned_traps: bool = True) -> pd.DataFrame:
    d, h, q = rows["delivery_date"], rows["hour_index"], rows["quarter_index"]
    dow, doy = d.dt.day_of_week, d.dt.day_of_year
    rows["day_of_week"] = dow
    rows["month"] = d.dt.month
    rows["is_weekend"] = (dow >= 5).astype("int8")
    rows["quarter_of_day"] = (h - 1) * 4 + q
    for name, val, per in [("hour", h - 1, 24.0), ("quarter", q - 1, 4.0)]:
        ang = 2.0 * np.pi * val / per
        rows[f"{name}_sin"] = np.sin(ang)
        rows[f"{name}_cos"] = np.cos(ang)

    if include_pruned_traps:
        rows["day_of_year"] = doy
        rows["week_of_year"] = d.dt.isocalendar().week.astype("int64").to_numpy()
        rows["is_daytime"] = h.between(7, 20).astype("int8")
        rows["is_morning_ramp"] = h.between(6, 10).astype("int8")
        rows["is_solar_peak"] = h.between(11, 15).astype("int8")
        rows["is_evening_peak"] = h.between(17, 21).astype("int8")
        for name, val, per in [("dow", dow, 7.0), ("doy", doy - 1, 365.25)]:
            ang = 2.0 * np.pi * val / per
            rows[f"{name}_sin"] = np.sin(ang)
            rows[f"{name}_cos"] = np.cos(ang)

    rows["q_centered"] = q - 2.5
    rows["linear_interp_proxy"] = rows["q_centered"] / 4.0 * rows["slope_centered"]
    rows["q_x_diff_prev_1h"] = rows["q_centered"] * rows["diff_prev_1h"]
    rows["q_x_diff_next_1h"] = rows["q_centered"] * rows["diff_next_1h"]
    return rows


def _add_causal_15m_history(
    rows: pd.DataFrame,
    hist_15m: pd.DataFrame,
    seasonal_prior: pd.DataFrame,
    include_pruned_traps: bool = True,
) -> pd.DataFrame:
    """Attach strictly < D 15-min spread lags, rolling stats, 28d slope response, and train seasonal shape."""
    hist = hist_15m.copy()
    if "hourly_price_eur_mwh" not in hist.columns:
        h_ref = (
            hist.groupby(["delivery_date", "market_id", "hour_index"], as_index=False)["price_eur_mwh"]
            .mean()
            .rename(columns={"price_eur_mwh": "hourly_price_eur_mwh"})
        )
        hist = hist.merge(h_ref, on=["delivery_date", "market_id", "hour_index"], how="left")
    if "target_spread" not in hist.columns:
        hist["target_spread"] = hist["price_eur_mwh"] - hist["hourly_price_eur_mwh"]
    if "slope_centered" not in hist.columns:
        h_hist = hist[["delivery_date", "market_id", "hour_index", "hourly_price_eur_mwh"]].drop_duplicates()
        w = h_hist.pivot(index=["delivery_date", "market_id"], columns="hour_index", values="hourly_price_eur_mwh").reindex(columns=HOURS).sort_index()
        prev_idx = pd.MultiIndex.from_arrays([w.index.get_level_values(0) - pd.Timedelta(days=1), w.index.get_level_values(1)])
        tail = w[[23, 24]].reindex(prev_idx).to_numpy("float64")
        H = w.to_numpy("float64")
        ext = np.concatenate([tail, H, np.full((len(w), 2), np.nan)], axis=1)
        h_m1, h_p1 = ext[:, 1:25], ext[:, 3:27]
        central = 0.5 * (h_p1 - h_m1)
        slope = np.where(np.isnan(central), np.where(np.isnan(h_p1 - H), H - h_m1, h_p1 - H), central)
        r_s = w.index.get_indexer(pd.MultiIndex.from_arrays([hist["delivery_date"], hist["market_id"]]))
        c_s = hist["hour_index"].to_numpy("int64") - 1
        hist["slope_centered"] = slope[r_s, c_s]

    all_dates = pd.DatetimeIndex(sorted(set(rows["delivery_date"].unique()).union(set(hist["delivery_date"].unique()))))
    grid = pd.date_range(all_dates[0], all_dates[-1], freq="D")
    all_zones = sorted(set(ZONES).union(set(rows["market_id"].astype(str).unique())))
    cols = pd.MultiIndex.from_product([all_zones, HOURS, QUARTERS], names=["market_id", "hour_index", "quarter_index"])

    def grid_matrix(src: pd.DataFrame, col: str) -> np.ndarray:
        return (
            src.pivot(index="delivery_date", columns=["market_id", "hour_index", "quarter_index"], values=col)
            .reindex(index=grid, columns=cols)
            .to_numpy("float64")
        )

    spread_m = grid_matrix(hist, "target_spread")
    price_m = grid_matrix(hist, "price_eur_mwh")
    slope_m = grid_matrix(hist, "slope_centered")

    active_lags = LAG_DAYS if include_pruned_traps else (1, 2, 3, 7)
    active_rolls = ROLL_WINDOWS if include_pruned_traps else (3, 7)
    feats_hist = {f"spread_lag_{k}d": _shift_rows(spread_m, k) for k in active_lags}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for wd in active_rolls:
            st = _lag_stack(spread_m, range(1, wd + 1))
            n_obs = np.sum(~np.isnan(st), axis=0)
            feats_hist[f"spread_roll{wd}d_mean"] = np.nanmean(st, axis=0)
            feats_hist[f"spread_roll{wd}d_median"] = np.nanmedian(st, axis=0)
            feats_hist[f"spread_roll{wd}d_std"] = np.where(n_obs >= 2, np.nanstd(st, axis=0, ddof=1), np.nan)
        roll14_std_mat = np.nanstd(_lag_stack(spread_m, range(1, 15)), axis=0, ddof=1)
        feats_hist["spread_dow4_mean"] = np.nanmean(_lag_stack(spread_m, [7, 14, 21, 28]), axis=0)

        yl = _lag_stack(spread_m, range(1, SLOPE_WINDOW + 1))
        xl = _lag_stack(slope_m, range(1, SLOPE_WINDOW + 1))
        val_m = ~np.isnan(yl) & ~np.isnan(xl)
        nn = val_m.sum(axis=0)
        xm = np.where(val_m, xl, 0.0).sum(axis=0) / np.maximum(nn, 1)
        ym = np.where(val_m, yl, 0.0).sum(axis=0) / np.maximum(nn, 1)
        dx, dy = np.where(val_m, xl - xm, 0.0), np.where(val_m, yl - ym, 0.0)
        beta = np.where(nn >= SLOPE_MIN_OBS, (dx * dy).sum(axis=0) / np.maximum(nn, 1) / ((dx * dx).sum(axis=0) / np.maximum(nn, 1) + SLOPE_RIDGE), np.nan)
        alpha = np.where(nn >= SLOPE_MIN_OBS, ym - beta * xm, np.nan)
        feats_hist["slope_beta_28d"], feats_hist["slope_alpha_28d"] = beta, alpha

    rpos = grid.get_indexer(pd.DatetimeIndex(rows["delivery_date"]))
    cpos = cols.get_indexer(pd.MultiIndex.from_arrays([rows["market_id"].astype(str), rows["hour_index"], rows["quarter_index"]]))
    for fn, mat in feats_hist.items():
        rows[fn] = mat[rpos, cpos]
    rows["slope_response_pred"] = rows["slope_alpha_28d"] + rows["slope_beta_28d"] * rows["slope_centered"]

    if include_pruned_traps:
        last_col = cols.get_indexer(
            pd.MultiIndex.from_arrays([rows["market_id"].astype(str), np.full(len(rows), 24), np.full(len(rows), 4)])
        )
        fh = rows["hour_index"].to_numpy() == 1
        rows["prev_day_last_qh_price"] = np.where(fh, _shift_rows(price_m, 1)[rpos, last_col], np.nan)
        rows["prev_day_last_qh_spread"] = np.where(fh, _shift_rows(spread_m, 1)[rpos, last_col], np.nan)
        rows["prev_day_last_qh_gap"] = rows["prev_day_last_qh_price"] - rows["hourly_price_eur_mwh"]

        hist_dates = np.sort(hist["delivery_date"].unique())
        rows["history_days_available"] = np.searchsorted(hist_dates, rows["delivery_date"].to_numpy(), side="left")

    rows = rows.merge(seasonal_prior, on=["market_id", "hour_index", "quarter_index"], how="left")
    h_s_mean = rows.groupby(["delivery_date", "market_id", "hour_index"], observed=False)["decomp_spread_seasonal_mean"].transform("mean")
    rows["decomp_spread_intrahour_shape"] = rows["decomp_spread_seasonal_mean"] - h_s_mean
    rows["decomp_spread_lag1_deseason"] = rows["spread_lag_1d"] - rows["decomp_spread_seasonal_mean"]
    rows["decomp_spread_lag1_detrend"] = rows["spread_lag_1d"] - rows["spread_roll7d_mean"]
    rows["decomp_spread_vol_ratio"] = rows["spread_roll7d_std"] / (roll14_std_mat[rpos, cpos] + 1e-4)
    return rows


def fit_seasonal_prior(train_df: pd.DataFrame) -> pd.DataFrame:
    """Fit expected intra-hour spread shape strictly on training rows."""
    return (
        train_df.groupby(["market_id", "hour_index", "quarter_index"], observed=False)["target_spread"]
        .agg(decomp_spread_seasonal_mean="mean", decomp_spread_seasonal_median="median")
        .reset_index()
    )


def get_feature_sets(columns: list[str]) -> dict[str, list[str]]:
    """Derive clean, non-overlapping feature subsets for each experimental stage."""
    non_features = {"timestamp_utc", "delivery_date", "price_eur_mwh", "target_spread", "split"}
    all_cols = [c for c in columns if c not in non_features]

    decomp_cols = [c for c in all_cols if c.startswith("decomp_")]
    cong_cols = [c for c in all_cols if c.startswith("cong_")]
    base_cols = [c for c in all_cols if c not in set(decomp_cols) and c not in set(cong_cols)]
    pruned_cols = [c for c in base_cols if c not in PRUNED_EXCLUSIONS]
    decomp_set = pruned_cols + decomp_cols
    cong_set = decomp_set + cong_cols

    lag_or_zone_cols = {
        "market_id",
        "decomp_spread_seasonal_mean", "decomp_spread_seasonal_median", "decomp_spread_intrahour_shape",
        "decomp_spread_lag1_deseason", "decomp_spread_lag1_detrend", "decomp_spread_vol_ratio",
        "slope_beta_28d", "slope_alpha_28d", "slope_response_pred", "spread_dow4_mean",
    } | {
        c for c in cong_set
        if c.startswith(("spread_lag_", "spread_roll", "cong_spread_to_DE", "cong_spread_to_AT", "cong_spread_to_IT", "cong_spread_to_FR"))
    }
    cold_start_cols = [c for c in cong_set if c not in lag_or_zone_cols]

    return {
        "base": base_cols,
        "pruned": pruned_cols,
        "decomp": decomp_set,
        "congestion": cong_set,
        "cold_start": cold_start_cols,
    }


def build_all_features(
    raw_df: pd.DataFrame,
    train_end: pd.Timestamp = TRAIN_END,
    zones: list[str] = ZONES,
    include_pruned_traps: bool = True,
) -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame]:
    """Build single-pass causal features across train/verify/unseen.

    Note: `"congestion"` (79 features) and `"cold_start"` (54 zone-agnostic features) are the clean
    production feature sets; set `include_pruned_traps=False` in production to skip the 22 ablation-only columns.
    """
    sub = raw_df.sort_values(["delivery_date", "market_id", "hour_index", "quarter_index"], ignore_index=True).copy()
    sub["delivery_date"] = pd.to_datetime(sub["delivery_date"]).dt.normalize()

    hourly_ref = (
        sub.groupby(["delivery_date", "market_id", "hour_index"], as_index=False)["price_eur_mwh"]
        .mean()
        .rename(columns={"price_eur_mwh": "hourly_price_eur_mwh"})
    )
    if "hourly_price_eur_mwh" in sub.columns:
        sub = sub.drop(columns=["hourly_price_eur_mwh"])
    sub = sub.merge(hourly_ref, on=["delivery_date", "market_id", "hour_index"], how="left")
    sub["target_spread"] = sub["price_eur_mwh"] - sub["hourly_price_eur_mwh"]

    geo = _build_hourly_grid_features(hourly_ref, zones=zones, include_pruned_traps=include_pruned_traps)
    rows = sub.drop(columns=["hourly_price_eur_mwh"]).merge(geo, on=["delivery_date", "market_id", "hour_index"], how="left")
    rows = _add_calendar_and_quarter_interactions(rows, include_pruned_traps=include_pruned_traps)

    seasonal_prior = fit_seasonal_prior(rows[rows["delivery_date"] <= train_end])
    rows = _add_causal_15m_history(rows, hist_15m=rows, seasonal_prior=seasonal_prior, include_pruned_traps=include_pruned_traps)

    rows = apply_categories(rows.sort_values(["delivery_date", "market_id", "hour_index", "quarter_index"], ignore_index=True))
    return rows, get_feature_sets(list(rows.columns)), seasonal_prior


def build_inference_features(
    target_hourly_df: pd.DataFrame,
    history_15m_df: pd.DataFrame,
    seasonal_prior: pd.DataFrame,
    zones: list[str] = ZONES,
    include_pruned_traps: bool = True,
    include_adaptive: bool = False,
    exclude_zone: str | None = None,
    fit_garch_qmle: bool = False,
) -> pd.DataFrame:
    """Build leak-free features for day-ahead hourly schedules without requiring day-D 15-min ground truth."""
    target_h = target_hourly_df[["delivery_date", "market_id", "hour_index", "hourly_price_eur_mwh"]].copy()
    target_h["delivery_date"] = pd.to_datetime(target_h["delivery_date"]).dt.normalize()

    hist = history_15m_df.copy()
    hist["delivery_date"] = pd.to_datetime(hist["delivery_date"]).dt.normalize()
    min_target_date = target_h["delivery_date"].min()
    hist = hist[hist["delivery_date"] < min_target_date].copy()

    hist_h = (
        hist.groupby(["delivery_date", "market_id", "hour_index"], as_index=False)["price_eur_mwh"]
        .mean()
        .rename(columns={"price_eur_mwh": "hourly_price_eur_mwh"})
    )
    geo = _build_hourly_grid_features(
        pd.concat([hist_h, target_h], ignore_index=True), zones=zones, include_pruned_traps=include_pruned_traps
    )
    geo_target = geo[geo["delivery_date"] >= min_target_date].copy()
    target_rows = geo_target.merge(pd.DataFrame({"quarter_index": QUARTERS}), how="cross")

    if include_adaptive:
        geo_hist = geo[geo["delivery_date"] < min_target_date].copy()
        hist_sub = hist[["delivery_date", "market_id", "hour_index", "quarter_index", "price_eur_mwh"]].copy()
        hist_rows = hist_sub.merge(geo_hist, on=["delivery_date", "market_id", "hour_index"], how="left")
        hist_rows["target_spread"] = hist_rows["price_eur_mwh"] - hist_rows["hourly_price_eur_mwh"]
        target_rows["price_eur_mwh"] = target_rows["hourly_price_eur_mwh"]
        target_rows["target_spread"] = np.nan
        rows = pd.concat([hist_rows, target_rows], ignore_index=True)
    else:
        rows = target_rows

    rows = _add_calendar_and_quarter_interactions(rows, include_pruned_traps=include_pruned_traps)
    rows = _add_causal_15m_history(rows, hist_15m=hist, seasonal_prior=seasonal_prior, include_pruned_traps=include_pruned_traps)
    rows = apply_categories(rows.sort_values(["delivery_date", "market_id", "hour_index", "quarter_index"], ignore_index=True))

    if include_adaptive:
        rows, _ = add_adaptive_and_coupled_features(
            rows, zones=zones, exclude_zone=exclude_zone, fit_garch_qmle=fit_garch_qmle
        )
        rows = rows[rows["delivery_date"] >= min_target_date].reset_index(drop=True)
    return rows


def build_swiss_showcase_hourly(
    raw_df: pd.DataFrame,
    target_date: str | pd.Timestamp = "2026-11-09",
    try_live_api: bool = False,
) -> tuple[pd.DataFrame, str]:
    """Build a 24-hour Swiss (CH) schedule alongside its 4 coupled neighbors for zero-shot 15-min reconstruction.

    Uses live Energy-Charts CH hourly prices when `try_live_api=True` and online, or derives an
    Alpine hydro-weighted neighbor-coupled schedule offline so tests and notebooks stay deterministic.
    """
    import requests
    from .config import MARKET_TZ

    t_date = pd.Timestamp(target_date).normalize()
    prev_date = t_date - pd.Timedelta(days=1)
    work = raw_df.copy()
    work["delivery_date"] = pd.to_datetime(work["delivery_date"]).dt.normalize()
    nbr_sub = work[work["delivery_date"].isin([prev_date, t_date])]
    nbr_h = (
        nbr_sub.groupby(["delivery_date", "market_id", "hour_index"], as_index=False)["price_eur_mwh"]
        .mean()
        .rename(columns={"price_eur_mwh": "hourly_price_eur_mwh"})
    )

    ch_source = "Alpine cross-border coupled proxy (0.30 AT + 0.30 IT-North + 0.25 FR + 0.15 DE-LU)"
    ch_frames = []
    if try_live_api:
        try:
            d0, d1 = prev_date.strftime("%Y-%m-%d"), t_date.strftime("%Y-%m-%d")
            resp = requests.get(f"https://api.energy-charts.info/price?bzn=CH&start={d0}&end={d1}", timeout=8)
            if resp.status_code == 200:
                payload = resp.json()
                ts_local = pd.to_datetime(payload["unix_seconds"], unit="s", utc=True).tz_convert(MARKET_TZ)
                ch_live = pd.DataFrame({
                    "delivery_date": pd.to_datetime(ts_local.strftime("%Y-%m-%d")).normalize(),
                    "market_id": "CH",
                    "hour_index": ts_local.hour + 1,
                    "hourly_price_eur_mwh": payload["price"],
                })
                if len(ch_live[ch_live["delivery_date"] == t_date]) == 24:
                    ch_frames.append(ch_live[ch_live["delivery_date"].isin([prev_date, t_date])])
                    ch_source = "Official ENTSO-E / Energy-Charts hourly PT60M feed (CH)"
        except Exception:
            pass

    if not ch_frames:
        piv = nbr_h.pivot(index=["delivery_date", "hour_index"], columns="market_id", values="hourly_price_eur_mwh").reset_index()
        ch_vals = 0.30 * piv["AT"] + 0.30 * piv["IT-North"] + 0.25 * piv["FR"] + 0.15 * piv["DE-LU"]
        ch_frames.append(pd.DataFrame({
            "delivery_date": piv["delivery_date"],
            "market_id": "CH",
            "hour_index": piv["hour_index"],
            "hourly_price_eur_mwh": ch_vals.to_numpy("float64"),
        }))

    combined = pd.concat([nbr_h, *ch_frames], ignore_index=True).sort_values(["delivery_date", "market_id", "hour_index"], ignore_index=True)
    return combined, ch_source


def _unit_makima_spread(frame: pd.DataFrame) -> np.ndarray:
    """Compute unit-amplitude (A=1.0) MAKIMA intra-hour spline residual directly from hourly prices."""
    from scipy.interpolate import Akima1DInterpolator

    hourly = frame[["delivery_date", "market_id", "hour_index", "hourly_price_eur_mwh"]].copy()
    hourly["market_id"] = hourly["market_id"].astype(str)
    hourly = hourly.drop_duplicates(["delivery_date", "market_id", "hour_index"])
    wide = (
        hourly.pivot(index=["delivery_date", "market_id"], columns="hour_index", values="hourly_price_eur_mwh")
        .reindex(columns=HOURS)
        .sort_index()
    )
    vals = wide.to_numpy(dtype="float64", copy=True)
    x = np.arange(24, dtype="float64") + 0.5
    qx = np.arange(96, dtype="float64") / 4.0 + 0.125
    sampled = Akima1DInterpolator(x, vals, axis=1, method="makima", extrapolate=True)(qx).reshape(-1, 24, 4)
    resid = (sampled - sampled.mean(axis=-1, keepdims=True)).reshape(-1, 96)
    row_idx = wide.index.get_indexer(pd.MultiIndex.from_arrays([frame["delivery_date"], frame["market_id"].astype(str)]))
    col_idx = (frame["hour_index"].to_numpy() - 1) * 4 + (frame["quarter_index"].to_numpy() - 1)
    return resid[row_idx, col_idx]


def add_adaptive_and_coupled_features(
    full_df: pd.DataFrame,
    zones: list[str] = ZONES,
    exclude_zone: str | None = None,
    prior_slope: float = 1.45,
    stencil_halflife: float = 21.0,
    fit_garch_qmle: bool = False,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Augment causal features with continuous MAKIMA spline basis, causal <D EWMA residuals,
    recursive EWMA Ridge-Stencil predictions, and inverse-spread cross-border neighbor transfer.
    """
    out = full_df.copy()
    out["delivery_date"] = pd.to_datetime(out["delivery_date"]).dt.normalize()
    out["_mkt_str"] = out["market_id"].astype(str)
    m1 = _unit_makima_spread(out)
    out["makima_unit"] = m1
    out["makima_15x"] = 1.5 * m1
    out["makima_2x"] = 2.0 * m1

    raw_target = out["target_spread"].to_numpy("float64", copy=True) if "target_spread" in out.columns else np.full(len(out), np.nan)
    is_excl = (out["_mkt_str"] == str(exclude_zone)).to_numpy() if exclude_zone is not None else np.zeros(len(out), dtype=bool)
    out["_hist_target"] = np.where(is_excl, np.nan, raw_target)
    out["_res14"] = out["_hist_target"] - float(prior_slope) * m1

    cal_grid = pd.date_range(out["delivery_date"].min(), out["delivery_date"].max(), freq="D")
    piv_y = out.pivot(index="delivery_date", columns=["_mkt_str", "hour_index", "quarter_index"], values="_hist_target").reindex(cal_grid)
    piv_res = out.pivot(index="delivery_date", columns=["_mkt_str", "hour_index", "quarter_index"], values="_res14").reindex(cal_grid)
    piv_m = out.pivot(index="delivery_date", columns=["_mkt_str", "hour_index", "quarter_index"], values="makima_unit").reindex(cal_grid)
    piv_p = out.pivot(index="delivery_date", columns=["_mkt_str", "hour_index", "quarter_index"], values="diff_prev_1h").reindex(cal_grid)
    piv_n = out.pivot(index="delivery_date", columns=["_mkt_str", "hour_index", "quarter_index"], values="diff_next_1h").reindex(cal_grid)

    r_i = cal_grid.get_indexer(out["delivery_date"])
    c_i = piv_y.columns.get_indexer(pd.MultiIndex.from_arrays([out["_mkt_str"], out["hour_index"], out["quarter_index"]]))

    for hl in (7, 14, 28):
        ewm_r = piv_res.shift(1).ewm(halflife=hl, min_periods=2, ignore_na=False).mean().to_numpy("float64", copy=True)
        out[f"ewm_res_{hl}d"] = np.nan_to_num(ewm_r[r_i, c_i], nan=0.0)
        ewm_y = piv_y.shift(1).ewm(halflife=hl, min_periods=2, ignore_na=False).mean().to_numpy("float64", copy=True)
        out[f"ewm_spread_{hl}d"] = np.nan_to_num(ewm_y[r_i, c_i], nan=0.0)

    out["adaptive_makima_ewm14"] = float(prior_slope) * m1 + out["ewm_res_14d"]
    out["adaptive_makima_ewm7"] = float(prior_slope) * m1 + out["ewm_res_7d"]

    Y_mat = piv_y.to_numpy("float64", copy=True)
    M_mat = np.nan_to_num(piv_m.to_numpy("float64", copy=True), nan=0.0)
    P_mat = np.nan_to_num(piv_p.to_numpy("float64", copy=True), nan=0.0)
    N_mat = np.nan_to_num(piv_n.to_numpy("float64", copy=True), nan=0.0)
    T, K = Y_mat.shape
    lam = 0.5 ** (1.0 / float(stencil_halflife))
    X_t = np.stack([np.ones((T, K), dtype="float64"), M_mat, P_mat, N_mat], axis=-1)
    reg0 = np.diag([2.0, 35.0, 35.0, 35.0])
    prior_xy = reg0 @ np.array([0.0, float(prior_slope), 0.0, 0.0])
    S_xx = np.repeat(reg0[None, :, :], K, axis=0)
    S_xy = np.repeat(prior_xy[None, :], K, axis=0)
    preds_stencil = np.zeros((T, K), dtype="float64")
    for t in range(T):
        xt = X_t[t]
        beta_t = np.linalg.solve(S_xx, S_xy[..., None])[..., 0]
        preds_stencil[t] = np.sum(xt * beta_t, axis=-1)
        yt = Y_mat[t]
        valid = ~np.isnan(yt)
        if np.any(valid):
            xv = xt[valid]
            yv = yt[valid]
            S_xx[valid] = lam * S_xx[valid] + (xv[:, :, None] * xv[:, None, :]) + (1.0 - lam) * reg0[None, :, :]
            S_xy[valid] = lam * S_xy[valid] + xv * yv[:, None] + (1.0 - lam) * prior_xy[None, :]
    out["causal_ridge_stencil_pred"] = preds_stencil[r_i, c_i]

    # Cross-border inverse price-spread neighbor projection (strictly k != z and k != exclude_zone)
    hist_impute_cols = [
        c for c in (
            "spread_lag_1d", "spread_lag_2d", "spread_lag_3d", "spread_lag_7d",
            "spread_roll3d_mean", "spread_roll3d_median", "spread_roll3d_std",
            "spread_roll7d_mean", "spread_roll7d_median", "spread_roll7d_std",
            "spread_dow4_mean", "slope_beta_28d", "slope_alpha_28d",
            "decomp_spread_seasonal_mean", "decomp_spread_seasonal_median", "decomp_spread_intrahour_shape",
            "decomp_spread_lag1_deseason", "decomp_spread_lag1_detrend", "decomp_spread_vol_ratio",
            "ewm_res_7d", "ewm_res_14d", "ewm_res_28d",
            "ewm_spread_7d", "ewm_spread_14d", "ewm_spread_28d",
            "causal_ridge_stencil_pred",
        ) if c in out.columns
    ]
    geom_nbr_cols = ["slope_centered", "curvature_1h", "makima_unit"]
    sdac_cols = ["target_spread"] if "target_spread" in out.columns else []
    proj_cols = hist_impute_cols + geom_nbr_cols + sdac_cols

    key_cols = ["delivery_date", "hour_index", "quarter_index"]
    piv_n2 = out.pivot(index=key_cols, columns="_mkt_str", values=["hourly_price_eur_mwh"] + proj_cols)
    avail_zones = [z for z in zones if z in piv_n2["hourly_price_eur_mwh"].columns]
    rn_idx = piv_n2.index.get_indexer(pd.MultiIndex.from_arrays([out["delivery_date"], out["hour_index"], out["quarter_index"]]))
    H_mat = np.column_stack([piv_n2[("hourly_price_eur_mwh", z)].to_numpy("float64", copy=True)[rn_idx] for z in avail_zones])
    hz = out["hourly_price_eur_mwh"].to_numpy("float64", copy=True)[:, None]
    mask = np.column_stack([(out["_mkt_str"] == z).to_numpy() for z in avail_zones])
    if exclude_zone is not None and exclude_zone in avail_zones:
        mask[:, avail_zones.index(exclude_zone)] = True

    for c in proj_cols:
        M = np.column_stack([piv_n2[(c, z)].to_numpy("float64", copy=True)[rn_idx] for z in avail_zones])
        rw = np.where(mask | np.isnan(M), 0.0, 1.0 / (np.abs(hz - H_mat) + 5.0))
        wn = rw / np.maximum(rw.sum(axis=1, keepdims=True), 1e-12)
        out[f"nbr_coupled_{c}"] = np.nansum(wn * np.nan_to_num(M, nan=0.0), axis=1)

    if exclude_zone is not None:
        is_held = (out["_mkt_str"] == str(exclude_zone)).to_numpy()
        for c in hist_impute_cols:
            out[c] = np.where(is_held, out[f"nbr_coupled_{c}"], out[c])
        out["slope_response_pred"] = out["slope_alpha_28d"] + out["slope_beta_28d"] * out["slope_centered"]
        out["adaptive_makima_ewm14"] = float(prior_slope) * out["makima_unit"] + out["ewm_res_14d"]
        out["adaptive_makima_ewm7"] = float(prior_slope) * out["makima_unit"] + out["ewm_res_7d"]

    out["q_x_nbr_slope"] = out["q_centered"] * out["nbr_coupled_slope_centered"]
    out["makima_diff_vs_nbr"] = out["makima_unit"] - out["nbr_coupled_makima_unit"]
    out["min_border_abs_spread"] = np.nanmin(np.where(mask, np.inf, np.abs(hz - H_mat)), axis=1)
    out = out.drop(columns=["_mkt_str", "_hist_target", "_res14"])

    fsets_base = get_feature_sets(list(full_df.columns))
    cong_set = fsets_base["congestion"]
    cold_coupled = [c for c in cong_set if c != "market_id"] + [
        "makima_unit",
        "makima_2x",
        "nbr_coupled_slope_centered",
        "nbr_coupled_curvature_1h",
        "nbr_coupled_makima_unit",
        "nbr_coupled_spread_lag_1d",
        "nbr_coupled_spread_roll7d_mean",
        "q_x_nbr_slope",
        "makima_diff_vs_nbr",
        "min_border_abs_spread",
    ]
    cold_sdac = cold_coupled + (["nbr_coupled_target_spread"] if "nbr_coupled_target_spread" in out.columns else [])
    enhanced_101 = cong_set + [
        "makima_unit", "makima_15x", "makima_2x",
        "ewm_res_7d", "ewm_res_14d", "ewm_res_28d",
        "ewm_spread_7d", "ewm_spread_14d", "ewm_spread_28d",
        "adaptive_makima_ewm14", "adaptive_makima_ewm7", "causal_ridge_stencil_pred",
        "nbr_coupled_slope_centered", "nbr_coupled_curvature_1h", "nbr_coupled_makima_unit",
        "nbr_coupled_spread_lag_1d", "nbr_coupled_spread_roll7d_mean",
        "nbr_coupled_ewm_res_14d", "nbr_coupled_causal_ridge_stencil_pred",
        "q_x_nbr_slope", "makima_diff_vs_nbr", "min_border_abs_spread",
    ]
    out, extra_vol_sets = add_garch_volatility_features(
        out,
        train_end=TRAIN_END,
        zones=zones,
        exclude_zone=exclude_zone,
        base_101_cols=enhanced_101,
        return_all_sets=True,
        prior_slope=prior_slope,
        fit_garch_qmle=fit_garch_qmle,
    )
    return out, {
        "cold_start_coupled": cold_coupled,
        "cold_start_sdac": cold_sdac,
        "enhanced_101": enhanced_101,
        **extra_vol_sets,
    }


def _fit_pooled_garch_qmle(
    R_tr: np.ndarray,
    var0: np.ndarray,
    mean0: np.ndarray,
    asymmetric: bool = False,
) -> tuple[float, float, float]:
    """Fit pooled Gaussian Quasi-MLE GARCH(1,1) / GJR-GARCH(1,1) parameters strictly on training days."""
    from scipy.optimize import minimize

    if len(R_tr) < 10:
        return (0.10, 0.76, 0.14) if asymmetric else (0.15, 0.78, 0.0)
    err = R_tr - mean0[None, :]
    valid_rows = ~np.isnan(err)
    e2 = np.where(valid_rows, np.minimum(err ** 2, 25.0 * var0[None, :]), var0[None, :])
    neg = np.where(valid_rows, (err < 0.0).astype("float64"), 0.0)

    def nll(theta: np.ndarray) -> float:
        if asymmetric:
            a, b, g = float(theta[0]), float(theta[1]), float(theta[2])
            pers = a + 0.5 * g + b
        else:
            a, b, g = float(theta[0]), float(theta[1]), 0.0
            pers = a + b
        if pers >= 0.985:
            return 1e12 + 1e6 * (pers - 0.985) ** 2
        w_vec = max(1e-3, 1.0 - pers) * var0
        s2 = var0.copy()
        total_loss = 0.0
        for t in range(len(e2)):
            vr = valid_rows[t]
            if np.any(vr):
                s_v = np.maximum(s2[vr], 1e-4)
                total_loss += float(np.sum(np.log(s_v) + e2[t, vr] / s_v))
                s2[vr] = w_vec[vr] + (a + g * neg[t, vr]) * e2[t, vr] + b * s2[vr]
        return total_loss

    if asymmetric:
        res = minimize(nll, x0=np.array([0.10, 0.76, 0.14]), bounds=[(0.01, 0.45), (0.30, 0.94), (0.0, 0.40)], method="L-BFGS-B")
        a, b, g = float(res.x[0]), float(res.x[1]), float(res.x[2])
        if a + 0.5 * g + b >= 0.985:
            scale = 0.98 / (a + 0.5 * g + b)
            a, b, g = a * scale, b * scale, g * scale
        return a, b, g
    res = minimize(nll, x0=np.array([0.15, 0.78]), bounds=[(0.01, 0.45), (0.30, 0.94)], method="L-BFGS-B")
    a, b = float(res.x[0]), float(res.x[1])
    if a + b >= 0.985:
        scale = 0.98 / (a + b)
        a, b = a * scale, b * scale
    return a, b, 0.0


def _fit_pooled_dcc_qmle(Z_slots_tr: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, float]:
    """Fit pooled Gaussian Quasi-MLE DCC(1,1) parameters (a, b) on training standardized residuals."""
    from scipy.optimize import minimize

    if not Z_slots_tr:
        return 0.06, 0.90

    def nll(theta: np.ndarray) -> float:
        a, b = float(theta[0]), float(theta[1])
        if a + b >= 0.985:
            return 1e12 + 1e6 * (a + b - 0.985) ** 2
        total = 0.0
        for Z_tr, Q_bar in Z_slots_tr:
            Q_t = Q_bar.copy()
            for t in range(len(Z_tr)):
                z_t = Z_tr[t]
                if np.any(np.isnan(z_t)):
                    continue
                d_inv = 1.0 / np.sqrt(np.maximum(np.diag(Q_t), 1e-6))
                R_t = Q_t * np.outer(d_inv, d_inv)
                np.fill_diagonal(R_t, 1.0)
                sign, logdet = np.linalg.slogdet(R_t)
                if sign <= 0:
                    return 1e12
                quad = float(z_t @ np.linalg.solve(R_t, z_t))
                total += float(logdet + quad)
                Q_t = (1.0 - a - b) * Q_bar + a * np.outer(z_t, z_t) + b * Q_t
                Q_t = 0.5 * (Q_t + Q_t.T)
        return total

    res = minimize(nll, x0=np.array([0.06, 0.90]), bounds=[(0.005, 0.30), (0.50, 0.96)], method="L-BFGS-B")
    a, b = float(res.x[0]), float(res.x[1])
    if a + b >= 0.985:
        scale = 0.98 / (a + b)
        a, b = a * scale, b * scale
    return a, b


def add_garch_volatility_features(
    enh_df: pd.DataFrame,
    train_end: str | pd.Timestamp = TRAIN_END,
    zones: list[str] = ZONES,
    exclude_zone: str | None = None,
    base_101_cols: list[str] | None = None,
    return_all_sets: bool = False,
    prior_slope: float = 1.45,
    fit_garch_qmle: bool = False,
) -> tuple[pd.DataFrame, list[str] | dict[str, list[str]]]:
    """Build strictly causal (< D) RiskMetrics EWMA, Standard GARCH(1,1), GJR-GARCH(1,1), and DCC-GJR-GARCH features."""
    out = enh_df.copy()
    out["delivery_date"] = pd.to_datetime(out["delivery_date"]).dt.normalize()
    out["_mkt_str"] = out["market_id"].astype(str)
    m1 = out["makima_unit"].to_numpy("float64", copy=True) if "makima_unit" in out.columns else _unit_makima_spread(out)
    out["makima_unit"] = m1

    raw_target = out["target_spread"].to_numpy("float64", copy=True) if "target_spread" in out.columns else np.full(len(out), np.nan)
    is_excl = (out["_mkt_str"] == str(exclude_zone)).to_numpy() if exclude_zone is not None else np.zeros(len(out), dtype=bool)
    out["_g_hist"] = np.where(is_excl, np.nan, raw_target)
    out["_g_res14"] = out["_g_hist"] - float(prior_slope) * m1

    cal_grid = pd.date_range(out["delivery_date"].min(), out["delivery_date"].max(), freq="D")
    piv_y = out.pivot(index="delivery_date", columns=["_mkt_str", "hour_index", "quarter_index"], values="_g_hist").reindex(cal_grid)
    piv_res = out.pivot(index="delivery_date", columns=["_mkt_str", "hour_index", "quarter_index"], values="_g_res14").reindex(cal_grid)
    r_i = cal_grid.get_indexer(out["delivery_date"])
    c_i = piv_y.columns.get_indexer(pd.MultiIndex.from_arrays([out["_mkt_str"], out["hour_index"], out["quarter_index"]]))

    Y = piv_y.to_numpy("float64", copy=True)
    R = piv_res.to_numpy("float64", copy=True)
    T, K = R.shape
    train_mask = np.asarray(cal_grid <= pd.Timestamp(train_end))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        if np.sum(train_mask) >= 2:
            var0_r = np.nanvar(R[train_mask], axis=0, ddof=1)
            var0_y = np.nanvar(Y[train_mask], axis=0, ddof=1)
            mean0_r = np.nanmean(R[train_mask], axis=0)
            mean0_y = np.nanmean(Y[train_mask], axis=0)
        else:
            var0_r = np.ones(K, dtype="float64")
            var0_y = np.ones(K, dtype="float64")
            mean0_r = np.zeros(K, dtype="float64")
            mean0_y = np.zeros(K, dtype="float64")

    var0_r = np.where(np.isnan(var0_r) | (var0_r < 0.25), 1.0, var0_r)
    var0_y = np.where(np.isnan(var0_y) | (var0_y < 0.25), 1.0, var0_y)
    mean0_r = np.where(np.isnan(mean0_r), 0.0, mean0_r)
    mean0_y = np.where(np.isnan(mean0_y), 0.0, mean0_y)

    if fit_garch_qmle and np.sum(train_mask) >= 10:
        a_std, b_std, _ = _fit_pooled_garch_qmle(R[train_mask], var0_r, mean0_r, asymmetric=False)
        w_std = max(1e-3, 1.0 - a_std - b_std)
        a_gjr, b_gjr, g_gjr = _fit_pooled_garch_qmle(R[train_mask], var0_r, mean0_r, asymmetric=True)
        w_gjr = max(1e-3, 1.0 - a_gjr - 0.5 * g_gjr - b_gjr)
    else:
        w_std, a_std, b_std = 0.07, 0.15, 0.78
        w_gjr, a_gjr, g_gjr, b_gjr = 0.07, 0.10, 0.14, 0.76

    ewm_vol_std = np.zeros((T, K), dtype="float64")
    ewm_vol_fast = np.zeros((T, K), dtype="float64")
    ewm_vol_spread = np.zeros((T, K), dtype="float64")
    garch_vol_std = np.zeros((T, K), dtype="float64")
    garch_vol_fast = np.zeros((T, K), dtype="float64")
    garch_vol_spread = np.zeros((T, K), dtype="float64")
    gjr_vol_asym = np.zeros((T, K), dtype="float64")
    gjr_vol_fast = np.zeros((T, K), dtype="float64")
    gjr_vol_spread = np.zeros((T, K), dtype="float64")
    garch_cond_res = np.zeros((T, K), dtype="float64")
    garch_cond_spread = np.zeros((T, K), dtype="float64")

    e2_s, e2_f, e2_y = var0_r.copy(), var0_r.copy(), var0_y.copy()
    s2_std, s2_fast, s2_y = var0_r.copy(), var0_r.copy(), var0_y.copy()
    j2_std, j2_fast, j2_y = var0_r.copy(), var0_r.copy(), var0_y.copy()
    mu_r = mean0_r.copy()
    mu_y = mean0_y.copy()

    for t in range(T):
        ewm_vol_std[t] = np.sqrt(np.maximum(e2_s, 1e-4))
        ewm_vol_fast[t] = np.sqrt(np.maximum(e2_f, 1e-4))
        ewm_vol_spread[t] = np.sqrt(np.maximum(e2_y, 1e-4))
        garch_vol_std[t] = np.sqrt(np.maximum(s2_std, 1e-4))
        garch_vol_fast[t] = np.sqrt(np.maximum(s2_fast, 1e-4))
        garch_vol_spread[t] = np.sqrt(np.maximum(s2_y, 1e-4))
        gjr_vol_asym[t] = np.sqrt(np.maximum(j2_std, 1e-4))
        gjr_vol_fast[t] = np.sqrt(np.maximum(j2_fast, 1e-4))
        gjr_vol_spread[t] = np.sqrt(np.maximum(j2_y, 1e-4))
        garch_cond_res[t] = mu_r
        garch_cond_spread[t] = mu_y

        rt, yt = R[t], Y[t]
        valid = ~np.isnan(rt)
        if np.any(valid):
            err_r = rt[valid] - mu_r[valid]
            err_y = yt[valid] - mu_y[valid]
            e2_r = np.minimum(err_r ** 2, 25.0 * var0_r[valid])
            e2_yv = np.minimum(err_y ** 2, 25.0 * var0_y[valid])
            neg_r = (err_r < 0.0).astype("float64")
            neg_y = (err_y < 0.0).astype("float64")

            # 1. RiskMetrics EWMA Volatility (omega = 0, no mean-reversion anchor)
            e2_s[valid] = 0.90 * e2_s[valid] + 0.10 * e2_r
            e2_f[valid] = 0.78 * e2_f[valid] + 0.22 * e2_r
            e2_y[valid] = 0.88 * e2_y[valid] + 0.12 * e2_yv

            # 2. Standard GARCH(1,1) Symmetric Volatility (omega > 0)
            s2_std[valid] = w_std * var0_r[valid] + a_std * e2_r + b_std * s2_std[valid]
            s2_fast[valid] = 0.10 * var0_r[valid] + 0.24 * e2_r + 0.66 * s2_fast[valid]
            s2_y[valid] = w_std * var0_y[valid] + a_std * e2_yv + b_std * s2_y[valid]

            # 3. Asymmetric GJR-GARCH(1,1) Volatility (leverage gamma on negative shocks)
            j2_std[valid] = w_gjr * var0_r[valid] + (a_gjr + g_gjr * neg_r) * e2_r + b_gjr * j2_std[valid]
            j2_fast[valid] = 0.10 * var0_r[valid] + (0.16 + 0.18 * neg_r) * e2_r + 0.65 * j2_fast[valid]
            j2_y[valid] = w_gjr * var0_y[valid] + (a_gjr + g_gjr * neg_y) * e2_yv + b_gjr * j2_y[valid]

            # Volatility-damped conditional mean updates downweighting transient high-variance shocks
            gain_r = 0.12 / (1.0 + 0.25 * (e2_r / np.maximum(s2_std[valid], 1e-4)))
            gain_y = 0.12 / (1.0 + 0.25 * (e2_yv / np.maximum(s2_y[valid], 1e-4)))
            mu_r[valid] = 0.02 * mean0_r[valid] + (0.98 - gain_r) * mu_r[valid] + gain_r * rt[valid]
            mu_y[valid] = 0.02 * mean0_y[valid] + (0.98 - gain_y) * mu_y[valid] + gain_y * yt[valid]

    out["ewm_vol_std"] = ewm_vol_std[r_i, c_i]
    out["ewm_vol_fast"] = ewm_vol_fast[r_i, c_i]
    out["ewm_vol_spread"] = ewm_vol_spread[r_i, c_i]
    out["ewm_vol_ratio"] = out["ewm_vol_fast"] / (out["ewm_vol_std"] + 1e-4)

    out["garch_vol_std"] = garch_vol_std[r_i, c_i]
    out["garch_vol_fast"] = garch_vol_fast[r_i, c_i]
    out["garch_vol_spread"] = garch_vol_spread[r_i, c_i]
    out["garch_vol_ratio"] = out["garch_vol_fast"] / (out["garch_vol_std"] + 1e-4)

    out["gjr_vol_asym"] = gjr_vol_asym[r_i, c_i]
    out["gjr_vol_fast"] = gjr_vol_fast[r_i, c_i]
    out["gjr_vol_spread"] = gjr_vol_spread[r_i, c_i]
    out["gjr_vol_ratio"] = out["gjr_vol_fast"] / (out["gjr_vol_asym"] + 1e-4)

    out["garch_cond_res"] = garch_cond_res[r_i, c_i]
    out["garch_cond_spread"] = garch_cond_spread[r_i, c_i]
    out["adaptive_makima_garch"] = float(prior_slope) * out["makima_unit"] + out["garch_cond_res"]

    # 4. Two-Step DCC-GJR-GARCH(1,1) across the N=4 coupled regions per (hour, quarter) slot
    dcc_zones = [z for z in zones if z != str(exclude_zone)] if exclude_zone is not None else list(zones)
    dcc_zones = [z for z in dcc_zones if z in piv_y.columns.get_level_values(0)]
    N_dcc = len(dcc_zones)
    dcc_mean_corr = np.zeros((T, K), dtype="float64")
    dcc_max_corr = np.zeros((T, K), dtype="float64")
    dcc_cov_spill = np.zeros((T, K), dtype="float64")
    col_lookup = {col: idx for idx, col in enumerate(piv_y.columns)}

    a_dcc, b_dcc = 0.06, 0.90
    if N_dcc >= 2:
        slots = sorted({(h, q) for (_, h, q) in piv_y.columns})
        slot_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for h_s, q_s in slots:
            c_idx = [col_lookup.get((z, h_s, q_s), -1) for z in dcc_zones]
            if any(idx < 0 for idx in c_idx):
                continue
            c_arr = np.asarray(c_idx, dtype=int)
            # Standardized residuals z_{i,t} = (r_{i,t} - mu_{i,t}) / sigma_{i,t}^{GJR}
            Z_slot = (R[:, c_arr] - garch_cond_res[:, c_arr]) / np.maximum(gjr_vol_asym[:, c_arr], 1e-4)
            Z_slot = np.clip(Z_slot, -5.0, 5.0)
            valid_tr = train_mask & np.all(~np.isnan(Z_slot), axis=1)
            if np.sum(valid_tr) >= N_dcc + 2:
                Q_bar = np.corrcoef(Z_slot[valid_tr], rowvar=False)
                Q_bar = np.nan_to_num(Q_bar, nan=0.0)
                np.fill_diagonal(Q_bar, 1.0)
            else:
                Q_bar = np.eye(N_dcc, dtype="float64")
            Q_bar = 0.98 * Q_bar + 0.02 * np.eye(N_dcc, dtype="float64")
            Q_bar = 0.5 * (Q_bar + Q_bar.T)
            slot_cache.append((c_arr, Z_slot, Q_bar))

        if fit_garch_qmle and slot_cache and np.sum(train_mask) >= 10:
            z_tr_samples = [(Z_s[train_mask], Qb) for _, Z_s, Qb in slot_cache[::max(1, len(slot_cache) // 24)]]
            a_dcc, b_dcc = _fit_pooled_dcc_qmle(z_tr_samples)

        for c_arr, Z_slot, Q_bar in slot_cache:
            Q_t = Q_bar.copy()

            for t in range(T):
                diag_inv = 1.0 / np.sqrt(np.maximum(np.diag(Q_t), 1e-6))
                R_t = (Q_t * np.outer(diag_inv, diag_inv))
                np.fill_diagonal(R_t, 1.0)
                R_t = np.clip(R_t, -0.999, 0.999)
                sig_t = gjr_vol_asym[t, c_arr]  # D_t diagonal; H_t = D_t R_t D_t

                for i in range(N_dcc):
                    others = [j for j in range(N_dcc) if j != i]
                    corr_vec = R_t[i, others]
                    dcc_mean_corr[t, c_arr[i]] = float(np.mean(corr_vec))
                    dcc_max_corr[t, c_arr[i]] = float(np.max(corr_vec))
                    # Mean conditional covariance spillover scaled by own sigma_i: sum_{k!=i} H_{ik,t} / sigma_{i,t}
                    dcc_cov_spill[t, c_arr[i]] = float(np.mean(corr_vec * sig_t[others]))

                z_t = Z_slot[t]
                if np.all(~np.isnan(z_t)):
                    Q_t = (1.0 - a_dcc - b_dcc) * Q_bar + a_dcc * np.outer(z_t, z_t) + b_dcc * Q_t
                    Q_t = 0.5 * (Q_t + Q_t.T)

    out["dcc_mean_corr"] = dcc_mean_corr[r_i, c_i]
    out["dcc_max_corr"] = dcc_max_corr[r_i, c_i]
    out["dcc_cov_spill"] = dcc_cov_spill[r_i, c_i]

    key_cols = ["delivery_date", "hour_index", "quarter_index"]
    piv_g = out.pivot(index=key_cols, columns="_mkt_str", values=["hourly_price_eur_mwh", "garch_cond_res"])
    avail_zones = [z for z in zones if z in piv_g["hourly_price_eur_mwh"].columns]
    rn_idx = piv_g.index.get_indexer(pd.MultiIndex.from_arrays([out["delivery_date"], out["hour_index"], out["quarter_index"]]))
    H_mat = np.column_stack([piv_g[("hourly_price_eur_mwh", z)].to_numpy("float64", copy=True)[rn_idx] for z in avail_zones])
    hz = out["hourly_price_eur_mwh"].to_numpy("float64", copy=True)[:, None]
    mask = np.column_stack([(out["_mkt_str"] == z).to_numpy() for z in avail_zones])
    if exclude_zone is not None and exclude_zone in avail_zones:
        mask[:, avail_zones.index(exclude_zone)] = True
    rw = np.where(mask, 0.0, 1.0 / (np.abs(hz - H_mat) + 5.0))
    wn = rw / np.maximum(rw.sum(axis=1, keepdims=True), 1e-12)
    M_gres = np.column_stack([piv_g[("garch_cond_res", z)].to_numpy("float64", copy=True)[rn_idx] for z in avail_zones])
    out["nbr_coupled_garch_res"] = np.nansum(wn * np.nan_to_num(M_gres, nan=0.0), axis=1)
    out = out.drop(columns=["_mkt_str", "_g_hist", "_g_res14"])

    ewma_cols = {
        "ewm_res_7d", "ewm_res_14d", "ewm_res_28d",
        "ewm_spread_7d", "ewm_spread_14d", "ewm_spread_28d",
        "adaptive_makima_ewm14", "adaptive_makima_ewm7", "nbr_coupled_ewm_res_14d",
    }
    ewm_vol_4 = ["ewm_vol_std", "ewm_vol_fast", "ewm_vol_spread", "ewm_vol_ratio"]
    std_gar_vol_4 = ["garch_vol_std", "garch_vol_fast", "garch_vol_spread", "garch_vol_ratio"]
    gjr_vol_4 = ["gjr_vol_asym", "gjr_vol_fast", "gjr_vol_spread", "gjr_vol_ratio"]
    dcc_gjr_4 = ["gjr_vol_asym", "dcc_mean_corr", "dcc_max_corr", "dcc_cov_spill"]
    garch_9 = [
        "garch_vol_std", "garch_vol_fast", "gjr_vol_asym",
        "garch_vol_spread", "garch_vol_ratio",
        "garch_cond_res", "garch_cond_spread",
        "adaptive_makima_garch", "nbr_coupled_garch_res",
    ]
    if base_101_cols is None:
        base_101_cols = [c for c in get_feature_sets(list(out.columns))["congestion"]]
    no_ewm_92 = [c for c in base_101_cols if c not in ewma_cols]
    sets_dict = {
        "ewma_vol_105": base_101_cols + ewm_vol_4,
        "std_garch_vol_105": base_101_cols + std_gar_vol_4,
        "gjr_vol_105": base_101_cols + gjr_vol_4,
        "dcc_gjr_vol_105": base_101_cols + dcc_gjr_4,
        "swap_std_garch_96": no_ewm_92 + std_gar_vol_4,
        "swap_gjr_garch_96": no_ewm_92 + gjr_vol_4,
        "swap_dcc_gjr_96": no_ewm_92 + dcc_gjr_4,
        "garch_101": no_ewm_92 + garch_9,
    }
    out.attrs["garch_qmle_params"] = {
        "fit_garch_qmle": bool(fit_garch_qmle),
        "w_std": round(float(w_std), 4),
        "a_std": round(float(a_std), 4),
        "b_std": round(float(b_std), 4),
        "w_gjr": round(float(w_gjr), 4),
        "a_gjr": round(float(a_gjr), 4),
        "g_gjr": round(float(g_gjr), 4),
        "b_gjr": round(float(b_gjr), 4),
        "a_dcc": round(float(a_dcc), 4),
        "b_dcc": round(float(b_dcc), 4),
    }
    return (out, sets_dict) if return_all_sets else (out, sets_dict["garch_101"])


def _fit_univariate_garch_mle(x: np.ndarray, asymmetric: bool = False) -> dict[str, float]:
    """Fit unconstrained Gaussian AR(1)-GARCH(1,1) / AR(1)-GJR-GARCH(1,1) MLE for one series."""
    from scipy.optimize import minimize

    xv = np.ascontiguousarray(x[~np.isnan(x)], dtype="float64")
    n = len(xv)
    m0 = float(np.mean(xv)) if n > 0 else 0.0
    v0 = max(float(np.var(xv, ddof=1)) if n > 2 else 1.0, 0.25)
    if n < 12:
        return {"c": m0, "phi": 0.0, "w": 0.10 * v0, "a": 0.10, "b": 0.78, "g": 0.08 if asymmetric else 0.0, "m0": m0, "v0": v0}

    xd, yd = xv[:-1] - m0, xv[1:] - m0
    phi0 = float(np.clip(np.dot(xd, yd) / (np.dot(xd, xd) + 1e-6), -0.6, 0.85))
    c0 = m0 * (1.0 - phi0)
    max_e2 = 36.0 * v0
    xv_list = xv.tolist()

    def nll(theta: np.ndarray) -> float:
        c_p, phi_p, w_p, a_p, b_p = float(theta[0]), float(theta[1]), float(theta[2]), float(theta[3]), float(theta[4])
        g_p = float(theta[5]) if asymmetric else 0.0
        pers = a_p + 0.5 * g_p + b_p
        if w_p <= 1e-6 or pers >= 0.992:
            return 1e12 + 1e6 * max(0.0, pers - 0.99) ** 2
        s2 = v0
        prev = m0
        loss = 0.0
        for xt in xv_list:
            mu = c_p + phi_p * prev
            sv = s2 if s2 > 1e-4 else 1e-4
            e = xt - mu
            e2 = e * e
            loss += 0.5 * (np.log(sv) + e2 / sv)
            if e2 > max_e2:
                e2 = max_e2
            s2 = w_p + (a_p + (g_p if e < 0.0 else 0.0)) * e2 + b_p * s2
            prev = xt
        return loss

    if asymmetric:
        x0 = np.array([c0, phi0, 0.10 * v0, 0.08, 0.78, 0.08])
        bounds = [(-50.0, 50.0), (-0.75, 0.90), (1e-4, 2.0 * v0), (0.005, 0.45), (0.20, 0.95), (0.0, 0.40)]
    else:
        x0 = np.array([c0, phi0, 0.10 * v0, 0.10, 0.78])
        bounds = [(-50.0, 50.0), (-0.75, 0.90), (1e-4, 2.0 * v0), (0.005, 0.45), (0.20, 0.95)]

    res = minimize(nll, x0=x0, bounds=bounds, method="L-BFGS-B", options={"maxiter": 45, "ftol": 1e-5})
    th = res.x
    c_f, phi_f, w_f, a_f, b_f = float(th[0]), float(th[1]), float(th[2]), float(th[3]), float(th[4])
    g_f = float(th[5]) if asymmetric else 0.0
    pers = a_f + 0.5 * g_f + b_f
    if pers >= 0.99:
        sc = 0.985 / pers
        a_f, b_f, g_f = a_f * sc, b_f * sc, g_f * sc
    return {"c": c_f, "phi": phi_f, "w": w_f, "a": a_f, "b": b_f, "g": g_f, "m0": m0, "v0": v0}


def _filter_univariate_garch(params: dict[str, float], series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal (< t) forward pass for one AR(1)-GARCH(1,1) / AR(1)-GJR-GARCH(1,1) MLE fit."""
    c_p, phi_p, w_p, a_p, b_p, g_p = params["c"], params["phi"], params["w"], params["a"], params["b"], params["g"]
    m0, v0 = params["m0"], params["v0"]
    max_e2 = 36.0 * v0
    T_s = len(series)
    mu_arr = np.zeros(T_s, dtype="float64")
    vol_arr = np.zeros(T_s, dtype="float64")
    s2 = v0
    prev = m0
    for t in range(T_s):
        mu = c_p + phi_p * prev
        mu_arr[t] = mu
        vol_arr[t] = np.sqrt(s2 if s2 > 1e-4 else 1e-4)
        xt = series[t]
        if not np.isnan(xt):
            e = xt - mu
            e2 = min(e * e, max_e2)
            s2 = w_p + (a_p + (g_p if e < 0.0 else 0.0)) * e2 + b_p * s2
            prev = xt
    return mu_arr, vol_arr


def add_full_mle_garch_features(
    enh_df: pd.DataFrame,
    train_end: str | pd.Timestamp = TRAIN_END,
    zones: list[str] = ZONES,
    exclude_zone: str | None = None,
    base_101_cols: list[str] | None = None,
    prior_slope: float = 1.45,
) -> tuple[pd.DataFrame, list[str]]:
    """Fit per-series unconstrained Full-MLE AR(1)-GARCH(1,1) and AR(1)-GJR-GARCH(1,1) strictly on Train (<= train_end),
    then filter causally (< D) across the entire dataset to build the `full_mle_101` feature set.
    """
    out = enh_df.copy()
    out["delivery_date"] = pd.to_datetime(out["delivery_date"]).dt.normalize()
    out["_mkt_str"] = out["market_id"].astype(str)
    m1 = out["makima_unit"].to_numpy("float64", copy=True) if "makima_unit" in out.columns else _unit_makima_spread(out)
    out["makima_unit"] = m1

    raw_target = out["target_spread"].to_numpy("float64", copy=True) if "target_spread" in out.columns else np.full(len(out), np.nan)
    is_excl = (out["_mkt_str"] == str(exclude_zone)).to_numpy() if exclude_zone is not None else np.zeros(len(out), dtype=bool)
    out["_mle_hist"] = np.where(is_excl, np.nan, raw_target)
    out["_mle_r14"] = out["_mle_hist"] - float(prior_slope) * m1

    cal_grid = pd.date_range(out["delivery_date"].min(), out["delivery_date"].max(), freq="D")
    piv_y = out.pivot(index="delivery_date", columns=["_mkt_str", "hour_index", "quarter_index"], values="_mle_hist").reindex(cal_grid)
    piv_r = out.pivot(index="delivery_date", columns=["_mkt_str", "hour_index", "quarter_index"], values="_mle_r14").reindex(cal_grid)
    r_i = cal_grid.get_indexer(out["delivery_date"])
    c_i = piv_y.columns.get_indexer(pd.MultiIndex.from_arrays([out["_mkt_str"], out["hour_index"], out["quarter_index"]]))

    Y = piv_y.to_numpy("float64", copy=True)
    R = piv_r.to_numpy("float64", copy=True)
    T, K = R.shape
    tr_mask = np.asarray(cal_grid <= pd.Timestamp(train_end))

    mle_vol_std = np.zeros((T, K), dtype="float64")
    mle_vol_fast = np.zeros((T, K), dtype="float64")
    mle_vol_gjr = np.zeros((T, K), dtype="float64")
    mle_vol_y = np.zeros((T, K), dtype="float64")
    mle_mu_r = np.zeros((T, K), dtype="float64")
    mle_mu_y = np.zeros((T, K), dtype="float64")

    phis, alphas, betas, gammas = [], [], [], []
    for k in range(K):
        pr = _fit_univariate_garch_mle(R[tr_mask, k], asymmetric=False)
        pg = _fit_univariate_garch_mle(R[tr_mask, k], asymmetric=True)
        py = _fit_univariate_garch_mle(Y[tr_mask, k], asymmetric=False)
        phis.append(pr["phi"]); alphas.append(pr["a"]); betas.append(pr["b"]); gammas.append(pg["g"])

        mu_rk, vol_rk = _filter_univariate_garch(pr, R[:, k])
        _, vol_gk = _filter_univariate_garch(pg, R[:, k])
        mu_yk, vol_yk = _filter_univariate_garch(py, Y[:, k])
        pr_fast = {**pr, "a": min(0.45, 2.0 * pr["a"]), "b": max(0.10, pr["b"] - pr["a"])}
        pr_fast["w"] = max(1e-4, (1.0 - pr_fast["a"] - pr_fast["b"]) * pr["v0"])
        _, vol_fk = _filter_univariate_garch(pr_fast, R[:, k])

        mle_mu_r[:, k] = mu_rk
        mle_vol_std[:, k] = vol_rk
        mle_vol_fast[:, k] = vol_fk
        mle_vol_gjr[:, k] = vol_gk
        mle_mu_y[:, k] = mu_yk
        mle_vol_y[:, k] = vol_yk

    out["mle_garch_vol"] = mle_vol_std[r_i, c_i]
    out["mle_garch_vol_fast"] = mle_vol_fast[r_i, c_i]
    out["mle_gjr_vol"] = mle_vol_gjr[r_i, c_i]
    out["mle_garch_vol_y"] = mle_vol_y[r_i, c_i]
    out["mle_garch_ratio"] = out["mle_garch_vol_fast"] / (out["mle_garch_vol"] + 1e-4)
    out["mle_mu_r"] = mle_mu_r[r_i, c_i]
    out["mle_mu_y"] = mle_mu_y[r_i, c_i]
    out["mle_adaptive_makima"] = float(prior_slope) * out["makima_unit"] + out["mle_mu_r"]

    key_cols = ["delivery_date", "hour_index", "quarter_index"]
    piv_m = out.pivot(index=key_cols, columns="_mkt_str", values=["hourly_price_eur_mwh", "mle_mu_r"])
    avail_zones = [z for z in zones if z in piv_m["hourly_price_eur_mwh"].columns]
    rn_idx = piv_m.index.get_indexer(pd.MultiIndex.from_arrays([out["delivery_date"], out["hour_index"], out["quarter_index"]]))
    H_mat = np.column_stack([piv_m[("hourly_price_eur_mwh", z)].to_numpy("float64", copy=True)[rn_idx] for z in avail_zones])
    hz = out["hourly_price_eur_mwh"].to_numpy("float64", copy=True)[:, None]
    mask = np.column_stack([(out["_mkt_str"] == z).to_numpy() for z in avail_zones])
    if exclude_zone is not None and exclude_zone in avail_zones:
        mask[:, avail_zones.index(exclude_zone)] = True
    rw = np.where(mask, 0.0, 1.0 / (np.abs(hz - H_mat) + 5.0))
    wn = rw / np.maximum(rw.sum(axis=1, keepdims=True), 1e-12)
    M_mu = np.column_stack([piv_m[("mle_mu_r", z)].to_numpy("float64", copy=True)[rn_idx] for z in avail_zones])
    out["mle_nbr_mu_r"] = np.nansum(wn * np.nan_to_num(M_mu, nan=0.0), axis=1)
    out = out.drop(columns=["_mkt_str", "_mle_hist", "_mle_r14"])

    ewma_cols = {
        "ewm_res_7d", "ewm_res_14d", "ewm_res_28d",
        "ewm_spread_7d", "ewm_spread_14d", "ewm_spread_28d",
        "adaptive_makima_ewm14", "adaptive_makima_ewm7", "nbr_coupled_ewm_res_14d",
    }
    if base_101_cols is None:
        base_101_cols = [c for c in get_feature_sets(list(out.columns))["congestion"]]
    no_ewm_92 = [c for c in base_101_cols if c not in ewma_cols]
    mle_9 = [
        "mle_garch_vol", "mle_garch_vol_fast", "mle_gjr_vol",
        "mle_garch_vol_y", "mle_garch_ratio",
        "mle_mu_r", "mle_mu_y",
        "mle_adaptive_makima", "mle_nbr_mu_r",
    ]
    out.attrs["full_mle_summary"] = {
        "n_series_fit": int(K),
        "median_phi": round(float(np.median(phis)), 4),
        "median_alpha": round(float(np.median(alphas)), 4),
        "median_beta": round(float(np.median(betas)), 4),
        "median_gamma_gjr": round(float(np.median(gammas)), 4),
    }
    return out, no_ewm_92 + mle_9
