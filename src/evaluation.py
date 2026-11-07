"""Vectorized NumPy block projection, multi-season expanding CV, 96-slot day diagnostics, and experiment tracking."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ZONES

DEFAULT_CV_FOLDS = [
    ("Fold 1 (Apr–May)", pd.Timestamp("2026-03-31"), pd.Timestamp("2026-04-01"), pd.Timestamp("2026-05-31")),
    ("Fold 2 (Jun–Jul)", pd.Timestamp("2026-05-31"), pd.Timestamp("2026-06-01"), pd.Timestamp("2026-07-31")),
    ("Fold 3 (Aug–Sep)", pd.Timestamp("2026-07-31"), pd.Timestamp("2026-08-01"), pd.Timestamp("2026-09-30")),
]


def is_4q_aligned(frame: pd.DataFrame) -> bool:
    """Return True when rows form contiguous (1, 2, 3, 4) quarter-hour blocks."""
    if len(frame) % 4 != 0 or len(frame) == 0:
        return False
    return bool((frame["quarter_index"].to_numpy().reshape(-1, 4) == np.array([1, 2, 3, 4])).all())


def project_zero_mean_4q(raw_spread_pred: np.ndarray) -> np.ndarray:
    """Orthogonally project contiguous 4-quarter blocks onto the zero-mean subspace."""
    s = np.asarray(raw_spread_pred, dtype="float64").reshape(-1, 4)
    return (s - s.mean(axis=1, keepdims=True)).reshape(-1)


def fast_equal_zone_mae(eval_frame: pd.DataFrame, raw_spread_pred: np.ndarray) -> float:
    """Fast pure-NumPy equal-zone daily MAE for weight sweeps on 4q-aligned frames."""
    assert is_4q_aligned(eval_frame), "fast_equal_zone_mae requires contiguous 4-quarter blocks"
    proj_s = project_zero_mean_4q(raw_spread_pred)
    pred = eval_frame["hourly_price_eur_mwh"].to_numpy("float64") + proj_s
    abs_err = np.abs(pred - eval_frame["price_eur_mwh"].to_numpy("float64"))
    if len(eval_frame) % 96 == 0 and (eval_frame["hour_index"].to_numpy().reshape(-1, 96) == np.repeat(np.arange(1, 25), 4)).all():
        day_maes = abs_err.reshape(-1, 96).mean(axis=1)
        mkt = eval_frame["market_id"].to_numpy()[::96]
        return float(np.mean([day_maes[mkt == z].mean() for z in ZONES]))
    work = pd.DataFrame({
        "market_id": eval_frame["market_id"].to_numpy(),
        "delivery_date": eval_frame["delivery_date"].to_numpy(),
        "abs_err": abs_err,
    })
    zone_maes = work.groupby(["market_id", "delivery_date"], observed=True)["abs_err"].mean().groupby("market_id", observed=True).mean()
    return float(zone_maes.reindex(ZONES).mean())


def reconstruct_and_score(eval_df: pd.DataFrame, raw_spread_pred: np.ndarray, label: str = "") -> dict:
    """Project spread predictions to hourly zero-mean, assert <= 1e-4 conservation, and compute equal-zone + per-zone MAE."""
    s = np.asarray(raw_spread_pred, dtype="float64")
    hourly = eval_df["hourly_price_eur_mwh"].to_numpy("float64")
    actual = eval_df["price_eur_mwh"].to_numpy("float64")

    if is_4q_aligned(eval_df):
        pred_price = hourly + project_zero_mean_4q(s)
        recon_h = pred_price.reshape(-1, 4).mean(axis=1).repeat(4)
    else:
        tmp = pd.DataFrame({
            "delivery_date": eval_df["delivery_date"].to_numpy(),
            "market_id": eval_df["market_id"].to_numpy(),
            "hour_index": eval_df["hour_index"].to_numpy(),
            "raw_s": s,
        })
        h_mean_s = tmp.groupby(["delivery_date", "market_id", "hour_index"], observed=True)["raw_s"].transform("mean").to_numpy()
        pred_price = hourly + (s - h_mean_s)
        tmp["pred_price"] = pred_price
        recon_h = tmp.groupby(["delivery_date", "market_id", "hour_index"], observed=True)["pred_price"].transform("mean").to_numpy()

    max_viol = float(np.max(np.abs(recon_h - hourly)))
    assert np.isfinite(pred_price).all(), f"Non-finite predictions in {label}"
    assert max_viol <= 1e-4, f"Hourly conservation violated in {label}: {max_viol:.2e} > 1e-4"

    abs_err = np.abs(pred_price - actual)
    score_df = pd.DataFrame({
        "market_id": eval_df["market_id"].to_numpy(),
        "delivery_date": eval_df["delivery_date"].to_numpy(),
        "quarter_index": eval_df["quarter_index"].to_numpy(),
        "abs_err": abs_err,
    })
    daily_zone = score_df.groupby(["market_id", "delivery_date"], observed=True)["abs_err"].mean()
    zone_maes = daily_zone.groupby("market_id", observed=True).mean().to_dict()
    present_zones = [z for z in ZONES if z in zone_maes]
    equal_mae = float(np.mean([zone_maes[z] for z in present_zones]))
    quarter_maes = score_df.groupby("quarter_index", observed=True)["abs_err"].mean().to_dict()
    return {
        "equal_mae": equal_mae,
        "zone_maes": {z: float(zone_maes[z]) for z in present_zones},
        "quarter_maes": {int(k): float(v) for k, v in quarter_maes.items()},
        "max_viol": max_viol,
        "pred_price": pred_price,
        "abs_err": abs_err,
    }


def make_expanding_cv_slices(full_frame: pd.DataFrame, folds=DEFAULT_CV_FOLDS) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    """Create chronological expanding-window CV splits strictly inside the seen period (<= 2026-09-30)."""
    slices = []
    for fold_name, tr_end, va_start, va_end in folds:
        tr = full_frame[full_frame["delivery_date"] <= tr_end].reset_index(drop=True)
        va = full_frame[(full_frame["delivery_date"] >= va_start) & (full_frame["delivery_date"] <= va_end)].reset_index(drop=True)
        slices.append((fold_name, tr, va))
    return slices


def evaluate_day_intervals(
    unseen_df: pd.DataFrame,
    model_preds_dict: dict[str, np.ndarray],
    target_date: str | pd.Timestamp = "2026-11-09",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate all 96 15-minute intervals on a specific unseen delivery date across zones and models."""
    t_date = pd.Timestamp(target_date).normalize()
    mask = (unseen_df["delivery_date"] == t_date).to_numpy()
    day_df = unseen_df.loc[mask].reset_index(drop=True)
    assert len(day_df) > 0, f"No observations found for target_date={t_date.date()}"

    slot_base = pd.DataFrame({
        "hour_index": day_df["hour_index"].astype(int).to_numpy(),
        "quarter_index": day_df["quarter_index"].astype(int).to_numpy(),
    })
    slot_base["slot"] = (slot_base["hour_index"] - 1) * 4 + slot_base["quarter_index"]

    scored: dict[str, dict] = {}
    for name, pred in model_preds_dict.items():
        arr = np.asarray(pred, dtype="float64")
        day_pred = arr[mask] if len(arr) == len(unseen_df) else arr
        assert len(day_pred) == len(day_df), f"Prediction length mismatch for {name}"
        scored[name] = reconstruct_and_score(day_df, day_pred, label=f"{t_date.date()}:{name}")
        slot_base[name] = scored[name]["abs_err"]

    slot_96_df = (
        slot_base.groupby(["slot", "hour_index", "quarter_index"], as_index=False)[list(model_preds_dict.keys())]
        .mean()
        .sort_values("slot")
        .reset_index(drop=True)
    )
    hour_24_df = (
        slot_base.groupby("hour_index", as_index=False)[list(model_preds_dict.keys())]
        .mean()
        .sort_values("hour_index")
        .reset_index(drop=True)
    )

    mak_col = next(
        (k for k in model_preds_dict if "MAK" in k.upper() and "2.0" in k),
        next((k for k in model_preds_dict if "MAK" in k.upper()), None),
    )
    flat_col = next((k for k in model_preds_dict if "Flat" in k), None)

    summary_rows = []
    for name, res in scored.items():
        s_vals = slot_96_df[name]
        row = {
            "Model": name,
            "Overall_MAE": res["equal_mae"],
            **{z: res["zone_maes"][z] for z in ZONES if z in res["zone_maes"]},
            **{f"Q{q}": res["quarter_maes"][q] for q in [1, 2, 3, 4] if q in res["quarter_maes"]},
            "Min_Slot_MAE": float(s_vals.min()),
            "Median_Slot_MAE": float(s_vals.median()),
            "P90_Slot_MAE": float(s_vals.quantile(0.90)),
            "Max_Slot_MAE": float(s_vals.max()),
            "Slots_Beat_MAKIMA": int((s_vals < slot_96_df[mak_col]).sum()) if mak_col else len(slot_96_df),
            "Slots_Beat_Flat": int((s_vals < slot_96_df[flat_col]).sum()) if flat_col else len(slot_96_df),
            "Max_Viol": res["max_viol"],
        }
        summary_rows.append(row)

    return pd.DataFrame(summary_rows), slot_96_df, hour_24_df


def evaluate_conformal_intervals(
    cal_df: pd.DataFrame,
    cal_raw_spread: np.ndarray,
    eval_df: pd.DataFrame,
    eval_raw_spread: np.ndarray,
    scale_cols: dict[str, str | None] | None = None,
    alphas: tuple[float, ...] = (0.20, 0.10),
) -> pd.DataFrame:
    """Calibrate per-zone locally adaptive split conformal intervals on Verify and evaluate coverage + Winkler score on Unseen.

    Compares homoscedastic conformal intervals (`scale=None`) against volatility-scaled residuals
    `|y - y_hat| / sigma_t` using strictly causal volatility columns (`garch_vol_std`, `gjr_vol_asym`, `dcc_cov_spill`).
    """
    if scale_cols is None:
        scale_cols = {
            "Constant (Homoscedastic)": None,
            "Standard GARCH(1,1) Scale": "garch_vol_std",
            "Asymmetric GJR-GARCH(1,1) Scale": "gjr_vol_asym",
            "DCC-GJR-GARCH Spillover Scale": "dcc_cov_spill",
        }

    cal_res = reconstruct_and_score(cal_df, cal_raw_spread, label="conformal_cal")
    eval_res = reconstruct_and_score(eval_df, eval_raw_spread, label="conformal_eval")
    cal_err = np.abs(cal_res["pred_price"] - cal_df["price_eur_mwh"].to_numpy("float64"))
    eval_err = np.abs(eval_res["pred_price"] - eval_df["price_eur_mwh"].to_numpy("float64"))
    cal_mkt = cal_df["market_id"].astype(str).to_numpy()
    eval_mkt = eval_df["market_id"].astype(str).to_numpy()

    rows = []
    for label, col in scale_cols.items():
        if col is None:
            sig_cal = np.ones(len(cal_df), dtype="float64")
            sig_ev = np.ones(len(eval_df), dtype="float64")
        else:
            if col not in cal_df.columns or col not in eval_df.columns:
                continue
            sig_cal = np.maximum(np.abs(cal_df[col].to_numpy("float64")), 0.25)
            sig_ev = np.maximum(np.abs(eval_df[col].to_numpy("float64")), 0.25)

        scores_cal = cal_err / sig_cal
        for alpha in alphas:
            radius_ev = np.empty(len(eval_df), dtype="float64")
            for z in ZONES:
                m_c = cal_mkt == z
                m_e = eval_mkt == z
                if not np.any(m_e):
                    continue
                s_z = scores_cal[m_c] if np.any(m_c) else scores_cal
                n_z = len(s_z)
                q_level = min(1.0, float(np.ceil((n_z + 1) * (1.0 - alpha)) / n_z))
                q_z = float(np.quantile(s_z, q_level, method="higher"))
                radius_ev[m_e] = q_z * sig_ev[m_e]

            covered = eval_err <= radius_ev
            width = 2.0 * radius_ev
            miss = np.maximum(eval_err - radius_ev, 0.0)
            winkler = width + (2.0 / alpha) * miss
            rows.append({
                "Scale_Method": label,
                "Target_Coverage_%": int(round(100.0 * (1.0 - alpha))),
                "Empirical_Coverage_%": 100.0 * float(np.mean(covered)),
                "Mean_Width_EUR": float(np.mean(width)),
                "Median_Width_EUR": float(np.median(width)),
                "P90_Width_EUR": float(np.quantile(width, 0.90)),
                "Mean_Winkler_Score": float(np.mean(winkler)),
            })
    return pd.DataFrame(rows)


class ExperimentTracker:
    """Tracks Seen Verification benchmarks (overall + per-zone) and audits strictly unseen future test."""

    def __init__(self) -> None:
        self.records: list[dict] = []
        self.frozen_models: dict[str, dict] = {}
        self.verify_preds: dict[str, np.ndarray] = {}

    def log_step(
        self,
        step: str,
        name: str,
        verify_frame: pd.DataFrame,
        verify_raw_spread: np.ndarray,
        predict_fn,
        n_features: int = 0,
        fit_seconds: float = 0.0,
        n_rounds: int = 0,
        selected: bool = True,
    ) -> dict:
        res = reconstruct_and_score(verify_frame, verify_raw_spread, label=name)
        self.verify_preds[name] = res["pred_price"]
        self.frozen_models[name] = {
            "step": step,
            "name": name,
            "predict_fn": predict_fn,
            "n_features": n_features,
            "fit_seconds": fit_seconds,
            "n_rounds": int(n_rounds),
            "selected": selected,
            "verify_res": res,
        }
        flat_mae = self.records[0]["Verify_MAE"] if self.records else res["equal_mae"]
        mak_rec = [r["Verify_MAE"] for r in self.records if "MAKIMA" in r["Model"]]
        mak_mae = mak_rec[0] if mak_rec else res["equal_mae"]
        gain_mak = (100.0 * (mak_mae - res["equal_mae"]) / mak_mae) if mak_rec else 0.0
        gain_flat = 100.0 * (flat_mae - res["equal_mae"]) / flat_mae if self.records else 0.0

        row = {
            "Step": step,
            "Model": name,
            "Features": n_features,
            "Rounds": int(n_rounds),
            "Fit_s": round(fit_seconds, 1),
            "Verify_MAE": res["equal_mae"],
            "vs_MAKIMA_%": gain_mak,
            "vs_Flat_%": gain_flat,
            "Max_Viol": res["max_viol"],
        }
        for z in ZONES:
            row[z] = res["zone_maes"][z]
        self.records.append(row)
        zone_str = " | ".join(f"{z}:{res['zone_maes'][z]:.2f}" for z in ZONES)
        print(
            f"[{step}] {name:<44s} | Verify={res['equal_mae']:.4f} | "
            f"vs MAKIMA:{gain_mak:+5.1f}% | {zone_str}"
        )
        return res

    def verify_table(self) -> pd.DataFrame:
        return pd.DataFrame(self.records)

    def run_unseen_audit(self, unseen_frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        audit_rows = []
        unseen_results = {}
        flat_u = None
        mak_u = None
        for name, meta in self.frozen_models.items():
            raw_s = meta["predict_fn"](unseen_frame)
            u_res = reconstruct_and_score(unseen_frame, raw_s, label=f"Unseen:{name}")
            v_res = meta["verify_res"]
            unseen_results[name] = u_res
            if "Flat" in name:
                flat_u = u_res["equal_mae"]
            if "MAKIMA" in name:
                mak_u = u_res["equal_mae"]
            gain_mak_u = 100.0 * (mak_u - u_res["equal_mae"]) / mak_u if mak_u else 0.0
            gain_flat_u = 100.0 * (flat_u - u_res["equal_mae"]) / flat_u if flat_u else 0.0
            row = {
                "Step": meta["step"],
                "Model": name,
                "Features": meta["n_features"],
                "Rounds": meta.get("n_rounds", 0),
                "Verify_MAE": v_res["equal_mae"],
                "Unseen_MAE": u_res["equal_mae"],
                "Shift_EUR": u_res["equal_mae"] - v_res["equal_mae"],
                "Unseen_vs_MAKIMA_%": gain_mak_u,
                "Unseen_vs_Flat_%": gain_flat_u,
                "Max_Viol": u_res["max_viol"],
            }
            for z in ZONES:
                row[f"U_{z}"] = u_res["zone_maes"][z]
            audit_rows.append(row)
        return pd.DataFrame(audit_rows), unseen_results
