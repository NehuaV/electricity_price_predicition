"""Baselines, subspace Dual-Loss objectives, XGBoost/LightGBM wrappers, and 2-way ensembling."""

from __future__ import annotations

import json
import pickle
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import Akima1DInterpolator
import xgboost as xgb
import lightgbm as lgb

from .config import HOURS, SEED, TRAIN_END, ZONES
from .evaluation import fast_equal_zone_mae, is_4q_aligned, project_zero_mean_4q, reconstruct_and_score
from .features import add_adaptive_and_coupled_features, build_inference_features, get_feature_sets


def makima_spread(sub_df: pd.DataFrame, amplitude: float = 2.0) -> np.ndarray:
    """Standalone MAKIMA intra-hour residual (hour-centered knots, linear boundary extrapolation)."""
    hourly = (
        sub_df[["delivery_date", "market_id", "hour_index", "hourly_price_eur_mwh"]]
        .drop_duplicates(["delivery_date", "market_id", "hour_index"])
    )
    wide = (
        hourly.pivot(index=["delivery_date", "market_id"], columns="hour_index", values="hourly_price_eur_mwh")
        .reindex(columns=HOURS)
    )
    vals = wide.to_numpy(dtype="float64")
    x = np.arange(24, dtype="float64") + 0.5
    qx = np.arange(96, dtype="float64") / 4.0 + 0.125
    sampled = Akima1DInterpolator(x, vals, axis=1, method="makima", extrapolate=True)(qx).reshape(-1, 24, 4)
    resid = (amplitude * (sampled - sampled.mean(axis=-1, keepdims=True))).reshape(-1, 96)
    row_idx = wide.index.get_indexer(pd.MultiIndex.from_arrays([sub_df["delivery_date"], sub_df["market_id"].astype(str)]))
    col_idx = (sub_df["hour_index"].to_numpy() - 1) * 4 + (sub_df["quarter_index"].to_numpy() - 1)
    return resid[row_idx, col_idx]


def make_group_projected_loss(delta: float = 1.5, hess_min: float = 0.25):
    """Vectorized 4-quarter subspace Group-Projected Pseudo-Huber gradient & Hessian."""

    def obj(preds: np.ndarray, dataset):
        labels = dataset.get_label()
        p4 = preds.reshape(-1, 4)
        y4 = labels.reshape(-1, 4)
        err = (p4 - p4.mean(axis=1, keepdims=True)) - y4
        denom = np.sqrt(1.0 + (err / delta) ** 2)
        raw_grad = (err / delta) / denom
        proj_grad = raw_grad - raw_grad.mean(axis=1, keepdims=True)
        hess = np.clip(1.0 / (denom ** 3), hess_min, 1.0)
        return proj_grad.reshape(-1), hess.reshape(-1)

    return obj


class UnifiedDualLossObjective:
    """Picklable single-model Dual-Loss callable: alpha * Pointwise + (1 - alpha) * Subspace Projected Pseudo-Huber."""

    def __init__(self, alpha: float = 0.50, delta_pt: float = 1.0, delta_proj: float = 1.5, hess_min: float = 0.25) -> None:
        self.alpha = float(alpha)
        self.delta_pt = float(delta_pt)
        self.delta_proj = float(delta_proj)
        self.hess_min = float(hess_min)

    def __call__(self, preds: np.ndarray, dataset):
        labels = dataset.get_label()
        p4 = preds.reshape(-1, 4)
        y4 = labels.reshape(-1, 4)

        err_pt = p4 - y4
        denom_pt = np.sqrt(1.0 + (err_pt / self.delta_pt) ** 2)
        grad_pt = (err_pt / self.delta_pt) / denom_pt
        hess_pt = 1.0 / (denom_pt ** 3)

        err_pr = (p4 - p4.mean(axis=1, keepdims=True)) - y4
        denom_pr = np.sqrt(1.0 + (err_pr / self.delta_proj) ** 2)
        raw_g_pr = (err_pr / self.delta_proj) / denom_pr
        grad_pr = raw_g_pr - raw_g_pr.mean(axis=1, keepdims=True)
        hess_pr = 1.0 / (denom_pr ** 3)

        grad = self.alpha * grad_pt + (1.0 - self.alpha) * grad_pr
        hess = np.clip(self.alpha * hess_pt + (1.0 - self.alpha) * hess_pr, self.hess_min, 1.0)
        return grad.reshape(-1), hess.reshape(-1)


def make_unified_dual_loss(alpha: float = 0.50, delta_pt: float = 1.0, delta_proj: float = 1.5, hess_min: float = 0.25):
    """Single-model unified Dual-Loss: alpha * Pointwise Pseudo-Huber + (1 - alpha) * Subspace Group-Projected Pseudo-Huber."""
    return UnifiedDualLossObjective(alpha=alpha, delta_pt=delta_pt, delta_proj=delta_proj, hess_min=hess_min)


def _projected_mae_metric(labels: np.ndarray, preds: np.ndarray) -> float:
    """Exact zero-mean 4-quarter projected MAE (invariant to block constant offsets)."""
    lbl = np.asarray(labels, dtype=np.float64)
    prd = np.asarray(preds, dtype=np.float64)
    if len(prd) % 4 != 0:
        raise ValueError(f"Projected MAE requires 4-quarter contiguous blocks, got length {len(prd)}")
    prd = project_zero_mean_4q(prd)
    return float(np.mean(np.abs(lbl - prd)))


def xgb_projected_mae(preds: np.ndarray, dmatrix: xgb.DMatrix) -> tuple[str, float]:
    """XGBoost custom validation metric monitoring exact 4-quarter projected MAE."""
    return "proj_mae", _projected_mae_metric(dmatrix.get_label(), preds)


def lgb_projected_mae(preds: np.ndarray, dataset: lgb.Dataset) -> tuple[str, float, bool]:
    """LightGBM custom validation metric monitoring exact 4-quarter projected MAE."""
    return "proj_mae", _projected_mae_metric(dataset.get_label(), preds), False


def fit_eval_xgb(
    tr_frame: pd.DataFrame,
    va_frame: pd.DataFrame,
    feats: list[str],
    params: dict,
    n_rounds: int = 2500,
    obj=None,
    early_stopping_rounds: int | None = 60,
    es_frame: pd.DataFrame | None = None,
):
    """Fit XGBoost with optional zero-mean projected-MAE early stopping; returns (model, va_pred, pred_fn, fit_s, best_rounds)."""
    assert is_4q_aligned(tr_frame), "tr_frame must be 4-quarter aligned (delivery_date, market_id, hour_index, quarter 1..4)"
    t0 = time.perf_counter()
    p = {"base_score": 0.0, **params}
    dtr = xgb.DMatrix(tr_frame[feats], label=tr_frame["target_spread"], enable_categorical=True)
    dva_eval = xgb.DMatrix(va_frame[feats], enable_categorical=True)
    if early_stopping_rounds is not None and early_stopping_rounds > 0:
        es_df = es_frame if es_frame is not None else va_frame
        assert is_4q_aligned(es_df), "es_frame must be 4-quarter aligned for proj_mae early stopping"
        des = xgb.DMatrix(es_df[feats], label=es_df["target_spread"], enable_categorical=True)
        model = xgb.train(
            {**p, "disable_default_eval_metric": 1},
            dtr,
            num_boost_round=n_rounds,
            obj=obj,
            evals=[(des, "val")],
            custom_metric=xgb_projected_mae,
            maximize=False,
            early_stopping_rounds=int(early_stopping_rounds),
            verbose_eval=False,
        )
        best_rounds = int(model.best_iteration + 1)
        va_pred = model.predict(dva_eval, iteration_range=(0, best_rounds))
        pred_fn = lambda d, m=model, f=list(feats), n=best_rounds: m.predict(
            xgb.DMatrix(d[f], enable_categorical=True), iteration_range=(0, n)
        )
    else:
        model = xgb.train(p, dtr, num_boost_round=n_rounds, obj=obj)
        best_rounds = int(n_rounds)
        va_pred = model.predict(dva_eval)
        pred_fn = lambda d, m=model, f=list(feats): m.predict(xgb.DMatrix(d[f], enable_categorical=True))
    fit_s = time.perf_counter() - t0
    return model, va_pred, pred_fn, fit_s, best_rounds


def fit_eval_lgb(
    tr_frame: pd.DataFrame,
    va_frame: pd.DataFrame,
    feats: list[str],
    params: dict,
    n_rounds: int = 2500,
    early_stopping_rounds: int | None = 60,
    es_frame: pd.DataFrame | None = None,
):
    """Fit LightGBM with optional zero-mean projected-MAE early stopping; returns (model, va_pred, pred_fn, fit_s, best_rounds)."""
    assert is_4q_aligned(tr_frame), "tr_frame must be 4-quarter aligned (delivery_date, market_id, hour_index, quarter 1..4)"
    t0 = time.perf_counter()
    p = {"boost_from_average": False, **params}
    dtr = lgb.Dataset(tr_frame[feats], label=tr_frame["target_spread"])
    if early_stopping_rounds is not None and early_stopping_rounds > 0:
        es_df = es_frame if es_frame is not None else va_frame
        assert is_4q_aligned(es_df), "es_frame must be 4-quarter aligned for proj_mae early stopping"
        des = lgb.Dataset(es_df[feats], label=es_df["target_spread"], reference=dtr)
        model = lgb.train(
            {**p, "metric": "None"},
            dtr,
            num_boost_round=n_rounds,
            valid_sets=[des],
            feval=lgb_projected_mae,
            callbacks=[lgb.early_stopping(int(early_stopping_rounds), first_metric_only=True, verbose=False)],
        )
        best_iter = getattr(model, "best_iteration", 0) or 0
        best_rounds = int(best_iter) if best_iter > 0 else int(n_rounds)
        va_pred = model.predict(va_frame[feats], num_iteration=best_rounds)
        pred_fn = lambda d, m=model, f=list(feats), n=best_rounds: m.predict(d[f], num_iteration=n)
    else:
        model = lgb.train(p, dtr, num_boost_round=n_rounds)
        best_rounds = int(n_rounds)
        va_pred = model.predict(va_frame[feats])
        pred_fn = lambda d, m=model, f=list(feats): m.predict(d[f])
    fit_s = time.perf_counter() - t0
    return model, va_pred, pred_fn, fit_s, best_rounds


def run_feature_stage_screen(
    cv_folds: list[tuple[str, pd.DataFrame, pd.DataFrame]],
    train_df: pd.DataFrame,
    verify_df: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    xgb_params_l1: dict,
    lgb_params_l1: dict,
    screen_rounds: int = 300,
) -> dict:
    """Fixed-round (300r, no early stopping) 3-stage feature screen to prune non-contributing traps and add TS decomposition."""
    stages = [
        ("S3a: Baseline", "base", "Initial baseline feature set"),
        ("S3b: Pruned", "pruned", "Pruned 22 low-gain / leakage-risk traps"),
        ("S3c: Pruned + TS Decomp", "decomp", "Retained +13 causal TS decomposition signals"),
    ]
    cv_rows = []
    prev_cv = None
    for stage_label, key, decision in stages:
        feats = feature_sets[key]
        fold_maes = {}
        fold_s = 0.0
        for fold_name, tr_f, va_f in cv_folds:
            _, va_p, _, s_f, _ = fit_eval_xgb(
                tr_f, va_f, feats, xgb_params_l1, n_rounds=screen_rounds, early_stopping_rounds=None
            )
            fold_maes[fold_name] = fast_equal_zone_mae(va_f, va_p)
            fold_s += s_f
        mean_cv = float(np.mean(list(fold_maes.values())))
        delta = 0.0 if prev_cv is None else mean_cv - prev_cv
        prev_cv = mean_cv
        cv_rows.append(
            {
                "Stage": f"{stage_label} ({len(feats)}f)",
                "Features": len(feats),
                "Rounds": int(screen_rounds),
                **fold_maes,
                "Mean_CV_MAE": mean_cv,
                "Delta_vs_Prev": delta,
                "Decision": decision,
                "CV_Fit_s": round(fold_s, 1),
            }
        )

    m_x73, vx73, px73, sx73, r_x73 = fit_eval_xgb(
        train_df, verify_df, feature_sets["base"], xgb_params_l1, n_rounds=screen_rounds, early_stopping_rounds=None
    )
    _, vl73, pl73, sl73, r_l73 = fit_eval_lgb(
        train_df, verify_df, feature_sets["base"], lgb_params_l1, n_rounds=screen_rounds, early_stopping_rounds=None
    )
    _, vx51, px51, sx51, r_x51 = fit_eval_xgb(
        train_df, verify_df, feature_sets["pruned"], xgb_params_l1, n_rounds=screen_rounds, early_stopping_rounds=None
    )
    _, vx64, px64, sx64, r_x64 = fit_eval_xgb(
        train_df, verify_df, feature_sets["decomp"], xgb_params_l1, n_rounds=screen_rounds, early_stopping_rounds=None
    )
    _, vl64, pl64, sl64, r_l64 = fit_eval_lgb(
        train_df, verify_df, feature_sets["decomp"], lgb_params_l1, n_rounds=screen_rounds, early_stopping_rounds=None
    )

    raw_gain = m_x73.get_score(importance_type="gain")
    gain_series = pd.Series(
        {f: float(raw_gain.get(f, 0.0)) for f in feature_sets["base"]}, dtype="float64"
    ).sort_values(ascending=True)

    return {
        "cv_summary_df": pd.DataFrame(cv_rows),
        "gain_series": gain_series,
        "verify_runs": {
            f"XGBoost (73f, {screen_rounds}r L1)": (vx73, px73, len(feature_sets["base"]), sx73, r_x73),
            f"LightGBM (73f, {screen_rounds}r L1)": (vl73, pl73, len(feature_sets["base"]), sl73, r_l73),
            f"XGBoost (51f Pruned, {screen_rounds}r L1)": (vx51, px51, len(feature_sets["pruned"]), sx51, r_x51),
            f"XGBoost (64f Decomp, {screen_rounds}r L1)": (vx64, px64, len(feature_sets["decomp"]), sx64, r_x64),
            f"LightGBM (64f Decomp, {screen_rounds}r L1)": (vl64, pl64, len(feature_sets["decomp"]), sl64, r_l64),
        },
    }


def sweep_2way_ensemble(
    preds_xgb: np.ndarray,
    preds_lgb: np.ndarray,
    eval_frame: pd.DataFrame,
    step: float = 0.05,
    min_weight: float = 0.20,
) -> tuple[float, float, pd.DataFrame]:
    """Grid-search convex blend weight w (XGB) and 1-w (LGB) using fast NumPy 4-quarter projection."""
    weights = np.round(np.arange(0.0, 1.0 + 1e-9, step), 4)
    records = []
    for wx in weights:
        wl = round(float(1.0 - wx), 4)
        blend = wx * preds_xgb + wl * preds_lgb
        mae = fast_equal_zone_mae(eval_frame, blend)
        records.append({"w_xgb": float(wx), "w_lgb": wl, "mae": mae})

    grid_df = pd.DataFrame(records)
    eligible = grid_df[(grid_df["w_xgb"] >= min_weight - 1e-9) & (grid_df["w_lgb"] >= min_weight - 1e-9)]
    best_row = eligible.loc[eligible["mae"].idxmin()]
    return float(best_row["w_xgb"]), float(best_row["mae"]), grid_df


def calibrate_makima_amplitude(
    train_df: pd.DataFrame,
    amplitudes: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5),
) -> pd.DataFrame:
    """Empirically calibrate MAKIMA intra-hour residual scaling amplitude A on Train data."""
    unit_resid = makima_spread(train_df, amplitude=1.0)
    rows = []
    for amp in amplitudes:
        res = reconstruct_and_score(train_df, amp * unit_resid, label=f"MAKIMA(A={amp})")
        rows.append({"Amplitude_A": amp, "Train_MAE": res["equal_mae"], **res["zone_maes"]})
    return pd.DataFrame(rows)


def calibrate_ridge_stencil_and_blend(
    base_df: pd.DataFrame,
    gbdt_verify_spread: np.ndarray,
    prior_slopes: tuple[float, ...] = (1.0, 1.45, 2.0),
    halflives: tuple[float, ...] = (14.0, 21.0, 28.0),
    stencil_weights: tuple[float, ...] = (0.0, 0.10, 0.15, 0.20, 0.25),
) -> pd.DataFrame:
    """Validate Step 9 heuristic hyperparameters (`prior_slope`, `stencil_halflife`, `stencil_weight`) strictly on Seen Verify."""
    seen_df = base_df[base_df["split"] != "unseen"].reset_index(drop=True)
    va_mask = (seen_df["split"] == "verify").to_numpy()
    va_sub = seen_df.loc[va_mask].reset_index(drop=True)
    rows = []
    for ps in prior_slopes:
        for hl in halflives:
            cand_df, _ = add_adaptive_and_coupled_features(seen_df, zones=ZONES, exclude_zone=None, prior_slope=ps, stencil_halflife=hl)
            st_va = cand_df.loc[va_mask, "causal_ridge_stencil_pred"].to_numpy("float64")
            st_mae = reconstruct_and_score(va_sub, st_va, label=f"stencil({ps},{hl})")["equal_mae"]
            for sw in stencil_weights:
                blend_va = (1.0 - sw) * gbdt_verify_spread + sw * st_va
                bl_mae = reconstruct_and_score(va_sub, blend_va, label=f"blend({ps},{hl},{sw})")["equal_mae"]
                rows.append({
                    "Prior_Slope": float(ps),
                    "Stencil_HalfLife": float(hl),
                    "Stencil_Weight": float(sw),
                    "Stencil_Only_Verify_MAE": float(st_mae),
                    "Hybrid_Verify_MAE": float(bl_mae),
                })
    return pd.DataFrame(rows).sort_values("Hybrid_Verify_MAE").reset_index(drop=True)


class ElectricityPriceUpsampler:
    """Production estimator combining Dual-Loss XGBoost + LightGBM with exact zero-mean projection."""

    def __init__(
        self,
        max_rounds: int = 2500,
        early_stopping_rounds: int | None = 60,
        n_rounds: int | None = None,
        w_xgb: float = 0.80,
        stencil_weight: float = 0.0,
        cold_start: bool = False,
        xgb_params: dict | None = None,
        lgb_params: dict | None = None,
    ) -> None:
        self.max_rounds = int(n_rounds if n_rounds is not None else max_rounds)
        self.early_stopping_rounds = early_stopping_rounds
        self.w_xgb = float(w_xgb)
        self.stencil_weight = float(stencil_weight)
        self.cold_start = bool(cold_start)
        self.dual_obj = make_unified_dual_loss(alpha=0.50, delta_pt=1.0, delta_proj=1.5, hess_min=0.25)
        default_depth = 6 if cold_start else 7
        self.xgb_params = {
            "tree_method": "hist",
            "max_depth": default_depth,
            "learning_rate": 0.035,
            "min_child_weight": 10.0,
            "subsample": 0.85,
            "colsample_bytree": 0.75,
            "reg_lambda": 1.5,
            "seed": SEED,
            "nthread": 8,
            **(xgb_params or {}),
        }
        self.lgb_params = {
            "learning_rate": 0.035,
            "num_leaves": 47 if cold_start else 63,
            "max_depth": default_depth,
            "min_child_samples": 45,
            "feature_fraction": 0.75,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "lambda_l2": 1.5,
            "cat_smooth": 50.0,
            "min_data_per_group": 500,
            "seed": SEED,
            "deterministic": True,
            "verbose": -1,
            "num_threads": 8,
            "objective": self.dual_obj,
            **(lgb_params or {}),
        }
        self.feature_cols_: list[str] = []
        self.xgb_model_: xgb.Booster | None = None
        self.lgb_model_: lgb.Booster | None = None
        self.best_rounds_xgb_: int = 0
        self.best_rounds_lgb_: int = 0

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str] | None = None,
        val_df: pd.DataFrame | None = None,
    ) -> "ElectricityPriceUpsampler":
        """Fit both Dual-Loss GBDT models on zero-mean intra-hour spread targets with optional early stopping."""
        if feature_cols is None:
            fsets = get_feature_sets(list(train_df.columns))
            feature_cols = fsets["cold_start" if self.cold_start else "congestion"]
        self.feature_cols_ = list(feature_cols)

        use_es = self.early_stopping_rounds is not None and self.early_stopping_rounds > 0
        if use_es and val_df is None:
            dates = np.sort(train_df["delivery_date"].unique())
            n_val = max(1, int(round(0.15 * len(dates))))
            if n_val >= len(dates):
                tr_sub, va_sub = train_df, train_df
            else:
                val_dates = set(dates[-n_val:])
                val_mask = train_df["delivery_date"].isin(val_dates)
                tr_sub = train_df.loc[~val_mask]
                va_sub = train_df.loc[val_mask]
        else:
            tr_sub, va_sub = train_df, val_df

        eval_ref = va_sub if va_sub is not None else tr_sub
        if self.w_xgb > 0.0:
            self.xgb_model_, _, _, _, self.best_rounds_xgb_ = fit_eval_xgb(
                tr_sub,
                eval_ref,
                self.feature_cols_,
                self.xgb_params,
                n_rounds=self.max_rounds,
                obj=self.dual_obj,
                early_stopping_rounds=self.early_stopping_rounds,
                es_frame=va_sub,
            )
        else:
            self.xgb_model_, self.best_rounds_xgb_ = None, 0

        if self.w_xgb < 1.0:
            self.lgb_model_, _, _, _, self.best_rounds_lgb_ = fit_eval_lgb(
                tr_sub,
                eval_ref,
                self.feature_cols_,
                self.lgb_params,
                n_rounds=self.max_rounds,
                early_stopping_rounds=self.early_stopping_rounds,
                es_frame=va_sub,
            )
        else:
            self.lgb_model_, self.best_rounds_lgb_ = None, 0
        return self

    def refit_fixed(self, seen_df: pd.DataFrame) -> "ElectricityPriceUpsampler":
        """Refit enabled Dual-Loss GBDT model(s) on combined seen history at the already locked early-stopped capacities."""
        assert self.feature_cols_, "Call fit() first"
        if self.w_xgb > 0.0:
            assert self.best_rounds_xgb_ > 0, "Missing best_rounds_xgb_; call fit() first"
            self.xgb_model_, _, _, _, self.best_rounds_xgb_ = fit_eval_xgb(
                seen_df, seen_df, self.feature_cols_, self.xgb_params, n_rounds=self.best_rounds_xgb_, obj=self.dual_obj, early_stopping_rounds=None
            )
        if self.w_xgb < 1.0:
            assert self.best_rounds_lgb_ > 0, "Missing best_rounds_lgb_; call fit() first"
            self.lgb_model_, _, _, _, self.best_rounds_lgb_ = fit_eval_lgb(
                seen_df, seen_df, self.feature_cols_, self.lgb_params, n_rounds=self.best_rounds_lgb_, early_stopping_rounds=None
            )
        return self

    def predict_spread(self, df: pd.DataFrame) -> np.ndarray:
        """Predict raw unprojected intra-hour spreads (plus optional causal Ridge-Stencil blend)."""
        assert self.xgb_model_ is not None or self.lgb_model_ is not None, "Call fit() before predict()"
        if self.w_xgb <= 0.0:
            assert self.lgb_model_ is not None
            gbdt_s = self.lgb_model_.predict(df[self.feature_cols_], num_iteration=self.best_rounds_lgb_) if self.best_rounds_lgb_ > 0 else self.lgb_model_.predict(df[self.feature_cols_])
        elif self.w_xgb >= 1.0:
            assert self.xgb_model_ is not None
            dx = xgb.DMatrix(df[self.feature_cols_], enable_categorical=True)
            gbdt_s = self.xgb_model_.predict(dx, iteration_range=(0, self.best_rounds_xgb_)) if self.best_rounds_xgb_ > 0 else self.xgb_model_.predict(dx)
        else:
            assert self.xgb_model_ is not None and self.lgb_model_ is not None
            dx = xgb.DMatrix(df[self.feature_cols_], enable_categorical=True)
            px = self.xgb_model_.predict(dx, iteration_range=(0, self.best_rounds_xgb_)) if self.best_rounds_xgb_ > 0 else self.xgb_model_.predict(dx)
            pl = self.lgb_model_.predict(df[self.feature_cols_], num_iteration=self.best_rounds_lgb_) if self.best_rounds_lgb_ > 0 else self.lgb_model_.predict(df[self.feature_cols_])
            gbdt_s = self.w_xgb * px + (1.0 - self.w_xgb) * pl
        if self.stencil_weight > 0.0 and "causal_ridge_stencil_pred" in df.columns:
            return (1.0 - self.stencil_weight) * gbdt_s + self.stencil_weight * df["causal_ridge_stencil_pred"].to_numpy("float64")
        return gbdt_s

    def predict_prices(self, df: pd.DataFrame) -> np.ndarray:
        """Project spreads onto the zero-mean subspace and reconstruct exact hourly-conserving 15-min prices."""
        raw_s = self.predict_spread(df)
        hourly = df["hourly_price_eur_mwh"].to_numpy("float64")
        if is_4q_aligned(df):
            pred_price = hourly + project_zero_mean_4q(raw_s)
            recon_h = pred_price.reshape(-1, 4).mean(axis=1).repeat(4)
        else:
            tmp = pd.DataFrame({
                "delivery_date": df["delivery_date"].to_numpy(),
                "market_id": df["market_id"].to_numpy(),
                "hour_index": df["hour_index"].to_numpy(),
                "raw_s": raw_s,
            })
            h_mean = tmp.groupby(["delivery_date", "market_id", "hour_index"], observed=True)["raw_s"].transform("mean").to_numpy()
            pred_price = hourly + (raw_s - h_mean)
            tmp["pred_price"] = pred_price
            recon_h = tmp.groupby(["delivery_date", "market_id", "hour_index"], observed=True)["pred_price"].transform("mean").to_numpy()
        max_viol = float(np.max(np.abs(recon_h - hourly)))
        assert max_viol <= 1e-4, f"Hourly conservation violated: {max_viol:.2e}"
        return pred_price

    def predict_day_ahead(
        self,
        target_hourly_df: pd.DataFrame,
        history_15m_df: pd.DataFrame,
        seasonal_prior: pd.DataFrame,
        exclude_zone: str | None = None,
        neighbor_same_day_15m_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Run end-to-end day-ahead prediction from hourly schedules and past 15-min history."""
        needs_adaptive = any(
            c.startswith(("makima_", "nbr_coupled_", "ewm_", "causal_ridge_"))
            for c in self.feature_cols_
        )
        inferred_excl = exclude_zone
        if needs_adaptive and inferred_excl is None and "CH" in set(target_hourly_df["market_id"].astype(str).unique()):
            inferred_excl = "CH"

        inf_df = build_inference_features(
            target_hourly_df,
            history_15m_df=history_15m_df,
            seasonal_prior=seasonal_prior,
            include_pruned_traps=False,
            include_adaptive=needs_adaptive,
            exclude_zone=inferred_excl,
            neighbor_same_day_15m_df=neighbor_same_day_15m_df,
        )
        out = inf_df[["delivery_date", "market_id", "hour_index", "quarter_index", "hourly_price_eur_mwh"]].copy()
        out["pred_price_eur_mwh"] = self.predict_prices(inf_df)
        return out

    def save(self, path: Path) -> Path:
        """Persist fitted upsampler as a portable native-booster ZIP archive with schema metadata (no pickle)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "format_version": 2,
            "xgboost_version": xgb.__version__,
            "lightgbm_version": lgb.__version__,
            "max_rounds": self.max_rounds,
            "early_stopping_rounds": self.early_stopping_rounds,
            "w_xgb": self.w_xgb,
            "stencil_weight": self.stencil_weight,
            "cold_start": self.cold_start,
            "best_rounds_xgb": self.best_rounds_xgb_,
            "best_rounds_lgb": self.best_rounds_lgb_,
            "feature_cols": self.feature_cols_,
            "dual_loss": {
                "alpha": self.dual_obj.alpha,
                "delta_pt": self.dual_obj.delta_pt,
                "delta_proj": self.dual_obj.delta_proj,
                "hess_min": self.dual_obj.hess_min,
            },
            "xgb_params": self.xgb_params,
            "lgb_params": {k: v for k, v in self.lgb_params.items() if k != "objective"},
        }
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("metadata.json", json.dumps(meta, indent=2))
            if self.xgb_model_ is not None:
                zf.writestr("xgb_model.json", bytes(self.xgb_model_.save_raw(raw_format="json")))
            if self.lgb_model_ is not None:
                zf.writestr("lgb_model.txt", self.lgb_model_.model_to_string())
        return path

    @classmethod
    def load(cls, path: Path) -> "ElectricityPriceUpsampler":
        """Load fitted upsampler from a portable native ZIP archive (or legacy pickle fallback)."""
        path = Path(path)
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path, "r") as zf:
                meta = json.loads(zf.read("metadata.json").decode("utf-8"))
                dl = meta["dual_loss"]
                obj = cls(
                    max_rounds=meta["max_rounds"],
                    early_stopping_rounds=meta["early_stopping_rounds"],
                    w_xgb=meta["w_xgb"],
                    stencil_weight=meta["stencil_weight"],
                    cold_start=meta["cold_start"],
                    xgb_params=meta["xgb_params"],
                    lgb_params=meta["lgb_params"],
                )
                obj.dual_obj = UnifiedDualLossObjective(**dl)
                obj.lgb_params["objective"] = obj.dual_obj
                obj.feature_cols_ = list(meta["feature_cols"])
                obj.best_rounds_xgb_ = int(meta["best_rounds_xgb"])
                obj.best_rounds_lgb_ = int(meta["best_rounds_lgb"])
                if "xgb_model.json" in zf.namelist():
                    booster = xgb.Booster()
                    booster.load_model(bytearray(zf.read("xgb_model.json")))
                    obj.xgb_model_ = booster
                if "lgb_model.txt" in zf.namelist():
                    obj.lgb_model_ = lgb.Booster(model_str=zf.read("lgb_model.txt").decode("utf-8"))
                return obj

        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj
