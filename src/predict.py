"""CLI entrypoint for training/loading and evaluating the Dual-Loss electricity price upsampler on a target date."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from .config import TRAIN_END, VERIFY_END, ZONES
from .data import download_entsoe_via_energy_charts, prepare_dataset
from .evaluation import evaluate_day_intervals, reconstruct_and_score
from .features import add_adaptive_and_coupled_features, build_all_features
from .models import ElectricityPriceUpsampler, makima_spread


def main() -> None:
    parser = argparse.ArgumentParser(description="Score 60-min to 15-min electricity price upsampling on a target date.")
    parser.add_argument("--date", default="2026-11-09", help="Target unseen delivery date (YYYY-MM-DD)")
    parser.add_argument("--max-rounds", type=int, default=2500, help="Maximum boosting rounds before early stopping")
    parser.add_argument("--early-stopping-rounds", type=int, default=60, help="Early-stopping patience on projected MAE")
    parser.add_argument("--w-xgb", type=float, default=None, help="XGBoost blend weight (default 0.0 single LightGBM for 101f, 0.80 for --legacy-79f)")
    parser.add_argument("--stencil-weight", type=float, default=None, help="Online Ridge-Stencil blend weight (default 0.0 walk-forward, 0.15 frozen)")
    parser.add_argument("--walk-forward", action="store_true", help="Refit on Train + Verify at early-stopped capacities before scoring Unseen")
    parser.add_argument("--live-inference", action="store_true", help="Score --date end-to-end via predict_day_ahead using strictly < date history")
    parser.add_argument("--legacy-79f", action="store_true", help="Use the Step 5 79-feature set instead of the default Step 9/10 101-feature set")
    parser.add_argument("--cache-csv", type=Path, default=Path("data/entsoe_15min_prices.csv"), help="Path to cached 15-min CSV")
    parser.add_argument("--model-path", type=Path, default=Path("artifacts/upsampler_dual_loss.zip"), help="Path to cached fitted upsampler artifact")
    parser.add_argument("--retrain", action="store_true", help="Force retraining even if --model-path already exists")
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional path to export 96-slot predictions for --date")
    args = parser.parse_args()

    raw_df = download_entsoe_via_energy_charts(ZONES, "2025-10-01", "2026-11-18", args.cache_csv)
    df = prepare_dataset(raw_df, train_end=TRAIN_END, verify_end=VERIFY_END)
    full_df, fsets, seasonal_prior = build_all_features(df, train_end=TRAIN_END, include_pruned_traps=False)

    if args.legacy_79f:
        feat_cols = fsets["congestion"]
        w_xgb = 0.80 if args.w_xgb is None else args.w_xgb
        stencil_w = 0.0 if args.stencil_weight is None else args.stencil_weight
        xgb_extra, lgb_extra = None, None
    else:
        full_df, extra_sets = add_adaptive_and_coupled_features(full_df, zones=ZONES, exclude_zone=None)
        feat_cols = extra_sets["enhanced_101"]
        w_xgb = 0.0 if args.w_xgb is None else args.w_xgb
        stencil_w = (0.0 if args.walk_forward else 0.15) if args.stencil_weight is None else args.stencil_weight
        xgb_extra = {"min_child_weight": 15.0, "reg_lambda": 2.5}
        lgb_extra = {"min_child_samples": 50, "lambda_l2": 2.5}

    train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
    verify_df = full_df[full_df["split"] == "verify"].reset_index(drop=True)
    unseen_df = full_df[full_df["split"] == "unseen"].reset_index(drop=True)

    es_rounds = args.early_stopping_rounds if args.early_stopping_rounds > 0 else None
    if args.model_path.exists() and not args.retrain:
        upsampler = ElectricityPriceUpsampler.load(args.model_path)
        print(
            f"Loaded cached model from {args.model_path} "
            f"({len(upsampler.feature_cols_)}f, XGB={upsampler.best_rounds_xgb_}r, LGB={upsampler.best_rounds_lgb_}r, "
            f"w_xgb={upsampler.w_xgb:.2f}, stencil={upsampler.stencil_weight:.2f})"
        )
    else:
        upsampler = ElectricityPriceUpsampler(
            max_rounds=args.max_rounds,
            early_stopping_rounds=es_rounds,
            w_xgb=w_xgb,
            stencil_weight=stencil_w,
            cold_start=False,
            xgb_params=xgb_extra,
            lgb_params=lgb_extra,
        )
        upsampler.fit(train_df, feature_cols=feat_cols, val_df=verify_df)
        if args.walk_forward:
            seen_df = pd.concat([train_df, verify_df], ignore_index=True)
            upsampler.refit_fixed(seen_df)
        upsampler.save(args.model_path)
        mode_tag = "Walk-Forward Train+Verify" if args.walk_forward else "Train -> Verify Early-Stopped"
        print(
            f"Trained ({mode_tag}) & saved model to {args.model_path} "
            f"({len(upsampler.feature_cols_)}f, XGB={upsampler.best_rounds_xgb_}r, LGB={upsampler.best_rounds_lgb_}r, "
            f"w_xgb={upsampler.w_xgb:.2f}, stencil={upsampler.stencil_weight:.2f})"
        )

    ens_unseen_spread = upsampler.predict_spread(unseen_df)
    unseen_res = reconstruct_and_score(unseen_df, ens_unseen_spread, label="Unseen")
    print(
        f"\nAll 48 Unseen Days (XGB={upsampler.best_rounds_xgb_}r / LGB={upsampler.best_rounds_lgb_}r, "
        f"{upsampler.w_xgb:.0%}/{1-upsampler.w_xgb:.0%}) -> Equal-Zone MAE = {unseen_res['equal_mae']:.4f} EUR/MWh | "
        f"max_viol = {unseen_res['max_viol']:.2e}"
    )

    summary_df, _, _ = evaluate_day_intervals(
        unseen_df,
        {
            "Flat Baseline": np.zeros(len(unseen_df)),
            "MAKIMA (A=2.0)": makima_spread(unseen_df),
            "Dual-Loss Ensemble (Early-Stopped)": ens_unseen_spread,
        },
        target_date=args.date,
    )
    print(f"\n96-Interval Breakdown on {args.date} (all 4 zones):")
    print(summary_df.round(4).to_string(index=False))

    if args.live_inference:
        target_d = pd.Timestamp(args.date).normalize()
        day_truth = unseen_df[unseen_df["delivery_date"] == target_d].reset_index(drop=True)
        if day_truth.empty:
            raise ValueError(f"No rows found for target date {args.date}")
        day_hourly = day_truth[["delivery_date", "market_id", "hour_index", "hourly_price_eur_mwh"]].drop_duplicates().reset_index(drop=True)
        hist_strict = df[df["delivery_date"] < target_d].reset_index(drop=True)
        live_out = upsampler.predict_day_ahead(day_hourly, history_15m_df=hist_strict, seasonal_prior=seasonal_prior)
        live_spread = live_out["pred_price_eur_mwh"].to_numpy("float64") - day_truth["hourly_price_eur_mwh"].to_numpy("float64")
        live_res = reconstruct_and_score(day_truth, live_spread, label=f"Live({args.date})")
        print(f"Live predict_day_ahead ({args.date}, strict < {args.date} history) -> Equal-Zone MAE = {live_res['equal_mae']:.4f} EUR/MWh | max_viol = {live_res['max_viol']:.2e}")

    if args.output_csv is not None:
        day_mask = unseen_df["delivery_date"].dt.strftime("%Y-%m-%d") == str(args.date)
        day_df = unseen_df.loc[day_mask].copy()
        if day_df.empty:
            raise ValueError(f"No unseen rows found for target date {args.date}")
        day_out = day_df[["delivery_date", "market_id", "hour_index", "quarter_index", "hourly_price_eur_mwh", "price_eur_mwh"]].copy()
        day_out["pred_price_eur_mwh"] = upsampler.predict_prices(day_df)
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        day_out.to_csv(args.output_csv, index=False)
        print(f"\nExported {len(day_out)} interval predictions ({args.date}) to {args.output_csv}")


if __name__ == "__main__":
    main()
