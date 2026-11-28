"""CLI for estimating 15-minute Swiss (or EU) electricity prices from hourly schedules."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

from .config import TRAIN_END, VERIFY_END, ZONES
from .data import download_entsoe_via_energy_charts, prepare_dataset
from .evaluation import evaluate_day_intervals, reconstruct_and_score
from .features import add_adaptive_and_coupled_features, build_all_features, build_swiss_showcase_hourly
from .models import ElectricityPriceUpsampler, makima_spread


def _get_mode_config(mode: str, extra_sets: dict[str, list[str]]) -> tuple[list[str], float, bool, dict | None, dict]:
    """Return `(feature_cols, w_xgb, cold_start, xgb_params, lgb_params)` for the chosen mode."""
    if mode in ("swiss-sdac", "swiss-pre-sdac"):
        feat_key = "cold_start_sdac" if mode == "swiss-sdac" else "cold_start_coupled"
        xgb_extra = {"min_child_weight": 20.0, "reg_lambda": 4.0, "max_depth": 6}
        lgb_extra = {"min_child_samples": 50, "lambda_l2": 4.0, "num_leaves": 47, "max_depth": 6}
        return extra_sets[feat_key], 0.50, True, xgb_extra, lgb_extra
    lgb_extra = {"min_child_samples": 50, "lambda_l2": 2.5}
    return extra_sets["enhanced_101"], 0.0, False, None, lgb_extra


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Estimate 15-minute electricity prices from 24 hourly prices and neighboring 15-min data."
    )
    parser.add_argument(
        "--mode",
        choices=["swiss-sdac", "swiss-pre-sdac", "eu-history"],
        default="swiss-sdac",
        help="swiss-sdac: 89f with neighbors' same-day 15m spreads (default); "
             "swiss-pre-sdac: 88f with <D neighbor history only; "
             "eu-history: 101f LightGBM using each zone's own 15m history",
    )
    parser.add_argument("--date", default="2026-11-09", help="Target delivery date (YYYY-MM-DD)")
    parser.add_argument("--max-rounds", type=int, default=2500, help="Max boosting rounds before early stopping")
    parser.add_argument("--early-stopping-rounds", type=int, default=60, help="Early-stopping patience on proj_mae")
    parser.add_argument("--no-walk-forward", action="store_true", help="Keep model frozen at Train end instead of refitting Train+Val")
    parser.add_argument("--try-live-ch", action="store_true", help="Attempt to fetch official CH hourly prices from Energy-Charts")
    parser.add_argument("--cache-csv", type=Path, default=Path("data/entsoe_15min_prices.csv"), help="Cached 15-min EU CSV path")
    parser.add_argument("--model-path", type=Path, default=None, help="Model artifact ZIP path (defaults to artifacts/upsampler_<mode>.zip)")
    parser.add_argument("--retrain", action="store_true", help="Force retraining even if the artifact already exists")
    parser.add_argument("--output-csv", type=Path, default=None, help="Optional CSV output path for the 96 predicted slots")
    args = parser.parse_args()

    model_path = args.model_path or Path(f"artifacts/upsampler_{args.mode.replace('-', '_')}.zip")
    walk_forward = not args.no_walk_forward

    raw_df = download_entsoe_via_energy_charts(ZONES, "2025-10-01", "2026-11-18", args.cache_csv)
    df = prepare_dataset(raw_df, train_end=TRAIN_END, verify_end=VERIFY_END)
    base_df, _, seasonal_prior = build_all_features(df, train_end=TRAIN_END, include_pruned_traps=False)
    enh_df, extra_sets = add_adaptive_and_coupled_features(base_df, zones=ZONES, exclude_zone=None)

    feat_cols, w_xgb, cold_start, xgb_extra, lgb_extra = _get_mode_config(args.mode, extra_sets)
    train_df = enh_df[enh_df["split"] == "train"].reset_index(drop=True)
    verify_df = enh_df[enh_df["split"] == "verify"].reset_index(drop=True)
    unseen_df = enh_df[enh_df["split"] == "unseen"].reset_index(drop=True)

    es_rounds = args.early_stopping_rounds if args.early_stopping_rounds > 0 else None
    if model_path.exists() and not args.retrain:
        model = ElectricityPriceUpsampler.load(model_path)
        if len(model.feature_cols_) != len(feat_cols) or set(model.feature_cols_) != set(feat_cols):
            raise ValueError(
                f"Cached model {model_path} ({len(model.feature_cols_)}f) does not match --mode {args.mode} ({len(feat_cols)}f). "
                "Re-run with --retrain or pass a matching --model-path."
            )
        print(
            f"Loaded {model_path} ({args.mode}, {len(model.feature_cols_)}f, "
            f"XGB={model.best_rounds_xgb_}r, LGB={model.best_rounds_lgb_}r)"
        )
    else:
        model = ElectricityPriceUpsampler(
            max_rounds=args.max_rounds,
            early_stopping_rounds=es_rounds,
            w_xgb=w_xgb,
            stencil_weight=0.0,
            cold_start=cold_start,
            xgb_params=xgb_extra,
            lgb_params=lgb_extra,
        ).fit(train_df, feature_cols=feat_cols, val_df=verify_df)
        if walk_forward:
            seen_df = pd.concat([train_df, verify_df], ignore_index=True)
            model.refit_fixed(seen_df)
        model.save(model_path)
        tag = "walk-forward Train+Val" if walk_forward else "frozen Train->Val"
        print(
            f"Trained ({args.mode}, {tag}) & saved {model_path} "
            f"({len(model.feature_cols_)}f, XGB={model.best_rounds_xgb_}r, LGB={model.best_rounds_lgb_}r)"
        )

    target_d = pd.Timestamp(args.date).normalize()
    if args.mode in ("swiss-sdac", "swiss-pre-sdac"):
        ch_hourly, ch_source = build_swiss_showcase_hourly(raw_df, target_date=target_d, try_live_api=args.try_live_ch)
        print(f"CH hourly input: {ch_source}")
        hist_strict = df[df["delivery_date"] < target_d].reset_index(drop=True)
        nbr_same_day = df[df["delivery_date"] == target_d].reset_index(drop=True) if args.mode == "swiss-sdac" else None
        out = model.predict_day_ahead(
            ch_hourly,
            history_15m_df=hist_strict,
            seasonal_prior=seasonal_prior,
            exclude_zone="CH",
            neighbor_same_day_15m_df=nbr_same_day,
        )
        ch_day = out[(out["market_id"] == "CH") & (out["delivery_date"] == target_d)].reset_index(drop=True)
        max_viol = float(np.max(np.abs(
            ch_day.groupby("hour_index")["pred_price_eur_mwh"].mean()
            - ch_day.groupby("hour_index")["hourly_price_eur_mwh"].mean()
        )))
        ch_day["makima_2x_eur_mwh"] = ch_day["hourly_price_eur_mwh"] + makima_spread(ch_day, amplitude=2.0)
        print(
            f"CH {target_d.date()} (96 slots) | Mean={ch_day['hourly_price_eur_mwh'].mean():.2f} EUR/MWh | "
            f"Max hourly mean error={max_viol:.2e} EUR/MWh"
        )
        print("Note: CH has no 15-min ground truth in this dataset; see the notebook LOZO table for validated accuracy.")
        if args.output_csv is not None:
            args.output_csv.parent.mkdir(parents=True, exist_ok=True)
            ch_day.to_csv(args.output_csv, index=False)
            print(f"Saved {len(ch_day)} CH intervals to {args.output_csv}")
        return

    # EU own-history benchmark mode (101f)
    pred_s = model.predict_spread(unseen_df)
    res = reconstruct_and_score(unseen_df, pred_s, label="Unseen")
    print(f"All 48 unseen days (eu-history, 101f) -> MAE={res['equal_mae']:.4f} EUR/MWh | max_viol={res['max_viol']:.2e}")
    summary_df, _, _ = evaluate_day_intervals(
        unseen_df,
        {
            "Flat Hourly": np.zeros(len(unseen_df)),
            "MAKIMA (A=2.0)": makima_spread(unseen_df, amplitude=2.0),
            "Own-history (101f LGB)": pred_s,
        },
        target_date=target_d,
    )
    print(f"\n96-interval breakdown on {target_d.date()} (all 4 EU zones):")
    print(summary_df.round(4).to_string(index=False))
    if args.output_csv is not None:
        day_df = unseen_df[unseen_df["delivery_date"] == target_d].copy()
        day_out = day_df[["delivery_date", "market_id", "hour_index", "quarter_index", "hourly_price_eur_mwh", "price_eur_mwh"]].copy()
        day_out["pred_price_eur_mwh"] = model.predict_prices(day_df)
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        day_out.to_csv(args.output_csv, index=False)
        print(f"Saved {len(day_out)} EU intervals to {args.output_csv}")


if __name__ == "__main__":
    main()
