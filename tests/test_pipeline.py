"""Unit tests for causal features, inference parity, congestion math, projection, Dual-Loss, and 96-slot day evaluation."""

import zipfile
import numpy as np
import pandas as pd
import pytest

from src.config import ZONES
from src.data import load_entsoe_manual_csv, prepare_dataset
from src.evaluation import evaluate_day_intervals, is_4q_aligned, reconstruct_and_score, summarize_vs_baseline
from src.features import add_adaptive_and_coupled_features, build_all_features, build_inference_features, build_swiss_showcase_hourly
from src.models import (
    ElectricityPriceUpsampler,
    calibrate_makima_amplitude,
    calibrate_ridge_stencil_and_blend,
    fit_eval_lgb,
    fit_eval_xgb,
    make_unified_dual_loss,
    sweep_2way_ensemble,
)


def _make_synthetic_dataset(n_days: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2026-07-24", periods=n_days, freq="D")
    rows = []
    for d in dates:
        for z_i, z in enumerate(ZONES):
            base_curve = 60.0 + 10.0 * z_i + 15.0 * np.sin(np.linspace(0, 2 * np.pi, 24))
            for h in range(1, 25):
                q_noise = rng.normal(0.0, 4.0, size=4)
                for q in range(1, 5):
                    rows.append({
                        "delivery_date": d.strftime("%Y-%m-%d"),
                        "hour_index": h,
                        "quarter_index": q,
                        "market_id": z,
                        "price_eur_mwh": float(base_curve[h - 1] + q_noise[q - 1]),
                    })
    return pd.DataFrame(rows)


def test_zero_leakage_perturbation():
    raw = _make_synthetic_dataset(12)
    df = prepare_dataset(raw, train_end=pd.Timestamp("2026-07-31"), verify_end=pd.Timestamp("2026-08-03"))
    full_a, fsets, _ = build_all_features(df, train_end=pd.Timestamp("2026-07-31"))

    probe_date = pd.Timestamp("2026-08-02")
    pert = df.copy()
    mask = pert["delivery_date"] == probe_date
    pert.loc[mask, "price_eur_mwh"] += np.where(pert.loc[mask, "quarter_index"] % 2 == 1, 50.0, -50.0)
    full_b, _, _ = build_all_features(pert, train_end=pd.Timestamp("2026-07-31"))

    feats = fsets["congestion"]
    a_day = full_a[full_a["delivery_date"] == probe_date][feats]
    b_day = full_b[full_b["delivery_date"] == probe_date][feats]
    num_cols = [c for c in feats if not isinstance(a_day[c].dtype, pd.CategoricalDtype)]
    diff_max = float(np.nanmax(np.abs(a_day[num_cols].to_numpy("float64") - b_day[num_cols].to_numpy("float64"))))
    assert diff_max < 1e-10


def test_inference_features_match_backtest_exactly():
    raw = _make_synthetic_dataset(12)
    df = prepare_dataset(raw, train_end=pd.Timestamp("2026-07-31"), verify_end=pd.Timestamp("2026-08-03"))
    full_bt, fsets, prior = build_all_features(df, train_end=pd.Timestamp("2026-07-31"))

    target_date = pd.Timestamp("2026-08-02")
    target_hourly = (
        df[df["delivery_date"] == target_date][["delivery_date", "market_id", "hour_index", "hourly_price_eur_mwh"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    inf_df = build_inference_features(target_hourly, history_15m_df=df, seasonal_prior=prior)

    feats = fsets["congestion"]
    assert (len(fsets["base"]), len(fsets["pruned"]), len(fsets["decomp"]), len(fsets["congestion"]), len(fsets["cold_start"])) == (73, 51, 64, 79, 54)
    bt_day = full_bt[full_bt["delivery_date"] == target_date].reset_index(drop=True)
    num_cols = [c for c in feats if not isinstance(bt_day[c].dtype, pd.CategoricalDtype)]
    np.testing.assert_allclose(
        bt_day[num_cols].to_numpy("float64"),
        inf_df[num_cols].to_numpy("float64"),
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_congestion_forward_diff_and_curvature_signs():
    raw = _make_synthetic_dataset(4)
    df = prepare_dataset(raw, train_end=pd.Timestamp("2026-07-26"), verify_end=pd.Timestamp("2026-07-27"))
    full_df, _, _ = build_all_features(df, train_end=pd.Timestamp("2026-07-26"))

    sub = full_df[(full_df["delivery_date"] == pd.Timestamp("2026-07-26")) & (full_df["market_id"] == "DE-LU")].drop_duplicates("hour_index").sort_values("hour_index")
    sp = sub["h_spread_vs_system"].to_numpy()
    np.testing.assert_allclose(sub["cong_spread_grad_prev"].to_numpy()[1:], sp[1:] - sp[:-1], atol=1e-12)
    np.testing.assert_allclose(sub["cong_spread_grad_next"].to_numpy()[:-1], sp[1:] - sp[:-1], atol=1e-12)
    np.testing.assert_allclose(sub["cong_spread_curvature"].to_numpy()[1:-1], sp[2:] - 2.0 * sp[1:-1] + sp[:-2], atol=1e-12)


def test_fast_numpy_projection_and_score_parity():
    raw = _make_synthetic_dataset(4)
    df = prepare_dataset(raw, train_end=pd.Timestamp("2026-07-26"), verify_end=pd.Timestamp("2026-07-27"))
    assert is_4q_aligned(df)
    rng = np.random.default_rng(7)
    raw_pred = rng.normal(0.0, 5.0, size=len(df))
    res_fast = reconstruct_and_score(df, raw_pred, label="fast")
    perm = rng.permutation(len(df))
    res_slow = reconstruct_and_score(df.iloc[perm].reset_index(drop=True), raw_pred[perm], label="shuffled")
    assert np.isclose(res_fast["equal_mae"], res_slow["equal_mae"], atol=1e-12)
    assert res_fast["max_viol"] <= 1e-12


def test_manual_entsoe_csv_loader(tmp_path):
    csv_file = tmp_path / "manual_de.csv"
    ts_range = pd.date_range("2026-07-01 00:00", periods=96, freq="15min", tz="Europe/Zurich")
    mtu = [f"{t.strftime('%d.%m.%Y %H:%M')} - {(t + pd.Timedelta(minutes=15)).strftime('%d.%m.%Y %H:%M')}" for t in ts_range]
    pd.DataFrame({"MTU (CET/CEST)": mtu, "Day-ahead Price [EUR/MWh]": np.linspace(50.0, 90.0, 96)}).to_csv(csv_file, index=False)
    loaded = load_entsoe_manual_csv(csv_file, market_id="DE-LU")
    assert len(loaded) == 96
    assert list(loaded.columns) == ["timestamp_utc", "delivery_date", "hour_index", "quarter_index", "market_id", "price_eur_mwh"]


def test_unified_dual_loss_finite_difference_gradient():
    rng = np.random.default_rng(123)
    p, y = rng.normal(0.0, 4.0, size=(3, 4)), rng.normal(0.0, 4.0, size=(3, 4))

    class _Dummy:
        def get_label(self):
            return y.ravel()

    alpha, d_pt, d_proj = 0.50, 1.0, 1.5
    obj = make_unified_dual_loss(alpha=alpha, delta_pt=d_pt, delta_proj=d_proj, hess_min=0.0)
    g_ana, h_ana = obj(p.ravel(), _Dummy())

    def val(pv):
        p4 = pv.reshape(-1, 4)
        e_pt = p4 - y
        e_pr = (p4 - p4.mean(axis=1, keepdims=True)) - y
        return float(alpha * d_pt * np.sum(np.sqrt(1.0 + (e_pt / d_pt) ** 2) - 1.0) + (1.0 - alpha) * d_proj * np.sum(np.sqrt(1.0 + (e_pr / d_proj) ** 2) - 1.0))

    eps = 1e-6
    g_num = np.zeros_like(g_ana)
    p_flat = p.ravel()
    for i in range(len(p_flat)):
        dp = np.zeros_like(p_flat)
        dp[i] = eps
        g_num[i] = (val(p_flat + dp) - val(p_flat - dp)) / (2.0 * eps)
    np.testing.assert_allclose(g_ana, g_num, atol=1e-6)
    assert np.all((h_ana >= 0.0) & (h_ana <= 1.0))


def test_sweep_2way_ensemble_respects_bounds():
    raw = _make_synthetic_dataset(4)
    df = prepare_dataset(raw, train_end=pd.Timestamp("2026-07-26"), verify_end=pd.Timestamp("2026-07-27"))
    target = df["target_spread"].to_numpy()
    pert = np.tile([1.0, -1.0, 1.0, -1.0], len(df) // 4)
    w_best, mae_best, grid_df = sweep_2way_ensemble(target + pert, target - pert, df, step=0.1, min_weight=0.20)
    assert np.isclose(w_best, 0.50, atol=1e-6)
    assert mae_best < 1e-12
    assert len(grid_df) == 11


def test_evaluate_day_intervals_96_slots():
    raw = _make_synthetic_dataset(4)
    df = prepare_dataset(raw, train_end=pd.Timestamp("2026-07-25"), verify_end=pd.Timestamp("2026-07-26"))
    unseen = df[df["split"] == "unseen"].reset_index(drop=True)
    target_d = unseen["delivery_date"].min()
    summary_df, slot_96_df, hour_24_df = evaluate_day_intervals(
        unseen,
        {
            "Flat": np.zeros(len(unseen)),
            "MAKIMA": np.zeros(len(unseen)),
            "Perfect": unseen["target_spread"].to_numpy(),
        },
        target_date=target_d,
    )
    assert len(slot_96_df) == 96
    assert len(hour_24_df) == 24
    assert len(summary_df) == 3
    perf_row = summary_df[summary_df["Model"] == "Perfect"].iloc[0]
    assert perf_row["Overall_MAE"] < 1e-12
    assert perf_row["Max_Viol"] <= 1e-12


def test_calibrate_makima_amplitude():
    raw = _make_synthetic_dataset(4)
    df = prepare_dataset(raw, train_end=pd.Timestamp("2026-07-26"), verify_end=pd.Timestamp("2026-07-27"))
    amp_df = calibrate_makima_amplitude(df, amplitudes=(1.0, 2.0))
    assert list(amp_df["Amplitude_A"]) == [1.0, 2.0]
    assert np.isfinite(amp_df["Train_MAE"]).all()


def test_fit_eval_early_stopping_and_fixed_rounds():
    raw = _make_synthetic_dataset(12)
    df = prepare_dataset(raw, train_end=pd.Timestamp("2026-07-31"), verify_end=pd.Timestamp("2026-08-03"))
    full_df, fsets, _ = build_all_features(df, train_end=pd.Timestamp("2026-07-31"), include_pruned_traps=False)
    tr_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
    va_df = full_df[full_df["split"] == "verify"].reset_index(drop=True)
    feats = fsets["decomp"]
    dual_obj = make_unified_dual_loss()

    _, va_px_es, _, _, rx_es = fit_eval_xgb(
        tr_df, va_df, feats,
        {"tree_method": "hist", "max_depth": 4, "learning_rate": 0.1, "seed": 42, "nthread": 2},
        n_rounds=30, obj=dual_obj, early_stopping_rounds=5,
    )
    assert 1 <= rx_es <= 30
    assert len(va_px_es) == len(va_df) and np.isfinite(va_px_es).all()

    _, va_pl_es, _, _, rl_es = fit_eval_lgb(
        tr_df, va_df, feats,
        {"learning_rate": 0.1, "num_leaves": 15, "seed": 42, "verbose": -1, "num_threads": 2, "objective": dual_obj},
        n_rounds=30, early_stopping_rounds=5,
    )
    assert 1 <= rl_es <= 30
    assert len(va_pl_es) == len(va_df) and np.isfinite(va_pl_es).all()

    _, _, _, _, rx_fix = fit_eval_xgb(
        tr_df, va_df, feats,
        {"tree_method": "hist", "max_depth": 4, "learning_rate": 0.1, "objective": "reg:absoluteerror", "seed": 42, "nthread": 2},
        n_rounds=12, early_stopping_rounds=None,
    )
    _, _, _, _, rl_fix = fit_eval_lgb(
        tr_df, va_df, feats,
        {"learning_rate": 0.1, "num_leaves": 15, "objective": "regression_l1", "seed": 42, "verbose": -1, "num_threads": 2},
        n_rounds=12, early_stopping_rounds=None,
    )
    assert rx_fix == 12
    assert rl_fix == 12


def test_electricity_price_upsampler_fit_predict_save_load(tmp_path):
    raw = _make_synthetic_dataset(12)
    df = prepare_dataset(raw, train_end=pd.Timestamp("2026-07-31"), verify_end=pd.Timestamp("2026-08-03"))
    full_df, fsets, prior = build_all_features(df, train_end=pd.Timestamp("2026-07-31"), include_pruned_traps=False)
    assert len(fsets["congestion"]) == 79
    assert len(fsets["cold_start"]) == 54

    train_df = full_df[full_df["split"] == "train"].reset_index(drop=True)
    verify_df = full_df[full_df["split"] == "verify"].reset_index(drop=True)
    model = ElectricityPriceUpsampler(max_rounds=25, early_stopping_rounds=5, w_xgb=0.70, cold_start=False).fit(
        train_df, feature_cols=fsets["congestion"], val_df=verify_df
    )
    assert 1 <= model.best_rounds_xgb_ <= 25
    assert 1 <= model.best_rounds_lgb_ <= 25
    preds = model.predict_prices(verify_df)
    assert len(preds) == len(verify_df)
    assert np.isfinite(preds).all()

    artifact = tmp_path / "upsampler.zip"
    model.save(artifact)
    assert zipfile.is_zipfile(artifact)
    reloaded = ElectricityPriceUpsampler.load(artifact)
    assert reloaded.best_rounds_xgb_ == model.best_rounds_xgb_
    assert reloaded.best_rounds_lgb_ == model.best_rounds_lgb_
    np.testing.assert_allclose(preds, reloaded.predict_prices(verify_df), atol=1e-6)

    # Also test zero-shot Swiss cold-start day-ahead reconstruction (with automatic chronological train val split)
    cs_model = ElectricityPriceUpsampler(max_rounds=15, early_stopping_rounds=5, w_xgb=0.70, cold_start=True).fit(
        train_df, fsets["cold_start"]
    )
    assert 1 <= cs_model.best_rounds_xgb_ <= 15
    ch_hourly, _ = build_swiss_showcase_hourly(raw, target_date="2026-08-02", try_live_api=False)
    ch_out = cs_model.predict_day_ahead(ch_hourly, history_15m_df=df, seasonal_prior=prior)
    ch_only = ch_out[(ch_out["market_id"] == "CH") & (ch_out["delivery_date"] == pd.Timestamp("2026-08-02"))]
    assert len(ch_only) == 96
    max_ch_viol = float(np.max(np.abs(ch_only.groupby("hour_index")["pred_price_eur_mwh"].mean() - ch_only.groupby("hour_index")["hourly_price_eur_mwh"].mean())))
    assert max_ch_viol <= 1e-10


def test_add_adaptive_and_coupled_features_causality_and_shapes():
    raw = _make_synthetic_dataset(12)
    df = prepare_dataset(raw, train_end=pd.Timestamp("2026-07-31"), verify_end=pd.Timestamp("2026-08-03"))
    full_df, _, _ = build_all_features(df, train_end=pd.Timestamp("2026-07-31"), include_pruned_traps=False)
    enh_df, extra = add_adaptive_and_coupled_features(full_df, exclude_zone=None)
    assert len(extra["cold_start_coupled"]) == 88
    assert len(extra["cold_start_sdac"]) == 89
    assert len(extra["enhanced_101"]) == 101

    probe_date = pd.Timestamp("2026-08-02")
    pert = df[["delivery_date", "market_id", "hour_index", "quarter_index", "price_eur_mwh", "split"]].copy()
    mask_p = pert["delivery_date"] == probe_date
    pert.loc[mask_p, "price_eur_mwh"] += np.where(pert.loc[mask_p, "quarter_index"] % 2 == 1, 50.0, -50.0)
    full_pert, _, _ = build_all_features(pert, train_end=pd.Timestamp("2026-07-31"), include_pruned_traps=False)
    enh_pert, _ = add_adaptive_and_coupled_features(full_pert, exclude_zone=None)

    day_orig = enh_df[enh_df["delivery_date"] == probe_date]
    day_pert = enh_pert[enh_pert["delivery_date"] == probe_date]
    for col in ("causal_ridge_stencil_pred", "ewm_res_14d", "nbr_coupled_causal_ridge_stencil_pred"):
        delta = float(np.max(np.abs(day_orig[col].to_numpy("float64") - day_pert[col].to_numpy("float64"))))
        assert delta < 1e-10, f"Leakage in {col}: {delta}"

    # Verify LOZO exclusion isolates the held-out zone cleanly
    lozo_a, _ = add_adaptive_and_coupled_features(full_df, exclude_zone="DE-LU")
    lozo_b, _ = add_adaptive_and_coupled_features(full_pert, exclude_zone="DE-LU")
    held_orig = lozo_a[(lozo_a["delivery_date"] == probe_date) & (lozo_a["market_id"] == "DE-LU")]
    held_pert = lozo_b[(lozo_b["delivery_date"] == probe_date) & (lozo_b["market_id"] == "DE-LU")]
    for col in extra["cold_start_coupled"]:
        assert np.allclose(held_orig[col].to_numpy("float64"), held_pert[col].to_numpy("float64"), atol=1e-10, equal_nan=True)


def test_enhanced_101_day_ahead_inference_parity_and_alignment_guard(tmp_path):
    raw = _make_synthetic_dataset(14)
    df = prepare_dataset(raw, train_end=pd.Timestamp("2026-07-31"), verify_end=pd.Timestamp("2026-08-03"))
    base_df, _, prior = build_all_features(df, train_end=pd.Timestamp("2026-07-31"), include_pruned_traps=False)
    enh_df, extra = add_adaptive_and_coupled_features(base_df, exclude_zone=None)

    target_date = pd.Timestamp("2026-08-05")
    target_h = (
        df[df["delivery_date"] == target_date][["delivery_date", "market_id", "hour_index", "hourly_price_eur_mwh"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    inf_101 = build_inference_features(target_h, history_15m_df=df, seasonal_prior=prior, include_pruned_traps=False, include_adaptive=True)
    bt_101 = enh_df[enh_df["delivery_date"] == target_date].reset_index(drop=True)
    num_cols = [c for c in extra["enhanced_101"] if not isinstance(bt_101[c].dtype, pd.CategoricalDtype)]
    np.testing.assert_allclose(bt_101[num_cols].to_numpy("float64"), inf_101[num_cols].to_numpy("float64"), rtol=1e-10, atol=1e-10, equal_nan=True)

    # Fit single-LightGBM champion (w_xgb=0.0), persist as ZIP, and verify predict_day_ahead matches batch predict_prices
    tr_df = enh_df[enh_df["split"] == "train"].reset_index(drop=True)
    va_df = enh_df[enh_df["split"] == "verify"].reset_index(drop=True)
    lgb_only = ElectricityPriceUpsampler(max_rounds=15, early_stopping_rounds=5, w_xgb=0.0).fit(tr_df, extra["enhanced_101"], val_df=va_df)
    assert lgb_only.xgb_model_ is None and lgb_only.lgb_model_ is not None
    bundle = tmp_path / "lgb_101.zip"
    lgb_only.save(bundle)
    reloaded = ElectricityPriceUpsampler.load(bundle)
    day_live = reloaded.predict_day_ahead(target_h, history_15m_df=df, seasonal_prior=prior)
    batch_prices = lgb_only.predict_prices(bt_101)
    np.testing.assert_allclose(day_live["pred_price_eur_mwh"].to_numpy("float64"), batch_prices, atol=1e-5)

    # Shuffled training rows must trigger explicit 4-quarter alignment assertion
    shuffled = tr_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    with pytest.raises(AssertionError, match="4-quarter aligned"):
        ElectricityPriceUpsampler(max_rounds=5, w_xgb=0.0).fit(shuffled, extra["enhanced_101"], val_df=va_df)


def test_neighbor_same_day_sdac_and_swiss_proxy_flag():
    raw = _make_synthetic_dataset(12)
    df = prepare_dataset(raw, train_end=pd.Timestamp("2026-07-31"), verify_end=pd.Timestamp("2026-08-03"))
    base_df, _, prior = build_all_features(df, train_end=pd.Timestamp("2026-07-31"), include_pruned_traps=False)

    target_date = pd.Timestamp("2026-08-02")
    ch_hourly, ch_source = build_swiss_showcase_hourly(raw, target_date=target_date, try_live_api=False)
    assert ch_hourly.attrs["is_proxy"] is True
    assert "PROXY" in ch_source

    nbr_same_day = df[df["delivery_date"] == target_date].copy()
    inf_89 = build_inference_features(
        ch_hourly,
        history_15m_df=df,
        seasonal_prior=prior,
        include_pruned_traps=False,
        include_adaptive=True,
        exclude_zone="CH",
        neighbor_same_day_15m_df=nbr_same_day,
    )
    ch_rows = inf_89[(inf_89["market_id"] == "CH") & (inf_89["delivery_date"] == target_date)]
    assert len(ch_rows) == 96
    assert np.isfinite(ch_rows["nbr_coupled_target_spread"]).all()
    assert float(np.std(ch_rows["nbr_coupled_target_spread"])) > 0.0

    # Injecting a fake CH row into neighbor_same_day_15m_df must not leak into CH features
    fake_ch = nbr_same_day[nbr_same_day["market_id"] == "DE-LU"].copy()
    fake_ch["market_id"] = "CH"
    fake_ch["price_eur_mwh"] += np.where(fake_ch["quarter_index"] % 2 == 1, 80.0, -80.0)
    inf_89_fake = build_inference_features(
        ch_hourly,
        history_15m_df=df,
        seasonal_prior=prior,
        include_pruned_traps=False,
        include_adaptive=True,
        exclude_zone="CH",
        neighbor_same_day_15m_df=pd.concat([nbr_same_day, fake_ch], ignore_index=True),
    )
    ch_fake = inf_89_fake[(inf_89_fake["market_id"] == "CH") & (inf_89_fake["delivery_date"] == target_date)]
    np.testing.assert_allclose(
        ch_rows["nbr_coupled_target_spread"].to_numpy("float64"),
        ch_fake["nbr_coupled_target_spread"].to_numpy("float64"),
        atol=1e-12,
    )

    # Also verify summarize_vs_baseline reports RMSE and win rates cleanly
    unseen = df[df["split"] == "unseen"].reset_index(drop=True)
    summary_df, daily_df = summarize_vs_baseline(
        unseen,
        {
            "Flat Hourly": np.zeros(len(unseen)),
            "MAKIMA (A=1.0)": 0.5 * unseen["target_spread"].to_numpy(),
            "MAKIMA (A=2.0)": 0.7 * unseen["target_spread"].to_numpy(),
            "Perfect": unseen["target_spread"].to_numpy(),
        },
    )
    assert len(daily_df) == unseen[["market_id", "delivery_date"]].drop_duplicates().shape[0]
    perf = summary_df[summary_df["Model"] == "Perfect"].iloc[0]
    assert perf["MAE"] < 1e-12
    assert perf["RMSE"] < 1e-12
    assert perf["Days_Beat_MAK2"] == perf["Days_Total"]
    assert np.isclose(perf["vs_MAK2_%"], 100.0)

    # Smoke-test calibration helper still works
    cal_df = calibrate_ridge_stencil_and_blend(
        base_df, np.zeros(int((base_df["split"] == "verify").sum())),
        prior_slopes=(1.45,), halflives=(21.0,), stencil_weights=(0.0, 0.15),
    )
    assert len(cal_df) == 2 and np.isfinite(cal_df["Hybrid_Verify_MAE"]).all()
