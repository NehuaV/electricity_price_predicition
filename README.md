# European & Swiss 15-Minute Electricity Price Super-Resolution

**Reconstructs 96 quarter-hour wholesale electricity clearing prices per day from 24 hourly day-ahead schedules across Germany/Luxembourg (`DE-LU`), Austria (`AT`), Italy North (`IT-North`), and France (`FR`)—with zero-shot transfer to Switzerland (`CH`) and exact hourly accounting conservation.**

![Intra-Hour Sawtooth Problem](assets/01_eda_intraday_sawtooth.png)

---

## Plain-English Problem Intuition (1-Hour Example)

Under European **Single Day-Ahead Coupling (SDAC)**, neighboring EU bidding zones cleared at **15-minute intervals** (`96/day`) starting **1 October 2025**, while Switzerland (`CH`) and many forward valuation systems still reported **60-minute hourly averages** (`24/day`).

Suppose tomorrow's supplied hourly price for Hour 18 (`17:00–18:00`) is **`100 EUR/MWh`**:
- **Flat Hourly Assumption:** `[100, 100, 100, 100]`
- **Actual 15-Minute Market Ramp:** `[82, 94, 106, 118]`
- **Target Zero-Mean Spread:** `[-18, -6, +6, +18]`

Every reconstructed 4-quarter block $\hat{\mathbf{y}}_h$ must preserve the supplied hourly price $\bar{y}_h$ within settlement tolerance ($\left|\frac{1}{4}\sum_{q=1}^4 \hat{y}_{h,q} - \bar{y}_h\right| \le 10^{-4}$ EUR/MWh). We enforce this algebraically via orthogonal projection $P = I_4 - \frac{1}{4}\mathbf{1}\mathbf{1}^\top$.

### System Architecture

```mermaid
flowchart LR
    A["24h Day-Ahead Grid (4 Zones)<br/>+ Strictly <D 15m History"] --> B["Causal Features + Cross-Border Coupling<br/>(101f EU / 88f-89f Cold-Start CH)"]
    B --> C["Spline Basis + Causal EWMA<br/>& Recursive Ridge-Stencil"]
    B --> D["Early-Stopped Dual-Loss<br/>XGBoost + LightGBM"]
    C --> E["Adaptive Hybrid Blend<br/>& Zero-Mean Projector P = I_4 - 11^T/4"]
    D --> E
    E --> F["96 Quarter-Hour Prices<br/>(Exact Hourly Conservation)"]
```

---

## Best 3 Models (`48`-Day Unseen Autumn Test: `2026-10-01` – `2026-11-18`)

Evaluated strictly out-of-time across `18,432` quarter-hour observations (`Train: 2025-10-01..2026-07-31`, `Verify: 2026-08-01..2026-09-30`, `Walk-Forward Refit: Train+Verify` at locked `proj_mae` early-stopped tree counts).

| Rank & Model | Features | Trees | Seen Verify MAE | Unseen WF MAE (`Frozen`) | Peak Day `2026-11-09` (`P90`) | Gain vs. `MAKIMA (2.0)` / `MAKIMA (1.0)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **#1 `LightGBM` Regularized `GARCH_101`** *(prior + damped signed means)* | `101` | `579` | `4.7031` | **`4.8087`** *(`4.8451`)* | `7.9382` (`18.65`) | **`+17.1%`** / **`+24.3%`** |
| **#2 `LightGBM` + `Std GARCH(1,1)` Vol** *(signed `EWMA` + `GARCH` vol)* | `105` | `580` | `4.7051` | `4.8118` *(`4.8466`)* | **`7.9324`** (`19.04`) | `+17.0%` / `+24.3%` |
| **#3 `LightGBM` Pooled Quasi-MLE `GARCH`** *(`Train`-fitted `QMLE` + signed means)* | `101` | `764` | `4.7002` | `4.8133` *(`4.8935`)* | `8.1847` (`20.67`) | `+17.0%` / `+24.3%` |

*(Unseen MAE baselines for scale: `Flat Hourly = 9.3008`, `MAKIMA A=1.0 = 6.3559`, `Calibrated MAKIMA A=2.0 = 5.8003` EUR/MWh. The clean `EWMA (101f)` production artifact at [`artifacts/upsampler_dual_loss.zip`](artifacts/upsampler_dual_loss.zip) sits `0.0010` EUR/MWh behind #3 at `4.8143` WF / `4.8493` Frozen while retaining the lowest Peak-Day `P90` tail error at **`18.39` EUR/MWh**, and the `50/50 XGBoost + LightGBM` ensemble scores `4.8152` WF. Full 11-step benchmark results live in [`electricity_price_upsampling.ipynb`](electricity_price_upsampling.ipynb).)*

![Walk-Forward Progression & Peak Day](assets/16_walkforward_refit_and_peak_day.png)
![EWMA vs GARCH Volatility Ablation](assets/17_ewma_vs_garch_volatility_ablation.png)

---

## Key Engineering Takeaways

1. **Optimize Inside the Exact Accounting Subspace (`Dual-Loss` + `proj_mae` Early Stopping):** Because every 4-quarter block must project back to the supplied hourly average ($P = I_4 - \frac{1}{4}\mathbf{1}\mathbf{1}^\top$), standard pointwise losses waste splits fitting hourly level shifts that vanish at reconstruction. Joint raw + zero-mean projected Pseudo-Huber optimization (`hess_min=0.25`) paired with `proj_mae` early stopping keeps tree splits focused cleanly on intra-hour ramp shape and enforces exact hourly conservation ($\le 5.68 \times 10^{-14}$ EUR/MWh).
2. **Preserve Signed Directional Drift — Pure Volatility Is Unsigned (`Step 11`):** Squaring residuals ($\epsilon_{t-1}^2 \ge 0$) in `EWMA` variance, `GARCH`, `GJR-GARCH`, or `DCC-GJR-GARCH` erases `+` vs. `-` direction—so direct swaps that drop signed `EWMA` conditional means (`96f`) consistently regress (`4.925–4.943` Frozen / `4.848–4.852` WF). When contiguous DST calendar alignment (`cal_grid`) and volatility-damped signed conditional means are kept intact (`101f`), `Regularized GARCH` (`4.8087`) and `Pooled Quasi-MLE GARCH` (`4.8133`) edge out `EWMA` (`4.8143`) on Walk-Forward MAE, while `EWMA` keeps the tightest extreme spike tail (`P90 = 18.39`).
3. **Shrinkage Beats Unconstrained Per-Series `Full Perfect MLE` (`Step 11`):** Fitting `384 × 3` independent Gaussian `AR(1)-GARCH(1,1) / GJR-GARCH(1,1)` trajectories across every `(zone, hour, quarter)` on `~302` training days achieves the lowest `Aug–Sep` validation MAE (`4.6839`), yet overfits out of time (`4.8445` WF / `4.9357` Frozen / `8.3289` Peak Day). Parameter pooling (`Pooled QMLE`) and variance-targeted shrinkage priors generalize better on short daily energy series.
4. **Overcome Tree Saturation & Summer-to-Autumn Regime Shift (`Steps 9–10`):** Decision trees saturate on unprecedented autumn ramps and lag `~3`-hour seasonal sunrise shifts. Feeding smooth `MAKIMA` basis curves, signed multi-horizon `EWMA` memory, and an online `Causal Ridge-Stencil` (`5.1293` standalone) alongside walk-forward retraining through September 30 closes the two-month training gap and lifts single `LightGBM` (`-0.14` to `-0.16` EUR/MWh gain over frozen models).
5. **Solve Cold-Start Borders With Cross-Border Price Coupling (`Step 8`):** Stripping border history (`54f`) fails on unseen cold-start countries (`5.8625` LOZO MAE). Weighting interconnected neighbors inversely by hourly price divergence ($w_{z,k} \propto (|H_z - H_k| + 5.0)^{-1}$) transfers neighbors' past 15-minute ramp dynamics (`88f`: **`5.1834`** unseen, `+10.6%` vs. `MAKIMA 2.0`), falling further to **`4.5029`** (`+22.4%`) once afternoon EU 15-minute auction spreads clear (`89f`), and transfers cleanly zero-shot to Switzerland (`CH`).
6. **Use Causal Volatility for Uncertainty Scaling (`Step 11`):** Even where extra `105f` volatility features add little to tree point accuracy, scaling split-conformal residuals by causal `QMLE GARCH` or `EWMA` volatility tightens calm-day bands while widening before spikes, cutting `90%` Winkler interval error (`31.93` vs. `34.09` constant-width at `89.7%` coverage).

---

## Quickstart (`uv`), CLI & Python API

```bash
uv sync --group dev
uv run pytest -v
uv run python -m src.predict --date 2026-11-09 --walk-forward --live-inference --retrain --output-csv artifacts/pred_2026_11_09.csv
uv run python -m src.predict --date 2026-11-09   # reloads cached portable artifacts/upsampler_dual_loss.zip
uv run jupyter lab electricity_price_upsampling.ipynb
```

```python
from src import ElectricityPriceUpsampler, add_adaptive_and_coupled_features, build_all_features, download_entsoe_via_energy_charts, prepare_dataset

df = prepare_dataset(download_entsoe_via_energy_charts())
base_df, _, prior = build_all_features(df, include_pruned_traps=False)
enh_df, extra = add_adaptive_and_coupled_features(base_df)
train_df = enh_df[enh_df["split"] == "train"].reset_index(drop=True)
verify_df = enh_df[enh_df["split"] == "verify"].reset_index(drop=True)

model = ElectricityPriceUpsampler(max_rounds=2500, early_stopping_rounds=60, w_xgb=0.0, stencil_weight=0.0).fit(
    train_df, feature_cols=extra["enhanced_101"], val_df=verify_df
)
pred_15m_prices = model.predict_prices(enh_df[enh_df["split"] == "unseen"])
```

---

## Repository Structure

- [`src/config.py`](src/config.py) — Constants, chronological split boundaries, and `.pdf` + `.png` export utilities.
- [`src/data.py`](src/data.py) — Tokenless Energy-Charts download, DST filtering, manual ENTSO-E CSV loader, and dataset prep.
- [`src/features.py`](src/features.py) — Contiguous-calendar causal feature builder (`build_all_features`), adaptive/coupled `101f` inference parity (`build_inference_features(include_adaptive=True)`), coupled & EWMA/Ridge-Stencil builder (`add_adaptive_and_coupled_features`), RiskMetrics EWMA / `GARCH(1,1)` / `GJR-GARCH(1,1)` / `DCC-GJR-GARCH(1,1)` with optional Pooled Quasi-MLE (`add_garch_volatility_features`), per-series exact Gaussian MLE `AR(1)-GARCH(1,1)/GJR-GARCH(1,1)` (`add_full_mle_garch_features`), and Swiss showcase helper (`build_swiss_showcase_hourly`).
- [`src/evaluation.py`](src/evaluation.py) — Vectorized NumPy 4-quarter projection, expanding CV slices, 96-slot day evaluation (`evaluate_day_intervals`), locally adaptive conformal intervals (`evaluate_conformal_intervals`), and `ExperimentTracker`.
- [`src/models.py`](src/models.py) — `ElectricityPriceUpsampler` (portable ZIP native-booster serialization, 4-quarter alignment checks, single-model mode), `UnifiedDualLossObjective`, `xgb_projected_mae`/`lgb_projected_mae`, `calibrate_ridge_stencil_and_blend`, and 2-way ensemble sweep.
- [`src/plotting.py`](src/plotting.py) — Sequential multi-panel figure builders exporting `assets/01_*` – `assets/17_*` (`.pdf` + `.png`).
- [`src/predict.py`](src/predict.py) — CLI entrypoint defaulting to single `LightGBM` (`101f`, `--walk-forward`, `--live-inference` end-to-end `predict_day_ahead`, `--legacy-79f`, portable `.zip` `--model-path`).
- [`electricity_price_upsampling.ipynb`](electricity_price_upsampling.ipynb) — 11-step plain-English executed portfolio notebook (Steps 1–11 + Step 7 Post-Mortem + Step 11 `EWMA` vs. Pooled `Quasi-MLE`, Per-Series `Full Perfect MLE`, & Regularized `GARCH` Analysis + Executive Final Report).
- [`tests/test_pipeline.py`](tests/test_pipeline.py) — 14 automated unit tests covering leakage safety, `79f` & `101f` live inference parity, alignment enforcement, congestion math, gradient finite differences, early stopping vs. fixed rounds, portable ZIP persistence, Pooled Quasi-MLE & Full-MLE GARCH causality, and conformal intervals.

---

## Attribution & License

Spot price series originate from the **ENTSO-E Transparency Platform** accessed via Fraunhofer ISE **Energy-Charts** (`CC BY 4.0`). Problem formulation inspired by AET's Swiss hourly-to-15-minute price downscaling benchmark.
