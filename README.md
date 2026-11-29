# Estimating 15-Minute Swiss Electricity Prices from Neighboring Markets

Starting on **1 October 2025**, day-ahead electricity auctions in Germany/Luxembourg (`DE-LU`), Austria (`AT`), Italy North (`IT-North`), and France (`FR`) moved to **15-minute prices** (96 values per day). Switzerland (`CH`) still reported **hourly prices** (24 values per day) during this window.

This is a free-time side project where I wanted to answer one practical question: **if you only know Switzerland's 24 hourly prices, how well can you reconstruct the four 15-minute prices inside each hour using the surrounding countries, and does ML actually beat a simple Makima spline?**

One hard rule: every predicted block of four quarter-hours has to average back to the official hourly price (error `<= 1e-4 EUR/MWh`; in practice `~5.7e-14`).

![Hourly vs 15-min electricity prices](assets/01_hourly_problem.png)

## How I tested it honestly

Because Switzerland itself does not have 15-minute ground truth in this dataset (`2025-10-01` to `2026-11-18`, `411` clean days after dropping three DST transition dates), I used **Leave-One-Zone-Out (LOZO)**: hide one neighboring country completely, pretend it only publishes hourly prices like Switzerland, and predict its real 15-minute prices from the other three.

Splits are strictly chronological:
- **Train:** `2025-10-01` to `2026-07-31` (`302` days)
- **Validation:** `2026-08-01` to `2026-09-30` (`61` days, early stopping)
- **Unseen test:** `2026-10-01` to `2026-11-18` (`48` days, `18,432` quarter-hour prices, `192` country-days)

## Results vs. Makima and the actual data

All numbers below are equal-zone averages on the **48 unseen days** (`2026-10-01` to `2026-11-18`). The main ML model is a 50/50 blend of XGBoost and LightGBM trained with a custom Dual-Loss objective on zero-mean intra-hour offsets, early-stopped on projected validation MAE, and refit on Train + Validation using the locked tree counts.

| Method | MAE (EUR/MWh) | RMSE (EUR/MWh) | P90 Error | vs. Makima (2.0x) | vs. Makima (1.0x) | Days beating Makima (2.0x) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Flat hourly repeat | `9.30` | `13.98` | `22.98` | `-60.4%` | `-46.3%` | `0 / 192` |
| Standard Makima (`1.0x`) | `6.36` | `9.74` | `15.26` | `-9.6%` | `0.0%` | `41 / 192` |
| Tuned Makima (`2.0x`, train-calibrated) | `5.80` | `8.74` | `13.37` | `0.0%` | `+8.7%` | — |
| Naive cold-start ML (`54f`, no neighbor history) | `5.82` | `8.63` | `13.37` | `-0.3%` | `+8.5%` | `91 / 192` (`47.4%`) |
| **Neighbors `<D` only (`88f`, evening-before)** | **`5.09`** | **`7.57`** | **`11.67`** | **`+12.3%`** | **`+19.9%`** | **`163 / 192` (`84.9%`)** |
| **Neighbors + same-day 15m (`89f`, post-12:45 CET)** | **`4.35`** | **`6.99`** | **`10.52`** | **`+25.0%`** | **`+31.5%`** | **`180 / 192` (`93.8%`)** |
| Own-history reference (`101f` LightGBM) | `4.81` | `7.24` | `11.09` | `+17.0%` | `+24.3%` | `187 / 192` (`97.4%`) |

![Leave-one-zone-out results vs Makima](assets/03_neighbor_coupling_results.png)

Per-country unseen MAE for the two neighbor-coupled modes vs. tuned Makima (`2.0x`):
- **`DE-LU`:** `4.38` → `4.06` (`88f`) / **`3.46`** (`89f`)
- **`AT`:** `7.08` → `6.12` (`88f`) / **`5.46`** (`89f`)
- **`IT-North`:** `6.06` → `5.16` (`88f`) / **`4.47`** (`89f`)
- **`FR`:** `5.68` → `5.00` (`88f`) / **`4.02`** (`89f`)

On the wildest unseen day (`2026-11-09`, all 4 zones), `89f` dropped overall MAE from **`9.43`** (tuned Makima) to **`5.72 EUR/MWh`**, beating Makima on **82 out of 96 quarter-hour slots** (median slot error `2.51` vs. `6.66 EUR/MWh`).

![Actual vs Makima vs predictions on unseen days](assets/04_actual_vs_predictions.png)

## Short conclusion

Using neighboring countries works well — **as long as you actually keep their coupling features**:
- Deleting neighbor history (`54f`) barely tied tuned Makima (`5.82` vs. `5.80`).
- Weighting neighbors inversely by their hourly price gap (`1 / (|H_z - H_k| + 5.0)`) using only past-day data (`88f`) beat tuned Makima by **12.3%** (`5.09 EUR/MWh`).
- Adding the neighbors' same-day 15-minute spreads (`89f`, available after EU auctions clear around 12:45 CET or for historical backfills) cut error to **`4.35 EUR/MWh`** — **25.0% better than tuned Makima**, **31.5% better than standard Makima**, and **53.2% better than flat hourly pricing**. That even beat the `101f` model trained on a country's own year of 15-minute history (`4.81 EUR/MWh`).

What I left out: I also tried adding GARCH / GJR-GARCH / DCC-GARCH volatility features to the `101f` model, but it only moved walk-forward MAE by about `0.006 EUR/MWh`, so I stripped that code out to keep things simple.

Limitations to keep in mind: an average error of `~4.35 EUR/MWh` (`P90 = 10.52`) is useful but not exact, and Makima still wins on 12 of the 192 country-days when one country decouples sharply from its neighbors. Also, the final Swiss chart in the notebook uses an offline neighbor-weighted proxy for `CH`'s hourly prices and has no `CH` 15-minute ground truth — it is just an example of the output format.

![Illustrative Swiss day reconstruction](assets/06_switzerland_example.png)

## Quickstart

```bash
uv sync --group dev
uv run pytest -v

# Rebuild the notebook and all 6 figures in assets/
uv run jupyter nbconvert --to notebook --execute --inplace electricity_price_upsampling.ipynb

# Predict a Swiss day (default: swiss-sdac 89f mode; add --try-live-ch when online)
uv run python -m src.predict --mode swiss-sdac --date 2026-11-09 --retrain
uv run python -m src.predict --mode swiss-pre-sdac --date 2026-11-09 --retrain
uv run python -m src.predict --mode eu-history --date 2026-11-09 --retrain
```

Note: `assets/`, `artifacts/`, and `data/*.csv` are gitignored. Re-running the notebook regenerates the 6 `.pdf`/`.png` plots in `assets/`.

## Project layout

- [electricity_price_upsampling.ipynb](electricity_price_upsampling.ipynb) — the whole 5-section study with tables, plots, and conclusions.
- [src/data.py](src/data.py) — Energy-Charts API download, DST filtering, CSV loader, and chronological splits.
- [src/features.py](src/features.py) — causal (`< D`) hourly geometry, Makima curves, EWMA memory, Ridge-Stencil, and neighbor coupling (`88f` / `89f` / `101f`).
- [src/models.py](src/models.py) — Makima baseline, Dual-Loss objective, XGBoost/LightGBM wrappers, and `ElectricityPriceUpsampler` (ZIP save/load).
- [src/evaluation.py](src/evaluation.py) — zero-mean 4-quarter projection, conservation check, MAE/RMSE/win-rate helpers, and day breakdowns.
- [src/plotting.py](src/plotting.py) — builds the 6 figures in `assets/` (`.pdf` and `.png`).
- [src/predict.py](src/predict.py) — CLI with `swiss-sdac`, `swiss-pre-sdac`, and `eu-history` modes.
- [tests/test_pipeline.py](tests/test_pipeline.py) — 14 unit tests covering leakage, live-vs-backtest parity, projection math, gradients, `89f` isolation, and artifact save/load.

## Data credit

Electricity spot prices come from the **ENTSO-E Transparency Platform** via the public **Fraunhofer ISE Energy-Charts API** (`CC BY 4.0`).
