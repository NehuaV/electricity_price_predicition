# Dataset Documentation

## Provenance & Source

All quarter-hourly day-ahead electricity spot prices come from the **ENTSO-E Transparency Platform** (`https://transparency.entsoe.eu/`) via the tokenless public **Fraunhofer ISE Energy-Charts API** (`https://api.energy-charts.info/price`, CC BY 4.0 from Bundesnetzagentur / SMARD.de / ENTSO-E).

This portfolio project focuses on the four interconnected European bidding zones bordering Switzerland (`CH`) that transitioned to **15-minute Single Day-Ahead Coupling (SDAC)** Market Time Units on **1 October 2025**:

| Bidding Zone | Market Area | Resolution (since Oct 2025) | Role |
| :--- | :--- | :---: | :--- |
| `DE-LU` | Germany / Luxembourg | 15-minute (`PT15M`) | Train / Verification / Unseen Test |
| `AT` | Austria | 15-minute (`PT15M`) | Train / Verification / Unseen Test |
| `IT-North` | Italy North | 15-minute (`PT15M`) | Train / Verification / Unseen Test |
| `FR` | France | 15-minute (`PT15M`) | Train / Verification / Unseen Test |

*Switzerland (`CH`) reported on hourly (`PT60M`) blocks throughout the Oct 2025 – Oct 2026 transition window, motivating hourly-to-15-minute super-resolution for Swiss forward curves and historical valuation.*

## Schema (`entsoe_15min_prices.csv`)

- **`timestamp_utc`**: Unix epoch timestamp in seconds (UTC).
- **`delivery_date`**: Market delivery date aligned to **CET/CEST** (`Europe/Zurich`).
- **`hour_index`**: Hour of delivery day (`1..24`).
- **`quarter_index`**: Quarter-hour within hour (`1..4`).
- **`market_id`**: Bidding zone (`DE-LU`, `AT`, `IT-North`, `FR`).
- **`price_eur_mwh`**: Observed day-ahead market clearing price in **EUR/MWh**.

## Time-Zone & DST Handling

Daylight-Saving-Time transition dates (`2025-10-26`, `2026-03-29`, `2026-10-25`) produce 23-hour or 25-hour market days and are automatically excluded during download normalization so every retained day contains exactly 24 hours (96 quarter-hours) per zone.
