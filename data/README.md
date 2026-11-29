# Dataset Notes

## Source

The day-ahead electricity prices come from the **ENTSO-E Transparency Platform** (`https://transparency.entsoe.eu/`) via the public **Fraunhofer ISE Energy-Charts API** (`https://api.energy-charts.info/price`, `CC BY 4.0`).

The cached file `data/entsoe_15min_prices.csv` (gitignored, downloaded automatically if missing) covers the four countries bordering Switzerland that switched to 15-minute day-ahead auctions on **1 October 2025**:

| Bidding Zone | Market Area | Resolution (from Oct 2025) |
| :--- | :--- | :---: |
| `DE-LU` | Germany / Luxembourg | 15-minute (`PT15M`) |
| `AT` | Austria | 15-minute (`PT15M`) |
| `IT-North` | Italy North | 15-minute (`PT15M`) |
| `FR` | France | 15-minute (`PT15M`) |

Switzerland (`CH`) only reported hourly prices (`PT60M`) over this window (`2025-10-01` to `2026-11-18`), so it is not in the CSV. In the notebook and CLI, offline `CH` examples explicitly use a weighted neighbor proxy unless `--try-live-ch` is passed while online.

## Columns (`entsoe_15min_prices.csv`)

- `timestamp_utc` — Unix epoch timestamp (seconds, UTC)
- `delivery_date` — delivery date in `Europe/Zurich` (CET/CEST)
- `hour_index` — hour of day (`1..24`)
- `quarter_index` — quarter-hour within the hour (`1..4`)
- `market_id` — bidding zone (`DE-LU`, `AT`, `IT-North`, `FR`)
- `price_eur_mwh` — day-ahead price in EUR/MWh

## DST handling

Three daylight-saving transition days (`2025-10-26`, `2026-03-29`, `2026-10-25`) have 23 or 25 hours and are dropped during download so every remaining day has exactly 96 intervals per zone (`411` days, `157,824` rows total).
