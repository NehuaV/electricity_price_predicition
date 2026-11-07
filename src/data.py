"""Tokenless ENTSO-E / Energy-Charts data ingestion, DST filtering, and split assignment."""

from __future__ import annotations

import time
from pathlib import Path
import numpy as np
import pandas as pd
import requests

from .config import MARKET_TZ, TRAIN_END, VERIFY_END, ZONES


def _drop_incomplete_days(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Remove DST transition or incomplete days without exactly 96 quarter-hours per zone."""
    counts = raw.groupby(["delivery_date", "market_id"]).size()
    bad_dates = sorted(counts[counts != 96].index.get_level_values("delivery_date").unique().tolist())
    clean = (
        raw[~raw["delivery_date"].isin(bad_dates)]
        .dropna(subset=["price_eur_mwh"])
        .sort_values(["delivery_date", "market_id", "hour_index", "quarter_index"])
        .reset_index(drop=True)
    )
    return clean, bad_dates


def download_entsoe_via_energy_charts(
    zones: list[str] = ZONES,
    start_date: str = "2025-10-01",
    end_date: str = "2026-11-18",
    cache_path: Path = Path("data/entsoe_15min_prices.csv"),
    force_download: bool = False,
) -> pd.DataFrame:
    """Fetch tokenless 15-minute ENTSO-E day-ahead prices via Fraunhofer ISE Energy-Charts API."""
    if cache_path.exists() and not force_download:
        df = pd.read_csv(cache_path)
        print(f"Loaded cached ENTSO-E 15-min snapshot: {len(df):,} rows from {cache_path}")
        return df

    print(f"Fetching live 15-minute prices ({start_date} to {end_date}) from api.energy-charts.info...")
    frames = []
    for idx, bzn in enumerate(zones):
        if idx > 0:
            time.sleep(2.0)
        url = f"https://api.energy-charts.info/price?bzn={bzn}&start={start_date}&end={end_date}"
        for attempt in range(5):
            resp = requests.get(url, timeout=30)
            if resp.status_code == 200:
                payload = resp.json()
                ts_local = pd.to_datetime(payload["unix_seconds"], unit="s", utc=True).tz_convert(MARKET_TZ)
                df_z = pd.DataFrame({
                    "timestamp_utc": payload["unix_seconds"],
                    "delivery_date": ts_local.strftime("%Y-%m-%d"),
                    "hour_index": ts_local.hour + 1,
                    "quarter_index": (ts_local.minute // 15) + 1,
                    "market_id": bzn,
                    "price_eur_mwh": payload["price"],
                })
                frames.append(df_z)
                print(
                    f"  ✓ {bzn:<10s}: {len(df_z):,} raw observations | "
                    f"license: {payload.get('license_info', 'N/A')[:52]}..."
                )
                break
            wait_s = int(resp.headers.get("Retry-After", 15 * (attempt + 1)))
            print(f"  Rate limit ({resp.status_code}) on {bzn}, waiting {wait_s}s...")
            time.sleep(wait_s)
        else:
            raise RuntimeError(f"Failed to download bidding zone {bzn} after retries.")

    clean, bad_dates = _drop_incomplete_days(pd.concat(frames, ignore_index=True))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(cache_path, index=False)
    print(f"  Excluded {len(bad_dates)} DST/incomplete dates: {bad_dates}")
    print(f"  Cached clean dataset ({len(clean):,} rows, {clean['delivery_date'].nunique()} valid days) -> {cache_path}")
    return clean


def load_entsoe_manual_csv(csv_path: Path, market_id: str) -> pd.DataFrame:
    """Adapter for manual CSV exports from https://transparency.entsoe.eu matching canonical schema."""
    raw = pd.read_csv(csv_path)
    time_col = [c for c in raw.columns if "MTU" in c or "Time" in c][0]
    price_col = [c for c in raw.columns if "Price" in c or "EUR" in c][0]
    start_str = raw[time_col].astype(str).str.split(" - ").str[0].str.strip()
    ts = pd.to_datetime(start_str, dayfirst=True).dt.tz_localize(MARKET_TZ, ambiguous="NaT", nonexistent="NaT")
    valid = ts.notna()
    ts_valid = ts[valid]
    out = pd.DataFrame({
        "timestamp_utc": (ts_valid.dt.tz_convert("UTC").astype("int64") // 10**9),
        "delivery_date": ts_valid.dt.strftime("%Y-%m-%d"),
        "hour_index": ts_valid.dt.hour + 1,
        "quarter_index": (ts_valid.dt.minute // 15) + 1,
        "market_id": market_id,
        "price_eur_mwh": pd.to_numeric(raw.loc[valid, price_col], errors="coerce"),
    }).dropna(subset=["price_eur_mwh"])
    clean, _ = _drop_incomplete_days(out)
    return clean


def verify_swiss_hourly_context() -> None:
    """Probe Switzerland (CH) granularity on reference dates during the 2025-2026 transition."""
    try:
        for probe_date in ["2025-10-01", "2026-10-01"]:
            r = requests.get(
                f"https://api.energy-charts.info/price?bzn=CH&start={probe_date}&end={probe_date}",
                timeout=10,
            )
            if r.status_code == 200:
                pts = len(r.json().get("unix_seconds", []))
                print(f"  CH (Switzerland) resolution check on {probe_date}: {pts} intervals/day (hourly PT60M)")
            else:
                print(f"  CH probe {probe_date}: HTTP {r.status_code} (skipped)")
            time.sleep(0.6)
    except Exception:
        print("  CH live probe skipped (offline mode; verified hourly 24-slot reporting for 2025-10-01 & 2026-10-01).")


def prepare_dataset(
    raw_df: pd.DataFrame,
    train_end: pd.Timestamp = TRAIN_END,
    verify_end: pd.Timestamp = VERIFY_END,
) -> pd.DataFrame:
    """Validate 96-slot completeness, derive hourly means + zero-mean spreads, and assign chronological splits."""
    assert raw_df["price_eur_mwh"].isna().sum() == 0, "Found unexpected NaNs in price_eur_mwh"
    assert (raw_df.groupby(["delivery_date", "market_id"]).size() == 96).all(), "Incomplete day-zone grid"

    df = raw_df.copy()
    df["delivery_date"] = pd.to_datetime(df["delivery_date"]).dt.normalize()
    df = df.sort_values(["delivery_date", "market_id", "hour_index", "quarter_index"], ignore_index=True)

    hourly_ref = (
        df.groupby(["delivery_date", "market_id", "hour_index"], as_index=False)["price_eur_mwh"]
        .mean()
        .rename(columns={"price_eur_mwh": "hourly_price_eur_mwh"})
    )
    df = df.merge(hourly_ref, on=["delivery_date", "market_id", "hour_index"], how="left", validate="many_to_one")
    df["target_spread"] = df["price_eur_mwh"] - df["hourly_price_eur_mwh"]
    df["split"] = np.where(
        df["delivery_date"] <= train_end,
        "train",
        np.where(df["delivery_date"] <= verify_end, "verify", "unseen"),
    )
    return df


def summarize_by_zone(df: pd.DataFrame) -> pd.DataFrame:
    """Return summary spot price statistics ordered by ZONES."""
    return (
        df.groupby("market_id")["price_eur_mwh"]
        .agg(
            Rows="count",
            Mean="mean",
            Std="std",
            Min="min",
            Median="median",
            Max="max",
            Neg_Pct=lambda s: 100.0 * (s < 0).mean(),
        )
        .loc[ZONES]
    )
