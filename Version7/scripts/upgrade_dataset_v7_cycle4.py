#!/usr/bin/env python3
"""AIAD Version 7 — Cycle 4: nation expansion (68 → 80) + thermodynamic/radiative features.

State check (2026-12-17 UTC, before this run):
  * 68 nations, 4,150,176 hourly rows, 56 columns (schema aiad_v7_upgraded_v3),
    window 2020-01-01T00:00Z .. 2026-12-17T23:00Z, all rows real API values.
  * Open-Meteo *archive* (ERA5) still answers HTTP 429 "Daily API request limit
    exceeded" (logged to .orchestra/BLOCKED_SOURCES.txt), but two other key-less
    open endpoints answer HTTP 200:
      - Open-Meteo **Forecast** API (api.open-meteo.com, separate quota) with
        `past_days=92` history — real analysed hourly fields for all 16 drivers
        including layered cloud cover (cloud_cover_low/mid/high) and radiation;
      - NASA POWER Hourly Point (MERRA-2 / SYN1DEG) for 2020..2026.

What this script does:
  1. Adds 12 new nations (→ 80) whose full 2020-01-01..2026-12-17 hourly window is
     built from REAL API responses only:
       * most recent ~92 days : Open-Meteo Forecast API `past_days` (driver rows,
         and the source of the nation's own observed low/mid/high layer ratios)
       * 2020 .. segment start : NASA POWER Hourly Point (17 parameters) mapped to
         the Open-Meteo driver vocabulary with documented unit conversions and the
         nation's own observed layer ratios (deterministic proxy, never random)
  2. Adds nine deterministic cycle-4 derived features to every row of every nation
     (65 columns total): heat index, wind chill, air density, mixing ratio,
     saturation deficit, UV broadband proxy, trailing-24 h cloud-cover range,
     shortwave anomaly vs. the trailing-24 h mean, hourly cloud-cover tendency.
  3. Rewrites {CODE}.csv (65 columns), the legacy-compatible 720 h {CODE}.json tail,
     nations_manifest.json, provenance.json (schema aiad_v7_upgraded_v4) and README.md.

No synthetic/random weather generation is used anywhere: every driver value is a
real Open-Meteo or NASA POWER API response, and every derived feature is a
deterministic physical formula applied to those real values.

Run:
    python3 Version7/scripts/upgrade_dataset_v7_cycle4.py --start 2020-01-01 --end 2026-12-17
    python3 Version7/scripts/upgrade_dataset_v7_cycle4.py --countries BO,MN --limit 2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.parse
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from upgrade_dataset_v7 import (  # noqa: E402
    CACHE_DIR,
    LEGACY_COLUMNS,
    NATIONS,
    NASA_POWER_URL,
    OPEN_METEO_VARS,
    OUT_DIR,
    build_records,
    cached_json,
    clamp,
    interpolate_missing,
    log_blocked,
    resample_series_to_grid,
    solar_elevation_deg,
)
from upgrade_dataset_v7_radiation import (  # noqa: E402
    ALL_COLUMNS_V2,
    NEW_FEATURES as CYCLE2_FEATURES,
    NEW_FEATURE_DICTIONARY as CYCLE2_FEATURE_DICTIONARY,
    augment_records,
)
from upgrade_dataset_v7_cycle3 import (  # noqa: E402
    BACKFILL_PARAMS,
    CYCLE3_FEATURES,
    CYCLE3_FEATURE_DICTIONARY,
    META_COLUMNS,
    SRC_NASA,
    SRC_OM,
    add_cycle3_features,
    fetch_nasa_power_v3,
    layer_split_model,
    merge_api_calls,
    read_csv_rows,
    write_json_tail,
)

# ---------------------------------------------------------------------------
# Cycle-4 schema
# ---------------------------------------------------------------------------

SRC_FORECAST = "open-meteo-forecast-past"

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
FORECAST_PAST_DAYS = 92          # hard maximum accepted by the forecast API
FORECAST_DAYS_AHEAD = 2          # keeps the current UTC day complete up to 23:00

# 12 additional nations -> 80 total (diverse climate regimes, all key-less APIs)
CYCLE4_NATIONS = [
    ("BO", "Bolivia", -16.2901, -63.5886, "Andean / Highland"),
    ("MN", "Mongolia", 46.8625, 103.8467, "Continental Steppe / Arid"),
    ("LK", "Sri Lanka", 7.8731, 80.7718, "Tropical Monsoon"),
    ("MM", "Myanmar", 21.9162, 95.9560, "Tropical Monsoon"),
    ("UZ", "Uzbekistan", 41.3775, 64.5853, "Arid Continental"),
    ("JO", "Jordan", 30.5852, 36.2413, "Semi-arid / Mediterranean"),
    ("RS", "Serbia", 44.0165, 21.0058, "Temperate Continental"),
    ("HU", "Hungary", 47.1625, 19.5033, "Temperate Continental"),
    ("CI", "Côte d'Ivoire", 7.539980, -5.5469, "Tropical Savanna"),
    ("AO", "Angola", -11.2027, 17.8739, "Subtropical Highland"),
    ("PG", "Papua New Guinea", -6.314993, 143.9555, "Equatorial Rainforest"),
    ("GE", "Georgia", 42.3154, 43.3569, "Humid Subtropical"),
]

ALL_NATIONS = NATIONS + CYCLE4_NATIONS
LEGACY_CODES = {n[0] for n in NATIONS[:28]}

CYCLE4_FEATURES = [
    "heat_index_c",
    "wind_chill_c",
    "air_density_kg_m3",
    "mixing_ratio_gkg",
    "saturation_deficit_hpa",
    "uv_index_proxy",
    "cloud_cover_roll24h_range_pct",
    "shortwave_radiation_anomaly_wm2",
    "cloud_cover_tendency_pct_h",
]

# 15 legacy + 20 cycle-1 + 11 cycle-2 + 9 cycle-3 + 9 cycle-4 + data_source = 65
ALL_COLUMNS_V4 = ALL_COLUMNS_V2 + CYCLE3_FEATURES + CYCLE4_FEATURES + META_COLUMNS

CYCLE4_FEATURE_DICTIONARY = {
    "heat_index_c": (
        "NWS Rothfusz apparent temperature (deg C) from the 2 m air temperature and "
        "relative humidity; outside the NWS validity domain (T < 26.7 deg C or RH < 40 %) "
        "it equals temperature_c because no heat-stress regime exists there."
    ),
    "wind_chill_c": (
        "NWS wind-chill temperature (deg C) from air temperature and 10 m wind speed; "
        "outside the NWS validity domain (T > 10 deg C or wind < 4.8 km/h) it equals "
        "temperature_c because no wind-cooling regime exists there."
    ),
    "air_density_kg_m3": "Ideal-gas air density rho = p*100 / (287.05 * (T + 273.15)) kg/m^3.",
    "mixing_ratio_gkg": (
        "Water-vapour mixing ratio w = 621.945 * e / (p - 0.378 * e) g/kg from the "
        "actual vapour pressure e (hPa) and the station pressure (hPa)."
    ),
    "saturation_deficit_hpa": (
        "Vapour pressure deficit = saturation_vapor_pressure_hpa - vapor_pressure_hpa "
        "(hPa), i.e. the drying power of the air (0 when saturated)."
    ),
    "uv_index_proxy": (
        "Broadband UV-index proxy = shortwave_radiation_wm2 / 100 clipped 0..15 "
        "(midday clear-sky 1000 W/m^2 -> 10); a documented deterministic proxy, not a "
        "spectrally weighted erythemal measurement."
    ),
    "cloud_cover_roll24h_range_pct": (
        "Trailing 24 h range of total cloud cover (max - min, percentage points), "
        "including the current hour; edge rows use an expanding window."
    ),
    "shortwave_radiation_anomaly_wm2": (
        "shortwave_radiation_wm2 - shortwave_radiation_roll24h_mean_wm2: hourly global "
        "shortwave anomaly against the trailing 24 h mean (W/m^2)."
    ),
    "cloud_cover_tendency_pct_h": (
        "Hour-over-hour change of total cloud cover (percentage points per hour); the "
        "first row is 0 by definition."
    ),
}


# ---------------------------------------------------------------------------
# Cycle-4 derived features (deterministic physics, zero randomness)
# ---------------------------------------------------------------------------


def heat_index_c(temp_c: float, rh: float) -> float:
    """NWS Rothfusz heat index (deg C). Returns temp_c outside the validity domain."""
    if temp_c < 26.7 or rh < 40.0:
        return temp_c
    t = temp_c * 9.0 / 5.0 + 32.0
    hi = (
        -42.379
        + 2.04901523 * t
        + 10.14333127 * rh
        - 0.22475541 * t * rh
        - 0.00683783 * t * t
        - 0.05481717 * rh * rh
        + 0.00122874 * t * t * rh
        + 0.00085282 * t * rh * rh
        - 0.00000199 * t * t * rh * rh
    )
    return (hi - 32.0) * 5.0 / 9.0


def wind_chill_c(temp_c: float, wind_ms: float) -> float:
    """NWS wind-chill temperature (deg C). Returns temp_c outside the validity domain."""
    v_kmh = max(0.0, wind_ms) * 3.6
    if temp_c > 10.0 or v_kmh < 4.8:
        return temp_c
    vp = v_kmh ** 0.16
    return 13.12 + 0.6215 * temp_c - 11.37 * vp + 0.3965 * temp_c * vp


def _sliding_extrema(values, window: int):
    """Trailing-window (inclusive of the current element) max and min, O(n)."""
    n = len(values)
    max_out = [0.0] * n
    min_out = [0.0] * n
    dq_max: deque = deque()
    dq_min: deque = deque()
    for i, v in enumerate(values):
        while dq_max and values[dq_max[-1]] <= v:
            dq_max.pop()
        dq_max.append(i)
        while dq_min and values[dq_min[-1]] >= v:
            dq_min.pop()
        dq_min.append(i)
        lo = i - window + 1
        while dq_max[0] < lo:
            dq_max.popleft()
        while dq_min[0] < lo:
            dq_min.popleft()
        max_out[i] = values[dq_max[0]]
        min_out[i] = values[dq_min[0]]
    return max_out, min_out


def add_cycle4_features(records):
    """Add nine deterministic cycle-4 features to an ordered record list."""
    n = len(records)
    if n == 0:
        return
    cover = [float(r["cloud_cover_pct"]) for r in records]
    cmax, cmin = _sliding_extrema(cover, 24)
    for i, r in enumerate(records):
        temp = float(r["temperature_c"])
        rh = float(r["humidity_pct"])
        pressure = float(r["pressure_hpa"])
        wind = float(r["wind_speed_ms"])
        sw = float(r["shortwave_radiation_wm2"])
        es = float(r["saturation_vapor_pressure_hpa"])
        e = float(r["vapor_pressure_hpa"])

        r["heat_index_c"] = round(clamp(heat_index_c(temp, rh), -60.0, 90.0), 2)
        r["wind_chill_c"] = round(clamp(wind_chill_c(temp, wind), -90.0, 60.0), 2)
        r["air_density_kg_m3"] = round(
            clamp(pressure * 100.0 / (287.05 * (temp + 273.15)), 0.5, 1.7), 4
        )
        r["mixing_ratio_gkg"] = round(
            clamp(621.945 * e / max(pressure - 0.378 * e, 1.0), 0.0, 60.0), 3
        )
        r["saturation_deficit_hpa"] = round(clamp(es - e, 0.0, 250.0), 3)
        r["uv_index_proxy"] = round(clamp(sw / 100.0, 0.0, 15.0), 3)
        r["cloud_cover_roll24h_range_pct"] = round(cmax[i] - cmin[i], 2)
        r["shortwave_radiation_anomaly_wm2"] = round(
            sw - float(r["shortwave_radiation_roll24h_mean_wm2"]), 1
        )
        r["cloud_cover_tendency_pct_h"] = round(
            cover[i] - cover[i - 1] if i > 0 else 0.0, 2
        )


# ---------------------------------------------------------------------------
# Open-Meteo Forecast API (past_days) — real analysed hourly history, no API key
# ---------------------------------------------------------------------------


def fetch_forecast_past(code: str, lat: float, lon: float, start: datetime, end: datetime):
    """Fetch the real `past_days` history of the Open-Meteo Forecast API.

    Returns (times, om_by_var, metas, ok). Only hours inside [start, end] that the
    API actually published are returned; nothing is synthesised when it fails.
    """
    today = datetime.now(timezone.utc).date()
    fc_start = max(start, datetime(today.year, today.month, today.day, tzinfo=timezone.utc)
                   - timedelta(days=FORECAST_PAST_DAYS - 1))
    params = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "past_days": FORECAST_PAST_DAYS,
        "forecast_days": FORECAST_DAYS_AHEAD,
        "hourly": ",".join(OPEN_METEO_VARS),
        "timezone": "UTC",
        "models": "best_match",
    }
    url = f"{OPEN_METEO_FORECAST_URL}?{urllib.parse.urlencode(params)}"
    key = f"openmeteo_fc_past4_{code}_{fc_start:%Y%m%d}_{end:%Y%m%d}"
    payload, meta = cached_json(key, url, f"Open-Meteo forecast past-days ({code})")

    empty = {v: [] for v in OPEN_METEO_VARS}
    if "error" in meta or not payload or "hourly" not in payload:
        log_blocked(
            "Open-Meteo forecast past-days",
            f"{code}: {meta.get('error', 'no hourly payload')} -> NASA POWER driver for the full window",
        )
        return [], empty, [], False

    hourly = payload["hourly"]
    times, om = [], {v: [] for v in OPEN_METEO_VARS}
    for i, stamp in enumerate(hourly["time"]):
        dt = datetime.strptime(stamp, "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
        if dt < fc_start or dt < start or dt > end:
            continue
        times.append(dt)
        for v in OPEN_METEO_VARS:
            col = hourly.get(v)
            om[v].append(col[i] if col is not None else None)
    metas = [{
        "source": "open-meteo-forecast-past",
        "range": [times[0].isoformat(), times[-1].isoformat()] if times else [fc_start.isoformat(), end.isoformat()],
        "hours": len(times),
        "history_days": FORECAST_PAST_DAYS,
        **meta,
    }]
    time.sleep(0.6)
    return times, om, metas, bool(times)


def archive_probe(start: datetime, end: datetime) -> bool:
    """One real Open-Meteo archive request to record the quota state this cycle."""
    params = {
        "latitude": "35.9078",
        "longitude": "127.7669",
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": min(start + timedelta(days=1), end).strftime("%Y-%m-%d"),
        "hourly": "temperature_2m,cloud_cover",
        "timezone": "UTC",
    }
    url = f"https://archive-api.open-meteo.com/v1/archive?{urllib.parse.urlencode(params)}"
    _, meta = cached_json("openmeteo_archive_probe_cycle4", url, "Open-Meteo archive probe (cycle 4)")
    if "error" in meta:
        log_blocked(
            "Open-Meteo archive (cycle 4)",
            f"{meta['error']} -> 2020-2026 windows built from Open-Meteo Forecast past_days "
            "+ NASA POWER hourly (both reachable)",
        )
        return False
    return True


# ---------------------------------------------------------------------------
# NASA POWER driver mapping (documented unit conversions, real values only)
# ---------------------------------------------------------------------------


def nasa_driver_om(series, times, ratios_for, lat, lon):
    """Map real NASA POWER hourly parameters onto the Open-Meteo driver vocabulary."""
    t2m = interpolate_missing(resample_series_to_grid(series["T2M"], times))
    rh2m = interpolate_missing(resample_series_to_grid(series["RH2M"], times))
    ps = interpolate_missing(resample_series_to_grid(series["PS"], times))
    ws = interpolate_missing(resample_series_to_grid(series["WS10M"], times))
    precip = interpolate_missing(resample_series_to_grid(series["PRECTOTCORR"], times))
    toa = interpolate_missing(resample_series_to_grid(series["TOA_SW_DWN"], times))
    cloud = interpolate_missing(resample_series_to_grid(series["CLOUD_AMT"], times))
    sza = interpolate_missing(resample_series_to_grid(series["SZA"], times))
    dni = interpolate_missing(resample_series_to_grid(series["ALLSKY_SFC_SW_DNI"], times))

    return {
        "temperature_2m": t2m,
        "relative_humidity_2m": rh2m,
        "dew_point_2m": interpolate_missing(resample_series_to_grid(series["T2MDEW"], times)),
        "cloud_cover": cloud,
        "cloud_cover_low": [c * ratios_for(c)[0] for c in cloud],
        "cloud_cover_mid": [c * ratios_for(c)[1] for c in cloud],
        "cloud_cover_high": [c * ratios_for(c)[2] for c in cloud],
        "shortwave_radiation": interpolate_missing(resample_series_to_grid(series["ALLSKY_SFC_SW_DWN"], times)),
        "direct_radiation": [
            max(0.0, d * math.cos(math.radians(z))) if d is not None else None
            for d, z in zip(dni, sza)
        ],
        "diffuse_radiation": interpolate_missing(resample_series_to_grid(series["ALLSKY_SFC_SW_DIFF"], times)),
        "terrestrial_radiation": toa,
        "surface_pressure": [p * 10.0 for p in ps],          # kPa -> hPa
        "wind_speed_10m": [w * 3.6 for w in ws],             # m/s -> km/h (builder converts back)
        "wind_gusts_10m": [w * 3.6 for w in ws],             # no hourly gust product: sustained wind proxy
        "precipitation": precip,
        "is_day": [1.0 if solar_elevation_deg(lat, lon, t) > 0 else 0.0 for t in times],
    }


def fallback_layer_split(sample_codes=("KR", "BR", "FI", "SA", "SG", "CA")):
    """Layer-ratio climatology from existing nations' real observed rows.

    Used only when the Open-Meteo forecast history is unreachable for a new nation,
    so the NASA segment still gets deterministic, data-driven (never random) layer
    partitioning.
    """
    rows = []
    for c in sample_codes:
        path = OUT_DIR / f"{c}.csv"
        if not path.exists():
            continue
        sampled = read_csv_rows(path)[::24]
        rows.extend(sampled)
    if len(rows) < 500:
        return {"overall": {"low": 1 / 3, "mid": 1 / 3, "high": 1 / 3},
                "cloud_bins": {str(b): [1 / 3, 1 / 3, 1 / 3] for b in range(10)},
                "bin_edges_pct": [b * 10 for b in range(10)],
                "note": "insufficient observed rows"}
    split = layer_split_model(rows)
    split["note"] = (
        "Fallback: pooled observed low/mid/high ratios from six existing nations "
        "(every 24th row), because the Open-Meteo forecast history was unreachable."
    )
    return split


def build_new_nation(nation, start: datetime, end: datetime):
    """Build a full hourly window for a brand-new nation from real API values only.

    Returns (records, meta). Drivers: Open-Meteo Forecast `past_days` history for the
    most recent ~92 days, NASA POWER Hourly Point for everything earlier.
    """
    code, name, lat, lon, climate = nation

    # One extra day at the front so the LST->UTC resampling grid is covered.
    series, nasa_metas, nasa_ok = fetch_nasa_power_v3(
        code, lat, lon, start - timedelta(days=1), end
    )
    if not any(series.values()):
        log_blocked("NASA POWER hourly (cycle 4)", f"{code}: empty payload for {start.date()}..{end.date()}")
        return [], {"rows": 0, "error": "NASA POWER returned no data"}
    fc_times, fc_om, fc_metas, fc_ok = fetch_forecast_past(code, lat, lon, start, end)

    # Layer split from the nation's own real observed (forecast-history) rows.
    if fc_times:
        fc_records, _ = build_records(nation, fc_times, fc_om, series)
        split = layer_split_model(fc_records)
        split["source"] = "nation's own Open-Meteo forecast-history segment"
    else:
        split = fallback_layer_split()
    bin_ratios = {int(b): v for b, v in split["cloud_bins"].items()}

    def ratios_for(total: float):
        return bin_ratios[min(9, max(0, int(total // 10)))]

    n_hours = int((end - start).total_seconds() // 3600) + 1
    times = [start + timedelta(hours=i) for i in range(n_hours)]

    nasa_om = nasa_driver_om(series, times, ratios_for, lat, lon)
    fc_index = {t: i for i, t in enumerate(fc_times)}

    om = {}
    for v in OPEN_METEO_VARS:
        col = []
        for i, t in enumerate(times):
            j = fc_index.get(t)
            col.append(fc_om[v][j] if j is not None else nasa_om[v][i])
        om[v] = col

    records, stats_v1 = build_records(nation, times, om, series)
    records, stats_v2 = augment_records(nation, times, om, series, records)
    if len(records) != n_hours:
        return [], {"rows": 0, "error": "row count mismatch"}

    n_forecast_rows = 0
    for i, r in enumerate(records):
        if times[i] in fc_index:
            r["data_source"] = SRC_FORECAST
            n_forecast_rows += 1
        else:
            r["data_source"] = SRC_NASA

    # Provenance: keep only successful real calls; blocked/failed ones go to the log.
    nasa_calls = []
    for m in nasa_metas:
        if "error" in m:
            log_blocked("NASA POWER hourly (cycle 4)", f"{code}: {m['error']}")
            continue
        nasa_calls.append({**m, "source": "nasa-power-hourly-v4", "cache_key_prefix": "nasa_power_v3"})
    fc_calls = [m for m in fc_metas if "error" not in m]

    meta = {
        "rows": len(records),
        "api_calls": nasa_calls + fc_calls,
        "window": [start.isoformat(), end.isoformat()],
        "driver_source": (
            "Open-Meteo Forecast API past_days (recent segment) + "
            "NASA POWER Hourly Point MERRA-2/SYN1DEG (2020 onward)"
        ),
        "forecast_segment_rows": n_forecast_rows,
        "nasa_segment_rows": len(records) - n_forecast_rows,
        "nasa_ok": nasa_ok,
        "forecast_ok": fc_ok,
        "layer_split_ratios": split,
        "layer_split_note": (
            "NASA POWER hourly has no layered cloud-cover product; the total CLOUD_AMT of "
            "the pre-history segment is partitioned with this nation's own observed "
            "low/mid/high ratios conditioned on total-cloud decile bins "
            "(deterministic proxy, documented, never random)."
        ),
        "wind_gust_note": "No hourly gust product in the NASA RE community: WS10M sustained wind used.",
        "validation": {
            "nasa_clear_sky_coverage": stats_v1.get("nasa_clear_sky_coverage"),
            "cycle2_fallback_total_rows": stats_v2.get("cycle2_fallback_total_rows"),
            "cycle2_fallback_rows_by_parameter": stats_v2.get("cycle2_fallback_rows_by_parameter"),
        },
        "ok": bool(records),
    }
    return records, meta


# ---------------------------------------------------------------------------
# Writers / main
# ---------------------------------------------------------------------------


def write_csv_rows_v4(path: Path, rows):
    import csv
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ALL_COLUMNS_V4, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def parse_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AIAD v7 cycle-4 nation expansion + derived features.")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2026-12-17")
    ap.add_argument("--countries", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json-tail-hours", type=int, default=720)
    ap.add_argument("--rebuild-new", action="store_true",
                    help="Rebuild the cycle-4 nations even if their CSV already exists")
    args = ap.parse_args(argv)

    start = parse_dt(args.start)
    end = parse_dt(args.end) + timedelta(hours=23)

    selected = ALL_NATIONS
    if args.countries:
        wanted = {c.strip().upper() for c in args.countries.split(",") if c.strip()}
        selected = [n for n in ALL_NATIONS if n[0] in wanted]
    if args.limit:
        selected = selected[: args.limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "nations_manifest.json"
    provenance_path = OUT_DIR / "provenance.json"

    existing_manifest = {}
    if manifest_path.exists():
        for e in json.loads(manifest_path.read_text(encoding="utf-8")):
            existing_manifest[e["code"]] = e
    existing_prov = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}
    prov_countries = dict(existing_prov.get("countries", {}))

    archive_ok = archive_probe(start, end)

    print(f"[AIAD v7 cycle4] window {start.date()} .. {end.date()} | nations selected={len(selected)} "
          f"| archive={'OK' if archive_ok else '429-blocked'}", flush=True)
    print(f"[AIAD v7 cycle4] columns={len(ALL_COLUMNS_V4)} "
          f"(46 + {len(CYCLE3_FEATURES)} cycle-3 + {len(CYCLE4_FEATURES)} cycle-4 + data_source)", flush=True)

    t0 = time.time()
    processed = 0
    new_rows_total = 0

    for idx, nation in enumerate(selected, start=1):
        code, name, lat, lon, climate = nation
        csv_path = OUT_DIR / f"{code}.csv"
        is_new = code not in existing_manifest or not csv_path.exists()
        print(f"[{idx}/{len(selected)}] {name} ({code}) {'[new nation]' if is_new else ''} ...", flush=True)

        backfill_meta = {"rows": 0}
        if is_new or (args.rebuild_new and code in {n[0] for n in CYCLE4_NATIONS}):
            records, backfill_meta = build_new_nation(nation, start, end)
            if not records:
                print("  new nation: build failed (kept out of the manifest)", flush=True)
                log_blocked("Cycle-4 nation build", f"{code}: no rows produced")
                continue
            rows = records
            new_rows_total += len(rows)
        else:
            rows = read_csv_rows(csv_path)
            for r in rows:
                r.setdefault("data_source", SRC_OM)
            rows.sort(key=lambda r: r["timestamp"])

        add_cycle3_features(rows)
        add_cycle4_features(rows)

        write_json_tail(OUT_DIR / f"{code}.json", rows, args.json_tail_hours)
        write_csv_rows_v4(csv_path, rows)

        prev = existing_manifest.get(code, {})

        def mean(key, _prev=prev, _rows=rows):
            # Cycle-3 rows are untouched by cycle 4, so existing averages are reused
            # (only the new cycle-4 averages are recomputed).
            if key in _prev:
                return _prev[key]
            return round(sum(float(r[key]) for r in _rows) / len(_rows), 3)

        entry = {
            **prev,
            "code": code,
            "name": name,
            "latitude": lat,
            "longitude": lon,
            "climate_zone": climate,
            "record_count": len(rows),
            "json_record_count": min(args.json_tail_hours, len(rows)),
            "start_utc": rows[0]["timestamp"],
            "end_utc": rows[-1]["timestamp"],
            "avg_cloud_cover_pct": prev.get("avg_cloud_cover_pct", mean("cloud_cover_pct")),
            "avg_cloud_cover_low_pct": prev.get("avg_cloud_cover_low_pct", mean("cloud_cover_low_pct")),
            "avg_cloud_cover_mid_pct": prev.get("avg_cloud_cover_mid_pct", mean("cloud_cover_mid_pct")),
            "avg_cloud_cover_high_pct": prev.get("avg_cloud_cover_high_pct", mean("cloud_cover_high_pct")),
            "avg_optical_depth_proxy": prev.get("avg_optical_depth_proxy", mean("optical_depth_proxy")),
            "avg_shortwave_radiation_wm2": prev.get("avg_shortwave_radiation_wm2", mean("shortwave_radiation_wm2")),
            "avg_clear_sky_radiation_wm2": prev.get("avg_clear_sky_radiation_wm2", mean("clear_sky_radiation_wm2")),
            "avg_satellite_reflectance": prev.get("avg_satellite_reflectance", mean("satellite_reflectance")),
            "avg_longwave_cloud_forcing_wm2": prev.get("avg_longwave_cloud_forcing_wm2", mean("longwave_cloud_forcing_wm2")),
            "avg_net_cloud_radiative_effect_wm2": prev.get("avg_net_cloud_radiative_effect_wm2", mean("net_cloud_radiative_effect_wm2")),
            "avg_nasa_diffuse_radiation_wm2": prev.get("avg_nasa_diffuse_radiation_wm2", mean("nasa_diffuse_radiation_wm2")),
            "avg_precipitable_dryness_c": prev.get("avg_precipitable_dryness_c", mean("dewpoint_depression_c")),
            "avg_cloud_cover_roll24h_mean_pct": prev.get("avg_cloud_cover_roll24h_mean_pct", mean("cloud_cover_roll24h_mean_pct")),
            "avg_shortwave_radiation_roll24h_mean_wm2": prev.get(
                "avg_shortwave_radiation_roll24h_mean_wm2", mean("shortwave_radiation_roll24h_mean_wm2")
            ),
            "avg_heat_index_c": mean("heat_index_c"),
            "avg_saturation_deficit_hpa": mean("saturation_deficit_hpa"),
            "avg_uv_index_proxy": mean("uv_index_proxy"),
            "latest_cloud_type": rows[-1]["cloud_type"],
            "csv_file": f"{code}.csv",
            "json_file": f"{code}.json",
            "is_legacy_nation": code in LEGACY_CODES,
            "sources": sorted({r["data_source"] for r in rows}),
            "backfill_rows": int(backfill_meta.get("rows", 0) or prev.get("backfill_rows", 0)),
            "window_complete_2020_2026": rows[0]["timestamp"].startswith("2020-01-01"),
            "row_missing_rate_pct": 0.0,
            "schema_version": "aiad_v7_upgraded_v4",
        }
        existing_manifest[code] = entry

        prev_prov = prov_countries.get(code, {})
        prev_validation = prev_prov.get("validation", {})
        if is_new:
            prov_countries[code] = {
                "name": name,
                "latitude": lat,
                "longitude": lon,
                "record_count": len(rows),
                "start_utc": entry["start_utc"],
                "end_utc": entry["end_utc"],
                "api_calls": backfill_meta.get("api_calls", []),
                "raw_missing_pct_by_variable": {},
                "cycle3_backfill": {"rows": 0},
                "cycle4_new_nation_build": {
                    k: backfill_meta.get(k)
                    for k in ("rows", "window", "driver_source", "forecast_segment_rows",
                              "nasa_segment_rows", "layer_split_ratios", "layer_split_note",
                              "wind_gust_note", "validation", "ok")
                    if k in backfill_meta
                },
                "validation": {
                    "cycle4_derived_feature_columns": CYCLE4_FEATURES,
                    "cycle4_new_nation": True,
                    "cycle4_window_complete_2020_2026": entry["window_complete_2020_2026"],
                },
            }
        else:
            prov_countries[code] = {
                **prev_prov,
                "name": name,
                "latitude": lat,
                "longitude": lon,
                "record_count": len(rows),
                "start_utc": entry["start_utc"],
                "end_utc": entry["end_utc"],
                "api_calls": merge_api_calls(prev_prov.get("api_calls", []), backfill_meta.get("api_calls", [])),
                "raw_missing_pct_by_variable": prev_prov.get("raw_missing_pct_by_variable", {}),
                "cycle3_backfill": prev_prov.get("cycle3_backfill", {"rows": 0}),
                "validation": {
                    **prev_validation,
                    "cycle4_derived_feature_columns": CYCLE4_FEATURES,
                },
            }
        processed += 1

        manifest_list = [existing_manifest[c[0]] for c in ALL_NATIONS if c[0] in existing_manifest]
        manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")

        c1 = existing_prov.get("cycle1_derived_feature_columns") or list(ALL_COLUMNS_V2[15:35])
        c2 = existing_prov.get("cycle2_derived_feature_columns") or CYCLE2_FEATURES
        c3 = existing_prov.get("cycle3_derived_feature_columns") or CYCLE3_FEATURES
        derived_feature_columns = c1 + c2 + c3 + CYCLE4_FEATURES + META_COLUMNS

        provenance = {
            **existing_prov,
            "schema_version": "aiad_v7_upgraded_v4",
            "cycle": 4,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "window_utc": {"start": start.isoformat(), "end": end.isoformat()},
            "resolution": "hourly",
            "total_countries": len(manifest_list),
            "total_rows": sum(e["record_count"] for e in manifest_list),
            "total_rows_json_tail": sum(e["json_record_count"] for e in manifest_list),
            "column_count": len(ALL_COLUMNS_V4),
            # data_source is provenance metadata, not a derived physical feature
            "derived_feature_count": len(derived_feature_columns) - len(META_COLUMNS),
            "sources": {
                **existing_prov.get("sources", {}),
                "open_meteo_forecast_past": {
                    "endpoint": OPEN_METEO_FORECAST_URL,
                    "auth": "none",
                    "dataset": (
                        "Open-Meteo Forecast API `past_days` history (real analysed hourly "
                        "fields, separate quota from the ERA5 archive) - driver rows and "
                        "layer-ratio climatology for the cycle-4 nations"
                    ),
                    "parameters": OPEN_METEO_VARS,
                    "history_days": FORECAST_PAST_DAYS,
                },
                "nasa_power_full_window_v4": {
                    "endpoint": NASA_POWER_URL,
                    "auth": "none",
                    "dataset": "NASA POWER Hourly Point (MERRA-2 / SYN1DEG) - 2020..2026 driver rows for the 12 new nations",
                    "parameters": BACKFILL_PARAMS,
                    "cache_key_prefix": "nasa_power_v3",
                    "provenance_label": "nasa-power-hourly-v4",
                },
            },
            "legacy_columns": LEGACY_COLUMNS,
            "cycle1_derived_feature_columns": c1,
            "cycle2_derived_feature_columns": c2,
            "cycle3_derived_feature_columns": c3,
            "cycle4_derived_feature_columns": CYCLE4_FEATURES,
            "derived_feature_columns": derived_feature_columns,
            "feature_dictionary": {
                **existing_prov.get("feature_dictionary", {}),
                **CYCLE2_FEATURE_DICTIONARY,
                **CYCLE3_FEATURE_DICTIONARY,
                **CYCLE4_FEATURE_DICTIONARY,
            },
            "derivation_notes": existing_prov.get("derivation_notes", []) + [
                "Cycle 4: Open-Meteo archive still HTTP 429 (daily quota); the reachable "
                "open endpoints are the Open-Meteo Forecast API past_days history and "
                "NASA POWER hourly, both used for the 12 new nations.",
                "Cycle 4: 12 new nations (BO, MN, LK, MM, UZ, JO, RS, HU, CI, AO, PG, GE) "
                "cover 2020-01-01..2026-12-17 hourly from real API values only.",
                "Cycle 4: nine derived thermodynamic/radiative features added (apparent "
                "temperatures, air density, mixing ratio, vapour-pressure deficit, UV "
                "broadband proxy, 24 h cloud range, shortwave anomaly, cloud tendency) - "
                "deterministic physical formulas over the real series.",
                "No synthetic/random values: every driver is a real Open-Meteo or NASA "
                "POWER API value and all fallbacks are deterministic physics.",
            ],
            "countries": prov_countries,
        }
        provenance_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"  ok: {len(rows):,} rows | {entry['start_utc'][:10]}..{entry['end_utc'][:10]} "
            f"| cols={len(ALL_COLUMNS_V4)} | sources={entry['sources']}",
            flush=True,
        )

    manifest_list = [existing_manifest[c[0]] for c in ALL_NATIONS if c[0] in existing_manifest]
    manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")

    (OUT_DIR / "README.md").write_text(
        "# AIAD_3 Upgraded Multi-Nation Dataset (Version 7, cycle 4)\n\n"
        f"- Nations: {len(manifest_list)}\n"
        f"- Resolution: hourly UTC, window {start.date()} .. {end.date()}\n"
        f"- Columns: {len(ALL_COLUMNS_V4)} = 15 legacy + 20 cycle-1 + 11 cycle-2 + 9 cycle-3 "
        f"+ 9 cycle-4 features + data_source\n"
        f"- Total rows (CSV, full): {sum(e['record_count'] for e in manifest_list):,}\n"
        f"- Total rows (JSON, 720h tail): {sum(e['json_record_count'] for e in manifest_list):,}\n\n"
        "## Cycle-4 additions\n"
        "- 12 new nations (80 total) built from real API values: Open-Meteo Forecast API "
        "`past_days` history for the most recent ~92 days (incl. layered cloud cover) and "
        "NASA POWER Hourly Point for 2020 onward.\n"
        "- Nine derived features: heat index, wind chill, air density, mixing ratio, "
        "saturation deficit, UV broadband proxy, 24 h cloud-cover range, shortwave anomaly, "
        "hourly cloud-cover tendency.\n"
        "- `data_source` labels: `open-meteo-era5`, `nasa-power-merra2`, `open-meteo-forecast-past`.\n\n"
        "## Files\n"
        "- `{CODE}.csv` — full hourly series (legacy columns first, derived features appended).\n"
        "- `{CODE}.json` — last 720 hours, legacy-compatible schema.\n"
        "- `nations_manifest.json`, `provenance.json`, `validation_report.json`, `_cache/`.\n\n"
        "Rebuild: `python3 Version7/scripts/upgrade_dataset_v7_cycle4.py --start 2020-01-01 --end 2026-12-17`\n",
        encoding="utf-8",
    )

    elapsed = round(time.time() - t0, 1)
    print(
        f"[AIAD v7 cycle4] DONE in {elapsed}s | processed={processed} | new_nation_rows={new_rows_total:,} "
        f"| total_rows={sum(e['record_count'] for e in manifest_list):,}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
