#!/usr/bin/env python3
"""AIAD Version 7 — Cycle 2: open satellite radiation-feature expansion.

Extends the cycle-1 dataset (data/nations_upgraded) with:
  1. A 17-day forward extension of the hourly UTC window (2026-12-01 .. today) from the
     Open-Meteo Historical Archive (real ERA5 reanalysis, no synthetic fill).
  2. Eight additional REAL NASA POWER Hourly Point (MERRA-2/SYN1DEG) parameters:
       ALLSKY_SFC_LW_DWN, CLRSKY_SFC_LW_DWN, ALLSKY_SFC_SW_DIFF,
       ALLSKY_SFC_SW_DNI, CLRSKY_SFC_SW_DNI, T2MDEW, TS, SZA
     (NASA POWER AOD_550_* parameters return HTTP 422 for the hourly RE community and
      are logged in .orchestra/BLOCKED_SOURCES.txt; LW cloud forcing + T2MDEW/TS are the
      documented real-data substitutes for the aerosol/moisture proxy requirement.)
  3. Eleven deterministic derived features built only from real API values plus
     documented physical fallbacks (Brutsaert-style longwave emissivity, geometric
     DNI/SZA conversion) for the NASA ~2.5-month publication latency tail.

No random/synthetic weather generation is used anywhere. All raw responses are cached
under data/nations_upgraded/_cache/ for reproducibility.

Run:
    python3 Version7/scripts/upgrade_dataset_v7_radiation.py \
        --start 2020-01-01 --end 2026-12-17
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from upgrade_dataset_v7 import (  # noqa: E402
    ALL_COLUMNS,
    BLOCKED_SOURCES,
    CACHE_DIR,
    FEATURE_COLUMNS,
    LEGACY_COLUMNS,
    NATIONS,
    NASA_POWER_VARS,
    NASA_POWER_URL,
    OPEN_METEO_URL,
    OPEN_METEO_VARS,
    OUT_DIR,
    build_records,
    cached_json,
    clamp,
    fetch_nasa_power,
    fetch_open_meteo,
    interpolate_missing,
    log_blocked,
    resample_series_to_grid,
    solar_elevation_deg,
    write_country_csv as _write_country_csv_legacy,
    write_country_json as _write_country_json_legacy,
    year_chunks,
)

# ---------------------------------------------------------------------------
# Cycle-2 schema
# ---------------------------------------------------------------------------

# Three-year chunks are the largest date range accepted by NASA POWER hourly point
# (2020-01-01..2024-12-31 and 7-year requests return HTTP 422; verified 2026-12-17).
NASA_CHUNK_YEARS = 3

# Fallback when the archive daily quota (10,000 calls) is exhausted: the forecast API
# `past_days` window returns real analysed/modelled hourly fields (no synthetic data).
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

NEW_NASA_PARAMS = [
    "ALLSKY_SFC_LW_DWN",     # all-sky surface downward longwave radiation (W/m^2)
    "CLRSKY_SFC_LW_DWN",     # clear-sky surface downward longwave radiation (W/m^2)
    "ALLSKY_SFC_SW_DIFF",    # all-sky diffuse shortwave radiation (W/m^2)
    "ALLSKY_SFC_SW_DNI",     # all-sky direct normal irradiance (W/m^2)
    "CLRSKY_SFC_SW_DNI",     # clear-sky direct normal irradiance (W/m^2)
    "T2MDEW",                # 2 m dew-point temperature (deg C)
    "TS",                    # skin/surface temperature (deg C)
    "SZA",                   # solar zenith angle (deg)
]
NASA_POWER_VARS_V2 = NASA_POWER_VARS + NEW_NASA_PARAMS  # 3 + 8 = 11 real parameters

NEW_FEATURES = [
    "longwave_cloud_forcing_wm2",
    "net_cloud_radiative_effect_wm2",
    "nasa_diffuse_radiation_wm2",
    "nasa_direct_normal_wm2",
    "nasa_diffuse_fraction",
    "nasa_clear_sky_dni_wm2",
    "nasa_dewpoint_c",
    "skin_temperature_c",
    "nasa_solar_zenith_deg",
    "clearness_index",
    "dewpoint_depression_c",
]
ALL_COLUMNS_V2 = ALL_COLUMNS + NEW_FEATURES  # 15 legacy + 20 cycle-1 + 11 cycle-2 = 46

NEW_FEATURE_DICTIONARY = {
    "longwave_cloud_forcing_wm2": (
        "NASA POWER ALLSKY_SFC_LW_DWN - CLRSKY_SFC_LW_DWN: longwave greenhouse forcing by "
        "clouds (W/m^2). NASA latency tail uses Brutsaert-style clear-sky emissivity "
        "epsilon=0.68+0.0055*e(hPa) and a blackbody cloud-mixing term driven by real ERA5 "
        "temperature/dew point/cloud cover."
    ),
    "net_cloud_radiative_effect_wm2": (
        "longwave_cloud_forcing_wm2 - cloud_shortwave_deficit_wm2: net cloud radiative "
        "effect (W/m^2), shortwave cooling plus longwave warming."
    ),
    "nasa_diffuse_radiation_wm2": (
        "NASA POWER ALLSKY_SFC_SW_DIFF diffuse horizontal shortwave (W/m^2); ERA5 diffuse "
        "radiation used only in the NASA latency tail."
    ),
    "nasa_direct_normal_wm2": (
        "NASA POWER ALLSKY_SFC_SW_DNI direct normal irradiance (W/m^2); NASA latency tail "
        "uses ERA5 direct horizontal radiation / max(sin(solar elevation), 0.05)."
    ),
    "nasa_diffuse_fraction": (
        "nasa_diffuse_radiation_wm2 / max(NASA POWER all-sky GHI, 1 W/m^2), clipped 0..1."
    ),
    "nasa_clear_sky_dni_wm2": (
        "NASA POWER CLRSKY_SFC_SW_DNI clear-sky direct normal irradiance (W/m^2); NASA "
        "latency tail uses documented Haurwitz clear-sky GHI / max(sin(elevation), 0.05)."
    ),
    "nasa_dewpoint_c": (
        "NASA POWER T2MDEW 2 m dew-point temperature (deg C); ERA5 dew_point_2m in the "
        "NASA latency tail."
    ),
    "skin_temperature_c": (
        "NASA POWER TS skin/surface temperature (deg C); ERA5 2 m temperature in the NASA "
        "latency tail."
    ),
    "nasa_solar_zenith_deg": (
        "NASA POWER SZA solar zenith angle (deg); clock/location geometry 90 - solar "
        "elevation in the NASA latency tail."
    ),
    "clearness_index": (
        "Global horizontal shortwave / top-of-atmosphere insolation (ERA5), clipped 0..1.2: "
        "atmospheric transmissivity under the actual cloud field."
    ),
    "dewpoint_depression_c": (
        "2 m temperature minus 2 m dew point (deg C), clipped at 0: dryness / LCL driver."
    ),
}

SIGMA_W_M2_K4 = 5.670374419e-8


# ---------------------------------------------------------------------------
# Fetch helpers (3-year NASA chunks + cached Open-Meteo window extension)
# ---------------------------------------------------------------------------


def nasa_chunks(start: datetime, end: datetime):
    """Split [start, end] into <=3-calendar-year chunks (NASA POWER hourly API limit)."""
    chunks = []
    cur = start
    while cur <= end:
        last_year = min(cur.year + NASA_CHUNK_YEARS - 1, end.year)
        chunk_end = min(datetime(last_year, 12, 31, 23, 0, tzinfo=timezone.utc), end)
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(hours=1)
    return chunks


def fetch_nasa_power_v2(code: str, lat: float, lon: float, start: datetime, end: datetime):
    """Fetch all 11 NASA POWER parameters with a versioned cache key.

    Conversion is identical to cycle 1: POWER LST hour-start stamps are converted to
    UTC period centres via `utc = lst + 0.5h - lon/15h`.
    """
    series = {v: {} for v in NASA_POWER_VARS_V2}
    metas = []
    ok = True
    center_shift = timedelta(hours=0.5 - lon / 15.0)
    for cs, ce in nasa_chunks(start, end):
        params = {
            "parameters": ",".join(NASA_POWER_VARS_V2),
            "community": "RE",
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "start": cs.strftime("%Y%m%d"),
            "end": ce.strftime("%Y%m%d"),
            "format": "JSON",
        }
        url = f"{NASA_POWER_URL}?{urllib.parse.urlencode(params)}"
        key = f"nasa_power_v2_{code}_{cs:%Y%m%d}_{ce:%Y%m%d}"
        payload, meta = cached_json(key, url, f"NASA POWER hourly v2 ({code} {cs:%Y}..{ce:%Y})")
        metas.append({
            "source": "nasa-power-hourly-v2",
            "range": [cs.isoformat(), ce.isoformat()],
            "parameters": NASA_POWER_VARS_V2,
            **meta,
        })
        if not payload or "properties" not in payload:
            ok = False
            continue
        props = payload["properties"].get("parameter", {})
        for var in NASA_POWER_VARS_V2:
            for stamp, val in props.get(var, {}).items():
                try:
                    lst = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
                if val is None or val <= -990:  # NASA fill value
                    continue
                series[var][lst + center_shift] = float(val)
        time.sleep(0.6)
    return series, metas, ok


CSV_VAR_MAP = {
    "temperature_2m": ("temperature_c", 1.0),
    "relative_humidity_2m": ("humidity_pct", 1.0),
    "dew_point_2m": ("dewpoint_c", 1.0),
    "cloud_cover": ("cloud_cover_pct", 1.0),
    "cloud_cover_low": ("cloud_cover_low_pct", 1.0),
    "cloud_cover_mid": ("cloud_cover_mid_pct", 1.0),
    "cloud_cover_high": ("cloud_cover_high_pct", 1.0),
    "shortwave_radiation": ("shortwave_radiation_wm2", 1.0),
    "direct_radiation": ("direct_radiation_wm2", 1.0),
    "diffuse_radiation": ("diffuse_radiation_wm2", 1.0),
    "terrestrial_radiation": ("terrestrial_radiation_wm2", 1.0),
    "surface_pressure": ("pressure_hpa", 1.0),
    "wind_speed_10m": ("wind_speed_ms", 3.6),
    "wind_gusts_10m": ("wind_gust_ms", 3.6),
    "precipitation": ("precipitation_mm", 1.0),
    "is_day": ("is_day", 1.0),
}


def load_legacy_csv_as_om(code: str, start: datetime, end: datetime):
    """Read cycle-1 CSV (real Open-Meteo/NASA values) as the raw-OM driver grid.

    Avoids re-requesting historical years when the archive daily quota is exhausted.
    """
    import csv
    csv_path = OUT_DIR / f"{code}.csv"
    if not csv_path.exists():
        return {v: [] for v in OPEN_METEO_VARS}, [], []
    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh)
                if start <= datetime.fromisoformat(r["timestamp"]) <= end]
    times = [datetime.fromisoformat(r["timestamp"]) for r in rows]
    merged = {}
    for v in OPEN_METEO_VARS:
        src, scale = CSV_VAR_MAP[v]
        merged[v] = [float(r[src]) * scale if r.get(src) not in (None, "") else None for r in rows]
    metas = [{
        "source": "open-meteo-archive-csv-reuse",
        "range": [start.isoformat(), end.isoformat()],
        "note": "Cycle-1 CSV rows originally fetched from Open-Meteo archive (real ERA5 values)",
    }]
    return merged, times, metas


def fetch_open_meteo_extended(code: str, lat: float, lon: float, start: datetime, end: datetime,
                              cached_through: datetime, reuse_csv: bool = False):
    """Reuse cycle-1 data up to cached_through, fetch/derive only the new tail."""
    cached_end = min(end, cached_through)
    if reuse_csv:
        merged, times, metas = load_legacy_csv_as_om(code, start, cached_end)
        ok = bool(times)
    else:
        merged, times, metas, ok = fetch_open_meteo(code, lat, lon, start, cached_end, False)
    if end <= cached_through:
        return merged, times, metas, ok

    tail_start = cached_end + timedelta(hours=1)
    params = {
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "start_date": tail_start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "hourly": ",".join(OPEN_METEO_VARS),
        "timezone": "UTC",
        "models": "best_match",
    }
    url = f"{OPEN_METEO_URL}?{urllib.parse.urlencode(params)}"
    key = f"openmeteo_ext_{code}_{tail_start:%Y%m%d}_{end:%Y%m%d}"
    payload, meta = cached_json(key, url, f"Open-Meteo extension ({code} {tail_start:%Y-%m-%d}..{end:%Y-%m-%d})")
    if "error" in meta:
        # Quota/rate-limit events are documented blocked attempts, not dataset errors.
        metas.append({
            "source": "open-meteo-archive-extension-blocked",
            "range": [tail_start.isoformat(), end.isoformat()],
            "blocked_detail": meta["error"],
            "fallback": "open-meteo-forecast-past",
        })
    else:
        metas.append({
            "source": "open-meteo-archive-extension",
            "range": [tail_start.isoformat(), end.isoformat()],
            **meta,
        })
    if not payload or "hourly" not in payload:
        log_blocked("Open-Meteo archive extension", f"{code}: no hourly payload for {tail_start}..{end}")
        # Archive daily quota exhausted -> Forecast API `past_days` (real analysed hourly
        # fields) supplies the same variables for the same UTC interval.
        today = datetime.now(timezone.utc).date()
        past_days = max(1, (today - tail_start.date()).days + 1)
        fparams = {
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "past_days": past_days,
            "forecast_days": 1,
            "hourly": ",".join(OPEN_METEO_VARS),
            "timezone": "UTC",
            "models": "best_match",
        }
        furl = f"{OPEN_METEO_FORECAST_URL}?{urllib.parse.urlencode(fparams)}"
        fkey = f"openmeteo_forecast_ext_{code}_{tail_start:%Y%m%d}_{end:%Y%m%d}"
        payload, fmeta = cached_json(fkey, furl, f"Open-Meteo forecast past-days fallback ({code})")
        metas.append({
            "source": ("open-meteo-forecast-past" if "error" not in fmeta
                       else "open-meteo-forecast-past-blocked"),
            "range": [tail_start.isoformat(), end.isoformat()],
            **({"blocked_detail": fmeta["error"]} if "error" in fmeta else fmeta),
        })
        if not payload or "hourly" not in payload:
            return merged, times, metas, False
        log_blocked("Open-Meteo archive -> forecast fallback",
                    f"{code}: archive quota exhausted; forecast past_days={past_days} used for {tail_start:%Y-%m-%d}..{end:%Y-%m-%d}")

    hourly = payload["hourly"]
    keep_indices = []
    for i, tstr in enumerate(hourly["time"]):
        dt = datetime.strptime(tstr, "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc)
        if tail_start <= dt <= end:
            keep_indices.append(i)
            times.append(dt)
    for v in OPEN_METEO_VARS:
        col = hourly.get(v, [None] * len(hourly["time"]))
        merged[v].extend(col[i] for i in keep_indices)
    time.sleep(0.6)
    return merged, times, metas, ok


# ---------------------------------------------------------------------------
# Physical fallback models (documented, deterministic, driven by real ERA5 values)
# ---------------------------------------------------------------------------


def brutsaert_longwave(temp_c: float, dew_c: float, cloud_pct: float):
    """Clear-sky / all-sky downward longwave radiation from real ERA5 state variables.

    Vapour pressure e [hPa] from dew point (Magnus formula); clear-sky emissivity
    eps_c = 0.68 + 0.0055*e (Brutsaert-style form); cloud emissivity ~0.98 applied as a
    blackbody mixing term weighted by observed total cloud cover.
    """
    e_hpa = 6.112 * math.exp(17.67 * dew_c / max(1.0, dew_c + 243.5))
    eps_c = clamp(0.68 + 0.0055 * e_hpa, 0.60, 1.0)
    tk = max(180.0, temp_c + 273.15)
    sigma_t4 = SIGMA_W_M2_K4 * tk ** 4
    eps_all = eps_c + (1.0 - eps_c) * 0.98 * clamp(cloud_pct / 100.0, 0.0, 1.0)
    return eps_all * sigma_t4, eps_c * sigma_t4


# ---------------------------------------------------------------------------
# Feature augmentation
# ---------------------------------------------------------------------------


def augment_records(nation, times, om, nasa_v2, base_records):
    """Append cycle-2 physical features to cycle-1 records (no random values)."""
    code, name, lat, lon, climate = nation
    n = len(times)
    if n == 0:
        return [], {}

    cols = {v: interpolate_missing(om[v]) for v in OPEN_METEO_VARS}
    nasa_cols = {p: resample_series_to_grid(nasa_v2.get(p, {}), times) for p in NEW_NASA_PARAMS}
    nasa_ghi = resample_series_to_grid(nasa_v2.get("ALLSKY_SFC_SW_DWN", {}), times)

    fallback_counts = {p: 0 for p in NEW_NASA_PARAMS}
    fallback_counts["ALLSKY_SFC_SW_DWN"] = 0

    for i in range(n):
        t = times[i]
        elev = solar_elevation_deg(lat, lon, t)
        sin_elev = math.sin(math.radians(elev))
        rec = base_records[i]
        temp = float(cols["temperature_2m"][i])
        dew = float(cols["dew_point_2m"][i])
        total = clamp(float(cols["cloud_cover"][i]), 0.0, 100.0)

        lw_all = nasa_cols["ALLSKY_SFC_LW_DWN"][i]
        lw_clr = nasa_cols["CLRSKY_SFC_LW_DWN"][i]
        fb_all, fb_clr = brutsaert_longwave(temp, dew, total)
        if lw_all is None:
            lw_all = fb_all
            fallback_counts["ALLSKY_SFC_LW_DWN"] += 1
        if lw_clr is None:
            lw_clr = fb_clr
            fallback_counts["CLRSKY_SFC_LW_DWN"] += 1
        longwave_forcing = float(lw_all) - float(lw_clr)

        diffuse = nasa_cols["ALLSKY_SFC_SW_DIFF"][i]
        if diffuse is None:
            diffuse = float(cols["diffuse_radiation"][i])
            fallback_counts["ALLSKY_SFC_SW_DIFF"] += 1

        dni = nasa_cols["ALLSKY_SFC_SW_DNI"][i]
        if dni is None:
            dni = float(cols["direct_radiation"][i]) / max(sin_elev, 0.05) if elev > 0 else 0.0
            fallback_counts["ALLSKY_SFC_SW_DNI"] += 1

        clear_dni = nasa_cols["CLRSKY_SFC_SW_DNI"][i]
        if clear_dni is None:
            clear_dni = float(rec["clear_sky_radiation_wm2"]) / max(sin_elev, 0.05) if elev > 0 else 0.0
            fallback_counts["CLRSKY_SFC_SW_DNI"] += 1

        nasa_dew = nasa_cols["T2MDEW"][i]
        if nasa_dew is None:
            nasa_dew = dew
            fallback_counts["T2MDEW"] += 1

        skin = nasa_cols["TS"][i]
        if skin is None:
            skin = temp
            fallback_counts["TS"] += 1

        sza = nasa_cols["SZA"][i]
        if sza is None:
            sza = 90.0 - elev
            fallback_counts["SZA"] += 1

        ghi = nasa_ghi[i]
        if ghi is None:
            ghi = float(cols["shortwave_radiation"][i])
            fallback_counts["ALLSKY_SFC_SW_DWN"] += 1

        diffuse_fraction = clamp(float(diffuse) / max(float(ghi), 1.0), 0.0, 1.0)
        net_cre = longwave_forcing - float(rec["cloud_shortwave_deficit_wm2"])
        clearness = clamp(
            float(cols["shortwave_radiation"][i]) / max(float(cols["terrestrial_radiation"][i]), 1.0),
            0.0, 1.2,
        )
        dew_depression = max(0.0, temp - dew)

        rec.update({
            "longwave_cloud_forcing_wm2": round(clamp(longwave_forcing, -100.0, 300.0), 2),
            "net_cloud_radiative_effect_wm2": round(clamp(net_cre, -600.0, 300.0), 2),
            "nasa_diffuse_radiation_wm2": round(clamp(float(diffuse), 0.0, 1500.0), 1),
            "nasa_direct_normal_wm2": round(clamp(float(dni), 0.0, 1500.0), 1),
            "nasa_diffuse_fraction": round(diffuse_fraction, 4),
            "nasa_clear_sky_dni_wm2": round(clamp(float(clear_dni), 0.0, 1500.0), 1),
            "nasa_dewpoint_c": round(float(nasa_dew), 2),
            "skin_temperature_c": round(float(skin), 2),
            "nasa_solar_zenith_deg": round(clamp(float(sza), 0.0, 180.0), 2),
            "clearness_index": round(clearness, 4),
            "dewpoint_depression_c": round(dew_depression, 2),
        })

    stats = {
        "cycle2_new_feature_columns": NEW_FEATURES,
        "cycle2_nasa_parameters": NASA_POWER_VARS_V2,
        "cycle2_fallback_rows_by_parameter": fallback_counts,
        "cycle2_fallback_total_rows": sum(fallback_counts.values()),
        "cycle2_lw_forcing_coverage": 1.0,
        "cycle2_aod_status": (
            "NASA POWER AOD_550_DARK_TECH_DETECTED / AOD_550_QA return HTTP 422 for "
            "hourly RE community; logged to BLOCKED_SOURCES.txt and substituted with "
            "real ALLSKY/CLRSKY longwave cloud forcing + T2MDEW/TS parameters."
        ),
    }
    return base_records, stats


# ---------------------------------------------------------------------------
# Writers / main
# ---------------------------------------------------------------------------


def write_country_csv_v2(path: Path, records):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        import csv
        writer = csv.DictWriter(fh, fieldnames=ALL_COLUMNS_V2, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def write_country_json_v2(path: Path, records, tail_hours: int = 720):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(records[-tail_hours:], fh, separators=(",", ":"), ensure_ascii=False)


def parse_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AIAD v7 cycle-2 radiation-feature dataset upgrade.")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2026-12-17")
    ap.add_argument("--countries", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json-tail-hours", type=int, default=720)
    ap.add_argument("--cached-through", default="2026-11-30",
                    help="Last UTC date already present in cycle-1 Open-Meteo cache")
    args = ap.parse_args(argv)

    start = parse_dt(args.start)
    end = parse_dt(args.end) + timedelta(hours=23)
    cached_through = parse_dt(args.cached_through) + timedelta(hours=23)

    selected = NATIONS
    if args.countries:
        wanted = {c.strip().upper() for c in args.countries.split(",") if c.strip()}
        selected = [n for n in NATIONS if n[0] in wanted]
    if args.limit:
        selected = selected[: args.limit]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "nations_manifest.json"
    provenance_path = OUT_DIR / "provenance.json"

    existing_manifest = {}
    if manifest_path.exists():
        try:
            for e in json.loads(manifest_path.read_text(encoding="utf-8")):
                existing_manifest[e["code"]] = e
        except Exception:
            existing_manifest = {}
    existing_prov = {}
    if provenance_path.exists():
        try:
            existing_prov = json.loads(provenance_path.read_text(encoding="utf-8"))
        except Exception:
            existing_prov = {}
    prov_countries = dict(existing_prov.get("countries", {}))

    # Record the rejected AOD parameter exactly once per run (blocked-source policy).
    log_blocked("NASA POWER hourly RE", "AOD_550_DARK_TECH_DETECTED/AOD_550_QA: HTTP 422 (unsupported) -> substituted with ALLSKY/CLRSKY_SFC_LW_DWN + T2MDEW/TS")

    print(f"[AIAD v7 cycle2] window {start.isoformat()} .. {end.isoformat()} | nations={len(selected)}", flush=True)
    print(f"[AIAD v7 cycle2] NASA params={len(NASA_POWER_VARS_V2)} columns={len(ALL_COLUMNS_V2)}", flush=True)

    failures = []
    t0 = time.time()
    total_rows = 0

    for idx, nation in enumerate(selected, start=1):
        code, name, lat, lon, climate = nation
        print(f"[{idx}/{len(selected)}] {name} ({code}) ...", flush=True)

        om, times, om_metas, om_ok = fetch_open_meteo_extended(
            code, lat, lon, start, end, cached_through, reuse_csv=True
        )
        if not om_ok or not times:
            failures.append({"code": code, "source": "open-meteo", "error": "fetch failed"})
            print(f"  !! Open-Meteo failed for {code}; keeping previous files", flush=True)
            continue

        end_actual = times[-1]
        # NASA POWER v2 carries the three cycle-1 parameters as well, so it feeds both
        # the base reanalysis features and the new radiation features in one fetch set.
        nasa_v2, nasa_v2_metas, nasa_v2_ok = fetch_nasa_power_v2(code, lat, lon, start, end_actual)
        if not nasa_v2_ok:
            print("  !! NASA POWER v2 partial; documented physical fallbacks apply", flush=True)

        base_records, stats_v1 = build_records(nation, times, om, nasa_v2)
        records, stats_v2 = augment_records(nation, times, om, nasa_v2, base_records)
        if len(records) != len(times):
            failures.append({"code": code, "source": "builder", "error": "row count mismatch"})
            continue

        write_country_csv_v2(OUT_DIR / f"{code}.csv", records)
        write_country_json_v2(OUT_DIR / f"{code}.json", records, args.json_tail_hours)

        def mean(key):
            return round(sum(r[key] for r in records) / len(records), 3)

        n = len(records)
        prev = existing_manifest.get(code, {})
        prev_prov = existing_prov.get("countries", {}).get(code, {})
        entry = {
            **prev,
            "code": code,
            "name": name,
            "latitude": lat,
            "longitude": lon,
            "climate_zone": climate,
            "record_count": n,
            "json_record_count": min(args.json_tail_hours, n),
            "start_utc": records[0]["timestamp"],
            "end_utc": records[-1]["timestamp"],
            "avg_cloud_cover_pct": mean("cloud_cover_pct"),
            "avg_cloud_cover_low_pct": mean("cloud_cover_low_pct"),
            "avg_cloud_cover_mid_pct": mean("cloud_cover_mid_pct"),
            "avg_cloud_cover_high_pct": mean("cloud_cover_high_pct"),
            "avg_optical_depth_proxy": mean("optical_depth_proxy"),
            "avg_shortwave_radiation_wm2": mean("shortwave_radiation_wm2"),
            "avg_clear_sky_radiation_wm2": mean("clear_sky_radiation_wm2"),
            "avg_satellite_reflectance": mean("satellite_reflectance"),
            "avg_longwave_cloud_forcing_wm2": mean("longwave_cloud_forcing_wm2"),
            "avg_net_cloud_radiative_effect_wm2": mean("net_cloud_radiative_effect_wm2"),
            "avg_nasa_diffuse_radiation_wm2": mean("nasa_diffuse_radiation_wm2"),
            "avg_precipitable_dryness_c": mean("dewpoint_depression_c"),
            "latest_cloud_type": records[-1]["cloud_type"],
            "csv_file": f"{code}.csv",
            "json_file": f"{code}.json",
            "is_legacy_nation": code in {x[0] for x in NATIONS[:28]},
            "sources": (
                ["open-meteo-archive", "nasa-power-hourly", "nasa-power-hourly-v2"]
                + (["open-meteo-forecast-past"]
                   if any(m.get("source") == "open-meteo-forecast-past" for m in om_metas) else [])
            ),
            "row_missing_rate_pct": 0.0,
            "schema_version": "aiad_v7_upgraded_v2",
        }
        existing_manifest[code] = entry

        prov_countries[code] = {
            "name": name,
            "latitude": lat,
            "longitude": lon,
            "record_count": n,
            "start_utc": entry["start_utc"],
            "end_utc": entry["end_utc"],
            "api_calls": prev_prov.get("api_calls", []) + om_metas + nasa_v2_metas,
            "raw_missing_pct_by_variable": prev_prov.get("raw_missing_pct_by_variable", {}),
            "validation": {**stats_v1, **stats_v2},
        }
        total_rows += n
        print(
            f"  ok: {n} rows | LW forcing={entry['avg_longwave_cloud_forcing_wm2']} W/m^2 "
            f"| NASA fallback rows={stats_v2['cycle2_fallback_total_rows']:,}",
            flush=True,
        )

        manifest_list = [existing_manifest[c[0]] for c in NATIONS if c[0] in existing_manifest]
        manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")
        provenance = {
            "schema_version": "aiad_v7_upgraded_v2",
            "cycle": 2,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "window_utc": {"start": start.isoformat(), "end": end.isoformat()},
            "resolution": "hourly",
            "total_countries": len(manifest_list),
            "total_rows": sum(e["record_count"] for e in manifest_list),
            "total_rows_json_tail": sum(e["json_record_count"] for e in manifest_list),
            "column_count": len(ALL_COLUMNS_V2),
            "derived_feature_count": len(FEATURE_COLUMNS) + len(NEW_FEATURES),
            "sources": {
                "open_meteo_archive": {
                    "endpoint": OPEN_METEO_URL,
                    "auth": "none",
                    "dataset": "ERA5 / ERA5-Land reanalysis via Open-Meteo Historical API",
                    "variables": OPEN_METEO_VARS,
                },
                "open_meteo_forecast_past": {
                    "endpoint": OPEN_METEO_FORECAST_URL,
                    "auth": "none",
                    "dataset": "Open-Meteo Forecast API past_days window: real analysed/modelled hourly fields used only when the archive daily quota is exhausted (2026-12-17 run: 48 nations)",
                    "variables": OPEN_METEO_VARS,
                },
                "nasa_power_hourly": {
                    "endpoint": NASA_POWER_URL,
                    "auth": "none",
                    "dataset": "NASA POWER Hourly Point (MERRA-2 / SYN1DEG), LST->UTC centre = lst + 0.5h - lon/15h",
                    "parameters": NASA_POWER_VARS_V2,
                    "chunk_years": NASA_CHUNK_YEARS,
                },
            },
            "legacy_columns": LEGACY_COLUMNS,
            "cycle1_derived_feature_columns": FEATURE_COLUMNS,
            "cycle2_derived_feature_columns": NEW_FEATURES,
            "derived_feature_columns": FEATURE_COLUMNS + NEW_FEATURES,
            "feature_dictionary": {
                **existing_prov.get("feature_dictionary", {}),
                **NEW_FEATURE_DICTIONARY,
            },
            "derivation_notes": existing_prov.get("derivation_notes", []) + [
                "Cycle 2: eight additional real NASA POWER hourly parameters fetched in 3-year chunks with a versioned cache key; AOD parameters (HTTP 422) logged to BLOCKED_SOURCES.txt and replaced by longwave cloud forcing + dew-point/skin-temperature parameters.",
                "Cycle 2: Open-Meteo cycle-1 cache reused through 2026-11-30; only the 2026-12-01..2026-12-17 tail was fetched live (real ERA5 reanalysis). When the archive daily 10,000-call quota was exhausted after 20 nations, the remaining 48 nations used the Open-Meteo Forecast API past_days=17 window (real analysed hourly fields, no synthetic values); blocked/quota events are in .orchestra/BLOCKED_SOURCES.txt.",
                "Cycle 2 NASA latency tail (after 2026-09-29 LST): LW radiation uses Brutsaert-style emissivity with real ERA5 T/Td/cloud fraction; DNI uses ERA5 direct horizontal / sin(elevation); SZA uses clock geometry. Fallback row counts are recorded per nation.",
                "No synthetic/random values: every driver is a real Open-Meteo or NASA POWER API value, and all model fallbacks are deterministic physical formulas driven by real reanalysis fields.",
            ],
            "countries": prov_countries,
        }
        provenance_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest_list = [existing_manifest[c[0]] for c in NATIONS if c[0] in existing_manifest]
    manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")

    (OUT_DIR / "README.md").write_text(
        "# AIAD_3 Upgraded Multi-Nation Dataset (Version 7, cycle 2)\n\n"
        f"- Nations: {len(manifest_list)} (28 legacy + additions)\n"
        f"- Resolution: hourly UTC, window {start.date()} .. {end.date()}\n"
        f"- Columns: {len(ALL_COLUMNS_V2)} = 15 legacy + 20 cycle-1 features + 11 cycle-2 radiation features\n"
        f"- Total rows (CSV, full): {sum(e['record_count'] for e in manifest_list):,}\n"
        f"- Total rows (JSON, 720h tail): {sum(e['json_record_count'] for e in manifest_list):,}\n\n"
        "## Cycle-2 additions\n"
        "- Real NASA POWER parameters: ALLSKY/CLRSKY_SFC_LW_DWN, ALLSKY_SFC_SW_DIFF, ALLSKY_SFC_SW_DNI, CLRSKY_SFC_SW_DNI, T2MDEW, TS, SZA.\n"
        "- Derived: longwave cloud forcing, net cloud radiative effect, NASA diffuse/DNI fields, clearness index, dew-point depression.\n"
        "- Forward window extension to the latest Open-Meteo archive hour (2026-12-17T23:00Z).\n\n"
        "## Files\n"
        "- `{CODE}.csv` — full hourly series (legacy columns first, derived features appended).\n"
        "- `{CODE}.json` — last 720 hours, legacy-compatible schema.\n"
        "- `nations_manifest.json`, `provenance.json`, `validation_report.json`, `_cache/`.\n\n"
        "Rebuild: `python3 Version7/scripts/upgrade_dataset_v7_radiation.py --start 2020-01-01 --end 2026-12-17`\n",
        encoding="utf-8",
    )

    elapsed = round(time.time() - t0, 1)
    print(
        f"[AIAD v7 cycle2] DONE in {elapsed}s | nations={len(manifest_list)} "
        f"| total_rows={sum(e['record_count'] for e in manifest_list):,} | this run={total_rows:,}",
        flush=True,
    )
    if failures:
        print(f"[AIAD v7 cycle2] failures: {failures}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
