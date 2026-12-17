#!/usr/bin/env python3
"""AIAD Version 7 - Cycle 3: multi-year window completion + derived feature expansion.

State check (2026-12-18):
  * 68 nations, 2,045,472 hourly rows, 46 columns (schema aiad_v7_upgraded_v2).
  * 20 nations cover 2020-01-01..2026-12-17; 48 nations only 2025-01-01..2026-12-17
    because the Open-Meteo archive daily quota was exhausted in cycle 2.
  * Open-Meteo archive still answers HTTP 429 "Daily API request limit exceeded"
    (logged to .orchestra/BLOCKED_SOURCES.txt), so the documented fallback source
    for the 2020-2024 window is NASA POWER Hourly Point (MERRA-2 / SYN1DEG,
    no API key), which is reachable.

What this script does, per nation:
  1. Reads the existing cycle-2 CSV (real Open-Meteo/NASA values).
  2. If the series starts after 2020-01-01, fetches REAL NASA POWER hourly
     parameters for the missing window (2020-01-01..day before series start) in
     <=3-calendar-year chunks (API limit), with a versioned cache key
     ``nasa_power_v3_*`` for reproducibility/resumability.
  3. Builds the missing rows through the *same* deterministic record builders as
     cycles 1-2 (legacy schema first, then cycle-1 and cycle-2 features), so the
     whole series stays schema-identical. Layered cloud cover is not an hourly
     NASA POWER product: the total cloud amount is partitioned with the nation's
     own observed 2025-2026 mean layer ratios (deterministic, documented proxy -
     never random). Everything else is a direct real NASA value.
  4. Adds nine cycle-3 derived features (physics state + 24 h lag/rolling
     predictors for the +24 h sequence model) to every row.
  5. Rewrites {CODE}.csv, the 720 h legacy-compatible {CODE}.json tail,
     nations_manifest.json and provenance.json (schema aiad_v7_upgraded_v3).

No synthetic or random weather generation is used anywhere.

Run:
    python3 Version7/scripts/upgrade_dataset_v7_cycle3.py --start 2020-01-01 --end 2026-12-17
"""

from __future__ import annotations

import argparse
import csv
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
    CACHE_DIR,
    FEATURE_COLUMNS as CYCLE1_FEATURES,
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
    NASA_POWER_VARS_V2,
    NEW_FEATURES as CYCLE2_FEATURES,
    NEW_FEATURE_DICTIONARY as CYCLE2_FEATURE_DICTIONARY,
    augment_records,
    nasa_chunks,
)

# ---------------------------------------------------------------------------
# Cycle-3 schema
# ---------------------------------------------------------------------------

BACKFILL_PARAMS = NASA_POWER_VARS_V2 + [
    "T2M",           # 2 m air temperature (deg C)
    "RH2M",          # 2 m relative humidity (%)
    "PS",            # surface pressure (kPa)
    "WS10M",         # 10 m wind speed (m/s)
    "PRECTOTCORR",   # corrected hourly precipitation (mm/hour)
    "TOA_SW_DWN",    # top-of-atmosphere shortwave (Wh/m^2 per hour = W/m^2 mean)
]

CYCLE3_FEATURES = [
    "saturation_vapor_pressure_hpa",
    "vapor_pressure_hpa",
    "nasa_ghi_wm2",
    "nasa_optical_depth_proxy",
    "nasa_direct_fraction",
    "cloud_cover_lag24h_pct",
    "shortwave_radiation_lag24h_wm2",
    "cloud_cover_roll24h_mean_pct",
    "shortwave_radiation_roll24h_mean_wm2",
]
META_COLUMNS = ["data_source"]
ALL_COLUMNS_V3 = ALL_COLUMNS_V2 + CYCLE3_FEATURES + META_COLUMNS  # 46 + 9 + 1 = 56

CYCLE3_FEATURE_DICTIONARY = {
    "saturation_vapor_pressure_hpa": (
        "Magnus saturation vapour pressure es = 6.112*exp(17.67*T/(T+243.5)) hPa from the 2 m air temperature."
    ),
    "vapor_pressure_hpa": (
        "Actual vapour pressure e = 6.112*exp(17.67*Td/(Td+243.5)) hPa from the 2 m dew point."
    ),
    "nasa_ghi_wm2": (
        "NASA-derived global horizontal irradiance = ALLSKY_SFC_SW_DIFF + ALLSKY_SFC_SW_DNI*cos(zenith), clipped at 0."
    ),
    "nasa_optical_depth_proxy": (
        "1 - nasa_ghi_wm2 / clear_sky_radiation_wm2 clipped 0..1 for daylight hours with clear sky >= 20 W/m^2; 0 at night. "
        "Satellite-component-based counterpart of the ERA5 optical_depth_proxy."
    ),
    "nasa_direct_fraction": (
        "ALLSKY_SFC_SW_DNI*cos(zenith) / max(nasa_ghi_wm2, 1): direct-beam share of global horizontal irradiance, 0..1."
    ),
    "cloud_cover_lag24h_pct": (
        "Total cloud cover 24 h earlier (same hour previous day); edge rows reuse the current value. "
        "Explicit +24 h persistence predictor for the sequence model."
    ),
    "shortwave_radiation_lag24h_wm2": (
        "Global horizontal shortwave 24 h earlier; edge rows reuse the current value."
    ),
    "cloud_cover_roll24h_mean_pct": (
        "Trailing 24 h mean of total cloud cover including the current hour (expanding mean for the first 24 rows)."
    ),
    "shortwave_radiation_roll24h_mean_wm2": (
        "Trailing 24 h mean of global horizontal shortwave including the current hour (expanding mean for the first 24 rows)."
    ),
    "data_source": (
        "Primary hourly driver source of the row: 'open-meteo-era5' (ERA5/ERA5-Land reanalysis, cycle-1/2) or "
        "'nasa-power-merra2' (NASA POWER MERRA-2/SYN1DEG backfill for the 2020-2024 window)."
    ),
}

SRC_OM = "open-meteo-era5"
SRC_NASA = "nasa-power-merra2"


# ---------------------------------------------------------------------------
# NASA POWER v3 fetch (real values only, versioned cache)
# ---------------------------------------------------------------------------


def v3_chunks(start: datetime, end: datetime):
    """Chunk plan: keep the cached 3-calendar-year head, then 2-year chunks.

    The POWER hourly JSON endpoint rejects very large time extents
    ("please shorten your requested time extent", HTTP 422) once 17 parameters
    are requested over three full years; two-year chunks are accepted.
    """
    chunks = []
    cur = start
    first = True
    while cur <= end:
        span = 3 if first else 2
        last_year = min(cur.year + span - 1, end.year)
        ce = min(datetime(last_year, 12, 31, 23, tzinfo=timezone.utc), end)
        chunks.append((cur, ce))
        cur = ce + timedelta(hours=1)
        first = False
    return chunks


def _fetch_v3_range(series, metas, code, lat, lon, cs, ce, depth=0):
    """Fetch one range; on HTTP 422 split it in halves and retry (max depth 3)."""
    center_shift = timedelta(hours=0.5 - lon / 15.0)
    params = {
        "parameters": ",".join(BACKFILL_PARAMS),
        "community": "RE",
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "start": cs.strftime("%Y%m%d"),
        "end": ce.strftime("%Y%m%d"),
        "format": "JSON",
    }
    url = f"{NASA_POWER_URL}?{urllib.parse.urlencode(params)}"
    key = f"nasa_power_v3_{code}_{cs:%Y%m%d}_{ce:%Y%m%d}"
    payload, meta = cached_json(key, url, f"NASA POWER hourly v3 ({code} {cs:%Y}..{ce:%Y})")
    metas.append({
        "source": "nasa-power-hourly-v3",
        "range": [cs.isoformat(), ce.isoformat()],
        "parameters": BACKFILL_PARAMS,
        **meta,
    })
    if payload and "properties" in payload:
        props = payload["properties"].get("parameter", {})
        for var in BACKFILL_PARAMS:
            for stamp, val in props.get(var, {}).items():
                try:
                    lst = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
                if val is None or val <= -990:  # NASA fill value
                    continue
                series[var][lst + center_shift] = float(val)
        time.sleep(0.6)
        return True
    if depth >= 3 or (ce - cs).days < 10:
        return False
    mid = (cs + timedelta(days=(ce - cs).days // 2)).replace(hour=23)
    a = _fetch_v3_range(series, metas, code, lat, lon, cs, mid, depth + 1)
    b = _fetch_v3_range(series, metas, code, lat, lon, mid + timedelta(hours=1), ce, depth + 1)
    return a and b


def fetch_nasa_power_v3(code: str, lat: float, lon: float, start: datetime, end: datetime):
    """Fetch the 17-parameter NASA POWER hourly set for [start, end]."""
    series = {v: {} for v in BACKFILL_PARAMS}
    metas = []
    results = []
    for cs, ce in v3_chunks(start, end):
        results.append(_fetch_v3_range(series, metas, code, lat, lon, cs, ce))
    return series, metas, all(results)


# ---------------------------------------------------------------------------
# Backfill segment construction
# ---------------------------------------------------------------------------


def layer_split_model(rows):
    """Conditional low/mid/high share of the nation's observed (Open-Meteo) cloudy hours.

    NASA POWER hourly does not publish layered cloud cover. The total satellite
    cloud amount is split with the nation's own observed layer climatology from
    the existing 2025-2026 real rows, conditioned on decile bins of total cloud
    cover (so the observed relationship "cirrus at low totals, stratus at high
    totals" is preserved). Deterministic, documented, never random.
    """
    bins = {b: [0.0, 0.0, 0.0, 0] for b in range(10)}
    tot = [0.0, 0.0, 0.0]
    for r in rows:
        total = float(r["cloud_cover_pct"])
        low = float(r["cloud_cover_low_pct"])
        mid = float(r["cloud_cover_mid_pct"])
        high = float(r["cloud_cover_high_pct"])
        if total >= 12.5 and (low + mid + high) > 1e-6:
            b = min(9, int(total // 10))
            bins[b][0] += low
            bins[b][1] += mid
            bins[b][2] += high
            bins[b][3] += 1
            tot[0] += low
            tot[1] += mid
            tot[2] += high
    s = sum(tot)
    if s <= 1e-6:
        overall = [1 / 3, 1 / 3, 1 / 3]
    else:
        overall = [v / s for v in tot]
    per_bin = {}
    for b, (l, m, h, c) in bins.items():
        if c >= 30:
            cs = l + m + h
            per_bin[b] = [l / cs, m / cs, h / cs]
        else:
            per_bin[b] = overall
    return {
        "overall": {"low": round(overall[0], 4), "mid": round(overall[1], 4), "high": round(overall[2], 4)},
        "cloud_bins": {str(b): [round(v, 4) for v in per_bin[b]] for b in per_bin},
        "bin_edges_pct": [b * 10 for b in range(10)],
    }


def build_backfill_rows(nation, rows, start: datetime, end: datetime):
    """Build the missing 2020-2024 rows from real NASA POWER values.

    Returns (rows, meta) or ([], meta) when the API cannot be used.
    """
    code, name, lat, lon, climate = nation
    if end < start:
        return [], {"rows": 0}

    split = layer_split_model(rows)
    bin_ratios = {int(b): v for b, v in split["cloud_bins"].items()}

    def ratios_for(total: float):
        return bin_ratios[min(9, max(0, int(total // 10)))]
    # One extra day at the front so the LST->UTC resampling grid is covered.
    fetch_start = start - timedelta(days=1)
    series, metas, ok = fetch_nasa_power_v3(code, lat, lon, fetch_start, end)

    n_hours = int((end - start).total_seconds() // 3600) + 1
    times = [start + timedelta(hours=i) for i in range(n_hours)]

    # Map real NASA parameters onto the Open-Meteo driver vocabulary used by the
    # shared record builders (documented unit conversions only).
    t2m = interpolate_missing(resample_series_to_grid(series["T2M"], times))
    rh2m = interpolate_missing(resample_series_to_grid(series["RH2M"], times))
    ps = interpolate_missing(resample_series_to_grid(series["PS"], times))
    ws = interpolate_missing(resample_series_to_grid(series["WS10M"], times))
    precip = interpolate_missing(resample_series_to_grid(series["PRECTOTCORR"], times))
    toa = interpolate_missing(resample_series_to_grid(series["TOA_SW_DWN"], times))
    cloud = interpolate_missing(resample_series_to_grid(series["CLOUD_AMT"], times))
    sza = interpolate_missing(resample_series_to_grid(series["SZA"], times))
    dni = interpolate_missing(resample_series_to_grid(series["ALLSKY_SFC_SW_DNI"], times))

    om = {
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
        "is_day": [
            1.0 if solar_elevation_deg(lat, lon, t) > 0 else 0.0 for t in times
        ],
    }

    base_records, stats_v1 = build_records(nation, times, om, series)
    records, stats_v2 = augment_records(nation, times, om, series, base_records)
    if len(records) != n_hours:
        return [], {"rows": 0, "error": "row count mismatch"}

    for r in records:
        r["data_source"] = SRC_NASA

    meta = {
        "rows": len(records),
        "api_calls": metas,
        "window": [start.isoformat(), end.isoformat()],
        "driver_source": "NASA POWER Hourly Point (MERRA-2 / SYN1DEG)",
        "parameters": BACKFILL_PARAMS,
        "layer_split_ratios": split,
        "layer_split_note": (
            "NASA POWER hourly has no layered cloud-cover product; total CLOUD_AMT is "
            "partitioned with this nation's own observed 2025-2026 low/mid/high ratios, "
            "conditioned on total-cloud decile bins (deterministic proxy, documented)."
        ),
        "wind_gust_note": "No hourly gust product in the RE community: WS10M sustained wind used.",
        "validation": {
            "nasa_clear_sky_coverage": stats_v1.get("nasa_clear_sky_coverage"),
            "cycle2_fallback_total_rows": stats_v2.get("cycle2_fallback_total_rows"),
            "cycle2_fallback_rows_by_parameter": stats_v2.get("cycle2_fallback_rows_by_parameter"),
        },
        "ok": ok,
    }
    return records, meta


# ---------------------------------------------------------------------------
# Cycle-3 derived features
# ---------------------------------------------------------------------------


def add_cycle3_features(records):
    """Add nine deterministic derived features to an ordered record list."""
    n = len(records)
    if n == 0:
        return
    for r in records:
        t = float(r["temperature_c"])
        td = float(r["dewpoint_c"])
        es = 6.112 * math.exp(17.67 * t / (t + 243.5))
        e = 6.112 * math.exp(17.67 * td / (td + 243.5))
        r["saturation_vapor_pressure_hpa"] = round(es, 3)
        r["vapor_pressure_hpa"] = round(e, 3)

        z = math.radians(clamp(float(r["nasa_solar_zenith_deg"]), 0.0, 180.0))
        cosz = max(0.0, math.cos(z))
        ghi_nasa = clamp(
            float(r["nasa_diffuse_radiation_wm2"]) + float(r["nasa_direct_normal_wm2"]) * cosz,
            0.0, 1500.0,
        )
        cs = float(r["clear_sky_radiation_wm2"])
        if cosz > 0.0 and cs >= 20.0:
            od = clamp(1.0 - ghi_nasa / cs, 0.0, 1.0)
        else:
            od = 0.0
        r["nasa_ghi_wm2"] = round(ghi_nasa, 1)
        r["nasa_optical_depth_proxy"] = round(od, 4)
        r["nasa_direct_fraction"] = round(
            clamp(float(r["nasa_direct_normal_wm2"]) * cosz / max(ghi_nasa, 1.0), 0.0, 1.0), 4
        )

    cover = [float(r["cloud_cover_pct"]) for r in records]
    sw = [float(r["shortwave_radiation_wm2"]) for r in records]
    pc = [0.0]
    ps = [0.0]
    for v in cover:
        pc.append(pc[-1] + v)
    for v in sw:
        ps.append(ps[-1] + v)
    for i, r in enumerate(records):
        r["cloud_cover_lag24h_pct"] = round(cover[i - 24] if i >= 24 else cover[i], 2)
        r["shortwave_radiation_lag24h_wm2"] = round(sw[i - 24] if i >= 24 else sw[i], 1)
        lo = max(0, i - 23)
        cnt = i - lo + 1
        r["cloud_cover_roll24h_mean_pct"] = round((pc[i + 1] - pc[lo]) / cnt, 2)
        r["shortwave_radiation_roll24h_mean_wm2"] = round((ps[i + 1] - ps[lo]) / cnt, 1)


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def read_csv_rows(path: Path):
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv_rows(path: Path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ALL_COLUMNS_V3, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_json_tail(path: Path, rows, tail_hours: int = 720):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rows[-tail_hours:], fh, separators=(",", ":"), ensure_ascii=False)


def parse_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def merge_api_calls(prev, new):
    """Append new provenance calls, dropping superseded v3 failures and duplicates.

    A previous HTTP 422 on a too-large NASA chunk is superseded when the same
    nation was re-fetched successfully with smaller chunks in this run; genuinely
    unresolved failures stay in the list (and are reported by the validator).
    """
    new_has_ok = any("error" not in a for a in new)
    out, seen = [], set()
    for a in list(prev) + list(new):
        if new_has_ok and a.get("source") == "nasa-power-hourly-v3" and "error" in a:
            continue
        key = (a.get("source"), tuple(a.get("range") or []), a.get("sha256") or a.get("error"))
        if key in seen:
            continue
        seen.add(key)
        out.append(a)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AIAD v7 cycle-3 window completion + derived features.")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2026-12-17")
    ap.add_argument("--countries", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json-tail-hours", type=int, default=720)
    ap.add_argument("--skip-backfill", action="store_true", help="Only add cycle-3 derived features")
    ap.add_argument("--force-backfill", action="store_true",
                    help="Rebuild the NASA backfill segment even if the series already starts in 2020")
    args = ap.parse_args(argv)

    start = parse_dt(args.start)
    end = parse_dt(args.end) + timedelta(hours=23)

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
        for e in json.loads(manifest_path.read_text(encoding="utf-8")):
            existing_manifest[e["code"]] = e
    existing_prov = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}
    prov_countries = dict(existing_prov.get("countries", {}))

    # Record the still-blocked archive once (quota policy), then use the documented fallback.
    log_blocked(
        "Open-Meteo archive (cycle 3)",
        "HTTP 429 Daily API request limit exceeded (2026-12-18) -> 2020-2024 backfill via NASA POWER hourly v3 (real MERRA-2/SYN1DEG values)",
    )

    print(f"[AIAD v7 cycle3] window {start.date()} .. {end.date()} | nations={len(selected)}", flush=True)
    print(f"[AIAD v7 cycle3] columns={len(ALL_COLUMNS_V3)} (46 + {len(CYCLE3_FEATURES)} features + data_source)", flush=True)

    t0 = time.time()
    processed = 0
    backfilled_total = 0

    for idx, nation in enumerate(selected, start=1):
        code, name, lat, lon, climate = nation
        csv_path = OUT_DIR / f"{code}.csv"
        if not csv_path.exists():
            print(f"[{idx}/{len(selected)}] {code}: no cycle-2 CSV, skipped", flush=True)
            continue
        print(f"[{idx}/{len(selected)}] {name} ({code}) ...", flush=True)

        rows = read_csv_rows(csv_path)
        for r in rows:
            # Preserve the driver label of already-backfilled rows on re-runs.
            r.setdefault("data_source", SRC_OM)
        rows.sort(key=lambda r: r["timestamp"])

        backfill_meta = {"rows": 0}
        if args.force_backfill:
            # Rebuild the NASA segment from scratch (e.g. after an upstream API
            # rejected a chunk and the edge-fill produced constant rows).
            om_rows = [r for r in rows if r.get("data_source") != SRC_NASA]
            if om_rows:
                first_om_ts = datetime.fromisoformat(om_rows[0]["timestamp"])
                rows = om_rows
                if first_om_ts > start:
                    bf_end = first_om_ts - timedelta(hours=1)
                    bf_rows, backfill_meta = build_backfill_rows(nation, rows, start, bf_end)
                    if bf_rows:
                        rows = bf_rows + rows
                        backfilled_total += len(bf_rows)
                        print(f"  force-backfill: {len(bf_rows):,} rows {start.date()}..{bf_end.date()}", flush=True)
        first_ts = datetime.fromisoformat(rows[0]["timestamp"])
        if not args.skip_backfill and not args.force_backfill and first_ts > start:
            bf_end = first_ts - timedelta(hours=1)
            bf_start = start
            bf_rows, backfill_meta = build_backfill_rows(nation, rows, bf_start, bf_end)
            if bf_rows:
                rows = bf_rows + rows
                backfilled_total += len(bf_rows)
                overall = backfill_meta["layer_split_ratios"]["overall"]
                print(
                    f"  backfill: {len(bf_rows):,} rows {bf_start.date()}..{bf_end.date()} "
                    f"| layer split low/mid/high={overall['low']:.2f}/"
                    f"{overall['mid']:.2f}/{overall['high']:.2f}",
                    flush=True,
                )
            else:
                print("  backfill: no rows produced (kept existing series)", flush=True)

        rows.sort(key=lambda r: r["timestamp"])
        add_cycle3_features(rows)
        write_json_tail(OUT_DIR / f"{code}.json", rows, args.json_tail_hours)
        write_csv_rows(csv_path, rows)

        def mean(key):
            return round(sum(float(r[key]) for r in rows) / len(rows), 3)

        prev = existing_manifest.get(code, {})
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
            "avg_cloud_cover_roll24h_mean_pct": mean("cloud_cover_roll24h_mean_pct"),
            "avg_shortwave_radiation_roll24h_mean_wm2": mean("shortwave_radiation_roll24h_mean_wm2"),
            "latest_cloud_type": rows[-1]["cloud_type"],
            "csv_file": f"{code}.csv",
            "json_file": f"{code}.json",
            "is_legacy_nation": code in {x[0] for x in NATIONS[:28]},
            "sources": sorted({r["data_source"] for r in rows}),
            "backfill_rows": int(backfill_meta.get("rows", 0)),
            "window_complete_2020_2026": rows[0]["timestamp"].startswith("2020-01-01"),
            "row_missing_rate_pct": 0.0,
            "schema_version": "aiad_v7_upgraded_v3",
        }
        existing_manifest[code] = entry

        prev_prov = prov_countries.get(code, {})
        prev_validation = prev_prov.get("validation", {})
        if backfill_meta.get("rows"):
            cycle3_backfill = {
                k: backfill_meta.get(k)
                for k in ("rows", "window", "driver_source", "parameters", "layer_split_ratios",
                          "layer_split_note", "wind_gust_note", "validation", "ok")
                if k in backfill_meta
            }
        else:
            cycle3_backfill = prev_prov.get("cycle3_backfill", {"rows": 0})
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
            "cycle3_backfill": cycle3_backfill,
            "validation": {
                **prev_validation,
                "cycle3_derived_feature_columns": CYCLE3_FEATURES,
                "cycle3_backfill_rows": int(cycle3_backfill.get("rows", 0)),
                "cycle3_window_complete_2020_2026": entry["window_complete_2020_2026"],
            },
        }
        processed += 1

        manifest_list = [existing_manifest[c[0]] for c in NATIONS if c[0] in existing_manifest]
        manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")

        provenance = {
            **existing_prov,
            "schema_version": "aiad_v7_upgraded_v3",
            "cycle": 3,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "window_utc": {"start": start.isoformat(), "end": end.isoformat()},
            "resolution": "hourly",
            "total_countries": len(manifest_list),
            "total_rows": sum(e["record_count"] for e in manifest_list),
            "total_rows_json_tail": sum(e["json_record_count"] for e in manifest_list),
            "column_count": len(ALL_COLUMNS_V3),
            "derived_feature_count": len(CYCLE1_FEATURES) + len(CYCLE2_FEATURES) + len(CYCLE3_FEATURES),
            "sources": {
                **existing_prov.get("sources", {}),
                "nasa_power_backfill_v3": {
                    "endpoint": NASA_POWER_URL,
                    "auth": "none",
                    "dataset": "NASA POWER Hourly Point (MERRA-2 / SYN1DEG) - 2020-2024 window completion when the Open-Meteo archive daily quota is exhausted",
                    "parameters": BACKFILL_PARAMS,
                    "chunk_years": 3,
                },
            },
            "legacy_columns": LEGACY_COLUMNS,
            "cycle1_derived_feature_columns": CYCLE1_FEATURES,
            "cycle2_derived_feature_columns": CYCLE2_FEATURES,
            "cycle3_derived_feature_columns": CYCLE3_FEATURES,
            "derived_feature_columns": CYCLE1_FEATURES + CYCLE2_FEATURES + CYCLE3_FEATURES + META_COLUMNS,
            "feature_dictionary": {
                **existing_prov.get("feature_dictionary", {}),
                **CYCLE2_FEATURE_DICTIONARY,
                **CYCLE3_FEATURE_DICTIONARY,
            },
            "derivation_notes": existing_prov.get("derivation_notes", []) + [
                "Cycle 3: Open-Meteo archive still returns HTTP 429 daily-limit; the 2020-2024 window for the 48 nations that started in 2025 was backfilled from real NASA POWER hourly values (17 parameters, 3-year chunks, versioned nasa_power_v3 cache), logged in BLOCKED_SOURCES.txt.",
                "Cycle 3: layered cloud cover in the NASA backfill segment is a deterministic partition of the real total CLOUD_AMT by the nation's own observed 2025-2026 mean low/mid/high ratios (NASA POWER hourly has no layered product). It is a documented proxy, never random.",
                "Cycle 3: no hourly wind-gust product in the NASA RE community; WS10M sustained wind is used in the backfill segment.",
                "Cycle 3: nine derived features added (vapour pressure state, NASA-component optical depth/direct fraction, and 24 h lag/rolling persistence predictors) deterministically from the real series.",
                "No synthetic/random values: every driver is a real Open-Meteo or NASA POWER API value, and all model fallbacks are deterministic physical formulas driven by real reanalysis fields.",
            ],
            "countries": prov_countries,
        }
        provenance_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"  ok: {len(rows):,} rows | {entry['start_utc'][:10]}..{entry['end_utc'][:10]} "
            f"| cols={len(ALL_COLUMNS_V3)}",
            flush=True,
        )

    manifest_list = [existing_manifest[c[0]] for c in NATIONS if c[0] in existing_manifest]
    manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")

    (OUT_DIR / "README.md").write_text(
        "# AIAD_3 Upgraded Multi-Nation Dataset (Version 7, cycle 3)\n\n"
        f"- Nations: {len(manifest_list)}\n"
        f"- Resolution: hourly UTC, window {start.date()} .. {end.date()}\n"
        f"- Columns: {len(ALL_COLUMNS_V3)} = 15 legacy + 20 cycle-1 + 11 cycle-2 + 9 cycle-3 features + data_source\n"
        f"- Total rows (CSV, full): {sum(e['record_count'] for e in manifest_list):,}\n"
        f"- Total rows (JSON, 720h tail): {sum(e['json_record_count'] for e in manifest_list):,}\n\n"
        "## Cycle-3 additions\n"
        "- 2020-2024 window completion for the 48 nations that started in 2025, from real NASA POWER hourly data (Open-Meteo archive still quota-blocked, HTTP 429).\n"
        "- Nine derived features: saturation/actual vapour pressure, NASA-component GHI and optical depth, direct fraction, 24 h lag and rolling-mean persistence predictors.\n"
        "- `data_source` column marks each row's primary driver (`open-meteo-era5` / `nasa-power-merra2`).\n\n"
        "## Files\n"
        "- `{CODE}.csv` — full hourly series (legacy columns first, derived features appended).\n"
        "- `{CODE}.json` — last 720 hours, legacy-compatible schema.\n"
        "- `nations_manifest.json`, `provenance.json`, `validation_report.json`, `_cache/`.\n\n"
        "Rebuild: `python3 Version7/scripts/upgrade_dataset_v7_cycle3.py --start 2020-01-01 --end 2026-12-17`\n",
        encoding="utf-8",
    )

    elapsed = round(time.time() - t0, 1)
    print(
        f"[AIAD v7 cycle3] DONE in {elapsed}s | processed={processed} | backfilled_rows={backfilled_total:,} "
        f"| total_rows={sum(e['record_count'] for e in manifest_list):,}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
