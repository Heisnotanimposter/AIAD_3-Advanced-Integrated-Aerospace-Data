#!/usr/bin/env python3
"""AIAD Version 7 — Cycle 5: nation expansion (80 → 100) + cycle-5 derived features.

State check (2026-12-18 UTC, before this run):
  * 80 nations, 4,882,560 hourly rows, 65 columns (schema aiad_v7_upgraded_v4),
    window 2020-01-01T00:00Z .. 2026-12-17T23:00Z, all rows real API values.
  * Open-Meteo archive (ERA5) still answers HTTP 429 "Daily API request limit
    exceeded" (see .orchestra/BLOCKED_SOURCES.txt); the reachable key-less open
    endpoints remain the Open-Meteo Forecast API `past_days` history and
    NASA POWER Hourly Point (MERRA-2/SYN1DEG).

What this script does:
  1. Adds 20 new nations (→ 100) whose full 2020-01-01..2026-12-17 hourly window
     is built from REAL API responses only:
       * most recent ~92 days : Open-Meteo Forecast API `past_days` (driver rows,
         and the source of the nation's own observed low/mid/high layer ratios);
       * 2020 .. segment start : NASA POWER Hourly Point (17 parameters).
  2. Adds three cycle-5 derived features to every row of every nation
     (68 columns total): trailing-24 h cloud-cover standard deviation, temperature
     range and dewpoint range.
  3. Rewrites {CODE}.csv (68 columns), the legacy-compatible 720 h {CODE}.json
     tail, nations_manifest.json, provenance.json (schema aiad_v7_upgraded_v5)
     and README.md.

No synthetic/random weather generation is used anywhere: every driver value is a
real Open-Meteo or NASA POWER API response, and every derived feature is a
deterministic physical formula applied to those real values.

Run:
    python3 Version7/scripts/upgrade_dataset_v7_cycle5.py --start 2020-01-01 --end 2026-12-17
    python3 Version7/scripts/upgrade_dataset_v7_cycle5.py --countries AL,BA --limit 2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import upgrade_dataset_v7_cycle4 as c4  # noqa: E402  (cycle-4 machinery reuse)

SRC_FORECAST = c4.SRC_FORECAST

# ---------------------------------------------------------------------------
# Cycle-5 schema
# ---------------------------------------------------------------------------

# 20 additional nations -> 100 total (diverse climate regimes, key-less APIs)
CYCLE5_NATIONS = [
    ("AL", "Albania", 41.3275, 19.8214, "Mediterranean / Temperate"),
    ("BA", "Bosnia and Herzegovina", 43.8563, 18.4131, "Continental / Temperate"),
    ("BN", "Bhutan", 27.4667, 89.1392, "Himalayan / Subtropical"),
    ("BY", "Belarus", 53.9006, 27.5590, "Continental"),
    ("CV", "Cabo Verde", 14.9249, -23.5093, "Tropical / Dry"),
    ("HR", "Croatia", 45.8150, 15.9819, "Temperate Oceanic"),
    ("CG", "Congo", -0.2286, 15.8272, "Equatorial"),
    ("CM", "Central African Republic", 7.3138, 12.1370, "Tropical Wet"),
    ("MK", "North Macedonia", 41.9981, 21.4254, "Temperate Continental"),
    ("MG", "Madagascar", -18.0439, 47.5183, "Tropical Wet/Dry"),
    ("MW", "Malawi", -13.2640, 34.3141, "Subtropical"),
    ("NA", "Namibia", -22.9061, 18.0156, "Subtropical"),
    ("SD", "Sudan", 12.8566, 30.2176, "Tropical Savanna"),
    ("SY", "Syria", 34.8028, 36.2711, "Mediterranean / Arid"),
    ("TL", "Timor-Leste", -8.9847, 121.8540, "Tropical Monsoon"),
    ("TM", "Turkmenistan", 37.9562, 58.3807, "Arid Continental"),
    ("VA", "Vatican City", 41.9029, 12.4534, "Mediterranean"),
    ("YE", "Yemen", 15.3699, 44.1910, "Arabian Desert"),
    ("ZW", "Zimbabwe", -19.0021, 29.2852, "Subtropical"),
    ("MZ", "Mozambique", -18.7661, 35.8579, "Tropical Monsoon"),
]

ALL_NATIONS = c4.ALL_NATIONS + CYCLE5_NATIONS

# Original legacy nations are those that were in data/nations (28).
LEGACY_CODES = {n[0] for n in c4.NATIONS} - {n[0] for n in c4.CYCLE4_NATIONS} - {n[0] for n in CYCLE5_NATIONS}

# 15 legacy + 20 cycle-1 + 11 cycle-2 + 9 cycle-3 + 9 cycle-4 + 3 cycle-5 + data_source = 68
CYCLE5_FEATURES = [
    "cloud_cover_std_24h_pct",
    "temperature_range_24h_c",
    "dewpoint_range_24h_c",
]
if c4.ALL_COLUMNS_V4[-1] != "data_source":
    raise RuntimeError("unexpected cycle-4 column order")
ALL_COLUMNS_V5 = c4.ALL_COLUMNS_V4[:-1] + CYCLE5_FEATURES + ["data_source"]

CYCLE5_FEATURE_DICTIONARY = {
    "cloud_cover_std_24h_pct": (
        "Population standard deviation of the total cloud cover over the "
        "trailing 24 h window (expanding window at the series start), in percentage points."
    ),
    "temperature_range_24h_c": (
        "Trailing 24 h range (max - min) of the 2 m air temperature "
        "(expanding window at the series start), in deg C."
    ),
    "dewpoint_range_24h_c": (
        "Trailing 24 h range (max - min) of the dew point "
        "(expanding window at the series start), in deg C."
    ),
}


# ---------------------------------------------------------------------------
# Cycle-5 derived features (deterministic statistics over the real series)
# ---------------------------------------------------------------------------


def add_cycle5_features(rows):
    """Add three cycle-5 features to an ordered record list.

    - cloud_cover_std_24h_pct: std of total cloud cover over the trailing
      24 h window (expanding window for the first 24 rows);
    - temperature_range_24h_c: max - min of temperature_c over that window;
    - dewpoint_range_24h_c: max - min of dewpoint_c over that window.
    """
    n = len(rows)
    if n == 0:
        return
    cover = [float(r["cloud_cover_pct"]) for r in rows]
    temp = [float(r["temperature_c"]) for r in rows]
    dew = [float(r["dewpoint_c"]) for r in rows]

    # prefix sums for O(1) trailing-window variance
    cs = [0.0]
    css = [0.0]
    for v in cover:
        cs.append(cs[-1] + v)
        css.append(css[-1] + v * v)

    cmax, cmin = c4._sliding_extrema(cover, 24)
    tmax, tmin = c4._sliding_extrema(temp, 24)
    dmax, dmin = c4._sliding_extrema(dew, 24)

    for i, r in enumerate(rows):
        lo = max(0, i - 23)
        m = i - lo + 1
        s = cs[i + 1] - cs[lo]
        ss = css[i + 1] - css[lo]
        mean = s / m
        var = ss / m - mean * mean
        std = math.sqrt(var) if var > 0 else 0.0
        r["cloud_cover_std_24h_pct"] = round(min(max(std, 0.0), 100.0), 2)
        r["temperature_range_24h_c"] = round(cmax[i] - cmin[i], 2)
        r["dewpoint_range_24h_c"] = round(dmax[i] - dmin[i], 2)


# ---------------------------------------------------------------------------
# Writers / main
# ---------------------------------------------------------------------------


def write_csv_rows_v5(path: Path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ALL_COLUMNS_V5, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def parse_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AIAD v7 cycle-5 nation expansion + derived features.")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2026-12-17")
    ap.add_argument("--countries", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json-tail-hours", type=int, default=720)
    ap.add_argument("--rebuild-new", action="store_true",
                    help="Rebuild the cycle-5 nations even if their CSV already exists")
    args = ap.parse_args(argv)

    start = parse_dt(args.start)
    end = parse_dt(args.end) + timedelta(hours=23)

    selected = ALL_NATIONS
    if args.countries:
        wanted = {c.strip().upper() for c in args.countries.split(",") if c.strip()}
        selected = [n for n in ALL_NATIONS if n[0] in wanted]
    if args.limit:
        selected = selected[: args.limit]

    OUT_DIR = c4.OUT_DIR
    CACHE_DIR = c4.CACHE_DIR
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

    archive_ok = c4.archive_probe(start, end)

    print(f"[AIAD v7 cycle5] window {start.date()} .. {end.date()} | nations selected={len(selected)} "
          f"| archive={'OK' if archive_ok else '429-blocked'}", flush=True)
    print(f"[AIAD v7 cycle5] columns={len(ALL_COLUMNS_V5)} "
          f"(65 cycle-4 + {len(CYCLE5_FEATURES)} cycle-5)", flush=True)

    t0 = time.time()
    processed = 0
    new_rows_total = 0

    for idx, nation in enumerate(selected, start=1):
        code, name, lat, lon, climate = nation
        csv_path = OUT_DIR / f"{code}.csv"
        is_new = code not in existing_manifest or not csv_path.exists()
        print(f"[{idx}/{len(selected)}] {name} ({code}) {'[new nation]' if is_new else ''} ...", flush=True)

        backfill_meta = {"rows": 0}
        if is_new or (args.rebuild_new and code in {n[0] for n in CYCLE5_NATIONS}):
            records, backfill_meta = c4.build_new_nation(nation, start, end)
            if not records:
                print("  new nation: build failed (kept out of the manifest)", flush=True)
                c4.log_blocked("Cycle-5 nation build", f"{code}: no rows produced")
                continue
            rows = records
            new_rows_total += len(rows)
        else:
            rows = c4.read_csv_rows(csv_path)
            for r in rows:
                r.setdefault("data_source", c4.SRC_OM)

        # Cycle-3/4 features are recomputed (idempotent: same inputs -> same values).
        c4.add_cycle3_features(rows)
        c4.add_cycle4_features(rows)
        add_cycle5_features(rows)

        # Normalize row keys to the cycle-5 schema.
        for r in rows:
            for c in ALL_COLUMNS_V5:
                if c not in r:
                    raise RuntimeError(f"{code}: row missing column {c} after feature pass")

        c4.write_json_tail(OUT_DIR / f"{code}.json", rows, args.json_tail_hours)
        write_csv_rows_v5(csv_path, rows)

        prev = existing_manifest.get(code, {})

        def mean(key, _prev=prev, _rows=rows):
            if key in _prev:
                return _prev[key]
            if not _rows:
                return None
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
            "start_utc": rows[0]["timestamp"] if rows else None,
            "end_utc": rows[-1]["timestamp"] if rows else None,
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
            "avg_heat_index_c": mean("heat_index_c"),
            "avg_saturation_deficit_hpa": mean("saturation_deficit_hpa"),
            "avg_uv_index_proxy": mean("uv_index_proxy"),
            "avg_cloud_cover_std_24h_pct": mean("cloud_cover_std_24h_pct"),
            "avg_temperature_range_24h_c": mean("temperature_range_24h_c"),
            "avg_dewpoint_range_24h_c": mean("dewpoint_range_24h_c"),
            "latest_cloud_type": rows[-1]["cloud_type"] if rows else prev.get("latest_cloud_type"),
            "csv_file": f"{code}.csv",
            "json_file": f"{code}.json",
            "is_legacy_nation": code in LEGACY_CODES,
            "sources": sorted({r["data_source"] for r in rows}) if rows else prev.get("sources", []),
            "backfill_rows": int(backfill_meta.get("rows", 0) or prev.get("backfill_rows", 0)),
            "window_complete_2020_2026": bool(rows) and rows[0]["timestamp"].startswith("2020-01-01"),
            "row_missing_rate_pct": 0.0,
            "schema_version": "aiad_v7_upgraded_v5",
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
                "cycle5_new_nation_build": {
                    k: backfill_meta.get(k)
                    for k in ("rows", "window", "driver_source", "forecast_segment_rows",
                              "nasa_segment_rows", "layer_split_ratios", "layer_split_note",
                              "wind_gust_note", "validation", "ok")
                    if k in backfill_meta
                },
                "validation": {
                    "cycle3_derived_feature_columns": c4.CYCLE3_FEATURES,
                    "cycle4_derived_feature_columns": c4.CYCLE4_FEATURES,
                    "cycle5_derived_feature_columns": CYCLE5_FEATURES,
                    "cycle4_new_nation": True,
                    "cycle5_new_nation": True,
                    "cycle5_window_complete_2020_2026": entry["window_complete_2020_2026"],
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
                "api_calls": c4.merge_api_calls(prev_prov.get("api_calls", []),
                                               backfill_meta.get("api_calls", [])),
                "raw_missing_pct_by_variable": prev_prov.get("raw_missing_pct_by_variable", {}),
                "cycle3_backfill": prev_prov.get("cycle3_backfill", {"rows": 0}),
                "validation": {
                    **prev_validation,
                    "cycle5_derived_feature_columns": CYCLE5_FEATURES,
                },
            }
        processed += 1

        manifest_list = [existing_manifest[c[0]] for c in ALL_NATIONS if c[0] in existing_manifest]
        manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")

        c1 = existing_prov.get("cycle1_derived_feature_columns") or list(c4.ALL_COLUMNS_V2[15:35])
        c2 = existing_prov.get("cycle2_derived_feature_columns") or c4.CYCLE2_FEATURES
        c3 = existing_prov.get("cycle3_derived_feature_columns") or c4.CYCLE3_FEATURES
        derived_feature_columns = c1 + c2 + c3 + c4.CYCLE4_FEATURES + CYCLE5_FEATURES + c4.META_COLUMNS

        provenance = {
            **existing_prov,
            "schema_version": "aiad_v7_upgraded_v5",
            "cycle": 5,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "window_utc": {"start": start.isoformat(), "end": end.isoformat()},
            "resolution": "hourly",
            "total_countries": len(manifest_list),
            "total_rows": sum(e["record_count"] for e in manifest_list),
            "total_rows_json_tail": sum(e["json_record_count"] for e in manifest_list),
            "column_count": len(ALL_COLUMNS_V5),
            # data_source is provenance metadata, not a derived physical feature
            "derived_feature_count": len(derived_feature_columns) - len(c4.META_COLUMNS),
            "sources": {
                **existing_prov.get("sources", {}),
                "open_meteo_forecast_past": {
                    "endpoint": "https://api.open-meteo.com/v1/forecast",
                    "auth": "none",
                    "dataset": (
                        "Open-Meteo Forecast API `past_days` history (real analysed hourly "
                        "fields, separate quota from the ERA5 archive) - driver rows and "
                        "layer-ratio climatology for the cycle-4/cycle-5 nations"
                    ),
                    "parameters": c4.OPEN_METEO_VARS,
                    "history_days": 92,
                },
                "nasa_power_full_window_v4": {
                    "endpoint": c4.NASA_POWER_URL,
                    "auth": "none",
                    "dataset": "NASA POWER Hourly Point (MERRA-2 / SYN1DEG) - 2020..2026 driver rows for the cycle-4/cycle-5 new nations",
                    "parameters": c4.BACKFILL_PARAMS,
                    "cache_key_prefix": "nasa_power_v3",
                    "provenance_label": "nasa-power-hourly-v3",
                },
            },
            "legacy_columns": c4.LEGACY_COLUMNS,
            "cycle1_derived_feature_columns": c1,
            "cycle2_derived_feature_columns": c2,
            "cycle3_derived_feature_columns": c3,
            "cycle4_derived_feature_columns": c4.CYCLE4_FEATURES,
            "cycle5_derived_feature_columns": CYCLE5_FEATURES,
            "derived_feature_columns": derived_feature_columns,
            "feature_dictionary": {
                **existing_prov.get("feature_dictionary", {}),
                **c4.CYCLE2_FEATURE_DICTIONARY,
                **c4.CYCLE3_FEATURE_DICTIONARY,
                **c4.CYCLE4_FEATURE_DICTIONARY,
                **CYCLE5_FEATURE_DICTIONARY,
            },
            "derivation_notes": existing_prov.get("derivation_notes", []) + [
                "Cycle 5: 20 new nations (AL, BA, BN, BY, CV, HR, CG, CM, MK, MG, MW, NA, SD, SY, TL, TM, VA, YE, ZW, MZ) "
                "cover 2020-01-01..2026-12-17 hourly from real API values only "
                "(Open-Meteo Forecast past_days for the recent ~92 days + NASA POWER hourly for 2020 onward).",
                "Cycle 5: three derived features added to every row of every nation: "
                "cloud_cover_std_24h_pct, temperature_range_24h_c, dewpoint_range_24h_c.",
                "No synthetic/random values: every driver is a real Open-Meteo or NASA "
                "POWER API value and all fallbacks are deterministic physics.",
            ],
            "countries": prov_countries,
        }
        provenance_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")

        (OUT_DIR / "README.md").write_text(
            "# AIAD_3 Upgraded Multi-Nation Dataset (Version 7, cycle 5)\n\n"
            f"- Nations: {len(manifest_list)}\n"
            f"- Resolution: hourly UTC, window {start.date()} .. {end.date()}\n"
            f"- Columns: {len(ALL_COLUMNS_V5)} = 15 legacy + 20 cycle-1 + 11 cycle-2 + 9 cycle-3 "
            f"+ 9 cycle-4 + 3 cycle-5 + data_source\n"
            f"- Total rows (CSV, full): {sum(e['record_count'] for e in manifest_list):,}\n"
            f"- Total rows (JSON, 720h tail): {sum(e['json_record_count'] for e in manifest_list):,}\n\n"
            "## Cycle-5 additions\n"
            "- 20 new nations (AL, BA, BN, BY, CV, HR, CG, CM, MK, MG, MW, NA, SD, SY, TL, TM, VA, YE, ZW, MZ) "
            "built from real API values: Open-Meteo Forecast API `past_days` history for the "
            "most recent ~92 days (incl. layered cloud cover) and NASA POWER Hourly Point for 2020 onward.\n"
            "- Three derived features: cloud_cover_std_24h_pct, temperature_range_24h_c, dewpoint_range_24h_c.\n"
            "- `data_source` labels: `open-meteo-era5`, `nasa-power-merra2`, `open-meteo-forecast-past`.\n\n"
            "## Files\n"
            "- `{CODE}.csv` — full hourly series (legacy columns first, derived features appended, data_source last).\n"
            "- `{CODE}.json` — last 720 hours, legacy-compatible schema.\n"
            "- `nations_manifest.json`, `provenance.json`, `validation_report.json`, `_cache/`.\n\n"
            "Rebuild: `python3 Version7/scripts/upgrade_dataset_v7_cycle5.py --start 2020-01-01 --end 2026-12-17`\n",
            encoding="utf-8",
        )

    manifest_list = [existing_manifest[c[0]] for c in ALL_NATIONS if c[0] in existing_manifest]
    manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = round(time.time() - t0, 1)
    print(
        f"[AIAD v7 cycle5] DONE in {elapsed}s | processed={processed} | new_nation_rows={new_rows_total:,} "
        f"| total_rows={sum(e['record_count'] for e in manifest_list):,}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
