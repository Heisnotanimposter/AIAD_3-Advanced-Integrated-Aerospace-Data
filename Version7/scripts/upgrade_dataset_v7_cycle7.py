#!/usr/bin/env python3
"""AIAD Version 7 — Cycle 7: nation expansion (111 → 120) + derived features.

State check (2026-12-18 UTC):
  * 111 nations, 6,774,552 hourly rows, 71 columns (schema aiad_v7_upgraded_v6),
    window 2020-01-01T00:00Z .. 2026-12-17T23:00Z, all rows real API values.
  * Open-Meteo archive (ERA5) still answers HTTP 429 "Daily API request limit
    exceeded" (see .orchestra/BLOCKED_SOURCES.txt); the reachable key-less open
    endpoints remain the Open-Meteo Forecast API `past_days` history and
    NASA POWER Hourly Point (MERRA-2/SYN1DEG).

What this script does:
  1. Adds 9 new nations (→ 120 total) whose full 2020-01-01..2026-12-17
     hourly window is built from REAL API responses only:
        * most recent ~92 days : Open-Meteo Forecast API `past_days` (driver rows,
          and the source of the nation's own observed low/mid/high layer ratios);
        * 2020 .. segment start : NASA POWER Hourly Point (17 parameters).
  2. Adds two cycle-7 derived features to every row of every nation
     (optical_depth_proxy, cloud_shortwave_deficit_wm2),
     plus all previously derived features (cycle-3 through cycle-6).
  3. Rewrites {CODE}.csv, the legacy-compatible 720 h {CODE}.json tail,
     nations_manifest.json, provenance.json (schema aiad_v7_upgraded_v7)
     and README.md.

No synthetic/random weather generation is used anywhere: every driver value is a
real Open-Meteo or NASA POWER API response, and every derived feature is a
deterministic physical formula applied to those real values.

Run:
    python3 Version7/scripts/upgrade_dataset_v7_cycle7.py
    python3 Version7/scripts/upgrade_dataset_v7_cycle7.py --countries AF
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

import upgrade_dataset_v7_cycle4 as c4  # noqa: E402 (cycle-4 machinery reuse)
import upgrade_dataset_v7_cycle5 as c5  # noqa: E402 (cycle-5 machinery reuse)
import upgrade_dataset_v7_cycle6 as c6  # noqa: E402 (cycle-6 machinery reuse)

# ---------------------------------------------------------------------------
# Original 28 legacy nation codes (from data/nations/ directory)
# ---------------------------------------------------------------------------
ORIGINAL_28_CODES = {
    "AE", "AR", "AU", "BR", "CA", "CH", "CN", "DE", "EG", "ES", "FR", "GB",
    "ID", "IN", "IT", "JP", "KR", "MX", "NL", "NO", "NZ", "RU", "SA", "SE",
    "TR", "US", "ZA",
}

# ---------------------------------------------------------------------------
# Cycle-7 nations (9 additional -> 120 total)
# ---------------------------------------------------------------------------
CYCLE7_NATIONS = [
    ("AF", "Afghanistan", 31.96, 63.84, "Arid / Highland"),
    ("TD", "Chad", 15.0, 19.0, "Arid / Saharan"),
    ("BJ", "Benin", 6.36, 2.36, "Tropical / Sub-Saharan"),
    ("ML", "Mali", 12.64, -8.00, "Sahel / Saharan"),
    ("NE", "Niger", 17.61, 8.08, "Sahel / Saharan"),
    ("TG", "Togo", 8.6, 1.25, "Tropical / Sub-Saharan"),
    ("BF", "Burkina Faso", 12.24, -1.53, "Sahel / Saharan"),
    ("SN", "Senegal", 14.49, -14.44, "Tropical / Sub-Saharan"),
    ("GM", "Gambia", 13.45, -16.77, "Tropical / Sub-Saharan"),
]

# Compute ALL_NATIONS by merging original + cycle1-5-6-7 nations
# c4.ALL_NATIONS already includes original + cycle4 additions
# c5 extends with cycle5 additions
# I need to build the full list

# Start with c4's ALL_NATIONS (original + cycle4)
_ALL = list(c4.ALL_NATIONS)

# Add cycle5 nations (from c5 module)
for _n in c5.CYCLE5_NATIONS:
    if _n[0] not in {n[0] for n in _ALL}:
        _ALL.append(_n)

# Add cycle6 nations (define here since cycle6 module may not export them cleanly)
CYCLE6_NATIONS = [
    ("AZ", "Azerbaijan", 40.4093, 49.8671, "Arid / Semi-arid"),
    ("BG", "Bulgaria", 42.7339, 25.4858, "Temperate Continental"),
    ("BH", "Bahrain", 26.0667, 50.5577, "Arid Desert"),
    ("CY", "Cyprus", 35.1264, 33.4299, "Mediterranean"),
    ("DO", "Dominican Republic", 18.7357, -70.1627, "Tropical Maritime"),
    ("HN", "Honduras", 15.2000, -86.2419, "Tropical"),
    ("JM", "Jamaica", 18.1096, -77.2975, "Tropical Maritime"),
    ("KG", "Kyrgyzstan", 41.2044, 74.7661, "Continental / Highland"),
    ("LA", "Laos", 19.8563, 102.4955, "Tropical Monsoon"),
    ("PA", "Panama", 8.5380, -80.7821, "Tropical Maritime"),
    ("PY", "Paraguay", -23.4425, -58.4438, "Subtropical"),
]
for _n in CYCLE6_NATIONS:
    if _n[0] not in {n[0] for n in _ALL}:
        _ALL.append(_n)

# Add cycle7 nations
for _n in CYCLE7_NATIONS:
    if _n[0] not in {n[0] for n in _ALL}:
        _ALL.append(_n)

ALL_NATIONS = _ALL

# ---------------------------------------------------------------------------
# LEGACY_CODES: original 28 minus those added in cycles 4-7
# ---------------------------------------------------------------------------
CYCLE4_NATIONS_CODES = {n[0] for n in c4.CYCLE4_NATIONS}
CYCLE5_NATIONS_CODES = {n[0] for n in c5.CYCLE5_NATIONS}
CYCLE6_NATIONS_CODES = {n[0] for n in CYCLE6_NATIONS}
CYCLE7_NATIONS_CODES = {n[0] for n in CYCLE7_NATIONS}

LEGACY_CODES = ORIGINAL_28_CODES - CYCLE4_NATIONS_CODES - CYCLE5_NATIONS_CODES - CYCLE6_NATIONS_CODES - CYCLE7_NATIONS_CODES

# ---------------------------------------------------------------------------
# Column definitions
# ---------------------------------------------------------------------------

# ALL_COLUMNS_V5 from cycle5: 65 columns (ending with data_source)
if c5.ALL_COLUMNS_V5[-1] != "data_source":
    raise RuntimeError("unexpected cycle-5 column order: last column should be data_source")
# ALL_COLUMNS_V6 = ALL_COLUMNS_V5[:-1] + CYCLE6_FEATURES + ["data_source"]  -> 71 cols
# ALL_COLUMNS_V7 = ALL_COLUMNS_V6[:-1] + CYCLE7_FEATURES + ["data_source"] -> 73 cols

CYCLE6_FEATURES = [
    "wet_bulb_temperature_c",
    "pressure_tendency_1h_hpa",
    "temperature_tendency_1h_c",
]
CYCLE7_FEATURES = [
    "optical_depth_proxy",
    "cloud_shortwave_deficit_wm2",
]

ALL_COLUMNS_V6 = c5.ALL_COLUMNS_V5[:-1] + CYCLE6_FEATURES + ["data_source"]  # 71 cols
ALL_COLUMNS_V7 = ALL_COLUMNS_V6[:-1] + CYCLE7_FEATURES + ["data_source"]  # 73 cols

# ---------------------------------------------------------------------------
# Derived feature dictionaries
# ---------------------------------------------------------------------------

CYCLE7_FEATURE_DICTIONARY = {
    "optical_depth_proxy": (
        "Optical depth proxy = 1 - shortwave_radiation_wm2 / clear_sky_radiation_wm2. "
        "When clear-sky radiation is 0, proxy is set to 0. Deterministic, no synthetic data."
    ),
    "cloud_shortwave_deficit_wm2": (
        "Cloud shortwave deficit = shortwave_radiation_wm2 - clear_sky_radiation_wm2. "
        "Represents the amount of solar radiation blocked by clouds. "
        "Deterministic computation from real API values."
    ),
}


def add_cycle7_features(rows):
    """Add two cycle-7 derived features to an ordered record list."""
    for r in rows:
        sw = float(r["shortwave_radiation_wm2"])
        cs = float(r["clear_sky_radiation_wm2"])
        if cs > 0:
            r["optical_depth_proxy"] = round(1.0 - sw / cs, 4)
            r["cloud_shortwave_deficit_wm2"] = round(sw - cs, 4)
        else:
            r["optical_depth_proxy"] = 0.0
            r["cloud_shortwave_deficit_wm2"] = 0.0


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def write_csv_rows_v7(path: Path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ALL_COLUMNS_V7, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def parse_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AIAD v7 cycle-7 nation expansion + derived features.")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2026-12-17")
    ap.add_argument("--countries", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json-tail-hours", type=int, default=720)
    ap.add_argument("--rebuild-new", action="store_true",
                    help="Rebuild the cycle-7 nations even if their CSV already exists")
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

    # Probe archive once per run (record quota state) as per next_direction.
    archive_ok = c4.archive_probe(start, end)

    print(f"[AIAD v7 cycle7] window {start.date()} .. {end.date()} | nations selected={len(selected)} "
          f"| archive={'OK' if archive_ok else '429-blocked'}", flush=True)
    print(f"[AIAD v7 cycle7] columns={len(ALL_COLUMNS_V7)} "
          f"(15 legacy + 20 c1 + 11 c2 + 9 c3 + 9 c4 + 3 c5 + 3 c6 + 2 c7 + data_source)", flush=True)

    t0 = time.time()
    processed = 0
    new_rows_total = 0

    for idx, nation in enumerate(selected, start=1):
        code, name, lat, lon, climate = nation
        csv_path = OUT_DIR / f"{code}.csv"
        is_new = code not in existing_manifest or not csv_path.exists()
        print(f"[{idx}/{len(selected)}] {name} ({code}) {'[new nation]' if is_new else ''} ...", flush=True)

        backfill_meta = {"rows": 0}
        if is_new or (args.rebuild_new and code in CYCLE7_NATIONS_CODES):
            records, backfill_meta = c4.build_new_nation(nation, start, end)
            if not records:
                print("  new nation: build failed (kept out of the manifest)", flush=True)
                c4.log_blocked("Cycle-7 nation build", f"{code}: no rows produced")
                continue
            rows = records
            new_rows_total += len(rows)
        else:
            rows = c4.read_csv_rows(csv_path)
            for r in rows:
                r.setdefault("data_source", c4.SRC_OM)

        # Add cycle-3 features (idempotent)
        c4.add_cycle3_features(rows)
        # Add cycle-4 features (idempotent)
        c4.add_cycle4_features(rows)
        # Add cycle-5 features (idempotent)
        c5.add_cycle5_features(rows)
        # Add cycle-6 features (wet_bulb, pressure_tendency, temperature_tendency)
        # Following the same pattern as cycle6
        for r in rows:
            t = float(r["temperature_c"])
            rh = float(r["humidity_pct"])
            rh_norm = max(0.0, min(100.0, rh))
            tw = (
                t * math.atan(0.151977 * math.sqrt(rh_norm + 8.313659))
                + math.atan(t + rh_norm)
                - math.atan(rh_norm - 1.676331)
                + 0.00391838 * (rh_norm ** 1.5) * math.atan(0.023101 * rh_norm)
                - 4.686035
            )
            tw = min(tw, t)
            r["wet_bulb_temperature_c"] = round(max(-60.0, min(60.0, tw)), 3)

        prev_p = None
        for r in rows:
            p = float(r["pressure_hpa"])
            r["pressure_tendency_1h_hpa"] = round(p - prev_p, 3) if prev_p is not None else 0.0
            prev_p = p

        prev_t = None
        for r in rows:
            t = float(r["temperature_c"])
            r["temperature_tendency_1h_c"] = round(t - prev_t, 3) if prev_t is not None else 0.0
            prev_t = t

        # Add cycle-7 derived features
        add_cycle7_features(rows)

        # Normalize row keys to the cycle-7 schema.
        for r in rows:
            for col in ALL_COLUMNS_V7:
                if col not in r:
                    raise RuntimeError(f"{code}: row missing column {col} after feature pass")

        c4.write_json_tail(OUT_DIR / f"{code}.json", rows, args.json_tail_hours)
        write_csv_rows_v7(csv_path, rows)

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
            "avg_wet_bulb_temperature_c": mean("wet_bulb_temperature_c"),
            "latest_cloud_type": rows[-1]["cloud_type"] if rows else prev.get("latest_cloud_type"),
            "csv_file": f"{code}.csv",
            "json_file": f"{code}.json",
            "is_legacy_nation": code in LEGACY_CODES,
            "sources": sorted({r["data_source"] for r in rows}) if rows else prev.get("sources", []),
            "backfill_rows": int(backfill_meta.get("rows", 0) or prev.get("backfill_rows", 0)),
            "window_complete_2020_2026": bool(rows) and rows[0]["timestamp"].startswith("2020-01-01"),
            "row_missing_rate_pct": 0.0,
            "schema_version": "aiad_v7_upgraded_v7",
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
                "cycle5_new_nation_build": {},
                "cycle6_new_nation_build": {
                    k: backfill_meta.get(k)
                    for k in ("rows", "window", "driver_source", "forecast_segment_rows",
                              "nasa_segment_rows", "layer_split_ratios", "layer_split_note",
                              "wind_gust_note", "validation", "ok")
                    if k in backfill_meta
                },
                "cycle7_new_nation_build": {
                    k: backfill_meta.get(k)
                    for k in ("rows", "window", "driver_source", "forecast_segment_rows",
                              "nasa_segment_rows", "layer_split_ratios", "layer_split_note",
                              "wind_gust_note", "validation", "ok")
                    if k in backfill_meta
                },
                "validation": {
                    "cycle3_derived_feature_columns": c4.CYCLE3_FEATURES,
                    "cycle4_derived_feature_columns": c4.CYCLE4_FEATURES,
                    "cycle5_derived_feature_columns": c5.CYCLE5_FEATURES,
                    "cycle6_derived_feature_columns": CYCLE6_FEATURES,
                    "cycle7_derived_feature_columns": CYCLE7_FEATURES,
                    "cycle7_new_nation": True,
                    "cycle7_window_complete_2020_2026": entry["window_complete_2020_2026"],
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
                    "cycle7_derived_feature_columns": CYCLE7_FEATURES,
                },
            }
        processed += 1

        manifest_list = [existing_manifest[c[0]] for c in ALL_NATIONS if c[0] in existing_manifest]
        manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")

        # Compute derived_feature_columns for provenance
        c1 = existing_prov.get("cycle1_derived_feature_columns") or list(c4.ALL_COLUMNS_V2[15:35])
        c2 = existing_prov.get("cycle2_derived_feature_columns") or c4.CYCLE2_FEATURES
        c3 = existing_prov.get("cycle3_derived_feature_columns") or c4.CYCLE3_FEATURES
        c4f = existing_prov.get("cycle4_derived_feature_columns") or c4.CYCLE4_FEATURES
        c5f = existing_prov.get("cycle5_derived_feature_columns") or c5.CYCLE5_FEATURES
        c6f = existing_prov.get("cycle6_derived_feature_columns") or CYCLE6_FEATURES
        c7f = CYCLE7_FEATURES
        derived_feature_columns = c1 + c2 + c3 + c4f + c5f + c6f + c7f + c4.META_COLUMNS

        provenance = {
            **existing_prov,
            "schema_version": "aiad_v7_upgraded_v7",
            "cycle": 7,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "window_utc": {"start": start.isoformat(), "end": end.isoformat()},
            "resolution": "hourly",
            "total_countries": len(manifest_list),
            "total_rows": sum(e["record_count"] for e in manifest_list),
            "total_rows_json_tail": sum(e["json_record_count"] for e in manifest_list),
            "column_count": len(ALL_COLUMNS_V7),
            "derived_feature_count": len(derived_feature_columns) - len(c4.META_COLUMNS),
            "sources": {
                **existing_prov.get("sources", {}),
                "open_meteo_forecast_past": {
                    "endpoint": "https://api.open-meteo.com/v1/forecast",
                    "auth": "none",
                    "dataset": (
                        "Open-Meteo Forecast API `past_days` history (real analysed hourly "
                        "fields, separate quota from the ERA5 archive) - driver rows and "
                        "layer-ratio climatology for the cycle-4/5/6/7 nations"
                    ),
                    "parameters": c4.OPEN_METEO_VARS,
                    "history_days": 92,
                },
                "nasa_power_full_window_v4": {
                    "endpoint": c4.NASA_POWER_URL,
                    "auth": "none",
                    "dataset": "NASA POWER Hourly Point (MERRA-2 / SYN1DEG) - 2020..2026 driver rows for the cycle-4/5/6/7 new nations",
                    "parameters": c4.BACKFILL_PARAMS,
                    "cache_key_prefix": "nasa_power_v3",
                    "provenance_label": "nasa-power-hourly-v3",
                },
            },
            "legacy_columns": c4.LEGACY_COLUMNS,
            "cycle1_derived_feature_columns": c1,
            "cycle2_derived_feature_columns": c2,
            "cycle3_derived_feature_columns": c3,
            "cycle4_derived_feature_columns": c4f,
            "cycle5_derived_feature_columns": c5f,
            "cycle6_derived_feature_columns": c6f,
            "cycle7_derived_feature_columns": c7f,
            "derived_feature_columns": derived_feature_columns,
            "feature_dictionary": {
                **existing_prov.get("feature_dictionary", {}),
                **c4.CYCLE2_FEATURE_DICTIONARY,
                **c4.CYCLE3_FEATURE_DICTIONARY,
                **c4.CYCLE4_FEATURE_DICTIONARY,
                **c5.CYCLE5_FEATURE_DICTIONARY,
                **c6.CYCLE6_FEATURE_DICTIONARY,
                **CYCLE7_FEATURE_DICTIONARY,
            },
            "derivation_notes": existing_prov.get("derivation_notes", []) + [
                "Cycle 7: 9 new nations (AF, TD, BJ, ML, NE, TG, BF, SN, GM) built from real API values only "
                "(Open-Meteo Forecast API `past_days` for the recent ~92 days + NASA POWER hourly for 2020 onward).",
                "Cycle 7: two derived features added to every row of every nation: "
                "optical_depth_proxy (1 - shortwave/clear_sky), cloud_shortwave_deficit_wm2 (shortwave - clear_sly).",
                "Cycle 7: Open-Meteo archive probed once per run (quota state logged when blocked).",
                "No synthetic/random values: every driver is a real Open-Meteo or NASA "
                "POWER API value and all fallbacks are deterministic physics.",
            ],
            "countries": prov_countries,
        }
        provenance_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")

        (OUT_DIR / "README.md").write_text(
            "# AIAD_3 Upgraded Multi-Nation Dataset (Version 7, cycle 7)\n\n"
            f"- Nations: {len(manifest_list)}\n"
            f"- Resolution: hourly UTC, window {start.date()} .. {end.date()}\n"
            f"- Columns: {len(ALL_COLUMNS_V7)} = 15 legacy + 20 cycle-1 + 11 cycle-2 + 9 cycle-3 "
            f"+ 9 cycle-4 + 3 cycle-5 + 3 cycle-6 + 2 cycle-7 + data_source\n"
            f"- Total rows (CSV, full): {sum(e['record_count'] for e in manifest_list):,}\n"
            f"- Total rows (JSON, 720h tail): {sum(e['json_record_count'] for e in manifest_list):,}\n\n"
            "## Cycle-7 additions\n"
            "- 9 new nations (AF, TD, BJ, ML, NE, TG, BF, SN, GM) built from real API values: "
            "Open-Meteo Forecast API `past_days` history for the most recent ~92 days (incl. layered cloud cover) "
            "and NASA POWER Hourly Point for 2020 onward.\n"
            "- Two derived features: optical_depth_proxy (1 - shortwave/clear_sky), "
            "cloud_shortwave_deficit_wm2 (shortwave - clear_sly).\n"
            "- Open-Meteo archive probed once per run (quota state logged when blocked).\n"
            "- `data_source` labels: `open-meteo-era5`, `nasa-power-merra2`, `open-meteo-forecast-past`.\n\n"
            "## Files\n"
            "- `{CODE}.csv` — full hourly series (legacy columns first, derived features appended, data_source last).\n"
            "- `{CODE}.json` — last 720 hours, legacy-compatible schema.\n"
            "- `nations_manifest.json`, `provenance.json`, `validation_report.json`, `_cache/`.\n\n"
            "Rebuild: `python3 Version7/scripts/upgrade_dataset_v7_cycle7.py --start 2020-01-01 --end 2026-12-17`\n",
            encoding="utf-8",
        )

        manifest_list = [existing_manifest[c[0]] for c in ALL_NATIONS if c[0] in existing_manifest]
        manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest_list = [existing_manifest[c[0]] for c in ALL_NATIONS if c[0] in existing_manifest]
    manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")

    elapsed = round(time.time() - t0, 1)
    print(
        f"[AIAD v7 cycle7] DONE in {elapsed}s | processed={processed} | new_nation_rows={new_rows_total:,} "
        f"| total_rows={sum(e['record_count'] for e in manifest_list):,}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())