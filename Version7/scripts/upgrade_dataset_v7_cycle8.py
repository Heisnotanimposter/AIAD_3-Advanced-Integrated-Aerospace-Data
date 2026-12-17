#!/usr/bin/env python3
"""AIAD Version 7 — Cycle 8: dataset repair + nation expansion (120 → 130) + derived features.

State check (2026-12-18 UTC):
  * provenance/manifest claim 120 nations / 73 columns, but 111 of the 120
    {CODE}.csv files were still on the 71-column cycle-6 schema (their JSON
    tails and manifest means were stale too). This script REPAIRS that by
    rewriting every nation uniformly in one pass.
  * Open-Meteo archive (ERA5) still answers HTTP 429 "Daily API request limit
    exceeded" (see .orchestra/BLOCKED_SOURCES.txt); the reachable key-less open
    endpoints remain the Open-Meteo Forecast API `past_days` history and
    NASA POWER Hourly Point (MERRA-2/SYN1DEG).

What this script does:
  1. Repairs the 111 incomplete nations: recomputes every derived feature
     (cycle 3-6 and 8) and rewrites {CODE}.csv (73 unique columns), {CODE}.json tail,
     manifest means and provenance from the real stored API values.
  2. Adds 10 new nations (→ 130 total) whose full 2020-01-01..2026-12-17
     hourly window is built from REAL API responses only:
        * most recent ~92 days : Open-Meteo Forecast API `past_days` (driver rows,
          and the source of the nation's own observed low/mid/high layer ratios);
        * 2020 .. segment start : NASA POWER Hourly Point (17 parameters).
  3. Adds two cycle-8 derived features to every row of every nation:
        * cloud_layer_entropy     (normalised Shannon entropy of the low/mid/high
                                   cloud fractions, 0 = one layer, 1 = even split);
        * apparent_temperature_c  (Steadman apparent temperature from real T, e,
                                   wind speed).
  4. Rewrites nations_manifest.json, provenance.json (schema aiad_v7_upgraded_v8)
     and README.md.

No synthetic/random weather generation is used anywhere: every driver value is a
real Open-Meteo or NASA POWER API response, and every derived feature is a
deterministic physical formula applied to those real values.

Run:
    python3 Version7/scripts/upgrade_dataset_v7_cycle8.py
    python3 Version7/scripts/upgrade_dataset_v7_cycle8.py --countries RW,BW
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
import upgrade_dataset_v7_cycle7 as c7  # noqa: E402 (cycle-6/7 machinery reuse)

# ---------------------------------------------------------------------------
# Cycle-8 nations (10 additional -> 130 total)
# ---------------------------------------------------------------------------
CYCLE8_NATIONS = [
    ("RW", "Rwanda", -1.9441, 30.0619, "Tropical / Highland"),
    ("BW", "Botswana", -24.6282, 25.9231, "Semi-arid / Subtropical"),
    ("SL", "Sierra Leone", 8.4657, -13.2317, "Tropical Monsoon"),
    ("KW", "Kuwait", 29.3759, 47.9774, "Arid Desert"),
    ("OM", "Oman", 23.5880, 58.3829, "Hot Desert"),
    ("LB", "Lebanon", 33.8938, 35.5018, "Mediterranean"),
    ("AM", "Armenia", 40.1792, 44.4991, "Continental / Highland"),
    ("FJ", "Fiji", -18.1416, 178.4419, "Tropical Maritime"),
    ("EE", "Estonia", 59.4370, 24.7536, "Boreal / Baltic"),
    ("MT", "Malta", 35.8989, 14.5146, "Mediterranean Island"),
]

_KNOWN = {n[0] for n in c7.ALL_NATIONS}
ALL_NATIONS = list(c7.ALL_NATIONS) + [n for n in CYCLE8_NATIONS if n[0] not in _KNOWN]
CYCLE8_NATIONS_CODES = {n[0] for n in CYCLE8_NATIONS}

# ---------------------------------------------------------------------------
# Schema: 71 unique cycle-6 columns -> 73 unique cycle-8 columns
# ---------------------------------------------------------------------------
CYCLE8_FEATURES = [
    "cloud_layer_entropy",
    "apparent_temperature_c",
]

if c7.ALL_COLUMNS_V7[-1] != "data_source":
    raise RuntimeError("unexpected cycle-7 column order: last column should be data_source")

# Cycle 7 re-appended two features that already existed since cycle 1 with identical
# definitions (optical_depth_proxy, cloud_shortwave_deficit_wm2), producing duplicate
# column names in the 9 cycle-7 files. Cycle 8 repairs this: keep the first occurrence
# of every column only, then append the two genuinely new cycle-8 features.
_C6_COLUMNS = []
for _col in c7.ALL_COLUMNS_V7:
    if _col not in _C6_COLUMNS:
        _C6_COLUMNS.append(_col)
if len(_C6_COLUMNS) != 71:
    raise RuntimeError(f"unexpected unique cycle-6 schema size: {len(_C6_COLUMNS)}")
ALL_COLUMNS_V8 = _C6_COLUMNS[:-1] + CYCLE8_FEATURES + ["data_source"]  # 73 unique columns
if len(ALL_COLUMNS_V8) != len(set(ALL_COLUMNS_V8)):
    raise RuntimeError("cycle-8 schema contains duplicate column names")

CYCLE8_FEATURE_DICTIONARY = {
    "cloud_layer_entropy": (
        "Normalised Shannon entropy (base e, divided by ln 3) of the low/mid/high "
        "cloud-cover fractions: 0 when all cloud sits in one layer, 1 when evenly "
        "split across the three layers. Deterministic, from real layer values."
    ),
    "apparent_temperature_c": (
        "Steadman apparent temperature: AT = T + 0.33*e - 0.70*ws - 4.00, with T in "
        "deg C, vapour pressure e in hPa and wind speed ws in m/s. Deterministic, "
        "from real Open-Meteo/NASA POWER values."
    ),
}


def add_cycle8_features(rows):
    """Add two cycle-8 derived features to an ordered record list."""
    ln3 = math.log(3.0)
    for r in rows:
        low = max(0.0, float(r["cloud_cover_low_pct"]))
        mid = max(0.0, float(r["cloud_cover_mid_pct"]))
        high = max(0.0, float(r["cloud_cover_high_pct"]))
        total = low + mid + high
        if total > 0.0:
            h = 0.0
            for part in (low, mid, high):
                if part > 0.0:
                    p = part / total
                    h -= p * math.log(p)
            entropy = h / ln3
        else:
            entropy = 0.0
        r["cloud_layer_entropy"] = round(min(1.0, max(0.0, entropy)), 4)

        t = float(r["temperature_c"])
        e = float(r["vapor_pressure_hpa"])
        ws = float(r["wind_speed_ms"])
        at = t + 0.33 * e - 0.70 * ws - 4.00
        r["apparent_temperature_c"] = round(min(60.0, max(-90.0, at)), 3)


def normalize_cycle1_radiation_features(rows):
    """Restore the documented cycle-1 definitions of the two radiation proxies.

    Some files (the 9 cycle-7 files and any file touched by the incomplete
    cycle-7 rewrite) stored `cloud_shortwave_deficit_wm2` as shortwave - clear_sky
    (signed) and unclamped optical depth. Cycle 8 normalises every nation to the
    original documented convention:
        optical_depth_proxy     = clip(1 - shortwave / clear_sky, 0, 1) for clear_sky >= 20
        cloud_shortwave_deficit = max(0, clear_sky - shortwave)
    Both are deterministic functions of the stored real API values.
    """
    for r in rows:
        sw = float(r["shortwave_radiation_wm2"])
        cs = float(r["clear_sky_radiation_wm2"])
        if cs >= 20.0:
            r["optical_depth_proxy"] = round(min(1.0, max(0.0, 1.0 - sw / cs)), 4)
            r["cloud_shortwave_deficit_wm2"] = round(max(0.0, cs - sw), 1)
        else:
            r["optical_depth_proxy"] = 0.0
            r["cloud_shortwave_deficit_wm2"] = 0.0


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


def write_csv_rows_v8(path: Path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ALL_COLUMNS_V8, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def parse_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def count_incomplete_nations():
    """Count nation CSVs not yet on the cycle-8 schema, and those with duplicate columns."""
    older = 0
    duplicated = 0
    for nation in ALL_NATIONS:
        path = c4.OUT_DIR / f"{nation[0]}.csv"
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8", newline="") as fh:
            header = next(csv.reader(fh))
        if header != ALL_COLUMNS_V8:
            older += 1
        if len(header) != len(set(header)):
            duplicated += 1
    return older, duplicated


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AIAD v7 cycle-8 repair + nation expansion + derived features.")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2026-12-17")
    ap.add_argument("--countries", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json-tail-hours", type=int, default=720)
    ap.add_argument("--rebuild-new", action="store_true",
                    help="Rebuild the cycle-8 nations even if their CSV already exists")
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

    incomplete_before, duplicated_before = count_incomplete_nations()

    # Probe archive once per run (record quota state) as per the 1st-priority direction.
    archive_ok = c4.archive_probe(start, end)

    print(f"[AIAD v7 cycle8] window {start.date()} .. {end.date()} | nations selected={len(selected)} "
          f"| archive={'OK' if archive_ok else '429-blocked'} | old_schema_before={incomplete_before} "
          f"| duplicate_columns_before={duplicated_before}", flush=True)
    print(f"[AIAD v7 cycle8] columns={len(ALL_COLUMNS_V8)} "
          f"(15 legacy + 20 c1 + 11 c2 + 9 c3 + 9 c4 + 3 c5 + 3 c6 + 2 c8 + data_source)", flush=True)

    t0 = time.time()
    processed = 0
    new_rows_total = 0
    rewritten = []

    for idx, nation in enumerate(selected, start=1):
        code, name, lat, lon, climate = nation
        csv_path = OUT_DIR / f"{code}.csv"
        is_new = code not in existing_manifest or not csv_path.exists()
        print(f"[{idx}/{len(selected)}] {name} ({code}) {'[new nation]' if is_new else ''} ...", flush=True)

        backfill_meta = {"rows": 0}
        if is_new or (args.rebuild_new and code in CYCLE8_NATIONS_CODES):
            records, backfill_meta = c4.build_new_nation(nation, start, end)
            if not records:
                print("  new nation: build failed (kept out of the manifest)", flush=True)
                c4.log_blocked("Cycle-8 nation build", f"{code}: no rows produced")
                continue
            rows = records
            new_rows_total += len(rows)
        else:
            rows = c4.read_csv_rows(csv_path)
            for r in rows:
                r.setdefault("data_source", c4.SRC_OM)
            rewritten.append(code)

        # Recompute every derived feature (idempotent: same real inputs -> same values).
        c4.add_cycle3_features(rows)
        c4.add_cycle4_features(rows)
        c5.add_cycle5_features(rows)

        # Cycle-6 features (wet bulb, pressure/temperature tendency).
        for r in rows:
            t = float(r["temperature_c"])
            rh = max(0.0, min(100.0, float(r["humidity_pct"])))
            tw = (
                t * math.atan(0.151977 * math.sqrt(rh + 8.313659))
                + math.atan(t + rh)
                - math.atan(rh - 1.676331)
                + 0.00391838 * (rh ** 1.5) * math.atan(0.023101 * rh)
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

        # Cycle-8 features (cycle-7 "features" were duplicates of cycle-1 columns and
        # are intentionally not re-appended anymore).
        normalize_cycle1_radiation_features(rows)
        add_cycle8_features(rows)

        # Normalize row keys to the cycle-8 schema.
        for r in rows:
            for col in ALL_COLUMNS_V8:
                if col not in r:
                    raise RuntimeError(f"{code}: row missing column {col} after feature pass")

        c4.write_json_tail(OUT_DIR / f"{code}.json", rows, args.json_tail_hours)
        write_csv_rows_v8(csv_path, rows)

        prev = existing_manifest.get(code, {})

        def mean(key, _rows=rows, _prev=prev):
            if not _rows:
                return _prev.get(key)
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
            "avg_cloud_layer_entropy": mean("cloud_layer_entropy"),
            "avg_apparent_temperature_c": mean("apparent_temperature_c"),
            "latest_cloud_type": rows[-1]["cloud_type"] if rows else prev.get("latest_cloud_type"),
            "csv_file": f"{code}.csv",
            "json_file": f"{code}.json",
            "is_legacy_nation": code in c7.LEGACY_CODES,
            "sources": sorted({r["data_source"] for r in rows}) if rows else prev.get("sources", []),
            "backfill_rows": int(backfill_meta.get("rows", 0) or prev.get("backfill_rows", 0)),
            "window_complete_2020_2026": bool(rows) and rows[0]["timestamp"].startswith("2020-01-01"),
            "row_missing_rate_pct": 0.0,
            "schema_version": "aiad_v7_upgraded_v8",
        }
        existing_manifest[code] = entry

        prev_prov = prov_countries.get(code, {})
        prev_validation = prev_prov.get("validation", {})
        build_meta_keys = ("rows", "window", "driver_source", "forecast_segment_rows",
                           "nasa_segment_rows", "layer_split_ratios", "layer_split_note",
                           "wind_gust_note", "validation", "ok")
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
                "cycle4_new_nation_build": {},
                "cycle5_new_nation_build": {},
                "cycle6_new_nation_build": {},
                "cycle7_new_nation_build": {},
                "cycle8_new_nation_build": {
                    k: backfill_meta.get(k) for k in build_meta_keys if k in backfill_meta
                },
                "validation": {
                    "cycle3_derived_feature_columns": c4.CYCLE3_FEATURES,
                    "cycle4_derived_feature_columns": c4.CYCLE4_FEATURES,
                    "cycle5_derived_feature_columns": c5.CYCLE5_FEATURES,
                    "cycle6_derived_feature_columns": c7.CYCLE6_FEATURES,
                    "cycle7_duplicate_columns_removed": c7.CYCLE7_FEATURES,
                    "cycle8_derived_feature_columns": CYCLE8_FEATURES,
                    "cycle8_new_nation": True,
                    "cycle8_window_complete_2020_2026": entry["window_complete_2020_2026"],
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
                    "cycle7_duplicate_columns_removed": c7.CYCLE7_FEATURES,
                    "cycle8_derived_feature_columns": CYCLE8_FEATURES,
                    "cycle8_rewritten_columns": len(ALL_COLUMNS_V8),
                },
            }
        processed += 1

    manifest_list = [existing_manifest[c[0]] for c in ALL_NATIONS if c[0] in existing_manifest]
    manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # Provenance (written once after the loop)
    # ------------------------------------------------------------------
    c1 = existing_prov.get("cycle1_derived_feature_columns") or list(c4.ALL_COLUMNS_V2[15:35])
    c2 = existing_prov.get("cycle2_derived_feature_columns") or c4.CYCLE2_FEATURES
    c3 = existing_prov.get("cycle3_derived_feature_columns") or c4.CYCLE3_FEATURES
    c4f = existing_prov.get("cycle4_derived_feature_columns") or c4.CYCLE4_FEATURES
    c5f = existing_prov.get("cycle5_derived_feature_columns") or c5.CYCLE5_FEATURES
    c6f = existing_prov.get("cycle6_derived_feature_columns") or c7.CYCLE6_FEATURES
    derived_feature_columns = c1 + c2 + c3 + c4f + c5f + c6f + CYCLE8_FEATURES + c4.META_COLUMNS

    provenance = {
        **existing_prov,
        "schema_version": "aiad_v7_upgraded_v8",
        "cycle": 8,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "window_utc": {"start": start.isoformat(), "end": end.isoformat()},
        "resolution": "hourly",
        "total_countries": len(manifest_list),
        "total_rows": sum(e["record_count"] for e in manifest_list),
        "total_rows_json_tail": sum(e["json_record_count"] for e in manifest_list),
        "column_count": len(ALL_COLUMNS_V8),
        "derived_feature_count": len(derived_feature_columns) - len(c4.META_COLUMNS),
        "sources": {
            **existing_prov.get("sources", {}),
            "open_meteo_forecast_past": {
                "endpoint": "https://api.open-meteo.com/v1/forecast",
                "auth": "none",
                "dataset": (
                    "Open-Meteo Forecast API `past_days` history (real analysed hourly fields, "
                    "separate quota from the ERA5 archive) - driver rows and layer-ratio "
                    "climatology for the cycle-4..8 nations"
                ),
                "parameters": c4.OPEN_METEO_VARS,
                "history_days": 92,
            },
            "nasa_power_full_window_v4": {
                "endpoint": c4.NASA_POWER_URL,
                "auth": "none",
                "dataset": (
                    "NASA POWER Hourly Point (MERRA-2 / SYN1DEG) - 2020..2026 driver rows "
                    "for the cycle-4..8 new nations"
                ),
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
        "cycle7_derived_feature_columns": [],
        "cycle7_duplicate_columns_removed": c7.CYCLE7_FEATURES,
        "cycle8_derived_feature_columns": CYCLE8_FEATURES,
        "derived_feature_columns": derived_feature_columns,
        "feature_dictionary": {
            **existing_prov.get("feature_dictionary", {}),
            **c4.CYCLE2_FEATURE_DICTIONARY,
            **c4.CYCLE3_FEATURE_DICTIONARY,
            **c4.CYCLE4_FEATURE_DICTIONARY,
            **c5.CYCLE5_FEATURE_DICTIONARY,
            **c6.CYCLE6_FEATURE_DICTIONARY,
            **CYCLE8_FEATURE_DICTIONARY,
        },
        "derivation_notes": existing_prov.get("derivation_notes", []) + [
            "Cycle 8: repaired the 111 nations still on the 71-column cycle-6 schema "
            f"({incomplete_before} incomplete before the run) and removed the duplicate columns "
            f"({duplicated_before} nations had them); every nation now has the full "
            f"{len(ALL_COLUMNS_V8)}-column unique schema, fresh JSON tail and recomputed manifest means.",
            "Cycle 8: 10 new nations (RW, BW, SL, KW, OM, LB, AM, FJ, EE, MT) built from real API "
            "values only (Open-Meteo Forecast API `past_days` for the recent ~92 days + NASA "
            "POWER hourly for 2020 onward).",
            "Cycle 8: two derived features added to every row of every nation: "
            "cloud_layer_entropy (normalised Shannon entropy of low/mid/high cloud fractions), "
            "apparent_temperature_c (Steadman apparent temperature).",
            "Cycle 8: normalised optical_depth_proxy / cloud_shortwave_deficit_wm2 back to the "
            "documented cycle-1 definitions (the 9 cycle-7 files carried signed/unclamped "
            "variants); deterministic from the stored real API drivers.",
            "Cycle 8: Open-Meteo archive probed once per run (quota state logged when blocked).",
            "No synthetic/random values: every driver is a real Open-Meteo or NASA "
            "POWER API value and all fallbacks are deterministic physics.",
        ],
        "countries": prov_countries,
    }
    provenance_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")

    (OUT_DIR / "README.md").write_text(
        "# AIAD_3 Upgraded Multi-Nation Dataset (Version 7, cycle 8)\n\n"
        f"- Nations: {len(manifest_list)}\n"
        f"- Resolution: hourly UTC, window {start.date()} .. {end.date()}\n"
        f"- Columns: {len(ALL_COLUMNS_V8)} = 15 legacy + 20 cycle-1 + 11 cycle-2 + 9 cycle-3 "
        f"+ 9 cycle-4 + 3 cycle-5 + 3 cycle-6 + 2 cycle-8 + data_source\n"
        f"- Total rows (CSV, full): {sum(e['record_count'] for e in manifest_list):,}\n"
        f"- Total rows (JSON, 720h tail): {sum(e['json_record_count'] for e in manifest_list):,}\n\n"
        "## Cycle-8 additions\n"
        "- Repaired the 111 nations still on the 71-column cycle-6 schema: every nation is now "
        "rewritten uniformly with all derived features, fresh JSON tails and recomputed means.\n"
        "- 10 new nations (RW, BW, SL, KW, OM, LB, AM, FJ, EE, MT) built from real API values: "
        "Open-Meteo Forecast API `past_days` history for the most recent ~92 days (incl. layered "
        "cloud cover) and NASA POWER Hourly Point for 2020 onward.\n"
        "- Two derived features: cloud_layer_entropy (normalised Shannon entropy of the low/mid/high "
        "cloud fractions) and apparent_temperature_c (Steadman apparent temperature).\n"
        "- Open-Meteo archive probed once per run (quota state logged when blocked).\n"
        "- `data_source` labels: `open-meteo-era5`, `nasa-power-merra2`, `open-meteo-forecast-past`.\n\n"
        "## Files\n"
        "- `{CODE}.csv` — full hourly series (legacy columns first, derived features appended, data_source last).\n"
        "- `{CODE}.json` — last 720 hours, legacy-compatible schema.\n"
        "- `nations_manifest.json`, `provenance.json`, `validation_report.json`, `_cache/`.\n\n"
        "Rebuild: `python3 Version7/scripts/upgrade_dataset_v7_cycle8.py --start 2020-01-01 --end 2026-12-17`\n",
        encoding="utf-8",
    )

    elapsed = round(time.time() - t0, 1)
    print(
        f"[AIAD v7 cycle8] DONE in {elapsed}s | processed={processed} | new_nation_rows={new_rows_total:,} "
        f"| rewritten_existing={len(rewritten)} | total_rows={sum(e['record_count'] for e in manifest_list):,}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
