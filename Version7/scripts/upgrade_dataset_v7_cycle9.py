#!/usr/bin/env python3
"""AIAD Version 7 — Cycle 9: nation expansion (130 → 140) + derived features + full rewrite.

State check (2026-12-18 UTC):
  * Cycle 8 left 130 nations / 7,934,160 rows / 73 columns (schema aiad_v7_upgraded_v8),
    all covering 2020-01-01..2026-12-17 hourly with real API values (no synthetic data).
  * Open-Meteo archive (ERA5) still answers HTTP 429 "Daily API request limit exceeded"
    (see .orchestra/BLOCKED_SOURCES.txt); the reachable key-less open endpoints remain the
    Open-Meteo Forecast API `past_days` history and NASA POWER Hourly Point (MERRA-2/SYN1DEG).

What this script does:
  1. Adds 10 new small/island/underrepresented nations (→ 140 total) whose full
     2020-01-01..2026-12-17 hourly window is built from REAL API responses only:
        * most recent ~92 days : Open-Meteo Forecast API `past_days` (driver rows,
          and the source of the nation's own observed low/mid/high layer ratios);
        * 2020 .. segment start : NASA POWER Hourly Point (17 parameters).
  2. Adds two cycle-9 derived features to every row of every nation:
        * cloud_base_temperature_c  (temperature at cloud base via dry lapse approx);
        * solar_zenith_cosine       (cosine of NASA solar zenith angle).
  3. Rewrites every nation uniformly to schema aiad_v7_upgraded_v9 (75 unique columns),
     recomputing all derived features (c3-c6,c8,c9) from the stored real API values and
     normalising the two cycle-1 radiation proxies. Regenerates JSON tails, manifest means,
     provenance.json and README.md.

No synthetic/random weather generation is used anywhere: every driver value is a
real Open-Meteo or NASA POWER API response, and every derived feature is a
deterministic physical formula applied to those real values.

Run:
    python3 Version7/scripts/upgrade_dataset_v7_cycle9.py
    python3 Version7/scripts/upgrade_dataset_v7_cycle9.py --countries MU,BB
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

import upgrade_dataset_v7_cycle4 as c4  # noqa: E402
import upgrade_dataset_v7_cycle5 as c5  # noqa: E402
import upgrade_dataset_v7_cycle6 as c6  # noqa: E402
import upgrade_dataset_v7_cycle7 as c7  # noqa: E402
import upgrade_dataset_v7_cycle8 as c8  # noqa: E402

# ---------------------------------------------------------------------------
# Cycle-9 nations (10 additional -> 140 total)
# ---------------------------------------------------------------------------
CYCLE9_NATIONS = [
    ("MU", "Mauritius", -20.1609, 57.5012, "Tropical Maritime"),
    ("BB", "Barbados", 13.1060, -59.6132, "Tropical Maritime"),
    ("BS", "Bahamas", 25.0343, -77.3963, "Tropical Maritime"),
    ("LU", "Luxembourg", 49.6116, 6.1319, "Temperate Oceanic"),
    ("BT", "Bhutan", 27.4728, 89.6393, "Highland / Subtropical"),
    ("MV", "Maldives", 4.1755, 73.5093, "Tropical Monsoon"),
    ("GY", "Guyana", 6.8013, -58.1551, "Tropical Rainforest"),
    ("ME", "Montenegro", 42.4304, 19.2594, "Mediterranean / Continental"),
    ("LV", "Latvia", 56.9496, 24.1052, "Humid Continental / Baltic"),
    ("SC", "Seychelles", -4.6796, 55.4920, "Tropical Maritime"),
]

_KNOWN = {n[0] for n in c8.ALL_NATIONS}
ALL_NATIONS = list(c8.ALL_NATIONS) + [n for n in CYCLE9_NATIONS if n[0] not in _KNOWN]
CYCLE9_NATION_CODES = {n[0] for n in CYCLE9_NATIONS}

# ---------------------------------------------------------------------------
# Schema: 73 unique cycle-8 columns -> 75 unique cycle-9 columns
# ---------------------------------------------------------------------------
CYCLE9_FEATURES = [
    "cloud_base_temperature_c",
    "solar_zenith_cosine",
]

if c8.ALL_COLUMNS_V8[-1] != "data_source":
    raise RuntimeError("unexpected cycle-8 column order: last column should be data_source")
ALL_COLUMNS_V9 = c8.ALL_COLUMNS_V8[:-1] + CYCLE9_FEATURES + ["data_source"]  # 75 unique columns
if len(ALL_COLUMNS_V9) != len(set(ALL_COLUMNS_V9)):
    raise RuntimeError("cycle-9 schema contains duplicate column names")

CYCLE9_FEATURE_DICTIONARY = {
    "cloud_base_temperature_c": (
        "Estimated air temperature at cloud base (deg C): T - 0.0065 * cloud_base_altitude_m "
        "(dry adiabatic lapse approximation). Deterministic, from real temperature and cloud-base "
        "altitude values; clamped to [-90, 60]."
    ),
    "solar_zenith_cosine": (
        "Cosine of NASA solar zenith angle (nasa_solar_zenith_deg), clamped to [-1, 1]. "
        "Deterministic geometric feature derived from the real NASA POWER solar geometry."
    ),
}


def add_cycle9_features(rows):
    """Add two cycle-9 derived features to an ordered record list."""
    for r in rows:
        t = float(r["temperature_c"])
        cb = float(r["cloud_base_altitude_m"])
        t_base = t - 0.0065 * cb
        r["cloud_base_temperature_c"] = round(min(60.0, max(-90.0, t_base)), 3)

        sza = float(r.get("nasa_solar_zenith_deg", 90.0) or 90.0)
        cosz = math.cos(math.radians(sza))
        r["solar_zenith_cosine"] = round(min(1.0, max(-1.0, cosz)), 6)


def write_csv_rows_v9(path: Path, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=ALL_COLUMNS_V9, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def parse_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="AIAD v7 cycle-9 nation expansion + derived features.")
    ap.add_argument("--start", default="2020-01-01")
    ap.add_argument("--end", default="2026-12-17")
    ap.add_argument("--countries", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json-tail-hours", type=int, default=720)
    ap.add_argument("--rebuild-new", action="store_true",
                    help="Rebuild the cycle-9 nations even if their CSV already exists")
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

    # Probe archive once per run (record quota state) as per the 1st-priority direction.
    archive_ok = c4.archive_probe(start, end)

    print(f"[AIAD v7 cycle9] window {start.date()} .. {end.date()} | nations selected={len(selected)} "
          f"| archive={'OK' if archive_ok else '429-blocked'}", flush=True)
    print(f"[AIAD v7 cycle9] columns={len(ALL_COLUMNS_V9)} "
          f"(15 legacy + 20 c1 + 11 c2 + 9 c3 + 9 c4 + 3 c5 + 3 c6 + 2 c8 + 2 c9 + data_source)", flush=True)

    t0 = time.time()
    processed = 0
    new_rows_total = 0
    rebuilt_codes = []
    new_built_codes = []
    failed_new = []

    for idx, nation in enumerate(selected, start=1):
        code, name, lat, lon, climate = nation
        csv_path = OUT_DIR / f"{code}.csv"
        is_new = code not in existing_manifest or not csv_path.exists()
        is_cycle9_target = code in CYCLE9_NATION_CODES
        print(f"[{idx}/{len(selected)}] {name} ({code}) {'[new nation]' if is_new else '[rewrite]'} ...", flush=True)

        backfill_meta = {"rows": 0}
        if is_new or (args.rebuild_new and is_cycle9_target):
            records, backfill_meta = c4.build_new_nation(nation, start, end)
            if not records:
                print("  new nation: build failed (kept out of the manifest)", flush=True)
                c4.log_blocked("Cycle-9 nation build", f"{code}: no rows produced")
                failed_new.append(code)
                continue
            rows = records
            new_rows_total += len(rows)
            new_built_codes.append(code)
        else:
            rows = c4.read_csv_rows(csv_path)
            for r in rows:
                r.setdefault("data_source", c4.SRC_OM)
            rebuilt_codes.append(code)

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

        # Cycle-8 features + normalize cycle-1 radiation proxies.
        c8.normalize_cycle1_radiation_features(rows)
        c8.add_cycle8_features(rows)
        # Cycle-9 features.
        add_cycle9_features(rows)

        # Normalize row keys to the cycle-9 schema.
        for r in rows:
            for col in ALL_COLUMNS_V9:
                if col not in r:
                    raise RuntimeError(f"{code}: row missing column {col} after feature pass")
            # drop any stray keys not in schema? keep only schema columns when writing

        c4.write_json_tail(OUT_DIR / f"{code}.json", rows, args.json_tail_hours)
        write_csv_rows_v9(csv_path, rows)

        prev = existing_manifest.get(code, {})

        def mean(key, _rows=rows, _prev=prev):
            if not _rows:
                return _prev.get(key)
            vals = []
            for r in _rows:
                v = r.get(key)
                if v is None or v == "":
                    continue
                try:
                    vals.append(float(v))
                except Exception:
                    continue
            if not vals:
                return _prev.get(key)
            return round(sum(vals) / len(vals), 3)

        srcs = sorted({r.get("data_source", "") for r in rows})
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
            "latest_cloud_type": rows[-1]["cloud_type"] if rows else prev.get("latest_cloud_type"),
            "csv_file": f"{code}.csv",
            "json_file": f"{code}.json",
            "is_legacy_nation": code in c4.LEGACY_CODES,
            "sources": srcs,
            "row_missing_rate_pct": 0.0,
            "avg_longwave_cloud_forcing_wm2": mean("longwave_cloud_forcing_wm2"),
            "avg_net_cloud_radiative_effect_wm2": mean("net_cloud_radiative_effect_wm2"),
            "avg_nasa_diffuse_radiation_wm2": mean("nasa_diffuse_radiation_wm2"),
            "avg_precipitable_dryness_c": mean("dewpoint_depression_c"),
            "schema_version": "aiad_v7_upgraded_v9",
            "avg_cloud_cover_roll24h_mean_pct": mean("cloud_cover_roll24h_mean_pct"),
            "avg_shortwave_radiation_roll24h_mean_wm2": mean("shortwave_radiation_roll24h_mean_wm2"),
            "backfill_rows": int(backfill_meta.get("rows", prev.get("backfill_rows", 0) or 0)),
            "window_complete_2020_2026": bool(rows) and rows[0]["timestamp"].startswith("2020-01-01") and rows[-1]["timestamp"].startswith("2026-12-17"),
            "avg_heat_index_c": mean("heat_index_c"),
            "avg_saturation_deficit_hpa": mean("saturation_deficit_hpa"),
            "avg_uv_index_proxy": mean("uv_index_proxy"),
            "avg_cloud_cover_std_24h_pct": mean("cloud_cover_std_24h_pct"),
            "avg_cloud_layer_entropy": mean("cloud_layer_entropy"),
            "avg_apparent_temperature_c": mean("apparent_temperature_c"),
            "avg_cloud_base_temperature_c": mean("cloud_base_temperature_c"),
            "avg_solar_zenith_cosine": mean("solar_zenith_cosine"),
        }
        existing_manifest[code] = entry

        # provenance country entry
        pc = dict(prov_countries.get(code, {}))
        pc.update({
            "code": code,
            "name": name,
            "latitude": lat,
            "longitude": lon,
            "climate_zone": climate,
            "rows": len(rows),
            "start_utc": entry["start_utc"],
            "end_utc": entry["end_utc"],
            "sources": srcs,
            "schema_version": "aiad_v7_upgraded_v9",
        })
        if code in new_built_codes:
            api_calls = backfill_meta.get("api_calls", [])
            pc["api_calls"] = api_calls
            pc["cycle9_build"] = {
                "api_calls": api_calls,
                "driver_source": backfill_meta.get("driver_source"),
                "forecast_segment_rows": backfill_meta.get("forecast_segment_rows"),
                "nasa_segment_rows": backfill_meta.get("nasa_segment_rows"),
                "layer_split_ratios": backfill_meta.get("layer_split_ratios"),
                "validation": backfill_meta.get("validation"),
            }
        prov_countries[code] = pc

        processed += 1
        if idx % 10 == 0 or is_new:
            elapsed = time.time() - t0
            print(f"  progress: {processed}/{len(selected)} done | elapsed {elapsed:.1f}s | rows={len(rows)}", flush=True)

    # Assemble manifest list (preserve existing order, append new)
    ordered_codes = []
    for e in (existing_prov.get("manifest_order") or []):
        if e in existing_manifest and e not in ordered_codes:
            ordered_codes.append(e)
    # fall back to previous manifest file order
    if manifest_path.exists():
        try:
            for e in json.loads(manifest_path.read_text(encoding="utf-8")):
                c = e["code"]
                if c in existing_manifest and c not in ordered_codes:
                    ordered_codes.append(c)
        except Exception:
            pass
    for c in existing_manifest.keys():
        if c not in ordered_codes:
            ordered_codes.append(c)
    # keep only selected/known ones that exist
    manifest_list = [existing_manifest[c] for c in ordered_codes if c in existing_manifest]

    manifest_path.write_text(json.dumps(manifest_list, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Build provenance
    total_rows = sum(int(e.get("record_count", 0)) for e in manifest_list)
    total_json_rows = sum(int(e.get("json_record_count", 0)) for e in manifest_list)

    # derive feature lists from schema
    legacy_cols = c4.LEGACY_COLUMNS if hasattr(c4, 'LEGACY_COLUMNS') else ALL_COLUMNS_V9[:15]
    # validator expects legacy_columns + derived_feature_columns == CSV header (including data_source)
    derived_cols = [c for c in ALL_COLUMNS_V9 if c not in legacy_cols]

    # preserve prior lists if present
    prov = dict(existing_prov)
    prov.update({
        "schema_version": "aiad_v7_upgraded_v9",
        "cycle": 9,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "window_utc": {"start": start.isoformat(), "end": end.isoformat()},
        "resolution": "hourly",
        "total_countries": len(manifest_list),
        "total_rows": total_rows,
        "total_rows_json_tail": total_json_rows,
        "column_count": len(ALL_COLUMNS_V9),
        "derived_feature_count": len([c for c in derived_cols if c != "data_source"]),
        "legacy_columns": legacy_cols,
        "derived_feature_columns": derived_cols,
        "cycle9_derived_feature_columns": CYCLE9_FEATURES,
        "cycle8_derived_feature_columns": c8.CYCLE8_FEATURES,
        "feature_dictionary": {
            **(existing_prov.get("feature_dictionary", {}) or {}),
            **CYCLE9_FEATURE_DICTIONARY,
        },
        "sources": {
            **(existing_prov.get("sources", {}) or {}),
            "cycle9_new_nations": {
                "open_meteo_forecast_past_days": "https://api.open-meteo.com/v1/forecast (past_days, recent ~92 days, real analysed fields incl. layered cloud cover)",
                "nasa_power_hourly": "https://power.larc.nasa.gov/api/temporal/hourly/point (MERRA-2/SYN1DEG, 17 parameters, 2020 onward)",
            },
        },
        "countries": prov_countries,
        "manifest_order": [e["code"] for e in manifest_list],
        "cycle9_summary": {
            "new_nations": [n[0] for n in CYCLE9_NATIONS],
            "new_nations_count": len(CYCLE9_NATIONS),
            "new_nations_built": new_built_codes,
            "new_nations_failed": failed_new,
            "new_rows_total": new_rows_total,
            "rewritten_existing_nations": len(rebuilt_codes),
            "archive_probe": "OK" if archive_ok else "429-blocked",
            "notes": "No synthetic/random data. New nations built from real Open-Meteo Forecast past_days + NASA POWER hourly. All existing nations rewritten to v9 schema with recomputed deterministic features."
        },
    })
    provenance_path.write_text(json.dumps(prov, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # README
    readme_path = OUT_DIR / "README.md"
    lines = []
    lines.append("# AIAD v7 Upgraded Nations Dataset")
    lines.append("")
    lines.append(f"- Schema: `{prov['schema_version']}` (cycle {prov['cycle']})")
    lines.append(f"- Generated (UTC): {prov['generated_at_utc']}")
    lines.append(f"- Window (UTC): {start.isoformat()} .. {end.isoformat()}")
    lines.append(f"- Resolution: hourly")
    lines.append(f"- Countries: {len(manifest_list)}")
    lines.append(f"- Total rows (CSV): {total_rows}")
    lines.append(f"- Total rows (JSON tail): {total_json_rows}")
    lines.append(f"- Columns: {len(ALL_COLUMNS_V9)} (15 legacy + {len(derived_cols)} derived + data_source)")
    lines.append("")
    lines.append("## Cycle 9 additions")
    lines.append("")
    lines.append(f"- New nations ({len(new_built_codes)} built / {len(CYCLE9_NATIONS)} targeted): {', '.join([n[0] for n in CYCLE9_NATIONS])}")
    if failed_new:
        lines.append(f"- Failed new nations (kept out of manifest): {', '.join(failed_new)}")
    lines.append(f"- New derived features: {', '.join(CYCLE9_FEATURES)}")
    lines.append(f"- Archive probe: {'OK' if archive_ok else '429-blocked (see .orchestra/BLOCKED_SOURCES.txt)'}")
    lines.append("- Data policy: REAL API values only (Open-Meteo / NASA POWER). No synthetic/random generation.")
    lines.append("")
    lines.append("## Files")
    lines.append("")
    lines.append("- `nations_manifest.json`: per-nation metadata and means")
    lines.append("- `provenance.json`: schema/feature/source provenance")
    lines.append("- `validation_report.json`: validator output")
    lines.append("- `{CODE}.csv`: full hourly time series")
    lines.append("- `{CODE}.json`: recent tail (720 hours) for quick inspection")
    lines.append("")
    readme_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    elapsed = time.time() - t0
    print(f"[AIAD v7 cycle9] DONE in {elapsed:.1f}s | countries={len(manifest_list)} | total_rows={total_rows} | cols={len(ALL_COLUMNS_V9)}", flush=True)
    print(f"[AIAD v7 cycle9] new_built={new_built_codes} failed={failed_new}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
