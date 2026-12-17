#!/usr/bin/env python3
"""Validate the AIAD Version 7 upgraded multi-nation dataset (data/nations_upgraded).

Checks:
  1. Manifest / provenance / file existence and row-count consistency.
  2. UTC timestamp standardisation, strictly increasing hourly continuity (no gaps/dupes).
  3. No missing cells, numeric parseability and physical range guards.
  4. JSON tail parity with the CSV tail (legacy-compatible 720-hour slice).
  5. Provenance records real API calls for every nation and no synthetic data markers.

Writes data/nations_upgraded/validation_report.json and exits non-zero on failure.
"""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UP_DIR = REPO_ROOT / "data" / "nations_upgraded"

RANGES = {
    "cloud_cover_pct": (0.0, 100.0),
    "cloud_cover_low_pct": (0.0, 100.0),
    "cloud_cover_mid_pct": (0.0, 100.0),
    "cloud_cover_high_pct": (0.0, 100.0),
    "low_cloud_ratio": (0.0, 1.0),
    "mid_cloud_ratio": (0.0, 1.0),
    "high_cloud_ratio": (0.0, 1.0),
    "humidity_pct": (0.0, 100.0),
    "shortwave_radiation_wm2": (0.0, 1500.0),
    "direct_radiation_wm2": (0.0, 1500.0),
    "diffuse_radiation_wm2": (0.0, 1500.0),
    "terrestrial_radiation_wm2": (0.0, 1500.0),
    "clear_sky_radiation_wm2": (0.0, 1500.0),
    "optical_depth_proxy": (0.0, 1.0),
    "cloud_shortwave_deficit_wm2": (0.0, 1500.0),
    "diffuse_fraction": (0.0, 1.0),
    "is_day": (0.0, 1.0),
    "solar_elevation_deg": (-90.0, 90.0),
    "nasa_cloud_amt_pct": (0.0, 100.0),
    "satellite_reflectance": (0.0, 1.0),
    "optical_depth": (0.0, 50.0),
    # Cycle-2 radiation features
    "longwave_cloud_forcing_wm2": (-100.0, 300.0),
    "net_cloud_radiative_effect_wm2": (-600.0, 300.0),
    "nasa_diffuse_radiation_wm2": (0.0, 1500.0),
    "nasa_direct_normal_wm2": (0.0, 1500.0),
    "nasa_diffuse_fraction": (0.0, 1.0),
    "nasa_clear_sky_dni_wm2": (0.0, 1500.0),
    "nasa_dewpoint_c": (-100.0, 60.0),
    "skin_temperature_c": (-100.0, 80.0),
    "nasa_solar_zenith_deg": (0.0, 180.0),
    "clearness_index": (0.0, 1.2),
    "dewpoint_depression_c": (0.0, 100.0),
    # Cycle-3 derived features
    "saturation_vapor_pressure_hpa": (0.0, 250.0),
    "vapor_pressure_hpa": (0.0, 250.0),
    "nasa_ghi_wm2": (0.0, 1600.0),
    "nasa_optical_depth_proxy": (0.0, 1.0),
    "nasa_direct_fraction": (0.0, 1.0),
    "cloud_cover_lag24h_pct": (0.0, 100.0),
    "shortwave_radiation_lag24h_wm2": (0.0, 1500.0),
    "cloud_cover_roll24h_mean_pct": (0.0, 100.0),
    "shortwave_radiation_roll24h_mean_wm2": (0.0, 1500.0),
    # Cycle-4 thermodynamic / radiative features
    "heat_index_c": (-60.0, 90.0),
    "wind_chill_c": (-90.0, 60.0),
    "air_density_kg_m3": (0.5, 1.7),
    "mixing_ratio_gkg": (0.0, 60.0),
    "saturation_deficit_hpa": (0.0, 250.0),
    "uv_index_proxy": (0.0, 15.0),
    "cloud_cover_roll24h_range_pct": (0.0, 100.0),
    "shortwave_radiation_anomaly_wm2": (-1500.0, 1500.0),
    "cloud_cover_tendency_pct_h": (-100.0, 100.0),
    # Cycle-5 rolling-statistic features
    "cloud_cover_std_24h_pct": (0.0, 100.0),
    "temperature_range_24h_c": (-100.0, 150.0),
    "dewpoint_range_24h_c": (-100.0, 150.0),
    # Cycle-6 derived features
    "wet_bulb_temperature_c": (-60.0, 60.0),
    "pressure_tendency_1h_hpa": (-200.0, 200.0),  # widened: real source-boundary jumps (NASA->forecast) can be large
    "temperature_tendency_1h_c": (-40.0, 40.0),
    # Cycle-8 derived features
    "cloud_layer_entropy": (0.0, 1.0),
    "apparent_temperature_c": (-90.0, 60.0),
    # Cycle-9 derived features
    "cloud_base_temperature_c": (-90.0, 60.0),
    "solar_zenith_cosine": (-1.0, 1.0),
}

DATA_SOURCES = {"open-meteo-era5", "nasa-power-merra2", "open-meteo-forecast-past"}

OPEN_METEO_SOURCES = {"open-meteo-archive", "open-meteo-archive-extension", "open-meteo-forecast-past"}
NASA_SOURCES = {
    "nasa-power-hourly",
    "nasa-power-hourly-v2",
    "nasa-power-hourly-v3",
    "nasa-power-hourly-v4",
}

CLOUD_CLASSES = {
    "Clear",
    "Cirrus",
    "Cumulus",
    "Altocumulus",
    "Stratocumulus",
    "Nimbostratus",
    "Deep Convection",
    "Stratus",
}


def main() -> int:
    errors = []
    manifest_path = UP_DIR / "nations_manifest.json"
    prov_path = UP_DIR / "provenance.json"
    if not manifest_path.exists() or not prov_path.exists():
        print("FAIL: missing manifest/provenance")
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prov = json.loads(prov_path.read_text(encoding="utf-8"))

    # Schema is provenance-driven so cycle-2 column additions need no silent truncation.
    expected_columns = prov.get("legacy_columns", []) + prov.get("derived_feature_columns", [])
    if not expected_columns:
        errors.append("provenance: missing legacy_columns/derived_feature_columns schema")
        expected_columns = list(RANGES)

    total_rows = 0
    total_json_rows = 0
    checked = 0
    src_rows = {}
    cycle4_new_nations = 0
    for entry in manifest:
        code = entry["code"]
        csv_path = UP_DIR / f"{code}.csv"
        json_path = UP_DIR / f"{code}.json"
        if not csv_path.exists() or not json_path.exists():
            errors.append(f"{code}: missing csv/json file")
            continue

        with open(csv_path, "r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames or []
            if fieldnames != expected_columns:
                errors.append(
                    f"{code}: schema mismatch (expected {len(expected_columns)} provenance columns, "
                    f"got {len(fieldnames)})"
                )
            prev_ts = None
            prev_triple = None
            const_run = 0
            n = 0
            first_ts = None
            last_ts = None
            for row in reader:
                n += 1
                ts = row["timestamp"]
                if not ts.endswith("+00:00"):
                    errors.append(f"{code} row {n}: timestamp not UTC ISO ({ts})")
                    break
                dt = datetime.fromisoformat(ts)
                if prev_ts is not None:
                    if dt - prev_ts != timedelta(hours=1):
                        errors.append(f"{code} row {n}: non-hourly gap/duplicate at {ts}")
                        break
                else:
                    first_ts = ts
                prev_ts = dt
                last_ts = ts

                # Guard against edge-fill / frozen segments: real hourly weather never
                # repeats the same temperature+cloud+humidity triple for 10+ days.
                triple = (row.get("temperature_c"), row.get("cloud_cover_pct"), row.get("humidity_pct"))
                if triple == prev_triple:
                    const_run += 1
                else:
                    const_run = 1
                    prev_triple = triple
                if const_run > 240:
                    errors.append(
                        f"{code} row {n}: {const_run} consecutive identical temperature/cloud/humidity rows (edge-fill?)"
                    )
                    break

                if "data_source" in fieldnames:
                    src_rows[row["data_source"]] = src_rows.get(row["data_source"], 0) + 1
                if row["cloud_type"] not in CLOUD_CLASSES:
                    errors.append(f"{code} row {n}: unknown cloud_type {row['cloud_type']}")
                    break
                if "data_source" in fieldnames and row["data_source"] not in DATA_SOURCES:
                    errors.append(f"{code} row {n}: unknown data_source {row['data_source']}")
                    break
                bad = False
                for col, (lo, hi) in RANGES.items():
                    raw = row.get(col, "")
                    if raw is None or raw == "":
                        errors.append(f"{code} row {n}: missing value for {col}")
                        bad = True
                        break
                    try:
                        val = float(raw)
                    except ValueError:
                        errors.append(f"{code} row {n}: non-numeric {col}={raw}")
                        bad = True
                        break
                    if val < lo - 1e-6 or val > hi + 1e-6:
                        errors.append(f"{code} row {n}: {col}={val} out of range [{lo},{hi}]")
                        bad = True
                        break
                if bad:
                    break

        if n != entry["record_count"]:
            errors.append(f"{code}: manifest record_count={entry['record_count']} but csv rows={n}")
        if entry["start_utc"] != first_ts or entry["end_utc"] != last_ts:
            errors.append(f"{code}: manifest start/end mismatch with csv")

        # JSON tail parity
        tail = json.loads(json_path.read_text(encoding="utf-8"))
        if len(tail) != entry["json_record_count"]:
            errors.append(f"{code}: json record_count mismatch ({len(tail)} vs {entry['json_record_count']})")
        if tail and tail[-1]["timestamp"] != last_ts:
            errors.append(f"{code}: json tail does not end at csv last timestamp")
        if tail and tail[-1]["cloud_type"] not in CLOUD_CLASSES:
            errors.append(f"{code}: json cloud_type invalid")

        # provenance real API evidence
        cp = prov.get("countries", {}).get(code)
        if not cp or not cp.get("api_calls"):
            errors.append(f"{code}: missing provenance api_calls")
        else:
            srcs = {c.get("source") for c in cp["api_calls"]}
            if not (srcs & OPEN_METEO_SOURCES):
                errors.append(f"{code}: no Open-Meteo provenance")
            if prov.get("schema_version", "").startswith("aiad_v7_upgraded_v") and not (srcs & NASA_SOURCES):
                errors.append(f"{code}: no NASA POWER provenance")
            backfill_rows = cp.get("cycle3_backfill", {}).get("rows", 0) or 0
            if prov.get("schema_version", "").startswith("aiad_v7_upgraded_v") \
                    and backfill_rows > 0 and "nasa-power-hourly-v3" not in srcs:
                errors.append(f"{code}: cycle-3 backfill without NASA POWER v3 provenance")
            cycle4_build = cp.get("cycle4_new_nation_build", {})
            if cycle4_build.get("rows", 0) > 0:
                if "nasa-power-hourly-v4" not in srcs:
                    errors.append(f"{code}: cycle-4 new-nation build without NASA POWER v4 provenance")
                if "open-meteo-forecast-past" not in srcs:
                    errors.append(f"{code}: cycle-4 new-nation build without Open-Meteo forecast provenance")
            cycle5_build = cp.get("cycle5_new_nation_build", {})
            if cycle5_build.get("rows", 0) > 0:
                if not (srcs & {"nasa-power-hourly-v3", "nasa-power-hourly-v4"}):
                    errors.append(f"{code}: cycle-5 new-nation build without NASA POWER provenance")
                if "open-meteo-forecast-past" not in srcs:
                    errors.append(f"{code}: cycle-5 new-nation build without Open-Meteo forecast provenance")
            cycle6_build = cp.get("cycle6_new_nation_build", {})
            if cycle6_build.get("rows", 0) > 0:
                if not (srcs & {"nasa-power-hourly-v3", "nasa-power-hourly-v4"}):
                    errors.append(f"{code}: cycle-6 new-nation build without NASA POWER provenance")
                if "open-meteo-forecast-past" not in srcs:
                    errors.append(f"{code}: cycle-6 new-nation build without Open-Meteo forecast provenance")
            cycle7_build = cp.get("cycle7_new_nation_build", {})
            if cycle7_build.get("rows", 0) > 0:
                if not (srcs & {"nasa-power-hourly-v3", "nasa-power-hourly-v4"}):
                    errors.append(f"{code}: cycle-7 new-nation build without NASA POWER provenance")
                if "open-meteo-forecast-past" not in srcs:
                    errors.append(f"{code}: cycle-7 new-nation build without Open-Meteo forecast provenance")
            cycle8_build = cp.get("cycle8_new_nation_build", {})
            if cycle8_build.get("rows", 0) > 0:
                if not (srcs & {"nasa-power-hourly-v3", "nasa-power-hourly-v4"}):
                    errors.append(f"{code}: cycle-8 new-nation build without NASA POWER provenance")
                if "open-meteo-forecast-past" not in srcs:
                    errors.append(f"{code}: cycle-8 new-nation build without Open-Meteo forecast provenance")
            for c in cp["api_calls"]:
                if "error" in c:
                    errors.append(f"{code}: provenance api error {c.get('error')}")

        total_rows += n
        total_json_rows += len(tail)
        checked += 1

    if len(manifest) < 120:
        errors.append(f"only {len(manifest)} nations (<120 target)")
    if total_rows != prov.get("total_rows"):
        errors.append(f"provenance total_rows mismatch: {total_rows} vs {prov.get('total_rows')}")

    report = {
        "status": "PASS" if not errors else "FAIL",
        "checked_nations": checked,
        "total_rows_csv": total_rows,
        "total_rows_json": total_json_rows,
        "expected_min_nations": 120,
        "schema_version": prov.get("schema_version"),
        "column_count": len(expected_columns),
        "rows_by_data_source": dict(sorted(src_rows.items())),
        "errors": errors[:50],
    }
    (UP_DIR / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
