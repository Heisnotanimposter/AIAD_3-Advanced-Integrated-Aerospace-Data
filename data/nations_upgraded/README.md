# AIAD_3 Upgraded Multi-Nation Dataset (Version 7, cycle 6)

- Nations: 112
- Resolution: hourly UTC, window 2020-01-01 .. 2026-12-17
- Columns: 71 = 15 legacy + 20 cycle-1 + 11 cycle-2 + 9 cycle-3 + 9 cycle-4 + 3 cycle-5 + 3 cycle-6 + data_source
- Total rows (CSV, full): 6,835,584
- Total rows (JSON, 720h tail): 80,640

## Cycle-6 additions
- 12 new nations (AZ, BG, BH, CY, DO, GT, HN, JM, KG, LA, PA, PY) built from real API values: Open-Meteo Forecast API `past_days` history for the most recent ~92 days (incl. layered cloud cover) and NASA POWER Hourly Point for 2020 onward.
- Three derived features: wet_bulb_temperature_c (Stull 2011), pressure_tendency_1h_hpa, temperature_tendency_1h_c.
- Open-Meteo archive probed once per run (quota state logged when blocked).
- `data_source` labels: `open-meteo-era5`, `nasa-power-merra2`, `open-meteo-forecast-past`.

## Files
- `{CODE}.csv` — full hourly series (legacy columns first, derived features appended, data_source last).
- `{CODE}.json` — last 720 hours, legacy-compatible schema.
- `nations_manifest.json`, `provenance.json`, `validation_report.json`, `_cache/`.

Rebuild: `python3 Version7/scripts/upgrade_dataset_v7_cycle6.py --start 2020-01-01 --end 2026-12-17`
