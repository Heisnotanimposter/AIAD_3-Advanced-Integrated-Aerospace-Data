# AIAD v7 Upgraded Nations Dataset

- Schema: `aiad_v7_upgraded_v9` (cycle 9)
- Generated (UTC): 2026-12-17T23:19:46.570709+00:00
- Window (UTC): 2020-01-01T00:00:00+00:00 .. 2026-12-17T23:00:00+00:00
- Resolution: hourly
- Countries: 140
- Total rows (CSV): 8544480
- Total rows (JSON tail): 100800
- Columns: 75 (15 legacy + 59 derived + data_source)

## Cycle 9 additions

- New nations (10 built / 10 targeted): MU, BB, BS, LU, BT, MV, GY, ME, LV, SC
- New derived features: cloud_base_temperature_c, solar_zenith_cosine
- Archive probe: 429-blocked (see .orchestra/BLOCKED_SOURCES.txt)
- Data policy: REAL API values only (Open-Meteo / NASA POWER). No synthetic/random generation.

## Files

- `nations_manifest.json`: per-nation metadata and means
- `provenance.json`: schema/feature/source provenance
- `validation_report.json`: validator output
- `{CODE}.csv`: full hourly time series
- `{CODE}.json`: recent tail (720 hours) for quick inspection

