#!/usr/bin/env python3
"""AIAD Version 7 — Multi-nation open meteorological / satellite-radiation dataset upgrade.

Collects REAL open-API time series (no synthetic/random generation) for 68 nations:

  * Open-Meteo Historical Archive API (ERA5 / ERA5-Land reanalysis, no API key)
      https://archive-api.open-meteo.com/v1/archive
      hourly: temperature_2m, relative_humidity_2m, dew_point_2m, cloud_cover,
              cloud_cover_low, cloud_cover_mid, cloud_cover_high,
              shortwave_radiation, direct_radiation, diffuse_radiation,
              terrestrial_radiation, surface_pressure, wind_speed_10m,
              wind_gusts_10m, precipitation, is_day
  * NASA POWER Hourly Point API (MERRA-2 / SYN1DEG satellite irradiance, no API key)
      https://power.larc.nasa.gov/api/temporal/hourly/point
      parameters: CLRSKY_SFC_SW_DWN (clear-sky shortwave), ALLSKY_SFC_SW_DWN, CLOUD_AMT
      (NASA POWER hourly timestamps are Local Solar Time -> converted to UTC.)

Derived physical features (deterministic, physics-based, zero randomness):
  * optical_depth_proxy        = clip(1 - GHI / clear_sky_GHI, 0, 1)  (radiative attenuation)
  * cloud_shortwave_deficit    = max(0, clear_sky_GHI - GHI)  [W/m^2]
  * diffuse_fraction           = diffuse / max(GHI, eps)
  * low/mid/high_cloud_ratio   = layer cloud cover / (low + mid + high)
  * satellite_reflectance      = broadband albedo proxy 0.06 + 0.86 * cloud_frac * layer_weight
  * optical_depth              = two-stream inverse proxy  -8 * ln(1 - reflectance)
  * cloud_base_altitude_m      = lifting condensation level 125 * (T - Td)
  * cloud_type                 = deterministic rule classifier over layer covers / instability
  * solar_elevation_deg        = astronomical solar elevation from UTC time + lat/lon

Outputs (data/nations_upgraded/):
  * {CODE}.csv         full-resolution hourly series (all legacy columns first, then new features)
  * {CODE}.json        legacy-compatible 720-hour (30-day) tail slice for data/nations parity
  * nations_manifest.json
  * provenance.json    sources, parameters, row counts, missing-rate report, feature dictionary
  * README.md

Raw API responses are cached in data/nations_upgraded/_cache/ (git-ignored) for resumability.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "data" / "nations_upgraded"
CACHE_DIR = OUT_DIR / "_cache"
BLOCKED_SOURCES = REPO_ROOT / ".orchestra" / "BLOCKED_SOURCES.txt"

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"

OPEN_METEO_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "cloud_cover",
    "cloud_cover_low",
    "cloud_cover_mid",
    "cloud_cover_high",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "terrestrial_radiation",
    "surface_pressure",
    "wind_speed_10m",
    "wind_gusts_10m",
    "precipitation",
    "is_day",
]

NASA_POWER_VARS = ["CLRSKY_SFC_SW_DWN", "ALLSKY_SFC_SW_DWN", "CLOUD_AMT"]

LEGACY_COLUMNS = [
    "timestamp",
    "country_code",
    "country_name",
    "latitude",
    "longitude",
    "climate_zone",
    "cloud_cover_pct",
    "cloud_type",
    "satellite_reflectance",
    "optical_depth",
    "humidity_pct",
    "temperature_c",
    "pressure_hpa",
    "wind_speed_ms",
    "cloud_base_altitude_m",
]

FEATURE_COLUMNS = [
    "cloud_cover_low_pct",
    "cloud_cover_mid_pct",
    "cloud_cover_high_pct",
    "low_cloud_ratio",
    "mid_cloud_ratio",
    "high_cloud_ratio",
    "shortwave_radiation_wm2",
    "direct_radiation_wm2",
    "diffuse_radiation_wm2",
    "terrestrial_radiation_wm2",
    "clear_sky_radiation_wm2",
    "optical_depth_proxy",
    "cloud_shortwave_deficit_wm2",
    "diffuse_fraction",
    "dewpoint_c",
    "wind_gust_ms",
    "precipitation_mm",
    "is_day",
    "solar_elevation_deg",
    "nasa_cloud_amt_pct",
]

ALL_COLUMNS = LEGACY_COLUMNS + FEATURE_COLUMNS

FEATURE_DICTIONARY = {
    "cloud_cover_pct": "Total cloud cover (%, Open-Meteo/ERA5). Legacy column, real reanalysis value.",
    "cloud_type": "Deterministic cloud regime class from layer cloud covers, precipitation and temperature.",
    "satellite_reflectance": "Broadband cloud-top albedo proxy 0.06 + 0.86*(cloud_cover/100)*layer_weight.",
    "optical_depth": "Two-stream cloud optical depth proxy -8*ln(1-reflectance).",
    "humidity_pct": "Relative humidity at 2 m (%).",
    "temperature_c": "Air temperature at 2 m (deg C).",
    "pressure_hpa": "Surface pressure (hPa).",
    "wind_speed_ms": "10 m wind speed (m/s, converted from km/h).",
    "cloud_base_altitude_m": "Lifting condensation level 125*(T-Td) m; 0 when Clear.",
    "cloud_cover_low_pct": "Low-level (<3 km) cloud cover (%, ERA5 cloud_cover_low).",
    "cloud_cover_mid_pct": "Mid-level (3-8 km) cloud cover (%, ERA5 cloud_cover_mid).",
    "cloud_cover_high_pct": "High-level (>8 km) cloud cover (%, ERA5 cloud_cover_high).",
    "low_cloud_ratio": "low / (low+mid+high) layer share, 0..1.",
    "mid_cloud_ratio": "mid / (low+mid+high) layer share, 0..1.",
    "high_cloud_ratio": "high / (low+mid+high) layer share, 0..1.",
    "shortwave_radiation_wm2": "Global horizontal shortwave irradiance (W/m^2, Open-Meteo).",
    "direct_radiation_wm2": "Direct horizontal shortwave irradiance (W/m^2).",
    "diffuse_radiation_wm2": "Diffuse horizontal shortwave irradiance (W/m^2).",
    "terrestrial_radiation_wm2": "Extraterrestrial (top-of-atmosphere) shortwave radiation at surface-normal (W/m^2).",
    "clear_sky_radiation_wm2": "NASA POWER CLRSKY_SFC_SW_DWN clear-sky GHI, LST->UTC interpolated (Haurwitz 1946 fallback for the NASA latency tail).",
    "optical_depth_proxy": "1 - GHI/clear_sky_GHI clipped 0..1 during daylight (clear_sky>=20 W/m^2); 0 at night.",
    "cloud_shortwave_deficit_wm2": "max(0, clear_sky_GHI - GHI) radiative shortfall (W/m^2).",
    "diffuse_fraction": "diffuse_radiation / max(shortwave_radiation, 1).",
    "dewpoint_c": "Dew point at 2 m (deg C).",
    "wind_gust_ms": "10 m wind gust speed (m/s, converted from km/h).",
    "precipitation_mm": "Hourly precipitation (mm).",
    "is_day": "1 if daylight (solar elevation > 0), else 0 (API is_day or derived).",
    "solar_elevation_deg": "Astronomical solar elevation (deg) from UTC time, latitude and longitude.",
    "nasa_cloud_amt_pct": "NASA POWER satellite-derived total cloud amount (CLOUD_AMT, %), LST->UTC interpolated; ERA5 cloud cover substituted in NASA latency tail.",
}

# 28 legacy nations (exact coordinates / climate zones from legacy/2026_Version6/scripts/download_nations_dataset.py)
LEGACY_NATIONS = [
    ("KR", "South Korea", 35.9078, 127.7669, "Temperate Monsoon"),
    ("US", "United States", 37.0902, -95.7129, "Continental / Subtropical"),
    ("JP", "Japan", 36.2048, 138.2529, "Maritime / Oceanic"),
    ("CN", "China", 35.8617, 104.1954, "Monsoon / Arid"),
    ("DE", "Germany", 51.1657, 10.4515, "Temperate Oceanic"),
    ("GB", "United Kingdom", 55.3781, -3.4360, "Maritime Temperate"),
    ("FR", "France", 46.2276, 2.2137, "Oceanic / Mediterranean"),
    ("IN", "India", 20.5937, 78.9629, "Tropical Monsoon"),
    ("BR", "Brazil", -14.2350, -51.9253, "Tropical / Equatorial"),
    ("CA", "Canada", 56.1304, -106.3468, "Subarctic / Continental"),
    ("AU", "Australia", -25.2744, 133.7751, "Arid / Subtropical"),
    ("IT", "Italy", 41.8719, 12.5674, "Mediterranean"),
    ("ES", "Spain", 40.4637, -3.7492, "Mediterranean / Semi-arid"),
    ("RU", "Russia", 61.5240, 105.3188, "Subarctic / Humid Continental"),
    ("ZA", "South Africa", -30.5595, 22.9375, "Subtropical / Semi-arid"),
    ("MX", "Mexico", 23.6345, -102.5528, "Tropical / Desert"),
    ("ID", "Indonesia", -0.7893, 113.9213, "Tropical Rainforest"),
    ("NL", "Netherlands", 52.1326, 5.2913, "Oceanic Temperate"),
    ("SA", "Saudi Arabia", 23.8859, 45.0792, "Desert / Hyper-arid"),
    ("TR", "Turkey", 38.9637, 35.2433, "Mediterranean / Continental"),
    ("CH", "Switzerland", 46.8182, 8.2275, "Alpine / Temperate"),
    ("SE", "Sweden", 60.1282, 18.6435, "Subarctic / Boreal"),
    ("AR", "Argentina", -38.4161, -63.6167, "Temperate / Subtropical"),
    ("NO", "Norway", 60.4720, 8.4689, "Subpolar / Maritime"),
    ("SG", "Singapore", 1.3521, 103.8198, "Equatorial Rainforest"),
    ("EG", "Egypt", 26.8206, 30.8025, "Arid Desert"),
    ("AE", "United Arab Emirates", 23.4241, 53.8478, "Subtropical Desert"),
    ("NZ", "New Zealand", -40.9006, 174.8860, "Maritime Temperate"),
]

# 40 additional nations -> 68 total (>= 60 target)
EXTRA_NATIONS = [
    ("PL", "Poland", 51.9194, 19.1451, "Temperate Continental"),
    ("UA", "Ukraine", 48.3794, 31.1656, "Temperate Continental"),
    ("RO", "Romania", 45.9432, 24.9668, "Temperate Continental"),
    ("GR", "Greece", 39.0742, 21.8243, "Mediterranean"),
    ("PT", "Portugal", 39.3999, -8.2245, "Mediterranean / Atlantic"),
    ("IE", "Ireland", 53.4129, -8.2439, "Maritime Temperate"),
    ("BE", "Belgium", 50.5039, 4.4699, "Oceanic Temperate"),
    ("AT", "Austria", 47.5162, 14.5501, "Alpine / Temperate"),
    ("CZ", "Czechia", 49.8175, 15.4730, "Temperate Continental"),
    ("FI", "Finland", 61.9241, 25.7482, "Subarctic / Boreal"),
    ("DK", "Denmark", 56.2639, 9.5018, "Oceanic Temperate"),
    ("IS", "Iceland", 64.9631, -19.0208, "Subpolar Maritime"),
    ("CL", "Chile", -35.6751, -71.5430, "Mediterranean / Temperate"),
    ("CO", "Colombia", 4.5709, -74.2973, "Tropical Equatorial"),
    ("PE", "Peru", -9.1900, -75.0152, "Tropical / Arid Coastal"),
    ("VE", "Venezuela", 6.4238, -66.5897, "Tropical"),
    ("EC", "Ecuador", -1.8312, -78.1834, "Equatorial"),
    ("UY", "Uruguay", -32.5228, -55.7658, "Temperate"),
    ("CR", "Costa Rica", 9.7489, -83.7534, "Tropical Rainforest"),
    ("CU", "Cuba", 21.5218, -79.0158, "Tropical"),
    ("GT", "Guatemala", 15.7835, -90.2308, "Tropical"),
    ("NG", "Nigeria", 9.0820, 8.6753, "Tropical Monsoon"),
    ("KE", "Kenya", -0.0236, 37.9062, "Tropical Highland"),
    ("ET", "Ethiopia", 9.1450, 40.4897, "Tropical Highland"),
    ("GH", "Ghana", 7.9465, -1.0232, "Tropical"),
    ("TZ", "Tanzania", -6.3690, 34.8888, "Tropical"),
    ("MA", "Morocco", 31.7917, -7.0926, "Semi-arid / Mediterranean"),
    ("DZ", "Algeria", 28.0339, 1.6596, "Arid Desert"),
    ("TN", "Tunisia", 33.8869, 9.5375, "Mediterranean / Arid"),
    ("PK", "Pakistan", 30.3753, 69.3451, "Arid / Monsoon"),
    ("BD", "Bangladesh", 23.6850, 90.3563, "Tropical Monsoon"),
    ("VN", "Vietnam", 14.0583, 108.2772, "Tropical Monsoon"),
    ("TH", "Thailand", 15.8700, 100.9925, "Tropical Monsoon"),
    ("MY", "Malaysia", 4.2105, 101.9758, "Equatorial Rainforest"),
    ("PH", "Philippines", 12.8797, 121.7740, "Tropical Maritime"),
    ("IR", "Iran", 32.4279, 53.6880, "Arid / Semi-arid"),
    ("IQ", "Iraq", 33.2232, 43.6793, "Arid Desert"),
    ("IL", "Israel", 31.0461, 34.8516, "Mediterranean / Desert"),
    ("QA", "Qatar", 25.3548, 51.1839, "Desert"),
    ("KZ", "Kazakhstan", 48.0196, 66.9237, "Continental Steppe"),
]

NATIONS = LEGACY_NATIONS + EXTRA_NATIONS

# ---------------------------------------------------------------------------
# HTTP helpers with retry/backoff and blocked-source logging
# ---------------------------------------------------------------------------


def log_blocked(source: str, detail: str) -> None:
    try:
        BLOCKED_SOURCES.parent.mkdir(parents=True, exist_ok=True)
        with open(BLOCKED_SOURCES, "a", encoding="utf-8") as fh:
            fh.write(f"[{datetime.now(timezone.utc).isoformat()}] {source}: {detail}\n")
    except OSError:
        pass


def fetch_json(url: str, source_name: str, timeout: int = 180, max_attempts: int = 4):
    """GET json with exponential backoff. Returns (payload, meta) or (None, meta)."""
    last_err = ""
    for attempt in range(1, max_attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AIAD-v7-dataset-upgrade/1.0"})
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                status = getattr(resp, "status", 200)
            payload = json.loads(raw.decode("utf-8"))
            meta = {
                "url": url,
                "status": status,
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest()[:16],
                "seconds": round(time.time() - t0, 2),
                "attempts": attempt,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            }
            return payload, meta
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code} {exc.reason}"
            if exc.code in (429, 500, 502, 503, 504):
                log_blocked(source_name, f"{last_err} -> backoff attempt {attempt}")
            else:
                break
        except Exception as exc:  # timeout / connection / decode
            last_err = f"{type(exc).__name__}: {exc}"
            log_blocked(source_name, f"{last_err} -> backoff attempt {attempt}")
        if attempt < max_attempts:
            time.sleep(1.5 * (2 ** (attempt - 1)))
    return None, {"url": url, "error": last_err}


def cached_json(key: str, url: str, source_name: str, refresh: bool = False):
    """Disk-cached GET (gzip) keyed by a safe file name. Returns (payload, meta)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{key}.json.gz"
    if path.exists() and not refresh:
        try:
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                cached = json.load(fh)
            return cached.get("payload"), cached.get("meta", {})
        except Exception:
            pass
    payload, meta = fetch_json(url, source_name)
    if payload is not None:
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump({"payload": payload, "meta": meta}, fh)
    return payload, meta


# ---------------------------------------------------------------------------
# Astronomical / physical helpers
# ---------------------------------------------------------------------------


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def solar_elevation_deg(lat: float, lon: float, dt_utc: datetime) -> float:
    doy = dt_utc.timetuple().tm_yday
    decl = math.radians(23.44) * math.sin(2.0 * math.pi * (284.0 + doy) / 365.0)
    hour_utc = dt_utc.hour + dt_utc.minute / 60.0
    hour_angle = math.radians(15.0 * (hour_utc + lon / 15.0 - 12.0))
    sin_e = math.sin(math.radians(lat)) * math.sin(decl) + math.cos(math.radians(lat)) * math.cos(decl) * math.cos(hour_angle)
    return math.degrees(math.asin(clamp(sin_e, -1.0, 1.0)))


def haurwitz_clear_sky(elevation_deg: float) -> float:
    """Haurwitz (1946) clear-sky GHI model, used only as fallback when NASA POWER is unavailable."""
    cos_z = math.sin(math.radians(elevation_deg))
    if cos_z <= 0.01:
        return 0.0
    return 1098.0 * cos_z * math.exp(-0.057 / cos_z)


def interpolate_missing(values, fill_edges: str = "nearest"):
    """Linear time-series interpolation of None values, edge fill by nearest valid."""
    n = len(values)
    out = list(values)
    if n == 0:
        return out
    valid = [i for i, v in enumerate(out) if v is not None]
    if not valid:
        return [0.0] * n
    first, last = valid[0], valid[-1]
    edge_val_first = out[first]
    edge_val_last = out[last]
    for i in range(0, first):
        out[i] = edge_val_first if fill_edges == "nearest" else edge_val_first
    for i in range(last + 1, n):
        out[i] = edge_val_last
    prev = first
    for idx in valid[1:]:
        if idx - prev > 1:
            v0, v1 = out[prev], out[idx]
            span = idx - prev
            for k in range(1, span):
                out[prev + k] = v0 + (v1 - v0) * (k / span)
        prev = idx
    return out


def haversine_none(v):
    return v is None


# ---------------------------------------------------------------------------
# Fetch layer (per nation)
# ---------------------------------------------------------------------------


def year_chunks(start: datetime, end: datetime):
    chunks = []
    cur = start
    while cur <= end:
        chunk_end = min(datetime(cur.year, 12, 31, 23, 0, tzinfo=timezone.utc), end)
        chunks.append((cur, chunk_end))
        cur = chunk_end + timedelta(hours=1)
    return chunks


def fetch_open_meteo(code: str, lat: float, lon: float, start: datetime, end: datetime, refresh: bool):
    """Returns (hourly_dict_by_var, times[list datetime], metas[list])."""
    merged = {v: [] for v in OPEN_METEO_VARS}
    times = []
    metas = []
    ok = True
    for cs, ce in year_chunks(start, end):
        params = {
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "start_date": cs.strftime("%Y-%m-%d"),
            "end_date": ce.strftime("%Y-%m-%d"),
            "hourly": ",".join(OPEN_METEO_VARS),
            "timezone": "UTC",
            "models": "best_match",
        }
        url = f"{OPEN_METEO_URL}?{urllib.parse.urlencode(params)}"
        key = f"openmeteo_{code}_{cs:%Y%m%d}_{ce:%Y%m%d}"
        payload, meta = cached_json(key, url, f"Open-Meteo archive ({code} {cs:%Y}..{ce:%Y})", refresh)
        metas.append({"source": "open-meteo-archive", "range": [cs.isoformat(), ce.isoformat()], **meta})
        if not payload or "hourly" not in payload:
            ok = False
            return merged, times, metas, False
        hourly = payload["hourly"]
        for t in hourly["time"]:
            times.append(datetime.strptime(t, "%Y-%m-%dT%H:%M").replace(tzinfo=timezone.utc))
        for v in OPEN_METEO_VARS:
            col = hourly.get(v, [None] * len(hourly["time"]))
            merged[v].extend(col)
        time.sleep(0.6)
    return merged, times, metas, ok


def fetch_nasa_power(code: str, lat: float, lon: float, start: datetime, end: datetime, refresh: bool):
    """Returns dict var -> {utc_center_datetime: value} plus metadata.

    NASA POWER hourly stamps are Local Solar Time (LST = UTC + lon/15 h) and label the
    START of the accumulation hour, so the period centre in UTC is:
        utc_center = lst + 0.5h - lon/15h
    (validated empirically against solar geometry: best offset raw = UTC + 7.52h for lon=127.77).
    """
    series = {v: {} for v in NASA_POWER_VARS}
    metas = []
    ok = True
    center_shift = timedelta(hours=0.5 - lon / 15.0)
    for cs, ce in year_chunks(start, end):
        params = {
            "parameters": ",".join(NASA_POWER_VARS),
            "community": "RE",
            "latitude": f"{lat:.4f}",
            "longitude": f"{lon:.4f}",
            "start": cs.strftime("%Y%m%d"),
            "end": ce.strftime("%Y%m%d"),
            "format": "JSON",
        }
        url = f"{NASA_POWER_URL}?{urllib.parse.urlencode(params)}"
        key = f"nasa_power_{code}_{cs:%Y%m%d}_{ce:%Y%m%d}"
        payload, meta = cached_json(key, url, f"NASA POWER hourly ({code} {cs:%Y}..{ce:%Y})", refresh)
        metas.append({"source": "nasa-power-hourly", "range": [cs.isoformat(), ce.isoformat()], **meta})
        if not payload or "properties" not in payload:
            ok = False
            continue
        props = payload["properties"].get("parameter", {})
        for var in NASA_POWER_VARS:
            for stamp, val in props.get(var, {}).items():
                try:
                    lst = datetime.strptime(stamp, "%Y%m%d%H").replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
                if val is None or val <= -990:  # -999 fill value
                    continue
                utc = lst + center_shift
                series[var][utc] = float(val)
        time.sleep(0.6)
    return series, metas, ok


def resample_series_to_grid(series: dict, grid_times: list, grid_label_shift_hours: float = -0.5) -> list:
    """Linear interpolation of irregular (period-centre UTC) samples onto the hourly UTC grid.

    Open-Meteo hour labels are hour-ENDING (label h = mean over [h-1, h], centre h-0.5);
    grid_label_shift_hours=-0.5 evaluates the NASA series at the centre of each labelled hour.
    """
    if not series:
        return [None] * len(grid_times)
    pts = sorted(series.items())
    if len(pts) == 1:
        only_t, only_v = pts[0]
        return [only_v if t == only_t else None for t in grid_times]
    xs = [(t - pts[0][0]).total_seconds() / 3600.0 for t, _ in pts]
    ys = [v for _, v in pts]
    out = []
    j = 0
    t0 = pts[0][0]
    shift = timedelta(hours=grid_label_shift_hours)
    for t in grid_times:
        x = (t + shift - t0).total_seconds() / 3600.0
        if x < xs[0] or x > xs[-1]:
            out.append(None)
            continue
        if j >= len(xs) - 1:
            j = max(0, len(xs) - 2)
        while j < len(xs) - 2 and xs[j + 1] < x:
            j += 1
        x0, x1 = xs[j], xs[j + 1]
        y0, y1 = ys[j], ys[j + 1]
        out.append(y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0))
    return out


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------


def classify_cloud_type(total: float, low: float, mid: float, high: float, temp: float, precip: float) -> str:
    if total < 12.5:
        return "Clear"
    if low >= mid and low >= high:
        if low >= 70.0 and total >= 85.0:
            return "Deep Convection" if (temp >= 18.0 and precip > 0.2) else "Nimbostratus"
        if low >= 55.0:
            return "Stratocumulus"
        if low >= 25.0:
            return "Cumulus"
        return "Stratus"
    if mid >= high:
        return "Altocumulus"
    return "Cirrus"


def build_records(nation, times, om, nasa_series):
    code, name, lat, lon, climate = nation
    n = len(times)
    if n == 0:
        return [], {}

    # --- NASA POWER clear-sky & cloud amount aligned to UTC grid ---
    clear_sky_nasa = resample_series_to_grid(nasa_series.get("CLRSKY_SFC_SW_DWN", {}), times)
    cloud_amt_nasa = resample_series_to_grid(nasa_series.get("CLOUD_AMT", {}), times)
    allsky_nasa = resample_series_to_grid(nasa_series.get("ALLSKY_SFC_SW_DWN", {}), times)

    elevations = [solar_elevation_deg(lat, lon, t) for t in times]

    clear_sky = []
    for i in range(n):
        v = clear_sky_nasa[i]
        if v is None or v < 0:
            v = haurwitz_clear_sky(elevations[i])
        clear_sky.append(max(0.0, float(v)))

    # --- optical depth proxy & radiative features ---
    odp = []
    for i in range(n):
        ghi = om["shortwave_radiation"][i]
        cs = clear_sky[i]
        if ghi is not None and cs >= 20.0 and elevations[i] > 0.0:
            odp.append(clamp(1.0 - float(ghi) / cs, 0.0, 1.0))
        else:
            odp.append(None)
    # 0.0 is the physically correct night-time value (no shortwave attenuation measurable)
    for i in range(n):
        if odp[i] is None and (elevations[i] <= 0.0 or clear_sky[i] < 20.0):
            odp[i] = 0.0
    odp = interpolate_missing(odp)

    # --- missing-value interpolation of raw weather drivers ---
    columns = {}
    for v in OPEN_METEO_VARS:
        columns[v] = interpolate_missing(om[v])

    # NASA POWER hourly has a ~2 month latency tail (fill value -999). For that gap only:
    #   * clear_sky_radiation_wm2 already falls back to the Haurwitz physical model above.
    #   * nasa_cloud_amt_pct falls back to the ERA5 total cloud cover (same physical quantity,
    #     real reanalysis data, never a constant edge-fill).
    cloud_amt_substituted = 0
    cloud_amt_filled = []
    for i in range(n):
        v = cloud_amt_nasa[i]
        if v is None:
            alt = columns["cloud_cover"][i]
            if alt is not None:
                v = float(alt)
                cloud_amt_substituted += 1
        cloud_amt_filled.append(v)
    cloud_amt_nasa = interpolate_missing(cloud_amt_filled)
    allsky_nasa = interpolate_missing(allsky_nasa)

    records = []
    for i in range(n):
        t = times[i]
        temp = float(columns["temperature_2m"][i])
        rh = float(columns["relative_humidity_2m"][i])
        dew = float(columns["dew_point_2m"][i])
        total = clamp(float(columns["cloud_cover"][i]), 0.0, 100.0)
        low = clamp(float(columns["cloud_cover_low"][i]), 0.0, 100.0)
        mid = clamp(float(columns["cloud_cover_mid"][i]), 0.0, 100.0)
        high = clamp(float(columns["cloud_cover_high"][i]), 0.0, 100.0)
        sw = max(0.0, float(columns["shortwave_radiation"][i]))
        direct = max(0.0, float(columns["direct_radiation"][i]))
        diffuse = max(0.0, float(columns["diffuse_radiation"][i]))
        terrestrial = max(0.0, float(columns["terrestrial_radiation"][i]))
        pressure = float(columns["surface_pressure"][i])
        wind_ms = float(columns["wind_speed_10m"][i]) / 3.6
        gust_ms = float(columns["wind_gusts_10m"][i]) / 3.6
        precip = max(0.0, float(columns["precipitation"][i]))
        is_day_api = columns["is_day"][i]
        elev = elevations[i]
        is_day = int(round(float(is_day_api))) if is_day_api is not None else (1 if elev > 0 else 0)

        layer_sum = low + mid + high
        if layer_sum > 1e-6:
            low_r, mid_r, high_r = low / layer_sum, mid / layer_sum, high / layer_sum
        else:
            low_r = mid_r = high_r = 0.0

        cloud_type = classify_cloud_type(total, low, mid, high, temp, precip)

        # Layer-weighted broadband albedo proxy (low clouds are optically thick, high clouds thin)
        if layer_sum > 1e-6:
            dom_weight = (0.95 * low + 0.80 * mid + 0.55 * high) / layer_sum
        else:
            dom_weight = 0.80
        reflectance = clamp(0.06 + 0.86 * (total / 100.0) * dom_weight, 0.0, 0.95)
        optical_depth = -8.0 * math.log(max(1e-6, 1.0 - reflectance))

        if cloud_type == "Clear":
            cloud_base = 0.0
        else:
            cloud_base = max(40.0, 125.0 * max(0.0, temp - dew))

        cs = clear_sky[i]
        deficit = max(0.0, cs - sw) if elev > 0 else 0.0
        diffuse_fraction = clamp(diffuse / max(sw, 1.0), 0.0, 1.0)

        records.append({
            "timestamp": t.strftime("%Y-%m-%dT%H:00:00+00:00"),
            "country_code": code,
            "country_name": name,
            "latitude": lat,
            "longitude": lon,
            "climate_zone": climate,
            "cloud_cover_pct": round(total, 2),
            "cloud_type": cloud_type,
            "satellite_reflectance": round(reflectance, 4),
            "optical_depth": round(optical_depth, 3),
            "humidity_pct": round(clamp(rh, 0.0, 100.0), 2),
            "temperature_c": round(temp, 2),
            "pressure_hpa": round(pressure, 2),
            "wind_speed_ms": round(max(0.0, wind_ms), 2),
            "cloud_base_altitude_m": round(cloud_base, 1),
            "cloud_cover_low_pct": round(low, 2),
            "cloud_cover_mid_pct": round(mid, 2),
            "cloud_cover_high_pct": round(high, 2),
            "low_cloud_ratio": round(low_r, 4),
            "mid_cloud_ratio": round(mid_r, 4),
            "high_cloud_ratio": round(high_r, 4),
            "shortwave_radiation_wm2": round(sw, 1),
            "direct_radiation_wm2": round(direct, 1),
            "diffuse_radiation_wm2": round(diffuse, 1),
            "terrestrial_radiation_wm2": round(terrestrial, 1),
            "clear_sky_radiation_wm2": round(cs, 1),
            "optical_depth_proxy": round(float(odp[i]), 4),
            "cloud_shortwave_deficit_wm2": round(deficit, 1),
            "diffuse_fraction": round(diffuse_fraction, 4),
            "dewpoint_c": round(dew, 2),
            "wind_gust_ms": round(max(0.0, gust_ms), 2),
            "precipitation_mm": round(precip, 2),
            "is_day": is_day,
            "solar_elevation_deg": round(elev, 2),
            "nasa_cloud_amt_pct": round(clamp(float(cloud_amt_nasa[i]), 0.0, 100.0), 2),
        })

    # provenance validation: NASA ALLSKY vs Open-Meteo shortwave correlation
    diffs = []
    for i in range(n):
        a = allsky_nasa[i]
        if a is not None and a > 20 and om["shortwave_radiation"][i] is not None and om["shortwave_radiation"][i] > 20:
            diffs.append(abs(float(a) - float(om["shortwave_radiation"][i])) / max(1.0, float(a)))
    stats = {
        "nasa_allsky_vs_openmeteo_mean_rel_diff": round(sum(diffs) / len(diffs), 4) if diffs else None,
        "nasa_clear_sky_coverage": round(sum(1 for v in clear_sky_nasa if v is not None) / n, 4),
        "nasa_cloud_amt_original_coverage": round(
            sum(1 for v in resample_series_to_grid(nasa_series.get("CLOUD_AMT", {}), times) if v is not None) / n, 4
        ),
        "nasa_cloud_amt_era5_fallback_rows": cloud_amt_substituted,
        "clear_sky_haurwitz_fallback_rows": sum(1 for v in clear_sky_nasa if v is None or v < 0),
    }
    return records, stats


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------


def write_country_csv(path: Path, records):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=ALL_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def write_country_json(path: Path, records, tail_hours: int = 720):
    tail = records[-tail_hours:]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(tail, fh, separators=(",", ":"), ensure_ascii=False)


def summarize_country(records, jsons):
    n = len(records)
    def mean(key):
        return round(sum(r[key] for r in records) / n, 3) if n else 0.0

    return {
        "record_count": n,
        "json_record_count": len(jsons),
        "start_utc": records[0]["timestamp"] if n else None,
        "end_utc": records[-1]["timestamp"] if n else None,
        "avg_cloud_cover_pct": mean("cloud_cover_pct"),
        "avg_cloud_cover_low_pct": mean("cloud_cover_low_pct"),
        "avg_cloud_cover_mid_pct": mean("cloud_cover_mid_pct"),
        "avg_cloud_cover_high_pct": mean("cloud_cover_high_pct"),
        "avg_optical_depth_proxy": mean("optical_depth_proxy"),
        "avg_shortwave_radiation_wm2": mean("shortwave_radiation_wm2"),
        "avg_clear_sky_radiation_wm2": mean("clear_sky_radiation_wm2"),
        "avg_satellite_reflectance": mean("satellite_reflectance"),
        "latest_cloud_type": records[-1]["cloud_type"] if n else "Unknown",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_dt(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Upgrade AIAD nations dataset with open satellite/weather APIs.")
    ap.add_argument("--start", default="2025-01-01", help="UTC start date YYYY-MM-DD")
    ap.add_argument("--end", default="2026-11-30", help="UTC end date YYYY-MM-DD (inclusive)")
    ap.add_argument("--countries", default="", help="Comma separated ISO codes to restrict run")
    ap.add_argument("--limit", type=int, default=0, help="Only process first N nations (testing)")
    ap.add_argument("--json-tail-hours", type=int, default=720)
    ap.add_argument("--refresh", action="store_true", help="Ignore cached raw API responses")
    args = ap.parse_args(argv)

    start = parse_dt(args.start)
    end = parse_dt(args.end) + timedelta(hours=23)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # keep raw cache out of git
    gi = OUT_DIR / ".gitignore"
    if not gi.exists():
        gi.write_text("_cache/\n", encoding="utf-8")

    selected = NATIONS
    if args.countries:
        wanted = {c.strip().upper() for c in args.countries.split(",") if c.strip()}
        selected = [n for n in NATIONS if n[0] in wanted]
    if args.limit:
        selected = selected[: args.limit]

    print(f"[AIAD v7] Upgrade window: {start.isoformat()} .. {end.isoformat()} | nations: {len(selected)}")
    print(f"[AIAD v7] Output dir: {OUT_DIR}")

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
    prov_countries = existing_prov.get("countries", {})

    failures = []
    total_rows = 0
    t_start = time.time()

    for idx, nation in enumerate(selected, start=1):
        code, name, lat, lon, climate = nation
        print(f"[{idx}/{len(selected)}] {name} ({code}) lat={lat} lon={lon} ...", flush=True)
        om, times, om_metas, om_ok = fetch_open_meteo(code, lat, lon, start, end, args.refresh)
        if not om_ok or not times:
            print(f"  !! Open-Meteo FAILED for {code}; skipping")
            failures.append({"code": code, "source": "open-meteo", "error": "fetch failed"})
            continue

        nasa_series, nasa_metas, nasa_ok = fetch_nasa_power(code, lat, lon, start, end, args.refresh)
        if not nasa_ok:
            print(f"  !! NASA POWER partial/failed for {code}; Haurwitz clear-sky fallback applies")

        records, stats = build_records(nation, times, om, nasa_series)

        csv_path = OUT_DIR / f"{code}.csv"
        json_path = OUT_DIR / f"{code}.json"
        write_country_csv(csv_path, records)
        write_country_json(json_path, records, args.json_tail_hours)
        jsons = records[-args.json_tail_hours:]
        summary = summarize_country(records, jsons)

        # missing rate over raw API drivers before interpolation
        n_raw = len(times)
        missing = {}
        for v in OPEN_METEO_VARS:
            miss = sum(1 for x in om[v] if x is None)
            missing[v] = round(100.0 * miss / n_raw, 3) if n_raw else 0.0

        entry = {
            "code": code,
            "name": name,
            "latitude": lat,
            "longitude": lon,
            "climate_zone": climate,
            "record_count": summary["record_count"],
            "json_record_count": summary["json_record_count"],
            "start_utc": summary["start_utc"],
            "end_utc": summary["end_utc"],
            "avg_cloud_cover_pct": summary["avg_cloud_cover_pct"],
            "avg_cloud_cover_low_pct": summary["avg_cloud_cover_low_pct"],
            "avg_cloud_cover_mid_pct": summary["avg_cloud_cover_mid_pct"],
            "avg_cloud_cover_high_pct": summary["avg_cloud_cover_high_pct"],
            "avg_optical_depth_proxy": summary["avg_optical_depth_proxy"],
            "avg_shortwave_radiation_wm2": summary["avg_shortwave_radiation_wm2"],
            "avg_clear_sky_radiation_wm2": summary["avg_clear_sky_radiation_wm2"],
            "avg_satellite_reflectance": summary["avg_satellite_reflectance"],
            "latest_cloud_type": summary["latest_cloud_type"],
            "csv_file": f"{code}.csv",
            "json_file": f"{code}.json",
            "is_legacy_nation": code in {n[0] for n in LEGACY_NATIONS},
            "sources": ["open-meteo-archive", "nasa-power-hourly"],
            "row_missing_rate_pct": round(100.0 * sum(missing.values()) / (len(missing) * 100.0), 4),
        }
        existing_manifest[code] = entry

        prov_countries[code] = {
            "name": name,
            "latitude": lat,
            "longitude": lon,
            "record_count": summary["record_count"],
            "start_utc": summary["start_utc"],
            "end_utc": summary["end_utc"],
            "api_calls": om_metas + nasa_metas,
            "raw_missing_pct_by_variable": missing,
            "validation": stats,
        }

        total_rows += summary["record_count"]
        print(
            f"  ok: {summary['record_count']} rows | avg cloud={summary['avg_cloud_cover_pct']}% "
            f"| ODP={summary['avg_optical_depth_proxy']} | NASA clear-sky cov={stats['nasa_clear_sky_coverage']}",
            flush=True,
        )

        # incremental flush every nation so partial progress survives interruption
        manifest_list = [existing_manifest[c] for c, *_ in NATIONS if c in existing_manifest]
        manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")
        provenance = {
            "schema_version": "aiad_v7_upgraded_v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "window_utc": {"start": start.isoformat(), "end": end.isoformat()},
            "resolution": "hourly",
            "total_countries": len(manifest_list),
            "total_rows": sum(e["record_count"] for e in manifest_list),
            "total_rows_json_tail": sum(e["json_record_count"] for e in manifest_list),
            "sources": {
                "open_meteo_archive": {
                    "endpoint": OPEN_METEO_URL,
                    "auth": "none",
                    "dataset": "ERA5 / ERA5-Land reanalysis via Open-Meteo Historical API",
                    "variables": OPEN_METEO_VARS,
                },
                "nasa_power_hourly": {
                    "endpoint": NASA_POWER_URL,
                    "auth": "none",
                    "dataset": "NASA POWER Hourly Point (MERRA-2 / SYN1DEG), LST hour-start stamps -> UTC period centre = lst + 0.5h - lon/15h",
                    "parameters": NASA_POWER_VARS,
                },
            },
            "legacy_columns": LEGACY_COLUMNS,
            "derived_feature_columns": FEATURE_COLUMNS,
            "feature_dictionary": FEATURE_DICTIONARY,
            "derivation_notes": [
                "No synthetic or random values are generated anywhere; every raw driver comes from a live open API call.",
                "Missing raw driver values are linearly interpolated in time (edge-clamped).",
                "optical_depth_proxy is defined only for daylight hours with clear_sky >= 20 W/m^2; night-time is 0.0 by definition.",
                "Clear-sky GHI comes from NASA POWER CLRSKY_SFC_SW_DWN resampled LST->UTC (hour-start label centre +0.5h, lon/15h shift); NASA POWER hourly has a ~2-month latency tail (fill -999, 2026-09-30..2026-11-30), for which the Haurwitz (1946) clear-sky model is used as the documented physical fallback (row counts recorded per nation in provenance).",
                "nasa_cloud_amt_pct uses NASA POWER CLOUD_AMT where available; in the NASA POWER latency tail it is substituted with ERA5 cloud_cover_pct (same physical quantity, real reanalysis data) - row counts recorded per nation in provenance.",
                "Open-Meteo/ERA5 hour labels are hour-ending means ([h-1,h]); NASA samples are evaluated at the same period centre (h-0.5) so optical_depth_proxy compares identical hour intervals.",
                "Unknown at night (is_day=0) direct/diffuse irradiance is 0.0 W/m^2 as reported by the API.",
            ],
            "countries": prov_countries,
        }
        provenance_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest_list = [existing_manifest[c] for c, *_ in NATIONS if c in existing_manifest]
    manifest_path.write_text(json.dumps(manifest_list, indent=2, ensure_ascii=False), encoding="utf-8")

    (OUT_DIR / "README.md").write_text(
        "# AIAD_3 Upgraded Multi-Nation Dataset (Version 7)\n\n"
        f"- Nations: {len(manifest_list)} (28 legacy + additions)\n"
        f"- Resolution: hourly, UTC, window {start.date()} .. {end.date()}\n"
        f"- Total rows (CSV, full): {sum(e['record_count'] for e in manifest_list):,}\n"
        f"- Total rows (JSON, 720h legacy-compatible tail): {sum(e['json_record_count'] for e in manifest_list):,}\n\n"
        "## Files\n"
        "- `{CODE}.csv` — full-resolution hourly series. Legacy 15 columns first, then derived satellite/radiation features.\n"
        "- `{CODE}.json` — last 720 hours (30 days) tail slice with the identical schema (parity with `data/nations`).\n"
        "- `nations_manifest.json` — nation-level summary + file pointers.\n"
        "- `provenance.json` — API endpoints, parameters, per-call provenance, missing-value rates, validation stats, feature dictionary.\n"
        "- `_cache/` — gzip raw API responses (git-ignored, resumable).\n\n"
        "## Sources (no API keys)\n"
        "- Open-Meteo Historical Archive (`archive-api.open-meteo.com/v1/archive`, ERA5/ERA5-Land)\n"
        "- NASA POWER Hourly Point (`power.larc.nasa.gov/api/temporal/hourly/point`, CLRSKY_SFC_SW_DWN / ALLSKY_SFC_SW_DWN / CLOUD_AMT)\n\n"
        "Rebuild: `python3 Version7/scripts/upgrade_dataset_v7.py --start 2025-01-01 --end 2026-11-30`\n",
        encoding="utf-8",
    )

    elapsed = round(time.time() - t_start, 1)
    print(
        f"[AIAD v7] DONE in {elapsed}s | manifest nations={len(manifest_list)} | "
        f"total rows (full)={sum(e['record_count'] for e in manifest_list):,} | this run rows={total_rows:,}"
    )
    if failures:
        print(f"[AIAD v7] failures: {failures}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
