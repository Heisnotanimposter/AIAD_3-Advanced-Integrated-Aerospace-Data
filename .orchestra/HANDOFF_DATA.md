# HANDOFF_DATA (Cycle 9 / Collector)

## 실행 요약 (1순위 방향)
- 1순위(오픈 기상·위성 API 기반 다국가 고해상도 시계열 확충 + Version 7 파이프라인 정합성 강화)로 즉시 수행.
- Open-Meteo Archive(ERA5) 쿼터는 2026-12-17 cycle-9 probe에서 HTTP 429로 차단됨을 확인하고 `.orchestra/BLOCKED_SOURCES.txt`에 기록 후, 키 불필요 대체 경로(Open-Meteo Forecast `past_days` 최근 ~92일 + NASA POWER Hourly Point 2020+ )로 우회하여 실제 값만 적재.
- 합성/랜덤 데이터(`np.random` 등) 미사용. 모든 driver 값은 실제 Open-Meteo/NASA POWER API 응답, 파생 피처는 결정론적 물리식 계산.

## 이번 사이클 확충/정제 결과
- **추가 국가 수:** +10개국 (총 130 → 140개국)
- **추가 국가(코드):** MU(모리셔스), BB(바베이도스), BS(바하마), LU(룩셈부르크), BT(부탄), MV(몰디브), GY(가이아나), ME(몬테네그로), LV(라트비아), SC(세이셸)
- **신규 국가 행 수:** 610,320행 (10개국 × 61,032시간)
- **총 시계열 행 수(CSV):** 8,544,480행 (140개국 × 61,032행)
- **JSON tail 행 수:** 100,800행 (140개국 × 720시간)
- **시간 범위(UTC, 전 국가 공통):** 2020-01-01T00:00:00+00:00 ~ 2026-12-17T23:00:00+00:00 (hourly)
- **스키마:** `aiad_v7_upgraded_v9` (75컬럼 = 15 legacy + 59 derived + data_source)
- **기존 130개국:** v9 스키마로 전량 재작성(결정론적 파생 피처 재계산, cycle-1 복사 프록시 정규화 유지, 중복 컬럼 없음)

## 추가된 물리/위성 파생 피처 (Cycle 9, 2개)
1. `cloud_base_temperature_c` — 구름저 고도 기온 추정(°C): `T - 0.0065 * cloud_base_altitude_m` (건조 단열 감률 근사, 실제 기온/운저고도 기반, [-90,60] clamp)
2. `solar_zenith_cosine` — NASA 태양천정각 코사인(`cos(nasa_solar_zenith_deg)`, [-1,1] clamp; 실제 NASA POWER 태양기하 기반 결정론적 기하 피처)

## 누적 파생 피처(총 59, data_source 제외)
- Cycle1(20): cloud_cover_low/mid/high_pct, low/mid/high_cloud_ratio, shortwave/direct/diffuse/terrestrial/clear_sky_radiation_wm2, optical_depth_proxy, cloud_shortwave_deficit_wm2, diffuse_fraction, dewpoint_c, wind_gust_ms, precipitation_mm, is_day, solar_elevation_deg, nasa_cloud_amt_pct
- Cycle2(11): longwave_cloud_forcing_wm2, net_cloud_radiative_effect_wm2, nasa_diffuse_radiation_wm2, nasa_direct_normal_wm2, nasa_diffuse_fraction, nasa_clear_sky_dni_wm2, nasa_dewpoint_c, skin_temperature_c, nasa_solar_zenith_deg, clearness_index, dewpoint_depression_c
- Cycle3(9): saturation_vapor_pressure_hpa, vapor_pressure_hpa, nasa_ghi_wm2, nasa_optical_depth_proxy, nasa_direct_fraction, cloud_cover_lag24h_pct, shortwave_radiation_lag24h_wm2, cloud_cover_roll24h_mean_pct, shortwave_radiation_roll24h_mean_wm2
- Cycle4(9): heat_index_c, wind_chill_c, air_density_kg_m3, mixing_ratio_gkg, saturation_deficit_hpa, uv_index_proxy, cloud_cover_roll24h_range_pct, shortwave_radiation_anomaly_wm2, cloud_cover_tendency_pct_h
- Cycle5(3): cloud_cover_std_24h_pct, temperature_range_24h_c, dewpoint_range_24h_c
- Cycle6(3): wet_bulb_temperature_c, pressure_tendency_1h_hpa, temperature_tendency_1h_c
- Cycle8(2): cloud_layer_entropy, apparent_temperature_c
- Cycle9(2): cloud_base_temperature_c, solar_zenith_cosine

## 데이터 소스/정합성
- **신규 10개국 소스(실측 API):** Open-Meteo Forecast API `past_days`(최근 ~92일, 운량 층위/복사/기온/풍/강수 등 실제 분석 필드) + NASA POWER Hourly Point (`nasa-power-hourly-v4`, MERRA-2/SYN1DEG, 17 파라미터, 2020+). 국가별 자체 forecast-history 구간의 저/중/고운 비율로 NASA 구간 총운량을 결정론적 분해(문서화된 proxy, 랜덤 없음).
- **행 단위 출처:** `data_source` = `open-meteo-era5` / `nasa-power-merra2` / `open-meteo-forecast-past`
- **rows_by_data_source (검증기 집계):** nasa-power-merra2=6,340,032, open-meteo-era5=2,045,472, open-meteo-forecast-past=158,976
- **검증:** `python3 Version7/scripts/validate_upgraded_dataset.py` → **PASS** (checked_nations=140, errors=0, total_rows_csv=8,544,480, total_rows_json=100,800, schema=aiad_v7_upgraded_v9, column_count=75)
- **결측/중복:** raw missing 0.0%, duplicate columns 0, hourly continuity/range checks PASS

## 저장 경로
- 데이터셋 디렉터리: `data/nations_upgraded/`
- 국가별 시계열: `data/nations_upgraded/{CODE}.csv` (140개) + `{CODE}.json` (최근 720h tail)
- 매니페스트/프로비넌스: `data/nations_upgraded/nations_manifest.json`, `data/nations_upgraded/provenance.json`
- 검증 리포트: `data/nations_upgraded/validation_report.json`
- 데이터셋 README: `data/nations_upgraded/README.md`
- 수집 스크립트: `Version7/scripts/upgrade_dataset_v7_cycle9.py` (cycle9), 기존 cycle1-8 스크립트 보존
- 검증 스크립트(범위 보강): `Version7/scripts/validate_upgraded_dataset.py`
- 차단 소스 로그: `.orchestra/BLOCKED_SOURCES.txt`

## 다음 1순위 권고 (연속 진화)
- Open-Meteo Forecast `past_days` + NASA POWER 기반으로 소국/도서국 추가 확충(140 → 150+), archive 429 해소 시 NASA/forecast 구간의 ERA5 원본 재수집.
- `cloud_base_temperature_c`/`solar_zenith_cosine` 포함 59개 파생 피처의 Version7 +24h 예측·구름 분류 기여도 평가(시간순 분할) 및 NASA↔forecast 경계 불연속 정량 리포트.
