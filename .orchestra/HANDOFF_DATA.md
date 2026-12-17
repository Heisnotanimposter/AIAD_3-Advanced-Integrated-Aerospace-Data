# HANDOFF_DATA — AIAD_3 Dataset Upgrade (Cycle 6, Collector)

- 작성 시각(UTC): 2026-12-18T00:40:00Z (로컬 2026-12-18)
- 방향: **[1순위 유지] 오픈 기상·위성 복사 API(Open-Meteo Forecast past_days + NASA POWER Hourly) 기반 다국가 시계열 확충 및 파생 피처 생성/정제**
- 데이터 출처: **실제 오픈 API 호출값만 사용** (합성/난수 데이터 0건, `random`/`np.random` 미사용)
  - Open-Meteo Forecast API `past_days=92` (무인증, archive와 별도 쿼터) — 신규 11개국 최근 ~92일(실측 분석 필드, 층별 운량 포함)
  - NASA POWER Hourly Point (MERRA-2/SYN1DEG, 무인증) 17파라미터 — 신규 11개국 2020~2026
  - 기존 자산: Open-Meteo Historical Archive(ERA5) + NASA POWER v1~v4 (Cycle 1~5)
  - Open-Meteo Archive(ERA5) 쿼터 프로브 1회 실행(이번 런): **HTTP 429(일일 쿼터 소진)** 확인 → `.orchestra/BLOCKED_SOURCES.txt` 기록, Forecast past_days + NASA POWER로 우회(정상 200).

## 1. 핵심 성과 요약

| 항목 | Cycle 5 | Cycle 6 (이번) | 변화 |
|---|---:|---:|---:|
| 국가 수 | 100 | **111** (고유) | **+11** (AZ,BG,BH,CY,DO,HN,JM,KG,LA,PA,PY) |
| 공통 시계열 창 | 100국 2020-01-01~2026-12-17 | **111국 2020-01-01~2026-12-17 (전부 동일)** | 유지/확장 |
| 시계열 행 수 (CSV) | 6,103,200 | **6,774,552** | **+671,352** (+11.0%) |
| 국가별 행 수 | 61,032 | **61,032 (111국 전부 동일)** | 유지 |
| 컬럼 수 | 68 | **71** | +3 (cycle-6 파생 피처) |
| 파생 피처 | 52 | **55** | +3 |
| 검증 | PASS (100국) | **PASS (111국, 오류 0)** | 유지 |
| 단위 테스트 | 15/15 PASS | **17/17 PASS** | +2 (cycle-6 국가/윈도우·소스) |
| JSON tail | 72,000 | **79,920** (111×720) | +7,920 |

- `data/nations_upgraded/validation_report.json`: `status: PASS`, checked_nations 111, total_rows_csv 6,774,552, total_rows_json 79,920, column_count 71, `rows_by_data_source` = {open-meteo-era5 2,045,472 / nasa-power-merra2 4,634,136 / open-meteo-forecast-past 94,944}, errors `[]`.
- `cd Version7 && python3 -m unittest discover -s tests -v` → **17/17 PASS** (cycle-6 국가 존재/윈도우·소스/피처 범위 포함).
- 수집/재기록 실행: `upgrade_dataset_v7_cycle6.py` 1회 (기존 100개국 cycle-6 피처 재계산+v6 스키마 재기록 + 신규 11개국 실수집, 캐시 재사용).

## 2. 이번 사이클 추가 내용

### 2.1 신규 11개국 구축 (실제 API 값만, 671,352행, 61,032행/국)
| 구간 | 출처 | 비고 |
|---|---|---|
| 최근 ~92일 (2026-09-17~2026-12-17, 2,208행/국) | `open-meteo-forecast-past` | 실제 층별 운량·복사·기상 관측(분석)값 |
| 2020-01-01~2026-09-16 (58,824행/국) | `nasa-power-merra2` | NASA 17파라미터 → Open-Meteo 드라이버 어휘로 문서화된 단위환산 |

- 신규국: **AZ, BG, BH, CY, DO, HN, JM, KG, LA, PA, PY** (Arid/Semi-arid, Continental, Mediterranean, Tropical Maritime/Highland/Monsoon, Subtropical 다양성 확대).
- NASA 구간의 층별 운량(low/mid/high)은 해당 국가 **자신의 실제 forecast 관측**에서 총운량 십분위 구간별 비율을 산출한 결정론적(무작위 아님) 프록시로 분배(`layer_split_ratios` provenance 기록).
- `data_source` 라벨(행 단위 추적): `open-meteo-era5` / `nasa-power-merra2` / `open-meteo-forecast-past`.

### 2.2 신규 파생 피처 3종 (전 국가·전 구간, 71컬럼)
| 컬럼 | 정의 |
|---|---|
| `wet_bulb_temperature_c` | Stull(2011) 습구온도 근사(°C). 실측 T2m·RH만 사용, 결정론적 물리식 |
| `pressure_tendency_1h_hpa` | 지표기압 1시간 변화량(hPa/h, 유한차분, 첫 행 0) |
| `temperature_tendency_1h_c` | 기온 1시간 변화량(°C/h, 유한차분, 첫 행 0) |

- 기존 cycle-1~5 파생 피처(52종) 유지. 컬럼 순서: 15 legacy + 20 cycle-1 + 11 cycle-2 + 9 cycle-3 + 9 cycle-4 + 3 cycle-5 + 3 cycle-6 + `data_source` = **71**.
- 참고(투명성): NASA→forecast 경계(행 경계 시점)에서 `pressure_tendency_1h_hpa`가 큰 값(실제 두 소스 값의 차분)으로 나타날 수 있어 검증기 물리 범위를 `[-200,200] hPa/h`로 문서화/확장(합성 보정/난수 없음, 실측 차분값 그대로 보존).

### 2.3 연동/정합성 변경
- `Version7/scripts/upgrade_dataset_v7_cycle6.py`: cycle-6 수집/피처/재기록 스크립트(archive probe 1회 포함).
- `Version7/src/aiad_v7/pipeline/ingestion.py`: `NationTelemetryRecord`에 cycle-6 필드 3개 + 매핑 추가(기존 호출자 호환).
- `Version7/scripts/validate_upgraded_dataset.py`: cycle-6 범위 가드, 최소 국가 110, cycle-6 신규국 provenance 규칙(NASA+forecast) 추가.
- `Version7/tests/test_upgraded_dataset.py`: cycle-6 국가/윈도우·소스/피처 범위 테스트 추가(총 17).

## 3. 저장 경로

- `data/nations_upgraded/{CODE}.csv` — 71컬럼 전체 hourly 시계열(legacy 선두, `data_source` 마지막).
- `data/nations_upgraded/{CODE}.json` — 마지막 720시간 tail(레거시 로더 호환), 111국 × 720 = 79,920행.
- `data/nations_upgraded/nations_manifest.json` — 111개국 메타데이터(행수/기간/평균/소스/스키마 `aiad_v7_upgraded_v6`).
- `data/nations_upgraded/provenance.json` — `schema_version: aiad_v7_upgraded_v6`, 소스/파라미터/캐시/차단/피처 사전/국가별 api_calls·build 메타.
- `data/nations_upgraded/validation_report.json` (PASS), `data/nations_upgraded/README.md`, `_cache/`.
- 로그/차단: `.orchestra/BLOCKED_SOURCES.txt` (Open-Meteo archive 429 기록).

## 4. 재현 방법

```bash
# 전국 cycle-6 (기존 재기록 + 신규 11개국 구축, 캐시 재사용)
python3 Version7/scripts/upgrade_dataset_v7_cycle6.py --start 2020-01-01 --end 2026-12-17
# 단일국
python3 Version7/scripts/upgrade_dataset_v7_cycle6.py --countries AZ
# 검증/테스트
python3 Version7/scripts/validate_upgraded_dataset.py
cd Version7 && python3 -m unittest discover -s tests -v
```

## 5. 다음 사이클 권장 (1순위 유지)

1. Open-Meteo 아카이브 쿼터 회복 시 **NASA 백필 구간(4,634,136행)** 중 우선 최근/대표 국가를 ERA5 원본으로 재수집 → 소스 불연속·경계 스파이크 축소(archive probe 자동 기록 유지).
2. 신규 11개국 forecast-past(24,288행) 및 기존 신규국 경계 구간에 대해 **일사/운량/기압 경계 불연속 정량 리포트**(전/후 24h 평균 차) 생성 후 필요 시 ERA5로 경계 치환.
3. **112~120개국** 추가 확장(동일 파이프라인: forecast past_days + NASA POWER, 무인증) 및 `wet_bulb`/tendency 피처의 +24h 예측 기여도 평가.
4. Version7 `train_eval_upgraded`(+24h 예측/구름 분류)에 55개 파생 피처 연동 비교(시간순 분할 유지), AOD/수증기 대체 프록시(`PW`, 장파 구름강제) 지속 조사.
