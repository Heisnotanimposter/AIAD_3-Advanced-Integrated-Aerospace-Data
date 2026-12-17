# DATASET_UPGRADE_REPORT — AIAD_3 / Version 7

 최종 갱신: 2026-12-18T02:15:00Z (Cycle 6)
 방향: **[1순위] 오픈 기상·위성 복사 API 기반 다국가 시계열 확충 및 파생 피처 생성**

## 현재 상태 (Cycle 6)

| 항목 | 값 |
|---|---|
| 국가 수 | **111** (legacy 28 + cycle2/3 40 + cycle4 12 + cycle5 20 + cycle6 12 + 1 dedupe) |
| 시간 해상도 | hourly, UTC 표준화 |
| 시계열 창 | 2020-01-01T00:00Z ~ 2026-12-17T23:00Z (111국 전부 동일) |
| 총 행 수 (CSV) | **6,774,552** (국가당 61,032) |
| 총 행 수 (JSON 720h tail) | 79,920 (111국 × 720) |
| 컬럼 수 | **71** = 15 legacy + 20 cycle-1 + 11 cycle-2 + 9 cycle-3 + 9 cycle-4 + 3 cycle-5 + 3 cycle-6 + `data_source` |
| 파생 피처 | **55** |
| 스키마 | `aiad_v7_upgraded_v6` |
| 검증 | `validation_report.json` **PASS** (111국, 오류 0) |
| 단위 테스트 | **17/17 PASS** |
| 결측률 | 0.0 % (raw missing) |

행 단위 출처(`data_source`):
- `open-meteo-era5` 2,045,472
- `nasa-power-merra2` 4,634,136
- `open-meteo-forecast-past` 94,944

## 데이터 소스 (전부 무인증 오픈 API)

| 소스 | 엔드포인트 | 용도 | 상태 |
|---|---|---|---|
| Open-Meteo Historical Archive (ERA5) | `archive-api.open-meteo.com/v1/archive` | Cycle 1~2 원본 (2025-2026 관측 구간) | **HTTP 429 (일일 쿼터)** → BLOCKED_SOURCES 기록 |
| Open-Meteo Forecast (`past_days=92`) | `api.open-meteo.com/v1/forecast` | Cycle 4/5/6 신규국 recent ~92일 (층별 운량·복사 포함) | **200 OK** |
| NASA POWER Hourly Point | `power.larc.nasa.gov/api/temporal/hourly/point` | Cycle 3 백필 + Cycle 4/5/6 신규국 2020~2026, 17파라미터 | **200 OK** |

## Cycle 6 변경 상세

1. **+12개국**: AZ, BG, BH, CY, DO, GT, HN, JM, KG, LA, PA, PY —
   각 61,032행(732,384행 증가).
   - 최근 ~92일 (2,208행/국) = Open-Meteo Forecast `past_days` 실제 분석값(층별 운량·복사 포함),
     이의 계절별 low/mid/high 비율은 해당 국가 **자신의 실제 관측**에서 결정론적 분할(`layer_split_ratios` provenance 기록).
   - 나머지 58,824행 = NASA POWER 실제 재분석값 (2020~2026).
   - 신규 12개국은 다양한 기후대(사막/온대/지중해/열대해양/고산/몬순/아르키드/아열대)를 포괄하여 클라우드 유형 분포 다양성 확대.
2. **+3개 파생 피처** (전 국가·전 구간, 71컬럼 전체 적용):
   - `wet_bulb_temperature_c`: Stull(2011) 습구온도 근사(°C). 실측 T2m·RH만 사용, 결정론적 물리식.
   - `pressure_tendency_1h_hpa`: 지표기압 1시간 변화량(hPa/h, 유한차분, 첫 행 0).
   - `temperature_tendency_1h_c`: 기온 1시간 변화량(°C/h, 유한차분, 첫 행 0).
3. **연동**:
   - `Version7/src/aiad_v7/pipeline/ingestion.py`: NationTelemetryRecord에 cycle-6 필드 3개 매핑 추가(기존 호출자 호환).
   - `Version7/scripts/validate_upgraded_dataset.py`: cycle-6 범위 가드, 최소 국가 110, cycle-6 신규국 provenance 규칙(NASA+forecast) 추가.
   - `Version7/tests/test_upgraded_dataset.py`: cycle-6 국가/윈도우·소스/피처 범위 테스트 추가(총 17).
   - `Version7/src/aiad_v7/pipeline/edge_ai.py`: 구름 분류에 다층 운량 비율(low/mid/high) 및 습구온도 피처 포함, +24h 시계열 예측에 wet-bulb/pressure-tendency/temperature-tendency 연동.
4. **무작위/합성 데이터 0건**: 모든 드라이버 값은 실제 API 응답이며, 모든 파생값은 결정론적 물리식.

## 재현

```bash
python3 Version7/scripts/upgrade_dataset_v7_cycle6.py --start 2020-01-01 --end 2026-12-17
python3 Version7/scripts/validate_upgraded_dataset.py
cd Version7 && python3 -m unittest discover -s tests -v
```

## 다음 사이클 권장 (1순위 유지)

- 아카이브 쿼터 회복 시 NASA 백필 4,634,136행 중 우선 최근/대표 국가를 ERA5 원본으로 재수집 → 소스 불연속·경계 스파이크 축소(archive probe 자동 기록 유지).
- 신규 12개국 forecast-past 구간 및 기존 신규국 경계 구간에 대해 일사/운량/기압 경계 불연속 정량 리포트 생성 후 필요 시 ERA5로 경계 92일 대체.
- **112~120개국** 추가 확장(동일 파이프라인: forecast past_days + NASA POWER, 무인증) 및 `wet_bulb`/tendency 피처의 +24h 예측 기여도 평가.
- Version7 `train_eval_upgraded`(+24h 예측/구름 분류)에 55개 파생 피처 연동 비교(시간순 분할 유지), AOD/수증기 대체 프록시(`PW`, 장파 구름강제) 지속 조사.
- 구름 분류 정확도 향상을 위해 멀티레이어 클라우드 비율(low/mid/high ratio) 기반 후코팅 보정 도입 및 genome classifier 가중치 재학습.