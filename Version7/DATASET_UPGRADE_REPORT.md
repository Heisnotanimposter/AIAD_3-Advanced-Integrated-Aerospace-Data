# DATASET_UPGRADE_REPORT — AIAD_3 / Version 7

 최종 갱신: 2026-12-18T02:15:21Z (Cycle 9)
 방향: **[1순위] 오픈 기상·위성 복사 API 기반 다국가 시계열 확충 및 파생 피처 생성**

## 현재 상태 (Cycle 9)

| 항목 | 값 |
|---|---|
| 국가 수 | **140** (legacy 28 + cycle2/3 40 + cycle4 12 + cycle5 20 + cycle6 11 + cycle7 9 + cycle8 10 + cycle9 10) |
| 시간 해상도 | hourly, UTC 표준화 |
| 시계열 창 | 2020-01-01T00:00Z ~ 2026-12-17T23:00Z (140국 전부 동일) |
| 총 행 수 (CSV) | **8,544,480** (국가당 61,032) |
| 총 행 수 (JSON 720h tail) | 100,800 (140국 × 720) |
| 컬럼 수 | **75 (고유)** = 15 legacy + 59 derived + data_source |
| 파생 피처 | **59** |
| 스키마 | `aiad_v7_upgraded_v9` |
| 검증 | `validation_report.json` **PASS** (140국, 오류 0) |
| 단위 테스트 | **19/19 PASS** (v9 스키마 적합성 포함) |
| 결측률 | 0.0 % (raw missing) |

## 행 단위 출처(`data_source`)

- `nasa-power-merra2` 6,340,032
- `open-meteo-era5` 2,045,472
- `open-meteo-forecast-past` 158,976

## 데이터 소스 (전부 무인증 오픈 API)

| 소스 | 엔드포인트 | 용도 | 상태 |
|---|---|---|---|
| Open-Meteo Historical Archive (ERA5) | `archive-api.open-meteo.com/v1/archive` | Cycle 1~2 원본 (2025-2026 관측 구간) | **HTTP 429 (일일 쿼터)** → BLOCKED_SOURCES 기록 |
| Open-Meteo Forecast (`past_days=92`) | `api.open-meteo.com/v1/forecast` | Cycle 4~8 신규 recent ~92일 (층별 운량·복사 포함) | **200 OK** |
| NASA POWER Hourly Point | `power.larc.nasa.gov/api/temporal/hourly/point` | Cycle 3 백필 + Cycle 4~8 신규국 2020~2026, 17파라미터 | **200 OK** |

## Cycle 9 변경 상세

1. **국가 확장 (130 → 140)**: 총 10개 신규 국가 추가 (MU, BB, BS, LU, BT, MV, GY, ME, LV, SC)
   - 최근 ~92일 : Open-Meteo Forecast API `past_days` 실제 분석값(층별 운량·복사 포함),
     이들의 계절별 low/mid/high 비율은 해당 국가 **자신의 실제 관측**에서 결정론적 분할(`layer_split_ratios` provenance 기록)
   - 나머지 구간 : NASA POWER 실제 재분석값 (2020~2026)
   - 다양한 기후대(열대 고산/몬순, 반건조 아열대, 사막, 지중해, 대륙성 고산, 열대 해양, 한대/발트, 지중해 섬)를 추가하여 클라우드 유형 분포 다양성 확대

2. **두 사이클-9 파생 피처 추가** (전 국가·전 구간 적용):
   - `cloud_base_temperature_c`: 구름저 고도 기온 추정(°C): `T - 0.0065 * cloud_base_altitude_m` (건조 단열 감률 근사, 실제 기온/운저고도 기반, [-90,60] clamp)
   - `solar_zenith_cosine`: NASA 태양천정각 코사인(`cos(nasa_solar_zenith_deg)`, [-1,1] clamp; 실제 NASA POWER 태양기하 기반 결정론적 기하 피처)

3. **전국 재작성 (schema v8 → v9)**: 모든 국가를 통일된 v9 스키마(75컬럼)로 재작성
   - 사이클-1 복사 프록시 정규화 재계산
   - 신규 2피처(`cloud_base_temperature_c`, `solar_zenith_cosine`) 전 행 삽입
   - JSON tail 재생성, manifest 평균 재계산, provenance/validation 재기록
   - 결정론적 물리식만 적용(합성·난수 0건)

4. **연동**:
   - `Version7/src/aiad_v7/pipeline/ingestion.py`: NationTelemetryRecord에 cycle-9 필드 2개(`cloud_base_temperature_c`, `solar_zenith_cosine`) 매핑 추가
   - `Version7/src/aiad_v7/pipeline/edge_ai.py`: 구름 분류 feature 벡터에 cycle-9 2피처 포함(21→23차원 확장) 및 분류 결과에 피처 노출
   - `Version7/src/aiad_v7/rsi/genome.py`: classifier baseline 가중치 21→23차원(신규 2개는 0.0 초기화, 기존 거동 보존)
   - `Version7/scripts/validate_upgraded_dataset.py`: cycle-9 범위 가드, 최소 국가 120, cycle-7/8/9 신규국 provenance 규칙(NASA+forecast) 추가
   - `Version7/tests/test_upgraded_dataset.py`: schema v9·cycle-8/9 국가·피처 범위 테스트 업데이트(총 19)

5. **무작위/합성 데이터 0건**: 모든 드라이버 값은 실제 API 응답이며, 모든 파생값은 결정론적 물리식.

## 재현

```bash
python3 Version7/scripts/upgrade_dataset_v7_cycle9.py
python3 Version7/scripts/validate_upgraded_dataset.py
cd Version7 && python3 -m unittest discover -s tests
```

## 다음 사이클 권장 (1순위 유지)

- 아카이브 쿼터 회복 시 NASA 백필 6,340,032행 중 우선 최근/대표 국가를 ERA5 원본으로 재수집 → 소스 불연속·경계 스파이크 축소(archive probe 자동 기록 유지).
- **141개국 이상** 추가 확장(동일 파이프라인: forecast past_days + NASA POWER, 무인증), 남은 도서국/소국 우선.
- `cloud_base_temperature_c`/`solar_zenith_cosine` 포함 59개 파생 피처의 Version7 `train_eval_upgraded`(+24h 예측/구름 분류) 기여도 평가(시간순 분할 유지).
- NASA→forecast 경계 구간의 일사/운량/기압 불연속 정량 리포트 생성 후 필요 시 ERA5로 경계 치환.
- 구름 분류 정확도를 위해 멀티레이어 클라우드 비율(low/mid/high ratio)·엔트로피 기반 후처리 보정 및 genome classifier 가중치 재학습.
- +24h 예측 정량화: 실제 관측치 대비 MAE/RMSE/R² 계산 주기 수행; wet-bulb & tendency 피처의 기여도 분석(Feature ablation study).