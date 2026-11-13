# 🎬 MVTI — MBTI 기반 영화 추천 시스템

> 희소한 영화 평가 데이터에서 **MBTI 기반 이웃 필터링**과 **Pearson 협업 필터링(CF)**, **인기 기반 Fallback**을 결합한 개인화 영화 추천 시스템입니다.

## 1. Project Overview

사용자의 MBTI와 영화 평점을 활용해 Top-10 영화를 추천하는 백엔드(Flask + Firestore)와 추천 알고리즘(Pearson CF + MBTI 필터링 + Fallback)을 구현했습니다. KMRD(한국 영화 평점) 기반 오프라인 평가에서 인기 베이스라인·협업 필터링·MBTI 이웃 탐색 전략(A/B/C/D)을 10개 시드로 비교하고, 추천 무결성(중복·재추천·개수)을 검증했습니다.

### 근거 수준 표기

| 표기 | 의미 |
|---|---|
| ✅ Measured | 저장소 코드/결과 파일로 재현된 실험 결과 |
| 📄 Reported | 오프라인 실험으로 산출한 결과이나, 재현 스크립트·결과 파일이 이 저장소에 없음 |
| 🧮 Estimated | 가정에 기반한 이론적 계산 (실측 아님) |
| 🔲 Not Measured | 측정하지 않음 |
| 💡 Hypothesis | 해석·가설, 검증되지 않음 |

### Key Findings

| 발견 | 근거 수준 | 상세 |
|---|---|---|
| Bayesian 인기 추천이 세 지표 모두 가장 높음 — P@10 3.60% / R@10 2.60% / HitRate@10 30.67% (CF 2.57/2.35/22.00%, Hybrid 3.33/2.41/28.33%) | 📄 Reported | [§5 · 표 1](#5-offline-evaluation) |
| MBTI 독립 효과 미확인 — 시드 단위 P@10·HitRate@10 유의(Holm), Recall@10·사용자 단위·무작위 그룹(D) 비유의 | 📄 Reported | [§5 · 표 2](#5-offline-evaluation) |
| 추천 공백의 주원인은 후보 카탈로그 범위 한계 — 후보 커버리지 55.15%(영화 기준) | 📄 Reported | [§6 · Candidate Coverage](#6-analysis--troubleshooting) |
| 서빙 구조는 확장성 개선 필요 — 요청마다 3개 컬렉션 전체 조회, 이론상 요청당 5,031,290 reads, 10만 요청 약 \$301,877 | 🧮 Estimated | [§7 · Serving](#7-serving--scalability) |

### 프로젝트 이력 구분

| 구분 | 내용 | 검증 가능 여부 |
|---|---|---|
| **Original Project** | 2021년 가천대학교 컴퓨터공학과 종합프로젝트, Android(Kotlin) + Flask 앱 구현 | Flask 부분은 본 저장소에서 재구현됨 |
| **Offline Reconstruction & Evaluation** | KMRD 기반 데이터 재구성, 추천 알고리즘 비교, 통계 분석 | 평가 산출물(표 1·표 2)은 본 저장소 코드로 재현 불가 |

> ⚠️ 본 결과는 오프라인 평가·이론적 추정이며, 온라인 A/B·대규모 부하 테스트 결과가 아닙니다.

## 2. Dataset

KMRD(한국 영화 평점) 기반, 2021-09-30 스냅샷, 평점 0 제외.

| 항목 | 전체 | 오프라인 평가 |
|---|---:|---:|
| 평점 레코드 | 4,899,257 | 3,880 |
| 사용자 | 86,457 (ratings 기준) | 30 (MBTI 연결) |
| 영화 | 45,978 | 2,350 |

<!-- VERIFY: 전체 데이터 규모(4,899,257 / 86,457 / 45,978)와 오프라인 평가 서브셋(3,880 / 30 / 2,350)은 본 저장소 코드·데이터 파일에서 확인되지 않음 -->

- 평가 데이터: 사용자당 평균 평점 129.33, 사용자별 최소 51, 사용자-영화 중복 0건
- 오프라인 평가 희소도: $1 - \frac{3880}{30 \times 2350} \approx 94.50\%$. 전체 데이터 희소도는 별도 검증 필요.
- Firestore `users` 컬렉션 문서 수(86,055)와 ratings 고유 사용자 수(86,457)가 다릅니다 — 아래 각주 참조.

> **사용자 수 집계 기준 각주** — "사용자 86,457"은 평점(ratings) 레코드의 고유 사용자 수이고, "86,055"는 Firestore `users` 컬렉션 문서 수입니다. 두 값의 차이 원인은 확인 전까지 단정하지 않습니다. <!-- VERIFY: 사용자 수 불일치(86,457 vs 86,055) 원인 미확인 -->

### Split

- 방식: 사용자별 80:20 분할
- Train 3,091 / Test 789, Train·Test 중복 0건
- 시드 10개: 42, 7, 21, 100, 202, 300, 500, 777, 1000, 2026
- Relevant(적중 판정) = 평점 ≥ 8
- Fallback 후보 카탈로그: 선정 30명의 평점을 제외한 독립 데이터로 구성

## 3. Architecture & Recommendation Pipeline

### 구성요소

| 계층 | 구성요소 | 설명 |
|---|---|---|
| API | `app.py`, `src/routes/recommendation.py` | Flask REST API (`/api/recommend`, `/api/ratings`, `/api/movies`, `/health`) |
| 추천 | `src/algorithms/collaborative_filtering.py` | Pearson CF (클래스 기반 · NumPy) |
| 추천 | `src/algorithms/recommender.py` | 함수 기반 추천 엔진 (pandas) |
| 추천 | `src/algorithms/neural_cf.py` | Neural CF (비교 실험용, TensorFlow 선택) |
| DB/Auth | `src/firebase_client.py` | Firestore 조회/저장, Firebase Auth 토큰 검증 |
| 유틸 | `src/utils/data_utils.py`, `src/utils/performance.py` | 분할/희소도/RMSE, 시간·메모리 측정 |
| 설정 | `config.py`, `.env.example` | CF 하이퍼파라미터, 컬렉션명 등 |

### 추천 파이프라인

```mermaid
flowchart TD
    A[Client REST 요청] --> B["/api/recommend"]
    B --> C{평가 수 < 5?}
    C -- 예 --> F[인기 영화 Fallback]
    C -- 아니오 --> D{동일 MBTI 이웃 탐색}
    D -- 유효 이웃 있음 --> E[MBTI First CF]
    D -- 없음 --> G[전체 사용자로 확장]
    G --> E
    E --> H{후보 영화 수집}
    H -- 후보 없음 --> F
    H -- 후보 있음 --> I[평균 중심화 점수 계산 + Top-N]
    I --> J{Top-N 미달?}
    J -- 예 --> F
    J -- 아니오 --> K[추천 응답]
```

전략 식별자: `mbti_cf` / `cf` / `popular` / `empty`

## 4. Recommendation Algorithm

### 구현된 사양

| 항목 | 값 | 근거 수준 |
|---|---|---|
| 최소 공통 평가 수 | 2 | ✅ Measured (`config.py`) — 스윕 실험 없음, 구현 당시 선택값 |
| 이웃 조건 | 양의 상관계수($sim > 0$)만 사용 | ✅ Measured (`collaborative_filtering.py`) |
| 예측식 | 사용자 평균 중심화 | ✅ Measured (코드 구현) |
| 추천 길이 | Top-10 (오프라인 평가) | — |
| Cold-start 임계값 | 5 | ✅ Measured (`config.py`) — 스윕 실험 없음, 구현 당시 선택값 |

<!-- VERIFY: Bayesian 사전(prior)의 m 값은 본 저장소 코드·산출물에서 확인되지 않음 -->
<!-- VERIFY: 'Top-10'은 오프라인 평가 프로토콜 값이며 서빙 기본값(config.py RECOMMEND_TOP_N=20)과 다름 -->

### Pearson Collaborative Filtering

- User-based CF, Pearson 상관계수 기반
- 사용자 평균 중심화 예측: $\hat{r}_{u,m} = \bar{r}_u + \frac{\sum_v \text{sim}(u,v) \cdot (r_{v,m} - \bar{r}_v)}{\sum_v |\text{sim}(u,v)|}$
- 이미 평가한 영화 제외, Top-10

### MBTI 이웃 탐색 4전략 (A/B/C/D)

| 전략 | 정의 |
|---|---|
| A. Global Only | MBTI를 무시하고 전체 사용자에서 이웃 탐색 |
| B. MBTI First | 동일 MBTI 우선, 유효 이웃이 없으면 전체로 확장 |
| C. MBTI Only | 동일 MBTI 그룹에서만 이웃 탐색 |
| D. Random Group | MBTI 그룹 크기 분포를 보존한 무작위 대조군 |

### Popularity Fallback

- Cold start(평가 5개 미만) · 유효 이웃 없음 · 후보 부족 시 인기 영화로 분기/보충
- 인기 기준: Fallback 카탈로그의 평균 평점(또는 네이버 영화 평점) 내림차순
- 5개 임계값은 기존 구현의 분기 조건이며, 스윕 실험 없이 선택된 값입니다.

## 5. Offline Evaluation

### 프로토콜

| 항목 | 값 |
|---|---|
| 데이터 | KMRD 오프라인 평가 서브셋 (3,880 평점 / 30 사용자 / 2,350 영화) |
| Split | 사용자별 80:20 (Train 3,091 / Test 789) |
| 시드 | 10개 (42, 7, 21, 100, 202, 300, 500, 777, 1000, 2026) |
| 지표 | Precision@10, Recall@10, HitRate@10 |
| Relevant | 평점 ≥ 8 |
| 추천 길이 | Top-10 |

### 표 1: Popularity vs CF (후속 평균 중심화 엔진, 10-seed) — 📄 Reported

<!-- VERIFY: 표 1(Bayesian/Hybrid/λ=2) 수치는 본 저장소 코드 및 제공된 평가 산출물 CSV에서 확인되지 않음 -->

| 전략 | P@10 | R@10 | HitRate@10 |
|---|---:|---:|---:|
| Bayesian Popularity | 3.60% | 2.60% | 30.67% |
| Hybrid (CF 25 : Bayesian 75) | 3.33% | 2.41% | 28.33% |
| Mean-centered CF (λ=2) | 2.57% | 2.35% | 22.00% |

- Bayesian이 세 지표 모두 가장 높은 평균으로 산출되었습니다. Hybrid 25:75는 순수 CF보다 높지만 Bayesian보다는 낮습니다. 25:75는 테스트한 가중치 중 Precision이 가장 높을 뿐, 검증된 비율은 아닙니다.

> 표 1과 표 2는 엔진·조건이 달라 직접 비교하지 않습니다.

### 표 2: MBTI Ablation A/B/C/D — 📄 Reported

<!-- VERIFY: 표 2의 B/C/D 수치는 제공된 평가 산출물 CSV에서 미확인 (A는 multi_seed_min2_summary.csv에서 확인) -->

| 전략 | P@10 | R@10 | HitRate@10 |
|---|---:|---:|---:|
| A. Global Only | 0.70% | 0.484% | 7.00% |
| B. MBTI First | 1.40% | 0.997% | 11.67% |
| C. MBTI Only | 1.13% | 0.831% | 9.00% |
| D. Random Group | 0.894% | 0.574% | 8.30% |

- B가 4전략 중 가장 높은 평균으로 산출되었습니다.
- B vs A: 시드 단위 비교에서 P@10·HitRate@10은 Holm 보정 후 유의, Recall@10은 비유의. 사용자 단위 비교는 세 지표 모두 비유의.
- B vs D: 평균은 B가 높으나 Holm 보정 후 p-value Precision .0687 / Recall .0932 / HitRate .0644, 시드 우세 횟수 7/10 / 7/10 / 8/10로 통계적 유의성은 확인되지 않았습니다. <!-- VERIFY: p-value·시드 우세 횟수는 제공된 평가 산출물 기준, 본 저장소에서 재현되지 않음 -->
- 결론: "MBTI 정보가 무작위 그룹보다 성능을 독립적으로 향상시킨다"는 가설은 확인되지 않았습니다. (한계 상세: [Limitations](#8-limitations--next-steps))

### Evaluation Integrity — 📄 Reported

- 무결성 검증: 15개 항목 통과, 실패 0건 (중복 추천, Train 재추천, 추천 개수·순위, Ground Truth 대조, 추천 출처 CF/Fallback 검증) <!-- VERIFY: 무결성 검증 스크립트는 본 저장소에 없음 -->

## 6. Analysis & Troubleshooting

### Candidate Coverage — 📄 Reported

- 전체 고유 관련 영화 388개 중 214개 포함 = **55.15%** (영화 기준)
- 사용자-영화 관련 쌍 기준 58.24%
- 해석: 추천 공백의 원인은 Fallback 실패가 아니라 카탈로그 범위 한계입니다. (한계 상세: [Limitations](#8-limitations--next-steps))

### Hit Concentration / 반복 적중 — 📄 Reported

- A(Global Only): 21 hit events / 18 unique user-movie pairs (반복 3건)
- C(MBTI Only): 34 hit events / 17 unique pairs (반복 17건)
- C 적중의 85.29%가 상위 3명 사용자에게 집중

### 💡 Hypothesis — Why CF < Popularity (검증되지 않은 가설)

- 평가 사용자 30명, 희소도 94.50%, 사용자당 평균 평점 129.33, 최소 공통 평가 수 2, 후보 커버리지 55.15% 조건에서 공통 평가가 드문 사용자 간 유사도는 불안정해져 CF 후보가 제한될 가능성이 있습니다.
- 이는 **검증되지 않은 가설**이며 원인 단정이 아닙니다. 검증 방법은 [Next Steps](#8-limitations--next-steps)를 참조합니다.

### Troubleshooting

| ID | 문제 | 발견 수치 | 조치 | 결과/해석 |
|---|---|---|---|---|
| TS-1 | 반복 적중이 성능을 과대평가할 수 있음 | C: 34 hit events vs 17 unique pairs, 상위 3명 85.29% | 반복 이벤트를 독립 사례로 해석하지 않음 | hit event 수와 unique pair 수를 함께 기록해 적중 집중을 확인 |
| TS-2 | 30명×10시드 = 300 관측치를 독립 표본으로 볼 수 없음 | 동일 30명 반복 평가 | 사용자 단위/시드 단위 대응 비교 분리, Holm 보정 | 관측치 수를 표본 수로 해석하지 않고 대응 비교로 해석 |
| TS-3 | 후보 카탈로그가 관련 영화를 다 포함하지 못함 | 214/388 = 55.15%, 쌍 기준 58.24% | Fallback 실패와 구분해 카탈로그 범위 한계로 기록 | 추천 공백 원인을 Fallback 실패가 아닌 카탈로그 범위로 해석 |
| TS-4 | 사용자 수 집계 기준 불일치 | ratings 86,457 vs Firestore users 86,055 | 집계 기준 구분 표기, 원인 단정하지 않음 | ratings 고유 사용자 수와 users 문서 수는 집계 기준이 다름을 명시 <!-- VERIFY: 원인 미확인 --> |

## 7. Serving & Scalability

### Firestore 문서 규모

| 컬렉션 | 문서 수 |
|---|---:|
| ratings | 4,899,257 |
| users | 86,055 |
| movies | 45,978 |
| **합계** | **5,031,290** |

> 🧮 Estimated — 위 문서 수는 Firestore 실데이터 기준 집계로, 본 저장소 코드·결과 파일로 재현되지 않습니다. 평가 데이터 기준 문서 합은 3,880 + 30 + 2,350 = 6,260.

### 이론적 비용 시나리오 (실측 아님)

- 가정: 매 요청마다 세 컬렉션 전체 조회 → 요청당 5,031,290 reads (이 가정은 코드로 확인됨: `firebase_client.get_all_*` → `.stream()` 전체 조회)
- 100,000회 요청: 503,129,000,000 reads (약 5,031억)
- 단가 \$0.06 / 100,000 reads 가정 시 → 약 **\$301,877**

| 지표 | 상태 |
|---|---|
| 요청당 Read (실측) | 🔲 Not Measured — 위 요청당 5,031,290 reads는 이론적 추정 |
| 응답시간(지연시간) | 🔲 Not Measured |
| P95 / P99 | 🔲 Not Measured |
| 처리량 | 🔲 Not Measured |

> ⚠️ 위 비용 수치는 **이론적 추정**이며 실제 부하 테스트·실측 결과가 아닙니다.

### 개선 방향 (미구현)

구현되지 않은 개선 방향은 [Next Steps](#8-limitations--next-steps)에 통합했습니다. 적용 성과·측정값은 없습니다.

## 8. Limitations & Next Steps

### Limitations

- 평가 사용자 30명 (일반화 한계)
- Bayesian이 CF보다 평균적으로 높음 (희소 데이터에서 인기 베이스라인 강세)
- MBTI 독립 효과 미확인 (사용자 단위·무작위 대조군 대비 비유의)
- 후보 커버리지 55.15% (카탈로그 범위 한계)
- 표 1·표 2·커버리지 수치는 본 저장소에서 재현되지 않음 (재현 스크립트·결과 파일 없음)
- Train 평점이 충분해 Cold-start(<5) 분기는 오프라인 평가에서 검증되지 않음 <!-- VERIFY: Cold-start(<5) 분기의 오프라인 평가 검증 여부 미확인 -->
- 온라인 A/B 테스트·대규모 부하 테스트 미수행
- 무작위 분할(시간 순서 평가 미수행)

### Next Steps

1. 전체 사용자 평가 + 사용자 단위 신뢰구간
2. Item-based CF·MF baseline 추가
3. Leave-last-out 시간 기반 평가
4. 커버리지 개선·인기 편향 분석
5. Firestore 조회 범위 축소·배치 사전 계산 (유사 사용자 Top-K·인기 점수 사전 계산, 추천 후보·결과 캐싱, 비동기 추천 생성·갱신 포함)
6. 요청당 Read·지연시간 실측

## 9. My Role & Repository

### 역할

| 축 | 내용 |
|---|---|
| 팀장 | 기술 스택·아키텍처 선정, 일정 관리, 역할 분담 |
| Backend | Flask REST API, Firebase 연동, 에러 처리 |
| Database | Firestore 스키마 설계 (`users` / `movies` / `ratings`) |
| 추천 알고리즘 | Pearson CF + MBTI 필터링 + Cold-start/Fallback 설계·구현 |

- 프로젝트: 2021.09.01–2021.11.08, 가천대학교 컴퓨터공학과 종합 프로젝트, 3인 팀
- 스택: Python Flask, Firebase Firestore, Firebase Authentication, Android(Kotlin)

### 실행 방법

```bash
# mvti-backend 디렉터리 기준
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # macOS/Linux: cp .env.example .env
python app.py                    # Flask 서버 기동 + /health (평가 표 재현 아님)
```

- `pytest -v` — 단위 테스트 실행 (모킹·합성 기반 검증용, 표 1·표 2 재현 아님) <!-- VERIFY: pytest 실행 결과 미확인 -->
- `python experiments/run_experiments.py` — RMSE/희소도 실험 (데이터 미지정 시 합성 데이터, 실측 아님)
- `python experiments/grid_search_k.py` — 이웃 수 K 그리드 서치 (데이터 미지정 시 합성 데이터, 실측 아님)
- 표 1·표 2·커버리지 수치의 재현 스크립트·결과 파일은 이 저장소에 없음 (📄 Reported, [Limitations](#8-limitations--next-steps))

### 디렉터리 구조

```text
mvti-backend/
├── app.py                        # Flask 앱 팩토리 + /health
├── config.py                     # 환경 변수 설정
├── conftest.py                   # pytest 경로 설정
├── requirements.txt
├── src/
│   ├── firebase_client.py        # Firestore/Auth 연동
│   ├── algorithms/
│   │   ├── collaborative_filtering.py   # Pearson CF (클래스 기반)
│   │   ├── recommender.py               # 함수 기반 추천 엔진
│   │   └── neural_cf.py                 # Neural CF (선택)
│   ├── routes/
│   │   └── recommendation.py     # 추천/평점/영화 API
│   └── utils/
│       ├── data_utils.py         # 분할/희소도/RMSE
│       └── performance.py        # 시간·메모리 측정
├── tests/                        # 단위 테스트 (7개 파일, 66개)
├── experiments/                  # RMSE/희소도 실험 스크립트
└── notebooks/                    # 데이터 분석/성능 비교 노트북
```

### 테스트

| 파일 | 테스트 수 | 대상 |
|---|---:|---|
| test_api.py | 9 | REST API (Firebase 모킹) |
| test_cf.py | 14 | Pearson CF 알고리즘 |
| test_features.py | 9 | 인증/검색/이력/Neural CF 게이트 |
| test_firebase.py | 10 | Firebase 연동 (SDK 모킹) |
| test_neural_cf.py | 2 | Neural CF (TF 미설치 시 skip) |
| test_performance.py | 6 | 시간·메모리 측정 유틸 |
| test_recommender.py | 16 | 함수 기반 추천 엔진 |
| **합계** | **66** | — |

<!-- VERIFY: 위 테스트 수는 테스트 코드 함수 기준이며, pytest 실제 실행 결과는 미확인 -->

### API

| Method | Endpoint | 설명 |
|---|---|---|
| GET/POST | `/api/recommend` | 영화 추천 (user_id, top_n) |
| GET | `/api/ratings/<user_id>` | 사용자 평점 조회 |
| POST | `/api/ratings` | 평점 등록 |
| GET | `/api/movies` | 영화 검색/목록 (`?q=제목`) |
| GET | `/api/movies/<movie_id>` | 영화 상세 |
| GET | `/health` | 헬스 체크 |

### 설정 (환경 변수)

| 기능 | 활성화 | 기본값 |
|---|---|---|
| 인증(ID 토큰 검증) | `AUTH_REQUIRED=1` | 0 (토큰 있으면 검증) |
| Neural CF 경로 | `CF_USE_NEURAL=1` (TensorFlow 필요) | 0 |
| 추천 이력 저장 | `SAVE_RECOMMENDATION_HISTORY=1` | 0 |

