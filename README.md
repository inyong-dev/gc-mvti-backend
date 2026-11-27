# 🎬 MVTI

**MBTI 성향과 사용자 평점 데이터를 결합한 영화 추천 백엔드**

> 2021.09.01 – 2021.11.09 | 가천대학교 컴퓨터공학과 종합프로젝트 | 3인 팀

**`Role`** 팀장 · 백엔드 · 추천 알고리즘 · DB 설계 <br>
**`Tech Stack`** `Python` `Flask` `Firebase Authentication` `Firestore` `pytest`

평점 이력이 부족한 사용자에게도 추천 후보 문제를 대응하기 위해, <br>
**[MBTI 기반 이웃 탐색] → [Pearson 협업 필터링] → [인기순 Fallback]** 순서로 동작하는 추천 API 구현. <br>

---

## 한눈에 보기

| 항목 | 내용 |
|---|---|
| 담당 역할 | 추천 알고리즘 구현, Firestore 스키마 설계, REST API 개발, Firebase 인증 연동, 평가 스크립트 작성 |
| 팀 구성 | 3인 팀 (팀장 / 백엔드·추천 알고리즘 담당) |
| 평가 데이터 | KMRD 기반 사용자 30명, 평점 3,880건 |
| 주요 결과 | Precision@10: MVTI 1.50% / 인기순 1.33% / Global CF 0.70% |
| 평가 한계 | 사용자 30명 규모, Cold Start 구간 성능 미측정, 인기순 대비 통계적 우위 미입증 |

## 주요 화면

| 로그인 화면 | 회원 가입 화면 | MVTI 설정 화면 | 메인 화면 | 영화 검색 화면 | 평점 화면 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| <img width="824" height="1200" alt="Image" src="https://github.com/user-attachments/assets/77c69819-f096-4f3e-be25-16002ff56061" /> | <img width="824" height="1200" alt="Image" src="https://github.com/user-attachments/assets/88cc8e8c-a9ba-41a8-acd8-658c030c80f9" /> | <img width="600" height="1000" alt="Image" src="https://github.com/user-attachments/assets/a82fc29c-55ad-44c1-bbb5-7cb3ef78c138" /> | <img width="896" height="1200" alt="Image" src="https://github.com/user-attachments/assets/665456ac-d0de-459c-a940-ca340c320569" /> | <img width="880" height="1187" alt="Image" src="https://github.com/user-attachments/assets/441c52e8-aef4-4677-a379-9333b4c1cac0" /> | <img width="894" height="1200" alt="Image" src="https://github.com/user-attachments/assets/d1600769-8ed2-44b5-b427-a496d1a96a80" /> |

---

## 🎯 1. 문제와 접근

**문제:** 협업 필터링은 사용자 평점 데이터가 희소하거나 신규 사용자의 평점 이력이 부족한 경우, 유사 사용자 탐색과 추천 후보 생성에 어려움이 있음.

- **이웃 탐색:** 동일 MBTI 사용자를 우선 탐색하고 Pearson 상관계수로 유사도 계산
- **추천 생성:** 유사도 가중치를 반영한 협업 필터링
- **Fallback:** 평점 5개 미만이거나 유효 이웃이 없으면 인기 영화 추천

---

## 🏗 2. 시스템 아키텍처

<img width="700" alt="MVTI_System_Architecture_simple" src="https://github.com/user-attachments/assets/91a92912-3a65-4744-bb58-dd82345562ff" />

| 구성 요소 | 선택 기술 | 선택 이유 |
|---|---|---|
| 백엔드 | Python Flask | 영화 추천 및 사용자·영화·평점 관리를 위한 REST API 개발 |
| 인증 | Firebase Authentication | 사용자 인증 및 ID Token 발급, Flask 서버에서 토큰 검증 |
| 데이터베이스 | Cloud Firestore | 사용자, 영화, 평점 데이터의 저장 및 조회 |
| 외부 API | Naver Movie API | 영화 검색 및 영화 정보 조회 |

---

## 🔀 3. 추천 흐름

<img width="500" alt="MVTI_Recommendation_Flow" src="https://github.com/user-attachments/assets/774c5c8e-2432-4858-8063-0ce5ec8b2f4d" />

1. **Cold Start 처리:** 평점이 5개(`MIN_RATINGS`) 미만이면 협업 필터링 대신 인기 영화를 추천합니다.
2. **이웃 탐색:** 동일 MBTI 사용자를 대상으로 Pearson 상관계수를 계산하고, 상관계수가 0보다 큰 사용자를 이웃으로 선택합니다.
3. **탐색 범위 확장:** 동일 MBTI 그룹에서 유효 이웃을 찾지 못하면 전체 사용자로 탐색 범위를 확장합니다. 전체 사용자에서도 유효 이웃이 없으면 인기 영화를 추천합니다.
4. **추천 후보 생성:** 이웃 사용자의 평점을 유사도로 가중해 영화별 추천 점수를 계산합니다.
5. **후보 보충 및 정렬:** CF 후보가 `top_n`보다 적으면 인기 영화로 부족한 후보를 보충하고, 기평가 영화와 중복 후보를 제거한 뒤 추천 점수 내림차순으로 정렬합니다.

---

## 🛠 4. 문제 해결 기록

| 번호 | 문제 | 대응 및 검증 | 한계 |
|---|---|---|---|
| 4-1 | 평점 이력이 부족한 사용자의 추천 후보 부족 | MBTI 그룹 인기 영화로 Fallback 적용 및 CF 후보 보충 | Cold Start 구간 추천 성능 미측정 |
| 4-2 | 반복 분할과 사용자 단위 검정 결과의 차이 | 두 검정 결과를 비교하고 사용자 단위 대응표본 검정을 중심으로 해석 | 사용자 30명 규모로 일반화에 한계 |

<details>
<summary><b>4-1. 평점 이력이 부족한 사용자의 추천 후보 부족</b></summary>

- **문제:** 평점 이력이 부족하면 협업 필터링에 필요한 유사 사용자와 추천 후보를 확보하기 어렵습니다.
- **해결:**
  - 평점 5개 미만: MBTI 그룹 인기 영화로 Fallback 처리
  - CF 후보가 Top-N보다 적은 경우: 인기 영화로 부족한 후보 보충
- **검증 및 한계:** 평점 4개와 5개인 사용자의 추천 경로가 각각 Fallback과 협업 필터링으로 분기되는지 테스트. 다만 평가 데이터의 모든 사용자는 Train 평점이 40개 이상이므로 Cold Start 구간의 추천 성능은 측정하지 못함.

</details>

<details>
<summary><b>4-2. 검정 단위에 따른 통계적 해석 차이</b></summary>

- **문제:** MBTI 우선 탐색의 Precision@10(1.40%)이 Global CF(0.70%)보다 높았지만, 검정 단위에 따라 통계적 유의성 판단이 상이함.
- **원인:** 10개 시드는 동일한 30명의 데이터를 반복 분할한 결과이므로, 시드별 결과를 서로 독립적인 표본으로 간주하기 어려움.
- **대응:** 시드 단위와 사용자 단위 대응표본 검정 결과를 비교하고, 사용자 단위 결과를 기준으로 해석
- **검증 및 한계:** 사용자 단위 검정에서 Precision@10의 p-value는 0.112로 통계적으로 유의한 차이를 나타나지 않음. 따라서 MBTI 우선 탐색이 Global CF보다 우수하다는 통계적 근거는 확인되지 않음. 평가 사용자가 30명으로 제한되어 더 많은 데이터로 검증 필요.

</details>

---
## 📊 5. 오프라인 추천 성능 평가

### 5-1. 평가 환경

| 항목 | 설정 |
|---|---|
| 평가 데이터 | KMRD 기반 사용자 30명 (평점 3,880건) |
| 데이터 분할 | 사용자별 Train/Test = 80:20, 10개 시드 반복 |
| 추천 개수 | Top-10 |
| 관련 영화 기준 | Test 평점 8.0 이상 |
| 평가 지표 | Precision@10, Recall@10, HitRate@10 |

### 5-2. 비교 실험 결과

| 구분 | 추천 방식 | Precision@10 |
|---|---|---:|
| Baseline | 인기순 추천 | 1.33% |
| Baseline | Global CF | 0.70% |
| Ablation | MBTI 우선 탐색 | 1.40% |
| **Proposed** | **MVTI 전체 파이프라인** | **1.50%** |

### 5-3. 결과 해석
- MBTI 우선 탐색은 Global CF보다 높은 Precision@10을 기록했으나, 사용자별 Precision@10 차이에 대한 대응표본 검정에서 통계적으로 유의한 차이는 확인되지 않음(검정 결과 p=0.112).
- MVTI 전체 파이프라인도 인기순 추천 대비 높은 Precision@10을 기록했으나, 통계적 우위를 입증하지 못함.

---

## 🗄️ 6. Firestore 컬렉션 구조

<details>
<summary>컬렉션 4개 (펼치기)</summary>

```text
mvti (Firestore)
│
├── users/                          ← 사용자 정보
│   └── {user_id}                   ← 문서 ID = Firebase Auth UID
│       ├── mbti: string            (예: "INTJ")
│       └── id: string              (조회 시 doc.id 매핑 — MBTI 필터링용)
│
├── movies/                         ← 영화 정보
│   └── {movie_id}                  ← 문서 ID = 영화 ID
│       ├── title: string           (영화 제목)
│       ├── userRating: float       (네이버 영화 평점 — 인기 Fallback 기준)
│       └── id: string              (조회 시 doc.id 매핑)
│
├── ratings/                        ← 사용자 영화 평점
│   └── {auto_doc_id}               ← 문서 ID = 자동 생성 (.add())
│       ├── user_id: string         → users/{user_id} 참조
│       ├── movie_id: string        → movies/{movie_id} 참조
│       ├── rating: float           (예: 4.5)
│       └── created_at: timestamp   (SERVER_TIMESTAMP)
│
└── recommendations/                ← 추천 결과 로그 (선택)
    └── {auto_doc_id}               ← 문서 ID = 자동 생성 (.add())
        ├── user_id: string         → users/{user_id} 참조
        ├── strategy: string        (mbti_cf / cf / popular / empty / neural_cf)
        ├── recommendations: list   ([{"movie_id", "score"}, ...])
        ├── top_n: int              (요청 추천 개수)
        └── created_at: timestamp   (SERVER_TIMESTAMP)
```

</details>

---

## 🔌 6. API 명세

<details>
<summary>엔드포인트 7개 (펼치기)</summary>

**인증 방식**
- Firebase ID Token을 `Authorization: Bearer <token>` 헤더로 전달
- 기본값(`AUTH_REQUIRED=0`): 토큰이 있으면 검증하고, 없으면 인증 없이 요청 허용
- 필수 설정(`AUTH_REQUIRED=1`): 유효한 토큰 필수
- 토큰이 전달된 요청의 사용자 식별은 요청 본문의 `user_id`가 아닌 토큰의 Firebase UID(`g.uid`)를 기준으로 처리

| Method | Path | 인증 | 설명 |
|---|---|---|---|
| GET | `/api/recommend` | 선택 | 추천 조회. `user_id`(필수), `top_n` 기본 값 20 |
| POST | `/api/recommend` | 선택 | 요청 본문으로 추천 조회 (`user_id`, `top_n`) |
| GET | `/api/movies` | 없음 | 영화 검색 및 목록 조회. `?q=제목` |
| GET | `/api/movies/<movie_id>` | 없음 | 영화 상세 조회 |
| GET | `/api/ratings/<user_id>` | 선택 | 사용자 평점 목록 조회. 토큰 UID와 경로의 `user_id`가 다르면 403 반환 |
| POST | `/api/ratings` | 선택 | 사용자 평점 등록. 토큰이 있으면 `g.uid`를 사용자 ID로 적용 |
| GET | `/health` | 없음 | 헬스 체크 |

> ⚠️ **보안상 주의**
> 기본값(`AUTH_REQUIRED=0`)에서는 토큰이 없는 요청도 허용하며, 요청에 포함된 `user_id`를 그대로 사용함. 따라서 비인증 상태에서는 다른 사용자의 평점 조회 및 추천 조회, 다른 사용자 명의의 평점 등록이 가능할 수 있음. 외부 공개 환경에서는 `.env`에 `AUTH_REQUIRED=1`을 설정해 인증을 필수화해야 함.

</details>

---


## ▶️ 7. 실행 방법

<details>
<summary>펼치기</summary>

**요구사항:** Python (`requirements.txt`의 고정 버전과 호환되는 버전), Firebase 서비스 계정 키 (미설정 시 추천·평점·영화 관련 API 사용 불가)

```bash
cd mvti-backend
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env
```

`.env`에 Firebase 자격 증명을 둘 중 하나로 설정합니다. 키 파일은 저장소에 커밋하지 마세요.

```ini
FIREBASE_SERVICE_ACCOUNT_KEY=./firebase-service-account.json   # 키 파일 경로
# FIREBASE_CREDENTIALS_JSON={...}                              # 또는 인라인 JSON
PORT=5000                                                      # 기본값
```

```bash
python app.py                                          # http://localhost:5000
curl http://localhost:5000/health                      # {"status":"ok"}
curl "http://localhost:5000/api/recommend?user_id=<user_id>&top_n=10"
pytest -v
```

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `AUTH_REQUIRED` | 0 | 1이면 Firebase 토큰 필수 |
| `CF_USE_MBTI` | 1 | MBTI 우선 이웃 탐색 사용 |
| `SAVE_RECOMMENDATION_HISTORY` | 0 | 추천 이력 저장 |

**실험 스크립트** (`--data`나 Firebase 자격 증명이 없으면 합성 데이터로 실행되며, 이 경우 실측이 아닙니다)

```bash
python experiments/run_experiments.py --data ratings.json --top-k 20 --seed 42
```

</details>


## ▶️ 8. 실행 방법

<details>
<summary>펼치기</summary>

**요구사항:** Python (`requirements.txt`의 고정 버전과 호환되는 버전), Firebase 서비스 계정 키

```bash
# 프로젝트 폴더 이동 및 가상환경 생성
cd mvti-backend
python -m venv .venv

# 가상환경 활성화 (Windows)
.venv\Scripts\activate

# macOS / Linux
# source .venv/bin/activate

# 패키지 설치 및 환경변수 파일 생성
pip install -r requirements.txt
copy .env.example .env
```

`.env`에 Firebase 자격 증명을 다음 두 가지 방식 중 하나로 설정합니다. 서비스 계정 키 파일은 저장소에 커밋하지 않습니다.

```ini
FIREBASE_SERVICE_ACCOUNT_KEY=./firebase-service-account.json
# FIREBASE_CREDENTIALS_JSON={...}
PORT=5000
AUTH_REQUIRED=0
CF_USE_MBTI=1
SAVE_RECOMMENDATION_HISTORY=0
```

| 환경변수 | 기본값 | 설명 |
|---|---|---|
| `AUTH_REQUIRED` | 0 | 1이면 Firebase ID Token 인증 필수 |
| `CF_USE_MBTI` | 1 | MBTI 우선 이웃 탐색 사용 |
| `SAVE_RECOMMENDATION_HISTORY` | 0 | 추천 이력 저장 |

```bash
# 서버 실행
python app.py

# 헬스 체크
curl http://localhost:5000/health

# 추천 조회
curl "http://localhost:5000/api/recommend?user_id=<user_id>&top_n=10"

# 테스트 실행
pytest -v

# 오프라인 추천 실험
python experiments/run_experiments.py --data ratings.json --top-k 10 --seed 42
```

> ⚠️ 실험 스크립트는 `--data` 또는 Firebase 자격 증명이 없으면 합성 데이터로 실행될 수 있음. 합성 데이터 기반 결과는 실제 데이터 기반 실측 성능으로 해석할 수 없음.

</details>

---

## 📝 8. 회고

- **잘한 점:** MBTI가 추천 성능에 미치는 영향을 가설로 설정하고, 대조군과 비교 실험 및 통계 검정을 통해 검증함. 기대와 다른 결과도 그대로 기록하고 해석함.
- **아쉬운 점:** 사용자 30명 규모로 평가해 결과를 일반화하는 데 한계가 있었음. 또한 검정 단위에 따라 통계적 해석이 달라질 수 있음을 경험하며, 데이터의 독립성과 적절한 분석 단위 설정의 중요성을 확인함.
- **향후 개선:** 더 큰 규모의 MBTI 포함 데이터로 재검증하고, MBTI 기반 이웃 우선 탐색뿐 아니라 MBTI 유사도를 추천 점수에 가중치로 반영하는 방식도 비교 실험할 계획임.