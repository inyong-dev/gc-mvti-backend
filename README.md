# MVTI Flask Backend

MBTI 기반 영화 추천 시스템(MVTI)의 Flask 백엔드 재구현 프로젝트.

- 기간: 2021.09 ~ 2021.11
- 목적: 사용자의 MBTI와 영화 평가를 기반으로 개인화된 영화 추천
- 데이터 규모: 사용자 30명, 영화 150,000개, 평가 600건

## 기술 스택

| 구분 | 기술 |
| --- | --- |
| Backend | Python 3.8+, Flask 2.0+ |
| Database | Firebase Firestore |
| Authentication | Firebase Authentication |
| ML/DL | NumPy, Pandas, Scikit-learn, TensorFlow 2.x (Neural CF) |
| Testing | Pytest |
| Performance | psutil, time |

## 디렉토리 구조

```
mvti-backend/
├── app.py                 # Flask 앱 메인
├── config.py              # 설정 파일
├── requirements.txt       # 의존성
├── .env.example           # 환경 변수 예시
├── conftest.py            # pytest 전역 설정
├── src/
│   ├── firebase_client.py # Firebase 연동
│   ├── algorithms/
│   │   ├── collaborative_filtering.py  # CF 알고리즘 (Pearson, MBTI, 폴백)
│   │   └── neural_cf.py                # Neural CF (선택)
│   ├── routes/
│   │   └── recommendation.py           # 추천 API
│   └── utils/
│       ├── performance.py              # 성능 측정
│       └── data_utils.py               # 데이터 처리
├── tests/
│   ├── test_cf.py
│   ├── test_firebase.py
│   ├── test_neural_cf.py
│   ├── test_api.py
│   └── test_performance.py
└── notebooks/
    ├── performance_comparison.ipynb    # CF vs Neural CF 비교
    └── data_analysis.ipynb             # 데이터 분석
```

## 시작하기

```bash
# 1) 가상환경 생성 및 활성화
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

# 2) 의존성 설치
pip install -r requirements.txt

# 3) 환경 변수 설정
cp .env.example .env   # Windows: copy .env.example .env
# .env 파일에 Firebase 서비스 계정 키 경로 등 입력

# 4) 실행
python app.py
```

## 테스트

```bash
pytest -v
```

## API 예시

```bash
# 영화 추천 (GET)
curl "http://localhost:5000/api/recommend?user_id=user_1&top_n=10"

# 영화 추천 (POST)
curl -X POST http://localhost:5000/api/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_1", "top_n": 10}'

# 사용자 평점 조회
curl http://localhost:5000/api/ratings/user_1

# 평점 등록
curl -X POST http://localhost:5000/api/ratings \
  -H "Content-Type: application/json" \
  -d '{"user_id": "user_1", "movie_id": "movie_1", "rating": 4.5}'
```

## 성능 요구사항

- 응답시간: 2초 이내 (목표: ~300ms)
- 추천 성공률: 85% 이상
- 메모리 사용: 50MB 이상 100MB 이하
