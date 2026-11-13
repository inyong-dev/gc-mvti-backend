"""MVTI Flask 백엔드 설정 모듈.

환경 변수(.env)에서 설정 값을 읽어 단일 ``Config`` 객체로 제공한다.
비밀값(서비스 계정 키 등)이 코드에 하드코딩되지 않도록 하는 것이 목적이다.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

try:
    from dotenv import load_dotenv

    # 이미 설정된 환경 변수는 덮어쓰지 않음(override=False)
    load_dotenv(override=False)
except ImportError:  # python-dotenv 미설치 환경(예: 일부 CI) 대비
    pass


def _get_int(name: str, default: int) -> int:
    """환경 변수를 정수로 변환해 반환. 변환 실패 시 기본값 사용."""
    raw = os.getenv(name)
    try:
        return int(raw) if raw is not None else default
    except (TypeError, ValueError):
        return default


def _get_float(name: str, default: float) -> float:
    """환경 변수를 실수로 변환해 반환. 변환 실패 시 기본값 사용."""
    raw = os.getenv(name)
    try:
        return float(raw) if raw is not None else default
    except (TypeError, ValueError):
        return default


@dataclass
class Config:
    """애플리케이션 전역 설정 컨테이너."""

    # Flask
    debug: bool
    host: str
    port: int

    # Firebase 자격 증명
    firebase_service_account_key: Optional[str]
    firebase_credentials_json: Optional[str]

    # Firestore 컬렉션 이름
    users_collection: str
    movies_collection: str
    ratings_collection: str

    # 협업 필터링 하이퍼파라미터
    cf_min_common_items: int
    cf_min_similarity: float
    cf_n_neighbors: int
    recommend_top_n: int
    cf_use_mbti: bool
    cf_cold_start_threshold: int

    # 인증 / Neural CF / 추천 이력
    auth_required: bool
    recommendations_collection: str
    save_recommendation_history: bool
    cf_use_neural: bool
    neural_epochs: int

    @classmethod
    def from_env(cls) -> "Config":
        """환경 변수에서 설정을 읽어 Config 인스턴스를 생성한다."""
        return cls(
            debug=os.getenv("FLASK_DEBUG", "0") == "1",
            host=os.getenv("HOST", "0.0.0.0"),
            port=_get_int("PORT", 5000),
            firebase_service_account_key=os.getenv("FIREBASE_SERVICE_ACCOUNT_KEY"),
            firebase_credentials_json=os.getenv("FIREBASE_CREDENTIALS_JSON"),
            users_collection=os.getenv("FIRESTORE_USERS_COLLECTION", "users"),
            movies_collection=os.getenv("FIRESTORE_MOVIES_COLLECTION", "movies"),
            ratings_collection=os.getenv("FIRESTORE_RATINGS_COLLECTION", "ratings"),
            cf_min_common_items=_get_int("CF_MIN_COMMON_ITEMS", 2),
            cf_min_similarity=_get_float("CF_MIN_SIMILARITY", 0.0),
            cf_n_neighbors=_get_int("CF_N_NEIGHBORS", 20),
            recommend_top_n=_get_int("RECOMMEND_TOP_N", 20),
            cf_use_mbti=os.getenv("CF_USE_MBTI", "1") == "1",
            cf_cold_start_threshold=_get_int("CF_COLD_START_THRESHOLD", 5),
            auth_required=os.getenv("AUTH_REQUIRED", "0") == "1",
            recommendations_collection=os.getenv(
                "FIRESTORE_RECOMMENDATIONS_COLLECTION", "recommendations"
            ),
            save_recommendation_history=os.getenv("SAVE_RECOMMENDATION_HISTORY", "0") == "1",
            cf_use_neural=os.getenv("CF_USE_NEURAL", "0") == "1",
            neural_epochs=_get_int("NEURAL_EPOCHS", 20),
        )


# 애플리케이션 전역에서 공유되는 설정 싱글턴
config = Config.from_env()
