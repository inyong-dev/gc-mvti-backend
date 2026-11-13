"""Firebase(Firestore/Auth) 연동 모듈.

Firebase Admin SDK를 프로세스 전역에서 단 하나만 초기화(싱글턴)하고,
인증 검증·데이터 조회/저장 기능을 제공한다.

설계 포인트:
- 싱글턴 패턴: ``init_firebase``가 정확히 한 번만 실행되도록 잠금 + 이중 확인.
- 에러 처리: 외부 SDK 예외를 ``FirebaseError``로 감싸 명확한 메시지로 전달.
- 로깅: 각 작업의 시작/완료/실패를 ``logging``으로 기록해 디버깅을 돕는다.
- 성능: 사용자 배치 조회 시 ``get_all``로 단일 요청 처리해 왕복을 줄인다.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

import firebase_admin
from firebase_admin import auth, credentials, firestore

from config import config

logger = logging.getLogger(__name__)


class FirebaseError(Exception):
    """Firebase 연동 실패를 나타내는 예외 (사용자 친화적 메시지 포함)."""


# 싱글턴 상태
_app_initialized: bool = False
_db: Optional[Any] = None
_init_lock = threading.Lock()


def init_firebase() -> None:
    """Firebase Admin SDK를 싱글턴으로 초기화한다 (멱등성 + 스레드 안전).

    잠금과 이중 확인(double-checked locking)으로 멀티스레드 환경에서도
    정확히 한 번만 초기화되도록 보장한다.
    """
    global _app_initialized, _db

    if _app_initialized:
        return

    with _init_lock:
        if _app_initialized:
            return

        try:
            cred = _build_credentials()
            firebase_admin.initialize_app(cred)
            _db = firestore.client()
            _app_initialized = True
            logger.info("Firebase Admin SDK 초기화 완료")
        except FirebaseError:
            # 자격 증명 오류 등 이미 명확한 메시지를 가진 예외는 그대로 전파
            raise
        except Exception as exc:
            logger.error("Firebase 초기화 실패: %s", exc)
            raise FirebaseError(f"Firebase 초기화에 실패했습니다: {exc}") from exc


def _build_credentials() -> credentials.Certificate:
    """환경 변수로부터 자격 증명 객체를 생성한다."""
    if config.firebase_credentials_json:
        try:
            cred_dict = json.loads(config.firebase_credentials_json)
            return credentials.Certificate(cred_dict)
        except (ValueError, KeyError) as exc:
            raise FirebaseError(
                "FIREBASE_CREDENTIALS_JSON 형식이 올바르지 않습니다."
            ) from exc

    if config.firebase_service_account_key and os.path.exists(
        config.firebase_service_account_key
    ):
        return credentials.Certificate(config.firebase_service_account_key)

    raise FirebaseError(
        "Firebase 자격 증명이 설정되지 않았습니다. "
        "FIREBASE_SERVICE_ACCOUNT_KEY 또는 FIREBASE_CREDENTIALS_JSON 환경 변수를 확인하세요."
    )


def get_db() -> Any:
    """Firestore 클라이언트를 반환한다 (필요 시 초기화)."""
    init_firebase()
    return _db


def verify_id_token(id_token: str) -> Dict[str, Any]:
    """Firebase Auth ID 토큰을 검증하고 디코딩된 클레임을 반환한다."""
    logger.debug("ID 토큰 검증 시작")
    try:
        claims = auth.verify_id_token(id_token)
        logger.info("ID 토큰 검증 성공: uid=%s", claims.get("uid"))
        return claims
    except auth.InvalidIdTokenError as exc:
        logger.warning("유효하지 않은 ID 토큰")
        raise FirebaseError("유효하지 않은 인증 토큰입니다.") from exc
    except auth.ExpiredIdTokenError as exc:
        logger.warning("만료된 ID 토큰")
        raise FirebaseError("인증 토큰이 만료되었습니다.") from exc
    except Exception as exc:
        logger.error("ID 토큰 검증 실패: %s", exc)
        raise FirebaseError(f"토큰 검증에 실패했습니다: {exc}") from exc


def get_user_ratings(user_id: str) -> List[Dict[str, Any]]:
    """특정 사용자의 평점 문서 목록을 조회한다."""
    db = get_db()
    try:
        docs = (
            db.collection(config.ratings_collection)
            .where("user_id", "==", user_id)
            .stream()
        )
        ratings = [doc.to_dict() for doc in docs]
        logger.info("사용자 %s 평점 %d건 조회 완료", user_id, len(ratings))
        return ratings
    except Exception as exc:
        logger.error("사용자 %s 평점 조회 실패: %s", user_id, exc)
        raise FirebaseError("사용자 평점 데이터를 불러오지 못했습니다.") from exc


def get_all_ratings() -> List[Dict[str, Any]]:
    """전체 평점 데이터를 조회한다 (CF 모델 학습용).

    참고: 데이터 규모가 작으므로(600건) 단일 쿼리 전체 조회가 허용된다.
    """
    db = get_db()
    try:
        docs = db.collection(config.ratings_collection).stream()
        ratings = [doc.to_dict() for doc in docs]
        logger.info("평점 전체 %d건 조회 완료", len(ratings))
        return ratings
    except Exception as exc:
        logger.error("평점 전체 조회 실패: %s", exc)
        raise FirebaseError("평점 데이터를 불러오지 못했습니다.") from exc


def get_user(user_id: str) -> Optional[Dict[str, Any]]:
    """특정 사용자 문서를 조회한다 (없으면 None)."""
    db = get_db()
    try:
        doc = db.collection(config.users_collection).document(user_id).get()
    except Exception as exc:
        logger.error("사용자 %s 조회 실패: %s", user_id, exc)
        raise FirebaseError("사용자 정보를 불러오지 못했습니다.") from exc

    if not doc.exists:
        logger.info("사용자 %s 없음", user_id)
        return None

    data = doc.to_dict()
    data["id"] = user_id  # 문서 ID를 함께 제공 (MBTI 매핑 등에 사용)
    return data


def get_all_users() -> List[Dict[str, Any]]:
    """전체 사용자 문서를 조회한다 (MBTI 정보 포함)."""
    db = get_db()
    try:
        result: List[Dict[str, Any]] = []
        for doc in db.collection(config.users_collection).stream():
            data = doc.to_dict()
            data["id"] = doc.id  # 문서 ID를 함께 제공 (MBTI 매핑용)
            result.append(data)
        logger.info("사용자 전체 %d건 조회 완료", len(result))
        return result
    except Exception as exc:
        logger.error("사용자 전체 조회 실패: %s", exc)
        raise FirebaseError("사용자 정보를 불러오지 못했습니다.") from exc


def get_all_movies() -> List[Dict[str, Any]]:
    """전체 영화 문서를 조회한다 (네이버 영화 메타데이터, userRating 포함).

    Fallback '인기 영화'의 기준이 되는 네이버 영화 평점(userRating)을 제공한다.
    """
    db = get_db()
    try:
        result: List[Dict[str, Any]] = []
        for doc in db.collection(config.movies_collection).stream():
            data = doc.to_dict()
            data["id"] = doc.id
            result.append(data)
        logger.info("영화 전체 %d건 조회 완료", len(result))
        return result
    except Exception as exc:
        logger.error("영화 전체 조회 실패: %s", exc)
        raise FirebaseError("영화 데이터를 불러오지 못했습니다.") from exc


def get_movie(movie_id: str) -> Optional[Dict[str, Any]]:
    """특정 영화 문서를 조회한다 (없으면 None)."""
    db = get_db()
    try:
        doc = db.collection(config.movies_collection).document(movie_id).get()
    except Exception as exc:
        logger.error("영화 %s 조회 실패: %s", movie_id, exc)
        raise FirebaseError("영화 정보를 불러오지 못했습니다.") from exc

    if not doc.exists:
        logger.info("영화 %s 없음", movie_id)
        return None

    data = doc.to_dict()
    data["id"] = movie_id
    return data


def search_movies(query: str = "", limit: int = 50) -> List[Dict[str, Any]]:
    """영화 제목 부분일치 검색 (대소문자 무시)."""
    movies = get_all_movies()
    q = (query or "").strip().lower()
    if not q:
        return movies[:limit]
    return [m for m in movies if q in str(m.get("title", "")).lower()][:limit]


def get_users_by_ids(user_ids: Sequence[str]) -> List[Dict[str, Any]]:
    """여러 사용자 문서를 배치 조회한다.

    ``get_all``을 사용해 여러 문서를 단일 요청으로 가져와 왕복 횟수를 줄인다.
    """
    if not user_ids:
        return []

    db = get_db()
    try:
        refs = [
            db.collection(config.users_collection).document(str(uid))
            for uid in user_ids
        ]
        result: List[Dict[str, Any]] = []
        for doc in db.get_all(refs):
            if not doc.exists:
                continue
            data = doc.to_dict()
            data["id"] = doc.id
            result.append(data)
        logger.info("사용자 배치 조회 완료: %d건", len(result))
        return result
    except Exception as exc:
        logger.error("사용자 배치 조회 실패: %s", exc)
        raise FirebaseError("사용자 정보를 불러오지 못했습니다.") from exc


def add_rating(user_id: str, movie_id: str, rating: float) -> None:
    """평점을 Firestore에 등록한다."""
    db = get_db()
    try:
        db.collection(config.ratings_collection).add(
            {
                "user_id": user_id,
                "movie_id": movie_id,
                "rating": rating,
                "created_at": firestore.SERVER_TIMESTAMP,
            }
        )
        logger.info("평점 등록 완료: user=%s, movie=%s", user_id, movie_id)
    except Exception as exc:
        logger.error("평점 등록 실패: %s", exc)
        raise FirebaseError("평점을 저장하지 못했습니다.") from exc


def save_recommendation(
    user_id: str,
    strategy: str,
    recommendations: List[Tuple[str, float]],
    top_n: int,
) -> None:
    """추천 이력을 Firestore에 저장한다."""
    db = get_db()
    try:
        db.collection(config.recommendations_collection).add(
            {
                "user_id": user_id,
                "strategy": strategy,
                "recommendations": [
                    {"movie_id": movie_id, "score": score}
                    for movie_id, score in recommendations
                ],
                "top_n": top_n,
                "created_at": firestore.SERVER_TIMESTAMP,
            }
        )
        logger.info(
            "추천 이력 저장 완료: user=%s (%d건)", user_id, len(recommendations)
        )
    except Exception as exc:
        logger.error("추천 이력 저장 실패: %s", exc)
        raise FirebaseError("추천 이력을 저장하지 못했습니다.") from exc
