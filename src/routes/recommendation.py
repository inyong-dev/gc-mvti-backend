"""추천/평점 관련 REST API 엔드포인트.

- ``GET/POST /api/recommend`` : 특정 사용자에게 영화 추천
- ``GET  /api/ratings/<user_id>`` : 사용자 평점 조회
- ``POST /api/ratings`` : 평점 등록
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

from flask import Blueprint, jsonify, request

from config import config
from src import firebase_client
from src.algorithms.collaborative_filtering import CollaborativeFiltering, Rating
from src.utils.performance import measure_time

recommendation_bp = Blueprint("recommendation", __name__)


class RecommendationError(Exception):
    """추천 처리 중 발생한 비즈니스 로직 오류를 나타내는 예외."""


def _load_user_mbti() -> Dict[str, str]:
    """사용자 MBTI 매핑을 조회한다.

    사용자 컬렉션 조회 실패 시 빈 매핑을 반환해 MBTI 필터링을 비활성화한다.
    (MBTI는 보조 정보이므로 필수 데이터가 아니다.)
    """
    try:
        raw_users = firebase_client.get_all_users()
    except firebase_client.FirebaseError:
        return {}

    return {
        str(u["id"]): str(u["mbti"])
        for u in raw_users
        if u.get("mbti")
    }


def _build_model() -> CollaborativeFiltering:
    """전체 평점 데이터와 MBTI 정보로 CF 모델을 학습한다."""
    raw_ratings = firebase_client.get_all_ratings()
    if not raw_ratings:
        raise RecommendationError("평점 데이터가 없습니다.")

    ratings = [
        Rating(
            user_id=str(r["user_id"]),
            movie_id=str(r["movie_id"]),
            rating=float(r["rating"]),
        )
        for r in raw_ratings
    ]

    model = CollaborativeFiltering(
        min_common_items=config.cf_min_common_items,
        min_similarity=config.cf_min_similarity,
        cold_start_threshold=config.cf_cold_start_threshold,
    )
    model.fit(ratings, user_mbti=_load_user_mbti())
    return model


def _extract_recommend_params() -> Tuple[Any, int]:
    """요청 방식(GET/POST)에 따라 user_id와 top_n을 추출한다."""
    if request.method == "POST":
        payload = request.get_json(silent=True) or {}
    else:
        payload = request.args

    user_id = payload.get("user_id")
    top_n = int(payload.get("top_n", config.recommend_top_n))
    return user_id, top_n


@recommendation_bp.route("/recommend", methods=["GET", "POST"])
@measure_time
def recommend() -> Tuple[Any, int]:
    """영화 추천 API (GET/POST 지원).

    GET: ``/api/recommend?user_id=...&top_n=10``
    POST(JSON): ``{"user_id": "...", "top_n": 10}``

    응답: ``{"user_id": ..., "strategy": ..., "recommendations": [{"movie_id": ..., "score": ...}]}``
    """
    user_id, top_n = _extract_recommend_params()
    if not user_id:
        return jsonify(error="user_id가 필요합니다."), 400

    try:
        model = _build_model()
    except firebase_client.FirebaseError as exc:
        # Firebase 연결 실패 등 외부 의존성 장애
        return jsonify(error=f"Firebase 연결 실패: {exc}"), 503
    except RecommendationError as exc:
        return jsonify(error=str(exc)), 503

    recommendations, strategy = model.recommend_with_strategy(
        user_id, top_n=top_n, use_mbti=config.cf_use_mbti
    )

    return (
        jsonify(
            user_id=user_id,
            strategy=strategy,
            recommendations=[
                {"movie_id": movie_id, "score": score}
                for movie_id, score in recommendations
            ],
        ),
        200,
    )


@recommendation_bp.get("/ratings/<user_id>")
def get_ratings(user_id: str) -> Tuple[Any, int]:
    """특정 사용자의 평점 목록 조회 API."""
    try:
        ratings = firebase_client.get_user_ratings(user_id)
    except firebase_client.FirebaseError as exc:
        return jsonify(error=str(exc)), 500

    return jsonify(user_id=user_id, ratings=ratings), 200


@recommendation_bp.post("/ratings")
def add_rating() -> Tuple[Any, int]:
    """평점 등록 API.

    요청 본문(JSON): ``{"user_id": "...", "movie_id": "...", "rating": 4.5}``
    """
    payload = request.get_json(silent=True) or {}
    user_id = payload.get("user_id")
    movie_id = payload.get("movie_id")
    rating = payload.get("rating")

    if not all([user_id, movie_id, rating is not None]):
        return jsonify(error="user_id, movie_id, rating이 모두 필요합니다."), 400

    firebase_client.add_rating(user_id, movie_id, float(rating))
    return jsonify(status="ok"), 201

