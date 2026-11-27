"""추천/평점 관련 REST API 엔드포인트.

- ``GET/POST /api/recommend`` : 특정 사용자에게 영화 추천
- ``GET  /api/ratings/<user_id>`` : 사용자 평점 조회
- ``POST /api/ratings`` : 평점 등록
"""
from __future__ import annotations

import logging
from functools import wraps
from typing import Any, Dict, List, Optional, Tuple

from flask import Blueprint, g, jsonify, request

from config import config
from src import firebase_client
from src.algorithms.collaborative_filtering import CollaborativeFiltering, Rating
from src.utils.performance import measure_time

recommendation_bp = Blueprint("recommendation", __name__)
logger = logging.getLogger(__name__)


class RecommendationError(Exception):
    """추천 처리 중 발생한 비즈니스 로직 오류를 나타내는 예외."""


def _extract_bearer_token() -> Optional[str]:
    """Authorization: Bearer <token> 헤더에서 토큰을 추출한다."""
    header = request.headers.get("Authorization", "")
    if header.startswith("Bearer "):
        return header[7:].strip()
    return None


def require_auth(f):
    """Firebase ID 토큰을 검증하는 라우트 데코레이터.

    - 토큰이 있으면 검증 후 ``g.uid``에 사용자 uid를 저장한다 (실패 시 401).
    - 토큰이 없으면 ``g.uid = None``. ``config.auth_required``가 켜져 있으면 401.
    """

    @wraps(f)
    def wrapper(*args, **kwargs):
        token = _extract_bearer_token()
        g.uid = None
        if token:
            try:
                claims = firebase_client.verify_id_token(token)
                g.uid = claims.get("uid")
            except firebase_client.FirebaseError as exc:
                return jsonify(error=f"인증 실패: {exc}"), 401
        elif config.auth_required:
            return jsonify(error="인증 토큰이 필요합니다."), 401
        return f(*args, **kwargs)

    return wrapper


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


def _load_movie_ratings() -> Dict[str, float]:
    """movie_id -> 네이버 영화 평점(userRating) 매핑을 조회한다.

    영화 컬렉션 조회 실패 시 빈 매핑을 반환한다. (Fallback '인기 영화' 결과가
    비어 있을 수 있지만, 인증/평점과 달리 보조 데이터이므로 치명적이지 않다.)
    """
    try:
        raw_movies = firebase_client.get_all_movies()
    except firebase_client.FirebaseError:
        return {}

    return {
        str(m["id"]): float(m["userRating"])
        for m in raw_movies
        if m.get("userRating") is not None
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
    model.fit(
        ratings,
        user_mbti=_load_user_mbti(),
        movie_ratings=_load_movie_ratings(),
    )
    return model


def _build_neural_model() -> Optional["NeuralCollaborativeFiltering"]:
    """Neural CF 모델을 학습한다. TensorFlow 미설치/학습 실패 시 None."""
    from src.algorithms.neural_cf import (
        NeuralCollaborativeFiltering,
        _TENSORFLOW_AVAILABLE,
    )

    if not _TENSORFLOW_AVAILABLE:
        return None

    raw_ratings = firebase_client.get_all_ratings()
    if not raw_ratings:
        return None

    ratings = [
        Rating(
            user_id=str(r["user_id"]),
            movie_id=str(r["movie_id"]),
            rating=float(r["rating"]),
        )
        for r in raw_ratings
    ]
    try:
        return NeuralCollaborativeFiltering(epochs=config.neural_epochs).fit(ratings)
    except Exception:
        logger.exception("Neural CF 학습 실패 -> Pearson CF로 폴백")
        return None


def _generate_recommendations(
    user_id: str, top_n: int
) -> Tuple[List[Tuple[str, float]], str]:
    """추천과 전략을 생성한다.

    ``cf_use_neural``이 켜져 있고 Neural CF 학습이 성공하면 Neural CF를,
    그렇지 않으면 Pearson CF(CollaborativeFiltering)를 사용한다.
    """
    if config.cf_use_neural:
        neural_model = _build_neural_model()
        if neural_model is not None:
            return neural_model.recommend(user_id, top_n=top_n), "neural_cf"

    model = _build_model()  # Pearson CF
    return model.recommend_with_strategy(
        user_id,
        top_n=top_n,
        n_neighbors=config.cf_n_neighbors,
        use_mbti=config.cf_use_mbti,
    )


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
@require_auth
def recommend() -> Tuple[Any, int]:
    """영화 추천 API (GET/POST 지원).

    GET: ``/api/recommend?user_id=...&top_n=10``
    POST(JSON): ``{"user_id": "...", "top_n": 10}``
    Authorization 헤더(Bearer 토큰)가 있으면 검증 후 uid를 user_id로 사용.

    응답: ``{"user_id": ..., "strategy": ..., "recommendations": [{"movie_id": ..., "score": ...}]}``
    """
    user_id, top_n = _extract_recommend_params()
    if g.uid:
        user_id = g.uid
    if not user_id:
        return jsonify(error="user_id가 필요합니다."), 400

    try:
        recommendations, strategy = _generate_recommendations(user_id, top_n)
    except firebase_client.FirebaseError as exc:
        # Firebase 연결 실패 등 외부 의존성 장애
        return jsonify(error=f"Firebase 연결 실패: {exc}"), 503
    except RecommendationError as exc:
        return jsonify(error=str(exc)), 503

    # 추천 이력 저장 (설정 시, 실패해도 응답은 유지)
    if config.save_recommendation_history:
        try:
            firebase_client.save_recommendation(
                user_id, strategy, recommendations, top_n
            )
        except firebase_client.FirebaseError as exc:
            logger.warning("추천 이력 저장 실패(비치명적): %s", exc)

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


@recommendation_bp.get("/movies")
def list_movies() -> Tuple[Any, int]:
    """영화 검색/목록 조회 API. ``?q=제목``으로 검색 (선택)."""
    query = request.args.get("q", "")
    try:
        movies = firebase_client.search_movies(query)
    except firebase_client.FirebaseError as exc:
        return jsonify(error=str(exc)), 500
    return jsonify(movies=movies), 200


@recommendation_bp.get("/movies/<movie_id>")
def get_movie_detail(movie_id: str) -> Tuple[Any, int]:
    """영화 상세 조회 API."""
    try:
        movie = firebase_client.get_movie(movie_id)
    except firebase_client.FirebaseError as exc:
        return jsonify(error=str(exc)), 500
    if movie is None:
        return jsonify(error="영화를 찾을 수 없습니다."), 404
    return jsonify(movie=movie), 200


@recommendation_bp.get("/ratings/<user_id>")
@require_auth
def get_ratings(user_id: str) -> Tuple[Any, int]:
    """특정 사용자의 평점 목록 조회 API.

    인증 시(``g.uid`` 존재) 본인 평점만 조회할 수 있다. 타 사용자 평점 요청은 403.
    """
    if g.uid and g.uid != user_id:
        return jsonify(error="본인의 평점만 조회할 수 있습니다."), 403

    try:
        ratings = firebase_client.get_user_ratings(user_id)
    except firebase_client.FirebaseError as exc:
        return jsonify(error=str(exc)), 500

    return jsonify(user_id=user_id, ratings=ratings), 200


@recommendation_bp.post("/ratings")
@require_auth
def add_rating() -> Tuple[Any, int]:
    """평점 등록 API.

    요청 본문(JSON): ``{"user_id": "...", "movie_id": "...", "rating": 4.5}``
    인증 시 g.uid가 user_id보다 우선한다.
    """
    payload = request.get_json(silent=True) or {}
    user_id = g.uid or payload.get("user_id")
    movie_id = payload.get("movie_id")
    rating = payload.get("rating")

    if not all([user_id, movie_id, rating is not None]):
        return jsonify(error="user_id, movie_id, rating이 모두 필요합니다."), 400

    firebase_client.add_rating(user_id, movie_id, float(rating))
    return jsonify(status="ok"), 201

