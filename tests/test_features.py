"""신규 기능(인증 연결, 영화 검색/상세, 추천 이력, Neural CF 게이트) 테스트."""
from __future__ import annotations

import pytest

from app import create_app
from config import config
from src import firebase_client


@pytest.fixture
def app():
    app = create_app()
    app.config["TESTING"] = True
    return app


@pytest.fixture
def client(app):
    return app.test_client()


def _sample_ratings():
    """A(5개 평가, CF 대상)와 B(A와 공통 5개 + m6) 구성."""
    return [
        {"user_id": "A", "movie_id": "m1", "rating": 5.0},
        {"user_id": "A", "movie_id": "m2", "rating": 4.0},
        {"user_id": "A", "movie_id": "m3", "rating": 3.0},
        {"user_id": "A", "movie_id": "m4", "rating": 2.0},
        {"user_id": "A", "movie_id": "m5", "rating": 1.0},
        {"user_id": "B", "movie_id": "m1", "rating": 4.0},
        {"user_id": "B", "movie_id": "m2", "rating": 3.0},
        {"user_id": "B", "movie_id": "m3", "rating": 2.0},
        {"user_id": "B", "movie_id": "m4", "rating": 1.0},
        {"user_id": "B", "movie_id": "m5", "rating": 2.0},
        {"user_id": "B", "movie_id": "m6", "rating": 5.0},
    ]


def _mock_firebase(monkeypatch, ratings=None):
    monkeypatch.setattr(firebase_client, "get_all_ratings", lambda: ratings or [])
    monkeypatch.setattr(firebase_client, "get_all_users", lambda: [])
    monkeypatch.setattr(firebase_client, "get_all_movies", lambda: [])


# --------------------------------------------------------------------------- #
# 인증 연결
# --------------------------------------------------------------------------- #
def test_auth_optional_without_token_by_default(monkeypatch, client) -> None:
    monkeypatch.setattr(config, "auth_required", False)
    _mock_firebase(monkeypatch, _sample_ratings())
    resp = client.get("/api/recommend?user_id=A")
    assert resp.status_code == 200


def test_auth_invalid_token_returns_401(monkeypatch, client) -> None:
    def _raise(token):
        raise firebase_client.FirebaseError("유효하지 않은 인증 토큰입니다.")

    monkeypatch.setattr(firebase_client, "verify_id_token", _raise)
    resp = client.get(
        "/api/recommend?user_id=A", headers={"Authorization": "Bearer bad"}
    )
    assert resp.status_code == 401


def test_auth_valid_token_uses_uid(monkeypatch, client) -> None:
    monkeypatch.setattr(firebase_client, "verify_id_token", lambda token: {"uid": "A"})
    _mock_firebase(monkeypatch, _sample_ratings())
    resp = client.get(
        "/api/recommend?user_id=other", headers={"Authorization": "Bearer good"}
    )
    assert resp.status_code == 200
    assert resp.get_json()["user_id"] == "A"  # 인증 uid가 쿼리 user_id보다 우선


def test_auth_required_rejects_missing_token(monkeypatch, client) -> None:
    monkeypatch.setattr(config, "auth_required", True)
    _mock_firebase(monkeypatch, _sample_ratings())
    resp = client.get("/api/recommend?user_id=A")
    assert resp.status_code == 401


# --------------------------------------------------------------------------- #
# 영화 검색/상세
# --------------------------------------------------------------------------- #
def test_list_movies(monkeypatch, client) -> None:
    monkeypatch.setattr(
        firebase_client,
        "search_movies",
        lambda q: [{"id": "m1", "title": "인셉션", "userRating": 9.0}],
    )
    resp = client.get("/api/movies?q=인셉션")
    assert resp.status_code == 200
    assert resp.get_json()["movies"][0]["title"] == "인셉션"


def test_get_movie_detail(monkeypatch, client) -> None:
    def _get(movie_id):
        if movie_id == "m1":
            return {"id": "m1", "title": "인셉션", "userRating": 9.0}
        return None

    monkeypatch.setattr(firebase_client, "get_movie", _get)
    assert client.get("/api/movies/m1").status_code == 200
    assert client.get("/api/movies/zzz").status_code == 404


# --------------------------------------------------------------------------- #
# 추천 이력 저장
# --------------------------------------------------------------------------- #
def test_recommendation_history_saved(monkeypatch, client) -> None:
    calls = []
    monkeypatch.setattr(config, "save_recommendation_history", True)
    monkeypatch.setattr(
        firebase_client,
        "save_recommendation",
        lambda user_id, strategy, recs, top_n: calls.append((user_id, strategy)),
    )
    _mock_firebase(monkeypatch, _sample_ratings())
    resp = client.get("/api/recommend?user_id=A")
    assert resp.status_code == 200
    assert calls  # 이력 저장이 호출되어야 함


def test_recommendation_history_disabled_by_default(monkeypatch, client) -> None:
    calls = []
    monkeypatch.setattr(config, "save_recommendation_history", False)
    monkeypatch.setattr(
        firebase_client,
        "save_recommendation",
        lambda user_id, strategy, recs, top_n: calls.append((user_id, strategy)),
    )
    _mock_firebase(monkeypatch, _sample_ratings())
    resp = client.get("/api/recommend?user_id=A")
    assert resp.status_code == 200
    assert not calls  # 기본값(비활성)에서는 저장하지 않아야 함


# --------------------------------------------------------------------------- #
# Neural CF 게이트
# --------------------------------------------------------------------------- #
def test_neural_cf_disabled_uses_pearson(monkeypatch, client) -> None:
    monkeypatch.setattr(config, "cf_use_neural", False)
    _mock_firebase(monkeypatch, _sample_ratings())
    resp = client.get("/api/recommend?user_id=A")
    assert resp.get_json()["strategy"] in {"cf", "mbti_cf"}


# --------------------------------------------------------------------------- #
# 평점 조회 인가 (IDOR 방지)
# --------------------------------------------------------------------------- #
def test_get_ratings_rejects_other_user_with_token(monkeypatch, client) -> None:
    monkeypatch.setattr(firebase_client, "verify_id_token", lambda token: {"uid": "A"})
    monkeypatch.setattr(firebase_client, "get_user_ratings", lambda user_id: [])
    resp = client.get("/api/ratings/B", headers={"Authorization": "Bearer good"})
    assert resp.status_code == 403


def test_get_ratings_allows_own_ratings_with_token(monkeypatch, client) -> None:
    monkeypatch.setattr(firebase_client, "verify_id_token", lambda token: {"uid": "A"})
    monkeypatch.setattr(
        firebase_client,
        "get_user_ratings",
        lambda user_id: [{"movie_id": "m1", "rating": 5.0}],
    )
    resp = client.get("/api/ratings/A", headers={"Authorization": "Bearer good"})
    assert resp.status_code == 200
    assert resp.get_json()["user_id"] == "A"


def test_get_ratings_without_token_remains_public(monkeypatch, client) -> None:
    monkeypatch.setattr(config, "auth_required", False)
    monkeypatch.setattr(
        firebase_client,
        "get_user_ratings",
        lambda user_id: [{"movie_id": "m1", "rating": 5.0}],
    )
    resp = client.get("/api/ratings/B")
    assert resp.status_code == 200
