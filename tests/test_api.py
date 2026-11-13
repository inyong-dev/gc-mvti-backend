"""REST API 엔드포인트 테스트 (Firebase는 모킹)."""
from __future__ import annotations

from typing import List

import pytest
from flask.testing import FlaskClient

from app import create_app
from src import firebase_client


@pytest.fixture
def app():
    app = create_app()
    app.config["TESTING"] = True
    return app


@pytest.fixture
def client(app) -> FlaskClient:
    return app.test_client()


def _sample_ratings() -> List[dict]:
    return [
        {"user_id": "A", "movie_id": "m1", "rating": 5.0},
        {"user_id": "A", "movie_id": "m2", "rating": 4.0},
        {"user_id": "A", "movie_id": "m3", "rating": 3.0},
        {"user_id": "B", "movie_id": "m1", "rating": 4.0},
        {"user_id": "B", "movie_id": "m2", "rating": 3.0},
        {"user_id": "B", "movie_id": "m3", "rating": 2.0},
        {"user_id": "B", "movie_id": "m4", "rating": 5.0},
    ]


def _sample_movies() -> List[dict]:
    return [
        {"id": "m1", "userRating": 8.5, "title": "영화1"},
        {"id": "m2", "userRating": 9.2, "title": "영화2"},
        {"id": "m3", "userRating": 7.8, "title": "영화3"},
        {"id": "m4", "userRating": 9.5, "title": "영화4"},
        {"id": "m5", "userRating": 8.0, "title": "영화5"},
    ]


def _mock_firebase(
    monkeypatch: pytest.MonkeyPatch,
    ratings: List[dict] = None,
    users: List[dict] = None,
    movies: List[dict] = None,
) -> None:
    monkeypatch.setattr(firebase_client, "get_all_ratings", lambda: ratings or [])
    monkeypatch.setattr(firebase_client, "get_all_users", lambda: users or [])
    monkeypatch.setattr(firebase_client, "get_all_movies", lambda: movies or [])


def test_health(client: FlaskClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json()["status"] == "ok"


def test_recommend_missing_user_id(client: FlaskClient) -> None:
    resp = client.get("/api/recommend")
    assert resp.status_code == 400


def test_recommend_success_get(client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_firebase(monkeypatch, ratings=_sample_ratings())
    resp = client.get("/api/recommend?user_id=A&top_n=5")
    data = resp.get_json()

    assert resp.status_code == 200
    assert data["user_id"] == "A"
    assert data["strategy"] in {"cf", "mbti_cf"}
    assert data["recommendations"][0]["movie_id"] == "m4"


def test_recommend_success_post(client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_firebase(monkeypatch, ratings=_sample_ratings())
    resp = client.post("/api/recommend", json={"user_id": "A", "top_n": 5})
    data = resp.get_json()

    assert resp.status_code == 200
    assert len(data["recommendations"]) == 1
    assert data["recommendations"][0]["movie_id"] == "m4"


def test_recommend_mbti_filtering(client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    users = [
        {"id": "A", "mbti": "INTJ"},
        {"id": "B", "mbti": "INTJ"},
    ]
    _mock_firebase(monkeypatch, ratings=_sample_ratings(), users=users)
    resp = client.get("/api/recommend?user_id=A")
    data = resp.get_json()

    assert data["strategy"] == "mbti_cf"


def test_recommend_empty_data(client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_firebase(monkeypatch, ratings=[])
    resp = client.get("/api/recommend?user_id=A")

    assert resp.status_code == 503
    assert "평점 데이터가 없습니다" in resp.get_json()["error"]


def test_recommend_cold_start(client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_firebase(monkeypatch, ratings=_sample_ratings(), movies=_sample_movies())
    resp = client.get("/api/recommend?user_id=NEW_USER")
    data = resp.get_json()

    assert resp.status_code == 200
    assert data["strategy"] == "popular"
    assert data["recommendations"]  # 네이버 평점 기반 인기 영화 폴백


def test_add_rating_missing_fields(client: FlaskClient) -> None:
    resp = client.post("/api/ratings", json={"user_id": "A"})
    assert resp.status_code == 400


def test_add_rating_success(client: FlaskClient, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[tuple] = []
    monkeypatch.setattr(
        firebase_client, "add_rating", lambda u, m, r: calls.append((u, m, r))
    )

    resp = client.post(
        "/api/ratings", json={"user_id": "A", "movie_id": "m9", "rating": 4.5}
    )

    assert resp.status_code == 201
    assert calls == [("A", "m9", 4.5)]

