"""Collaborative Filtering 알고리즘 단위 테스트."""
from __future__ import annotations

import math
from typing import List

import pytest

from src.algorithms.collaborative_filtering import CollaborativeFiltering, Rating


def _sample_ratings() -> List[Rating]:
    """Pearson 유사도 검증을 위한 작은 합성 데이터셋.

    A와 B는 완전 양의 상관(1.0), A와 C는 완전 음의 상관(-1.0)을 갖도록 구성.
    """
    return [
        Rating("A", "m1", 5.0),
        Rating("A", "m2", 4.0),
        Rating("A", "m3", 3.0),
        Rating("B", "m1", 4.0),
        Rating("B", "m2", 3.0),
        Rating("B", "m3", 2.0),
        Rating("B", "m4", 5.0),
        Rating("C", "m1", 1.0),
        Rating("C", "m2", 2.0),
        Rating("C", "m3", 3.0),
        Rating("C", "m5", 1.0),
    ]


@pytest.fixture
def model() -> CollaborativeFiltering:
    # cold_start_threshold=0: 순수 CF 로직 검증을 위해 콜드스타트 개입을 배제
    return CollaborativeFiltering(min_common_items=2, cold_start_threshold=0).fit(
        _sample_ratings()
    )


# ---- Pearson 유사도 ---- #
def test_pearson_positive_correlation(model: CollaborativeFiltering) -> None:
    assert math.isclose(model.pearson_similarity("A", "B"), 1.0, rel_tol=1e-9)


def test_pearson_negative_correlation(model: CollaborativeFiltering) -> None:
    assert math.isclose(model.pearson_similarity("A", "C"), -1.0, rel_tol=1e-9)


def test_pearson_insufficient_common_items() -> None:
    # 공통 항목이 1개뿐이므로 min_common_items=2 미만 -> 유사도 0
    ratings = [
        Rating("A", "m1", 5.0),
        Rating("B", "m1", 5.0),
        Rating("B", "m2", 3.0),
    ]
    m = CollaborativeFiltering(min_common_items=2).fit(ratings)
    assert m.pearson_similarity("A", "B") == 0.0


# ---- 평점 예측 ---- #
def test_predict_returns_float(model: CollaborativeFiltering) -> None:
    pred = model.predict("A", "m4")
    assert pred is not None
    # B의 m4 평점(5.0)이 A의 평균(4.0)보다 높으므로 예측도 4.0 초과
    assert pred > 4.0


def test_predict_unknown_user(model: CollaborativeFiltering) -> None:
    assert model.predict("Z", "m1") is None


# ---- 추천 ---- #
def test_recommend_excludes_rated_and_sorts(model: CollaborativeFiltering) -> None:
    recs = model.recommend("A", top_n=10)
    movie_ids = [movie_id for movie_id, _ in recs]
    assert "m1" not in movie_ids
    assert "m4" in movie_ids
    scores = [score for _, score in recs]
    assert scores == sorted(scores, reverse=True)


# ---- Cold-start / Fallback ---- #
def test_cold_start_returns_popular() -> None:
    movie_ratings = {"m1": 8.5, "m2": 9.0, "m3": 7.5, "m4": 9.5, "m5": 8.0}
    model = CollaborativeFiltering(
        min_common_items=2, cold_start_threshold=5
    ).fit(_sample_ratings(), movie_ratings=movie_ratings)
    recs, strategy = model.recommend_with_strategy("Z", top_n=10)
    assert strategy == "popular"
    assert recs  # 네이버 평점 기반 인기 영화 폴백


def test_cold_start_with_mbti_returns_popular() -> None:
    # 인기 영화는 MBTI와 무관하게 네이버 영화 평점(userRating) 기준으로 제공된다
    user_mbti = {"A": "INTJ", "B": "INTJ", "C": "ENFP", "Z": "INTJ"}
    movie_ratings = {"m1": 8.5, "m2": 9.0, "m3": 7.5, "m4": 9.5, "m5": 8.0}
    model = CollaborativeFiltering(
        min_common_items=2, cold_start_threshold=5
    ).fit(_sample_ratings(), user_mbti=user_mbti, movie_ratings=movie_ratings)
    recs, strategy = model.recommend_with_strategy("Z", top_n=10)
    assert strategy == "popular"
    assert recs


def test_cold_start_threshold() -> None:
    # 평가가 임계값(5) 미만인 사용자는 Cold-start로 처리
    ratings = [
        Rating("A", "m1", 5.0),
        Rating("A", "m2", 4.0),
        Rating("B", "m1", 4.0),
        Rating("B", "m2", 3.0),
        Rating("B", "m3", 5.0),
    ]
    movie_ratings = {"m1": 8.0, "m2": 9.0, "m3": 7.5}
    model = CollaborativeFiltering(
        min_common_items=2, cold_start_threshold=5
    ).fit(ratings, movie_ratings=movie_ratings)
    recs, strategy = model.recommend_with_strategy("A", top_n=10)
    assert strategy == "popular"  # A는 2개만 평가 -> Cold-start
    assert recs


def test_fallback_to_popular_when_no_neighbors() -> None:
    # D는 평가 5개(임계값 충족)지만 다른 사용자와 공통 항목이 없어 이웃 없음
    ratings = [
        Rating("D", "x1", 5.0),
        Rating("D", "x2", 4.0),
        Rating("D", "x3", 3.0),
        Rating("D", "x4", 5.0),
        Rating("D", "x5", 4.0),
        Rating("A", "m1", 5.0),
        Rating("A", "m2", 4.0),
        Rating("B", "m1", 4.0),
        Rating("B", "m2", 3.0),
    ]
    movie_ratings = {"m1": 8.0, "m2": 9.0, "m3": 7.5}
    model = CollaborativeFiltering(
        min_common_items=2, cold_start_threshold=5
    ).fit(ratings, movie_ratings=movie_ratings)
    recs, strategy = model.recommend_with_strategy("D", top_n=10)
    assert strategy == "popular"
    # D가 이미 평가한 항목은 제외
    assert all(movie not in {"x1", "x2", "x3", "x4", "x5"} for movie, _ in recs)


def test_fallback_supplements_results() -> None:
    # CF가 top_n보다 적게 반환하면 네이버 평점 인기 영화로 보충해 결과를 보장
    ratings = [
        Rating("A", "m1", 5.0), Rating("A", "m2", 4.0), Rating("A", "m3", 3.0),
        Rating("A", "m4", 2.0), Rating("A", "m5", 1.0),
        Rating("B", "m1", 5.0), Rating("B", "m2", 4.0), Rating("B", "m3", 3.0),
        Rating("B", "m4", 2.0), Rating("B", "m5", 1.0),
        Rating("B", "m6", 5.0), Rating("B", "m7", 4.0),
        Rating("C", "m10", 5.0), Rating("C", "m11", 4.0), Rating("C", "m12", 3.0),
    ]
    movie_ratings = {"m8": 9.0, "m9": 8.5, "m10": 8.0, "m11": 7.5, "m12": 7.0}
    model = CollaborativeFiltering(
        min_common_items=2, cold_start_threshold=5
    ).fit(ratings, movie_ratings=movie_ratings)
    recs, strategy = model.recommend_with_strategy("A", top_n=5)
    assert len(recs) == 5
    assert strategy == "cf"
    assert all(movie not in {"m1", "m2", "m3", "m4", "m5"} for movie, _ in recs)


# ---- MBTI 그룹 필터링 ---- #
def test_mbti_filtering_restricts_neighbors() -> None:
    # A(INTJ)와 C(ENFP)는 평점 패턴이 동일(상관 1.0)하지만 MBTI가 다름
    ratings = [
        Rating("A", "m1", 5.0),
        Rating("A", "m2", 4.0),
        Rating("A", "m3", 3.0),
        Rating("B", "m1", 4.0),
        Rating("B", "m2", 3.0),
        Rating("B", "m3", 2.0),
        Rating("B", "m4", 5.0),
        Rating("C", "m1", 5.0),
        Rating("C", "m2", 4.0),
        Rating("C", "m3", 3.0),
        Rating("C", "m5", 5.0),
    ]
    user_mbti = {"A": "INTJ", "B": "INTJ", "C": "ENFP"}
    model = CollaborativeFiltering(min_common_items=2, cold_start_threshold=0).fit(
        ratings, user_mbti=user_mbti
    )

    # MBTI 필터링: C가 제외되므로 m5는 추천되지 않아야 함
    recs_mbti, strategy_mbti = model.recommend_with_strategy("A", use_mbti=True)
    assert strategy_mbti == "mbti_cf"
    mbti_movies = {movie for movie, _ in recs_mbti}
    assert "m5" not in mbti_movies
    assert "m4" in mbti_movies

    # 필터링 비활성화: C도 이웃이므로 m5가 후보에 포함
    recs_all, strategy_all = model.recommend_with_strategy("A", use_mbti=False)
    assert strategy_all == "cf"
    all_movies = {movie for movie, _ in recs_all}
    assert "m5" in all_movies


# ---- 인기 영화 ---- #
def test_popular_items_ordering() -> None:
    # 네이버 영화 평점(userRating)이 높은 순으로 정렬되어야 한다
    movie_ratings = {"m1": 8.5, "m2": 9.2, "m3": 7.8}
    model = CollaborativeFiltering(min_common_items=2).fit(
        [], movie_ratings=movie_ratings
    )
    popular = model.popular_items(top_n=5)
    assert popular[0][0] == "m2"
    assert popular[1][0] == "m1"
    assert popular[2][0] == "m3"


# ---- RMSE 평가 ---- #
def test_evaluate_rmse_non_negative() -> None:
    model = CollaborativeFiltering(min_common_items=2).fit(_sample_ratings())
    rmse = model.evaluate_rmse(_sample_ratings())
    assert rmse is not None
    assert rmse >= 0.0

