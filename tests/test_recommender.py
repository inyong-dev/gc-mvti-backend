"""MVTI 추천 엔진(함수 기반 · pandas) 단위 테스트.

구현 명세서 5장의 9개 테스트에 대응하며, 추가 경계 조건도 함께 검증한다.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.algorithms.recommender import (
    STRATEGY_CF,
    STRATEGY_MBTI_CF,
    STRATEGY_POPULAR_FALLBACK,
    _pearson_similarity,
    recommend,
    recommend_popular,
)


# --------------------------------------------------------------------------- #
# 공통 데이터 헬퍼
# --------------------------------------------------------------------------- #
def _users(*pairs) -> pd.DataFrame:
    return pd.DataFrame(
        {"user": [u for u, _ in pairs], "MBTI": [m for _, m in pairs]}
    )


def _ratings(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["user", "movie", "rate"])


def _fallback() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "movie": ["m7", "m8", "m9", "m10"],
            "title": ["영화7", "영화8", "영화9", "영화10"],
            "average_rating": [9.0, 8.5, 8.0, 7.5],
        }
    )


# --------------------------------------------------------------------------- #
# 1/2/7/8. Pearson 유사도
# --------------------------------------------------------------------------- #
def test_pearson_identical_patterns() -> None:
    a = pd.Series([5.0, 4.0, 3.0], index=["m1", "m2", "m3"])
    b = pd.Series([5.0, 4.0, 3.0], index=["m1", "m2", "m3"])
    assert _pearson_similarity(a, b) == 1.0


def test_pearson_reversed_patterns() -> None:
    a = pd.Series([5.0, 4.0, 3.0], index=["m1", "m2", "m3"])
    b = pd.Series([1.0, 2.0, 3.0], index=["m1", "m2", "m3"])
    assert _pearson_similarity(a, b) == -1.0


def test_pearson_returns_none_with_one_common_movie() -> None:
    a = pd.Series([5.0], index=["m1"])
    b = pd.Series([5.0, 3.0], index=["m1", "m2"])
    assert _pearson_similarity(a, b) is None


def test_pearson_returns_none_with_constant_ratings() -> None:
    a = pd.Series([5.0, 5.0, 5.0], index=["m1", "m2", "m3"])
    b = pd.Series([1.0, 2.0, 3.0], index=["m1", "m2", "m3"])
    assert _pearson_similarity(a, b) is None


# --------------------------------------------------------------------------- #
# 3. Cold-start
# --------------------------------------------------------------------------- #
def test_cold_start_uses_popular_fallback() -> None:
    users = _users(("A", "INTJ"), ("B", "INTJ"))
    ratings = _ratings(
        [("A", "m1", 5), ("A", "m2", 4)]  # A는 2개만 평가 -> Cold-start
    )
    fallback = pd.DataFrame(
        {
            "movie": ["m1", "m2", "m3"],
            "title": ["영화1", "영화2", "영화3"],
            "average_rating": [8.5, 9.0, 7.5],
        }
    )

    result = recommend("A", users, ratings, fallback, top_n=10)

    assert result["strategy"] == STRATEGY_POPULAR_FALLBACK
    assert result["rated_movie_count"] == 2
    # 이미 평가한 m1, m2 제외 -> m3만
    assert set(result["recommendations"]["movie"]) == {"m3"}


# --------------------------------------------------------------------------- #
# 4/5/6/9. CF 후보 생성 / 보충 / 전략
# --------------------------------------------------------------------------- #
def _cf_fixture():
    """A(INTJ)가 5개 평가, B(INTJ)가 A와 공통 5개 + m6를 평가한 구성."""
    users = _users(("A", "INTJ"), ("B", "INTJ"))
    ratings = _ratings(
        [("A", "m1", 5), ("A", "m2", 4), ("A", "m3", 3), ("A", "m4", 2), ("A", "m5", 1)]
        + [
            ("B", "m1", 4), ("B", "m2", 3), ("B", "m3", 2),
            ("B", "m4", 1), ("B", "m5", 2), ("B", "m6", 5),
        ]
    )
    return users, ratings


def test_cf_generates_candidates_after_rating_history_reduction() -> None:
    # 평가 이력이 임계값(5)으로 축소된 A도 이웃 B의 미평가 영화(m6)를 후보로 생성
    users, ratings = _cf_fixture()
    fallback = _fallback()

    result = recommend("A", users, ratings, fallback, top_n=5)
    recs = result["recommendations"]

    assert result["rated_movie_count"] == 5
    assert result["strategy"] == STRATEGY_MBTI_CF
    assert "m6" in set(recs["movie"])
    assert set(recs["movie"]).isdisjoint({"m1", "m2", "m3", "m4", "m5"})


def test_cf_and_fallback_fill_requested_count() -> None:
    users, ratings = _cf_fixture()
    fallback = _fallback()

    result = recommend("A", users, ratings, fallback, top_n=5)
    recs = result["recommendations"]

    # CF 1건(m6) + Fallback 4건(m7~m10) = 5건
    assert len(recs) == 5
    assert set(recs["movie"]) == {"m6", "m7", "m8", "m9", "m10"}
    assert recs[recs["movie"] == "m6"]["source"].iloc[0] == STRATEGY_MBTI_CF
    assert set(recs[recs["source"] == STRATEGY_POPULAR_FALLBACK]["movie"]) == {
        "m7", "m8", "m9", "m10",
    }
    assert result["strategy"] == STRATEGY_MBTI_CF


def test_same_mbti_positive_neighbor_uses_mbti_cf() -> None:
    # A(INTJ)의 동일 MBTI 이웃 B(INTJ)가 양의 유사도 -> mbti_cf 전략
    users = _users(("A", "INTJ"), ("B", "INTJ"), ("C", "ENFP"))
    ratings = _ratings(
        [("A", "m1", 5), ("A", "m2", 4), ("A", "m3", 3), ("A", "m4", 2), ("A", "m5", 1)]
        + [
            ("B", "m1", 4), ("B", "m2", 3), ("B", "m3", 2),
            ("B", "m4", 1), ("B", "m5", 2), ("B", "m6", 5),
        ]
        + [
            ("C", "m1", 5), ("C", "m2", 4), ("C", "m3", 3), ("C", "m4", 2), ("C", "m7", 5),
        ]
    )
    fallback = _fallback()

    result = recommend("A", users, ratings, fallback, top_n=5)

    assert result["strategy"] == STRATEGY_MBTI_CF


def test_no_same_mbti_neighbor_falls_back_to_all_users() -> None:
    # A(INTJ)의 동일 MBTI 이웃이 없으므로 전체 사용자에서 ENFP 이웃을 찾아 cf 전략
    users = _users(("A", "INTJ"), ("B", "ENFP"))
    ratings = _ratings(
        [("A", "m1", 5), ("A", "m2", 4), ("A", "m3", 3), ("A", "m4", 2), ("A", "m5", 1)]
        + [
            ("B", "m1", 4), ("B", "m2", 3), ("B", "m3", 2),
            ("B", "m4", 1), ("B", "m5", 2), ("B", "m6", 5),
        ]
    )
    fallback = _fallback()

    result = recommend("A", users, ratings, fallback, top_n=5)

    assert result["strategy"] == STRATEGY_CF


# --------------------------------------------------------------------------- #
# 추가 경계 조건
# --------------------------------------------------------------------------- #
def test_recommend_no_neighbors_uses_popular_fallback() -> None:
    # A는 평가 5개(임계값 충족)지만 이웃과 공통 영화가 없어 이웃 없음 -> 폴백
    users = _users(("A", "INTJ"), ("B", "INTJ"))
    ratings = _ratings(
        [("A", "x1", 5), ("A", "x2", 4), ("A", "x3", 3), ("A", "x4", 2), ("A", "x5", 1)]
        + [("B", "m1", 4), ("B", "m2", 3)]
    )
    fallback = _fallback()

    result = recommend("A", users, ratings, fallback, top_n=3)

    assert result["strategy"] == STRATEGY_POPULAR_FALLBACK
    # A가 평가한 영화는 제외
    assert set(result["recommendations"]["movie"]).isdisjoint(
        {"x1", "x2", "x3", "x4", "x5"}
    )


def test_recommend_excludes_rated_and_has_no_duplicates() -> None:
    users, ratings = _cf_fixture()
    fallback = _fallback()

    result = recommend("A", users, ratings, fallback, top_n=5)
    movies = result["recommendations"]["movie"].tolist()

    assert len(movies) == len(set(movies))  # 중복 없음
    assert set(movies).isdisjoint({"m1", "m2", "m3", "m4", "m5"})  # 기평가 제외


def test_recommend_top_n_one() -> None:
    users, ratings = _cf_fixture()
    fallback = _fallback()

    result = recommend("A", users, ratings, fallback, top_n=1)
    assert len(result["recommendations"]) <= 1


def test_recommend_insufficient_fallback_catalog() -> None:
    users = _users(("A", "INTJ"))
    ratings = _ratings([("A", "m1", 5)])
    fallback = pd.DataFrame(
        {"movie": ["m2"], "title": ["영화2"], "average_rating": [8.0]}
    )

    result = recommend("A", users, ratings, fallback, top_n=5)
    # 카탈로그에 후보가 1개뿐 -> top_n(5)보다 적게 반환
    assert len(result["recommendations"]) == 1


def test_recommend_nonexistent_user() -> None:
    users = _users(("A", "INTJ"))
    ratings = _ratings([("A", "m1", 5)])
    fallback = _fallback()

    result = recommend("UNKNOWN", users, ratings, fallback, top_n=5)
    assert result["strategy"] == STRATEGY_POPULAR_FALLBACK
    assert result["rated_movie_count"] == 0


def test_recommend_missing_required_column_raises() -> None:
    users = _users(("A", "INTJ"))
    ratings = pd.DataFrame({"user": ["A"], "movie": ["m1"]})  # rate 누락
    fallback = _fallback()

    with pytest.raises(ValueError):
        recommend("A", users, ratings, fallback, top_n=5)


def test_recommend_popular_maps_average_rating_to_score() -> None:
    fallback = _fallback()
    recs = recommend_popular(fallback, rated_movie_ids={"m8"}, top_n=3)

    # m8 제외 -> m7, m9, m10 (평점 내림차순)
    assert recs["movie"].tolist() == ["m7", "m9", "m10"]
    assert recs["score"].tolist() == [9.0, 8.0, 7.5]
    assert (recs["source"] == STRATEGY_POPULAR_FALLBACK).all()


