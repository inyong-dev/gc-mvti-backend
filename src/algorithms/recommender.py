"""MVTI 영화 추천 엔진 (함수 기반 · pandas).

구현 명세서에 명시된 함수형 인터페이스를 제공하는 독립 모듈이다.

공개 인터페이스:
- recommend(user_id, users, ratings, fallback_movies, top_n=10)
- recommend_popular(fallback_movies, rated_movie_ids=None, top_n=10)

내부 헬퍼:
- _pearson_similarity(a, b)
- _get_user_rating_matrix(ratings)
- _cf_recommendations(user_id, rating_matrix, user_mbti, top_n)

기존 ``collaborative_filtering.CollaborativeFiltering``(클래스 기반 · NumPy)과는
별개의 구현으로, 명세서의 전략 식별자(mbti_cf/cf/popular_fallback)와
DataFrame 반환형을 따른다. 기존 Flask 라우트/API 계약은 변경하지 않는다.

주의: CF 점수(이웃 평점의 유사도 가중평균)와 Fallback 점수(average_rating)는
계산 의미가 다른 척도이므로 동일한 통계적 척도로 해석해서는 안 된다.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# 상수 (현재 구현의 설정값)
# --------------------------------------------------------------------------- #
COLD_START_THRESHOLD = 5   # 고유 평가 영화 수가 이 값 미만이면 Cold-start 처리
MIN_COMMON_ITEMS = 2       # Pearson 계산에 필요한 최소 공통 평가 영화 수

STRATEGY_MBTI_CF = "mbti_cf"
STRATEGY_CF = "cf"
STRATEGY_POPULAR_FALLBACK = "popular_fallback"

# 데이터 컬럼명 (명세서 기준)
COL_USER = "user"
COL_MOVIE = "movie"
COL_RATE = "rate"
COL_MBTI = "MBTI"
COL_TITLE = "title"
COL_AVG_RATING = "average_rating"
COL_SCORE = "score"
COL_SOURCE = "source"

# 추천 결과 DataFrame의 표준 컬럼 순서
RECOMMENDATION_COLUMNS = [COL_MOVIE, COL_TITLE, COL_SCORE, COL_SOURCE]


# --------------------------------------------------------------------------- #
# 입력 검증
# --------------------------------------------------------------------------- #
def _validate_required_columns(
    df: pd.DataFrame, required: List[str], name: str
) -> None:
    """필수 컬럼 누락 여부를 검사한다."""
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} 데이터에 필수 컬럼이 누락되었습니다: {missing}")


# --------------------------------------------------------------------------- #
# Pearson 유사도
# --------------------------------------------------------------------------- #
def _pearson_similarity(a: pd.Series, b: pd.Series) -> Optional[float]:
    """두 사용자의 평점 벡터로 Pearson 상관계수를 계산한다.

    - 공통 평가 영화가 MIN_COMMON_ITEMS(2)개 미만이면 None.
    - 한쪽 평점의 분산이 0(모든 평점 동일)이면 None.
    - NaN/무한대 등 유효하지 않은 결과는 None (점수 계산 전파 방지).
    - 유효하면 Python float로 반환.
    """
    if a is None or b is None:
        return None

    a = a.dropna().astype(float)
    b = b.dropna().astype(float)

    common = a.index.intersection(b.index)
    if len(common) < MIN_COMMON_ITEMS:
        return None

    x = a.reindex(common).to_numpy(dtype=float)
    y = b.reindex(common).to_numpy(dtype=float)

    x = x - x.mean()
    y = y - y.mean()

    denominator = float(np.sqrt((x ** 2).sum() * (y ** 2).sum()))
    if denominator == 0.0 or not np.isfinite(denominator):
        return None

    result = float((x * y).sum() / denominator)
    if not np.isfinite(result):
        return None

    return result


# --------------------------------------------------------------------------- #
# 평점 행렬 / 사용자 MBTI
# --------------------------------------------------------------------------- #
def _get_user_rating_matrix(ratings: pd.DataFrame) -> pd.DataFrame:
    """평점 데이터를 사용자-영화 평점 행렬(DataFrame)로 변환한다.

    - rate == 0은 미관람/기억 중으로 정의된 값이므로 유효 평점에서 제외.
    - 사용자-영화 중복 평점은 마지막 기록 기준으로 정리(keep="last").
    """
    df = ratings[[COL_USER, COL_MOVIE, COL_RATE]].copy()
    df[COL_RATE] = pd.to_numeric(df[COL_RATE], errors="coerce")
    df = df[df[COL_RATE].notna()]
    df = df[df[COL_RATE] != 0]
    df = df.drop_duplicates(subset=[COL_USER, COL_MOVIE], keep="last")

    if df.empty:
        return pd.DataFrame()

    return df.pivot(index=COL_USER, columns=COL_MOVIE, values=COL_RATE)


def _build_user_mbti(users: pd.DataFrame) -> Dict[str, str]:
    """user -> MBTI 매핑을 생성한다."""
    mapping: Dict[str, str] = {}
    for _, row in users.iterrows():
        uid = row[COL_USER]
        mbti = row[COL_MBTI]
        if pd.notna(mbti):
            mapping[uid] = str(mbti)
    return mapping


# --------------------------------------------------------------------------- #
# 이웃 탐색 / CF 추천
# --------------------------------------------------------------------------- #
def _positive_neighbors(
    user_id: str, pool: List[str], rating_matrix: pd.DataFrame
) -> List[Tuple[str, float]]:
    """후보 풀에서 Pearson 유사도가 0보다 큰 이웃을 반환한다."""
    neighbors: List[Tuple[str, float]] = []
    for other in pool:
        sim = _pearson_similarity(
            rating_matrix.loc[user_id], rating_matrix.loc[other]
        )
        if sim is not None and sim > 0.0:
            neighbors.append((other, sim))
    return neighbors


def _cf_recommendations(
    user_id: str,
    rating_matrix: pd.DataFrame,
    user_mbti: Optional[Dict[str, str]] = None,
    top_n: int = 20,
) -> Tuple[pd.DataFrame, str]:
    """대상 사용자에 대한 협업 필터링 후보(movie, score)를 생성한다.

    Returns:
        (후보 DataFrame, 전략) — 전략은 mbti_cf 또는 cf.
        유효 이웃/후보가 없으면 빈 DataFrame과 cf를 반환하며,
        최종 전략은 recommend에서 popular_fallback으로 결정된다.
    """
    empty = pd.DataFrame(columns=[COL_MOVIE, COL_SCORE])

    if user_id not in rating_matrix.index:
        return empty, STRATEGY_CF

    user_mbti = user_mbti or {}
    others = [u for u in rating_matrix.index if u != user_id]

    mbti = user_mbti.get(user_id)
    strategy = STRATEGY_CF
    neighbors: List[Tuple[str, float]] = []

    # 1) 동일 MBTI 사용자 우선 탐색, 없으면 전체 사용자로 확장
    if mbti:
        same_group = [u for u in others if user_mbti.get(u) == mbti]
        neighbors = _positive_neighbors(user_id, same_group, rating_matrix)
        if neighbors:
            strategy = STRATEGY_MBTI_CF
        else:
            neighbors = _positive_neighbors(user_id, others, rating_matrix)
    else:
        neighbors = _positive_neighbors(user_id, others, rating_matrix)

    if not neighbors:
        return empty, strategy

    rated_by_user = set(rating_matrix.loc[user_id].dropna().index)

    # 2) 후보 영화: 이웃이 평가한 영화 중 대상 사용자가 아직 평가하지 않은 영화
    candidates: Set[str] = set()
    for neighbor_id, _ in neighbors:
        candidates.update(rating_matrix.loc[neighbor_id].dropna().index)
    candidates -= rated_by_user

    # 3) 점수 계산: score = Σ(sim × rating) / Σ(sim)
    scored: List[Tuple[str, float]] = []
    for movie in candidates:
        numerator = 0.0
        denominator = 0.0
        for neighbor_id, sim in neighbors:
            rating = rating_matrix.at[neighbor_id, movie]
            if pd.notna(rating):
                numerator += sim * float(rating)
                denominator += sim
        if denominator > 0.0:
            scored.append((movie, numerator / denominator))

    if not scored:
        return empty, strategy

    df = pd.DataFrame(scored, columns=[COL_MOVIE, COL_SCORE])
    # 정렬: score 내림차순, 동점이면 movie 오름차순
    df = df.sort_values([COL_SCORE, COL_MOVIE], ascending=[False, True])
    return df.head(top_n).reset_index(drop=True), strategy


# --------------------------------------------------------------------------- #
# 인기 영화 Fallback
# --------------------------------------------------------------------------- #
def recommend_popular(
    fallback_movies: pd.DataFrame,
    rated_movie_ids: Optional[Set[str]] = None,
    top_n: int = 20,
) -> pd.DataFrame:
    """average_rating 높은 순으로 인기 영화를 반환한다.

    - rated_movie_ids에 포함된 영화는 제외한다.
    - average_rating을 결과의 score로 매핑하고 source=popular_fallback을 표시.
    - 카탈로그 후보가 부족하면 top_n보다 적게 반환할 수 있다.
    """
    rated_movie_ids = set(rated_movie_ids or [])

    if fallback_movies is None or fallback_movies.empty or top_n <= 0:
        return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)

    df = fallback_movies[~fallback_movies[COL_MOVIE].isin(rated_movie_ids)].copy()
    if df.empty:
        return pd.DataFrame(columns=RECOMMENDATION_COLUMNS)

    df = df.sort_values(COL_AVG_RATING, ascending=False).head(top_n)

    result = pd.DataFrame(
        {
            COL_MOVIE: df[COL_MOVIE].tolist(),
            COL_TITLE: df[COL_TITLE].tolist(),
            COL_SCORE: pd.to_numeric(df[COL_AVG_RATING], errors="coerce").tolist(),
            COL_SOURCE: [STRATEGY_POPULAR_FALLBACK] * len(df),
        }
    )
    return result[RECOMMENDATION_COLUMNS].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 메인 추천 진입점
# --------------------------------------------------------------------------- #
def _make_result(
    user_id: str, strategy: str, rated_movie_count: int, recommendations: pd.DataFrame
) -> Dict:
    """recommend의 반환 구조를 만든다."""
    return {
        "user_id": user_id,
        "strategy": strategy,
        "rated_movie_count": rated_movie_count,
        "recommendations": recommendations,
    }


def recommend(
    user_id: str,
    users: pd.DataFrame,
    ratings: pd.DataFrame,
    fallback_movies: pd.DataFrame,
    top_n: int = 20,
) -> Dict:
    """사용자에게 영화를 추천한다.

    반환 구조: {"user_id", "strategy", "rated_movie_count", "recommendations"}
    recommendations는 [movie, title, score, source] 컬럼을 가진 DataFrame.
    """
    top_n = int(top_n)
    if top_n < 0:
        top_n = 0

    _validate_required_columns(ratings, [COL_USER, COL_MOVIE, COL_RATE], "ratings")
    _validate_required_columns(users, [COL_USER, COL_MBTI], "users")
    _validate_required_columns(
        fallback_movies, [COL_MOVIE, COL_TITLE, COL_AVG_RATING], "fallback_movies"
    )

    rating_matrix = _get_user_rating_matrix(ratings)
    user_mbti = _build_user_mbti(users)

    if user_id in rating_matrix.index:
        user_vec = rating_matrix.loc[user_id].dropna()
        rated_movie_count = int(len(user_vec))
        rated_movie_ids = set(user_vec.index)
    else:
        rated_movie_count = 0
        rated_movie_ids = set()

    # Cold-start: 고유 평가 영화 수가 임계값 미만이면 인기 영화 폴백
    if rated_movie_count < COLD_START_THRESHOLD:
        recs = recommend_popular(fallback_movies, rated_movie_ids, top_n)
        return _make_result(
            user_id, STRATEGY_POPULAR_FALLBACK, rated_movie_count, recs
        )

    cf_recs, cf_strategy = _cf_recommendations(
        user_id, rating_matrix, user_mbti, top_n
    )

    # 유효 이웃/후보 없음 -> CF 후보 없음 -> 인기 영화 폴백
    if cf_recs.empty:
        recs = recommend_popular(fallback_movies, rated_movie_ids, top_n)
        return _make_result(
            user_id, STRATEGY_POPULAR_FALLBACK, rated_movie_count, recs
        )

    # CF 결과에 title/source를 채워 통일된 스키마로 만든다.
    title_map = dict(zip(fallback_movies[COL_MOVIE], fallback_movies[COL_TITLE]))
    cf_recs = cf_recs.copy()
    cf_recs[COL_TITLE] = cf_recs[COL_MOVIE].map(title_map)
    cf_recs[COL_SOURCE] = cf_strategy
    cf_recs = cf_recs[RECOMMENDATION_COLUMNS]

    # CF 후보가 top_n 미만이면 인기 영화로 부족분 보충
    if len(cf_recs) < top_n:
        already = rated_movie_ids | set(cf_recs[COL_MOVIE])
        fill = recommend_popular(fallback_movies, already, top_n - len(cf_recs))
        recs = pd.concat([cf_recs, fill], ignore_index=True)
    else:
        recs = cf_recs

    return _make_result(user_id, cf_strategy, rated_movie_count, recs)


