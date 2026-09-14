"""메모리 기반 협업 필터링 (Pearson 상관계수).

사용자 간 유사도를 Pearson 상관계수로 계산하고, 유사한 이웃들의 평점 가중
평균으로 미평가 영화의 평점을 예측한다.

핵심 기능:
- User-based CF (Pearson 상관계수, 유사도 캐싱 + NumPy 벡터화)
- MBTI 그룹 필터링 (동일 MBTI 사용자 우선, 그룹 부족 시 전체 확장)
- Cold-start 처리 (평가 수가 임계값 미만이면 MBTI 인기 영화 폴백)
- Fallback 전략 (유사 사용자/추천 후보 부족 시 MBTI 인기 영화로 보충)
- 단계별 실행 시간 측정 및 로깅

데이터가 매우 희소하므로(사용자 30명, 평점 600건) 딕셔너리 기반 희소 표현을
사용하여 메모리 사용을 줄인다.
"""
from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class Rating:
    """단일 사용자-영화 평점 레코드."""

    __slots__ = ("user_id", "movie_id", "rating")

    def __init__(self, user_id: str, movie_id: str, rating: float) -> None:
        self.user_id = user_id
        self.movie_id = movie_id
        self.rating = rating


class CollaborativeFiltering:
    """Pearson 상관계수 기반 사용자-기반 협업 필터링."""

    def __init__(
        self,
        min_common_items: int = 2,
        min_similarity: float = 0.0,
        cold_start_threshold: int = 5,
    ) -> None:
        """초기화.

        Args:
            min_common_items: 유사도 계산에 필요한 최소 공통 평가 항목 수.
                공통 항목이 적으면 상관계수가 과대평가되므로 제한을 둔다.
            min_similarity: 이웃으로 인정할 최소 유사도 임계값.
            cold_start_threshold: 이 값 미만의 평가를 가진 사용자는 Cold-start로
                간주해 인기 영화 폴백을 적용한다.
        """
        self.min_common_items = min_common_items
        self.min_similarity = min_similarity
        self.cold_start_threshold = cold_start_threshold

        # user_id -> {movie_id: rating}
        self._user_ratings: Dict[str, Dict[str, float]] = {}
        # movie_id -> {user_id: rating} (역인덱스, 후보 영화 탐색/인기도 집계용)
        self._item_ratings: Dict[str, Dict[str, float]] = {}
        # 사용자별 평점 평균 (예측 시 기준선으로 사용)
        self._user_means: Dict[str, float] = {}
        # user_id -> MBTI 유형 (그룹 필터링용)
        self._user_mbti: Dict[str, str] = {}
        # 전체 평점의 평균 (예측 불가 시 기준선 폴백용)
        self._global_mean: float = 0.0
        # (user_a, user_b) 정렬 키 -> Pearson 유사도 캐시
        self._similarity_cache: Dict[Tuple[str, str], float] = {}

    def fit(
        self,
        ratings: Sequence[Rating],
        user_mbti: Optional[Dict[str, str]] = None,
    ) -> "CollaborativeFiltering":
        """평점 데이터를 적재하여 사용자-아이템 행렬을 구축한다.

        Args:
            ratings: 평점 레코드 시퀀스.
            user_mbti: user_id -> MBTI 매핑. 미제공 시 MBTI 필터링은 비활성화.

        Returns:
            self (메서드 체이닝 지원)
        """
        self._user_ratings.clear()
        self._item_ratings.clear()
        self._user_means.clear()
        self._user_mbti = dict(user_mbti) if user_mbti else {}
        self._similarity_cache.clear()

        for r in ratings:
            self._user_ratings.setdefault(r.user_id, {})[r.movie_id] = r.rating
            self._item_ratings.setdefault(r.movie_id, {})[r.user_id] = r.rating

        for user_id, items in self._user_ratings.items():
            self._user_means[user_id] = float(np.mean(list(items.values())))

        all_ratings = [r.rating for r in ratings]
        self._global_mean = float(np.mean(all_ratings)) if all_ratings else 0.0

        return self

    # ------------------------------------------------------------------ #
    # 유사도 계산
    # ------------------------------------------------------------------ #
    def pearson_similarity(self, user_a: str, user_b: str) -> float:
        """두 사용자 간 Pearson 상관계수를 계산한다 (결과 캐싱).

        공통으로 평가한 영화가 ``min_common_items`` 미만이면 0을 반환한다.
        유사도는 대칭이므로 정렬된 튜플을 키로 캐시해 중복 계산을 피한다.
        """
        if user_a == user_b:
            return 1.0

        key = (user_a, user_b) if user_a < user_b else (user_b, user_a)
        cached = self._similarity_cache.get(key)
        if cached is not None:
            return cached

        a_ratings = self._user_ratings[user_a]
        b_ratings = self._user_ratings[user_b]

        common_items = [m for m in a_ratings if m in b_ratings]
        if len(common_items) < self.min_common_items:
            self._similarity_cache[key] = 0.0
            return 0.0

        a_vec = np.array([a_ratings[m] for m in common_items], dtype=float)
        b_vec = np.array([b_ratings[m] for m in common_items], dtype=float)

        a_diff = a_vec - a_vec.mean()
        b_diff = b_vec - b_vec.mean()
        denominator = float(np.sqrt((a_diff ** 2).sum() * (b_diff ** 2).sum()))

        # 분산이 0(모든 평점 동일)이면 상관계수가 정의되지 않는다.
        if denominator == 0.0:
            self._similarity_cache[key] = 0.0
            return 0.0

        result = float((a_diff * b_diff).sum() / denominator)
        self._similarity_cache[key] = result
        return result

    def _similarities(
        self, user_id: str, pool: Sequence[str]
    ) -> List[Tuple[str, float]]:
        """주어진 후보 풀에 대해 유사도를 계산해 내림차순 정렬해 반환한다."""
        similarities: List[Tuple[str, float]] = []
        for other_id in pool:
            sim = self.pearson_similarity(user_id, other_id)
            if sim > self.min_similarity:
                similarities.append((other_id, sim))
        similarities.sort(key=lambda pair: pair[1], reverse=True)
        return similarities

    def _neighbors(
        self, user_id: str, top_n: int, use_mbti: bool = True
    ) -> Tuple[List[Tuple[str, float]], str]:
        """대상 사용자와 가장 유사한 이웃과 그 출처를 반환한다.

        MBTI 필터링 활성화 시 동일 MBTI 사용자에서 이웃을 우선 탐색하고,
        그룹 내 이웃이 없으면(희소 데이터 대응) 전체 사용자로 확장한다.

        Returns:
            (이웃 리스트, 출처) — 출처는 ``"mbti"``, ``"all"``, ``"none"`` 중 하나.
        """
        if user_id not in self._user_ratings:
            return [], "none"

        mbti = self._user_mbti.get(user_id)
        others = [u for u in self._user_ratings if u != user_id]

        if use_mbti and mbti:
            same_group = [u for u in others if self._user_mbti.get(u) == mbti]
            group_neighbors = self._similarities(user_id, same_group)[:top_n]
            if group_neighbors:
                return group_neighbors, "mbti"

        return self._similarities(user_id, others)[:top_n], "all"

    # ------------------------------------------------------------------ #
    # 평점 예측 / 추천
    # ------------------------------------------------------------------ #
    def predict(
        self, user_id: str, movie_id: str, top_n: int = 20, use_mbti: bool = True
    ) -> Optional[float]:
        """사용자의 특정 영화에 대한 평점을 예측한다.

        예측식(평균 중심 보정):
            본인 평균 + Σ(유사도 * (이웃 평점 - 이웃 평균)) / Σ|유사도|

        이웃이 없으면 ``None``을 반환한다.
        """
        if user_id not in self._user_ratings:
            return None

        user_mean = self._user_means[user_id]
        neighbors, _ = self._neighbors(user_id, top_n, use_mbti=use_mbti)

        weighted_sum = 0.0
        sim_sum = 0.0
        for neighbor_id, sim in neighbors:
            neighbor_items = self._user_ratings[neighbor_id]
            if movie_id not in neighbor_items:
                continue
            neighbor_mean = self._user_means[neighbor_id]
            weighted_sum += sim * (neighbor_items[movie_id] - neighbor_mean)
            sim_sum += abs(sim)

        if sim_sum == 0.0:
            return None

        return user_mean + weighted_sum / sim_sum

    def popular_items(
        self,
        top_n: int = 10,
        mbti: Optional[str] = None,
        exclude: Optional[Set[str]] = None,
        min_ratings: int = 1,
    ) -> List[Tuple[str, float]]:
        """인기 영화 목록을 반환한다 (Cold-start/Fallback 전략용).

        인기도 기준: 평점 개수 내림차순, 동률이면 평균 평점 내림차순.

        Args:
            top_n: 반환 개수.
            mbti: 특정 MBTI 그룹으로 한정하려는 경우 그 MBTI 문자열.
            exclude: 제외할 영화 ID 집합 (이미 평가한 영화 등).
            min_ratings: 인기 집계에 포함할 최소 평점 수.
        """
        exclude = exclude or set()
        counts: Dict[str, int] = {}
        averages: Dict[str, float] = {}

        for movie, user_ratings in self._item_ratings.items():
            if movie in exclude:
                continue

            if mbti is not None:
                # MBTI 그룹 내 사용자만 집계
                user_ratings = {
                    u: r
                    for u, r in user_ratings.items()
                    if self._user_mbti.get(u) == mbti
                }
            if len(user_ratings) < min_ratings:
                continue

            counts[movie] = len(user_ratings)
            averages[movie] = sum(user_ratings.values()) / len(user_ratings)

        ranked = sorted(
            counts.items(), key=lambda kv: (kv[1], averages[kv[0]]), reverse=True
        )
        return [(movie, round(averages[movie], 4)) for movie, _ in ranked[:top_n]]

    def _popular_fallback(
        self,
        mbti: Optional[str],
        top_n: int,
        use_mbti: bool,
        exclude: Optional[Set[str]] = None,
    ) -> Tuple[List[Tuple[str, float]], str]:
        """인기 영화 폴백: MBTI 그룹 인기 영화 우선, 부족 시 전체 인기 영화 보충.

        Returns:
            (추천 리스트, 전략) — 전략은 ``"mbti_popular"`` 또는 ``"popular"``.
        """
        exclude = exclude or set()
        recs: List[Tuple[str, float]] = []
        used_mbti = False

        if use_mbti and mbti:
            recs = self.popular_items(top_n, mbti=mbti, exclude=exclude)
            used_mbti = bool(recs)

        if len(recs) < top_n:
            # MBTI 인기 영화로 부족한 만큼 전체 인기 영화로 보충
            already = exclude | {movie for movie, _ in recs}
            fill = self.popular_items(top_n - len(recs), exclude=already)
            recs = recs + fill

        strategy = "mbti_popular" if used_mbti else "popular"
        return recs, strategy

    def _score_candidates(
        self,
        user_id: str,
        candidates: Set[str],
        neighbors: List[Tuple[str, float]],
    ) -> List[Tuple[str, float]]:
        """각 후보 영화의 추천 점수를 이웃 평점의 가중평균으로 계산한다.

        NumPy 벡터화로 이웃 평점/유사도 배열을 한 번에 연산해 루프 비용을 줄인다.
        """
        user_mean = self._user_means[user_id]

        neighbor_ids = [nid for nid, _ in neighbors]
        neighbor_sims = np.array([sim for _, sim in neighbors], dtype=float)
        neighbor_means = np.array(
            [self._user_means[nid] for nid in neighbor_ids], dtype=float
        )

        predictions: List[Tuple[str, float]] = []
        for movie_id in candidates:
            has_rated = np.array(
                [movie_id in self._user_ratings[nid] for nid in neighbor_ids],
                dtype=bool,
            )
            if not has_rated.any():
                continue

            ratings = np.array(
                [self._user_ratings[nid].get(movie_id, 0.0) for nid in neighbor_ids],
                dtype=float,
            )
            sims = np.where(has_rated, neighbor_sims, 0.0)

            # 가중평균 (평균 중심 보정): user_mean + Σ sim*(r - mean) / Σ|sim|
            weighted_sum = float(np.sum(sims * (ratings - neighbor_means)))
            sim_sum = float(np.sum(np.abs(sims)))
            if sim_sum == 0.0:
                continue

            predictions.append((movie_id, user_mean + weighted_sum / sim_sum))

        return predictions

    def _log_done(self, start: float, strategy: str, count: int) -> None:
        """추천 완료 로그를 남긴다."""
        logger.info(
            "추천 완료 (전략=%s): %d건 (%.2f ms)",
            strategy,
            count,
            (time.perf_counter() - start) * 1000,
        )

    def recommend_with_strategy(
        self,
        user_id: str,
        top_n: int = 10,
        n_neighbors: int = 20,
        use_mbti: bool = True,
    ) -> Tuple[List[Tuple[str, float]], str]:
        """추천과 함께 사용된 전략을 반환한다.

        흐름: MBTI 조회 -> (Cold-start면 폴백) -> 이웃 탐색 -> 후보 수집 ->
        점수 계산(가중평균) -> 이미 평가한 영화 제외 -> 상위 N개 ->
        (후보 부족 시) MBTI 인기 영화로 보충.

        전략 종류:
        - ``"mbti_cf"``: 동일 MBTI 그룹 이웃 기반 CF
        - ``"cf"``: 전체 사용자 이웃 기반 CF (MBTI 그룹 부족 시 확장)
        - ``"mbti_popular"``: MBTI 그룹 인기 영화 폴백
        - ``"popular"``: 전체 인기 영화 폴백
        - ``"empty"``: 데이터 자체가 없음
        """
        overall_start = time.perf_counter()
        logger.info("추천 시작: user=%s, top_n=%d", user_id, top_n)

        # 0) 데이터 부족
        if not self._user_ratings:
            logger.warning("데이터 부족: 평점 데이터가 없음")
            return [], "empty"

        rated_by_user: Set[str] = set(self._user_ratings.get(user_id, {}).keys())

        # 1) MBTI 조회
        mbti = self._user_mbti.get(user_id)
        logger.debug("MBTI 조회: user=%s mbti=%s", user_id, mbti)

        # 2) Cold-start: 평가 수가 임계값 미만이면 인기 영화 폴백
        if len(rated_by_user) < self.cold_start_threshold:
            logger.info(
                "Cold-start 감지: user=%s 평가 %d건 (< %d) -> 인기 영화 폴백",
                user_id,
                len(rated_by_user),
                self.cold_start_threshold,
            )
            recs, strategy = self._popular_fallback(
                mbti, top_n, use_mbti, exclude=rated_by_user
            )
            self._log_done(overall_start, strategy, len(recs))
            return recs, strategy

        # 3) 이웃 탐색 (유사도 캐시 활용)
        t0 = time.perf_counter()
        neighbors, source = self._neighbors(user_id, n_neighbors, use_mbti=use_mbti)
        logger.debug(
            "이웃 탐색: %d명 (%.2f ms)",
            len(neighbors),
            (time.perf_counter() - t0) * 1000,
        )

        strategy = "mbti_cf" if source == "mbti" else "cf"

        # 유사 사용자 없음 -> 인기 영화 폴백
        if not neighbors:
            logger.info("유사 사용자 없음: user=%s -> 인기 영화 폴백", user_id)
            recs, strategy = self._popular_fallback(
                mbti, top_n, use_mbti, exclude=rated_by_user
            )
            self._log_done(overall_start, strategy, len(recs))
            return recs, strategy

        # 4) 후보 영화 수집 (이미 평가한 영화 제외)
        candidates: Set[str] = set()
        for neighbor_id, _ in neighbors:
            candidates.update(self._user_ratings[neighbor_id].keys())
        candidates -= rated_by_user
        logger.debug("후보 영화 수집: %d개", len(candidates))

        # 추천 후보 없음 -> 인기 영화 폴백
        if not candidates:
            logger.info("추천 후보 없음: user=%s -> 인기 영화 폴백", user_id)
            recs, strategy = self._popular_fallback(
                mbti, top_n, use_mbti, exclude=rated_by_user
            )
            self._log_done(overall_start, strategy, len(recs))
            return recs, strategy

        # 5) 점수 계산 (가중평균, NumPy 벡터화)
        t0 = time.perf_counter()
        predictions = self._score_candidates(user_id, candidates, neighbors)
        logger.debug(
            "점수 계산: %d개 (%.2f ms)",
            len(predictions),
            (time.perf_counter() - t0) * 1000,
        )

        predictions.sort(key=lambda pair: pair[1], reverse=True)
        recommendations = predictions[:top_n]

        # 6) 추천 후보 부족 시 MBTI 인기 영화로 보충 (모든 사용자에게 결과 보장)
        if len(recommendations) < top_n:
            logger.info(
                "추천 후보 부족: %d/%d -> 인기 영화로 보충",
                len(recommendations),
                top_n,
            )
            already = set(rated_by_user) | {movie for movie, _ in recommendations}
            fill, _ = self._popular_fallback(
                mbti, top_n - len(recommendations), use_mbti, exclude=already
            )
            recommendations = recommendations + fill

        self._log_done(overall_start, strategy, len(recommendations))
        return recommendations, strategy

    def recommend(
        self,
        user_id: str,
        top_n: int = 10,
        n_neighbors: int = 20,
        use_mbti: bool = True,
    ) -> List[Tuple[str, float]]:
        """사용자에게 영화를 추천한다.

        후보 영화는 이웃들이 평가한 영화 중 대상 사용자가 아직 평가하지 않은
        영화로 한정한다. (전체 150k 영화를 모두 평가하는 비용을 피하기 위함)

        Cold-start이거나 이웃/후보가 부족하면 인기 영화 폴백을 적용한다.

        Returns:
            (movie_id, score) 튜플 리스트 (점수 내림차순)
        """
        recommendations, _ = self.recommend_with_strategy(
            user_id, top_n=top_n, n_neighbors=n_neighbors, use_mbti=use_mbti
        )
        return recommendations

    def evaluate_rmse(self, ratings: Sequence[Rating]) -> Optional[float]:
        """주어진 평점 셋에 대한 RMSE를 계산한다.

        예측이 불가능한 (user, movie) 쌍은 본인 평균, 그것도 없으면 전체 평균으로
        대체해 모든 평가 쌍이 RMSE에 기여하도록 한다.
        """
        if not ratings:
            return None

        squared_errors: List[float] = []
        for r in ratings:
            pred = self.predict(r.user_id, r.movie_id)
            if pred is None:
                # 콜드 스타트/이웃 부족 쌍은 기준선으로 대체
                pred = self._user_means.get(r.user_id, self._global_mean)
            squared_errors.append((pred - r.rating) ** 2)

        return float(np.sqrt(np.mean(squared_errors)))
