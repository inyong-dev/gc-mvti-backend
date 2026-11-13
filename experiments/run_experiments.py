"""MVTI 실측 실험 하네스 (평가용 코드 — 서비스 로직 변경 없음).

이 스크립트는 ``src/``의 추천 로직을 **수정하지 않고** 재현 가능한 실측 데이터를
산출하기 위한 평가용 코드다. 다음 5개 실험을 수행한다.

- Experiment 1: Rating sparsity analysis
- Experiment 2: Pearson CF recommendation quality (RMSE)
- Experiment 3: Pearson CF vs Neural CF (RMSE)
- Experiment 4: MBTI Filtering effect
- Experiment 5: Cold-start / Fallback stability

실행 전제 (이 스크립트가 "실측"을 만들기 위한 조건):
1. Python 3.8+ 및 ``requirements.txt`` 의존성 설치 (numpy/pandas/sklearn 등)
2. 데이터 소스 중 하나:
   - ``--data <path>`` : 로컬 JSON/CSV 파일
   - 또는 ``FIREBASE_SERVICE_ACCOUNT_KEY`` / ``FIREBASE_CREDENTIALS_JSON`` 환경 변수
   - 둘 다 없으면 **합성 데이터(경고 표시)**로 실행 — 이 값은 실측값이 아니다.

실행 예:
    python experiments/run_experiments.py --data ratings.json --top-k 10 --seed 42
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.algorithms.collaborative_filtering import (  # noqa: E402
    CollaborativeFiltering,
    Rating,
)
from src.utils.data_utils import split_train_test  # noqa: E402


# --------------------------------------------------------------------------- #
# 데이터 로드
# --------------------------------------------------------------------------- #
def build_synthetic_ratings(
    n_users: int = 30, n_movies: int = 150000, seed: int = 42
) -> List[Rating]:
    """합성 평점 데이터 생성 (실제 데이터가 없을 때만 사용).

    경고: 이 데이터는 **합성**이며, 원 프로젝트의 실측값을 대체할 수 없다.
    """
    rng = np.random.default_rng(seed)
    ratings: List[Rating] = []
    seen = set()
    for u in range(n_users):
        for _ in range(int(rng.integers(15, 25))):
            movie = int(rng.integers(0, n_movies))
            if (u, movie) in seen:
                continue
            seen.add((u, movie))
            ratings.append(Rating(f"u{u}", f"m{movie}", float(rng.integers(1, 6))))
    return ratings


def _df_to_ratings(df) -> List[Rating]:
    return [
        Rating(str(r["user_id"]), str(r["movie_id"]), float(r["rating"]))
        for _, r in df.iterrows()
    ]


def load_from_json(path: str) -> Tuple[List[Rating], Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        ratings_raw = data
        users_raw: List[dict] = []
    else:
        ratings_raw = data.get("ratings", [])
        users_raw = data.get("users", [])
    ratings = [
        Rating(str(r["user_id"]), str(r["movie_id"]), float(r["rating"]))
        for r in ratings_raw
    ]
    user_mbti = {str(u["id"]): str(u["mbti"]) for u in users_raw if u.get("mbti")}
    return ratings, user_mbti


def load_from_csv(path: str) -> Tuple[List[Rating], Dict[str, str]]:
    import pandas as pd

    df = pd.read_csv(path)
    ratings = [
        Rating(str(r.user_id), str(r.movie_id), float(r.rating))
        for r in df.itertuples()
    ]
    return ratings, {}


def load_from_firebase() -> Tuple[List[Rating], Dict[str, str]]:
    from src import firebase_client

    raw_ratings = firebase_client.get_all_ratings()
    ratings = [
        Rating(str(r["user_id"]), str(r["movie_id"]), float(r["rating"]))
        for r in raw_ratings
    ]
    try:
        raw_users = firebase_client.get_all_users()
    except firebase_client.FirebaseError:
        raw_users = []
    user_mbti = {str(u["id"]): str(u["mbti"]) for u in raw_users if u.get("mbti")}
    return ratings, user_mbti


def load_data(
    data_path: Optional[str],
) -> Tuple[List[Rating], Dict[str, str], str]:
    """데이터 로드. (ratings, user_mbti, source_label) 반환."""
    if data_path:
        if data_path.endswith(".csv"):
            ratings, mbti = load_from_csv(data_path)
            return ratings, mbti, f"local_csv:{data_path}"
        ratings, mbti = load_from_json(data_path)
        return ratings, mbti, f"local_json:{data_path}"

    # Firebase 자격 증명이 환경에 있으면 실제 데이터 사용
    try:
        from config import config

        if config.firebase_service_account_key or config.firebase_credentials_json:
            ratings, mbti = load_from_firebase()
            return ratings, mbti, "firebase"
    except Exception:
        pass

    # 둘 다 없으면 합성 데이터 (실측이 아님을 명시)
    ratings = build_synthetic_ratings()
    return ratings, {}, "SYNTHETIC (not measured)"



# --------------------------------------------------------------------------- #
# Experiment 1: 희소성 분석
# --------------------------------------------------------------------------- #
def experiment_1_sparsity(
    ratings: List[Rating], n_items: Optional[int] = None
) -> dict:
    users = sorted({r.user_id for r in ratings})
    items = sorted({r.movie_id for r in ratings})
    n_users = len(users)
    n_rated_items = len(items)
    n_ratings = len(ratings)

    # 가능한 조합: 사용자 수 × (전체 카탈로그 or 평가에 등장한 영화 수)
    catalog = n_items if n_items is not None else n_rated_items
    possible_pairs = n_users * catalog
    density = (n_ratings / possible_pairs) if possible_pairs else 0.0
    sparsity = 1.0 - density

    per_user: Dict[str, int] = {}
    for r in ratings:
        per_user[r.user_id] = per_user.get(r.user_id, 0) + 1
    counts = list(per_user.values())

    # 사용자 간 공통 평가 영화 수 분포
    user_items: Dict[str, set] = {}
    for r in ratings:
        user_items.setdefault(r.user_id, set()).add(r.movie_id)

    common_counts: List[int] = []
    zero_common = 0
    pairs = 0
    for i, ua in enumerate(users):
        for ub in users[i + 1:]:
            pairs += 1
            c = len(user_items[ua] & user_items[ub])
            common_counts.append(c)
            if c == 0:
                zero_common += 1

    return {
        "n_users": n_users,
        "n_rated_items": n_rated_items,
        "catalog_items": catalog,
        "n_ratings": n_ratings,
        "possible_pairs": possible_pairs,
        "density": density,
        "sparsity": sparsity,
        "avg_ratings_per_user": float(np.mean(counts)) if counts else 0.0,
        "min_ratings_per_user": min(counts) if counts else 0,
        "max_ratings_per_user": max(counts) if counts else 0,
        "common_rating_pairs": pairs,
        "zero_common_pairs": zero_common,
        "zero_common_ratio": (zero_common / pairs) if pairs else 0.0,
        "avg_common_ratings": float(np.mean(common_counts)) if common_counts else 0.0,
    }


# --------------------------------------------------------------------------- #
# Experiment 2/3: CF / NCF 추천 품질 (RMSE)
# --------------------------------------------------------------------------- #
def _rmse_cf(train: List[Rating], test: List[Rating]) -> Optional[float]:
    cf = CollaborativeFiltering(min_common_items=2, cold_start_threshold=5).fit(
        train
    )
    return cf.evaluate_rmse(test)


def _rmse_ncf(train: List[Rating], test: List[Rating]) -> Optional[float]:
    from src.algorithms.neural_cf import (
        NeuralCollaborativeFiltering,
        _TENSORFLOW_AVAILABLE,
    )

    if not _TENSORFLOW_AVAILABLE:
        return None
    ncf = NeuralCollaborativeFiltering(epochs=20).fit(train)
    return ncf.evaluate_rmse(test)


def experiment_23_quality(
    ratings: List[Rating], test_size: float, seed: int
) -> dict:
    train_df, test_df = split_train_test(
        ratings, test_size=test_size, random_state=seed
    )
    train = _df_to_ratings(train_df)
    test = _df_to_ratings(test_df)

    return {
        "n_train": len(train),
        "n_test": len(test),
        "test_size": test_size,
        "seed": seed,
        "cf_rmse": _rmse_cf(train, test),
        "ncf_rmse": _rmse_ncf(train, test),
    }


# --------------------------------------------------------------------------- #
# Experiment 4: MBTI Filtering 효과
# --------------------------------------------------------------------------- #
def experiment_4_mbti(
    ratings: List[Rating], user_mbti: Dict[str, str], top_k: int
) -> List[dict]:
    """동일 사용자에 대해 use_mbti=True vs False를 비교한다.

    읽기 전용으로 내부 구조(_user_ratings 등)를 참조해 후보 사용자 수/유사
    사용자 수/공통 평가 수/추천 후보 수/Top-K 충족 여부를 측정한다.
    추천 로직은 변경하지 않는다.
    """
    cf = CollaborativeFiltering(min_common_items=2, cold_start_threshold=5).fit(
        ratings, user_mbti=user_mbti
    )

    def _common(a: str, b: str) -> int:
        return len(set(cf._user_ratings[a]) & set(cf._user_ratings[b]))

    rows: List[dict] = []
    for user_id in sorted({r.user_id for r in ratings}):
        mbti = user_mbti.get(user_id)
        others = [u for u in cf._user_ratings if u != user_id]
        same_group = [u for u in others if user_mbti.get(u) == mbti] if mbti else []

        recs_on, strategy_on = cf.recommend_with_strategy(
            user_id, top_n=top_k, use_mbti=True
        )
        recs_off, strategy_off = cf.recommend_with_strategy(
            user_id, top_n=top_k, use_mbti=False
        )
        neighbors_on, _ = cf._neighbors(user_id, 20, use_mbti=True)
        neighbors_off, _ = cf._neighbors(user_id, 20, use_mbti=False)

        rows.append(
            {
                "user_id": user_id,
                "mbti": mbti,
                "candidate_users_mbti": len(same_group),
                "candidate_users_all": len(others),
                "common_ratings_mbti_group": sum(_common(user_id, u) for u in same_group),
                "common_ratings_all": sum(_common(user_id, u) for u in others),
                "neighbors_mbti": len(neighbors_on),
                "neighbors_all": len(neighbors_off),
                "strategy_mbti": strategy_on,
                "strategy_all": strategy_off,
                "n_recs_mbti": len(recs_on),
                "n_recs_all": len(recs_off),
                "topk_fulfilled_mbti": len(recs_on) >= top_k,
                "topk_fulfilled_all": len(recs_off) >= top_k,
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Experiment 5: Cold-start / Fallback 안정성
# --------------------------------------------------------------------------- #
def experiment_5_stability(
    ratings: List[Rating],
    user_mbti: Dict[str, str],
    top_k: int,
    cold_start_threshold: int = 5,
) -> dict:
    cf = CollaborativeFiltering(
        min_common_items=2, cold_start_threshold=cold_start_threshold
    ).fit(ratings, user_mbti=user_mbti)

    users = sorted({r.user_id for r in ratings})
    n_users = len(users)

    strategy_counts: Dict[str, int] = {}
    n_cold = 0
    n_empty = 0
    n_underfill = 0
    n_topk_ok = 0
    n_fallback = 0
    fallback_strategies = {"mbti_popular", "popular", "empty"}

    for user_id in users:
        recs, strategy = cf.recommend_with_strategy(
            user_id, top_n=top_k, use_mbti=True
        )
        strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
        if len(cf._user_ratings[user_id]) < cold_start_threshold:
            n_cold += 1
        if strategy in fallback_strategies:
            n_fallback += 1
        if len(recs) == 0:
            n_empty += 1
        if len(recs) < top_k:
            n_underfill += 1
        else:
            n_topk_ok += 1

    return {
        "n_users": n_users,
        "top_k": top_k,
        "cold_start_threshold": cold_start_threshold,
        "n_cold_start": n_cold,
        "cold_start_ratio": n_cold / n_users if n_users else 0.0,
        "strategy_counts": strategy_counts,
        "empty_rate": n_empty / n_users if n_users else 0.0,
        "underfill_rate": n_underfill / n_users if n_users else 0.0,
        "topk_response_rate": n_topk_ok / n_users if n_users else 0.0,
        "fallback_invocation_rate": n_fallback / n_users if n_users else 0.0,
    }



# --------------------------------------------------------------------------- #
# 메인
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="MVTI 실험 하네스")
    parser.add_argument("--data", type=str, default=None, help="로컬 JSON/CSV 경로")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--n-items",
        type=int,
        default=None,
        help="희소도 계산용 전체 카탈로그 영화 수 (기본: 평가에 등장한 영화 수)",
    )
    args = parser.parse_args()

    ratings, user_mbti, source = load_data(args.data)
    print(f"[데이터 소스] {source}")
    print(f"[데이터 로드] 평점 {len(ratings)}건, MBTI 매핑 {len(user_mbti)}명\n")

    print("=" * 70)
    print("Experiment 1: Rating sparsity analysis")
    print("=" * 70)
    r1 = experiment_1_sparsity(ratings, n_items=args.n_items)
    for k, v in r1.items():
        print(f"  {k:24s}: {v}")

    print("\n" + "=" * 70)
    print("Experiment 2/3: CF vs Neural CF (RMSE)")
    print("=" * 70)
    r23 = experiment_23_quality(ratings, args.test_size, args.seed)
    for k, v in r23.items():
        print(f"  {k:24s}: {v}")

    print("\n" + "=" * 70)
    print("Experiment 4: MBTI Filtering effect")
    print("=" * 70)
    r4 = experiment_4_mbti(ratings, user_mbti, args.top_k)
    for row in r4:
        print(
            f"  user={row['user_id']:6s} mbti={str(row['mbti']):5s} "
            f"neighbors(mbti={row['neighbors_mbti']:2d}, all={row['neighbors_all']:2d}) "
            f"recs(mbti={row['n_recs_mbti']:2d}, all={row['n_recs_all']:2d}) "
            f"strategy(mbti={row['strategy_mbti']}, all={row['strategy_all']})"
        )

    print("\n" + "=" * 70)
    print("Experiment 5: Cold-start / Fallback stability")
    print("=" * 70)
    r5 = experiment_5_stability(ratings, user_mbti, args.top_k)
    for k, v in r5.items():
        print(f"  {k:24s}: {v}")


if __name__ == "__main__":
    main()

