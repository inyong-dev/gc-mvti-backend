"""이웃 수(K) 그리드 서치 — RMSE 기반.

K는 user-based CF에서 사용할 이웃 수(``n_neighbors``)다.
각 K로 모델을 학습한 뒤 테스트 평점의 RMSE를 계산해 최저 RMSE의 K를 찾는다.

실행:
    python experiments/grid_search_k.py --data ratings.json --k-list 5,10,15,20,25

데이터가 없으면 합성 데이터(경고 표시)로 실행한다. 이 경우 결과는 실측이 아니다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algorithms.collaborative_filtering import (  # noqa: E402
    CollaborativeFiltering,
    Rating,
)
from src.utils.data_utils import split_train_test  # noqa: E402


def build_synthetic_ratings(
    n_users: int = 30, n_movies: int = 20, seed: int = 42
) -> List[Rating]:
    """합성 평점 데이터 (실데이터가 없을 때만 사용)."""
    rng = np.random.default_rng(seed)
    return [
        Rating(f"u{u}", f"m{m}", float(rng.integers(1, 11)))
        for u in range(n_users)
        for m in range(n_movies)
    ]


def load_from_json(path: str) -> Tuple[List[Rating], Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        ratings_raw, users_raw = data, []
    else:
        ratings_raw = data.get("ratings", [])
        users_raw = data.get("users", [])
    ratings = [
        Rating(str(r["user_id"]), str(r["movie_id"]), float(r["rating"]))
        for r in ratings_raw
    ]
    user_mbti = {str(u["id"]): str(u["mbti"]) for u in users_raw if u.get("mbti")}
    return ratings, user_mbti


def _df_to_ratings(df) -> List[Rating]:
    return [
        Rating(str(r["user_id"]), str(r["movie_id"]), float(r["rating"]))
        for _, r in df.iterrows()
    ]


def rmse_for_k(model: CollaborativeFiltering, test: List[Rating], k: int) -> float:
    """이웃 수 K로 테스트 평점의 RMSE를 계산한다."""
    squared = []
    for r in test:
        pred = model.predict(r.user_id, r.movie_id, top_n=k)
        if pred is None:
            pred = model._user_means.get(r.user_id, model._global_mean)
        squared.append((pred - r.rating) ** 2)
    return float(np.sqrt(np.mean(squared))) if squared else float("inf")


def main() -> None:
    parser = argparse.ArgumentParser(description="이웃 수 K 그리드 서치 (RMSE)")
    parser.add_argument("--data", type=str, default=None, help="JSON 경로")
    parser.add_argument("--k-list", type=str, default="5,10,15,20,25")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.data:
        ratings, user_mbti = load_from_json(args.data)
        source = args.data
    else:
        print("[경고] 데이터가 없어 합성 데이터로 실행합니다(실측 아님).")
        ratings = build_synthetic_ratings(seed=args.seed)
        user_mbti = {}
        source = "synthetic"

    n_users = len({r.user_id for r in ratings})
    k_values = [int(x) for x in args.k_list.split(",") if x.strip()]
    k_values = [k for k in k_values if 1 <= k <= n_users - 1]

    if not k_values:
        print(f"유효한 K가 없습니다. K는 1 ~ {n_users - 1} 범위여야 합니다.")
        return

    train_df, test_df = split_train_test(
        ratings, test_size=args.test_size, random_state=args.seed
    )
    train_ratings = _df_to_ratings(train_df)
    test_ratings = _df_to_ratings(test_df)

    print(f"[데이터] {source} — 사용자 {n_users}명, 평점 {len(ratings)}건")
    print(f"[K 범위] {k_values} (상한 = 사용자 수 - 1 = {n_users - 1})\n")

    results: Dict[int, float] = {}
    for k in k_values:
        model = CollaborativeFiltering(
            min_common_items=2, cold_start_threshold=5
        ).fit(train_ratings, user_mbti=user_mbti)
        results[k] = rmse_for_k(model, test_ratings, k)

    best_k = min(results, key=results.get)
    print(f"{'K':>5} {'RMSE':>12}")
    for k in sorted(results):
        marker = " <- best" if k == best_k else ""
        print(f"{k:>5} {results[k]:>12.4f}{marker}")

    print(f"\n최적 K(최저 RMSE): {best_k}")
    print("적용: .env의 CF_N_NEIGHBORS 를 위 값으로 설정하세요.")


if __name__ == "__main__":
    main()
