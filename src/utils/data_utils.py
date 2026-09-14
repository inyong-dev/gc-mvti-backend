"""데이터 처리 유틸리티.

평점 데이터를 로드/변환/분할하고 희소도를 계산하는 헬퍼 함수들을 제공한다.
scikit-learn을 사용해 학습/테스트 분할과 코사인 유사도 계산을 수행한다.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.algorithms.collaborative_filtering import Rating


def compute_sparsity(ratings: Sequence[Rating], n_users: int, n_items: int) -> float:
    """평점 행렬의 희소도(sparsity)를 계산한다.

    희소도 = 1 - (실제 평점 수 / 가능한 모든 평점 수)
    MVTI 데이터의 희소도는 약 99.99%에 달한다.
    """
    if n_users == 0 or n_items == 0:
        return 1.0
    density = len(ratings) / (n_users * n_items)
    return 1.0 - density


def ratings_to_dataframe(ratings: Sequence[Rating]) -> pd.DataFrame:
    """Rating 리스트를 DataFrame으로 변환한다."""
    return pd.DataFrame(
        [
            {"user_id": r.user_id, "movie_id": r.movie_id, "rating": r.rating}
            for r in ratings
        ]
    )


def build_user_item_matrix(
    ratings: Sequence[Rating],
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """희소 사용자-아이템 평점 행렬(DataFrame)을 구축한다.

    Returns:
        (행렬, 사용자 ID 목록, 영화 ID 목록)
    """
    df = ratings_to_dataframe(ratings)
    matrix = df.pivot(index="user_id", columns="movie_id", values="rating")
    return matrix, list(matrix.index), list(matrix.columns)


def split_train_test(
    ratings: Sequence[Rating], test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """평점 데이터를 학습/테스트 셋으로 분할한다 (scikit-learn 사용)."""
    from sklearn.model_selection import train_test_split

    df = ratings_to_dataframe(ratings)
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state
    )
    return train_df, test_df


def cosine_similarity_matrix(matrix: pd.DataFrame) -> np.ndarray:
    """행(row=사용자) 간 코사인 유사도 행렬을 계산한다 (scikit-learn 사용).

    결측값(NaN)은 0으로 대체해 희소 행렬에 대응한다.
    """
    from sklearn.metrics.pairwise import cosine_similarity

    filled = matrix.fillna(0.0).values
    return cosine_similarity(filled)


def rmse(actuals: Sequence[float], predictions: Sequence[float]) -> float:
    """실제 값과 예측 값 간의 RMSE(Root Mean Squared Error)를 계산한다.

    RMSE가 낮을수록 예측 정확도가 높다. CF vs Neural CF 정확도 비교에 사용한다.
    """
    if len(actuals) == 0 or len(actuals) != len(predictions):
        return float("nan")

    squared_errors = [(a - p) ** 2 for a, p in zip(actuals, predictions)]
    return float(np.sqrt(np.mean(squared_errors)))
