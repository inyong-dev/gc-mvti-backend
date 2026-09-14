"""Neural CF 모델 단위 테스트 (TensorFlow 미설치 시 skip)."""
from __future__ import annotations

from typing import List

import pytest

from src.algorithms.collaborative_filtering import Rating
from src.algorithms.neural_cf import (
    NeuralCollaborativeFiltering,
    _TENSORFLOW_AVAILABLE,
)

pytestmark = pytest.mark.skipif(
    not _TENSORFLOW_AVAILABLE, reason="TensorFlow 미설치"
)


def _sample_ratings() -> List[Rating]:
    return [
        Rating("A", "m1", 5.0),
        Rating("A", "m2", 4.0),
        Rating("A", "m3", 3.0),
        Rating("B", "m1", 4.0),
        Rating("B", "m2", 3.0),
        Rating("B", "m3", 2.0),
        Rating("B", "m4", 5.0),
    ]


def test_fit_and_predict() -> None:
    model = NeuralCollaborativeFiltering(epochs=3).fit(_sample_ratings())
    pred = model.predict("A", "m1")
    assert pred is not None
    assert isinstance(pred, float)


def test_recommend_excludes_rated() -> None:
    model = NeuralCollaborativeFiltering(epochs=3).fit(_sample_ratings())
    recs = model.recommend("A", top_n=10)
    movie_ids = [movie for movie, _ in recs]

    # A가 평가한 영화는 제외
    assert "m1" not in movie_ids
    # 이웃(B)이 평가한 m4가 후보에 포함
    assert "m4" in movie_ids
