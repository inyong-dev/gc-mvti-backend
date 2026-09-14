"""Neural Collaborative Filtering (NCF) — 비교 실험용 (선택 구현).

사용자/아이템 임베딩과 MLP를 결합해 비선형 상호작용을 학습하는 간단한
NCF(Generalized Matrix Factorization + MLP) 모델이다.

메모리 기반 CF(Pearson)와의 성능 비교를 위해 사용하며, TensorFlow 의존성이
무거우므로 기본적으로는 비활성화되어 있다.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.algorithms.collaborative_filtering import Rating

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    _TENSORFLOW_AVAILABLE = True
except ImportError:  # TensorFlow 미설치 환경 대비
    tf = None  # type: ignore
    keras = None  # type: ignore
    layers = None  # type: ignore
    _TENSORFLOW_AVAILABLE = False


class NeuralCollaborativeFiltering:
    """임베딩 + MLP 기반 신경망 협업 필터링 (비교용)."""

    def __init__(
        self,
        n_factors: int = 8,
        hidden_units: Tuple[int, ...] = (32, 16),
        epochs: int = 20,
        batch_size: int = 64,
    ) -> None:
        """초기화.

        Args:
            n_factors: 임베딩 차원.
            hidden_units: MLP 은닉층 유닛 수.
            epochs: 학습 에포크 수.
            batch_size: 미니배치 크기.
        """
        if not _TENSORFLOW_AVAILABLE:
            raise ImportError(
                "TensorFlow가 설치되어 있지 않습니다. neural_cf 사용을 위해 "
                "tensorflow를 설치하세요."
            )

        self.n_factors = n_factors
        self.hidden_units = hidden_units
        self.epochs = epochs
        self.batch_size = batch_size

        self._user_to_idx: Dict[str, int] = {}
        self._item_to_idx: Dict[str, int] = {}
        self._user_rated: Dict[str, Set[str]] = {}
        self.model: Optional[keras.Model] = None

    def _fit_encoders(self, ratings: Sequence[Rating]) -> None:
        """사용자/아이템 ID를 정수 인덱스로 매핑한다."""
        users = sorted({r.user_id for r in ratings})
        items = sorted({r.movie_id for r in ratings})
        self._user_to_idx = {u: i for i, u in enumerate(users)}
        self._item_to_idx = {m: i for i, m in enumerate(items)}

    def _build_model(self) -> None:
        """GMF + MLP 구조의 Keras 모델을 생성한다."""
        n_users = len(self._user_to_idx)
        n_items = len(self._item_to_idx)

        user_input = keras.Input(shape=(1,), name="user")
        item_input = keras.Input(shape=(1,), name="item")

        user_emb = layers.Embedding(n_users, self.n_factors, name="user_emb")(
            user_input
        )
        item_emb = layers.Embedding(n_items, self.n_factors, name="item_emb")(
            item_input
        )

        user_vec = layers.Flatten()(user_emb)
        item_vec = layers.Flatten()(item_emb)

        x = layers.Concatenate()([user_vec, item_vec])
        for units in self.hidden_units:
            x = layers.Dense(units, activation="relu")(x)
        output = layers.Dense(1)(x)

        self.model = keras.Model(inputs=[user_input, item_input], outputs=output)
        self.model.compile(optimizer="adam", loss="mse")

    def fit(self, ratings: Sequence[Rating]) -> "NeuralCollaborativeFiltering":
        """평점 데이터로 모델을 학습한다."""
        self._fit_encoders(ratings)
        self._user_rated = {}
        for r in ratings:
            self._user_rated.setdefault(r.user_id, set()).add(r.movie_id)

        self._build_model()

        user_idx = np.array([self._user_to_idx[r.user_id] for r in ratings])
        item_idx = np.array([self._item_to_idx[r.movie_id] for r in ratings])
        y = np.array([r.rating for r in ratings], dtype=np.float32)

        self.model.fit(
            [user_idx, item_idx],
            y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=0,
        )
        return self

    def predict(self, user_id: str, movie_id: str) -> Optional[float]:
        """사용자-영화 쌍의 평점을 예측한다."""
        if self.model is None:
            return None
        if user_id not in self._user_to_idx or movie_id not in self._item_to_idx:
            return None

        pred = self.model.predict(
            [
                np.array([self._user_to_idx[user_id]]),
                np.array([self._item_to_idx[movie_id]]),
            ],
            verbose=0,
        )
        return float(pred[0][0])

    def recommend(self, user_id: str, top_n: int = 10) -> List[Tuple[str, float]]:
        """사용자가 평가하지 않은 영화 중 예측 평점 상위 ``top_n``개를 추천.

        참고: 후보를 전체 아이템으로 잡는 단순 구현으로, 아이템이 많을 때는
        비효율적이다. 비교 실험용이므로 허용한다.
        """
        if self.model is None or user_id not in self._user_to_idx:
            return []

        rated = self._user_rated.get(user_id, set())
        candidates = [m for m in self._item_to_idx if m not in rated]

        predictions: List[Tuple[str, float]] = []
        for movie_id in candidates:
            pred = self.predict(user_id, movie_id)
            if pred is not None:
                predictions.append((movie_id, pred))

        predictions.sort(key=lambda pair: pair[1], reverse=True)
        return predictions[:top_n]

    def evaluate_rmse(self, ratings: Sequence[Rating]) -> Optional[float]:
        """주어진 평점 셋에 대한 RMSE를 계산한다.

        학습 데이터에 없는 (user, movie) 쌍은 예측이 불가능하므로 건너뛴다.
        """
        if self.model is None or not ratings:
            return None

        squared_errors: List[float] = []
        for r in ratings:
            pred = self.predict(r.user_id, r.movie_id)
            if pred is not None:
                squared_errors.append((pred - r.rating) ** 2)

        if not squared_errors:
            return None
        return float(np.sqrt(np.mean(squared_errors)))
