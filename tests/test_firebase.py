"""Firebase 연동 모듈 단위 테스트 (외부 SDK는 모킹).

테스트 케이스:
1. Firebase 연결(싱글턴) 테스트
2. 토큰 검증 테스트
3. 데이터 조회 테스트
4. 데이터 저장 테스트
"""
from __future__ import annotations

from typing import Any, Dict, List

import pytest

from src import firebase_client


class _FakeDoc:
    """Firestore 문서 스트림 항목을 흉내내는 객체."""

    def __init__(self, data: Dict[str, Any], doc_id: str = "") -> None:
        self._data = data
        self.id = doc_id
        self.exists = True

    def to_dict(self) -> Dict[str, Any]:
        return dict(self._data)


class _MissingDoc:
    """존재하지 않는 문서를 흉내내는 객체."""

    exists = False

    def to_dict(self) -> Dict[str, Any]:
        return {}


class _FakeDocRef:
    """단일 문서 참조를 흉내내는 객체."""

    def __init__(self, docs: List[Dict[str, Any]], doc_id: str) -> None:
        self._docs = docs
        self.id = doc_id

    def get(self) -> Any:
        for i, d in enumerate(self._docs):
            if str(i) == self.id or d.get("id") == self.id:
                return _FakeDoc(d, self.id)
        return _MissingDoc()


class _FakeCollection:
    """Firestore 컬렉션을 흉내내는 객체."""

    def __init__(self, docs: List[Dict[str, Any]]) -> None:
        self._docs = list(docs)
        self.added: List[Dict[str, Any]] = []

    def stream(self) -> List[_FakeDoc]:
        return [_FakeDoc(d, str(i)) for i, d in enumerate(self._docs)]

    def where(self, *args: Any, **kwargs: Any) -> "_FakeCollection":
        # 단순 테스트를 위해 필터링은 무시하고 그대로 반환
        return self

    def document(self, doc_id: str) -> _FakeDocRef:
        return _FakeDocRef(self._docs, doc_id)

    def add(self, data: Dict[str, Any]) -> None:
        self.added.append(dict(data))


class _FakeDb:
    """Firestore 클라이언트를 흉내내는 객체 (컬렉션 상태 유지)."""

    def __init__(self, collections: Dict[str, List[Dict[str, Any]]]) -> None:
        self._collections = {
            name: _FakeCollection(docs) for name, docs in collections.items()
        }

    def collection(self, name: str) -> _FakeCollection:
        if name not in self._collections:
            self._collections[name] = _FakeCollection([])
        return self._collections[name]

    def get_all(self, refs: List[_FakeDocRef]) -> List[Any]:
        return [ref.get() for ref in refs]


# --------------------------------------------------------------------------- #
# 1. Firebase 연결(싱글턴) 테스트
# --------------------------------------------------------------------------- #
def test_init_firebase_singleton(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: List[Any] = []
    monkeypatch.setattr(firebase_client, "_build_credentials", lambda: object())
    monkeypatch.setattr(
        firebase_client.firebase_admin,
        "initialize_app",
        lambda cred: calls.append(cred),
    )
    monkeypatch.setattr(firebase_client.firestore, "client", lambda: "fake_db")
    monkeypatch.setattr(firebase_client, "_app_initialized", False)
    monkeypatch.setattr(firebase_client, "_db", None)

    firebase_client.init_firebase()
    firebase_client.init_firebase()
    firebase_client.init_firebase()

    # 여러 번 호출해도 초기화는 정확히 한 번만 수행되어야 함
    assert len(calls) == 1
    assert firebase_client._db == "fake_db"


def test_build_credentials_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(firebase_client.config, "firebase_credentials_json", None)
    monkeypatch.setattr(firebase_client.config, "firebase_service_account_key", None)

    with pytest.raises(firebase_client.FirebaseError):
        firebase_client._build_credentials()


# --------------------------------------------------------------------------- #
# 2. 토큰 검증 테스트
# --------------------------------------------------------------------------- #
def test_verify_id_token_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        firebase_client.auth, "verify_id_token", lambda token: {"uid": "A"}
    )
    claims = firebase_client.verify_id_token("dummy")
    assert claims == {"uid": "A"}


def test_verify_id_token_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(token: str) -> None:
        raise firebase_client.auth.InvalidIdTokenError("invalid")

    monkeypatch.setattr(firebase_client.auth, "verify_id_token", _raise)
    with pytest.raises(firebase_client.FirebaseError):
        firebase_client.verify_id_token("bad")


def test_verify_id_token_unexpected_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _raise(token: str) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(firebase_client.auth, "verify_id_token", _raise)
    with pytest.raises(firebase_client.FirebaseError):
        firebase_client.verify_id_token("bad")


# --------------------------------------------------------------------------- #
# 3. 데이터 조회 테스트
# --------------------------------------------------------------------------- #
def test_get_all_ratings(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_db = _FakeDb(
        {"ratings": [{"user_id": "A", "movie_id": "m1", "rating": 5.0}]}
    )
    monkeypatch.setattr(firebase_client, "get_db", lambda: fake_db)
    monkeypatch.setattr(firebase_client.config, "ratings_collection", "ratings")

    result = firebase_client.get_all_ratings()
    assert result == [{"user_id": "A", "movie_id": "m1", "rating": 5.0}]


def test_get_user_ratings(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_db = _FakeDb(
        {"ratings": [{"user_id": "A", "movie_id": "m1", "rating": 5.0}]}
    )
    monkeypatch.setattr(firebase_client, "get_db", lambda: fake_db)
    monkeypatch.setattr(firebase_client.config, "ratings_collection", "ratings")

    result = firebase_client.get_user_ratings("A")
    assert result[0]["user_id"] == "A"


def test_get_all_users(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_db = _FakeDb({"users": [{"mbti": "INTJ"}]})
    monkeypatch.setattr(firebase_client, "get_db", lambda: fake_db)
    monkeypatch.setattr(firebase_client.config, "users_collection", "users")

    result = firebase_client.get_all_users()
    assert result[0]["mbti"] == "INTJ"
    assert "id" in result[0]  # 문서 ID가 함께 포함되어야 함


def test_get_users_by_ids_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    docs = [{"mbti": "INTJ"}, {"mbti": "ENFP"}, {"mbti": "ISTP"}]
    fake_db = _FakeDb({"users": docs})
    monkeypatch.setattr(firebase_client, "get_db", lambda: fake_db)
    monkeypatch.setattr(firebase_client.config, "users_collection", "users")

    result = firebase_client.get_users_by_ids(["0", "1", "2"])
    assert len(result) == 3
    assert result[0]["mbti"] == "INTJ"


# --------------------------------------------------------------------------- #
# 4. 데이터 저장 테스트
# --------------------------------------------------------------------------- #
def test_add_rating(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_db = _FakeDb({"ratings": []})
    monkeypatch.setattr(firebase_client, "get_db", lambda: fake_db)
    monkeypatch.setattr(firebase_client.config, "ratings_collection", "ratings")

    firebase_client.add_rating("A", "m1", 4.5)

    coll = fake_db.collection("ratings")
    assert len(coll.added) == 1
    assert coll.added[0]["user_id"] == "A"
    assert coll.added[0]["movie_id"] == "m1"
    assert coll.added[0]["rating"] == 4.5
    assert "created_at" in coll.added[0]
