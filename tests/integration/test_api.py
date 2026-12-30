import mongomock
import pytest
from fastapi.testclient import TestClient

from aesops_athanor.etl.extractors import RawLexemeData
from aesops_athanor.etl.loaders import MongoBulkLoader
from aesops_athanor.etl.transformers import LexemeTransformer
from aesops_athanor.main import create_app
from aesops_athanor.models.phonetic_engine import PhoneticEngine


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    mock_client = mongomock.MongoClient()
    monkeypatch.setattr("aesops_athanor.main.MongoClient", lambda *_args, **_kwargs: mock_client)

    engine = PhoneticEngine(use_g2p_fallback=False)
    transformer = LexemeTransformer(phonetic_engine=engine)
    seed_words = [
        RawLexemeData(word="candle", direct_links={"wax", "flame"}, weighted_edges={"occult": 0.8, "light": 0.9}),
        RawLexemeData(word="handle", direct_links={"grip"}, weighted_edges={"metal": 0.7}),
        RawLexemeData(word="occult", direct_links={"ritual", "mystic"}, weighted_edges={"candle": 0.85}),
        RawLexemeData(word="chalice", direct_links={"goblet"}, weighted_edges={"occult": 0.9, "ritual": 0.8}),
    ]
    entries = [transformer.transform(raw) for raw in seed_words]
    MongoBulkLoader(mock_client["aesops_athanor"]["lexemes"]).load(entries)

    app = create_app(mongo_uri="mongodb://mocked:27017")
    return TestClient(app)


def test_get_lexeme_endpoint(client: TestClient) -> None:
    resp = client.get("/api/v1/lexemes/candle")
    assert resp.status_code == 200
    data = resp.json()
    assert data["word"] == "candle"
    assert data["phonetics"]["meter_foot"] == "trochee"


def test_search_compound_operators_and_grouping(client: TestClient) -> None:
    resp = client.get("/api/v1/search", params={"q": "#occult 10", "group_by": "vowel_skeleton"})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["total"] == 2
    assert [item["word"] for item in payload["groups"]["AE-AH"]] == ["candle"]
    assert [item["word"] for item in payload["groups"]["AE-IH"]] == ["chalice"]


def test_rhyme_filter_and_custom_association(client: TestClient) -> None:
    post_resp = client.post("/api/v1/lexemes/handle/associations", json={"tag": "tallow", "weight": 0.9})
    assert post_resp.status_code == 200
    assert "tallow" in post_resp.json()["associations"]["lateral_links"]

    search_resp = client.get("/api/v1/search", params={"q": "~candle #tallow"})
    assert search_resp.status_code == 200
    results = search_resp.json()["groups"]["all"]
    assert len(results) == 1
    assert results[0]["word"] == "handle"

