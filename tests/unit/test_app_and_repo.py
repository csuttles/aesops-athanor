import mongomock
import pytest
from fastapi.testclient import TestClient

from aesops_athanor.controllers.lexeme_controller import LexemeController
from aesops_athanor.etl.loaders import MongoBulkLoader
from aesops_athanor.etl.transformers import LexemeTransformer, RawLexemeData
from aesops_athanor.main import create_app
from aesops_athanor.models.phonetic_engine import PhoneticEngine
from aesops_athanor.models.query_spec import GroupByMode, SearchCriteria
from aesops_athanor.models.word_entry import ArticulationClass, MeterFoot
from aesops_athanor.repositories.mongo_repo import MongoWordRepository


@pytest.fixture
def seeded_controller() -> LexemeController:
    mock_client = mongomock.MongoClient()
    collection = mock_client["aesops_athanor"]["lexemes"]
    engine = PhoneticEngine(use_g2p_fallback=False)
    transformer = LexemeTransformer(phonetic_engine=engine)
    entries = [
        transformer.transform(
            RawLexemeData(
                word="candle",
                direct_links={"wax", "flame"},
                weighted_edges={"occult": 0.8, "light": 0.9},
            )
        ),
        transformer.transform(
            RawLexemeData(
                word="handle",
                direct_links={"grip"},
                weighted_edges={"metal": 0.7},
            )
        ),
        transformer.transform(
            RawLexemeData(
                word="serpent",
                direct_links={"snake", "venom"},
                weighted_edges={"occult": 0.75},
            )
        ),
    ]
    MongoBulkLoader(collection).load(entries)
    repo = MongoWordRepository(collection, engine)
    return LexemeController(repository=repo)


def test_create_app_factory_and_404_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_client = mongomock.MongoClient()
    monkeypatch.setattr("aesops_athanor.main.MongoClient", lambda *_args, **_kwargs: mock_client)
    test_app = create_app(mongo_uri="mongodb://mocked:27017")
    client = TestClient(test_app)

    missing_get = client.get("/api/v1/lexemes/nonexistentword")
    assert missing_get.status_code == 404

    missing_post = client.post(
        "/api/v1/lexemes/nonexistentword/associations",
        json={"tag": "shadow", "weight": 0.5},
    )
    assert missing_post.status_code == 404


def test_controller_and_repo_filters_and_grouping(seeded_controller: LexemeController) -> None:
    # Rhyme filter excludes target word ("candle") and matches "handle"
    rhyme_res = seeded_controller.query_lexemes("-serpent", SearchCriteria(rhyme_with="candle"))
    assert [r.word for r in rhyme_res.groups["all"]] == ["handle"]

    # Meter foot + syllable count filter
    trochees = seeded_controller.query_lexemes(
        None,
        SearchCriteria(meter_foot=MeterFoot.TROCHEE, syllable_count=2),
    )
    assert {"candle", "handle", "serpent"}.issubset({r.word for r in trochees.groups["all"]})

    # Texture filter (sibilance score + dominant plosive articulation)
    sibilant = seeded_controller.query_lexemes(
        None,
        SearchCriteria(dominant_texture=ArticulationClass.PLOSIVE, min_sibilance=0.2),
    )
    assert any(r.word == "serpent" for r in sibilant.groups["all"])

    # Grouping by meter_foot and dominant_texture
    by_meter = seeded_controller.query_lexemes(None, SearchCriteria(group_by=GroupByMode.METER_FOOT))
    assert "trochee (10)" in by_meter.groups

    by_texture = seeded_controller.query_lexemes(
        None,
        SearchCriteria(group_by=GroupByMode.DOMINANT_TEXTURE),
    )
    assert len(by_texture.groups) >= 1


