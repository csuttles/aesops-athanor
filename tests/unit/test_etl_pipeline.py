from pathlib import Path

import mongomock
import pytest

from aesops_athanor.etl.extractors import ConceptNetExtractor, RawLexemeData
from aesops_athanor.etl.loaders import MongoBulkLoader, NdjsonCheckpointWriter
from aesops_athanor.etl.transformers import AssociativeGraphExpander, LexemeTransformer
from aesops_athanor.models.phonetic_engine import PhoneticEngine


@pytest.fixture
def sample_conceptnet_csv(tmp_path: Path) -> Path:
    csv_file = tmp_path / "conceptnet_sample.csv"
    rows = [
        '/a/1\t/r/RelatedTo\t/c/en/candle\t/c/en/wax\t{"weight": 2.5}',
        '/a/2\t/r/SymbolOf\t/c/en/candle\t/c/en/vigil\t{"weight": 2.0}',
        '/a/3\t/r/RelatedTo\t/c/en/vigil\t/c/en/occult\t{"weight": 1.8}',
        '/a/4\t/r/UsedFor\t/c/en/candle\t/c/en/flame\t{"weight": 3.0}',
    ]
    csv_file.write_text("\n".join(rows), encoding="utf-8")
    return csv_file


def test_conceptnet_2hop_lateral_expansion(sample_conceptnet_csv: Path) -> None:
    adjacency = ConceptNetExtractor(sample_conceptnet_csv).build_edge_index()
    expander = AssociativeGraphExpander(adjacency=adjacency, decay_factor=0.5)
    transformer = LexemeTransformer(
        phonetic_engine=PhoneticEngine(use_g2p_fallback=False),
        graph_expander=expander,
    )

    raw = RawLexemeData(
        word="candle",
        phonemes=["K", "AE1", "N", "D", "AH0", "L"],
        phonetic_source="cmudict",
        direct_links={"tallow"},
        sources={"cmudict"},
    )
    entry = transformer.transform(raw)

    assert entry.id == "candle"
    assert "occult" in entry.associations.lateral_links
    assert "vigil" in entry.associations.weights
    assert "occult" in entry.associations.all_tags()
    assert "conceptnet" in entry.sources


def test_mongo_bulk_loader_and_checkpoint(tmp_path: Path, sample_conceptnet_csv: Path) -> None:
    adjacency = ConceptNetExtractor(sample_conceptnet_csv).build_edge_index()
    transformer = LexemeTransformer(
        phonetic_engine=PhoneticEngine(use_g2p_fallback=False),
        graph_expander=AssociativeGraphExpander(adjacency=adjacency),
    )
    entry = transformer.transform(RawLexemeData(word="candle"))

    checkpoint_file = tmp_path / "seed.ndjson.gz"
    written = NdjsonCheckpointWriter(checkpoint_file).write([entry])
    assert written == 1
    assert checkpoint_file.exists()

    mock_collection = mongomock.MongoClient()["aesops_athanor"]["lexemes"]
    loader = MongoBulkLoader(collection=mock_collection, batch_size=10)
    upserted = loader.load([entry])
    loader.ensure_indexes()

    assert upserted == 1
    stored = mock_collection.find_one({"_id": "candle"})
    assert stored is not None
    assert stored["phonetics"]["meter_foot"] == "trochee"

