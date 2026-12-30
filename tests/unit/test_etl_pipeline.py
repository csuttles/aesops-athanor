import argparse
import gzip
from pathlib import Path

import mongomock
import pytest

from aesops_athanor.etl.extractors import (
    CmuDictExtractor,
    ConceptNetExtractor,
    RawLexemeData,
    WordNetEnricher,
)
from aesops_athanor.etl.loaders import MongoBulkLoader, NdjsonCheckpointWriter
from aesops_athanor.etl.pipeline import (
    AthanorEtlPipeline,
    run_enrich_words,
    run_restore_checkpoint,
    run_seed,
)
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
        '/a/5\t/r/InvalidRelation\t/c/en/candle\t/c/en/ignored\t{"weight": 5.0}',
        '/a/6\t/r/RelatedTo\t/c/fr/bougie\t/c/en/candle\t{"weight": 2.0}',
        '/a/7\t/r/RelatedTo\t/c/en/candle\t/c/en/low\t{"weight": 0.1}',
    ]
    csv_file.write_text("\n".join(rows), encoding="utf-8")
    return csv_file


def test_conceptnet_2hop_lateral_expansion(sample_conceptnet_csv: Path) -> None:
    adjacency = ConceptNetExtractor(sample_conceptnet_csv, min_weight=0.5).build_edge_index()
    assert "ignored" not in adjacency.get("candle", {})
    assert "low" not in adjacency.get("candle", {})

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


def test_conceptnet_missing_file_and_gzip(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ConceptNetExtractor(tmp_path / "missing.csv").build_edge_index()

    gz_file = tmp_path / "conceptnet.csv.gz"
    with gzip.open(gz_file, mode="wt", encoding="utf-8") as handle:
        handle.write('/a/1\t/r/SymbolOf\t/c/en/raven\t/c/en/omen\t{"weight": 2.4}\n')

    adjacency = ConceptNetExtractor(gz_file).build_edge_index()
    assert adjacency["raven"]["omen"] == 2.4


def test_cmudict_and_wordnet_enricher() -> None:
    records = list(CmuDictExtractor(limit=5).extract())
    assert len(records) == 5
    assert all(r.phonetic_source == "cmudict" and r.phonemes for r in records)

    enricher = WordNetEnricher(auto_download=True)
    enriched = enricher.enrich(RawLexemeData(word="candle"))
    assert "wordnet" in enriched.sources
    assert len(enriched.definitions) >= 1
    assert "taper" in enriched.direct_links or "wax" in enriched.weighted_edges

    unknown = enricher.enrich(RawLexemeData(word="xyzzyqwertynonword"))
    assert "wordnet" not in unknown.sources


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


def test_pipeline_cli_commands(
    tmp_path: Path,
    sample_conceptnet_csv: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_client = mongomock.MongoClient()
    monkeypatch.setattr("aesops_athanor.etl.pipeline.MongoClient", lambda *_a, **_kw: mock_client)

    checkpoint_path = tmp_path / "cli_seed.ndjson.gz"
    run_seed(
        argparse.Namespace(
            mongo_uri="mongodb://mock:27017",
            db_name="aesops_athanor",
            conceptnet_csv=sample_conceptnet_csv,
            checkpoint_path=checkpoint_path,
            limit=10,
        )
    )
    col = mock_client["aesops_athanor"]["lexemes"]
    assert col.count_documents({}) > 0
    assert checkpoint_path.exists()

    words_file = tmp_path / "custom_words.txt"
    words_file.write_text("athanor\nserpent\n", encoding="utf-8")
    run_enrich_words(
        argparse.Namespace(
            words_file=words_file,
            mongo_uri="mongodb://mock:27017",
            db_name="aesops_athanor",
        )
    )
    assert col.find_one({"_id": "athanor"}) is not None

    col.delete_many({})
    assert col.count_documents({}) == 0

    run_restore_checkpoint(
        argparse.Namespace(
            checkpoint_path=checkpoint_path,
            mongo_uri="mongodb://mock:27017",
            db_name="aesops_athanor",
        )
    )
    assert col.count_documents({}) > 0


def test_pipeline_skips_unpronounceable_entries() -> None:
    class _BrokenExtractor(CmuDictExtractor):
        def extract(self):
            yield RawLexemeData(word="12345", phonemes=[])
            yield RawLexemeData(word="candle", phonemes=["K", "AE1", "N", "D", "AH0", "L"])

    mock_collection = mongomock.MongoClient()["aesops_athanor"]["lexemes"]
    pipeline = AthanorEtlPipeline(
        extractor=_BrokenExtractor(),
        wordnet=WordNetEnricher(auto_download=False),
        transformer=LexemeTransformer(phonetic_engine=PhoneticEngine(use_g2p_fallback=False)),
        loader=MongoBulkLoader(collection=mock_collection),
    )
    loaded = pipeline.run()
    assert loaded == 1

