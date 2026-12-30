import argparse
import gzip
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from pymongo import MongoClient
from rich.console import Console
from rich.progress import track

from aesops_athanor.etl.extractors import (
    CmuDictExtractor,
    ConceptNetExtractor,
    RawLexemeData,
    WordNetEnricher,
)
from aesops_athanor.etl.loaders import MongoBulkLoader, NdjsonCheckpointWriter
from aesops_athanor.etl.transformers import AssociativeGraphExpander, LexemeTransformer
from aesops_athanor.models.phonetic_engine import PhoneticEngine
from aesops_athanor.models.word_entry import WordEntry

console = Console()


class AthanorEtlPipeline:
    """Coordinates Extraction, Graph Expansion, Transformation, Checkpointing, and MongoDB Loading."""

    def __init__(
        self,
        extractor: CmuDictExtractor,
        wordnet: WordNetEnricher,
        transformer: LexemeTransformer,
        loader: MongoBulkLoader,
        checkpoint_writer: NdjsonCheckpointWriter | None = None,
        base_adjacency: dict[str, dict[str, float]] | None = None,
    ) -> None:
        self._extractor = extractor
        self._wordnet = wordnet
        self._transformer = transformer
        self._loader = loader
        self._checkpoint = checkpoint_writer
        self._base_adjacency = base_adjacency or {}

    def _build_combined_adjacency(self, enriched_records: list[RawLexemeData]) -> dict[str, dict[str, float]]:
        merged: dict[str, dict[str, float]] = defaultdict(dict)
        for src, targets in self._base_adjacency.items():
            for dst, weight in targets.items():
                merged[src][dst] = max(merged[src].get(dst, 0.0), weight)

        for record in enriched_records:
            for target, weight in record.weighted_edges.items():
                if weight >= 0.7:
                    merged[record.word][target] = max(merged[record.word].get(target, 0.0), weight)
                    merged[target][record.word] = max(merged[target].get(record.word, 0.0), round(weight * 0.85, 3))

        return dict(merged)

    def stream_transformed(self) -> Iterator[WordEntry]:
        enriched_records = [
            self._wordnet.enrich(raw)
            for raw in track(self._extractor.extract(), description="Extracting & enriching lexemes...")
        ]

        combined_adjacency = self._build_combined_adjacency(enriched_records)
        if combined_adjacency:
            self._transformer._graph_expander = AssociativeGraphExpander(adjacency=combined_adjacency)

        for enriched in track(enriched_records, description="Distilling phonetics & associations..."):
            try:
                yield self._transformer.transform(enriched)
            except (ValueError, LookupError):
                continue

    def run(self) -> int:
        entries = list(self.stream_transformed())
        if self._checkpoint is not None:
            saved = self._checkpoint.write(entries)
            console.print(f"[cyan]Checkpoint saved:[/cyan] {saved} entries written.")

        loaded = self._loader.load(entries)
        self._loader.ensure_indexes()
        console.print(f"[green]Athanor seeded:[/green] {loaded} lexemes indexed in MongoDB.")
        return loaded


def run_seed(args: argparse.Namespace) -> None:
    adjacency: dict[str, dict[str, float]] = {}
    if args.conceptnet_csv is not None:
        console.print(f"[yellow]Indexing ConceptNet edges from {args.conceptnet_csv}...[/yellow]")
        adjacency = ConceptNetExtractor(args.conceptnet_csv).build_edge_index()

    engine = PhoneticEngine(use_g2p_fallback=True)
    expander = AssociativeGraphExpander(adjacency=adjacency)
    transformer = LexemeTransformer(phonetic_engine=engine, graph_expander=expander)

    client: MongoClient = MongoClient(args.mongo_uri)
    collection = client[args.db_name]["lexemes"]

    pipeline = AthanorEtlPipeline(
        extractor=CmuDictExtractor(limit=args.limit),
        wordnet=WordNetEnricher(auto_download=True),
        transformer=transformer,
        loader=MongoBulkLoader(collection=collection),
        checkpoint_writer=NdjsonCheckpointWriter(args.checkpoint_path),
        base_adjacency=adjacency,
    )
    pipeline.run()


def run_enrich_words(args: argparse.Namespace) -> None:
    words = [line.strip().lower() for line in args.words_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    engine = PhoneticEngine(use_g2p_fallback=True)
    wordnet = WordNetEnricher(auto_download=True)

    enriched_records = [wordnet.enrich(RawLexemeData(word=word)) for word in words]
    adjacency: dict[str, dict[str, float]] = defaultdict(dict)
    for rec in enriched_records:
        for dst, weight in rec.weighted_edges.items():
            adjacency[rec.word][dst] = weight

    transformer = LexemeTransformer(
        phonetic_engine=engine,
        graph_expander=AssociativeGraphExpander(adjacency=dict(adjacency)),
    )
    entries = [transformer.transform(rec) for rec in enriched_records]

    client: MongoClient = MongoClient(args.mongo_uri)
    loader = MongoBulkLoader(client[args.db_name]["lexemes"])
    count = loader.load(entries)
    console.print(f"[green]Custom lexicon distilled:[/green] {count} entries upserted.")


def run_restore_checkpoint(args: argparse.Namespace) -> None:
    def _read_entries() -> Iterator[WordEntry]:
        with gzip.open(args.checkpoint_path, mode="rt", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield WordEntry.model_validate_json(line)

    client: MongoClient = MongoClient(args.mongo_uri)
    loader = MongoBulkLoader(client[args.db_name]["lexemes"])
    count = loader.load(_read_entries())
    loader.ensure_indexes()
    console.print(f"[green]Restored from checkpoint:[/green] {count} lexemes loaded.")


def app() -> None:
    parser = argparse.ArgumentParser(
        prog="athanor-etl",
        description="Aesop's Athanor ETL CLI — Distill phonetics, meter, and semantic clouds.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    seed_parser = subparsers.add_parser("seed", help="Run full ETL into MongoDB")
    seed_parser.add_argument("--mongo-uri", default="mongodb://localhost:27017", help="MongoDB connection URI")
    seed_parser.add_argument("--db-name", default="aesops_athanor", help="Target MongoDB database")
    seed_parser.add_argument("--conceptnet-csv", type=Path, default=None, help="ConceptNet 5 assertions CSV(.gz)")
    seed_parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=Path("data/staging/athanor_seed.ndjson.gz"),
        help="Staging NDJSON path",
    )
    seed_parser.add_argument("--limit", type=int, default=None, help="Optional word cap for fast local dev seeding")
    seed_parser.set_defaults(func=run_seed)

    enrich_parser = subparsers.add_parser("enrich-words", help="Ingest custom vocabulary list")
    enrich_parser.add_argument("words_file", type=Path, help="Newline-delimited list of custom words")
    enrich_parser.add_argument("--mongo-uri", default="mongodb://localhost:27017")
    enrich_parser.add_argument("--db-name", default="aesops_athanor")
    enrich_parser.set_defaults(func=run_enrich_words)

    restore_parser = subparsers.add_parser("restore-checkpoint", help="Load pre-distilled NDJSON checkpoint")
    restore_parser.add_argument(
        "checkpoint_path",
        nargs="?",
        type=Path,
        default=Path("data/staging/athanor_seed.ndjson.gz"),
    )
    restore_parser.add_argument("--mongo-uri", default="mongodb://localhost:27017")
    restore_parser.add_argument("--db-name", default="aesops_athanor")
    restore_parser.set_defaults(func=run_restore_checkpoint)

    args = parser.parse_args()
    args.func(args)

