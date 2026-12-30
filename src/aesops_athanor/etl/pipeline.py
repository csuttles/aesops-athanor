import argparse
import gzip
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
    """Coordinates Extraction, Transformation, Checkpointing, and MongoDB Loading."""

    def __init__(
        self,
        extractor: CmuDictExtractor,
        wordnet: WordNetEnricher,
        transformer: LexemeTransformer,
        loader: MongoBulkLoader,
        checkpoint_writer: NdjsonCheckpointWriter | None = None,
    ) -> None:
        self._extractor = extractor
        self._wordnet = wordnet
        self._transformer = transformer
        self._loader = loader
        self._checkpoint = checkpoint_writer

    def stream_transformed(self) -> Iterator[WordEntry]:
        for raw in self._extractor.extract():
            enriched = self._wordnet.enrich(raw)
            try:
                yield self._transformer.transform(enriched)
            except (ValueError, LookupError):
                continue

    def run(self) -> int:
        entries = list(track(self.stream_transformed(), description="Distilling lexemes..."))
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
    )
    pipeline.run()


def run_enrich_words(args: argparse.Namespace) -> None:
    words = [line.strip().lower() for line in args.words_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    engine = PhoneticEngine(use_g2p_fallback=True)
    wordnet = WordNetEnricher(auto_download=True)
    transformer = LexemeTransformer(phonetic_engine=engine)

    entries: list[WordEntry] = []
    for word in words:
        raw = wordnet.enrich(RawLexemeData(word=word))
        entries.append(transformer.transform(raw))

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

    # seed subcommand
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

    # enrich-words subcommand
    enrich_parser = subparsers.add_parser("enrich-words", help="Ingest custom vocabulary list")
    enrich_parser.add_argument("words_file", type=Path, help="Newline-delimited list of custom words")
    enrich_parser.add_argument("--mongo-uri", default="mongodb://localhost:27017")
    enrich_parser.add_argument("--db-name", default="aesops_athanor")
    enrich_parser.set_defaults(func=run_enrich_words)

    # restore-checkpoint subcommand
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

