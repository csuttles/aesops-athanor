from __future__ import annotations

import gzip
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from pymongo import ASCENDING, DESCENDING, TEXT, DeleteMany, InsertOne
from pymongo.collection import Collection

from aesops_athanor.models.word_entry import WordEntry


class NdjsonCheckpointWriter:
    """Writes transformed WordEntry documents to compressed NDJSON for portable re-seeding."""

    def __init__(self, output_path: Path) -> None:
        self._path = output_path
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, entries: Iterable[WordEntry]) -> int:
        count = 0
        with gzip.open(self._path, mode="wt", encoding="utf-8") as handle:
            for entry in entries:
                handle.write(entry.model_dump_json(by_alias=True) + "\n")
                count += 1
        return count


class MongoBulkLoader:
    """Performs idempotent bulk upserts into MongoDB and builds post-load search indexes."""

    def __init__(self, collection: Collection, batch_size: int = 2000) -> None:
        self._collection = collection
        self._batch_size = batch_size

    def load(self, entries: Iterable[WordEntry]) -> int:
        batch_docs: list[dict[str, Any]] = []
        total_upserted = 0

        for entry in entries:
            batch_docs.append(entry.model_dump(by_alias=True))

            if len(batch_docs) >= self._batch_size:
                self._flush_batch(batch_docs)
                total_upserted += len(batch_docs)
                batch_docs.clear()

        if batch_docs:
            self._flush_batch(batch_docs)
            total_upserted += len(batch_docs)

        return total_upserted

    def _flush_batch(self, docs: list[dict[str, Any]]) -> None:
        ids = [doc["_id"] for doc in docs]
        operations = [
            DeleteMany({"_id": {"$in": ids}}),
            *(InsertOne(doc) for doc in docs),
        ]
        self._collection.bulk_write(operations, ordered=True)

    def ensure_indexes(self) -> None:
        """Create compound phonetic, metrical, texture, and associative indexes after bulk load."""
        self._collection.create_index([("phonetics.rhyme_tail", ASCENDING)])
        self._collection.create_index([("phonetics.vowel_skeleton", ASCENDING)])
        self._collection.create_index([("phonetics.stress_pattern", ASCENDING)])
        self._collection.create_index([("phonetics.meter_foot", ASCENDING)])
        self._collection.create_index([("texture.dominant_texture", ASCENDING)])
        self._collection.create_index([("texture.percussive_score", DESCENDING)])
        self._collection.create_index([("associations.direct_links", ASCENDING)])
        self._collection.create_index([("associations.lateral_links", ASCENDING)])
        self._collection.create_index([("word", TEXT), ("associations.definitions", TEXT)])

