from __future__ import annotations

import csv
import gzip
import re
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cmudict
import nltk
from nltk.corpus import wordnet as wn


@dataclass(slots=True)
class RawLexemeData:
    """Intermediate DTO aggregating raw phonetic and semantic signals for a single word."""

    word: str
    phonemes: list[str] = field(default_factory=list)
    phonetic_source: str = ""
    definitions: list[str] = field(default_factory=list)
    direct_links: set[str] = field(default_factory=set)
    weighted_edges: dict[str, float] = field(default_factory=dict)
    sources: set[str] = field(default_factory=set)


class BaseExtractor(ABC):
    """Abstract interface for streaming raw lexical records."""

    @abstractmethod
    def extract(self) -> Iterator[RawLexemeData]:
        """Yield RawLexemeData items one by one."""


class CmuDictExtractor(BaseExtractor):
    """Streams words and primary ARPAbet pronunciations from cmudict."""

    def __init__(self, limit: int | None = None) -> None:
        self._limit = limit

    def extract(self) -> Iterator[RawLexemeData]:
        seen: set[str] = set()
        count = 0
        for word, phones in cmudict.entries():
            clean = word.lower().strip()
            if clean in seen or not re.match(r"^[a-z][a-z'-]*$", clean):
                continue
            seen.add(clean)
            yield RawLexemeData(
                word=clean,
                phonemes=list(phones),
                phonetic_source="cmudict",
                sources={"cmudict"},
            )
            count += 1
            if self._limit is not None and count >= self._limit:
                break


class WordNetEnricher:
    """Enriches RawLexemeData with WordNet definitions, synonyms, and part-whole meronyms."""

    def __init__(self, auto_download: bool = True) -> None:
        if auto_download:
            self._ensure_wordnet()

    @staticmethod
    def _ensure_wordnet() -> None:
        try:
            wn.synsets("candle")
        except LookupError:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)

    def enrich(self, record: RawLexemeData) -> RawLexemeData:
        synsets = wn.synsets(record.word)
        if not synsets:
            return record

        record.sources.add("wordnet")
        for syn in synsets[:4]:
            definition = syn.definition()
            if definition and definition not in record.definitions:
                record.definitions.append(definition)

            for lemma in syn.lemma_names():
                clean_lemma = lemma.replace("_", " ").lower()
                if clean_lemma != record.word:
                    record.direct_links.add(clean_lemma)
                    record.weighted_edges[clean_lemma] = max(record.weighted_edges.get(clean_lemma, 0.0), 1.0)

            for related_syn in (*syn.part_meronyms(), *syn.substance_meronyms(), *syn.hypernyms()[:2]):
                for lemma in related_syn.lemma_names():
                    clean_lemma = lemma.replace("_", " ").lower()
                    if clean_lemma != record.word:
                        record.weighted_edges[clean_lemma] = max(record.weighted_edges.get(clean_lemma, 0.0), 0.75)

        return record


class ConceptNetExtractor:
    """Streams English semantic edges from a local ConceptNet 5 assertions CSV (.csv or .csv.gz)."""

    ALLOWED_RELATIONS: frozenset[str] = frozenset({
        "/r/RelatedTo",
        "/r/SymbolOf",
        "/r/UsedFor",
        "/r/AtLocation",
        "/r/HasContext",
        "/r/Causes",
        "/r/HasProperty",
        "/r/MadeOf",
        "/r/PartOf",
    })

    def __init__(self, csv_path: Path, min_weight: float = 1.0) -> None:
        self._csv_path = csv_path
        self._min_weight = min_weight

    def build_edge_index(self) -> dict[str, dict[str, float]]:
        """Parse ConceptNet CSV into an adjacency map: {source_word: {target_word: weight}}."""
        if not self._csv_path.exists():
            raise FileNotFoundError(f"ConceptNet dump not found at {self._csv_path}")

        adjacency: dict[str, dict[str, float]] = defaultdict(dict)
        opener = gzip.open if self._csv_path.suffix == ".gz" else open

        with opener(self._csv_path, mode="rt", encoding="utf-8", errors="ignore") as handle:
            reader = csv.reader(handle, delimiter="\t")
            for row in reader:
                if len(row) < 5:
                    continue
                _, relation, start_uri, end_uri, meta_json = row[:5]
                if relation not in self.ALLOWED_RELATIONS:
                    continue
                if not (start_uri.startswith("/c/en/") and end_uri.startswith("/c/en/")):
                    continue

                src = self._parse_concept_uri(start_uri)
                dst = self._parse_concept_uri(end_uri)
                if not src or not dst or src == dst:
                    continue

                weight = self._extract_weight(meta_json)
                if weight < self._min_weight:
                    continue

                adjacency[src][dst] = max(adjacency[src].get(dst, 0.0), weight)
                adjacency[dst][src] = max(adjacency[dst].get(src, 0.0), round(weight * 0.85, 3))

        return dict(adjacency)

    @staticmethod
    def _parse_concept_uri(uri: str) -> str:
        parts = uri.split("/")
        if len(parts) < 4:
            return ""
        term = parts[3].replace("_", " ").lower().strip()
        return term if re.match(r"^[a-z][a-z '-]*$", term) else ""

    @staticmethod
    def _extract_weight(meta_json: str) -> float:
        match = re.search(r'"weight"\s*:\s*([0-9]+(?:\.[0-9]+)?)', meta_json)
        return float(match.group(1)) if match else 1.0

