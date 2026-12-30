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

_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by",
    "as", "is", "are", "was", "were", "be", "been", "being", "or", "and",
    "that", "which", "who", "whom", "whose", "from", "into", "onto", "upon",
    "about", "above", "below", "between", "through", "during", "before",
    "after", "under", "over", "again", "further", "then", "once", "here",
    "there", "when", "where", "why", "how", "all", "any", "both", "each",
    "few", "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "can", "will",
    "just", "should", "now", "used", "especially", "usually", "often",
    "having", "making", "causing", "consisting", "relating", "pertaining",
    "characterized", "something", "someone", "person", "thing", "act", "state",
})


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
    """Enriches RawLexemeData with rich WordNet definitions, synonyms, and semantic neighbors."""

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

    @staticmethod
    def _clean_term(raw: str) -> str:
        return raw.replace("_", " ").lower().strip()

    @classmethod
    def _extract_definition_keywords(cls, definition: str) -> list[str]:
        tokens = re.findall(r"[a-z]{4,}", definition.lower())
        return [tok for tok in tokens if tok not in _STOPWORDS][:6]

    def enrich(self, record: RawLexemeData) -> RawLexemeData:
        synsets = wn.synsets(record.word)
        if not synsets:
            return record

        record.sources.add("wordnet")
        for syn in synsets[:8]:
            definition = syn.definition()
            if definition and definition not in record.definitions:
                record.definitions.append(definition)
                for kw in self._extract_definition_keywords(definition):
                    if kw != record.word:
                        record.weighted_edges[kw] = max(record.weighted_edges.get(kw, 0.0), 0.55)

            for lemma_obj in syn.lemmas():
                clean_lemma = self._clean_term(lemma_obj.name())
                if clean_lemma and clean_lemma != record.word:
                    record.direct_links.add(clean_lemma)
                    record.weighted_edges[clean_lemma] = max(record.weighted_edges.get(clean_lemma, 0.0), 1.0)

                for antonym in lemma_obj.antonyms():
                    clean_ant = self._clean_term(antonym.name())
                    if clean_ant and clean_ant != record.word:
                        record.direct_links.add(clean_ant)
                        record.weighted_edges[clean_ant] = max(record.weighted_edges.get(clean_ant, 0.0), 0.85)

                for deriv in lemma_obj.derivationally_related_forms():
                    clean_deriv = self._clean_term(deriv.name())
                    if clean_deriv and clean_deriv != record.word:
                        record.weighted_edges[clean_deriv] = max(record.weighted_edges.get(clean_deriv, 0.0), 0.8)

            neighbor_synsets = (
                *syn.hypernyms()[:3],
                *syn.hyponyms()[:4],
                *syn.part_meronyms()[:3],
                *syn.substance_meronyms()[:3],
                *syn.member_holonyms()[:2],
                *syn.part_holonyms()[:2],
                *syn.topic_domains()[:3],
                *syn.similar_tos()[:3],
                *syn.also_sees()[:3],
            )
            for related_syn in neighbor_synsets:
                for lemma in related_syn.lemma_names():
                    clean_rel = self._clean_term(lemma)
                    if clean_rel and clean_rel != record.word:
                        record.direct_links.add(clean_rel)
                        record.weighted_edges[clean_rel] = max(record.weighted_edges.get(clean_rel, 0.0), 0.75)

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

