from __future__ import annotations

from aesops_athanor.etl.extractors import RawLexemeData
from aesops_athanor.models.phonetic_engine import PhoneticEngine
from aesops_athanor.models.word_entry import SemanticCloud, WordEntry


class AssociativeGraphExpander:
    """Expands 1-hop direct associations into 2-hop lateral correspondences with decay weighting."""

    def __init__(
        self,
        adjacency: dict[str, dict[str, float]],
        decay_factor: float = 0.5,
        max_lateral_links: int = 25,
    ) -> None:
        self._adjacency = adjacency
        self._decay = decay_factor
        self._max_lateral = max_lateral_links

    def expand(self, word: str, base_weights: dict[str, float]) -> tuple[list[str], dict[str, float]]:
        """Return (sorted lateral_links, merged normalized weights dict)."""
        merged: dict[str, float] = dict(base_weights)
        hop1_neighbors = self._adjacency.get(word, {})

        for neighbor, weight in hop1_neighbors.items():
            if neighbor != word:
                merged[neighbor] = max(merged.get(neighbor, 0.0), weight)

        lateral_candidates: dict[str, float] = {}
        for hop1_word, hop1_weight in hop1_neighbors.items():
            for hop2_word, hop2_weight in self._adjacency.get(hop1_word, {}).items():
                if hop2_word == word or hop2_word in merged:
                    continue
                decayed = round(min(hop1_weight, hop2_weight) * self._decay, 3)
                if decayed >= 0.4:
                    lateral_candidates[hop2_word] = max(lateral_candidates.get(hop2_word, 0.0), decayed)

        ranked_lateral = sorted(lateral_candidates.items(), key=lambda item: item[1], reverse=True)
        top_lateral = ranked_lateral[: self._max_lateral]

        for term, score in top_lateral:
            merged[term] = score

        max_score = max(merged.values(), default=1.0) or 1.0
        normalized_weights = {term: round(min(score / max_score, 1.0), 3) for term, score in merged.items()}

        return [term for term, _ in top_lateral], normalized_weights


class LexemeTransformer:
    """Transforms RawLexemeData into a validated WordEntry aggregate root."""

    def __init__(
        self,
        phonetic_engine: PhoneticEngine,
        graph_expander: AssociativeGraphExpander | None = None,
    ) -> None:
        self._phonetics = phonetic_engine
        self._expander = graph_expander

    def transform(self, raw: RawLexemeData) -> WordEntry:
        phonemes = raw.phonemes
        source_tag = raw.phonetic_source

        if not phonemes:
            phonemes, source_tag = self._phonetics.resolve_phonemes(raw.word)
            raw.sources.add(source_tag)

        phonetic_profile = self._phonetics.analyze_phonetics(phonemes)
        texture_profile = self._phonetics.analyze_texture(phonemes)

        lateral_links: list[str] = []
        weights = dict(raw.weighted_edges)

        if self._expander is not None:
            lateral_links, weights = self._expander.expand(raw.word, weights)
            if lateral_links:
                raw.sources.add("conceptnet")

        cloud = SemanticCloud(
            definitions=raw.definitions,
            direct_links=sorted(raw.direct_links),
            lateral_links=lateral_links,
            weights=weights,
        )

        return WordEntry(
            _id=raw.word,
            word=raw.word,
            phonetics=phonetic_profile,
            texture=texture_profile,
            associations=cloud,
            sources=sorted(raw.sources),
        )

