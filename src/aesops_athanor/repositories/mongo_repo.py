from __future__ import annotations

import re
from typing import Any

from pymongo import DESCENDING
from pymongo.collection import Collection

from aesops_athanor.models.phonetic_engine import PhoneticEngine
from aesops_athanor.models.query_spec import SearchCriteria, WebQueryParser
from aesops_athanor.models.word_entry import WordEntry
from aesops_athanor.repositories.base import WordRepository


class MongoWordRepository(WordRepository):
    """MongoDB implementation of WordRepository supporting compound phonetic/semantic queries."""

    def __init__(self, collection: Collection, phonetic_engine: PhoneticEngine) -> None:
        self._col = collection
        self._phonetics = phonetic_engine

    def get_by_word(self, word: str) -> WordEntry | None:
        doc = self._col.find_one({"_id": word.strip().lower()})
        return WordEntry.model_validate(doc) if doc else None

    def search(self, criteria: SearchCriteria) -> list[WordEntry]:
        query = self._build_mongo_filter(criteria)
        cursor = self._col.find(query).sort([("texture.percussive_score", DESCENDING)]).limit(criteria.limit)
        return [WordEntry.model_validate(doc) for doc in cursor]

    def add_association(self, word: str, tag: str, weight: float = 0.85) -> WordEntry | None:
        clean_word = word.strip().lower()
        clean_tag = tag.strip().lower()
        doc = self._col.find_one_and_update(
            {"_id": clean_word},
            {
                "$addToSet": {"associations.lateral_links": clean_tag},
                "$set": {f"associations.weights.{clean_tag}": weight},
            },
            return_document=True,
        )
        return WordEntry.model_validate(doc) if doc else None

    def _build_mongo_filter(self, criteria: SearchCriteria) -> dict[str, Any]:
        clauses: list[dict[str, Any]] = []

        if criteria.text_pattern:
            if "*" in criteria.text_pattern or "?" in criteria.text_pattern:
                regex = WebQueryParser.wildcard_to_regex(criteria.text_pattern)
                clauses.append({"word": {"$regex": regex, "$options": "i"}})
            else:
                escaped = re.escape(criteria.text_pattern.lower())
                clauses.append({
                    "$or": [
                        {"word": {"$regex": f"^{escaped}"}},
                        {"associations.definitions": {"$regex": escaped, "$options": "i"}},
                    ]
                })

        if criteria.exclude_terms:
            clauses.append({"word": {"$nin": criteria.exclude_terms}})

        if criteria.rhyme_with:
            target = self._resolve_phonetic_target(criteria.rhyme_with)
            if target:
                clauses.append({"phonetics.rhyme_tail": target.phonetics.rhyme_tail})
                clauses.append({"word": {"$ne": target.word}})

        if criteria.assonance_with:
            target = self._resolve_phonetic_target(criteria.assonance_with)
            if target:
                clauses.append({"phonetics.vowel_skeleton": target.phonetics.vowel_skeleton})
                clauses.append({"word": {"$ne": target.word}})

        if criteria.stress_mask:
            mask_regex = WebQueryParser.stress_mask_to_regex(criteria.stress_mask)
            clauses.append({"phonetics.stress_pattern": {"$regex": mask_regex}})

        if criteria.meter_foot:
            clauses.append({"phonetics.meter_foot": criteria.meter_foot.value})

        if criteria.syllable_count:
            clauses.append({"phonetics.syllable_count": criteria.syllable_count})

        if criteria.dominant_texture:
            clauses.append({"texture.dominant_texture": criteria.dominant_texture.value})

        if criteria.min_percussive is not None:
            clauses.append({"texture.percussive_score": {"$gte": criteria.min_percussive}})

        if criteria.min_sibilance is not None:
            clauses.append({"texture.sibilance_score": {"$gte": criteria.min_sibilance}})

        if criteria.min_flow is not None:
            clauses.append({"texture.flow_score": {"$gte": criteria.min_flow}})

        for tag in criteria.associations:
            clauses.append({
                "$or": [
                    {"associations.direct_links": tag},
                    {"associations.lateral_links": tag},
                    {f"associations.weights.{tag}": {"$exists": True}},
                ]
            })

        return {"$and": clauses} if clauses else {}

    def _resolve_phonetic_target(self, word: str) -> WordEntry | None:
        existing = self.get_by_word(word)
        if existing:
            return existing
        try:
            phonemes, _ = self._phonetics.resolve_phonemes(word)
            return WordEntry(
                _id=word.lower(),
                word=word.lower(),
                phonetics=self._phonetics.analyze_phonetics(phonemes),
                texture=self._phonetics.analyze_texture(phonemes),
            )
        except (ValueError, LookupError):
            return None


