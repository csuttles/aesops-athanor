from __future__ import annotations

from collections import defaultdict

from pydantic import BaseModel

from aesops_athanor.models.query_spec import GroupByMode, SearchCriteria, WebQueryParser
from aesops_athanor.models.word_entry import WordEntry
from aesops_athanor.repositories.base import WordRepository


class GroupedSearchResponse(BaseModel):
    """API response container supporting flat or phonetically/texturally grouped results."""

    total: int
    group_by: GroupByMode
    groups: dict[str, list[WordEntry]]


class AssociationRequest(BaseModel):
    """Payload for attaching a custom lateral association tag to a word."""

    tag: str
    weight: float = 0.85


class LexemeController:
    """MVC Controller orchestrating query parsing, repository lookup, and result clustering."""

    def __init__(self, repository: WordRepository) -> None:
        self._repo = repository

    def inspect_word(self, word: str) -> WordEntry | None:
        return self._repo.get_by_word(word)

    def query_lexemes(self, raw_q: str | None, criteria: SearchCriteria) -> GroupedSearchResponse:
        resolved = WebQueryParser.parse(raw_q or "", base=criteria)
        entries = self._repo.search(resolved)
        grouped = self._cluster_entries(entries, resolved.group_by)
        return GroupedSearchResponse(total=len(entries), group_by=resolved.group_by, groups=grouped)

    def link_association(self, word: str, payload: AssociationRequest) -> WordEntry | None:
        return self._repo.add_association(word=word, tag=payload.tag, weight=payload.weight)

    @staticmethod
    def _cluster_entries(entries: list[WordEntry], mode: GroupByMode) -> dict[str, list[WordEntry]]:
        if mode == GroupByMode.NONE:
            return {"all": entries}

        buckets: dict[str, list[WordEntry]] = defaultdict(list)
        for entry in entries:
            if mode == GroupByMode.VOWEL_SKELETON:
                key = "-".join(entry.phonetics.vowel_skeleton)
            elif mode == GroupByMode.RHYME_TAIL:
                key = entry.phonetics.rhyme_tail
            elif mode == GroupByMode.DOMINANT_TEXTURE:
                key = entry.texture.dominant_texture.value if entry.texture.dominant_texture else "neutral"
            elif mode == GroupByMode.METER_FOOT:
                key = f"{entry.phonetics.meter_foot.value} ({entry.phonetics.stress_pattern})"
            else:
                key = "all"
            buckets[key].append(entry)

        return dict(buckets)


