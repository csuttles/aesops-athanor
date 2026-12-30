from __future__ import annotations

import fnmatch
import re
from enum import Enum

from pydantic import BaseModel, Field

from aesops_athanor.models.word_entry import ArticulationClass, MeterFoot


class GroupByMode(str, Enum):
    """Grouping dimensions for Aesop-style phonetic & texture clustering."""

    NONE = "none"
    VOWEL_SKELETON = "vowel_skeleton"
    RHYME_TAIL = "rhyme_tail"
    DOMINANT_TEXTURE = "dominant_texture"
    METER_FOOT = "meter_foot"


class SearchCriteria(BaseModel):
    """Structured query model translated from raw search bars or API parameters."""

    text_pattern: str | None = None
    exclude_terms: list[str] = Field(default_factory=list)
    rhyme_with: str | None = None
    assonance_with: str | None = None
    stress_mask: str | None = None
    meter_foot: MeterFoot | None = None
    dominant_texture: ArticulationClass | None = None
    min_percussive: float | None = Field(default=None, ge=0.0, le=1.0)
    min_sibilance: float | None = Field(default=None, ge=0.0, le=1.0)
    min_flow: float | None = Field(default=None, ge=0.0, le=1.0)
    associations: list[str] = Field(default_factory=list)
    syllable_count: int | None = Field(default=None, ge=1)
    group_by: GroupByMode = GroupByMode.NONE
    limit: int = Field(default=60, ge=1, le=250)


class WebQueryParser:
    """Parses web-search style queries (e.g. '#occult @plosive 10 can* -candor') into SearchCriteria."""

    _TOKEN_RE = re.compile(r'"([^"]+)"|(\S+)')

    @classmethod
    def parse(cls, raw_query: str, base: SearchCriteria | None = None) -> SearchCriteria:
        criteria = base.model_copy(deep=True) if base else SearchCriteria()
        if not raw_query or not raw_query.strip():
            return criteria

        text_parts: list[str] = []
        for quoted, token in cls._TOKEN_RE.findall(raw_query.strip()):
            item = quoted or token
            if item.startswith("-") and len(item) > 1:
                criteria.exclude_terms.append(item[1:].lower())
            elif item.startswith("#") and len(item) > 1:
                criteria.associations.append(item[1:].lower())
            elif item.startswith("@") and len(item) > 1:
                cls._apply_texture_shorthand(item[1:].lower(), criteria)
            elif item.startswith("~") and len(item) > 1:
                criteria.rhyme_with = item[1:].lower()
            elif re.fullmatch(r"[\^]?[012*?]+[\$]?", item):
                criteria.stress_mask = item
            else:
                text_parts.append(item.lower())

        if text_parts and not criteria.text_pattern:
            criteria.text_pattern = " ".join(text_parts)

        return criteria

    @staticmethod
    def _apply_texture_shorthand(tag: str, criteria: SearchCriteria) -> None:
        aliases: dict[str, ArticulationClass] = {
            "plosive": ArticulationClass.PLOSIVE,
            "percussive": ArticulationClass.PLOSIVE,
            "fricative": ArticulationClass.FRICATIVE,
            "sibilant": ArticulationClass.FRICATIVE,
            "affricate": ArticulationClass.AFFRICATE,
            "nasal": ArticulationClass.NASAL,
            "liquid": ArticulationClass.LIQUID,
            "flow": ArticulationClass.LIQUID,
            "glide": ArticulationClass.GLIDE,
        }
        if tag in aliases:
            criteria.dominant_texture = aliases[tag]

    @staticmethod
    def wildcard_to_regex(pattern: str) -> str:
        """Convert shell-style wildcards (*, ?) into a case-insensitive regex string."""
        translated = fnmatch.translate(pattern.lower())
        return translated.replace(r"\Z", "$")

    @staticmethod
    def stress_mask_to_regex(mask: str) -> str:
        """Convert stress mask ('10', '*10*', '1?0') into a regex over stress_pattern."""
        cleaned = mask.strip()
        prefix = "^" if not cleaned.startswith("*") else ""
        suffix = "$" if not cleaned.endswith("*") else ""
        core = cleaned.strip("*")
        core = re.escape(core).replace(r"\*", ".*").replace(r"\?", ".")
        return f"{prefix}{core}{suffix}"


