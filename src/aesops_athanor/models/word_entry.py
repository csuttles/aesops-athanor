from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class ArticulationClass(str, Enum):
    """Articulatory manner categories for vocal texture analysis."""

    PLOSIVE = "plosive"        # P, B, T, D, K, G (percussive, staccato)
    FRICATIVE = "fricative"    # F, V, TH, DH, S, Z, SH, ZH, HH (hiss, air, friction)
    AFFRICATE = "affricate"    # CH, JH (sharp punch)
    NASAL = "nasal"            # M, N, NG (hum, resonance)
    LIQUID = "liquid"          # L, R (smooth, legato)
    GLIDE = "glide"            # W, Y (vowel-like transition)


class MeterFoot(str, Enum):
    """Common metrical foot classifications derived from lexical stress."""

    MONOSYLLABLE_STRESSED = "stressed_mono"
    MONOSYLLABLE_UNSTRESSED = "unstressed_mono"
    TROCHEE = "trochee"          # 10 (CAN-dle)
    IAMB = "iamb"                # 01 (oc-CULT)
    SPONDEE = "spondee"          # 11 / 12 (DEAD-LOCK)
    DACTYL = "dactyl"            # 100 (EL-e-phant)
    ANAPEST = "anapest"          # 001 (in-ter-VENE)
    AMPHIBRACH = "amphibrach"    # 010 (a-SY-lum)
    AMPHIMACER = "amphimacer"    # 101 / 102 (CAN-dle-stick)
    POLYSYLLABIC = "polysyllabic"


class TextureProfile(BaseModel):
    """Consonant articulation breakdown and normalized delivery texture scores."""

    plosives: list[str] = Field(default_factory=list)
    fricatives: list[str] = Field(default_factory=list)
    affricates: list[str] = Field(default_factory=list)
    nasals: list[str] = Field(default_factory=list)
    liquids: list[str] = Field(default_factory=list)
    glides: list[str] = Field(default_factory=list)
    percussive_score: float = Field(default=0.0, ge=0.0, le=1.0)
    sibilance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    flow_score: float = Field(default=0.0, ge=0.0, le=1.0)
    dominant_texture: ArticulationClass | None = None


class PhoneticProfile(BaseModel):
    """ARPAbet phoneme breakdown, vowel skeleton, and lexical stress grid."""

    phonemes: list[str]
    syllable_count: int = Field(ge=1)
    stress_pattern: str
    meter_foot: MeterFoot
    vowel_skeleton: list[str]
    rhyme_tail: str


class SemanticCloud(BaseModel):
    """Direct definitions, synonyms, and weighted lateral/symbolic associations."""

    definitions: list[str] = Field(default_factory=list)
    direct_links: list[str] = Field(default_factory=list)
    lateral_links: list[str] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=dict)

    def all_tags(self) -> set[str]:
        """Return a unified lowercase set of all direct and lateral association tags."""
        return {tag.lower() for tag in (*self.direct_links, *self.lateral_links, *self.weights.keys())}


class WordEntry(BaseModel):
    """Aggregate root document representing a fully enriched lexical item."""

    id: str = Field(alias="_id")
    word: str
    phonetics: PhoneticProfile
    texture: TextureProfile
    associations: SemanticCloud = Field(default_factory=SemanticCloud)
    sources: list[str] = Field(default_factory=list)

    model_config = {"populate_by_name": True}

