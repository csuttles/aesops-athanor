from __future__ import annotations

import re
from collections import Counter

import cmudict
from g2p_en import G2p

from aesops_athanor.models.word_entry import (
    ArticulationClass,
    MeterFoot,
    PhoneticProfile,
    TextureProfile,
)

VOWEL_PHONEMES: frozenset[str] = frozenset({
    "AA", "AE", "AH", "AO", "AW", "AY",
    "EH", "ER", "EY", "IH", "IY", "OW",
    "OY", "UH", "UW",
})

ARTICULATION_MAP: dict[str, ArticulationClass] = {
    "P": ArticulationClass.PLOSIVE,
    "B": ArticulationClass.PLOSIVE,
    "T": ArticulationClass.PLOSIVE,
    "D": ArticulationClass.PLOSIVE,
    "K": ArticulationClass.PLOSIVE,
    "G": ArticulationClass.PLOSIVE,
    "F": ArticulationClass.FRICATIVE,
    "V": ArticulationClass.FRICATIVE,
    "TH": ArticulationClass.FRICATIVE,
    "DH": ArticulationClass.FRICATIVE,
    "S": ArticulationClass.FRICATIVE,
    "Z": ArticulationClass.FRICATIVE,
    "SH": ArticulationClass.FRICATIVE,
    "ZH": ArticulationClass.FRICATIVE,
    "HH": ArticulationClass.FRICATIVE,
    "CH": ArticulationClass.AFFRICATE,
    "JH": ArticulationClass.AFFRICATE,
    "M": ArticulationClass.NASAL,
    "N": ArticulationClass.NASAL,
    "NG": ArticulationClass.NASAL,
    "L": ArticulationClass.LIQUID,
    "R": ArticulationClass.LIQUID,
    "W": ArticulationClass.GLIDE,
    "Y": ArticulationClass.GLIDE,
}


class PhoneticEngine:
    """OOP service for ARPAbet extraction, stress grid mapping, and consonant texture scoring."""

    def __init__(self, use_g2p_fallback: bool = True) -> None:
        self._use_g2p = use_g2p_fallback
        self._cmu_dict: dict[str, list[list[str]]] = cmudict.dict()
        self._g2p: G2p | None = None

    @property
    def g2p(self) -> G2p:
        """Lazy-load G2P neural fallback only when an OOV word is encountered."""
        if self._g2p is None:
            self._g2p = G2p()
        return self._g2p

    def resolve_phonemes(self, word: str) -> tuple[list[str], str]:
        """Return (ARPAbet phoneme list, source_tag) for a word."""
        clean_word = re.sub(r"[^a-zA-Z'-]", "", word.strip().lower())
        if not clean_word:
            raise ValueError(f"Cannot extract phonemes from empty or non-alphabetic token: {word!r}")

        cmu_phones = self._cmu_dict.get(clean_word)
        if cmu_phones:
            return list(cmu_phones[0]), "cmudict"

        if not self._use_g2p:
            raise LookupError(f"Word {clean_word!r} not found in CMUdict and G2P fallback is disabled.")

        raw_g2p = self.g2p(clean_word)
        phonemes = [tok for tok in raw_g2p if re.match(r"^[A-Z]{2}[0-2]?$", tok)]
        if not phonemes:
            raise LookupError(f"G2P failed to produce valid ARPAbet phonemes for {clean_word!r}")
        return phonemes, "g2p_en"

    def analyze_phonetics(self, phonemes: list[str]) -> PhoneticProfile:
        """Build a PhoneticProfile from an ARPAbet phoneme sequence."""
        vowel_skeleton: list[str] = []
        stress_digits: list[str] = []
        last_primary_idx: int | None = None

        for idx, phone in enumerate(phonemes):
            base = re.sub(r"[0-2]$", "", phone)
            if base in VOWEL_PHONEMES:
                vowel_skeleton.append(base)
                stress_match = re.search(r"([0-2])$", phone)
                stress_val = stress_match.group(1) if stress_match else "0"
                stress_digits.append(stress_val)
                if stress_val == "1":
                    last_primary_idx = idx

        if not stress_digits:
            raise ValueError(f"Phoneme sequence contains no syllabic vowels: {phonemes}")

        stress_pattern = "".join(stress_digits)
        rhyme_start = last_primary_idx if last_primary_idx is not None else 0
        rhyme_tail = " ".join(phonemes[rhyme_start:])

        return PhoneticProfile(
            phonemes=phonemes,
            syllable_count=len(stress_digits),
            stress_pattern=stress_pattern,
            meter_foot=self._classify_meter(stress_pattern),
            vowel_skeleton=vowel_skeleton,
            rhyme_tail=rhyme_tail,
        )

    def analyze_texture(self, phonemes: list[str]) -> TextureProfile:
        """Classify consonants by articulation manner and compute normalized texture ratios."""
        buckets: dict[ArticulationClass, list[str]] = {cls: [] for cls in ArticulationClass}
        consonant_count = 0

        for phone in phonemes:
            base = re.sub(r"[0-2]$", "", phone)
            articulation = ARTICULATION_MAP.get(base)
            if articulation is not None:
                buckets[articulation].append(base)
                consonant_count += 1

        if consonant_count == 0:
            return TextureProfile()

        percussive_hits = len(buckets[ArticulationClass.PLOSIVE]) + len(buckets[ArticulationClass.AFFRICATE])
        sibilant_hits = len(buckets[ArticulationClass.FRICATIVE])
        flow_hits = (
            len(buckets[ArticulationClass.NASAL])
            + len(buckets[ArticulationClass.LIQUID])
            + len(buckets[ArticulationClass.GLIDE])
        )

        counts = Counter({cls: len(items) for cls, items in buckets.items() if items})
        dominant = counts.most_common(1)[0][0] if counts else None

        return TextureProfile(
            plosives=buckets[ArticulationClass.PLOSIVE],
            fricatives=buckets[ArticulationClass.FRICATIVE],
            affricates=buckets[ArticulationClass.AFFRICATE],
            nasals=buckets[ArticulationClass.NASAL],
            liquids=buckets[ArticulationClass.LIQUID],
            glides=buckets[ArticulationClass.GLIDE],
            percussive_score=round(percussive_hits / consonant_count, 3),
            sibilance_score=round(sibilant_hits / consonant_count, 3),
            flow_score=round(flow_hits / consonant_count, 3),
            dominant_texture=dominant,
        )

    @staticmethod
    def _classify_meter(stress_pattern: str) -> MeterFoot:
        """Map binary/ternary lexical stress strings to standard poetic feet."""
        normalized = stress_pattern.replace("2", "1")
        mapping: dict[str, MeterFoot] = {
            "1": MeterFoot.MONOSYLLABLE_STRESSED,
            "0": MeterFoot.MONOSYLLABLE_UNSTRESSED,
            "10": MeterFoot.TROCHEE,
            "01": MeterFoot.IAMB,
            "11": MeterFoot.SPONDEE,
            "100": MeterFoot.DACTYL,
            "001": MeterFoot.ANAPEST,
            "010": MeterFoot.AMPHIBRACH,
            "101": MeterFoot.AMPHIMACER,
        }
        return mapping.get(normalized, MeterFoot.POLYSYLLABIC)

