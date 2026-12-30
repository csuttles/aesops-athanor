from __future__ import annotations

from abc import ABC, abstractmethod

from aesops_athanor.models.query_spec import SearchCriteria
from aesops_athanor.models.word_entry import WordEntry


class WordRepository(ABC):
    """Abstract persistence contract for lexeme retrieval and associative updates."""

    @abstractmethod
    def get_by_word(self, word: str) -> WordEntry | None:
        """Fetch a single WordEntry by exact lowercase lexeme."""

    @abstractmethod
    def search(self, criteria: SearchCriteria) -> list[WordEntry]:
        """Execute a multi-dimensional phonetic, metrical, texture, and associative search."""

    @abstractmethod
    def add_association(self, word: str, tag: str, weight: float = 0.85) -> WordEntry | None:
        """Attach a custom user association tag to a lexeme's semantic cloud."""


