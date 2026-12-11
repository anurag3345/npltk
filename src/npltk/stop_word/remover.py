from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, TypeVar, Union

from npltk.tokenizer.types import Token, TokenType

T = TypeVar("T", str, Token)


class StopWordRemover:
    def __init__(self, stopword_file: str | None = None):
        if stopword_file is None:
            stopword_file = Path(__file__).parent / "nepali_stopwords.txt"

        self.stopwords = self._load_stopwords(stopword_file)

        # Your enum includes WORD_DEV, so treat any TokenType starting with "WORD" as word-token
        self.word_like_types = {t for t in TokenType if t.name.startswith("WORD")}

    def _load_stopwords(self, path: str) -> set[str]:
        with open(path, "r", encoding="utf-8") as f:
            return {
                line.strip()
                for line in f
                if line.strip() and not line.startswith("#")
            }

    def _tok_text(self, tok: Union[str, Token]) -> str | None:
        """The text of a token: a plain string, or the ``.text`` of a ``Token``."""
        if isinstance(tok, str):
            return tok
        val = getattr(tok, "text", None)
        if isinstance(val, str):
            return val
        val = getattr(tok, "value", None)
        if isinstance(val, str):
            return val
        return None

    def is_stopword(self, word: str) -> bool:
        return word in self.stopwords

    def remove(self, tokens: Sequence[T]) -> Tuple[List[T], Dict[str, Any]]:
        """Drop stop words from a list of tokens.

        ``tokens`` may be plain strings or the ``Token`` objects the tokenizer
        returns; the kept items come back unchanged, in order. For ``Token``
        objects only word tokens are checked, so a number or punctuation mark
        is never removed.
        """
        filtered: List[T] = []
        removed_words: List[str] = []

        for tok in tokens:
            val = self._tok_text(tok)
            is_word = isinstance(tok, str) or getattr(tok, "type", None) in self.word_like_types

            if isinstance(val, str) and is_word and val in self.stopwords:
                removed_words.append(val)
                continue

            filtered.append(tok)

        return filtered, {
            "removed_words": removed_words,
            "removed_count": len(removed_words),
            "changed": len(removed_words) > 0,
        }