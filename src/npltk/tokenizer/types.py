from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import List


class TokenType(str, Enum):
    WORD_DEV = "WORD_DEV"       # Devanagari word
    SUBWORD_DEV = "SUBWORD_DEV" # Devanagari sub-word piece (SentencePiece path)
    WORD_LAT = "WORD_LAT"       # Latin word (code-mix)
    WORD_OTHER = "WORD_OTHER"   # word in any other script (Arabic, CJK, Greek, ...)
    NUM = "NUM"                 # numbers, dates, times, ordinals
    ABBR = "ABBR"               # abbreviation written with dots (डा., वि.सं., U.S.)
    URL = "URL"
    EMAIL = "EMAIL"
    HASHTAG = "HASHTAG"
    MENTION = "MENTION"
    PUNCT = "PUNCT"             # punctuation (a run such as "..." is one token)
    EMOJI = "EMOJI"
    SYMBOL = "SYMBOL"           # other symbols / unknown


@dataclass(frozen=True)
class Token:
    text: str
    start: int  # start offset in the input string
    end: int    # end offset (exclusive)
    type: TokenType


@dataclass
class TokenizedSentence:
    """A sentence with its span in the original text and its tokens."""
    sentence: str
    start: int
    end: int
    tokens: List[Token]
