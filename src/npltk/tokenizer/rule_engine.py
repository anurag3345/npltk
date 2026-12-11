"""
rule_engine.py
--------------
Stage 1 of every tokenizer mode: one regular-expression pass that cuts raw
text into typed chunks with exact character offsets.

Conventions
  * a number, date, time, ordinal, URL, e-mail address, hashtag, mention or
    dotted abbreviation is one token;
  * every punctuation mark is its own token, and a run of the same kind
    ("...", "!!", "?!") is one token;
  * a Devanagari word is never cut inside: joiners (गर्‍यो) and all dependent
    signs stay with their word.

Whitespace of any kind (including no-break and zero-width spaces) separates
tokens and is not emitted.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

from .types import TokenType

# ---------------------------------------------------------------------------
# Character classes
# ---------------------------------------------------------------------------
# Devanagari letters and signs: the block without danda/double danda (0964,
# 0965) and without the digits (0966-096F).
DEV_WORD = "ऀ-ॣ॰-ॿ"
DEV_RANGE = "ऀ-ॣ०-ॿ"     # letters, signs and digits
NEP_DIGIT = "०-९"
ZW_JOINERS = "‌‍"                    # meaningful inside a word (गर्‍यो)
_INVISIBLE = "\u200B\uFEFF\u00AD\u200E\u200F\u2060\uFE0E\uFE0F"   # incl. stray variation selectors

PUNCT_CHARS = "।॥!?.,;:…—–-(){}[]<>«»\"'/\\|@#%^&*_+=~`“”‘’‚„"

# Titles and units written with one dot. A dot after any other word is
# punctuation. Kept short on purpose: a wrong entry glues a full stop to a word.
DEV_ABBREVIATIONS = (
    "डा", "प्रा", "प्रो", "श्री", "श्रीमती", "सुश्री", "स्व", "पं", "रु", "नं", "सु",
    "इ", "ई", "जि", "क्र", "डि", "गा", "उ",
)
LAT_ABBREVIATIONS = ("Dr", "Mr", "Mrs", "Ms", "Prof", "No", "vs", "etc", "Jr", "Sr", "St")

_EMOJI = "\U0001F000-\U0001FAFF☀-➿⬀-⯿←-⇿"
_EMOJI_MOD = "️\U0001F3FB-\U0001F3FF"


def _build_pattern() -> "re.Pattern[str]":
    d = rf"\d{NEP_DIGIT}"
    w = rf"\w{DEV_RANGE}"
    stop = r"\s<>\"“”‘’।॥"
    url = rf"(?P<URL>(?:https?://|www\.)[^{stop}]*[^{stop}.,;:!?)\]}}'])"
    email = r"(?P<EMAIL>[A-Za-z0-9][A-Za-z0-9._%+\-]*@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+)"
    hashtag = rf"(?P<HASHTAG>(?<![{w}])#[{w}]+)"
    mention = rf"(?P<MENTION>(?<![{w}])@[{w}]+)"
    dev_abbr = "|".join(sorted(DEV_ABBREVIATIONS, key=len, reverse=True))
    lat_abbr = "|".join(sorted(LAT_ABBREVIATIONS, key=len, reverse=True))
    abbr = (
        "(?P<ABBR>"
        rf"(?<![{DEV_WORD}])(?:[{DEV_WORD}]{{1,4}}\.){{2,}}"           # वि.सं.  त्रि.वि.  ई.पू.
        rf"|(?<![{DEV_WORD}])(?:{dev_abbr})\.(?![{DEV_WORD}])"          # डा.  रु.
        r"|(?<![A-Za-z])(?:[A-Za-z]\.){2,}"                             # U.S.  e.g.
        rf"|(?<![A-Za-z])(?:{lat_abbr})\."                              # Dr.  No.
        ")"
    )
    number = (
        rf"(?P<NUM>[{d}]+(?:[,.:/\-][{d}]+)*"
        rf"(?:(?:औं|औँ|ौं|ौँ)(?![{DEV_WORD}]))?)"                        # ordinals: ५औं
    )
    dev = rf"(?P<WORD_DEV>[{DEV_WORD}](?:[{DEV_WORD}{ZW_JOINERS}]*[{DEV_WORD}])?)"
    lat = r"(?P<WORD_LAT>[A-Za-z\u00C0-\u024F][A-Za-z\u00C0-\u024F0-9]*(?:['’\-][A-Za-z\u00C0-\u024F0-9]+)*)"
    # A word in any other script stays together instead of falling apart into symbols.
    other_word = r"(?P<WORD_OTHER>[^\W\d_](?:[^\W\d_]|[\u0300-\u036F\u064B-\u065F])*)"
    emoji = (
        rf"(?P<EMOJI>[\U0001F1E6-\U0001F1FF]{{2}}"
        rf"|[{_EMOJI}][{_EMOJI_MOD}]*(?:‍[{_EMOJI}][{_EMOJI_MOD}]*)*)"
    )
    punct_run = r"(?P<PUNCT_RUN>\.{2,}|…+|[!?]{2,}|-{2,}|।{2,}|॥+)"
    punct = rf"(?P<PUNCT>[{re.escape(PUNCT_CHARS)}])"
    ws = rf"(?P<WS>[\s{_INVISIBLE}{ZW_JOINERS}]+)"
    other = r"(?P<OTHER>.)"
    return re.compile("|".join([url, email, hashtag, mention, abbr, number, dev, lat, emoji,
                                punct_run, punct, ws, other_word, other]), re.DOTALL)


_MASTER = _build_pattern()

_KIND = {
    "URL": TokenType.URL, "EMAIL": TokenType.EMAIL, "HASHTAG": TokenType.HASHTAG,
    "MENTION": TokenType.MENTION, "ABBR": TokenType.ABBR, "NUM": TokenType.NUM,
    "WORD_DEV": TokenType.WORD_DEV, "WORD_LAT": TokenType.WORD_LAT, "WORD_OTHER": TokenType.WORD_OTHER,
    "EMOJI": TokenType.EMOJI,
    "PUNCT_RUN": TokenType.PUNCT, "PUNCT": TokenType.PUNCT, "OTHER": TokenType.SYMBOL,
}


@dataclass(frozen=True)
class PreToken:
    text: str
    start: int
    end: int
    type: TokenType


def pre_tokenize(text: str, keep_punct: bool = True) -> List[PreToken]:
    """Cut *text* into typed chunks. ``text[t.start:t.end] == t.text`` always holds."""
    tokens: List[PreToken] = []
    for m in _MASTER.finditer(text):
        kind = m.lastgroup
        if kind == "WS":
            continue
        tp = _KIND[kind]
        if tp == TokenType.PUNCT and not keep_punct:
            continue
        tokens.append(PreToken(m.group(0), m.start(), m.end(), tp))
    return tokens
